//! Inkling-2-Mini 48-visit looped GPU executor using Split-State Paged CoW KV,
//! SM 12.0 CUDA Graph decode replay, GPU argmax, LoopCD contrastive decoding,
//! batched speculative verification, and Live RSI Overlay Pointer Tables.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Result};
use barbatos_cuda_sys::{
    check, ffi, CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, PinnedBuf, StreamCaptureGuard,
    BARBATOS_FP8_PAGE_BYTES, BARBATOS_HEAD_DIM, BARBATOS_KV_HEADS, BARBATOS_PAGE_TOKENS,
    BARBATOS_RES2_PAGE_BYTES,
};

use crate::dflash2::Dflash2Runtime;
use crate::weights::Inkling2Weights;

pub const MAX_EXEC_ROWS: usize = 3584;
pub const MAX_BATCH_DECODE: usize = 16;
const CONV_RING_LEN: usize = 16;
const BARBATOS_CONV_LEN: usize = 4;
const MAX_VERIFY_CONV_ROWS: usize = CONV_RING_LEN - BARBATOS_CONV_LEN + 1;
const MAX_DECODE_GRAPHS: usize = 128;

fn validate_loop_mode(mode: LoopScheduleMode, all_rows_logits: bool) -> Result<()> {
    if let LoopScheduleMode::Contrastive { alpha } = mode {
        if !alpha.is_finite() || !(0.0..=2.0).contains(&alpha) {
            bail!("invalid LoopCD contrastive alpha {alpha}: must be finite and in 0.0..=2.0");
        }
        if all_rows_logits {
            bail!("LoopCD Contrastive mode is not supported when all_rows_logits is enabled");
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoopScheduleMode {
    /// Exact Inkling 2 Mini 3-pass loop (48 visits).
    Exact,
    /// Loop-wise Contrastive Decoding (LoopCD): contrasts final logits against Pass-1 early logits.
    Contrastive { alpha: f32 },
    /// Adaptive depth override (1, 2, or 3 passes).
    Passes(usize),
}

/// GPU Micro-State for one active slot (fixed ~100 MiB regardless of 32K vs 1M context!).
pub struct SlotMicroGpu {
    pub swa_cap: usize,
    pub swa_k: Vec<DeviceBuf>,
    pub swa_v: Vec<DeviceBuf>,
    pub k_ring: Vec<DeviceBuf>,
    pub v_ring: Vec<DeviceBuf>,
    pub a_ring: Vec<DeviceBuf>,
    pub m_ring: Vec<DeviceBuf>,
}

impl SlotMicroGpu {
    pub fn alloc(
        n_swa_visits: usize,
        n_visits: usize,
        swa_window: usize,
        n_embd: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        // Power-of-2 SWA ring capacity so attention uses 1-cycle bitmask (pk & (cap-1)) instead of 30-cycle IDIV!
        let swa_cap = (swa_window + MAX_EXEC_ROWS).next_power_of_two();
        Self::alloc_with_window_cap(n_swa_visits, n_visits, swa_cap, swa_window, n_embd, stream)
    }

    /// Allocate micro-state with an explicit power-of-2 `swa_cap` (e.g. `2048` in Dual-Motor mode ->
    /// `179.5 MiB/slot`, reclaiming `9.37 GiB` VRAM vs `8192`!).
    /// Enforces `swa_cap > 1024` (at least `(1024 + 1).next_power_of_two() == 2048`).
    pub fn alloc_with_cap(
        n_swa_visits: usize,
        n_visits: usize,
        swa_cap: usize,
        n_embd: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        Self::alloc_with_window_cap(n_swa_visits, n_visits, swa_cap, 1024, n_embd, stream)
    }

    /// Allocate micro-state with an explicit power-of-2 `swa_cap`, enforcing
    /// `swa_cap >= (sliding_window + 1).next_power_of_two()` so SWA attention can never wrap into active entries.
    pub fn alloc_with_window_cap(
        n_swa_visits: usize,
        n_visits: usize,
        swa_cap: usize,
        sliding_window: usize,
        n_embd: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        let min_cap = sliding_window.saturating_add(1).next_power_of_two();
        let swa_cap = swa_cap.max(min_cap).next_power_of_two();
        let swa_bytes = swa_cap * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
        let kv_ring_bytes = CONV_RING_LEN * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM * 4;
        let emb_ring_bytes = CONV_RING_LEN * n_embd * 4;

        let mut swa_k = Vec::with_capacity(n_swa_visits);
        let mut swa_v = Vec::with_capacity(n_swa_visits);
        for _ in 0..n_swa_visits {
            let mut k = DeviceBuf::alloc(swa_bytes)?;
            let mut v = DeviceBuf::alloc(swa_bytes)?;
            k.zero_async(stream)?;
            v.zero_async(stream)?;
            swa_k.push(k);
            swa_v.push(v);
        }

        let mut k_ring = Vec::with_capacity(n_visits);
        let mut v_ring = Vec::with_capacity(n_visits);
        let mut a_ring = Vec::with_capacity(n_visits);
        let mut m_ring = Vec::with_capacity(n_visits);
        for _ in 0..n_visits {
            let mut kr = DeviceBuf::alloc(kv_ring_bytes)?;
            let mut vr = DeviceBuf::alloc(kv_ring_bytes)?;
            let mut ar = DeviceBuf::alloc(emb_ring_bytes)?;
            let mut mr = DeviceBuf::alloc(emb_ring_bytes)?;
            kr.zero_async(stream)?;
            vr.zero_async(stream)?;
            ar.zero_async(stream)?;
            mr.zero_async(stream)?;
            k_ring.push(kr);
            v_ring.push(vr);
            a_ring.push(ar);
            m_ring.push(mr);
        }
        stream.sync()?;
        Ok(Self {
            swa_cap,
            swa_k,
            swa_v,
            k_ring,
            v_ring,
            a_ring,
            m_ring,
        })
    }

    pub fn identity_key(&self) -> u64 {
        self.swa_k.first().map(|b| b.device_addr()).unwrap_or(0)
    }

    pub fn zero_all(&mut self, stream: &CudaStream) -> Result<()> {
        for b in &mut self.swa_k {
            b.zero_async(stream)?;
        }
        for b in &mut self.swa_v {
            b.zero_async(stream)?;
        }
        for b in &mut self.k_ring {
            b.zero_async(stream)?;
        }
        for b in &mut self.v_ring {
            b.zero_async(stream)?;
        }
        for b in &mut self.a_ring {
            b.zero_async(stream)?;
        }
        for b in &mut self.m_ring {
            b.zero_async(stream)?;
        }
        Ok(())
    }

    pub fn copy_into(&self, dst: &mut SlotMicroGpu, stream: &CudaStream) -> Result<()> {
        for (s, d) in self.swa_k.iter().zip(dst.swa_k.iter_mut()) {
            d.copy_from_device_async(s, stream)?;
        }
        for (s, d) in self.swa_v.iter().zip(dst.swa_v.iter_mut()) {
            d.copy_from_device_async(s, stream)?;
        }
        for (s, d) in self.k_ring.iter().zip(dst.k_ring.iter_mut()) {
            d.copy_from_device_async(s, stream)?;
        }
        for (s, d) in self.v_ring.iter().zip(dst.v_ring.iter_mut()) {
            d.copy_from_device_async(s, stream)?;
        }
        for (s, d) in self.a_ring.iter().zip(dst.a_ring.iter_mut()) {
            d.copy_from_device_async(s, stream)?;
        }
        for (s, d) in self.m_ring.iter().zip(dst.m_ring.iter_mut()) {
            d.copy_from_device_async(s, stream)?;
        }
        Ok(())
    }
}

/// Device pointer tables indexing into a pool of `SlotMicroGpu`s for independent-sequence
/// continuous batching (`B = 2..=16`). Built ONCE at startup; pointers stay valid forever!
pub struct MicroSlotTables {
    pub num_slots: usize,
    pub swa_cap: usize,
    pub k_ring_tbl: Vec<DeviceBuf>,
    pub v_ring_tbl: Vec<DeviceBuf>,
    pub a_ring_tbl: Vec<DeviceBuf>,
    pub m_ring_tbl: Vec<DeviceBuf>,
    pub swa_k_tbl: Vec<DeviceBuf>,
    pub swa_v_tbl: Vec<DeviceBuf>,
}

impl MicroSlotTables {
    pub fn from_pool(pool: &[SlotMicroGpu], stream: &CudaStream) -> Result<Self> {
        let num_slots = pool.len();
        if num_slots == 0 {
            bail!("MicroSlotTables::from_pool requires at least 1 SlotMicroGpu");
        }
        let n_visits = pool[0].k_ring.len();
        let n_swa = pool[0].swa_k.len();
        let swa_cap = pool[0].swa_cap;

        let upload_u64s = |addrs: &[u64]| -> Result<DeviceBuf> {
            let mut dev = DeviceBuf::alloc(addrs.len() * 8)?;
            let raw =
                unsafe { std::slice::from_raw_parts(addrs.as_ptr() as *const u8, addrs.len() * 8) };
            dev.copy_from_host_async(raw, stream)?;
            Ok(dev)
        };

        let mut k_ring_tbl = Vec::with_capacity(n_visits);
        let mut v_ring_tbl = Vec::with_capacity(n_visits);
        let mut a_ring_tbl = Vec::with_capacity(n_visits);
        let mut m_ring_tbl = Vec::with_capacity(n_visits);
        for vi in 0..n_visits {
            let ks: Vec<u64> = pool.iter().map(|s| s.k_ring[vi].device_addr()).collect();
            let vs: Vec<u64> = pool.iter().map(|s| s.v_ring[vi].device_addr()).collect();
            let as_: Vec<u64> = pool.iter().map(|s| s.a_ring[vi].device_addr()).collect();
            let ms: Vec<u64> = pool.iter().map(|s| s.m_ring[vi].device_addr()).collect();
            k_ring_tbl.push(upload_u64s(&ks)?);
            v_ring_tbl.push(upload_u64s(&vs)?);
            a_ring_tbl.push(upload_u64s(&as_)?);
            m_ring_tbl.push(upload_u64s(&ms)?);
        }

        let mut swa_k_tbl = Vec::with_capacity(n_swa);
        let mut swa_v_tbl = Vec::with_capacity(n_swa);
        for si in 0..n_swa {
            let ks: Vec<u64> = pool.iter().map(|s| s.swa_k[si].device_addr()).collect();
            let vs: Vec<u64> = pool.iter().map(|s| s.swa_v[si].device_addr()).collect();
            swa_k_tbl.push(upload_u64s(&ks)?);
            swa_v_tbl.push(upload_u64s(&vs)?);
        }
        stream.sync()?;
        Ok(Self {
            num_slots,
            swa_cap,
            k_ring_tbl,
            v_ring_tbl,
            a_ring_tbl,
            m_ring_tbl,
            swa_k_tbl,
            swa_v_tbl,
        })
    }

    pub fn identity_key(&self) -> u64 {
        self.k_ring_tbl
            .first()
            .map(|b| b.device_addr())
            .unwrap_or(0)
    }
}

/// One sequence item inside a continuous-batch decode step (`decode_batch_greedy`).
pub struct BatchDecodeItem<'a> {
    pub token: u32,
    pub pos: usize,
    pub micro_idx: usize,
    pub page_ids: &'a [u32],
    pub res2_page_ids: &'a [u32],
    pub page_encodings: &'a [u8],
}

enum ForwardTarget<'a> {
    Single(&'a mut SlotMicroGpu),
    Batch {
        tables: &'a MicroSlotTables,
        page_stride: usize,
    },
}

pub struct PagedKvArenaGpu {
    pub fp8_pool: DeviceBuf,
    pub res2_pool: DeviceBuf,
    pub max_fp8_pages: usize,
    pub max_res2_pages: usize,
}

impl PagedKvArenaGpu {
    pub fn alloc(max_fp8_pages: usize, max_res2_pages: usize, stream: &CudaStream) -> Result<Self> {
        let mut fp8_pool = DeviceBuf::alloc(max_fp8_pages * BARBATOS_FP8_PAGE_BYTES)?;
        let mut res2_pool = DeviceBuf::alloc(max_res2_pages.max(1) * BARBATOS_RES2_PAGE_BYTES)?;
        fp8_pool.zero_async(stream)?;
        res2_pool.zero_async(stream)?;
        stream.sync()?;
        Ok(Self {
            fp8_pool,
            res2_pool,
            max_fp8_pages,
            max_res2_pages,
        })
    }

    /// Mirror a CoW partial-tail page split (`src_slot -> dst_slot`) on the real GPU FP8 KV pool.
    pub fn copy_fp8_page_d2d_async(
        &mut self,
        src_slot: u32,
        dst_slot: u32,
        stream: &CudaStream,
    ) -> Result<()> {
        let src = src_slot as usize;
        let dst = dst_slot as usize;
        if src == dst || src >= self.max_fp8_pages || dst >= self.max_fp8_pages {
            return Ok(());
        }
        self.fp8_pool.copy_within_d2d_async(
            dst * BARBATOS_FP8_PAGE_BYTES,
            src * BARBATOS_FP8_PAGE_BYTES,
            BARBATOS_FP8_PAGE_BYTES,
            stream,
        )?;
        Ok(())
    }
}

struct ExecScratch {
    role: [DeviceBuf; 8],
    msgs: DeviceBuf,
    mix: DeviceBuf,
    nrm: DeviceBuf,
    ctrl_pair: DeviceBuf,
    ctrl_z: DeviceBuf,
    ctrl_g: DeviceBuf,

    yq: DeviceBuf,
    yr: DeviceBuf,
    ygate: DeviceBuf,
    ysink: DeviceBuf,
    yk: DeviceBuf,
    yv: DeviceBuf,
    yk_taps: DeviceBuf,
    yv_taps: DeviceBuf,

    q_prep: DeviceBuf,
    r_prep: DeviceBuf,
    attn_splitk: DeviceBuf,
    o_proj: DeviceBuf,
    resid: DeviceBuf,

    r_logits: DeviceBuf,
    r_ids: DeviceBuf,
    r_weights: DeviceBuf,
    moe_h: DeviceBuf,
    moe_sum: DeviceBuf,
    /// Pre-quantized Q8_1 activation staging buffer (`[MAX_EXEC_ROWS, 128 * 36]`, fits in L1/L2 cache!)
    q8_act: DeviceBuf,

    /// Multi-row logits buffer (`[MAX_VERIFY_ROWS, unpadded_vocab]`) for speculative verification
    logits: DeviceBuf,
    /// Early-pass logits buffer (`[unpadded_vocab]`) for LoopCD contrastive decoding
    early_logits: DeviceBuf,
    /// GPU argmax / Gumbel-Max output IDs (`[MAX_EXEC_ROWS] i32`)
    argmax_dev: DeviceBuf,
    /// GPU Gumbel-Max sampling parameters (`{ f32 inv_temp, u32 pad, u64 seed }`, 16 bytes)
    sample_params_dev: DeviceBuf,
    /// Reusable pinned host buffer for 4-byte..128-byte argmax + token/pos staging
    pinned_io: PinnedBuf,
    /// Reusable pinned host buffer for full logits when temperature > 0
    pinned_logits: PinnedBuf,

    tok_dev: DeviceBuf,
    pos_dev: DeviceBuf,
    page_ids_dev: DeviceBuf,
    res2_ids_dev: DeviceBuf,
    page_enc_dev: DeviceBuf,

    // Continuous-batch per-row slot & page-table buffers (up to MAX_BATCH_DECODE sequences!)
    batch_slots_dev: DeviceBuf,
    batch_page_ids_dev: DeviceBuf,
    batch_res2_ids_dev: DeviceBuf,
    batch_page_enc_dev: DeviceBuf,
    batch_page_cap_stride: usize,
    batch_pinned_io: PinnedBuf,
}

const MAX_VERIFY_LOGIT_ROWS: usize = 16; // up to 16 batched decode / speculative verify rows

impl ExecScratch {
    fn alloc(
        max_rows: usize,
        n_embd: usize,
        n_ff: usize,
        gate_rank: usize,
        unpadded_vocab: usize,
        max_pages: usize,
    ) -> Result<Self> {
        let re = max_rows * n_embd * 4;
        let role = [
            DeviceBuf::alloc(re)?,
            DeviceBuf::alloc(re)?,
            DeviceBuf::alloc(re)?,
            DeviceBuf::alloc(re)?,
            DeviceBuf::alloc(re)?,
            DeviceBuf::alloc(re)?,
            DeviceBuf::alloc(re)?,
            DeviceBuf::alloc(re)?,
        ];
        let batch_cap_stride = max_pages.max(64);
        Ok(Self {
            role,
            msgs: DeviceBuf::alloc(4 * re)?,
            mix: DeviceBuf::alloc(3 * re)?,
            nrm: DeviceBuf::alloc(3 * re)?,
            ctrl_pair: DeviceBuf::alloc(3 * 2 * re)?,
            ctrl_z: DeviceBuf::alloc(3 * max_rows * gate_rank * 4)?,
            ctrl_g: DeviceBuf::alloc(3 * re)?,
            yq: DeviceBuf::alloc(max_rows * 3072 * 4)?,
            yr: DeviceBuf::alloc(max_rows * 384 * 4)?,
            ygate: DeviceBuf::alloc(max_rows * 3072 * 4)?,
            ysink: DeviceBuf::alloc(max_rows * 24 * 4)?,
            yk: DeviceBuf::alloc(max_rows * 1024 * 4)?,
            yv: DeviceBuf::alloc(max_rows * 1024 * 4)?,
            yk_taps: DeviceBuf::alloc(max_rows * 32 * 4)?,
            yv_taps: DeviceBuf::alloc(max_rows * 32 * 4)?,
            q_prep: DeviceBuf::alloc(max_rows * 3072 * 4)?,
            r_prep: DeviceBuf::alloc(max_rows * 384 * 4)?,
            attn_splitk: DeviceBuf::alloc(32 * 24 * 8 * 132 * 4)?,
            o_proj: DeviceBuf::alloc(re)?,
            resid: DeviceBuf::alloc(re)?,
            r_logits: DeviceBuf::alloc(max_rows * 128 * 4)?,
            r_ids: DeviceBuf::alloc(max_rows * 8 * 4)?,
            r_weights: DeviceBuf::alloc(max_rows * 8 * 4)?,
            moe_h: DeviceBuf::alloc(max_rows * 8 * n_ff * 4)?,
            moe_sum: DeviceBuf::alloc(re)?,
            q8_act: DeviceBuf::alloc(max_rows * 8 * 128 * 48)?,
            logits: DeviceBuf::alloc(MAX_VERIFY_LOGIT_ROWS * unpadded_vocab * 4)?,
            early_logits: DeviceBuf::alloc(unpadded_vocab * 4)?,
            argmax_dev: DeviceBuf::alloc(max_rows * 4)?,
            sample_params_dev: DeviceBuf::alloc(MAX_BATCH_DECODE * 32)?,
            pinned_io: PinnedBuf::alloc(
                (16 * max_rows * 8 + max_pages * 9 + 4096).max(512 * 1024),
            )?,
            pinned_logits: PinnedBuf::alloc(unpadded_vocab * 4)?,
            tok_dev: DeviceBuf::alloc(max_rows * 4)?,
            pos_dev: DeviceBuf::alloc(max_rows * 4)?,
            page_ids_dev: DeviceBuf::alloc(max_pages * 4)?,
            res2_ids_dev: DeviceBuf::alloc(max_pages * 4)?,
            page_enc_dev: DeviceBuf::alloc(max_pages)?,
            batch_slots_dev: DeviceBuf::alloc(MAX_BATCH_DECODE * 4)?,
            batch_page_ids_dev: DeviceBuf::alloc(MAX_BATCH_DECODE * batch_cap_stride * 4)?,
            batch_res2_ids_dev: DeviceBuf::alloc(MAX_BATCH_DECODE * batch_cap_stride * 4)?,
            batch_page_enc_dev: DeviceBuf::alloc(MAX_BATCH_DECODE * batch_cap_stride)?,
            batch_page_cap_stride: batch_cap_stride,
            batch_pinned_io: PinnedBuf::alloc(MAX_BATCH_DECODE * batch_cap_stride * 9 + 4096)?,
        })
    }
}

/// Cache key for captured CUDA Graphs (1-row decode, 8-row verify, AND B-row continuous batch!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GraphKey {
    rows: usize,
    batch_page_stride: usize,
    micro_addr: u64,
    arena_addr: u64,
    overlay_key: u64,
    tap_addr: u64,
    passes: usize,
    contrastive_alpha_bits: u32,
    compute_logits: bool,
}

pub struct Inkling2Executor {
    pub weights: Inkling2Weights,
    pub stream: CudaStream,
    scratch: ExecScratch,
    swa_idx_of_visit: Vec<usize>,
    decode_graphs: HashMap<GraphKey, CudaGraphExec>,
    pub graph_replays: u64,
    pub graph_captures: u64,
    last_page_ids: Vec<u32>,
    last_res2_ids: Vec<u32>,
    last_page_enc: Vec<u8>,
    sample_rng_step: u64,
    last_inv_temp_bits: u32,
    sample_top_k: i32,
    sample_top_p: f32,
    sample_min_p: f32,
}

const BUF_X0: usize = 0;
const BUF_PRE: usize = 1;
const BUF_I12A: usize = 2;
const BUF_I12B: usize = 3;
const BUF_BANKOUT: usize = 4;
const BUF_I18: usize = 5;
const BUF_H0: usize = 6;
const BUF_H1: usize = 7;

impl Inkling2Executor {
    pub fn new(
        weights: Inkling2Weights,
        stream: CudaStream,
        max_context_tokens: usize,
    ) -> Result<Self> {
        let g = &weights.geo;
        let max_pages = max_context_tokens.div_ceil(BARBATOS_PAGE_TOKENS) + 8;
        let mut scratch = ExecScratch::alloc(
            MAX_EXEC_ROWS,
            g.n_embd,
            g.n_ff_exp,
            g.gate_rank,
            g.unpadded_vocab,
            max_pages,
        )?;
        scratch.sample_params_dev.zero_async(&stream)?;
        stream.sync()?;
        let mut swa_idx_of_visit = vec![usize::MAX; g.visits.len()];
        let mut swa_i = 0usize;
        for v in &g.visits {
            if v.is_swa {
                swa_idx_of_visit[v.visit_idx] = swa_i;
                swa_i += 1;
            }
        }
        Ok(Self {
            weights,
            stream,
            scratch,
            swa_idx_of_visit,
            decode_graphs: HashMap::new(),
            graph_replays: 0,
            graph_captures: 0,
            last_page_ids: Vec::new(),
            last_res2_ids: Vec::new(),
            last_page_enc: Vec::new(),
            sample_rng_step: 1,
            last_inv_temp_bits: 0,
            sample_top_k: 40,
            sample_top_p: 0.95,
            sample_min_p: 0.05,
        })
    }

    pub fn invalidate_graphs(&mut self) {
        self.decode_graphs.clear();
        self.last_page_ids.clear();
        self.last_res2_ids.clear();
        self.last_page_enc.clear();
    }

    pub fn pos_dev(&self) -> &DeviceBuf {
        &self.scratch.pos_dev
    }

    pub fn set_sampling_filter(
        &mut self,
        top_k: Option<i32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
    ) {
        self.sample_top_k = top_k.unwrap_or(40).max(0);
        self.sample_top_p = top_p
            .filter(|v| v.is_finite())
            .unwrap_or(0.95)
            .clamp(0.0, 1.0);
        self.sample_min_p = min_p
            .filter(|v| v.is_finite())
            .unwrap_or(0.05)
            .clamp(0.0, 1.0);
    }

    fn upload_sample_params(&mut self, temperature: f32) -> Result<()> {
        self.upload_sample_params_with_filter(
            temperature,
            self.sample_top_k,
            self.sample_top_p,
            self.sample_min_p,
        )
    }

    pub fn upload_sample_params_with_filter(
        &mut self,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
    ) -> Result<()> {
        let inv_temp = if temperature.is_finite() && temperature > 0.0 {
            1.0f32 / temperature
        } else {
            0.0f32
        };
        let top_p = if top_p.is_finite() {
            top_p.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let min_p = if min_p.is_finite() {
            min_p.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let inv_bits = inv_temp.to_bits();
        if inv_bits == 0 && self.last_inv_temp_bits == 0 {
            return Ok(());
        }
        let seed = if inv_bits == 0 {
            0u64
        } else {
            self.sample_rng_step = self.sample_rng_step.wrapping_add(1);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9e37_79b9_7f4a_7c15);
            nanos ^ self.sample_rng_step.wrapping_mul(0xbf58_476d_1ce4_e5b9)
        };
        let off = self.scratch.pinned_io.as_slice().len() - 32;
        {
            let p = self.scratch.pinned_io.as_mut_slice();
            p[off..off + 4].copy_from_slice(&inv_temp.to_le_bytes());
            p[off + 4..off + 8].copy_from_slice(&min_p.to_le_bytes());
            p[off + 8..off + 12].copy_from_slice(&top_p.to_le_bytes());
            p[off + 12..off + 16].copy_from_slice(&top_k.max(0).to_le_bytes());
            p[off + 16..off + 24].copy_from_slice(&seed.to_le_bytes());
            p[off + 24..off + 28].copy_from_slice(&0u32.to_le_bytes());
            p[off + 28..off + 32].copy_from_slice(&0u32.to_le_bytes());
        }
        self.scratch.sample_params_dev.copy_range_h2d_async(
            0,
            &self.scratch.pinned_io.as_slice()[off..off + 32],
            &self.stream,
        )?;
        self.last_inv_temp_bits = inv_bits;
        Ok(())
    }

    /// Upload per-row GPU `top_k / top_p / min_p` sampling parameters (`per_row = 1` in `sample_topkp_f32_kernel`).
    /// Eliminates 800 KiB/row D2H logits copy + 200K CPU sort on sampled (`temp > 0`) continuous batches!
    fn upload_sample_params_batch(&mut self, sampling: &[(f32, i32, f32, f32)]) -> Result<()> {
        let rows = sampling.len().min(MAX_BATCH_DECODE);
        let any_temp = sampling
            .iter()
            .take(rows)
            .any(|&(t, _, _, _)| t.is_finite() && t > 0.0);
        if !any_temp && self.last_inv_temp_bits == 0 {
            return Ok(());
        }
        let byte_len = rows * 32;
        let off = self.scratch.pinned_io.as_slice().len() - MAX_BATCH_DECODE * 32;
        let base_nanos = if any_temp {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9e37_79b9_7f4a_7c15)
        } else {
            0u64
        };
        {
            let p = self.scratch.pinned_io.as_mut_slice();
            for (r, &(temp, top_k, top_p, min_p)) in sampling.iter().enumerate().take(rows) {
                let is_sampled = temp.is_finite() && temp > 0.0;
                let inv_temp = if is_sampled { 1.0f32 / temp } else { 0.0f32 };
                let eff_top_p = if top_p.is_finite() {
                    top_p.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let eff_min_p = if min_p.is_finite() {
                    min_p.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let eff_top_k = top_k.max(0);
                let seed = if is_sampled {
                    self.sample_rng_step = self.sample_rng_step.wrapping_add(1);
                    base_nanos ^ self.sample_rng_step.wrapping_mul(0xbf58_476d_1ce4_e5b9)
                } else {
                    0u64
                };
                let dst = off + r * 32;
                p[dst..dst + 4].copy_from_slice(&inv_temp.to_le_bytes());
                p[dst + 4..dst + 8].copy_from_slice(&eff_min_p.to_le_bytes());
                p[dst + 8..dst + 12].copy_from_slice(&eff_top_p.to_le_bytes());
                p[dst + 12..dst + 16].copy_from_slice(&eff_top_k.to_le_bytes());
                p[dst + 16..dst + 24].copy_from_slice(&seed.to_le_bytes());
                p[dst + 24..dst + 28].copy_from_slice(&(any_temp as u32).to_le_bytes());
                p[dst + 28..dst + 32].copy_from_slice(&0u32.to_le_bytes());
            }
        }
        self.scratch.sample_params_dev.copy_range_h2d_async(
            0,
            &self.scratch.pinned_io.as_slice()[off..off + byte_len],
            &self.stream,
        )?;
        // Force next single-row call to clear `per_row = 0` when per-row mode was used
        self.last_inv_temp_bits = if any_temp { u32::MAX } else { 0 };
        Ok(())
    }

    fn upload_step_meta(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_ids: &[u32],
        res2_page_ids: &[u32],
        page_encodings: &[u8],
    ) -> Result<()> {
        self.upload_step_meta_ring(0, tokens, pos0, page_ids, res2_page_ids, page_encodings)
    }

    fn upload_step_meta_ring(
        &mut self,
        ring_slot: usize,
        tokens: &[u32],
        pos0: usize,
        page_ids: &[u32],
        res2_page_ids: &[u32],
        page_encodings: &[u8],
    ) -> Result<()> {
        let rows = tokens.len();
        let st = &self.stream;
        // 16-slot pinned ring [0..4096] (256 B/slot = 32 tok + 32 pos) for zero-sync pipelined prefill H2D DMA!
        let base = (ring_slot & 15) * (MAX_EXEC_ROWS * 8);
        {
            let p = self.scratch.pinned_io.as_mut_slice();
            for (i, &t) in tokens.iter().enumerate() {
                let toff = base + i * 4;
                p[toff..toff + 4].copy_from_slice(&(t as i32).to_le_bytes());
                let poff = base + rows * 4 + i * 4;
                p[poff..poff + 4].copy_from_slice(&((pos0 + i) as i32).to_le_bytes());
            }
        }
        let p = self.scratch.pinned_io.as_slice();
        self.scratch
            .tok_dev
            .copy_from_host_async(&p[base..base + rows * 4], st)?;
        self.scratch
            .pos_dev
            .copy_from_host_async(&p[base + rows * 4..base + rows * 8], st)?;

        // Dirty-checked pinned page-table DMA starting at offset 4096 (disjoint from the 16-slot tok/pos ring!)
        const PAGE_TBL_BASE: usize = 16 * MAX_EXEC_ROWS * 8;
        if !page_ids.is_empty() && self.last_page_ids.as_slice() != page_ids {
            let byte_len = page_ids.len() * 4;
            let pid_bytes =
                unsafe { std::slice::from_raw_parts(page_ids.as_ptr() as *const u8, byte_len) };
            let off = PAGE_TBL_BASE;
            if off + byte_len <= self.scratch.pinned_io.as_slice().len() {
                self.scratch.pinned_io.as_mut_slice()[off..off + byte_len]
                    .copy_from_slice(pid_bytes);
                self.scratch.page_ids_dev.copy_from_host_async(
                    &self.scratch.pinned_io.as_slice()[off..off + byte_len],
                    st,
                )?;
            } else {
                self.scratch
                    .page_ids_dev
                    .copy_from_host_async(pid_bytes, st)?;
            }
            self.last_page_ids.clear();
            self.last_page_ids.extend_from_slice(page_ids);
        }
        if !res2_page_ids.is_empty() && self.last_res2_ids.as_slice() != res2_page_ids {
            let byte_len = res2_page_ids.len() * 4;
            let rid_bytes = unsafe {
                std::slice::from_raw_parts(res2_page_ids.as_ptr() as *const u8, byte_len)
            };
            let off = PAGE_TBL_BASE + page_ids.len() * 4;
            if off + byte_len <= self.scratch.pinned_io.as_slice().len() {
                self.scratch.pinned_io.as_mut_slice()[off..off + byte_len]
                    .copy_from_slice(rid_bytes);
                self.scratch.res2_ids_dev.copy_from_host_async(
                    &self.scratch.pinned_io.as_slice()[off..off + byte_len],
                    st,
                )?;
            } else {
                self.scratch
                    .res2_ids_dev
                    .copy_from_host_async(rid_bytes, st)?;
            }
            self.last_res2_ids.clear();
            self.last_res2_ids.extend_from_slice(res2_page_ids);
        }
        if !page_encodings.is_empty() && self.last_page_enc.as_slice() != page_encodings {
            let byte_len = page_encodings.len();
            let off = PAGE_TBL_BASE + page_ids.len() * 4 + res2_page_ids.len() * 4;
            if off + byte_len <= self.scratch.pinned_io.as_slice().len() {
                self.scratch.pinned_io.as_mut_slice()[off..off + byte_len]
                    .copy_from_slice(page_encodings);
                self.scratch.page_enc_dev.copy_from_host_async(
                    &self.scratch.pinned_io.as_slice()[off..off + byte_len],
                    st,
                )?;
            } else {
                self.scratch
                    .page_enc_dev
                    .copy_from_host_async(page_encodings, st)?;
            }
            self.last_page_enc.clear();
            self.last_page_enc.extend_from_slice(page_encodings);
        }
        Ok(())
    }

    /// Ultra-fast CUDA-Graph-accelerated single-token greedy decode!
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_greedy_graph(
        &mut self,
        token: u32,
        pos: usize,
        micro: &mut SlotMicroGpu,
        arena: &mut PagedKvArenaGpu,
        page_ids: &[u32],
        res2_page_ids: &[u32],
        page_encodings: &[u8],
        overlay_layer_ptrs: Option<&[&DeviceBuf]>,
        mode: LoopScheduleMode,
        dflash2: Option<(&mut Dflash2Runtime, usize)>,
    ) -> Result<u32> {
        self.decode_step_sampled_graph(
            token,
            pos,
            micro,
            arena,
            page_ids,
            res2_page_ids,
            page_encodings,
            overlay_layer_ptrs,
            mode,
            0.0,
            dflash2,
        )
    }

    /// Ultra-fast CUDA-Graph-accelerated single-token decode (exact greedy when `temperature <= 0`,
    /// exact GPU Gumbel-Max when `temperature > 0` — ONE `cudaGraphLaunch` + 4B D2H!).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_sampled_graph(
        &mut self,
        token: u32,
        pos: usize,
        micro: &mut SlotMicroGpu,
        arena: &mut PagedKvArenaGpu,
        page_ids: &[u32],
        res2_page_ids: &[u32],
        page_encodings: &[u8],
        overlay_layer_ptrs: Option<&[&DeviceBuf]>,
        mode: LoopScheduleMode,
        temperature: f32,
        dflash2: Option<(&mut Dflash2Runtime, usize)>,
    ) -> Result<u32> {
        validate_loop_mode(mode, false)?;
        self.upload_step_meta(&[token], pos, page_ids, res2_page_ids, page_encodings)?;
        self.upload_sample_params(temperature)?;

        let effective_passes = match mode {
            LoopScheduleMode::Exact | LoopScheduleMode::Contrastive { .. } => {
                self.weights.geo.loop_passes
            }
            LoopScheduleMode::Passes(p) => p.clamp(1, self.weights.geo.loop_passes),
        };
        let alpha_bits = match mode {
            LoopScheduleMode::Contrastive { alpha } => alpha.to_bits(),
            _ => 0,
        };
        let overlay_key = overlay_layer_ptrs
            .and_then(|v| v.first().map(|b| b.device_addr()))
            .unwrap_or(0);
        let tap_capture = dflash2.as_ref().map(|(df, _)| {
            let tl = df.target_layers();
            (df.tap_buf.as_ptr() as *mut f32, [tl[0], tl[1], tl[2]])
        });
        let tap_addr = dflash2
            .as_ref()
            .map(|(df, _)| df.tap_buf.device_addr())
            .unwrap_or(0);
        let key = GraphKey {
            rows: 1,
            batch_page_stride: 0,
            micro_addr: micro.identity_key(),
            arena_addr: arena.fp8_pool.device_addr(),
            overlay_key,
            tap_addr,
            passes: effective_passes,
            contrastive_alpha_bits: alpha_bits,
            compute_logits: true,
        };

        if let Some(graph) = self.decode_graphs.get(&key) {
            graph.launch(&self.stream)?;
            self.graph_replays += 1;
        } else {
            // Capture the entire 48-visit forward + LM head + GPU argmax into a CUDA Graph!
            self.stream.sync()?;
            if self.decode_graphs.len() >= MAX_DECODE_GRAPHS {
                self.decode_graphs.clear();
            }
            let capture = StreamCaptureGuard::begin(&self.stream)?;
            KernelCtx {
                weights: &self.weights,
                stream: &self.stream,
                scratch: &mut self.scratch,
                swa_idx_of_visit: &self.swa_idx_of_visit,
            }
            .launch_forward_kernels(
                1,
                ForwardTarget::Single(micro),
                arena,
                overlay_layer_ptrs,
                mode,
                true,
                false,
                true,
                tap_capture,
            )?;
            let graph = capture.finish()?;
            graph.launch(&self.stream)?;
            self.decode_graphs.insert(key, graph);
            self.graph_captures += 1;
        }

        if let Some((df, df_slot)) = dflash2 {
            df.commit_taps(df_slot, &self.scratch.pos_dev, 0, 1, pos, &self.stream)?;
        }

        self.scratch.argmax_dev.copy_range_d2h_async(
            0,
            &mut self.scratch.pinned_io.as_mut_slice()[..4],
            &self.stream,
        )?;
        self.stream.sync()?;
        let id = i32::from_le_bytes(self.scratch.pinned_io.as_slice()[..4].try_into().unwrap());
        if id < 0 || (id as usize) >= self.weights.geo.unpadded_vocab {
            bail!(
                "GPU sampler returned out-of-range token id {id} (vocab={})",
                self.weights.geo.unpadded_vocab
            );
        }
        Ok(id as u32)
    }

    /// CUDA-Graph-accelerated continuous-batch decode (AND batched DFlash2 speculative verify!)
    /// for `rows = 1..=16` across independent or multi-token-windowed sequences!
    /// When `dflash2` is `Some`, captures all 4 target taps for every row into `dflash2.tap_buf`!
    #[allow(clippy::too_many_arguments)]
    pub fn decode_batch_step(
        &mut self,
        items: &[BatchDecodeItem<'_>],
        temperatures: &[f32],
        tables: &MicroSlotTables,
        arena: &mut PagedKvArenaGpu,
        overlay_layer_ptrs: Option<&[&DeviceBuf]>,
        mode: LoopScheduleMode,
        dflash2: Option<&Dflash2Runtime>,
    ) -> Result<Vec<u32>> {
        let sampling: Vec<(f32, i32, f32, f32)> = temperatures
            .iter()
            .map(|&t| (t, self.sample_top_k, self.sample_top_p, self.sample_min_p))
            .collect();
        self.decode_batch_step_with_sampling(
            items,
            &sampling,
            tables,
            arena,
            overlay_layer_ptrs,
            mode,
            dflash2,
        )
    }

    /// Same as [`Inkling2Executor::decode_batch_step`], accepting per-row `(temperature, top_k, top_p, min_p)`
    /// sampling parameters for heterogeneous continuous batches!
    #[allow(clippy::too_many_arguments)]
    pub fn decode_batch_step_with_sampling(
        &mut self,
        items: &[BatchDecodeItem<'_>],
        sampling: &[(f32, i32, f32, f32)],
        tables: &MicroSlotTables,
        arena: &mut PagedKvArenaGpu,
        overlay_layer_ptrs: Option<&[&DeviceBuf]>,
        mode: LoopScheduleMode,
        dflash2: Option<&Dflash2Runtime>,
    ) -> Result<Vec<u32>> {
        validate_loop_mode(mode, true)?;
        let rows = items.len();
        if rows == 0 || rows > MAX_BATCH_DECODE {
            bail!("decode_batch_step rows {rows} must be in 1..={MAX_BATCH_DECODE}");
        }
        if sampling.len() < rows {
            bail!(
                "decode_batch_step sampling params len {} < rows {rows}",
                sampling.len()
            );
        }
        let max_pages_needed = items
            .iter()
            .map(|it| it.page_ids.len().max(1))
            .max()
            .unwrap_or(1);
        if max_pages_needed > self.scratch.batch_page_cap_stride {
            bail!(
                "batch sequence needs {} KV pages > cap {}",
                max_pages_needed,
                self.scratch.batch_page_cap_stride
            );
        }
        let batch_page_stride = if max_pages_needed <= 64 {
            64
        } else if max_pages_needed <= 256 {
            256
        } else if max_pages_needed <= 1024 {
            1024
        } else {
            self.scratch.batch_page_cap_stride
        }
        .min(self.scratch.batch_page_cap_stride);

        // Stage tokens, positions, micro-slot indices, and per-row paged KV tables in pinned memory!
        let tok_bytes = rows * 4;
        let pos_off = tok_bytes;
        let slot_off = pos_off + rows * 4;
        let pid_off = slot_off + rows * 4;
        let pid_bytes = rows * batch_page_stride * 4;
        let rid_off = pid_off + pid_bytes;
        let rid_bytes = rows * batch_page_stride * 4;
        let enc_off = rid_off + rid_bytes;
        let enc_bytes = rows * batch_page_stride;

        {
            let p = self.scratch.batch_pinned_io.as_mut_slice();
            p[pid_off..enc_off + enc_bytes].fill(0);
            for (r, it) in items.iter().enumerate() {
                p[r * 4..(r + 1) * 4].copy_from_slice(&(it.token as i32).to_le_bytes());
                p[pos_off + r * 4..pos_off + (r + 1) * 4]
                    .copy_from_slice(&(it.pos as i32).to_le_bytes());
                p[slot_off + r * 4..slot_off + (r + 1) * 4]
                    .copy_from_slice(&(it.micro_idx as i32).to_le_bytes());

                let p_dst = pid_off + r * batch_page_stride * 4;
                if !it.page_ids.is_empty() {
                    let src = unsafe {
                        std::slice::from_raw_parts(
                            it.page_ids.as_ptr() as *const u8,
                            it.page_ids.len() * 4,
                        )
                    };
                    p[p_dst..p_dst + src.len()].copy_from_slice(src);
                }
                let r_dst = rid_off + r * batch_page_stride * 4;
                if !it.res2_page_ids.is_empty() {
                    let src = unsafe {
                        std::slice::from_raw_parts(
                            it.res2_page_ids.as_ptr() as *const u8,
                            it.res2_page_ids.len() * 4,
                        )
                    };
                    p[r_dst..r_dst + src.len()].copy_from_slice(src);
                }
                let e_dst = enc_off + r * batch_page_stride;
                if !it.page_encodings.is_empty() {
                    p[e_dst..e_dst + it.page_encodings.len()].copy_from_slice(it.page_encodings);
                }
            }
        }
        // Upload per-row GPU top-k/top-p/min-p sampling params (100% GPU sampling for heterogeneous batches!)
        self.upload_sample_params_batch(&sampling[..rows])?;
        {
            let p = self.scratch.batch_pinned_io.as_slice();
            let st = &self.stream;
            self.scratch
                .tok_dev
                .copy_from_host_async(&p[..tok_bytes], st)?;
            self.scratch
                .pos_dev
                .copy_from_host_async(&p[pos_off..pos_off + tok_bytes], st)?;
            self.scratch
                .batch_slots_dev
                .copy_from_host_async(&p[slot_off..slot_off + tok_bytes], st)?;
            self.scratch
                .batch_page_ids_dev
                .copy_from_host_async(&p[pid_off..pid_off + pid_bytes], st)?;
            self.scratch
                .batch_res2_ids_dev
                .copy_from_host_async(&p[rid_off..rid_off + rid_bytes], st)?;
            self.scratch
                .batch_page_enc_dev
                .copy_from_host_async(&p[enc_off..enc_off + enc_bytes], st)?;
        }

        let tap_capture = dflash2.map(|df| {
            let tl = df.target_layers();
            (df.tap_buf.as_ptr() as *mut f32, [tl[0], tl[1], tl[2]])
        });
        let tap_addr = dflash2.map(|df| df.tap_buf.device_addr()).unwrap_or(0);

        static PROFILE_BATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let profile_batch =
            *PROFILE_BATCH.get_or_init(|| std::env::var_os("BARBATOS_PROFILE_BATCH").is_some());

        if profile_batch {
            self.launch_forward_kernels(
                rows,
                ForwardTarget::Batch {
                    tables,
                    page_stride: batch_page_stride,
                },
                arena,
                overlay_layer_ptrs,
                mode,
                true,
                true,
                true,
                tap_capture,
            )?;
        } else {
            let effective_passes = match mode {
                LoopScheduleMode::Exact | LoopScheduleMode::Contrastive { .. } => {
                    self.weights.geo.loop_passes
                }
                LoopScheduleMode::Passes(p) => p.clamp(1, self.weights.geo.loop_passes),
            };
            let overlay_key = overlay_layer_ptrs
                .and_then(|v| v.first().map(|b| b.device_addr()))
                .unwrap_or(0);
            let key = GraphKey {
                rows,
                batch_page_stride,
                micro_addr: tables.identity_key(),
                arena_addr: arena.fp8_pool.device_addr(),
                overlay_key,
                tap_addr,
                passes: effective_passes,
                contrastive_alpha_bits: 0,
                compute_logits: true,
            };
            if let Some(graph) = self.decode_graphs.get(&key) {
                graph.launch(&self.stream)?;
                self.graph_replays += 1;
            } else {
                self.stream.sync()?;
                if self.decode_graphs.len() >= MAX_DECODE_GRAPHS {
                    self.decode_graphs.clear();
                }
                let capture = StreamCaptureGuard::begin(&self.stream)?;
                KernelCtx {
                    weights: &self.weights,
                    stream: &self.stream,
                    scratch: &mut self.scratch,
                    swa_idx_of_visit: &self.swa_idx_of_visit,
                }
                .launch_forward_kernels(
                    rows,
                    ForwardTarget::Batch {
                        tables,
                        page_stride: batch_page_stride,
                    },
                    arena,
                    overlay_layer_ptrs,
                    mode,
                    true,
                    true,
                    true,
                    tap_capture,
                )?;
                let graph = capture.finish()?;
                graph.launch(&self.stream)?;
                self.decode_graphs.insert(key, graph);
                self.graph_captures += 1;
            }
        }

        // Read back sampled/argmax IDs for ALL rows (only 4*B bytes D2H!)
        let byte_len = rows * 4;
        self.scratch.argmax_dev.copy_range_d2h_async(
            0,
            &mut self.scratch.pinned_io.as_mut_slice()[..byte_len],
            &self.stream,
        )?;
        self.stream.sync()?;

        let vocab = self.weights.geo.unpadded_vocab;
        let mut out = Vec::with_capacity(rows);
        {
            let p = self.scratch.pinned_io.as_slice();
            for r in 0..rows {
                let id = i32::from_le_bytes(p[r * 4..(r + 1) * 4].try_into().unwrap());
                if id < 0 || (id as usize) >= vocab {
                    bail!(
                        "GPU batch sampler returned out-of-range token id {id} at row {r} (vocab={vocab})"
                    );
                }
                out.push(id as u32);
            }
        }

        Ok(out)
    }

    /// CUDA-Graph-accelerated batched multi-token greedy verification (`DFlash2`).
    /// Runs `tokens` (`1..=MAX_VERIFY_LOGIT_ROWS`) in ONE captured CUDA Graph forward pass,
    /// optionally capturing all 4 target taps into `dflash2.tap_buf`, and returns
    /// GPU-argmaxed next tokens for EVERY row `0..tokens.len()`!
    #[allow(clippy::too_many_arguments)]
    pub fn verify_window_greedy(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        micro: &mut SlotMicroGpu,
        arena: &mut PagedKvArenaGpu,
        page_ids: &[u32],
        res2_page_ids: &[u32],
        page_encodings: &[u8],
        overlay_layer_ptrs: Option<&[&DeviceBuf]>,
        mode: LoopScheduleMode,
        dflash2: Option<&Dflash2Runtime>,
    ) -> Result<Vec<u32>> {
        self.verify_window_sampled(
            tokens,
            pos0,
            micro,
            arena,
            page_ids,
            res2_page_ids,
            page_encodings,
            overlay_layer_ptrs,
            mode,
            0.0,
            dflash2,
        )
    }

    /// CUDA-Graph-accelerated multi-token speculative verification (exact greedy when `temperature <= 0`,
    /// exact GPU Gumbel-Max when `temperature > 0` — lossless speculative sampling with 4*K bytes D2H!).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_window_sampled(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        micro: &mut SlotMicroGpu,
        arena: &mut PagedKvArenaGpu,
        page_ids: &[u32],
        res2_page_ids: &[u32],
        page_encodings: &[u8],
        overlay_layer_ptrs: Option<&[&DeviceBuf]>,
        mode: LoopScheduleMode,
        temperature: f32,
        dflash2: Option<&Dflash2Runtime>,
    ) -> Result<Vec<u32>> {
        validate_loop_mode(mode, true)?;
        let rows = tokens.len();
        let max_verify_rows = MAX_VERIFY_LOGIT_ROWS.min(MAX_VERIFY_CONV_ROWS);
        if rows == 0 || rows > max_verify_rows {
            bail!("verify_window_sampled rows {rows} must be in 1..={max_verify_rows}");
        }
        self.upload_step_meta(tokens, pos0, page_ids, res2_page_ids, page_encodings)?;
        self.upload_sample_params(temperature)?;

        let tap_capture = dflash2.map(|df| {
            let tl = df.target_layers();
            (df.tap_buf.as_ptr() as *mut f32, [tl[0], tl[1], tl[2]])
        });
        let tap_addr = dflash2.map(|df| df.tap_buf.device_addr()).unwrap_or(0);

        static PROFILE_VERIFY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let profile_verify =
            *PROFILE_VERIFY.get_or_init(|| std::env::var_os("BARBATOS_PROFILE_VERIFY").is_some());

        if profile_verify {
            self.launch_forward_kernels(
                rows,
                ForwardTarget::Single(micro),
                arena,
                overlay_layer_ptrs,
                mode,
                true,
                true,
                true,
                tap_capture,
            )?;
        } else {
            let effective_passes = match mode {
                LoopScheduleMode::Exact | LoopScheduleMode::Contrastive { .. } => {
                    self.weights.geo.loop_passes
                }
                LoopScheduleMode::Passes(p) => p.clamp(1, self.weights.geo.loop_passes),
            };
            let alpha_bits = match mode {
                LoopScheduleMode::Contrastive { alpha } => alpha.to_bits(),
                _ => 0,
            };
            let overlay_key = overlay_layer_ptrs
                .and_then(|v| v.first().map(|b| b.device_addr()))
                .unwrap_or(0);
            let key = GraphKey {
                rows,
                batch_page_stride: 0,
                micro_addr: micro.identity_key(),
                arena_addr: arena.fp8_pool.device_addr(),
                overlay_key,
                tap_addr,
                passes: effective_passes,
                contrastive_alpha_bits: alpha_bits,
                compute_logits: true,
            };
            if let Some(graph) = self.decode_graphs.get(&key) {
                graph.launch(&self.stream)?;
                self.graph_replays += 1;
            } else {
                self.stream.sync()?;
                if self.decode_graphs.len() >= MAX_DECODE_GRAPHS {
                    self.decode_graphs.clear();
                }
                let capture = StreamCaptureGuard::begin(&self.stream)?;
                KernelCtx {
                    weights: &self.weights,
                    stream: &self.stream,
                    scratch: &mut self.scratch,
                    swa_idx_of_visit: &self.swa_idx_of_visit,
                }
                .launch_forward_kernels(
                    rows,
                    ForwardTarget::Single(micro),
                    arena,
                    overlay_layer_ptrs,
                    mode,
                    true,
                    true,
                    true,
                    tap_capture,
                )?;
                let graph = capture.finish()?;
                graph.launch(&self.stream)?;
                self.decode_graphs.insert(key, graph);
                self.graph_captures += 1;
            }
        }

        let byte_len = rows * 4;
        self.scratch.argmax_dev.copy_range_d2h_async(
            0,
            &mut self.scratch.pinned_io.as_mut_slice()[..byte_len],
            &self.stream,
        )?;
        self.stream.sync()?;

        let vocab = self.weights.geo.unpadded_vocab;
        let p = self.scratch.pinned_io.as_slice();
        let mut out = Vec::with_capacity(rows);
        for i in 0..rows {
            let id = i32::from_le_bytes(p[i * 4..(i + 1) * 4].try_into().unwrap());
            if id < 0 || (id as usize) >= vocab {
                bail!(
                    "GPU verify sampler returned out-of-range token id {id} at row {i} (vocab={vocab})"
                );
            }
            out.push(id as u32);
        }
        Ok(out)
    }

    /// Runs a chunk of `tokens` starting at sequence position `pos0`, returning full `[unpadded_vocab]`
    /// FP32 logits for the last token when `compute_logits` is true (used for prefill & temperature > 0).
    /// When `dflash2` is `Some`, captures and commits target feature taps for EVERY prefilled chunk!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_chunk(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        micro: &mut SlotMicroGpu,
        arena: &mut PagedKvArenaGpu,
        page_ids: &[u32],
        res2_page_ids: &[u32],
        page_encodings: &[u8],
        overlay_layer_ptrs: Option<&[&DeviceBuf]>,
        mode: LoopScheduleMode,
        compute_logits: bool,
        mut dflash2: Option<(&mut Dflash2Runtime, usize)>,
    ) -> Result<Option<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        validate_loop_mode(mode, false)?;
        let swa_window = self.weights.geo.sliding_window;
        if micro.swa_cap <= swa_window {
            bail!(
                "SlotMicroGpu swa_cap ({}) must be strictly greater than sliding_window ({swa_window})",
                micro.swa_cap
            );
        }
        let chunk_cap = MAX_EXEC_ROWS.min(micro.swa_cap.saturating_sub(swa_window).max(1));
        let mut off = 0usize;
        let mut chunk_idx = 0usize;
        let mut last_logits = None;
        let mut synced_at_end = false;
        while off < tokens.len() {
            let rem = tokens.len() - off;
            let n_chunks = rem.div_ceil(chunk_cap);
            let take = rem.div_ceil(n_chunks);
            let is_last_chunk = off + take == tokens.len();
            let want_logits = compute_logits && is_last_chunk;
            // Sync only when wrapping the 16-slot pinned tok/pos ring!
            if chunk_idx > 0 && (chunk_idx & 15) == 0 {
                self.stream.sync()?;
            }
            self.upload_step_meta_ring(
                chunk_idx & 15,
                &tokens[off..off + take],
                pos0 + off,
                page_ids,
                res2_page_ids,
                page_encodings,
            )?;
            let tap_capture = if is_last_chunk {
                dflash2.as_ref().map(|(df, _)| {
                    let tl = df.target_layers();
                    (df.tap_buf.as_ptr() as *mut f32, [tl[0], tl[1], tl[2]])
                })
            } else {
                None
            };

            // Prefill chunks (up to chunk_cap <= MAX_EXEC_ROWS) run asynchronously on stream without CUDA Graph capture:
            // ~2ms CPU launch is completely hidden behind GPU work and avoids ~1000ms cudaGraphInstantiate!
            self.launch_forward_kernels(
                take,
                ForwardTarget::Single(micro),
                arena,
                overlay_layer_ptrs,
                mode,
                want_logits,
                false,
                false,
                tap_capture,
            )?;
            if is_last_chunk {
                if let Some((ref mut df, df_slot)) = dflash2 {
                    // Only commit up to the last 512 tokens of a large prefill chunk (DFlash2 only needs recent context!)
                    let df_rows = take.min(512);
                    let df_row0 = take - df_rows;
                    df.commit_taps(
                        df_slot,
                        &self.scratch.pos_dev,
                        df_row0,
                        df_rows,
                        pos0 + off + df_row0,
                        &self.stream,
                    )?;
                }
            }
            if want_logits {
                let vocab = self.weights.geo.unpadded_vocab;
                let bytes = vocab * 4;
                self.scratch.logits.copy_range_d2h_async(
                    0,
                    &mut self.scratch.pinned_logits.as_mut_slice()[..bytes],
                    &self.stream,
                )?;
                self.stream.sync()?;
                let slice_f32: &[f32] = unsafe {
                    std::slice::from_raw_parts(
                        self.scratch.pinned_logits.as_slice().as_ptr() as *const f32,
                        vocab,
                    )
                };
                last_logits = Some(slice_f32.to_vec());
                synced_at_end = true;
            }
            off += take;
            chunk_idx += 1;
        }
        if !synced_at_end {
            self.stream.sync()?;
        }
        Ok(last_logits)
    }

    /// Pure device-only kernel sequence (graph-capturable: zero host allocations or syncs!).
    #[allow(clippy::too_many_arguments)]
    fn launch_forward_kernels(
        &mut self,
        rows: usize,
        target: ForwardTarget<'_>,
        arena: &mut PagedKvArenaGpu,
        overlay_layer_ptrs: Option<&[&DeviceBuf]>,
        mode: LoopScheduleMode,
        compute_logits: bool,
        all_rows_logits: bool,
        compute_argmax: bool,
        tap_capture: Option<(*mut f32, [usize; 3])>,
    ) -> Result<()> {
        KernelCtx {
            weights: &self.weights,
            stream: &self.stream,
            scratch: &mut self.scratch,
            swa_idx_of_visit: &self.swa_idx_of_visit,
        }
        .launch_forward_kernels(
            rows,
            target,
            arena,
            overlay_layer_ptrs,
            mode,
            compute_logits,
            all_rows_logits,
            compute_argmax,
            tap_capture,
        )
    }

    pub fn compact_page_to_residual_async(
        &self,
        arena: &mut PagedKvArenaGpu,
        fp8_page_id: u32,
        res2_page_id: u32,
    ) -> Result<()> {
        barbatos_cuda_sys::residual_compact_page(
            &arena.fp8_pool,
            fp8_page_id,
            &mut arena.res2_pool,
            res2_page_id,
            &self.stream,
        )?;
        Ok(())
    }

    pub fn compact_page_to_residual(
        &self,
        arena: &mut PagedKvArenaGpu,
        fp8_page_id: u32,
        res2_page_id: u32,
    ) -> Result<()> {
        self.compact_page_to_residual_async(arena, fp8_page_id, res2_page_id)?;
        self.stream.sync()?;
        Ok(())
    }
}

struct KernelCtx<'a> {
    weights: &'a Inkling2Weights,
    stream: &'a CudaStream,
    scratch: &'a mut ExecScratch,
    swa_idx_of_visit: &'a [usize],
}

impl KernelCtx<'_> {
    #[allow(clippy::too_many_arguments)]
    fn launch_forward_kernels(
        &mut self,
        rows: usize,
        mut target: ForwardTarget<'_>,
        arena: &mut PagedKvArenaGpu,
        overlay_layer_ptrs: Option<&[&DeviceBuf]>,
        mode: LoopScheduleMode,
        compute_logits: bool,
        all_rows_logits: bool,
        compute_argmax: bool,
        tap_capture: Option<(*mut f32, [usize; 3])>,
    ) -> Result<()> {
        validate_loop_mode(mode, all_rows_logits)?;
        let g = &self.weights.geo;
        let e = g.n_embd;
        let re_floats = rows * e;
        let st = self.stream.raw();

        static PROFILE_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static PROFILE_VERIFY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static PROFILE_BATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static PROFILE_PREFILL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let is_batch_target = matches!(target, ForwardTarget::Batch { .. });
        let do_profile = (rows == 1
            && !compute_argmax
            && *PROFILE_ENABLED.get_or_init(|| std::env::var_os("BARBATOS_PROFILE").is_some()))
            || (!is_batch_target
                && rows > 1
                && compute_argmax
                && *PROFILE_VERIFY
                    .get_or_init(|| std::env::var_os("BARBATOS_PROFILE_VERIFY").is_some()))
            || (!is_batch_target
                && rows > 1
                && !compute_argmax
                && *PROFILE_PREFILL
                    .get_or_init(|| std::env::var_os("BARBATOS_PROFILE_PREFILL").is_some()))
            || (is_batch_target
                && *PROFILE_BATCH
                    .get_or_init(|| std::env::var_os("BARBATOS_PROFILE_BATCH").is_some()));
        let stream = self.stream;
        let mut prof_events: Vec<(usize, CudaEvent)> = Vec::new();
        let mut rec_ev = |bucket: usize| {
            if do_profile {
                if let Ok(ev) = CudaEvent::new() {
                    if ev.record(stream).is_ok() {
                        prof_events.push((bucket, ev));
                    }
                }
            }
        };
        rec_ev(99); // start timestamp

        // 1. Embedding + RMSNorm -> role[BUF_X0]
        check(unsafe {
            ffi::barbatos_embed_rmsnorm_bf16(
                self.weights.token_embd.as_ptr() as *const u16,
                self.weights.token_embd_norm.as_ptr() as *const f32,
                self.scratch.tok_dev.as_ptr() as *const i32,
                self.scratch.role[BUF_X0].as_mut_ptr() as *mut f32,
                rows as i32,
                e as i32,
                g.rms_eps,
                st,
            )
        })?;

        let effective_passes = match mode {
            LoopScheduleMode::Exact | LoopScheduleMode::Contrastive { .. } => g.loop_passes,
            LoopScheduleMode::Passes(p) => p.clamp(1, g.loop_passes),
        };
        let contrastive_alpha = match mode {
            LoopScheduleMode::Contrastive { alpha } => Some(alpha),
            _ => None,
        };

        let mut blocks: Vec<usize> = Vec::with_capacity(6);
        let mut pre_blocks: Vec<usize> = Vec::with_capacity(6);
        let mut hid = BUF_X0;
        let mid_buf = |pass: usize| if pass % 2 == 1 { BUF_I12B } else { BUF_I12A };

        let active_visits: Vec<usize> = g
            .visits
            .iter()
            .filter(|v| {
                v.layer < g.loop_start || v.layer >= g.loop_end || v.pass < effective_passes
            })
            .map(|v| v.visit_idx)
            .collect();

        let mut captured_early_logits = false;

        for (step_idx, &vi) in active_visits.iter().enumerate() {
            let v = g.visits[vi];
            let l = v.layer;
            let lw = &self.weights.layers[l];

            // DFlash2 target feature tap capture: copy visit input hidden state `role[hid]` for visits 5, 23, 41!
            // On large prefill chunks (>512 rows), slice to only the last 512 rows that commit_taps reads (7x less copy!).
            if let Some((tap_ptr, tap_visits)) = tap_capture {
                let tap_row0 = rows.saturating_sub(512);
                let tap_rows = rows - tap_row0;
                let tap_bytes = tap_rows * e * 4;
                for (slot_k, &tv) in tap_visits.iter().enumerate() {
                    if vi == tv {
                        let dst = unsafe {
                            tap_ptr.add((slot_k * MAX_EXEC_ROWS + tap_row0) * e)
                                as *mut std::ffi::c_void
                        };
                        let src = unsafe {
                            (self.scratch.role[hid].as_ptr() as *const f32).add(tap_row0 * e)
                                as *const std::ffi::c_void
                        };
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(dst, src, tap_bytes, st)
                        })?;
                    }
                }
            }

            if l == g.loop_start {
                if v.pass == 0 {
                    pre_blocks = blocks.clone();
                } else {
                    blocks = pre_blocks.clone();
                }
            }

            let nx_visit = active_visits.get(step_idx + 1).map(|&ni| g.visits[ni]);
            let out_buf = if let Some(nx) = nx_visit {
                if nx.layer == g.loop_start {
                    if nx.pass == 0 {
                        BUF_PRE
                    } else {
                        BUF_BANKOUT
                    }
                } else if nx.layer == g.loop_start + g.attn_res_block_size {
                    mid_buf(nx.pass)
                } else if nx.layer == g.loop_end {
                    BUF_I18
                } else if hid == BUF_H0 {
                    BUF_H1
                } else {
                    BUF_H0
                }
            } else if hid == BUF_H0 {
                BUF_H1
            } else {
                BUF_H0
            };

            let has_msgs = v.pass > 0;
            let n_in = if lw.is_full { 3 } else { 1 };
            let mut mix_ptrs = [std::ptr::null::<f32>(); 6];
            for (bi, &b_idx) in blocks.iter().enumerate() {
                mix_ptrs[bi] = self.scratch.role[b_idx].as_ptr() as *const f32;
            }
            mix_ptrs[blocks.len()] = self.scratch.role[hid].as_ptr() as *const f32;
            let n_states = blocks.len() + 1;

            let q_norm_w = if lw.is_full {
                lw.attn_q_norm.as_ref().unwrap()
            } else {
                lw.attn_norm.as_ref().unwrap()
            };
            let k_norm_w = if lw.is_full {
                lw.attn_k_norm.as_ref().unwrap()
            } else {
                lw.attn_norm.as_ref().unwrap()
            };
            let v_norm_w = if lw.is_full {
                lw.attn_v_norm.as_ref().unwrap()
            } else {
                lw.attn_norm.as_ref().unwrap()
            };

            if !has_msgs && l > 0 {
                // Multi-row super-kernel fusing attnres_mix + rmsnorm + Q8_1 quantization in ONE launch!
                check(unsafe {
                    ffi::barbatos_attnres_rmsnorm_q8_1row(
                        mix_ptrs.as_ptr(),
                        n_states as i32,
                        lw.attn_res_query.as_ref().unwrap().as_ptr() as *const f32,
                        n_in,
                        q_norm_w.as_ptr() as *const f32,
                        k_norm_w.as_ptr() as *const f32,
                        v_norm_w.as_ptr() as *const f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        rows as i32,
                        e as i32,
                        g.rms_eps,
                        st,
                    )
                })?;
            } else if has_msgs {
                // Multi-row looped super-kernel: msg_mix + attn_mix + ctrl_pair_norm_3x in ONE launch!
                let bank0 = self.scratch.role[mid_buf(v.pass - 1)].as_ptr() as *const f32;
                let bank1 = self.scratch.role[BUF_BANKOUT].as_ptr() as *const f32;
                let ctrl = lw.loop_ctrl.as_ref().unwrap();
                let dest_distinct = if lw.is_full { 1 } else { 0 };
                check(unsafe {
                    ffi::barbatos_loop_pre_ctrl_1row(
                        bank0,
                        bank1,
                        ctrl.msg_query.as_ptr() as *const f32,
                        mix_ptrs.as_ptr(),
                        n_states as i32,
                        lw.attn_res_query.as_ref().unwrap().as_ptr() as *const f32,
                        n_in,
                        self.scratch.msgs.as_mut_ptr() as *mut f32,
                        self.scratch.mix.as_mut_ptr() as *mut f32,
                        self.scratch.ctrl_pair.as_mut_ptr() as *mut f32,
                        rows as i32,
                        e as i32,
                        g.rms_eps,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_ctrl_down_bf16(
                        ctrl.down[0].as_ptr() as *const u16,
                        ctrl.down[1].as_ptr() as *const u16,
                        ctrl.down[2].as_ptr() as *const u16,
                        self.scratch.ctrl_pair.as_ptr() as *const f32,
                        self.scratch.ctrl_z.as_mut_ptr() as *mut f32,
                        3,
                        rows as i32,
                        g.gate_rank as i32,
                        (2 * e) as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_ctrl_gfb_3x_bf16(
                        self.scratch.mix.as_ptr() as *const f32,
                        dest_distinct,
                        self.scratch.msgs.as_ptr() as *const f32,
                        self.scratch.ctrl_z.as_ptr() as *const f32,
                        ctrl.gain[0].as_ptr() as *const u16,
                        ctrl.forget[0].as_ptr() as *const u16,
                        ctrl.gain[1].as_ptr() as *const u16,
                        ctrl.forget[1].as_ptr() as *const u16,
                        ctrl.gain[2].as_ptr() as *const u16,
                        ctrl.forget[2].as_ptr() as *const u16,
                        self.scratch.ctrl_g.as_mut_ptr() as *mut f32,
                        rows as i32,
                        e as i32,
                        g.gate_rank as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_rmsnorm_multi_f32(
                        self.scratch.ctrl_g.as_ptr() as *const f32,
                        q_norm_w.as_ptr() as *const f32,
                        k_norm_w.as_ptr() as *const f32,
                        v_norm_w.as_ptr() as *const f32,
                        std::ptr::null_mut(),
                        self.scratch.q8_act.as_mut_ptr(),
                        3,
                        rows as i32,
                        e as i32,
                        g.rms_eps,
                        st,
                    )
                })?;
            } else {
                // Layer 0 (!has_msgs): no attnres_mix; normalize role[hid] directly into q8_act!
                check(unsafe {
                    ffi::barbatos_rmsnorm_multi_f32(
                        self.scratch.role[hid].as_ptr() as *const f32,
                        q_norm_w.as_ptr() as *const f32,
                        k_norm_w.as_ptr() as *const f32,
                        v_norm_w.as_ptr() as *const f32,
                        std::ptr::null_mut(),
                        self.scratch.q8_act.as_mut_ptr(),
                        n_in,
                        rows as i32,
                        e as i32,
                        g.rms_eps,
                        st,
                    )
                })?;
            }

            rec_ev(0); // ctrl+mix
            let distinct_kv = lw.is_full || has_msgs;
            let q8_slot_bytes = rows * (e / 32) * 48;
            let xq_q8 = self.scratch.q8_act.as_ptr();
            let xk_q8 =
                unsafe { (xq_q8 as *const u8).add(q8_slot_bytes) as *const std::ffi::c_void };
            let xv_q8 =
                unsafe { (xq_q8 as *const u8).add(2 * q8_slot_bytes) as *const std::ffi::c_void };

            // Q, K, V are ALREADY Q8_1-quantized in q8_act[0..3]! Zero quantize launches!
            if !distinct_kv {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                        lw.attn_q.as_ptr(),
                        self.scratch.yq.as_mut_ptr() as *mut f32,
                        3072,
                        lw.attn_rel.as_ptr(),
                        self.scratch.yr.as_mut_ptr() as *mut f32,
                        384,
                        lw.attn_gate.as_ptr(),
                        self.scratch.ygate.as_mut_ptr() as *mut f32,
                        3072,
                        lw.attn_sink.as_ptr(),
                        self.scratch.ysink.as_mut_ptr() as *mut f32,
                        24,
                        lw.attn_k.as_ptr(),
                        self.scratch.yk.as_mut_ptr() as *mut f32,
                        1024,
                        lw.attn_v.as_ptr(),
                        self.scratch.yv.as_mut_ptr() as *mut f32,
                        1024,
                        xq_q8,
                        rows as i32,
                        e as i32,
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                        lw.attn_q.as_ptr(),
                        self.scratch.yq.as_mut_ptr() as *mut f32,
                        3072,
                        lw.attn_rel.as_ptr(),
                        self.scratch.yr.as_mut_ptr() as *mut f32,
                        384,
                        lw.attn_gate.as_ptr(),
                        self.scratch.ygate.as_mut_ptr() as *mut f32,
                        3072,
                        lw.attn_sink.as_ptr(),
                        self.scratch.ysink.as_mut_ptr() as *mut f32,
                        24,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        xq_q8,
                        rows as i32,
                        e as i32,
                        st,
                    )
                })?;
                if lw.is_full {
                    check(unsafe {
                        ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                            lw.attn_k.as_ptr(),
                            self.scratch.yk.as_mut_ptr() as *mut f32,
                            1024,
                            lw.attn_k_conv_proj.as_ref().unwrap().as_ptr(),
                            self.scratch.yk_taps.as_mut_ptr() as *mut f32,
                            32,
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            0,
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            0,
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            0,
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            0,
                            xk_q8,
                            rows as i32,
                            e as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                            lw.attn_v.as_ptr(),
                            self.scratch.yv.as_mut_ptr() as *mut f32,
                            1024,
                            lw.attn_v_conv_proj.as_ref().unwrap().as_ptr(),
                            self.scratch.yv_taps.as_mut_ptr() as *mut f32,
                            32,
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            0,
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            0,
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            0,
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            0,
                            xv_q8,
                            rows as i32,
                            e as i32,
                            st,
                        )
                    })?;
                } else {
                    check(unsafe {
                        ffi::barbatos_q8_0_soa_gemm_preq_f32(
                            lw.attn_k.as_ptr(),
                            xk_q8,
                            self.scratch.yk.as_mut_ptr() as *mut f32,
                            rows as i32,
                            1024,
                            e as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_q8_0_soa_gemm_preq_f32(
                            lw.attn_v.as_ptr(),
                            xv_q8,
                            self.scratch.yv.as_mut_ptr() as *mut f32,
                            rows as i32,
                            1024,
                            e as i32,
                            st,
                        )
                    })?;
                }
            }
            rec_ev(1); // attn_proj

            if lw.is_full {
                let fv = v.full_visit_idx.unwrap();
                let anc = v.anchor_full_visit_idx.map(|x| x as i32).unwrap_or(-1);
                let res_slot = if (1..=4).contains(&fv) {
                    (fv - 1) as i32
                } else {
                    -1
                };
                match &mut target {
                    ForwardTarget::Single(micro) => {
                        check(unsafe {
                            ffi::barbatos_attn_prep_and_store(
                                self.scratch.yq.as_ptr() as *const f32,
                                self.scratch.yr.as_ptr() as *const f32,
                                self.scratch.yk.as_ptr() as *const f32,
                                self.scratch.yv.as_ptr() as *const f32,
                                self.scratch.yk_taps.as_ptr() as *const f32,
                                self.scratch.yv_taps.as_ptr() as *const f32,
                                lw.attn_k_conv.as_ptr() as *const f32,
                                lw.attn_v_conv.as_ptr() as *const f32,
                                lw.attn_q_clip.as_ptr() as *const f32,
                                lw.attn_rel_clip.as_ptr() as *const f32,
                                micro.k_ring[vi].as_mut_ptr() as *mut f32,
                                micro.v_ring[vi].as_mut_ptr() as *mut f32,
                                self.scratch.pos_dev.as_ptr() as *const i32,
                                rows as i32,
                                1,
                                g.qk_clip,
                                g.rel_clip,
                                g.log_floor,
                                g.log_alpha,
                                g.rms_eps,
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                0,
                                arena.fp8_pool.as_mut_ptr() as *mut u8,
                                self.scratch.page_ids_dev.as_ptr() as *const u32,
                                fv as i32,
                                self.scratch.q_prep.as_mut_ptr() as *mut f32,
                                self.scratch.r_prep.as_mut_ptr() as *mut f32,
                                st,
                            )
                        })?;

                        check(unsafe {
                            ffi::barbatos_paged_full_attn_f32(
                                self.scratch.q_prep.as_ptr() as *const f32,
                                self.scratch.r_prep.as_ptr() as *const f32,
                                self.scratch.ysink.as_ptr() as *const f32,
                                self.scratch.ygate.as_ptr() as *const f32,
                                lw.attn_rel_bias.as_ptr() as *const f32,
                                arena.fp8_pool.as_ptr() as *const u8,
                                arena.res2_pool.as_ptr() as *const u8,
                                self.scratch.page_ids_dev.as_ptr() as *const u32,
                                self.scratch.res2_ids_dev.as_ptr() as *const u32,
                                self.scratch.page_enc_dev.as_ptr() as *const u8,
                                self.scratch.pos_dev.as_ptr() as *const i32,
                                rows as i32,
                                fv as i32,
                                anc,
                                res_slot,
                                std::ptr::null_mut(),
                                self.scratch.q8_act.as_mut_ptr(),
                                self.scratch.attn_splitk.as_mut_ptr() as *mut f32,
                                st,
                            )
                        })?;
                    }
                    ForwardTarget::Batch {
                        tables,
                        page_stride,
                    } => {
                        check(unsafe {
                            ffi::barbatos_attn_prep_and_store_batch(
                                self.scratch.yq.as_ptr() as *const f32,
                                self.scratch.yr.as_ptr() as *const f32,
                                self.scratch.yk.as_ptr() as *const f32,
                                self.scratch.yv.as_ptr() as *const f32,
                                self.scratch.yk_taps.as_ptr() as *const f32,
                                self.scratch.yv_taps.as_ptr() as *const f32,
                                lw.attn_k_conv.as_ptr() as *const f32,
                                lw.attn_v_conv.as_ptr() as *const f32,
                                lw.attn_q_clip.as_ptr() as *const f32,
                                lw.attn_rel_clip.as_ptr() as *const f32,
                                tables.k_ring_tbl[vi].as_ptr() as *const u64,
                                tables.v_ring_tbl[vi].as_ptr() as *const u64,
                                std::ptr::null(),
                                std::ptr::null(),
                                self.scratch.batch_slots_dev.as_ptr() as *const i32,
                                *page_stride as i32,
                                self.scratch.pos_dev.as_ptr() as *const i32,
                                rows as i32,
                                1,
                                g.qk_clip,
                                g.rel_clip,
                                g.log_floor,
                                g.log_alpha,
                                g.rms_eps,
                                0,
                                arena.fp8_pool.as_mut_ptr() as *mut u8,
                                self.scratch.batch_page_ids_dev.as_ptr() as *const u32,
                                fv as i32,
                                self.scratch.q_prep.as_mut_ptr() as *mut f32,
                                self.scratch.r_prep.as_mut_ptr() as *mut f32,
                                st,
                            )
                        })?;

                        check(unsafe {
                            ffi::barbatos_paged_full_attn_batch_f32(
                                self.scratch.q_prep.as_ptr() as *const f32,
                                self.scratch.r_prep.as_ptr() as *const f32,
                                self.scratch.ysink.as_ptr() as *const f32,
                                self.scratch.ygate.as_ptr() as *const f32,
                                lw.attn_rel_bias.as_ptr() as *const f32,
                                arena.fp8_pool.as_ptr() as *const u8,
                                arena.res2_pool.as_ptr() as *const u8,
                                self.scratch.batch_page_ids_dev.as_ptr() as *const u32,
                                self.scratch.batch_res2_ids_dev.as_ptr() as *const u32,
                                self.scratch.batch_page_enc_dev.as_ptr() as *const u8,
                                *page_stride as i32,
                                self.scratch.pos_dev.as_ptr() as *const i32,
                                rows as i32,
                                fv as i32,
                                anc,
                                res_slot,
                                std::ptr::null_mut(),
                                self.scratch.q8_act.as_mut_ptr(),
                                self.scratch.attn_splitk.as_mut_ptr() as *mut f32,
                                st,
                            )
                        })?;
                    }
                }
            } else {
                let swa_i = self.swa_idx_of_visit[vi];
                match &mut target {
                    ForwardTarget::Single(micro) => {
                        check(unsafe {
                            ffi::barbatos_attn_prep_and_store(
                                self.scratch.yq.as_ptr() as *const f32,
                                self.scratch.yr.as_ptr() as *const f32,
                                self.scratch.yk.as_ptr() as *const f32,
                                self.scratch.yv.as_ptr() as *const f32,
                                std::ptr::null(),
                                std::ptr::null(),
                                lw.attn_k_conv.as_ptr() as *const f32,
                                lw.attn_v_conv.as_ptr() as *const f32,
                                lw.attn_q_clip.as_ptr() as *const f32,
                                lw.attn_rel_clip.as_ptr() as *const f32,
                                micro.k_ring[vi].as_mut_ptr() as *mut f32,
                                micro.v_ring[vi].as_mut_ptr() as *mut f32,
                                self.scratch.pos_dev.as_ptr() as *const i32,
                                rows as i32,
                                0,
                                g.qk_clip,
                                g.rel_clip,
                                g.log_floor,
                                g.log_alpha,
                                g.rms_eps,
                                micro.swa_k[swa_i].as_mut_ptr() as *mut u8,
                                micro.swa_v[swa_i].as_mut_ptr() as *mut u8,
                                micro.swa_cap as i32,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                0,
                                self.scratch.q_prep.as_mut_ptr() as *mut f32,
                                self.scratch.r_prep.as_mut_ptr() as *mut f32,
                                st,
                            )
                        })?;

                        check(unsafe {
                            ffi::barbatos_swa_attn_f32(
                                self.scratch.q_prep.as_ptr() as *const f32,
                                self.scratch.r_prep.as_ptr() as *const f32,
                                self.scratch.ysink.as_ptr() as *const f32,
                                self.scratch.ygate.as_ptr() as *const f32,
                                lw.attn_rel_bias.as_ptr() as *const f32,
                                micro.swa_k[swa_i].as_ptr() as *const u8,
                                micro.swa_v[swa_i].as_ptr() as *const u8,
                                self.scratch.pos_dev.as_ptr() as *const i32,
                                rows as i32,
                                micro.swa_cap as i32,
                                g.sliding_window as i32,
                                std::ptr::null_mut(),
                                self.scratch.q8_act.as_mut_ptr(),
                                self.scratch.attn_splitk.as_mut_ptr() as *mut f32,
                                st,
                            )
                        })?;
                    }
                    ForwardTarget::Batch { tables, .. } => {
                        check(unsafe {
                            ffi::barbatos_attn_prep_and_store_batch(
                                self.scratch.yq.as_ptr() as *const f32,
                                self.scratch.yr.as_ptr() as *const f32,
                                self.scratch.yk.as_ptr() as *const f32,
                                self.scratch.yv.as_ptr() as *const f32,
                                std::ptr::null(),
                                std::ptr::null(),
                                lw.attn_k_conv.as_ptr() as *const f32,
                                lw.attn_v_conv.as_ptr() as *const f32,
                                lw.attn_q_clip.as_ptr() as *const f32,
                                lw.attn_rel_clip.as_ptr() as *const f32,
                                tables.k_ring_tbl[vi].as_ptr() as *const u64,
                                tables.v_ring_tbl[vi].as_ptr() as *const u64,
                                tables.swa_k_tbl[swa_i].as_ptr() as *const u64,
                                tables.swa_v_tbl[swa_i].as_ptr() as *const u64,
                                self.scratch.batch_slots_dev.as_ptr() as *const i32,
                                0,
                                self.scratch.pos_dev.as_ptr() as *const i32,
                                rows as i32,
                                0,
                                g.qk_clip,
                                g.rel_clip,
                                g.log_floor,
                                g.log_alpha,
                                g.rms_eps,
                                tables.swa_cap as i32,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                0,
                                self.scratch.q_prep.as_mut_ptr() as *mut f32,
                                self.scratch.r_prep.as_mut_ptr() as *mut f32,
                                st,
                            )
                        })?;

                        check(unsafe {
                            ffi::barbatos_swa_attn_batch_f32(
                                self.scratch.q_prep.as_ptr() as *const f32,
                                self.scratch.r_prep.as_ptr() as *const f32,
                                self.scratch.ysink.as_ptr() as *const f32,
                                self.scratch.ygate.as_ptr() as *const f32,
                                lw.attn_rel_bias.as_ptr() as *const f32,
                                tables.swa_k_tbl[swa_i].as_ptr() as *const u64,
                                tables.swa_v_tbl[swa_i].as_ptr() as *const u64,
                                self.scratch.batch_slots_dev.as_ptr() as *const i32,
                                self.scratch.pos_dev.as_ptr() as *const i32,
                                rows as i32,
                                tables.swa_cap as i32,
                                g.sliding_window as i32,
                                std::ptr::null_mut(),
                                self.scratch.q8_act.as_mut_ptr(),
                                self.scratch.attn_splitk.as_mut_ptr() as *mut f32,
                                st,
                            )
                        })?;
                    }
                }
            }

            rec_ev(2); // attn_core
                       // attn_out is ALREADY Q8_1-quantized directly in registers by attention kernel!
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    lw.attn_output.as_ptr(),
                    self.scratch.q8_act.as_ptr(),
                    self.scratch.o_proj.as_mut_ptr() as *mut f32,
                    rows as i32,
                    e as i32,
                    3072,
                    st,
                )
            })?;
            rec_ev(3); // attn_o

            let is_boundary = l.is_multiple_of(g.attn_res_block_size);
            let resid_add = if is_boundary {
                std::ptr::null()
            } else {
                self.scratch.role[hid].as_ptr() as *const f32
            };
            if is_boundary {
                blocks.push(hid);
            }

            {
                // Fused multi-row super-kernel: post_conv_resid + ring_update + attnres_mix (+ rmsnorm OR ctrl_pair_norm)!
                let mut prior_ptrs = [std::ptr::null::<f32>(); 6];
                for (bi, &b_idx) in blocks.iter().enumerate() {
                    prior_ptrs[bi] = self.scratch.role[b_idx].as_ptr() as *const f32;
                }
                if !has_msgs {
                    match &mut target {
                        ForwardTarget::Single(micro) => {
                            check(unsafe {
                                ffi::barbatos_post_conv_attnres_rmsnorm_1row(
                                    self.scratch.o_proj.as_ptr() as *const f32,
                                    lw.attn_post_conv.as_ptr() as *const f32,
                                    micro.a_ring[vi].as_mut_ptr() as *mut f32,
                                    resid_add,
                                    self.scratch.pos_dev.as_ptr() as *const i32,
                                    self.scratch.resid.as_mut_ptr() as *mut f32,
                                    prior_ptrs.as_ptr(),
                                    blocks.len() as i32,
                                    lw.ffn_res_query.as_ptr() as *const f32,
                                    lw.ffn_norm.as_ptr() as *const f32,
                                    std::ptr::null(),
                                    std::ptr::null_mut(),
                                    self.scratch.nrm.as_mut_ptr() as *mut f32,
                                    rows as i32,
                                    e as i32,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                        }
                        ForwardTarget::Batch { tables, .. } => {
                            check(unsafe {
                                ffi::barbatos_post_conv_attnres_rmsnorm_batch(
                                    self.scratch.o_proj.as_ptr() as *const f32,
                                    lw.attn_post_conv.as_ptr() as *const f32,
                                    tables.a_ring_tbl[vi].as_ptr() as *const u64,
                                    self.scratch.batch_slots_dev.as_ptr() as *const i32,
                                    resid_add,
                                    self.scratch.pos_dev.as_ptr() as *const i32,
                                    self.scratch.resid.as_mut_ptr() as *mut f32,
                                    prior_ptrs.as_ptr(),
                                    blocks.len() as i32,
                                    lw.ffn_res_query.as_ptr() as *const f32,
                                    lw.ffn_norm.as_ptr() as *const f32,
                                    std::ptr::null(),
                                    std::ptr::null_mut(),
                                    self.scratch.nrm.as_mut_ptr() as *mut f32,
                                    rows as i32,
                                    e as i32,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                        }
                    }
                } else {
                    let ctrl = lw.loop_ctrl.as_ref().unwrap();
                    let dest_ptr = self.scratch.mix.as_ptr() as *const f32;
                    let msg_ptr =
                        unsafe { (self.scratch.msgs.as_ptr() as *const f32).add(3 * re_floats) };
                    // Fuses post_conv_resid + ring_update + attnres_mix + ctrl_pair_norm(mix, msg3) into ONE launch!
                    match &mut target {
                        ForwardTarget::Single(micro) => {
                            check(unsafe {
                                ffi::barbatos_post_conv_attnres_rmsnorm_1row(
                                    self.scratch.o_proj.as_ptr() as *const f32,
                                    lw.attn_post_conv.as_ptr() as *const f32,
                                    micro.a_ring[vi].as_mut_ptr() as *mut f32,
                                    resid_add,
                                    self.scratch.pos_dev.as_ptr() as *const i32,
                                    self.scratch.resid.as_mut_ptr() as *mut f32,
                                    prior_ptrs.as_ptr(),
                                    blocks.len() as i32,
                                    lw.ffn_res_query.as_ptr() as *const f32,
                                    std::ptr::null(),
                                    msg_ptr,
                                    self.scratch.ctrl_pair.as_mut_ptr() as *mut f32,
                                    self.scratch.mix.as_mut_ptr() as *mut f32,
                                    rows as i32,
                                    e as i32,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                        }
                        ForwardTarget::Batch { tables, .. } => {
                            check(unsafe {
                                ffi::barbatos_post_conv_attnres_rmsnorm_batch(
                                    self.scratch.o_proj.as_ptr() as *const f32,
                                    lw.attn_post_conv.as_ptr() as *const f32,
                                    tables.a_ring_tbl[vi].as_ptr() as *const u64,
                                    self.scratch.batch_slots_dev.as_ptr() as *const i32,
                                    resid_add,
                                    self.scratch.pos_dev.as_ptr() as *const i32,
                                    self.scratch.resid.as_mut_ptr() as *mut f32,
                                    prior_ptrs.as_ptr(),
                                    blocks.len() as i32,
                                    lw.ffn_res_query.as_ptr() as *const f32,
                                    std::ptr::null(),
                                    msg_ptr,
                                    self.scratch.ctrl_pair.as_mut_ptr() as *mut f32,
                                    self.scratch.mix.as_mut_ptr() as *mut f32,
                                    rows as i32,
                                    e as i32,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                        }
                    }
                    check(unsafe {
                        ffi::barbatos_ctrl_down_bf16(
                            ctrl.down[3].as_ptr() as *const u16,
                            std::ptr::null(),
                            std::ptr::null(),
                            self.scratch.ctrl_pair.as_ptr() as *const f32,
                            self.scratch.ctrl_z.as_mut_ptr() as *mut f32,
                            1,
                            rows as i32,
                            g.gate_rank as i32,
                            (2 * e) as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_ctrl_gain_forget_blend_bf16(
                            dest_ptr,
                            msg_ptr,
                            self.scratch.ctrl_z.as_ptr() as *const f32,
                            ctrl.gain[3].as_ptr() as *const u16,
                            ctrl.forget[3].as_ptr() as *const u16,
                            self.scratch.ctrl_g.as_mut_ptr() as *mut f32,
                            rows as i32,
                            e as i32,
                            g.gate_rank as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_rmsnorm_f32(
                            self.scratch.ctrl_g.as_ptr() as *const f32,
                            lw.ffn_norm.as_ptr() as *const f32,
                            self.scratch.nrm.as_mut_ptr() as *mut f32,
                            rows as i32,
                            e as i32,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
            }

            rec_ev(4); // ffn_ctrl+misc
            check(unsafe {
                ffi::barbatos_f32_gemm_f32(
                    lw.router_w.as_ptr() as *const f32,
                    self.scratch.nrm.as_ptr() as *const f32,
                    self.scratch.r_logits.as_mut_ptr() as *mut f32,
                    rows as i32,
                    g.n_expert as i32,
                    e as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_moe_route_sigmoid(
                    self.scratch.r_logits.as_ptr() as *const f32,
                    lw.router_bias.as_ptr() as *const f32,
                    self.scratch.r_ids.as_mut_ptr() as *mut i32,
                    self.scratch.r_weights.as_mut_ptr() as *mut f32,
                    rows as i32,
                    g.n_expert as i32,
                    g.n_expert_used as i32,
                    g.expert_scale,
                    st,
                )
            })?;
            rec_ev(5); // moe_route

            let exp_ptrs_dev = overlay_layer_ptrs
                .and_then(|ov| ov.get(l).copied())
                .unwrap_or(&lw.base_expert_ptrs_dev);
            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    self.scratch.nrm.as_ptr() as *const f32,
                    self.scratch.r_ids.as_ptr() as *const i32,
                    self.scratch.r_weights.as_ptr() as *const f32,
                    exp_ptrs_dev.as_ptr() as *const u64,
                    self.scratch.moe_h.as_mut_ptr() as *mut f32,
                    self.scratch.moe_sum.as_mut_ptr() as *mut f32,
                    self.scratch.q8_act.as_mut_ptr(),
                    rows as i32,
                    e as i32,
                    g.n_ff_exp as i32,
                    g.n_expert_used as i32,
                    lw.expert_quant_type,
                    g.gate_softcap,
                    g.up_softcap,
                    st,
                )
            })?;
            rec_ev(6); // moe_ffn

            match &mut target {
                ForwardTarget::Single(micro) => {
                    check(unsafe {
                        ffi::barbatos_post_conv_resid(
                            self.scratch.moe_sum.as_ptr() as *const f32,
                            lw.ffn_post_conv.as_ptr() as *const f32,
                            micro.m_ring[vi].as_mut_ptr() as *mut f32,
                            self.scratch.resid.as_ptr() as *const f32,
                            self.scratch.pos_dev.as_ptr() as *const i32,
                            self.scratch.role[out_buf].as_mut_ptr() as *mut f32,
                            rows as i32,
                            e as i32,
                            st,
                        )
                    })?;
                }
                ForwardTarget::Batch { tables, .. } => {
                    check(unsafe {
                        ffi::barbatos_post_conv_resid_batch(
                            self.scratch.moe_sum.as_ptr() as *const f32,
                            lw.ffn_post_conv.as_ptr() as *const f32,
                            tables.m_ring_tbl[vi].as_ptr() as *const u64,
                            self.scratch.batch_slots_dev.as_ptr() as *const i32,
                            self.scratch.resid.as_ptr() as *const f32,
                            self.scratch.pos_dev.as_ptr() as *const i32,
                            self.scratch.role[out_buf].as_mut_ptr() as *mut f32,
                            rows as i32,
                            e as i32,
                            st,
                        )
                    })?;
                }
            }

            // LoopCD: capture Pass-0 exit logits on last row when contrastive decoding is enabled!
            if compute_logits
                && !all_rows_logits
                && contrastive_alpha.is_some()
                && v.pass == 0
                && l == g.loop_end - 1
            {
                let last_off = (rows - 1) * e;
                let mut eptrs = [std::ptr::null::<f32>(); 6];
                for (bi, &b_idx) in blocks.iter().enumerate() {
                    eptrs[bi] =
                        unsafe { (self.scratch.role[b_idx].as_ptr() as *const f32).add(last_off) };
                }
                eptrs[blocks.len()] =
                    unsafe { (self.scratch.role[out_buf].as_ptr() as *const f32).add(last_off) };
                check(unsafe {
                    ffi::barbatos_attnres_mix(
                        eptrs.as_ptr(),
                        (blocks.len() + 1) as i32,
                        self.weights.output_res_query.as_ptr() as *const f32,
                        1,
                        1,
                        e as i32,
                        g.rms_eps,
                        self.scratch.mix.as_mut_ptr() as *mut f32,
                        e as i64,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_rmsnorm_f32(
                        self.scratch.mix.as_ptr() as *const f32,
                        self.weights.output_norm.as_ptr() as *const f32,
                        self.scratch.nrm.as_mut_ptr() as *mut f32,
                        1,
                        e as i32,
                        g.rms_eps,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        self.weights.output_weight.as_ptr() as *const u16,
                        self.scratch.nrm.as_ptr() as *const f32,
                        self.scratch.early_logits.as_mut_ptr() as *mut f32,
                        1,
                        g.unpadded_vocab as i32,
                        e as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_logit_softcap_f32(
                        self.scratch.early_logits.as_mut_ptr() as *mut f32,
                        g.unpadded_vocab as i32,
                        g.logit_softcap,
                        st,
                    )
                })?;
                captured_early_logits = true;
            }

            hid = if let Some(nx) = nx_visit {
                if nx.layer == g.loop_start {
                    BUF_PRE
                } else {
                    out_buf
                }
            } else {
                out_buf
            };
        }

        if !compute_logits && tap_capture.is_none() {
            return Ok(());
        }

        // If DFlash2 is capturing taps, compute final normed state for ALL `rows` into tap slot 3!
        let lm_in_ptr: *const f32;
        let logit_rows: usize;
        if let Some((tap_ptr, _)) = tap_capture {
            let tap_row0 = if all_rows_logits {
                0
            } else {
                rows.saturating_sub(512)
            };
            let tap_rows = rows - tap_row0;
            let row_off = tap_row0 * e;
            let mut all_ptrs = [std::ptr::null::<f32>(); 6];
            for (bi, &b_idx) in blocks.iter().enumerate() {
                all_ptrs[bi] =
                    unsafe { (self.scratch.role[b_idx].as_ptr() as *const f32).add(row_off) };
            }
            all_ptrs[blocks.len()] =
                unsafe { (self.scratch.role[hid].as_ptr() as *const f32).add(row_off) };
            check(unsafe {
                ffi::barbatos_attnres_mix(
                    all_ptrs.as_ptr(),
                    (blocks.len() + 1) as i32,
                    self.weights.output_res_query.as_ptr() as *const f32,
                    1,
                    tap_rows as i32,
                    e as i32,
                    g.rms_eps,
                    self.scratch.mix.as_mut_ptr() as *mut f32,
                    (tap_rows * e) as i64,
                    st,
                )
            })?;
            let tap3_dst = unsafe { tap_ptr.add((3 * MAX_EXEC_ROWS + tap_row0) * e) };
            check(unsafe {
                ffi::barbatos_rmsnorm_f32(
                    self.scratch.mix.as_ptr() as *const f32,
                    self.weights.output_norm.as_ptr() as *const f32,
                    tap3_dst,
                    tap_rows as i32,
                    e as i32,
                    g.rms_eps,
                    st,
                )
            })?;
            if !compute_logits {
                return Ok(());
            }
            if all_rows_logits {
                logit_rows = rows;
                lm_in_ptr = tap3_dst as *const f32;
            } else {
                logit_rows = 1;
                lm_in_ptr = unsafe { tap3_dst.add((tap_rows - 1) * e) as *const f32 };
            }
        } else {
            logit_rows = if all_rows_logits { rows } else { 1 };
            let row_off = if all_rows_logits { 0 } else { (rows - 1) * e };
            let mut head_ptrs = [std::ptr::null::<f32>(); 6];
            for (bi, &b_idx) in blocks.iter().enumerate() {
                head_ptrs[bi] =
                    unsafe { (self.scratch.role[b_idx].as_ptr() as *const f32).add(row_off) };
            }
            head_ptrs[blocks.len()] =
                unsafe { (self.scratch.role[hid].as_ptr() as *const f32).add(row_off) };

            check(unsafe {
                ffi::barbatos_attnres_mix(
                    head_ptrs.as_ptr(),
                    (blocks.len() + 1) as i32,
                    self.weights.output_res_query.as_ptr() as *const f32,
                    1,
                    logit_rows as i32,
                    e as i32,
                    g.rms_eps,
                    self.scratch.mix.as_mut_ptr() as *mut f32,
                    (logit_rows * e) as i64,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_rmsnorm_f32(
                    self.scratch.mix.as_ptr() as *const f32,
                    self.weights.output_norm.as_ptr() as *const f32,
                    self.scratch.nrm.as_mut_ptr() as *mut f32,
                    logit_rows as i32,
                    e as i32,
                    g.rms_eps,
                    st,
                )
            })?;
            lm_in_ptr = self.scratch.nrm.as_ptr() as *const f32;
        }
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                self.weights.output_weight.as_ptr() as *const u16,
                lm_in_ptr,
                self.scratch.logits.as_mut_ptr() as *mut f32,
                logit_rows as i32,
                g.unpadded_vocab as i32,
                e as i32,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_logit_softcap_f32(
                self.scratch.logits.as_mut_ptr() as *mut f32,
                (logit_rows * g.unpadded_vocab) as i32,
                g.logit_softcap,
                st,
            )
        })?;

        if captured_early_logits {
            if let Some(alpha) = contrastive_alpha {
                check(unsafe {
                    ffi::barbatos_contrastive_blend_f32(
                        self.scratch.logits.as_mut_ptr() as *mut f32,
                        self.scratch.early_logits.as_ptr() as *const f32,
                        g.unpadded_vocab as i32,
                        alpha,
                        st,
                    )
                })?;
            }
        }

        if compute_argmax {
            check(unsafe {
                ffi::barbatos_sample_topkp_f32(
                    self.scratch.logits.as_ptr() as *const f32,
                    self.scratch.argmax_dev.as_mut_ptr() as *mut i32,
                    logit_rows as i32,
                    g.unpadded_vocab as i32,
                    self.scratch.sample_params_dev.as_ptr(),
                    st,
                )
            })?;
        }
        rec_ev(7); // lm_head
        if do_profile && prof_events.len() >= 2 {
            let _ = self.stream.sync();
            let mut b = [0.0f64; 8];
            for w in prof_events.windows(2) {
                if let Ok(ms) = w[0].1.elapsed_ms(&w[1].1) {
                    let bucket = w[1].0;
                    if bucket < 8 {
                        b[bucket] += ms as f64;
                    }
                }
            }
            let tot: f64 = b.iter().sum();
            eprintln!(
                "[CUDA_EVENT rows={rows}] total={tot:.2}ms ({:.1} tok/s) | ctrl+mix={:.2}ms attn_proj={:.2}ms attn_core={:.2}ms attn_o={:.2}ms ffn_ctrl+misc={:.2}ms moe_route={:.2}ms moe_ffn={:.2}ms lm_head={:.2}ms",
                1000.0 * (rows as f64) / tot.max(1e-6), b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
            );
        }
        Ok(())
    }
}

static SAMPLE_RNG_COUNTER: AtomicU64 = AtomicU64::new(1);

pub fn sample_token_filtered(
    logits: &[f32],
    temperature: f32,
    top_k: i32,
    top_p: f32,
    min_p: f32,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    let mut cands: Vec<(usize, f32)> = logits
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, v)| v.is_finite())
        .collect();
    if cands.is_empty() {
        return 0;
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));
    if top_k > 0 && (top_k as usize) < cands.len() {
        cands.truncate(top_k as usize);
    }

    let max_l = cands[0].1;
    let inv_t = 1.0f32 / temperature;
    let eff_min_p = if min_p.is_finite() {
        min_p.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let eff_top_p = if top_p.is_finite() {
        top_p.clamp(0.0, 1.0)
    } else {
        1.0
    };

    let mut weighted: Vec<(usize, f32)> = Vec::with_capacity(cands.len());
    let mut sum_w = 0.0f32;
    for (rank, &(idx, l)) in cands.iter().enumerate() {
        let w = ((l - max_l) * inv_t).exp();
        if !w.is_finite() {
            continue;
        }
        if rank > 0 && eff_min_p > 0.0 && w < eff_min_p {
            break;
        }
        weighted.push((idx, w));
        sum_w += w;
    }
    if weighted.is_empty() || sum_w <= 0.0 || !sum_w.is_finite() {
        return cands[0].0 as u32;
    }

    if eff_top_p <= 0.0 {
        return weighted[0].0 as u32;
    }
    if eff_top_p < 1.0 {
        let inv_sum = 1.0f32 / sum_w;
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, w) in &weighted {
            cum += w * inv_sum;
            keep += 1;
            if cum >= eff_top_p {
                break;
            }
        }
        weighted.truncate(keep.max(1));
        sum_w = weighted.iter().map(|&(_, w)| w).sum();
    }
    if sum_w <= 0.0 || !sum_w.is_finite() {
        return weighted[0].0 as u32;
    }

    let step = SAMPLE_RNG_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e37_79b9_7f4a_7c15);
    let mut z = nanos.wrapping_add(step.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
    let r = u * sum_w;

    let mut acc = 0.0f32;
    for &(idx, w) in &weighted {
        acc += w;
        if acc >= r {
            return idx as u32;
        }
    }
    weighted.last().map(|&(idx, _)| idx as u32).unwrap_or(0)
}

pub fn sample_token(logits: &[f32], temperature: f32) -> u32 {
    sample_token_filtered(logits, temperature, 40, 1.0, 0.0)
}
