//! Inkling-2-Mini 48-visit looped GPU executor using Split-State Paged CoW KV,
//! SM 12.0 CUDA Graph decode replay, GPU argmax, LoopCD contrastive decoding,
//! batched speculative verification, and Live RSI Overlay Pointer Tables.

use std::collections::HashMap;

use anyhow::{bail, Result};
use kiln_cuda_sys::{
    check, ffi, CudaGraphExec, CudaStream, DeviceBuf, PinnedBuf, KILN_FP8_PAGE_BYTES, KILN_HEAD_DIM,
    KILN_KV_HEADS, KILN_PAGE_TOKENS, KILN_RES2_PAGE_BYTES,
};

use crate::weights::Inkling2Weights;

pub const MAX_EXEC_ROWS: usize = 32;
const CONV_RING_LEN: usize = 16;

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
    pub fn alloc(n_swa_visits: usize, n_visits: usize, swa_window: usize, n_embd: usize, stream: &CudaStream) -> Result<Self> {
        let swa_cap = swa_window + MAX_EXEC_ROWS;
        let swa_bytes = swa_cap * KILN_KV_HEADS * KILN_HEAD_DIM;
        let kv_ring_bytes = CONV_RING_LEN * KILN_KV_HEADS * KILN_HEAD_DIM * 4;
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
        for b in &mut self.swa_k { b.zero_async(stream)?; }
        for b in &mut self.swa_v { b.zero_async(stream)?; }
        for b in &mut self.k_ring { b.zero_async(stream)?; }
        for b in &mut self.v_ring { b.zero_async(stream)?; }
        for b in &mut self.a_ring { b.zero_async(stream)?; }
        for b in &mut self.m_ring { b.zero_async(stream)?; }
        Ok(())
    }

    pub fn copy_into(&self, dst: &mut SlotMicroGpu, stream: &CudaStream) -> Result<()> {
        for (s, d) in self.swa_k.iter().zip(dst.swa_k.iter_mut()) { d.copy_from_device_async(s, stream)?; }
        for (s, d) in self.swa_v.iter().zip(dst.swa_v.iter_mut()) { d.copy_from_device_async(s, stream)?; }
        for (s, d) in self.k_ring.iter().zip(dst.k_ring.iter_mut()) { d.copy_from_device_async(s, stream)?; }
        for (s, d) in self.v_ring.iter().zip(dst.v_ring.iter_mut()) { d.copy_from_device_async(s, stream)?; }
        for (s, d) in self.a_ring.iter().zip(dst.a_ring.iter_mut()) { d.copy_from_device_async(s, stream)?; }
        for (s, d) in self.m_ring.iter().zip(dst.m_ring.iter_mut()) { d.copy_from_device_async(s, stream)?; }
        Ok(())
    }
}

pub struct PagedKvArenaGpu {
    pub fp8_pool: DeviceBuf,
    pub res2_pool: DeviceBuf,
    pub max_fp8_pages: usize,
    pub max_res2_pages: usize,
}

impl PagedKvArenaGpu {
    pub fn alloc(max_fp8_pages: usize, max_res2_pages: usize, stream: &CudaStream) -> Result<Self> {
        let mut fp8_pool = DeviceBuf::alloc(max_fp8_pages * KILN_FP8_PAGE_BYTES)?;
        let mut res2_pool = DeviceBuf::alloc(max_res2_pages.max(1) * KILN_RES2_PAGE_BYTES)?;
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
    attn_out: DeviceBuf,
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
    /// GPU argmax output IDs (`[MAX_EXEC_ROWS] i32`)
    argmax_dev: DeviceBuf,
    /// Reusable pinned host buffer for 4-byte..128-byte argmax + token/pos staging
    pinned_io: PinnedBuf,
    /// Reusable pinned host buffer for full logits when temperature > 0
    pinned_logits: PinnedBuf,

    tok_dev: DeviceBuf,
    pos_dev: DeviceBuf,
    page_ids_dev: DeviceBuf,
    res2_ids_dev: DeviceBuf,
    page_enc_dev: DeviceBuf,
}

const MAX_VERIFY_LOGIT_ROWS: usize = 9; // anchor + up to 8 speculative draft tokens

impl ExecScratch {
    fn alloc(max_rows: usize, n_embd: usize, n_ff: usize, gate_rank: usize, unpadded_vocab: usize, max_pages: usize) -> Result<Self> {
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
        Ok(Self {
            role,
            msgs: DeviceBuf::alloc(4 * re)?,
            mix: DeviceBuf::alloc(3 * re)?,
            nrm: DeviceBuf::alloc(3 * re)?,
            ctrl_pair: DeviceBuf::alloc(2 * re)?,
            ctrl_z: DeviceBuf::alloc(max_rows * gate_rank * 4)?,
            ctrl_g: DeviceBuf::alloc(re)?,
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
            attn_out: DeviceBuf::alloc(max_rows * 3072 * 4)?,
            o_proj: DeviceBuf::alloc(re)?,
            resid: DeviceBuf::alloc(re)?,
            r_logits: DeviceBuf::alloc(max_rows * 128 * 4)?,
            r_ids: DeviceBuf::alloc(max_rows * 8 * 4)?,
            r_weights: DeviceBuf::alloc(max_rows * 8 * 4)?,
            moe_h: DeviceBuf::alloc(max_rows * 8 * n_ff * 4)?,
            moe_sum: DeviceBuf::alloc(re)?,
            q8_act: DeviceBuf::alloc(max_rows * 128 * 36)?,
            logits: DeviceBuf::alloc(MAX_VERIFY_LOGIT_ROWS * unpadded_vocab * 4)?,
            early_logits: DeviceBuf::alloc(unpadded_vocab * 4)?,
            argmax_dev: DeviceBuf::alloc(max_rows * 4)?,
            pinned_io: PinnedBuf::alloc(64 * 1024)?,
            pinned_logits: PinnedBuf::alloc(unpadded_vocab * 4)?,
            tok_dev: DeviceBuf::alloc(max_rows * 4)?,
            pos_dev: DeviceBuf::alloc(max_rows * 4)?,
            page_ids_dev: DeviceBuf::alloc(max_pages * 4)?,
            res2_ids_dev: DeviceBuf::alloc(max_pages * 4)?,
            page_enc_dev: DeviceBuf::alloc(max_pages)?,
        })
    }
}

/// Cache key for captured single-token decode CUDA Graphs (collapses ~1,050 launches -> 1 launch!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GraphKey {
    micro_addr: u64,
    arena_addr: u64,
    overlay_key: u64,
    passes: usize,
    contrastive_alpha_bits: u32,
}

pub struct Inkling2Executor {
    pub weights: Inkling2Weights,
    pub stream: CudaStream,
    scratch: ExecScratch,
    swa_idx_of_visit: Vec<usize>,
    decode_graphs: HashMap<GraphKey, CudaGraphExec>,
    pub graph_replays: u64,
    pub graph_captures: u64,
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
    pub fn new(weights: Inkling2Weights, stream: CudaStream, max_context_tokens: usize) -> Result<Self> {
        let g = &weights.geo;
        let max_pages = (max_context_tokens + KILN_PAGE_TOKENS - 1) / KILN_PAGE_TOKENS + 8;
        let scratch = ExecScratch::alloc(
            MAX_EXEC_ROWS,
            g.n_embd,
            g.n_ff_exp,
            g.gate_rank,
            g.unpadded_vocab,
            max_pages,
        )?;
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
        })
    }

    pub fn invalidate_graphs(&mut self) {
        self.decode_graphs.clear();
    }

    fn upload_step_meta(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        page_ids: &[u32],
        res2_page_ids: &[u32],
        page_encodings: &[u8],
    ) -> Result<()> {
        let rows = tokens.len();
        let st = &self.stream;
        // Stage tokens + positions in pinned memory for zero-stall H2D DMA
        {
            let p = self.scratch.pinned_io.as_mut_slice();
            for (i, &t) in tokens.iter().enumerate() {
                p[i * 4..(i + 1) * 4].copy_from_slice(&(t as i32).to_le_bytes());
                let pos_off = rows * 4 + i * 4;
                p[pos_off..pos_off + 4].copy_from_slice(&((pos0 + i) as i32).to_le_bytes());
            }
        }
        let p = self.scratch.pinned_io.as_slice();
        self.scratch.tok_dev.copy_from_host_async(&p[..rows * 4], st)?;
        self.scratch.pos_dev.copy_from_host_async(&p[rows * 4..rows * 8], st)?;

        if !page_ids.is_empty() {
            let pid_bytes = unsafe { std::slice::from_raw_parts(page_ids.as_ptr() as *const u8, page_ids.len() * 4) };
            self.scratch.page_ids_dev.copy_from_host_async(pid_bytes, st)?;
        }
        if !res2_page_ids.is_empty() {
            let rid_bytes = unsafe { std::slice::from_raw_parts(res2_page_ids.as_ptr() as *const u8, res2_page_ids.len() * 4) };
            self.scratch.res2_ids_dev.copy_from_host_async(rid_bytes, st)?;
        }
        if !page_encodings.is_empty() {
            self.scratch.page_enc_dev.copy_from_host_async(page_encodings, st)?;
        }
        Ok(())
    }

    /// Ultra-fast CUDA-Graph-accelerated single-token greedy decode!
    /// Collapses all ~1,050 launches across 48 visits + LM head + GPU argmax into ONE `cudaGraphLaunch`
    /// and transfers only 4 bytes D2H!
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
    ) -> Result<u32> {
        self.upload_step_meta(&[token], pos, page_ids, res2_page_ids, page_encodings)?;

        let effective_passes = match mode {
            LoopScheduleMode::Exact | LoopScheduleMode::Contrastive { .. } => self.weights.geo.loop_passes,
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
            micro_addr: micro.identity_key(),
            arena_addr: arena.fp8_pool.device_addr(),
            overlay_key,
            passes: effective_passes,
            contrastive_alpha_bits: alpha_bits,
        };

        if let Some(graph) = self.decode_graphs.get(&key) {
            graph.launch(&self.stream)?;
            self.graph_replays += 1;
        } else {
            // Capture the entire 48-visit forward + LM head + GPU argmax into a CUDA Graph!
            self.stream.sync()?;
            CudaGraphExec::begin_capture(&self.stream)?;
            let cap_res = self.launch_forward_kernels(
                1,
                micro,
                arena,
                overlay_layer_ptrs,
                mode,
                true,
                false,
                true,
            );
            if let Err(e) = cap_res {
                let _ = CudaGraphExec::end_capture(&self.stream);
                return Err(e);
            }
            let graph = CudaGraphExec::end_capture(&self.stream)?;
            graph.launch(&self.stream)?;
            self.decode_graphs.insert(key, graph);
            self.graph_captures += 1;
        }

        self.scratch
            .argmax_dev
            .copy_range_d2h_async(0, &mut self.scratch.pinned_io.as_mut_slice()[..4], &self.stream)?;
        self.stream.sync()?;
        let id = i32::from_le_bytes(self.scratch.pinned_io.as_slice()[..4].try_into().unwrap());
        Ok(id as u32)
    }

    /// Batched multi-token greedy verification for speculative decoding (`CorpusNgram` / `DFlash2`).
    /// Runs `tokens` (`1..=MAX_VERIFY_LOGIT_ROWS`) in ONE batched forward pass and returns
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
    ) -> Result<Vec<u32>> {
        let rows = tokens.len();
        if rows == 0 || rows > MAX_VERIFY_LOGIT_ROWS {
            bail!("verify_window_greedy rows {rows} must be in 1..={MAX_VERIFY_LOGIT_ROWS}");
        }
        self.upload_step_meta(tokens, pos0, page_ids, res2_page_ids, page_encodings)?;
        self.launch_forward_kernels(rows, micro, arena, overlay_layer_ptrs, mode, true, true, true)?;

        let byte_len = rows * 4;
        self.scratch
            .argmax_dev
            .copy_range_d2h_async(0, &mut self.scratch.pinned_io.as_mut_slice()[..byte_len], &self.stream)?;
        self.stream.sync()?;

        let p = self.scratch.pinned_io.as_slice();
        let mut out = Vec::with_capacity(rows);
        for i in 0..rows {
            let id = i32::from_le_bytes(p[i * 4..(i + 1) * 4].try_into().unwrap());
            out.push(id as u32);
        }
        Ok(out)
    }

    /// Runs a chunk of `tokens` starting at sequence position `pos0`, returning full `[unpadded_vocab]`
    /// FP32 logits for the last token when `compute_logits` is true (used for prefill & temperature > 0).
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
    ) -> Result<Option<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let mut off = 0usize;
        let mut last_logits = None;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(MAX_EXEC_ROWS);
            let is_last_chunk = off + take == tokens.len();
            let want_logits = compute_logits && is_last_chunk;
            self.upload_step_meta(&tokens[off..off + take], pos0 + off, page_ids, res2_page_ids, page_encodings)?;
            self.launch_forward_kernels(take, micro, arena, overlay_layer_ptrs, mode, want_logits, false, false)?;
            if want_logits {
                let vocab = self.weights.geo.unpadded_vocab;
                let bytes = vocab * 4;
                self.scratch
                    .logits
                    .copy_range_d2h_async(0, &mut self.scratch.pinned_logits.as_mut_slice()[..bytes], &self.stream)?;
                self.stream.sync()?;
                let slice_f32: &[f32] = unsafe {
                    std::slice::from_raw_parts(self.scratch.pinned_logits.as_slice().as_ptr() as *const f32, vocab)
                };
                last_logits = Some(slice_f32.to_vec());
            } else {
                self.stream.sync()?;
            }
            off += take;
        }
        Ok(last_logits)
    }

    /// Pure device-only kernel sequence (graph-capturable: zero host allocations or syncs!).
    #[allow(clippy::too_many_arguments)]
    fn launch_forward_kernels(
        &mut self,
        rows: usize,
        micro: &mut SlotMicroGpu,
        arena: &mut PagedKvArenaGpu,
        overlay_layer_ptrs: Option<&[&DeviceBuf]>,
        mode: LoopScheduleMode,
        compute_logits: bool,
        all_rows_logits: bool,
        compute_argmax: bool,
    ) -> Result<()> {
        let g = &self.weights.geo;
        let e = g.n_embd;
        let re_floats = rows * e;
        let re_bytes = re_floats * 4;
        let st = self.stream.raw();

        static PROFILE_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let do_profile = rows == 1
            && !compute_argmax
            && *PROFILE_ENABLED.get_or_init(|| std::env::var_os("KILN_PROFILE").is_some());
        let mut p_ctrl = 0.0f64;
        let mut p_attn_proj = 0.0f64;
        let mut p_attn_core = 0.0f64;
        let mut p_attn_o = 0.0f64;
        let mut p_moe_route = 0.0f64;
        let mut p_moe_ffn = 0.0f64;
        let mut p_misc = 0.0f64;
        let mut p_lm = 0.0f64;
        let mark = |acc: &mut f64, t0: &mut std::time::Instant| {
            if do_profile {
                let _ = self.stream.sync();
                *acc += t0.elapsed().as_secs_f64() * 1000.0;
                *t0 = std::time::Instant::now();
            }
        };
        let mut t0 = std::time::Instant::now();
        if do_profile {
            let _ = self.stream.sync();
            t0 = std::time::Instant::now();
        }

        // 1. Embedding + RMSNorm -> role[BUF_X0]
        check(unsafe {
            ffi::kiln_embed_rmsnorm_bf16(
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
            .filter(|v| v.layer < g.loop_start || v.layer >= g.loop_end || v.pass < effective_passes)
            .map(|v| v.visit_idx)
            .collect();

        let mut captured_early_logits = false;

        for (step_idx, &vi) in active_visits.iter().enumerate() {
            let v = g.visits[vi];
            let l = v.layer;
            let lw = &self.weights.layers[l];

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
                    if nx.pass == 0 { BUF_PRE } else { BUF_BANKOUT }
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
            if has_msgs {
                let bank0 = self.scratch.role[mid_buf(v.pass - 1)].as_ptr() as *const f32;
                let bank1 = self.scratch.role[BUF_BANKOUT].as_ptr() as *const f32;
                let ptrs = [bank0, bank1];
                let ctrl = lw.loop_ctrl.as_ref().expect("looped layer has ctrl");
                check(unsafe {
                    ffi::kiln_attnres_mix(
                        ptrs.as_ptr(),
                        2,
                        ctrl.msg_query.as_ptr() as *const f32,
                        4,
                        rows as i32,
                        e as i32,
                        g.rms_eps,
                        self.scratch.msgs.as_mut_ptr() as *mut f32,
                        re_floats as i64,
                        st,
                    )
                })?;
            }

            let n_in = if lw.is_full { 3 } else { 1 };
            let mut mix_ptrs = [std::ptr::null::<f32>(); 6];
            for (bi, &b_idx) in blocks.iter().enumerate() {
                mix_ptrs[bi] = self.scratch.role[b_idx].as_ptr() as *const f32;
            }
            mix_ptrs[blocks.len()] = self.scratch.role[hid].as_ptr() as *const f32;
            let n_states = blocks.len() + 1;

            if l == 0 {
                check(unsafe {
                    ffi::kiln_cuda_memcpy_d2d_async(
                        self.scratch.mix.as_mut_ptr(),
                        self.scratch.role[hid].as_ptr(),
                        re_bytes,
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::kiln_attnres_mix(
                        mix_ptrs.as_ptr(),
                        n_states as i32,
                        lw.attn_res_query.as_ref().unwrap().as_ptr() as *const f32,
                        n_in as i32,
                        rows as i32,
                        e as i32,
                        g.rms_eps,
                        self.scratch.mix.as_mut_ptr() as *mut f32,
                        re_floats as i64,
                        st,
                    )
                })?;
            }

            let q_norm_w = if lw.is_full { lw.attn_q_norm.as_ref().unwrap() } else { lw.attn_norm.as_ref().unwrap() };
            let k_norm_w = if lw.is_full { lw.attn_k_norm.as_ref().unwrap() } else { lw.attn_norm.as_ref().unwrap() };
            let v_norm_w = if lw.is_full { lw.attn_v_norm.as_ref().unwrap() } else { lw.attn_norm.as_ref().unwrap() };

            if !has_msgs {
                let norms = [q_norm_w, k_norm_w, v_norm_w];
                for s in 0..n_in {
                    let src = unsafe { (self.scratch.mix.as_ptr() as *const f32).add(s * re_floats) };
                    let dst = unsafe { (self.scratch.nrm.as_mut_ptr() as *mut f32).add(s * re_floats) };
                    check(unsafe {
                        ffi::kiln_rmsnorm_f32(src, norms[s].as_ptr() as *const f32, dst, rows as i32, e as i32, g.rms_eps, st)
                    })?;
                }
            } else {
                let ctrl = lw.loop_ctrl.as_ref().unwrap();
                let norms = [q_norm_w, k_norm_w, v_norm_w];
                for s in 0..3 {
                    let src_idx = if lw.is_full { s } else { 0 };
                    let dest_ptr = unsafe { (self.scratch.mix.as_ptr() as *const f32).add(src_idx * re_floats) };
                    let msg_ptr = unsafe { (self.scratch.msgs.as_ptr() as *const f32).add(s * re_floats) };
                    let out_nrm = unsafe { (self.scratch.nrm.as_mut_ptr() as *mut f32).add(s * re_floats) };
                    check(unsafe {
                        ffi::kiln_ctrl_pair_norm(dest_ptr, msg_ptr, self.scratch.ctrl_pair.as_mut_ptr() as *mut f32, rows as i32, e as i32, g.rms_eps, st)
                    })?;
                    check(unsafe {
                        ffi::kiln_bf16_gemm_f32(ctrl.down[s].as_ptr() as *const u16, self.scratch.ctrl_pair.as_ptr() as *const f32, self.scratch.ctrl_z.as_mut_ptr() as *mut f32, rows as i32, g.gate_rank as i32, (2 * e) as i32, st)
                    })?;
                    check(unsafe {
                        ffi::kiln_ctrl_gain_forget_blend_bf16(
                            dest_ptr,
                            msg_ptr,
                            self.scratch.ctrl_z.as_ptr() as *const f32,
                            ctrl.gain[s].as_ptr() as *const u16,
                            ctrl.forget[s].as_ptr() as *const u16,
                            self.scratch.ctrl_g.as_mut_ptr() as *mut f32,
                            rows as i32,
                            e as i32,
                            g.gate_rank as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::kiln_rmsnorm_f32(self.scratch.ctrl_g.as_ptr() as *const f32, norms[s].as_ptr() as *const f32, out_nrm, rows as i32, e as i32, g.rms_eps, st)
                    })?;
                }
            }

            let xq_ptr = self.scratch.nrm.as_ptr() as *const f32;
            mark(&mut p_ctrl, &mut t0);
            let distinct_kv = lw.is_full || has_msgs;
            let xk_ptr = if distinct_kv { unsafe { xq_ptr.add(re_floats) } } else { xq_ptr };
            let xv_ptr = if distinct_kv { unsafe { xq_ptr.add(2 * re_floats) } } else { xq_ptr };

            // Pre-quantize xq ONCE and fuse Q(3072)+Rel(384)+Gate(3072)+Sink(24) into ONE Blackwell launch!
            check(unsafe { ffi::kiln_quantize_q8_1_f32(xq_ptr, self.scratch.q8_act.as_mut_ptr(), rows as i32, e as i32, st) })?;
            check(unsafe {
                ffi::kiln_q8_0_gemm_q4_preq_f32(
                    lw.attn_q.as_ptr(), self.scratch.yq.as_mut_ptr() as *mut f32, 3072,
                    lw.attn_rel.as_ptr(), self.scratch.yr.as_mut_ptr() as *mut f32, 384,
                    lw.attn_gate.as_ptr(), self.scratch.ygate.as_mut_ptr() as *mut f32, 3072,
                    lw.attn_sink.as_ptr(), self.scratch.ysink.as_mut_ptr() as *mut f32, 24,
                    self.scratch.q8_act.as_ptr(),
                    rows as i32,
                    e as i32,
                    st,
                )
            })?;
            if !distinct_kv {
                // Share the exact same pre-quantized xq_q8_1 for K and V (zero extra quantization!)
                check(unsafe { ffi::kiln_q8_0_gemm_preq_f32(lw.attn_k.as_ptr(), self.scratch.q8_act.as_ptr(), self.scratch.yk.as_mut_ptr() as *mut f32, rows as i32, 1024, e as i32, st) })?;
                check(unsafe { ffi::kiln_q8_0_gemm_preq_f32(lw.attn_v.as_ptr(), self.scratch.q8_act.as_ptr(), self.scratch.yv.as_mut_ptr() as *mut f32, rows as i32, 1024, e as i32, st) })?;
            } else {
                check(unsafe { ffi::kiln_quantize_q8_1_f32(xk_ptr, self.scratch.q8_act.as_mut_ptr(), rows as i32, e as i32, st) })?;
                check(unsafe { ffi::kiln_q8_0_gemm_preq_f32(lw.attn_k.as_ptr(), self.scratch.q8_act.as_ptr(), self.scratch.yk.as_mut_ptr() as *mut f32, rows as i32, 1024, e as i32, st) })?;
                if lw.is_full {
                    check(unsafe { ffi::kiln_q8_0_gemm_preq_f32(lw.attn_k_conv_proj.as_ref().unwrap().as_ptr(), self.scratch.q8_act.as_ptr(), self.scratch.yk_taps.as_mut_ptr() as *mut f32, rows as i32, 32, e as i32, st) })?;
                }
                check(unsafe { ffi::kiln_quantize_q8_1_f32(xv_ptr, self.scratch.q8_act.as_mut_ptr(), rows as i32, e as i32, st) })?;
                check(unsafe { ffi::kiln_q8_0_gemm_preq_f32(lw.attn_v.as_ptr(), self.scratch.q8_act.as_ptr(), self.scratch.yv.as_mut_ptr() as *mut f32, rows as i32, 1024, e as i32, st) })?;
                if lw.is_full {
                    check(unsafe { ffi::kiln_q8_0_gemm_preq_f32(lw.attn_v_conv_proj.as_ref().unwrap().as_ptr(), self.scratch.q8_act.as_ptr(), self.scratch.yv_taps.as_mut_ptr() as *mut f32, rows as i32, 32, e as i32, st) })?;
                }
            }
            mark(&mut p_attn_proj, &mut t0);

            if lw.is_full {
                let fv = v.full_visit_idx.unwrap();
                let anc = v.anchor_full_visit_idx.map(|x| x as i32).unwrap_or(-1);
                let res_slot = if (1..=4).contains(&fv) { (fv - 1) as i32 } else { -1 };
                check(unsafe {
                    ffi::kiln_attn_prep_and_store(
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
                    ffi::kiln_paged_full_attn_f32(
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
                        self.scratch.attn_out.as_mut_ptr() as *mut f32,
                        st,
                    )
                })?;
            } else {
                let swa_i = self.swa_idx_of_visit[vi];
                check(unsafe {
                    ffi::kiln_attn_prep_and_store(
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
                    ffi::kiln_swa_attn_f32(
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
                        self.scratch.attn_out.as_mut_ptr() as *mut f32,
                        st,
                    )
                })?;
            }

            mark(&mut p_attn_core, &mut t0);
            check(unsafe {
                ffi::kiln_quantize_q8_1_f32(
                    self.scratch.attn_out.as_ptr() as *const f32,
                    self.scratch.q8_act.as_mut_ptr(),
                    rows as i32,
                    3072,
                    st,
                )
            })?;
            check(unsafe {
                ffi::kiln_q8_0_gemm_preq_f32(
                    lw.attn_output.as_ptr(),
                    self.scratch.q8_act.as_ptr(),
                    self.scratch.o_proj.as_mut_ptr() as *mut f32,
                    rows as i32,
                    e as i32,
                    3072,
                    st,
                )
            })?;
            mark(&mut p_attn_o, &mut t0);

            let is_boundary = (l % g.attn_res_block_size) == 0;
            let resid_add = if is_boundary {
                std::ptr::null()
            } else {
                self.scratch.role[hid].as_ptr() as *const f32
            };
            check(unsafe {
                ffi::kiln_post_conv_resid(
                    self.scratch.o_proj.as_ptr() as *const f32,
                    lw.attn_post_conv.as_ptr() as *const f32,
                    micro.a_ring[vi].as_mut_ptr() as *mut f32,
                    resid_add,
                    self.scratch.pos_dev.as_ptr() as *const i32,
                    self.scratch.resid.as_mut_ptr() as *mut f32,
                    rows as i32,
                    e as i32,
                    st,
                )
            })?;

            if is_boundary {
                blocks.push(hid);
            }

            let mut ffn_ptrs = [std::ptr::null::<f32>(); 6];
            for (bi, &b_idx) in blocks.iter().enumerate() {
                ffn_ptrs[bi] = self.scratch.role[b_idx].as_ptr() as *const f32;
            }
            ffn_ptrs[blocks.len()] = self.scratch.resid.as_ptr() as *const f32;
            check(unsafe {
                ffi::kiln_attnres_mix(
                    ffn_ptrs.as_ptr(),
                    (blocks.len() + 1) as i32,
                    lw.ffn_res_query.as_ptr() as *const f32,
                    1,
                    rows as i32,
                    e as i32,
                    g.rms_eps,
                    self.scratch.mix.as_mut_ptr() as *mut f32,
                    re_floats as i64,
                    st,
                )
            })?;

            let ffn_in_ptr = if !has_msgs {
                self.scratch.mix.as_ptr() as *const f32
            } else {
                let ctrl = lw.loop_ctrl.as_ref().unwrap();
                let dest_ptr = self.scratch.mix.as_ptr() as *const f32;
                let msg_ptr = unsafe { (self.scratch.msgs.as_ptr() as *const f32).add(3 * re_floats) };
                check(unsafe {
                    ffi::kiln_ctrl_pair_norm(dest_ptr, msg_ptr, self.scratch.ctrl_pair.as_mut_ptr() as *mut f32, rows as i32, e as i32, g.rms_eps, st)
                })?;
                check(unsafe {
                    ffi::kiln_bf16_gemm_f32(ctrl.down[3].as_ptr() as *const u16, self.scratch.ctrl_pair.as_ptr() as *const f32, self.scratch.ctrl_z.as_mut_ptr() as *mut f32, rows as i32, g.gate_rank as i32, (2 * e) as i32, st)
                })?;
                check(unsafe {
                    ffi::kiln_ctrl_gain_forget_blend_bf16(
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
                self.scratch.ctrl_g.as_ptr() as *const f32
            };

            check(unsafe {
                ffi::kiln_rmsnorm_f32(
                    ffn_in_ptr,
                    lw.ffn_norm.as_ptr() as *const f32,
                    self.scratch.nrm.as_mut_ptr() as *mut f32,
                    rows as i32,
                    e as i32,
                    g.rms_eps,
                    st,
                )
            })?;

            mark(&mut p_misc, &mut t0);
            check(unsafe {
                ffi::kiln_f32_gemm_f32(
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
                ffi::kiln_moe_route_sigmoid(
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
            mark(&mut p_moe_route, &mut t0);

            let exp_ptrs_dev = overlay_layer_ptrs
                .and_then(|ov| ov.get(l).copied())
                .unwrap_or(&lw.base_expert_ptrs_dev);
            check(unsafe {
                ffi::kiln_moe_forward_overlay(
                    self.scratch.nrm.as_ptr() as *const f32,
                    self.scratch.r_ids.as_ptr() as *const i32,
                    self.scratch.r_weights.as_ptr() as *const f32,
                    exp_ptrs_dev.as_ptr() as *const u64,
                    self.scratch.moe_h.as_mut_ptr() as *mut f32,
                    self.scratch.moe_sum.as_mut_ptr() as *mut f32,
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
            mark(&mut p_moe_ffn, &mut t0);

            check(unsafe {
                ffi::kiln_post_conv_resid(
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

            // LoopCD: capture Pass-0 exit logits on last row when contrastive decoding is enabled!
            if compute_logits && !all_rows_logits && contrastive_alpha.is_some() && v.pass == 0 && l == g.loop_end - 1 {
                let last_off = (rows - 1) * e;
                let mut eptrs = [std::ptr::null::<f32>(); 6];
                for (bi, &b_idx) in blocks.iter().enumerate() {
                    eptrs[bi] = unsafe { (self.scratch.role[b_idx].as_ptr() as *const f32).add(last_off) };
                }
                eptrs[blocks.len()] = unsafe { (self.scratch.role[out_buf].as_ptr() as *const f32).add(last_off) };
                check(unsafe {
                    ffi::kiln_attnres_mix(eptrs.as_ptr(), (blocks.len() + 1) as i32, self.weights.output_res_query.as_ptr() as *const f32, 1, 1, e as i32, g.rms_eps, self.scratch.mix.as_mut_ptr() as *mut f32, e as i64, st)
                })?;
                check(unsafe {
                    ffi::kiln_rmsnorm_f32(self.scratch.mix.as_ptr() as *const f32, self.weights.output_norm.as_ptr() as *const f32, self.scratch.nrm.as_mut_ptr() as *mut f32, 1, e as i32, g.rms_eps, st)
                })?;
                check(unsafe {
                    ffi::kiln_bf16_gemm_f32(self.weights.output_weight.as_ptr() as *const u16, self.scratch.nrm.as_ptr() as *const f32, self.scratch.early_logits.as_mut_ptr() as *mut f32, 1, g.unpadded_vocab as i32, e as i32, st)
                })?;
                check(unsafe {
                    ffi::kiln_logit_softcap_f32(self.scratch.early_logits.as_mut_ptr() as *mut f32, g.unpadded_vocab as i32, g.logit_softcap, st)
                })?;
                captured_early_logits = true;
            }

            hid = if let Some(nx) = nx_visit {
                if nx.layer == g.loop_start { BUF_PRE } else { out_buf }
            } else {
                out_buf
            };
        }

        if !compute_logits {
            return Ok(());
        }

        let logit_rows = if all_rows_logits { rows } else { 1 };
        let row_off = if all_rows_logits { 0 } else { (rows - 1) * e };
        let mut head_ptrs = [std::ptr::null::<f32>(); 6];
        for (bi, &b_idx) in blocks.iter().enumerate() {
            head_ptrs[bi] = unsafe { (self.scratch.role[b_idx].as_ptr() as *const f32).add(row_off) };
        }
        head_ptrs[blocks.len()] = unsafe { (self.scratch.role[hid].as_ptr() as *const f32).add(row_off) };

        check(unsafe {
            ffi::kiln_attnres_mix(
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
            ffi::kiln_rmsnorm_f32(
                self.scratch.mix.as_ptr() as *const f32,
                self.weights.output_norm.as_ptr() as *const f32,
                self.scratch.nrm.as_mut_ptr() as *mut f32,
                logit_rows as i32,
                e as i32,
                g.rms_eps,
                st,
            )
        })?;
        check(unsafe {
            ffi::kiln_bf16_gemm_f32(
                self.weights.output_weight.as_ptr() as *const u16,
                self.scratch.nrm.as_ptr() as *const f32,
                self.scratch.logits.as_mut_ptr() as *mut f32,
                logit_rows as i32,
                g.unpadded_vocab as i32,
                e as i32,
                st,
            )
        })?;
        check(unsafe {
            ffi::kiln_logit_softcap_f32(
                self.scratch.logits.as_mut_ptr() as *mut f32,
                (logit_rows * g.unpadded_vocab) as i32,
                g.logit_softcap,
                st,
            )
        })?;

        if captured_early_logits {
            if let Some(alpha) = contrastive_alpha {
                check(unsafe {
                    ffi::kiln_contrastive_blend_f32(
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
                ffi::kiln_argmax_f32(
                    self.scratch.logits.as_ptr() as *const f32,
                    self.scratch.argmax_dev.as_mut_ptr() as *mut i32,
                    logit_rows as i32,
                    g.unpadded_vocab as i32,
                    st,
                )
            })?;
        }
        mark(&mut p_lm, &mut t0);
        if do_profile {
            let tot = p_ctrl + p_attn_proj + p_attn_core + p_attn_o + p_misc + p_moe_route + p_moe_ffn + p_lm;
            eprintln!(
                "[KILN_PROFILE] total={tot:.2}ms | ctrl+mix={p_ctrl:.2}ms attn_proj={p_attn_proj:.2}ms attn_core={p_attn_core:.2}ms attn_o={p_attn_o:.2}ms ffn_ctrl+misc={p_misc:.2}ms moe_route={p_moe_route:.2}ms moe_ffn={p_moe_ffn:.2}ms lm_head={p_lm:.2}ms"
            );
        }
        Ok(())
    }

    pub fn compact_page_to_residual(&self, arena: &mut PagedKvArenaGpu, fp8_page_id: u32, res2_page_id: u32) -> Result<()> {
        kiln_cuda_sys::residual_compact_page(&arena.fp8_pool, fp8_page_id, &mut arena.res2_pool, res2_page_id, &self.stream)?;
        self.stream.sync()?;
        Ok(())
    }
}

pub fn sample_token(logits: &[f32], temperature: f32) -> u32 {
    if temperature <= 0.0 || logits.is_empty() {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }
    let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    top.truncate(40);
    let max_l = top[0].1;
    let inv_t = 1.0 / temperature;
    let mut probs = Vec::with_capacity(top.len());
    let mut sum = 0.0f32;
    for &(idx, l) in &top {
        let p = ((l - max_l) * inv_t).exp();
        sum += p;
        probs.push((idx, p));
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(42);
    let r = ((nanos as u64).wrapping_mul(6364136223846793005).wrapping_add(1) >> 33) as f32 / (u32::MAX as f32 / 2.0) * sum;
    let mut acc = 0.0f32;
    for (idx, p) in probs {
        acc += p;
        if acc >= r {
            return idx as u32;
        }
    }
    top[0].0 as u32
}

/// Native Rust Corpus N-Gram speculative drafter (replaces C++ corpus_ngram.* patch).
pub struct CorpusNgramDrafter {
    max_n: usize,
    max_draft: usize,
}

impl Default for CorpusNgramDrafter {
    fn default() -> Self {
        Self {
            max_n: 5,
            max_draft: 6,
        }
    }
}

impl CorpusNgramDrafter {
    pub fn propose(&self, context: &[u32]) -> Vec<u32> {
        let len = context.len();
        if len < 4 {
            return Vec::new();
        }
        for n in (2..=self.max_n.min(len - 1)).rev() {
            let needle = &context[len - n..];
            for pos in (0..len - n).rev() {
                if &context[pos..pos + n] == needle {
                    let start = pos + n;
                    let end = (start + self.max_draft).min(len - n);
                    if end > start {
                        return context[start..end].to_vec();
                    }
                }
            }
        }
        Vec::new()
    }
}
