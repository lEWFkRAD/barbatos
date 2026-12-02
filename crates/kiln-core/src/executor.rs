//! Inkling-2-Mini 48-visit looped GPU executor using Split-State Paged CoW KV + Live RSI Overlay Pointer Tables.

use anyhow::{bail, Result};
use kiln_cuda_sys::{
    check, ffi, CudaStream, DeviceBuf, KILN_FP8_PAGE_BYTES, KILN_HEAD_DIM, KILN_KV_HEADS,
    KILN_PAGE_TOKENS, KILN_RES2_PAGE_BYTES,
};

use crate::weights::Inkling2Weights;

pub const MAX_EXEC_ROWS: usize = 32;
const CONV_RING_LEN: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoopScheduleMode {
    /// Exact Inkling 2 Mini 3-pass loop (48 visits).
    Exact,
    /// Loop-wise Contrastive Decoding (LoopCD): contrasts pass-3 logits against pass-1 logits.
    Contrastive { alpha: f32 },
    /// Adaptive depth override (1, 2, or 3 passes).
    Passes(usize),
}

/// GPU Micro-State for one active slot (fixed ~100 MiB regardless of 32K vs 1M context!).
/// Holds the 40 SWA visit KV rings + 48*4 short-convolution rings.
pub struct SlotMicroGpu {
    pub swa_cap: usize,
    /// Per SWA visit (indexed 0..40): FP8 K ring `[swa_cap, 8, 128]` and V ring `[swa_cap, 8, 128]`
    pub swa_k: Vec<DeviceBuf>,
    pub swa_v: Vec<DeviceBuf>,
    /// Per visit (0..48): short-conv rings (`k_ring`, `v_ring` [16, 1024]; `a_ring`, `m_ring` [16, 2304])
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

    pub fn zero_all(&mut self, stream: &CudaStream) -> Result<()> {
        for b in &mut self.swa_k { b.zero_async(stream)?; }
        for b in &mut self.swa_v { b.zero_async(stream)?; }
        for b in &mut self.k_ring { b.zero_async(stream)?; }
        for b in &mut self.v_ring { b.zero_async(stream)?; }
        for b in &mut self.a_ring { b.zero_async(stream)?; }
        for b in &mut self.m_ring { b.zero_async(stream)?; }
        Ok(())
    }

    /// Snapshot this micro-state into `dst` (for O(1) TIR rollback or CoW `fork_think`).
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

/// GPU Paged Full-Attention Arena (16-token blocks for the 8 full-attention visits)
/// + ResidualQuant INT2 compact page arena.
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

/// Forward scratch buffers shared across sequential GPU launches (sized for `max_rows`).
struct ExecScratch {
    // 8 named row buffers matching Inkling 2's walk roles:
    // 0:X0, 1:Pre, 2:I12a, 3:I12b, 4:BankOut, 5:I18, 6:H0, 7:H1
    role: [DeviceBuf; 8],
    msgs: DeviceBuf,      // [4, max_rows, E]
    mix: DeviceBuf,       // [3, max_rows, E]
    nrm: DeviceBuf,       // [3, max_rows, E]
    ctrl_pair: DeviceBuf, // [max_rows, 2*E]
    ctrl_z: DeviceBuf,    // [max_rows, gate_rank]
    ctrl_g: DeviceBuf,    // [max_rows, E]
    ctrl_f: DeviceBuf,    // [max_rows, E]

    yq: DeviceBuf,        // [max_rows, 3072]
    yr: DeviceBuf,        // [max_rows, 384]
    ygate: DeviceBuf,     // [max_rows, 3072]
    ysink: DeviceBuf,     // [max_rows, 24]
    yk: DeviceBuf,        // [max_rows, 1024]
    yv: DeviceBuf,        // [max_rows, 1024]
    yk_taps: DeviceBuf,   // [max_rows, 32]
    yv_taps: DeviceBuf,   // [max_rows, 32]

    q_prep: DeviceBuf,    // [max_rows, 3072]
    r_prep: DeviceBuf,    // [max_rows, 384]
    attn_out: DeviceBuf,  // [max_rows, 3072]
    o_proj: DeviceBuf,    // [max_rows, E]
    resid: DeviceBuf,     // [max_rows, E]

    r_logits: DeviceBuf,  // [max_rows, 128]
    r_ids: DeviceBuf,     // [max_rows, 8] i32
    r_weights: DeviceBuf, // [max_rows, 8] f32
    moe_h: DeviceBuf,     // [max_rows * 8, n_ff]
    moe_sum: DeviceBuf,   // [max_rows, E]

    logits: DeviceBuf,    // [unpadded_vocab] f32 (for last row)
    tok_dev: DeviceBuf,   // [max_rows] i32
    pos_dev: DeviceBuf,   // [max_rows] i32
    page_ids_dev: DeviceBuf,  // [max_pages] u32
    res2_ids_dev: DeviceBuf,  // [max_pages] u32
    page_enc_dev: DeviceBuf,  // [max_pages] u8
}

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
            ctrl_f: DeviceBuf::alloc(re)?,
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
            logits: DeviceBuf::alloc(unpadded_vocab * 4)?,
            tok_dev: DeviceBuf::alloc(max_rows * 4)?,
            pos_dev: DeviceBuf::alloc(max_rows * 4)?,
            page_ids_dev: DeviceBuf::alloc(max_pages * 4)?,
            res2_ids_dev: DeviceBuf::alloc(max_pages * 4)?,
            page_enc_dev: DeviceBuf::alloc(max_pages)?,
        })
    }
}

pub struct Inkling2Executor {
    pub weights: Inkling2Weights,
    pub stream: CudaStream,
    scratch: ExecScratch,
    /// Map from `visit_idx (0..48)` -> dense SWA index `0..40` (or usize::MAX for full visits)
    swa_idx_of_visit: Vec<usize>,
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
        })
    }

    /// Runs a chunk of `tokens` starting at sequence position `pos0` through all 48 visits,
    /// updating `micro` (SWA + conv rings) and `arena` (paged full-attention KV).
    /// Returns `[unpadded_vocab]` FP32 logits for the **last** token in `tokens` when `compute_logits` is true.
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
        // Process in slices of MAX_EXEC_ROWS
        let mut off = 0usize;
        let mut last_logits = None;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(MAX_EXEC_ROWS);
            let is_last_chunk = off + take == tokens.len();
            let res = self.forward_window(
                &tokens[off..off + take],
                pos0 + off,
                micro,
                arena,
                page_ids,
                res2_page_ids,
                page_encodings,
                overlay_layer_ptrs,
                mode,
                compute_logits && is_last_chunk,
            )?;
            if is_last_chunk {
                last_logits = res;
            }
            off += take;
        }
        Ok(last_logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_window(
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
        let rows = tokens.len();
        if rows > MAX_EXEC_ROWS {
            bail!("window rows {rows} > MAX_EXEC_ROWS {MAX_EXEC_ROWS}");
        }
        let g = &self.weights.geo;
        let e = g.n_embd;
        let re_floats = rows * e;
        let re_bytes = re_floats * 4;
        let st = self.stream.raw();

        // Upload tokens, positions, and page tables for this window
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let pos_i32: Vec<i32> = (0..rows).map(|i| (pos0 + i) as i32).collect();
        let tok_bytes = unsafe { std::slice::from_raw_parts(tok_i32.as_ptr() as *const u8, rows * 4) };
        let pos_bytes = unsafe { std::slice::from_raw_parts(pos_i32.as_ptr() as *const u8, rows * 4) };
        self.scratch.tok_dev.copy_from_host_async(tok_bytes, &self.stream)?;
        self.scratch.pos_dev.copy_from_host_async(pos_bytes, &self.stream)?;

        if !page_ids.is_empty() {
            let pid_bytes = unsafe { std::slice::from_raw_parts(page_ids.as_ptr() as *const u8, page_ids.len() * 4) };
            self.scratch.page_ids_dev.copy_from_host_async(pid_bytes, &self.stream)?;
        }
        if !res2_page_ids.is_empty() {
            let rid_bytes = unsafe { std::slice::from_raw_parts(res2_page_ids.as_ptr() as *const u8, res2_page_ids.len() * 4) };
            self.scratch.res2_ids_dev.copy_from_host_async(rid_bytes, &self.stream)?;
        }
        if !page_encodings.is_empty() {
            self.scratch.page_enc_dev.copy_from_host_async(page_encodings, &self.stream)?;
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

        // Build walk dynamically according to LoopScheduleMode
        let effective_passes = match mode {
            LoopScheduleMode::Exact | LoopScheduleMode::Contrastive { .. } => g.loop_passes,
            LoopScheduleMode::Passes(p) => p.clamp(1, g.loop_passes),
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
                // Mix 4 messages (Q, K, V, FFN) from previous pass's bank [mid(pass-1), BankOut]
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

            // ---- Attention Input Mix (+ Loop Controllers) + RMSNorm ----
            let n_in = if lw.is_full { 3 } else { 1 };
            let mut mix_ptrs = [std::ptr::null::<f32>(); 6];
            for (bi, &b_idx) in blocks.iter().enumerate() {
                mix_ptrs[bi] = self.scratch.role[b_idx].as_ptr() as *const f32;
            }
            mix_ptrs[blocks.len()] = self.scratch.role[hid].as_ptr() as *const f32;
            let n_states = blocks.len() + 1;

            if l == 0 {
                // Layer 0 uses X0 directly as attention input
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
                        ffi::kiln_bf16_gemm_f32(
                            ctrl.down[s].as_ptr() as *const u16,
                            self.scratch.ctrl_pair.as_ptr() as *const f32,
                            self.scratch.ctrl_z.as_mut_ptr() as *mut f32,
                            rows as i32,
                            g.gate_rank as i32,
                            (2 * e) as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::kiln_bf16_gemm_f32(
                            ctrl.gain[s].as_ptr() as *const u16,
                            self.scratch.ctrl_z.as_ptr() as *const f32,
                            self.scratch.ctrl_g.as_mut_ptr() as *mut f32,
                            rows as i32,
                            e as i32,
                            g.gate_rank as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::kiln_bf16_gemm_f32(
                            ctrl.forget[s].as_ptr() as *const u16,
                            self.scratch.ctrl_z.as_ptr() as *const f32,
                            self.scratch.ctrl_f.as_mut_ptr() as *mut f32,
                            rows as i32,
                            e as i32,
                            g.gate_rank as i32,
                            st,
                        )
                    })?;
                    // Blend into ctrl_g scratch then RMSNorm into nrm[s]
                    check(unsafe {
                        ffi::kiln_ctrl_blend(
                            dest_ptr,
                            msg_ptr,
                            self.scratch.ctrl_g.as_ptr() as *const f32,
                            self.scratch.ctrl_f.as_ptr() as *const f32,
                            self.scratch.ctrl_g.as_mut_ptr() as *mut f32,
                            rows as i32,
                            e as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::kiln_rmsnorm_f32(
                            self.scratch.ctrl_g.as_ptr() as *const f32,
                            norms[s].as_ptr() as *const f32,
                            out_nrm,
                            rows as i32,
                            e as i32,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
            }

            let xq_ptr = self.scratch.nrm.as_ptr() as *const f32;
            let xk_ptr = if lw.is_full || has_msgs {
                unsafe { xq_ptr.add(re_floats) }
            } else {
                xq_ptr
            };
            let xv_ptr = if lw.is_full || has_msgs {
                unsafe { xq_ptr.add(2 * re_floats) }
            } else {
                xq_ptr
            };

            // ---- Q, Rel, Gate, Sink, K, V (+ dynamic conv taps on Full layers) Projections ----
            check(unsafe { ffi::kiln_q8_0_gemm_f32(lw.attn_q.as_ptr(), xq_ptr, self.scratch.yq.as_mut_ptr() as *mut f32, rows as i32, 3072, e as i32, st) })?;
            check(unsafe { ffi::kiln_q8_0_gemm_f32(lw.attn_rel.as_ptr(), xq_ptr, self.scratch.yr.as_mut_ptr() as *mut f32, rows as i32, 384, e as i32, st) })?;
            check(unsafe { ffi::kiln_q8_0_gemm_f32(lw.attn_gate.as_ptr(), xq_ptr, self.scratch.ygate.as_mut_ptr() as *mut f32, rows as i32, 3072, e as i32, st) })?;
            check(unsafe { ffi::kiln_q8_0_gemm_f32(lw.attn_sink.as_ptr(), xq_ptr, self.scratch.ysink.as_mut_ptr() as *mut f32, rows as i32, 24, e as i32, st) })?;
            check(unsafe { ffi::kiln_q8_0_gemm_f32(lw.attn_k.as_ptr(), xk_ptr, self.scratch.yk.as_mut_ptr() as *mut f32, rows as i32, 1024, e as i32, st) })?;
            check(unsafe { ffi::kiln_q8_0_gemm_f32(lw.attn_v.as_ptr(), xv_ptr, self.scratch.yv.as_mut_ptr() as *mut f32, rows as i32, 1024, e as i32, st) })?;
            if lw.is_full {
                check(unsafe { ffi::kiln_q8_0_gemm_f32(lw.attn_k_conv_proj.as_ref().unwrap().as_ptr(), xk_ptr, self.scratch.yk_taps.as_mut_ptr() as *mut f32, rows as i32, 32, e as i32, st) })?;
                check(unsafe { ffi::kiln_q8_0_gemm_f32(lw.attn_v_conv_proj.as_ref().unwrap().as_ptr(), xv_ptr, self.scratch.yv_taps.as_mut_ptr() as *mut f32, rows as i32, 32, e as i32, st) })?;
            }

            // ---- Attention Prep + KV Store + Attention ----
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

            // ---- Output Projection + Post-Attention Conv + Block Residual ----
            check(unsafe {
                ffi::kiln_q8_0_gemm_f32(
                    lw.attn_output.as_ptr(),
                    self.scratch.attn_out.as_ptr() as *const f32,
                    self.scratch.o_proj.as_mut_ptr() as *mut f32,
                    rows as i32,
                    e as i32,
                    3072,
                    st,
                )
            })?;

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

            // If this layer is a block boundary, its input `hid` joins finished blocks before FFN mix!
            if is_boundary {
                blocks.push(hid);
            }

            // ---- FFN Mix (+ Loop Controller 3) + RMSNorm ----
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
                    ffi::kiln_bf16_gemm_f32(ctrl.gain[3].as_ptr() as *const u16, self.scratch.ctrl_z.as_ptr() as *const f32, self.scratch.ctrl_g.as_mut_ptr() as *mut f32, rows as i32, e as i32, g.gate_rank as i32, st)
                })?;
                check(unsafe {
                    ffi::kiln_bf16_gemm_f32(ctrl.forget[3].as_ptr() as *const u16, self.scratch.ctrl_z.as_ptr() as *const f32, self.scratch.ctrl_f.as_mut_ptr() as *mut f32, rows as i32, e as i32, g.gate_rank as i32, st)
                })?;
                check(unsafe {
                    ffi::kiln_ctrl_blend(dest_ptr, msg_ptr, self.scratch.ctrl_g.as_ptr() as *const f32, self.scratch.ctrl_f.as_ptr() as *const f32, self.scratch.ctrl_g.as_mut_ptr() as *mut f32, rows as i32, e as i32, st)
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

            // ---- MoE Router + Live RSI Overlay Expert Dispatch ----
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

            // ---- Post-FFN Conv + Residual -> role[out_buf] ----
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

            // Advance `hid` (a later pass reads Pre again!)
            hid = if let Some(nx) = nx_visit {
                if nx.layer == g.loop_start { BUF_PRE } else { out_buf }
            } else {
                out_buf
            };
        }

        if !compute_logits {
            self.stream.sync()?;
            return Ok(None);
        }

        // ---- Final Output Mix + RMSNorm + BF16 LM Head + Softcap (last row only) ----
        let last_row_off = (rows - 1) * e;
        let mut head_ptrs = [std::ptr::null::<f32>(); 6];
        for (bi, &b_idx) in blocks.iter().enumerate() {
            head_ptrs[bi] = unsafe { (self.scratch.role[b_idx].as_ptr() as *const f32).add(last_row_off) };
        }
        head_ptrs[blocks.len()] = unsafe { (self.scratch.role[hid].as_ptr() as *const f32).add(last_row_off) };

        check(unsafe {
            ffi::kiln_attnres_mix(
                head_ptrs.as_ptr(),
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
            ffi::kiln_rmsnorm_f32(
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
            ffi::kiln_bf16_gemm_f32(
                self.weights.output_weight.as_ptr() as *const u16,
                self.scratch.nrm.as_ptr() as *const f32,
                self.scratch.logits.as_mut_ptr() as *mut f32,
                1,
                g.unpadded_vocab as i32,
                e as i32,
                st,
            )
        })?;
        check(unsafe {
            ffi::kiln_logit_softcap_f32(
                self.scratch.logits.as_mut_ptr() as *mut f32,
                g.unpadded_vocab as i32,
                g.logit_softcap,
                st,
            )
        })?;

        let mut logits_host = vec![0.0f32; g.unpadded_vocab];
        let logits_bytes = unsafe {
            std::slice::from_raw_parts_mut(logits_host.as_mut_ptr() as *mut u8, logits_host.len() * 4)
        };
        self.scratch.logits.copy_to_host_async(logits_bytes, &self.stream)?;
        self.stream.sync()?;
        Ok(Some(logits_host))
    }

    pub fn compact_page_to_residual(&self, arena: &mut PagedKvArenaGpu, fp8_page_id: u32, res2_page_id: u32) -> Result<()> {
        kiln_cuda_sys::residual_compact_page(&arena.fp8_pool, fp8_page_id, &mut arena.res2_pool, res2_page_id, &self.stream)?;
        self.stream.sync()?;
        Ok(())
    }
}

/// Simple deterministic & nucleus sampler.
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
    // Softmax + top-k=40 sampling with fast xorshift RNG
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
            max_draft: 8,
        }
    }
}

impl CorpusNgramDrafter {
    pub fn propose(&self, context: &[u32]) -> Vec<u32> {
        let len = context.len();
        if len < 3 {
            return Vec::new();
        }
        for n in (2..=self.max_n.min(len - 1)).rev() {
            let needle = &context[len - n..];
            // Search backwards for most recent occurrence in context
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
