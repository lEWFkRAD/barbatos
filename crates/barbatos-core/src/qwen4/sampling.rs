//! Qwen4 sampling parameters, GPU penalty staging, and RNG parameter packing.

use anyhow::Result;

use super::{Qwen4Executor, Qwen4SlotStateGpu};

pub(super) const QWEN4_PENALTY_WINDOW: usize = 1024;
pub(super) const QWEN4_PENALTY_MAX_UNIQUE: usize = 1024;

/// Per-request sampling parameters for GPU `barbatos_sample_topkp_f32` + `barbatos_apply_penalties_f32`.
/// When `temperature <= 0.0`, selects exact greedy argmax (after any active logit penalties).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4SamplingParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    /// Optional OpenAI-style explicit sampling seed. When `None`, entropy advances per call.
    pub seed: Option<u64>,
    /// Optional hard-banned token IDs (masked to `-1e30f` inside `barbatos_apply_penalties_f32`).
    pub banned_tokens: [u32; 4],
    pub banned_len: u8,
}

impl Qwen4SamplingParams {
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
            banned_tokens: [0; 4],
            banned_len: 0,
        }
    }

    /// Qwen3.5/4 recommended sampling defaults (`top_k=20, top_p=0.95, min_p=0.0`) with optional overrides.
    pub fn for_qwen4(
        temperature: f32,
        top_k: Option<i32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
    ) -> Self {
        Self {
            temperature,
            top_k: top_k.unwrap_or(20),
            top_p: top_p.unwrap_or(0.95),
            min_p: min_p.unwrap_or(0.0),
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
            banned_tokens: [0; 4],
            banned_len: 0,
        }
    }

    pub fn with_penalties(
        mut self,
        presence_penalty: f32,
        frequency_penalty: f32,
        repetition_penalty: f32,
    ) -> Self {
        self.presence_penalty = presence_penalty.clamp(-2.0, 2.0);
        self.frequency_penalty = frequency_penalty.clamp(-2.0, 2.0);
        self.repetition_penalty = if repetition_penalty.is_finite() && repetition_penalty > 0.0 {
            repetition_penalty.clamp(0.1, 4.0)
        } else {
            1.0
        };
        self
    }

    /// Attach up to 4 hard-banned token IDs (e.g. `<tool_call>` inside `fork_think` branches).
    pub fn with_banned_tokens(mut self, tokens: &[u32]) -> Self {
        self.banned_tokens = [0; 4];
        self.banned_len = 0;
        for &tok in tokens {
            let n = self.banned_len as usize;
            if n >= self.banned_tokens.len() {
                break;
            }
            if !self.banned_tokens[..n].contains(&tok) {
                self.banned_tokens[n] = tok;
                self.banned_len += 1;
            }
        }
        self
    }

    /// Attach an explicit request seed (`None` restores per-call entropy).
    pub fn with_seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }

    pub fn has_penalties(&self) -> bool {
        self.presence_penalty.abs() > 1e-6
            || self.frequency_penalty.abs() > 1e-6
            || (self.repetition_penalty - 1.0).abs() > 1e-6
    }

    pub fn has_bans(&self) -> bool {
        self.banned_len > 0
    }

    pub fn has_logit_modifiers(&self) -> bool {
        self.has_penalties() || self.has_bans()
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(crate) struct SampleTopKpParamsGpu {
    pub(crate) inv_temp: f32,
    pub(crate) min_p: f32,
    pub(crate) top_p: f32,
    pub(crate) top_k: i32,
    pub(crate) seed: u64,
    pub(crate) per_row: u32,
    pub(crate) pad: u32,
}

#[inline]
pub(super) fn slot_has_active_penalties(
    slot: &Qwen4SlotStateGpu,
    sampling: Qwen4SamplingParams,
) -> bool {
    (sampling.has_penalties() && !slot.gen_penalty_counts.is_empty()) || sampling.has_bans()
}

impl Qwen4Executor {
    pub(super) fn make_sample_param_gpu(
        s: Qwen4SamplingParams,
        salt: u64,
        per_row: bool,
    ) -> SampleTopKpParamsGpu {
        static RNG_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let ctr = RNG_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e37_79b9_7f4a_7c15);
        let seed = if let Some(user_seed) = s.seed {
            splitmix64(user_seed ^ salt)
        } else {
            nanos.wrapping_mul(0xbf58_476d_1ce4_e5b9)
                ^ ctr.wrapping_mul(0x94d0_49bb_1331_11eb)
                ^ salt
        };
        let inv_temp = if s.temperature > 0.0 {
            1.0 / s.temperature
        } else {
            0.0
        };
        SampleTopKpParamsGpu {
            inv_temp,
            min_p: s.min_p.clamp(0.0, 1.0),
            top_p: s.top_p.clamp(0.0, 1.0),
            top_k: s.top_k.max(0),
            seed,
            per_row: if per_row { 1 } else { 0 },
            pad: 0,
        }
    }

    pub(super) fn stage_penalties_for_single_slot(
        &mut self,
        slot: &Qwen4SlotStateGpu,
        sampling: Qwen4SamplingParams,
        rows: usize,
    ) -> Result<()> {
        let desc_size = std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>();
        let descs_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.pen_descs_pinned.as_mut_ptr()
                    as *mut barbatos_cuda_sys::BarbatosLogitPenaltyDesc,
                rows,
            )
        };
        for d in descs_slice.iter_mut() {
            *d = barbatos_cuda_sys::BarbatosLogitPenaltyDesc::default();
        }
        let ban_n = (sampling.banned_len as usize).min(sampling.banned_tokens.len());
        let has_pen = sampling.has_penalties() && !slot.gen_penalty_counts.is_empty();
        if has_pen || ban_n > 0 {
            let max_pen = QWEN4_PENALTY_MAX_UNIQUE.saturating_sub(ban_n);
            let pen_n = if has_pen {
                slot.gen_penalty_counts.len().min(max_pen)
            } else {
                0
            };
            let total_entries = pen_n + ban_n;
            let ids_p = unsafe {
                std::slice::from_raw_parts_mut(
                    self.scratch.pen_ids_pinned.as_mut_ptr() as *mut i32,
                    total_entries,
                )
            };
            let cnts_p = unsafe {
                std::slice::from_raw_parts_mut(
                    self.scratch.pen_counts_pinned.as_mut_ptr() as *mut u16,
                    total_entries,
                )
            };
            let mut idx = 0usize;
            if has_pen {
                for (&tok, &cnt) in slot.gen_penalty_counts.iter().take(pen_n) {
                    ids_p[idx] = tok as i32;
                    // Reserve 0xFFFF for hard logit bans inside apply_penalties_f32_kernel.
                    cnts_p[idx] = cnt.min(0xFFFE);
                    idx += 1;
                }
            }
            for &btok in &sampling.banned_tokens[..ban_n] {
                ids_p[idx] = btok as i32;
                cnts_p[idx] = 0xFFFFu16;
                idx += 1;
            }
            self.scratch.pen_ids_dev.copy_from_host_async(
                &self.scratch.pen_ids_pinned.as_slice()[..idx * 4],
                &self.stream,
            )?;
            self.scratch.pen_counts_dev.copy_from_host_async(
                &self.scratch.pen_counts_pinned.as_slice()[..idx * 2],
                &self.stream,
            )?;
            let desc = barbatos_cuda_sys::BarbatosLogitPenaltyDesc {
                presence_penalty: sampling.presence_penalty,
                frequency_penalty: sampling.frequency_penalty,
                repetition_penalty: sampling.repetition_penalty,
                n_entries: idx as i32,
                entry_offset: 0,
                pad0: if ban_n > 0 { 1 } else { 0 },
                pad1: 0,
                pad2: 0,
            };
            for d in descs_slice.iter_mut() {
                *d = desc;
            }
        }
        self.scratch.pen_descs_dev.copy_from_host_async(
            &self.scratch.pen_descs_pinned.as_slice()[..rows * desc_size],
            &self.stream,
        )?;
        Ok(())
    }

    pub(super) fn stage_penalties_for_batch_slots(
        &mut self,
        slots: &[&mut Qwen4SlotStateGpu],
        samplings: &[Qwen4SamplingParams],
        rows_per_lane: usize,
    ) -> Result<()> {
        let total_rows = slots.len() * rows_per_lane;
        let desc_size = std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>();
        let max_ids = self.scratch.pen_ids_pinned.bytes() / 4;
        let descs_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.pen_descs_pinned.as_mut_ptr()
                    as *mut barbatos_cuda_sys::BarbatosLogitPenaltyDesc,
                total_rows,
            )
        };
        for d in descs_slice.iter_mut() {
            *d = barbatos_cuda_sys::BarbatosLogitPenaltyDesc::default();
        }
        let ids_p = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.pen_ids_pinned.as_mut_ptr() as *mut i32,
                max_ids,
            )
        };
        let cnts_p = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.pen_counts_pinned.as_mut_ptr() as *mut u16,
                max_ids,
            )
        };
        let mut cursor = 0usize;
        for (bi, (s, &sp)) in slots.iter().zip(samplings.iter()).enumerate() {
            let ban_n = (sp.banned_len as usize).min(sp.banned_tokens.len());
            let has_pen = sp.has_penalties() && !s.gen_penalty_counts.is_empty();
            if has_pen || ban_n > 0 {
                let off = cursor;
                let max_pen = QWEN4_PENALTY_MAX_UNIQUE.saturating_sub(ban_n);
                if has_pen {
                    let n_entries = s.gen_penalty_counts.len().min(max_pen);
                    for (&tok, &cnt) in s.gen_penalty_counts.iter().take(n_entries) {
                        if cursor < max_ids {
                            ids_p[cursor] = tok as i32;
                            cnts_p[cursor] = cnt.min(0xFFFE);
                            cursor += 1;
                        }
                    }
                }
                for &btok in &sp.banned_tokens[..ban_n] {
                    if cursor < max_ids {
                        ids_p[cursor] = btok as i32;
                        cnts_p[cursor] = 0xFFFFu16;
                        cursor += 1;
                    }
                }
                let n_total = cursor - off;
                let desc = barbatos_cuda_sys::BarbatosLogitPenaltyDesc {
                    presence_penalty: sp.presence_penalty,
                    frequency_penalty: sp.frequency_penalty,
                    repetition_penalty: sp.repetition_penalty,
                    n_entries: n_total as i32,
                    entry_offset: off as i32,
                    pad0: if ban_n > 0 { 1 } else { 0 },
                    pad1: 0,
                    pad2: 0,
                };
                for r in 0..rows_per_lane {
                    descs_slice[bi * rows_per_lane + r] = desc;
                }
            }
        }
        if cursor > 0 {
            self.scratch.pen_ids_dev.copy_from_host_async(
                &self.scratch.pen_ids_pinned.as_slice()[..cursor * 4],
                &self.stream,
            )?;
            self.scratch.pen_counts_dev.copy_from_host_async(
                &self.scratch.pen_counts_pinned.as_slice()[..cursor * 2],
                &self.stream,
            )?;
        }
        self.scratch.pen_descs_dev.copy_from_host_async(
            &self.scratch.pen_descs_pinned.as_slice()[..total_rows * desc_size],
            &self.stream,
        )?;
        Ok(())
    }

    /// Stage penalties for an indexed subset of batch lanes (e.g. GPU-drafted lanes inside
    /// `speculative_batch_step_sampled_with_overlay` when some lanes hit prompt lookup).
    pub(super) fn stage_penalties_for_subset_slots(
        &mut self,
        slots: &[&mut Qwen4SlotStateGpu],
        samplings: &[Qwen4SamplingParams],
        lane_indices: &[usize],
        rows_per_lane: usize,
    ) -> Result<()> {
        let total_rows = lane_indices.len() * rows_per_lane;
        let desc_size = std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>();
        let max_ids = self.scratch.pen_ids_pinned.bytes() / 4;
        let descs_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.pen_descs_pinned.as_mut_ptr()
                    as *mut barbatos_cuda_sys::BarbatosLogitPenaltyDesc,
                total_rows,
            )
        };
        for d in descs_slice.iter_mut() {
            *d = barbatos_cuda_sys::BarbatosLogitPenaltyDesc::default();
        }
        let ids_p = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.pen_ids_pinned.as_mut_ptr() as *mut i32,
                max_ids,
            )
        };
        let cnts_p = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.pen_counts_pinned.as_mut_ptr() as *mut u16,
                max_ids,
            )
        };
        let mut cursor = 0usize;
        for (out_bi, &bi) in lane_indices.iter().enumerate() {
            let s = &slots[bi];
            let sp = samplings[bi];
            let ban_n = (sp.banned_len as usize).min(sp.banned_tokens.len());
            let has_pen = sp.has_penalties() && !s.gen_penalty_counts.is_empty();
            if has_pen || ban_n > 0 {
                let off = cursor;
                let max_pen = QWEN4_PENALTY_MAX_UNIQUE.saturating_sub(ban_n);
                if has_pen {
                    let n_entries = s.gen_penalty_counts.len().min(max_pen);
                    for (&tok, &cnt) in s.gen_penalty_counts.iter().take(n_entries) {
                        if cursor < max_ids {
                            ids_p[cursor] = tok as i32;
                            cnts_p[cursor] = cnt.min(0xFFFE);
                            cursor += 1;
                        }
                    }
                }
                for &btok in &sp.banned_tokens[..ban_n] {
                    if cursor < max_ids {
                        ids_p[cursor] = btok as i32;
                        cnts_p[cursor] = 0xFFFFu16;
                        cursor += 1;
                    }
                }
                let n_total = cursor - off;
                let desc = barbatos_cuda_sys::BarbatosLogitPenaltyDesc {
                    presence_penalty: sp.presence_penalty,
                    frequency_penalty: sp.frequency_penalty,
                    repetition_penalty: sp.repetition_penalty,
                    n_entries: n_total as i32,
                    entry_offset: off as i32,
                    pad0: if ban_n > 0 { 1 } else { 0 },
                    pad1: 0,
                    pad2: 0,
                };
                for r in 0..rows_per_lane {
                    descs_slice[out_bi * rows_per_lane + r] = desc;
                }
            }
        }
        if cursor > 0 {
            self.scratch.pen_ids_dev.copy_from_host_async(
                &self.scratch.pen_ids_pinned.as_slice()[..cursor * 4],
                &self.stream,
            )?;
            self.scratch.pen_counts_dev.copy_from_host_async(
                &self.scratch.pen_counts_pinned.as_slice()[..cursor * 2],
                &self.stream,
            )?;
        }
        self.scratch.draft_pen_descs_dev.copy_from_host_async(
            &self.scratch.pen_descs_pinned.as_slice()[..total_rows * desc_size],
            &self.stream,
        )?;
        Ok(())
    }

    /// Jointly stage penalties for BOTH DFlash2 draft (`gpu_indices × n_drafts` in disjoint
    /// `draft_pen_descs_dev`) and target verification (`slots.len() × k_steps` in `pen_descs_dev`),
    /// uploading `pen_ids_dev` and `pen_counts_dev` ONCE per step for zero-sync Draft -> Verify!
    pub(super) fn stage_penalties_for_draft_and_verify(
        &mut self,
        slots: &[&mut Qwen4SlotStateGpu],
        samplings: &[Qwen4SamplingParams],
        gpu_indices: &[usize],
        n_drafts: usize,
        k_steps: usize,
    ) -> Result<()> {
        let b_len = slots.len();
        let verify_rows = b_len * k_steps;
        let draft_rows = gpu_indices.len() * n_drafts;
        let desc_size = std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>();
        let max_ids = self.scratch.pen_ids_pinned.bytes() / 4;
        let verify_descs = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.pen_descs_pinned.as_mut_ptr()
                    as *mut barbatos_cuda_sys::BarbatosLogitPenaltyDesc,
                verify_rows,
            )
        };
        for d in verify_descs.iter_mut() {
            *d = barbatos_cuda_sys::BarbatosLogitPenaltyDesc::default();
        }
        let draft_descs = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.draft_pen_descs_pinned.as_mut_ptr()
                    as *mut barbatos_cuda_sys::BarbatosLogitPenaltyDesc,
                draft_rows,
            )
        };
        for d in draft_descs.iter_mut() {
            *d = barbatos_cuda_sys::BarbatosLogitPenaltyDesc::default();
        }
        let ids_p = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.pen_ids_pinned.as_mut_ptr() as *mut i32,
                max_ids,
            )
        };
        let cnts_p = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.pen_counts_pinned.as_mut_ptr() as *mut u16,
                max_ids,
            )
        };
        let mut slot_descs = [barbatos_cuda_sys::BarbatosLogitPenaltyDesc::default();
            super::QWEN4_BATCH_SPEC_MAX_B_SPEC24];
        let mut cursor = 0usize;
        for (bi, (s, &sp)) in slots.iter().zip(samplings.iter()).enumerate() {
            let ban_n = (sp.banned_len as usize).min(sp.banned_tokens.len());
            let has_pen = sp.has_penalties() && !s.gen_penalty_counts.is_empty();
            if has_pen || ban_n > 0 {
                let off = cursor;
                let max_pen = QWEN4_PENALTY_MAX_UNIQUE.saturating_sub(ban_n);
                if has_pen {
                    let n_entries = s.gen_penalty_counts.len().min(max_pen);
                    for (&tok, &cnt) in s.gen_penalty_counts.iter().take(n_entries) {
                        if cursor < max_ids {
                            ids_p[cursor] = tok as i32;
                            cnts_p[cursor] = cnt.min(0xFFFE);
                            cursor += 1;
                        }
                    }
                }
                for &btok in &sp.banned_tokens[..ban_n] {
                    if cursor < max_ids {
                        ids_p[cursor] = btok as i32;
                        cnts_p[cursor] = 0xFFFFu16;
                        cursor += 1;
                    }
                }
                let n_total = cursor - off;
                let desc = barbatos_cuda_sys::BarbatosLogitPenaltyDesc {
                    presence_penalty: sp.presence_penalty,
                    frequency_penalty: sp.frequency_penalty,
                    repetition_penalty: sp.repetition_penalty,
                    n_entries: n_total as i32,
                    entry_offset: off as i32,
                    pad0: if ban_n > 0 { 1 } else { 0 },
                    pad1: 0,
                    pad2: 0,
                };
                if bi < slot_descs.len() {
                    slot_descs[bi] = desc;
                }
                for r in 0..k_steps {
                    verify_descs[bi * k_steps + r] = desc;
                }
            }
        }
        for (out_bi, &bi) in gpu_indices.iter().enumerate() {
            if bi < slot_descs.len() {
                let desc = slot_descs[bi];
                for d in 0..n_drafts {
                    draft_descs[out_bi * n_drafts + d] = desc;
                }
            }
        }
        if cursor > 0 {
            self.scratch.pen_ids_dev.copy_from_host_async(
                &self.scratch.pen_ids_pinned.as_slice()[..cursor * 4],
                &self.stream,
            )?;
            self.scratch.pen_counts_dev.copy_from_host_async(
                &self.scratch.pen_counts_pinned.as_slice()[..cursor * 2],
                &self.stream,
            )?;
        }
        if draft_rows > 0 {
            self.scratch.draft_pen_descs_dev.copy_from_host_async(
                &self.scratch.draft_pen_descs_pinned.as_slice()[..draft_rows * desc_size],
                &self.stream,
            )?;
        }
        self.scratch.pen_descs_dev.copy_from_host_async(
            &self.scratch.pen_descs_pinned.as_slice()[..verify_rows * desc_size],
            &self.stream,
        )?;
        Ok(())
    }

    /// Packed adaptive-verification penalty staging: each lane owns a contiguous
    /// row block `[row_start..row_start + row_len)` described by
    /// `BarbatosPackedLaneDesc`. Mirrors `stage_penalties_for_batch_slots` but
    /// indexes descriptors by the per-lane packed row range.
    pub(super) fn stage_penalties_for_packed_slots(
        &mut self,
        slots: &[&mut Qwen4SlotStateGpu],
        samplings: &[Qwen4SamplingParams],
        lane_descs: &[super::packed_verify::staging::BarbatosPackedLaneDesc],
        total_rows: usize,
    ) -> Result<()> {
        use anyhow::bail;
        if lane_descs.len() != slots.len() {
            bail!(
                "packed penalty staging lane mismatch: descs={} slots={}",
                lane_descs.len(),
                slots.len()
            );
        }
        if samplings.len() < slots.len() {
            bail!(
                "packed penalty staging sampling mismatch: samplings={} slots={}",
                samplings.len(),
                slots.len()
            );
        }
        let desc_size = std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>();
        if total_rows > self.scratch.pen_descs_pinned.bytes() / desc_size
            || total_rows > self.scratch.pen_descs_dev.bytes() / desc_size
        {
            bail!(
                "packed penalty staging rows={total_rows} exceeds penalty desc capacity"
            );
        }
        let max_ids = self.scratch.pen_ids_pinned.bytes() / 4;
        let descs_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.pen_descs_pinned.as_mut_ptr()
                    as *mut barbatos_cuda_sys::BarbatosLogitPenaltyDesc,
                total_rows,
            )
        };
        for d in descs_slice.iter_mut() {
            *d = barbatos_cuda_sys::BarbatosLogitPenaltyDesc::default();
        }
        let ids_p = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.pen_ids_pinned.as_mut_ptr() as *mut i32,
                max_ids,
            )
        };
        let cnts_p = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.pen_counts_pinned.as_mut_ptr() as *mut u16,
                max_ids,
            )
        };
        let mut cursor = 0usize;
        for (bi, (s, &sp)) in slots.iter().zip(samplings.iter()).enumerate() {
            let d = &lane_descs[bi];
            if d.row_start < 0 || d.row_len <= 0 {
                bail!(
                    "packed penalty staging lane {bi} invalid row range: start={} len={}",
                    d.row_start,
                    d.row_len
                );
            }
            let row_start = d.row_start as usize;
            let row_len = d.row_len as usize;
            let row_end = row_start
                .checked_add(row_len)
                .ok_or_else(|| anyhow::anyhow!("packed penalty row range overflow"))?;
            if row_end > total_rows || row_end > descs_slice.len() {
                bail!(
                    "packed penalty staging lane {bi} row range {row_start}..{row_end} exceeds total_rows={total_rows}"
                );
            }
            let ban_n = (sp.banned_len as usize).min(sp.banned_tokens.len());
            let has_pen = sp.has_penalties() && !s.gen_penalty_counts.is_empty();
            if has_pen || ban_n > 0 {
                let off = cursor;
                let max_pen = QWEN4_PENALTY_MAX_UNIQUE.saturating_sub(ban_n);
                if has_pen {
                    let n_entries = s.gen_penalty_counts.len().min(max_pen);
                    for (&tok, &cnt) in s.gen_penalty_counts.iter().take(n_entries) {
                        if cursor < max_ids {
                            ids_p[cursor] = tok as i32;
                            cnts_p[cursor] = cnt.min(0xFFFE);
                            cursor += 1;
                        }
                    }
                }
                for &btok in &sp.banned_tokens[..ban_n] {
                    if cursor < max_ids {
                        ids_p[cursor] = btok as i32;
                        cnts_p[cursor] = 0xFFFFu16;
                        cursor += 1;
                    }
                }
                let n_total = cursor - off;
                let desc = barbatos_cuda_sys::BarbatosLogitPenaltyDesc {
                    presence_penalty: sp.presence_penalty,
                    frequency_penalty: sp.frequency_penalty,
                    repetition_penalty: sp.repetition_penalty,
                    n_entries: n_total as i32,
                    entry_offset: off as i32,
                    pad0: if ban_n > 0 { 1 } else { 0 },
                    pad1: 0,
                    pad2: 0,
                };
                for r in row_start..row_end {
                    descs_slice[r] = desc;
                }
            }
        }
        if cursor > 0 {
            self.scratch.pen_ids_dev.copy_from_host_async(
                &self.scratch.pen_ids_pinned.as_slice()[..cursor * 4],
                &self.stream,
            )?;
            self.scratch.pen_counts_dev.copy_from_host_async(
                &self.scratch.pen_counts_pinned.as_slice()[..cursor * 2],
                &self.stream,
            )?;
        }
        self.scratch.pen_descs_dev.copy_from_host_async(
            &self.scratch.pen_descs_pinned.as_slice()[..total_rows * desc_size],
            &self.stream,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_seed_is_deterministic_and_salt_sensitive() {
        let p = Qwen4SamplingParams::for_qwen4(0.8, None, None, None)
            .with_seed(Some(0xDEAD_BEEF));
        let a = Qwen4Executor::make_sample_param_gpu(p, 42, true).seed;
        let b = Qwen4Executor::make_sample_param_gpu(p, 42, true).seed;
        assert_eq!(a, b);
        assert_eq!(a, splitmix64(0xDEAD_BEEF ^ 42));
        let c = Qwen4Executor::make_sample_param_gpu(p, 43, true).seed;
        assert_ne!(a, c);
    }

    #[test]
    fn omitted_seed_advances_entropy_across_calls() {
        let p = Qwen4SamplingParams::greedy();
        assert_eq!(p.seed, None);
        let a = Qwen4Executor::make_sample_param_gpu(p, 7, true).seed;
        let b = Qwen4Executor::make_sample_param_gpu(p, 7, true).seed;
        assert_ne!(a, b);
    }
}
