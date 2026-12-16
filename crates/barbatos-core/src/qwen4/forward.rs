//! Qwen4 forward pass stages (embed/PLE, HC, GDN, QSA, MoE, Loop v4, LM head) and chunk entrypoints.

use std::sync::{Arc, Mutex};

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaEvent, CudaGraphExec, CudaStream, DeviceBuf};
use barbatos_loader::ModelPack;

use crate::qwen4::graph_probe::{Bank as GraphBank, Shape as GraphShape};
use crate::qwen4_dflash2::{
    OverlapTapCommitSpec, Qwen4TapMode, QDF2_BLOCK, QDF2_MAX_DRAFTS, QDF2_RING_CAP, QDF2_TAPS,
    QDF2_WIDTH,
};
use crate::qwen4_weights::{Nvfp4DenseMatrix, Qwen4HcWeights, Qwen4MixerWeights};

use super::graphs::{
    cuda_free_vram_bytes, evict_one_prefer_pred, graph_capture_min_free_bytes, has_free_vram_bytes,
    needs_batch_lane_grow, qwen4_graphs_enabled, QWEN4_MAX_MIXED_GRAPH_CACHE,
};
use super::sampling::{Qwen4SamplingParams, SampleTopKpParamsGpu};
use super::vision_splice::{
    image_row_positions, splice_vision_rows_device, splice_vision_rows_host,
    validate_vision_splice, Qwen4VisionEmbeddings, VisionChunkCursor,
};
use super::scratch::{compute_ple_row_ids, Qwen4Scratch};
use super::slot::{
    KvQuant, QsaBatchSlotGpu, Qwen4SlotStateGpu, Qwen4SlotTarget, TopKLogitSummary,
    ACTIVE_QWEN4_LOOP_FP,
};
use super::spec_trait::{Qwen4DraftBackend, Qwen4Drafter, SpecMethod, SpecTapRequest};
use super::{
    qwen4_batch_spec_max_b, qwen4_batch_spec_max_k, qwen4_max_batch_decode, Qwen4Executor,
    QWEN4_BATCH_SPEC_MAX_ROWS, QWEN4_MAX_BATCH_DECODE, QWEN4_MAX_EXEC_ROWS,
    QWEN4_QSA_MAX_IDX_BLOCKS,
};

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ForwardSpecOpts {
    /// Skip redundant 4-launch `barbatos_sample_topkp_f32` when exact rejection sampling
    /// (`barbatos_spec_reject_verify_f32`) consumes verify logits directly.
    pub skip_verify_sample_topkp: bool,
    /// Optional pre-staged DFlash2 `commit_taps_batch` spec to fork onto `df2.side_stream`
    /// right after tap #4 completes and join back before `forward_chunk_inner` exits.
    pub overlap_tap_commit: Option<OverlapTapCommitSpec>,
}

struct ForwardCtx {
    fast: super::verify_fast::Paths,
    rows: usize,
    rows_i: i32,
    h_dim: i32,
    hc_c: i32,
    hc_dim: i32,
    pos_start: i32,
    eff_passes: usize,
    n_lin_visits: usize,
    is_batch: bool,
    is_batch_spec: bool,
    is_tree_spec: bool,
    mixed_prefill_rows: usize,
    mixed_qsa_regime: u8,
    use_dpos: bool,
    ple_preloaded: bool,
    compute_last_logits: bool,
    topk_in_stream: Option<usize>,
    capture_spec_snaps: bool,
    skip_verify_sample_topkp: bool,
    overlap_tap_commit: Option<OverlapTapCommitSpec>,
}

/// Returns `true` when `(p_len, b_len)` lands in one of the aligned bucketed piggyback
/// shapes (`M = P + B ∈ {128, 256}`, with `p_len > 8` so prefill takes the 2-stage QSA path).
#[inline]
pub(crate) fn is_graphed_piggyback_bucket(p_len: usize, b_len: usize) -> bool {
    p_len > 8 && b_len >= 1 && matches!(p_len.saturating_add(b_len), 128 | 256)
}

/// Classify QSA prefill regime for a CUDA-Graphed bucketed piggyback step:
/// - `Some(0)`: exact causal prefill (`pos_start + p_len <= budget` or `max_n_blocks <= keep_blocks`)
/// - `Some(1)`: single-wave sparse prefill (`pos_start + p_len > budget`, fits inside `split_scratch_bytes`)
/// - `None`: multi-wave ultra-long context or unsupported shape -> fail-closed eager fallback!
pub(crate) fn classify_mixed_qsa_regime(
    pos_start: usize,
    p_len: usize,
    budget: usize,
    split_scratch_bytes: usize,
) -> Option<u8> {
    const QSA_PREFILL_OFF_SEL_CNT: usize = 2048 * 512 * 4;
    const OFF_WORK: usize = (QSA_PREFILL_OFF_SEL_CNT + 2048 * 4 + 4095) & !4095;
    if p_len <= 8 || p_len > 2048 || budget < 8 {
        return None;
    }
    let max_seq = pos_start.checked_add(p_len)?;
    let keep_blocks = ((budget / 2) >> 2).min(512);
    let max_n_blocks = max_seq.saturating_sub(budget / 2) / 4;
    if max_seq <= budget || max_n_blocks <= keep_blocks {
        Some(0)
    } else {
        let avail_bytes = split_scratch_bytes.saturating_sub(OFF_WORK);
        let hist_aligned = (p_len * 256 * 4 + 4095) & !4095;
        let score_bytes = p_len.checked_mul(max_n_blocks)?.checked_mul(2)?;
        if hist_aligned.checked_add(score_bytes)? <= avail_bytes {
            Some(1)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum ProfBucket {
    V4 = 0,
    Ple = 1,
    Hc = 2,
    GdnProj = 3,
    GdnRec = 4,
    QsaProj = 5,
    QsaAttn = 6,
    MoeR = 7,
    MoeS = 8,
    Lm = 9,
}

const PROF_BUCKET_COUNT: usize = 10;

/// Phase class for a single Qwen4 forward call. Decode, prefill, and mixed
/// steps are accumulated in separate rolling buckets so summaries never blend them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProfPhase {
    Decode,
    Prefill,
    Mixed,
}

impl ProfPhase {
    fn from_target(target: &Qwen4SlotTarget<'_, '_>, rows: usize, use_dpos: bool) -> Self {
        match target {
            Qwen4SlotTarget::Single(_) => {
                if rows <= 1 || (use_dpos && rows <= QDF2_BLOCK) {
                    Self::Decode
                } else {
                    Self::Prefill
                }
            }
            Qwen4SlotTarget::SingleTree { .. }
            | Qwen4SlotTarget::Batch(_)
            | Qwen4SlotTarget::BatchSpec { .. }
            | Qwen4SlotTarget::PackedSpec { .. } => Self::Decode,
            Qwen4SlotTarget::Mixed { .. } | Qwen4SlotTarget::MixedSpec { .. } => Self::Mixed,
        }
    }

    #[inline]
    fn index(self) -> usize {
        match self {
            Self::Decode => 0,
            Self::Prefill => 1,
            Self::Mixed => 2,
        }
    }

    #[inline]
    fn label(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Prefill => "prefill",
            Self::Mixed => "mixed",
        }
    }
}

#[derive(Clone, Copy)]
struct ProfPhaseBucket {
    steps: u64,
    rows_sum: u64,
    rows_min: u64,
    rows_max: u64,
    totals: [f64; PROF_BUCKET_COUNT],
}

impl ProfPhaseBucket {
    const fn new() -> Self {
        Self {
            steps: 0,
            rows_sum: 0,
            rows_min: 0,
            rows_max: 0,
            totals: [0.0; PROF_BUCKET_COUNT],
        }
    }

    fn record(&mut self, rows: usize, totals: &[f64; PROF_BUCKET_COUNT]) -> bool {
        let r = rows as u64;
        if self.steps == 0 {
            self.rows_min = r;
            self.rows_max = r;
        } else {
            self.rows_min = self.rows_min.min(r);
            self.rows_max = self.rows_max.max(r);
        }
        self.steps += 1;
        self.rows_sum += r;
        for (dst, src) in self.totals.iter_mut().zip(totals.iter()) {
            *dst += *src;
        }
        self.steps % 32 == 0
    }
}

static PROF_PHASE_BUCKETS: Mutex<[ProfPhaseBucket; 3]> = Mutex::new([ProfPhaseBucket::new(); 3]);

/// Zero-sync GPU stage profiler built from chained `CudaEvent` recordings on `stream`.
/// Records timestamps asynchronously with zero per-lap host syncs and performs a single
/// `stream.sync()` at `report()`, accumulating Decode / Prefill / Mixed rolling buckets.
struct ForwardProf {
    enabled: bool,
    phase: ProfPhase,
    events: Vec<CudaEvent>,
    buckets: Vec<ProfBucket>,
}

/// Opt-out flag for fusing `gdn_conv1d_silu` into `gdn_recurrence` prologue
/// (`Single` K=1, `Batch` B=1..64, `BatchSpec` K=2..8). Default ON; set
/// `BARBATOS_QWEN4_GDN_FUSE_CONV=0` to disable.
#[inline]
fn qwen4_gdn_fuse_conv_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("BARBATOS_QWEN4_GDN_FUSE_CONV")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "False")
        )
    })
}

/// Opt-out env gate for Wave 3 fused 1-launch MoE `router + top8_softmax + grouped_prep`
/// (`BARBATOS_QWEN4_FUSED_MOE_ROUTER=1`, default ON).
#[inline]
fn fused_moe_router_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let router_on = match std::env::var("BARBATOS_QWEN4_FUSED_MOE_ROUTER") {
            Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
            Err(_) => true,
        };
        let mma_on = match std::env::var("BARBATOS_DISABLE_MOE_MMA") {
            Ok(v) => v.is_empty() || v == "0",
            Err(_) => true,
        };
        let mma_enabled = match std::env::var("BARBATOS_MOE_MMA") {
            Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
            Err(_) => true,
        };
        router_on && mma_on && mma_enabled
    })
}

/// Opt-out env gate for Wave 3 fused `apply_penalties + argmax_part`
/// (`BARBATOS_QWEN4_FUSED_PEN_ARGMAX=1`, default ON).
#[inline]
pub(super) fn fused_pen_argmax_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("BARBATOS_QWEN4_FUSED_PEN_ARGMAX") {
        Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
        Err(_) => true,
    })
}

/// Decides whether the final layer's HC residual inject should fuse `output_hc.norm`
/// + Q8_1 quantization (`hc_inject_rmsnorm_q8_*`) so `run_lm_head_and_verify` can skip
/// the standalone `hc_group_rmsnorm_q8_multi_f32` launch.
#[inline]
fn should_fuse_last_layer_output_hc(
    capture_spec_snaps: bool,
    mixed_prefill_rows: usize,
    compute_last_logits: bool,
    is_batch: bool,
    rows: usize,
    has_fast_output_head: bool,
    has_output_hc_q8: bool,
) -> bool {
    if !has_output_hc_q8 {
        return false;
    }
    if capture_spec_snaps && mixed_prefill_rows == 0 {
        return true;
    }
    compute_last_logits
        && (rows == 1
            || (is_batch && rows <= super::QWEN4_MAX_BATCH_DECODE_128 && has_fast_output_head))
}

impl ForwardProf {
    fn new(
        target: &Qwen4SlotTarget<'_, '_>,
        rows: usize,
        use_dpos: bool,
        ple_preloaded: bool,
        stream: &CudaStream,
    ) -> Result<Self> {
        static PROFILE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let mut enabled = *PROFILE_ON
            .get_or_init(|| std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() == Ok("1"))
            && (!ple_preloaded
                || matches!(
                    target,
                    Qwen4SlotTarget::Batch(_) | Qwen4SlotTarget::BatchSpec { .. }
                ));
        let phase = ProfPhase::from_target(target, rows, use_dpos);
        let mut events = Vec::new();
        let buckets = if enabled {
            Vec::with_capacity(384)
        } else {
            Vec::new()
        };
        if enabled {
            events.reserve(384);
            match CudaEvent::new() {
                Ok(ev) if ev.record(stream).is_ok() => events.push(ev),
                _ => enabled = false,
            }
        }
        Ok(Self {
            enabled,
            phase,
            events,
            buckets,
        })
    }

    #[inline]
    fn lap(&mut self, bucket: ProfBucket, stream: &CudaStream) -> Result<()> {
        if self.enabled {
            match CudaEvent::new() {
                Ok(ev) => {
                    if ev.record(stream).is_ok() {
                        self.buckets.push(bucket);
                        self.events.push(ev);
                    }
                }
                Err(_) => self.enabled = false,
            }
        }
        Ok(())
    }

    fn report(self, rows: usize, n_visits: usize, stream: &CudaStream) {
        if !self.enabled || self.events.len() < 2 {
            return;
        }
        if stream.sync().is_err() {
            return;
        }
        let mut totals = [0.0f64; PROF_BUCKET_COUNT];
        for i in 1..self.events.len() {
            if let Ok(ms) = self.events[i - 1].elapsed_ms(&self.events[i]) {
                let idx = self.buckets[i - 1] as usize;
                totals[idx] += ms as f64;
            }
        }
        let tot: f64 = totals.iter().sum();
        eprintln!(
            "[qwen4-prof] phase={} rows={rows} visits={n_visits} tot={tot:.2}ms | hc={:.2} gdn_p={:.2} gdn_r={:.2} qsa_p={:.2} qsa_a={:.2} moe_r={:.2} moe_s={:.2} v4={:.2} ple={:.2} lm={:.2}",
            self.phase.label(),
            totals[ProfBucket::Hc as usize],
            totals[ProfBucket::GdnProj as usize],
            totals[ProfBucket::GdnRec as usize],
            totals[ProfBucket::QsaProj as usize],
            totals[ProfBucket::QsaAttn as usize],
            totals[ProfBucket::MoeR as usize],
            totals[ProfBucket::MoeS as usize],
            totals[ProfBucket::V4 as usize],
            totals[ProfBucket::Ple as usize],
            totals[ProfBucket::Lm as usize],
        );
        let mut phase_buckets = match PROF_PHASE_BUCKETS.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let b = &mut phase_buckets[self.phase.index()];
        if b.record(rows, &totals) {
            let steps = b.steps;
            let avg = |v: f64| v / steps as f64;
            let avg_tot: f64 = avg(b.totals.iter().sum());
            let avg_rows = b.rows_sum as f64 / steps as f64;
            eprintln!(
                "[qwen4-prof-avg] phase={} rows={}..{} avg_rows={avg_rows:.1} steps={steps} visits={n_visits} tot={avg_tot:.2}ms | hc={:.2} gdn_p={:.2} gdn_r={:.2} qsa_p={:.2} qsa_a={:.2} moe_r={:.2} moe_s={:.2} v4={:.2} ple={:.2} lm={:.2}",
                self.phase.label(),
                b.rows_min,
                b.rows_max,
                avg(b.totals[ProfBucket::Hc as usize]),
                avg(b.totals[ProfBucket::GdnProj as usize]),
                avg(b.totals[ProfBucket::GdnRec as usize]),
                avg(b.totals[ProfBucket::QsaProj as usize]),
                avg(b.totals[ProfBucket::QsaAttn as usize]),
                avg(b.totals[ProfBucket::MoeR as usize]),
                avg(b.totals[ProfBucket::MoeS as usize]),
                avg(b.totals[ProfBucket::V4 as usize]),
                avg(b.totals[ProfBucket::Ple as usize]),
                avg(b.totals[ProfBucket::Lm as usize]),
            );
            *b = ProfPhaseBucket::new();
        }
    }
}

/// FP8 shadow buffers for the NVFP4 prefill bridge, allocated on first
/// use and grown to the largest slot max_ctx seen. Returns (K, V) raw
/// pointers, each sized `[max_ctx, n_head_kv, head_dim]` FP8 bytes.
/// Free function over the executor's shadow fields so callers can use it
/// while `self.weights` is immutably borrowed.
fn kv4_shadow_ptrs(
    k: &mut Option<DeviceBuf>,
    v: &mut Option<DeviceBuf>,
    g: &barbatos_loader::Qwen4ModelGeometry,
    max_ctx: usize,
) -> Result<(*mut u8, *mut u8)> {
    let bytes = max_ctx * g.n_head_kv * g.head_dim;
    if k.as_ref().map_or(true, |b| b.bytes() < bytes) {
        *k = Some(DeviceBuf::alloc(bytes)?);
        *v = Some(DeviceBuf::alloc(bytes)?);
    }
    Ok((
        k.as_mut().unwrap().as_mut_ptr() as *mut u8,
        v.as_mut().unwrap().as_mut_ptr() as *mut u8,
    ))
}

/// Dispatch one NVFP4 dense GEMM (`out = W_nvfp4 * x_f32`, FP32 activations).
#[allow(clippy::too_many_arguments)]
fn nvfp4_dense_dispatch(
    m: &Nvfp4DenseMatrix,
    x_f32: *const f32,
    out_f32: *mut f32,
    rows: i32,
    scratch: *mut std::ffi::c_void,
    scratch_bytes: usize,
    stream: *mut std::ffi::c_void,
) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let need =
            unsafe { ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes(rows, m.in_dim as i32) };
        if need > scratch_bytes {
            bail!(
                "NVFP4 dense scratch {need} B exceeds moe_scratch_aux {scratch_bytes} B \
                 (rows={rows}, in_dim={})",
                m.in_dim
            );
        }
        check(unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
                m.buf.as_ptr(),
                m.global_scale,
                x_f32,
                out_f32,
                rows,
                m.out_dim as i32,
                m.in_dim as i32,
                scratch,
                stream,
            )
        })?;
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (m, x_f32, out_f32, rows, scratch, scratch_bytes, stream);
        anyhow::bail!("NVFP4 dense GEMM requires Linux CUDA")
    }
}

/// Dispatch one NVFP4 dense GEMM consuming pre-quantized 48-byte `SmemQ8_1` activations
/// (`out = W_nvfp4 * x_q8_1`), preserving fused CUDA-Graph-safe QSA and GDN fast paths.
#[allow(clippy::too_many_arguments)]
fn nvfp4_dense_dispatch_q8_1(
    m: &Nvfp4DenseMatrix,
    x_q8_1: *const std::ffi::c_void,
    out_f32: *mut f32,
    rows: i32,
    scratch: *mut std::ffi::c_void,
    scratch_bytes: usize,
    stream: *mut std::ffi::c_void,
) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let need =
            unsafe { ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes(rows, m.in_dim as i32) };
        if need > scratch_bytes {
            bail!(
                "NVFP4 dense scratch {need} B exceeds moe_scratch_aux {scratch_bytes} B \
                 (rows={rows}, in_dim={})",
                m.in_dim
            );
        }
        check(unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32(
                m.buf.as_ptr(),
                m.global_scale,
                x_q8_1,
                out_f32,
                rows,
                m.out_dim as i32,
                m.in_dim as i32,
                scratch,
                stream,
            )
        })?;
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (m, x_q8_1, out_f32, rows, scratch, scratch_bytes, stream);
        anyhow::bail!("NVFP4 dense GEMM requires Linux CUDA")
    }
}

impl Qwen4Executor {
    /// Apply in-place logit penalties + top-k/top-p/min-p sampling on `scratch.batch_logits` -> `scratch.sample_out_ids`.
    pub(super) fn apply_penalties_and_sample_batch_logits(
        &mut self,
        rows: i32,
        vocab: i32,
        st: *mut std::ffi::c_void,
    ) -> Result<()> {
        let logits = self.scratch.batch_logits.as_mut_ptr() as *mut f32;
        let out_ids = self.scratch.sample_out_ids.as_mut_ptr() as *mut i32;
        self.apply_penalties_and_sample_topkp(logits, out_ids, rows, vocab, st)
    }

    /// Apply in-place logit penalties + top-k/top-p/min-p sampling on `scratch.logits` -> `scratch.sample_out_ids`.
    pub(super) fn apply_penalties_and_sample_single_logits(
        &mut self,
        vocab: i32,
        st: *mut std::ffi::c_void,
    ) -> Result<()> {
        let logits = self.scratch.logits.as_mut_ptr() as *mut f32;
        let out_ids = self.scratch.sample_out_ids.as_mut_ptr() as *mut i32;
        self.apply_penalties_and_sample_topkp(logits, out_ids, 1, vocab, st)
    }

    /// Apply in-place logit penalties + top-k/top-p/min-p sampling, using the fused
    /// `barbatos_apply_penalties_and_argmax_part_f32` kernel by default (`BARBATOS_QWEN4_FUSED_PEN_ARGMAX=1`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_penalties_and_sample_topkp(
        &self,
        logits: *mut f32,
        out_ids: *mut i32,
        rows: i32,
        vocab: i32,
        st: *mut std::ffi::c_void,
    ) -> Result<()> {
        #[cfg(target_os = "linux")]
        if fused_pen_argmax_enabled() {
            check(unsafe {
                ffi::barbatos_apply_penalties_and_argmax_part_f32(
                    logits,
                    out_ids,
                    rows,
                    vocab,
                    self.scratch.pen_descs_dev.as_ptr(),
                    self.scratch.pen_ids_dev.as_ptr() as *const i32,
                    self.scratch.pen_counts_dev.as_ptr() as *const u16,
                    self.scratch.sample_params_dev.as_ptr(),
                    st,
                )
            })?;
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_apply_penalties_f32(
                logits,
                rows,
                vocab,
                self.scratch.pen_descs_dev.as_ptr(),
                self.scratch.pen_ids_dev.as_ptr() as *const i32,
                self.scratch.pen_counts_dev.as_ptr() as *const u16,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_sample_topkp_f32(
                logits as *const f32,
                out_ids,
                rows,
                vocab,
                self.scratch.sample_params_dev.as_ptr(),
                st,
            )
        })?;
        Ok(())
    }

    fn run_hc_pre(
        g: &barbatos_loader::Qwen4ModelGeometry,
        scratch: &mut Qwen4Scratch,
        stream: &CudaStream,
        hc: &Qwen4HcWeights,
        rows: i32,
        compute_inject: bool,
        pre_normed_q8: bool,
    ) -> Result<()> {
        let h_dim = g.n_embd as i32;
        let hc_c = g.hc_count as i32;
        let hc_dim = h_dim * hc_c;
        let lr = g.hc_lowrank as i32;
        let st = stream.raw();

        let inj_ptr = if compute_inject {
            hc.inject
                .as_ref()
                .map(|b| b.as_ptr() as *const u16)
                .unwrap_or(std::ptr::null())
        } else {
            std::ptr::null()
        };
        if let (Some(ref down_q8), Some(ref up_q8)) = (&hc.down_q8_soa, &hc.up_q8_soa) {
            if rows == 1 && hc_c == 4 && (hc_dim & 31) == 0 && (lr & 31) == 0 {
                if !pre_normed_q8 {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32(
                            scratch.h_cur.as_ptr() as *const f32,
                            hc.norm.as_ptr() as *const f32,
                            scratch.h_norm.as_mut_ptr() as *mut f32,
                            scratch.q8_act.as_mut_ptr(),
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
                check(unsafe {
                    ffi::barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
                        down_q8.as_ptr(),
                        inj_ptr,
                        scratch.q8_act.as_ptr(),
                        scratch.h_norm.as_ptr() as *const f32,
                        scratch.hc_z.as_mut_ptr() as *mut f32,
                        scratch.hc_inj.as_mut_ptr() as *mut f32,
                        lr,
                        hc_dim,
                        hc_c,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_1row_f32(
                        up_q8.as_ptr(),
                        scratch.hc_z.as_ptr() as *const f32,
                        scratch.h_norm.as_ptr() as *const f32,
                        scratch.branch_in.as_mut_ptr() as *mut f32,
                        h_dim,
                        lr,
                        st,
                    )
                })?;
                return Ok(());
            }
            if !pre_normed_q8 {
                if (h_dim & 31) == 0 {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
                            scratch.h_cur.as_ptr() as *const f32,
                            hc.norm.as_ptr() as *const f32,
                            scratch.h_norm.as_mut_ptr() as *mut f32,
                            scratch.q8_act.as_mut_ptr(),
                            rows,
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
                            scratch.h_cur.as_ptr() as *const f32,
                            hc.norm.as_ptr() as *const f32,
                            scratch.h_norm.as_mut_ptr() as *mut f32,
                            rows,
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_quantize_q8_1_f32(
                            scratch.h_norm.as_ptr() as *const f32,
                            scratch.q8_act.as_mut_ptr(),
                            rows,
                            hc_dim,
                            st,
                        )
                    })?;
                }
            }
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    down_q8.as_ptr(),
                    scratch.q8_act.as_ptr(),
                    scratch.hc_z.as_mut_ptr() as *mut f32,
                    rows,
                    lr,
                    hc_dim,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen4_hc_silu_div_f32(
                    scratch.hc_z.as_mut_ptr() as *mut f32,
                    rows,
                    lr,
                    hc_c,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    scratch.hc_z.as_ptr() as *const f32,
                    scratch.q8_act.as_mut_ptr(),
                    rows,
                    lr,
                    st,
                )
            })?;
            let used_fused_up_mix = if cfg!(not(target_os = "macos"))
                && rows >= 32
                && hc_c == 4
                && (lr & 127) == 0
            {
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_preq_f32(
                        up_q8.as_ptr(),
                        scratch.q8_act.as_ptr(),
                        scratch.h_norm.as_ptr() as *const f32,
                        scratch.branch_in.as_mut_ptr() as *mut f32,
                        rows,
                        h_dim,
                        lr,
                        st,
                    )
                })?;
                true
            } else {
                false
            };
            if !used_fused_up_mix {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        up_q8.as_ptr(),
                        scratch.q8_act.as_ptr(),
                        scratch.hc_up.as_mut_ptr() as *mut f32,
                        rows,
                        hc_dim,
                        lr,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_mix_f32(
                        scratch.h_norm.as_ptr() as *const f32,
                        scratch.hc_up.as_ptr() as *const f32,
                        scratch.branch_in.as_mut_ptr() as *mut f32,
                        rows,
                        h_dim,
                        hc_c,
                        st,
                    )
                })?;
            }
            if compute_inject {
                if let Some(ref inj_w) = hc.inject {
                    check(unsafe {
                        ffi::barbatos_bf16_gemm_f32(
                            inj_w.as_ptr() as *const u16,
                            scratch.h_norm.as_ptr() as *const f32,
                            scratch.hc_inj.as_mut_ptr() as *mut f32,
                            rows,
                            hc_c,
                            hc_dim,
                            st,
                        )
                    })?;
                }
            }
            return Ok(());
        }
        let down_bf = hc.down.as_ref().expect("BF16 hc.down");
        let up_bf = hc.up.as_ref().expect("BF16 hc.up");
        check(unsafe {
            ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
                scratch.h_cur.as_ptr() as *const f32,
                hc.norm.as_ptr() as *const f32,
                scratch.h_norm.as_mut_ptr() as *mut f32,
                rows,
                h_dim,
                hc_c,
                g.rms_eps,
                st,
            )
        })?;
        if rows == 1 && hc_c == 4 && (hc_dim & 7) == 0 && (lr & 7) == 0 {
            check(unsafe {
                ffi::barbatos_qwen4_hc_down_silu_inject_1row_f32(
                    down_bf.as_ptr() as *const u16,
                    inj_ptr,
                    scratch.h_norm.as_ptr() as *const f32,
                    scratch.hc_z.as_mut_ptr() as *mut f32,
                    scratch.hc_inj.as_mut_ptr() as *mut f32,
                    lr,
                    hc_dim,
                    hc_c,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen4_hc_up_mix_1row_f32(
                    up_bf.as_ptr() as *const u16,
                    scratch.hc_z.as_ptr() as *const f32,
                    scratch.h_norm.as_ptr() as *const f32,
                    scratch.branch_in.as_mut_ptr() as *mut f32,
                    h_dim,
                    lr,
                    st,
                )
            })?;
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                down_bf.as_ptr() as *const u16,
                scratch.h_norm.as_ptr() as *const f32,
                scratch.hc_z.as_mut_ptr() as *mut f32,
                rows,
                lr,
                hc_dim,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_qwen4_hc_silu_div_f32(
                scratch.hc_z.as_mut_ptr() as *mut f32,
                rows,
                lr,
                hc_c,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                up_bf.as_ptr() as *const u16,
                scratch.hc_z.as_ptr() as *const f32,
                scratch.hc_up.as_mut_ptr() as *mut f32,
                rows,
                hc_dim,
                lr,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_qwen4_hc_mix_f32(
                scratch.h_norm.as_ptr() as *const f32,
                scratch.hc_up.as_ptr() as *const f32,
                scratch.branch_in.as_mut_ptr() as *mut f32,
                rows,
                h_dim,
                hc_c,
                st,
            )
        })?;
        if compute_inject {
            if let Some(ref inj_w) = hc.inject {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        inj_w.as_ptr() as *const u16,
                        scratch.h_norm.as_ptr() as *const f32,
                        scratch.hc_inj.as_mut_ptr() as *mut f32,
                        rows,
                        hc_c,
                        hc_dim,
                        st,
                    )
                })?;
            }
        }
        Ok(())
    }

    /// Execute one chunk (`rows <= QWEN4_MAX_EXEC_ROWS`) through all visits (40 layers w/ loop),

    /// Execute one chunk (`rows <= QWEN4_MAX_EXEC_ROWS`) through all visits (40 layers w/ loop),
    /// leaving final `[rows, 2048]` hidden states in `scratch.branch_in` and last-token logits in `scratch.logits`.
    /// When DFlash2 is attached, captures the 5 target taps and commits them into `slot.dflash2`.
    pub fn forward_chunk(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        compute_last_logits: bool,
    ) -> Result<()> {
        self.forward_chunk_with_taps_and_overlay(slot, tokens, compute_last_logits, true, None)
    }

    /// Execute one chunk with explicit control over DFlash2 target tap capture/commit.
    /// Non-tail prefill chunks (>512 tok before prompt end) pass `capture_dflash_taps = false`
    /// to skip wasted 5-layer DFlash2 KV projections that would be overwritten in the 4096-tok ring.
    pub fn forward_chunk_with_taps(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        compute_last_logits: bool,
        capture_dflash_taps: bool,
    ) -> Result<()> {
        self.forward_chunk_with_taps_and_overlay(
            slot,
            tokens,
            compute_last_logits,
            capture_dflash_taps,
            None,
        )
    }

    /// Execute one chunk with explicit DFlash2 tap control and an immutable per-call RSI overlay handle.
    pub fn forward_chunk_with_taps_and_overlay(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        compute_last_logits: bool,
        capture_dflash_taps: bool,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<()> {
        self.validate_tokens(tokens, true)?;
        if !tokens.is_empty() && self.last_spec_slot_uid == Some(slot.slot_uid) {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
        }
        let pos0 = slot.pos;
        let do_df2 = capture_dflash_taps
            && self.spec_method == SpecMethod::Dflash2
            && self.dflash2.is_some();
        self.forward_chunk_inner(
            Qwen4SlotTarget::Single(slot),
            tokens,
            compute_last_logits,
            false,
            false,
            None,
            false,
            do_df2,
            overlay,
            None,
        )?;
        if do_df2 {
            let backend = Qwen4DraftBackend::stream_only(&self.stream);
            if let Some(ref mut df2) = self.dflash2 {
                df2.on_commit(&mut slot.spec, 0, tokens.len(), pos0, &backend)?;
            }
        }
        Ok(())
    }

    /// Piggyback mixed prefill + decode step in ONE shared forward pass!
    /// Executes `prefill_tokens` (`P >= 1` rows) on `prefill_slot` AND `decode_tokens` (`B` rows,
    /// `1 <= B <= QWEN4_MAX_BATCH_DECODE`) on `decode_slots` simultaneously so all 40 layers of
    /// dense projections, Hyper-Connections, and NVFP4 MoE weights are read ONCE for both.
    /// Computes `lm_head` + penalties + GPU top-k/top-p sampling ONLY for the `B` decode rows.
    pub fn forward_mixed_prefill_decode_sampled(
        &mut self,
        prefill_slot: &mut Qwen4SlotStateGpu,
        prefill_tokens: &[u32],
        decode_slots: &mut [&mut Qwen4SlotStateGpu],
        decode_tokens: &[u32],
        decode_sampling: &[Qwen4SamplingParams],
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<Vec<u32>> {
        let p_len = prefill_tokens.len();
        let b_len = decode_slots.len();
        if p_len == 0 {
            bail!("forward_mixed_prefill_decode_sampled requires prefill_tokens.len() >= 1");
        }
        if b_len == 0
            || b_len != decode_tokens.len()
            || b_len != decode_sampling.len()
            || b_len > QWEN4_MAX_BATCH_DECODE
        {
            bail!(
                "forward_mixed_prefill_decode_sampled invalid decode lengths: slots={b_len} tokens={} sampling={} (max={QWEN4_MAX_BATCH_DECODE})",
                decode_tokens.len(),
                decode_sampling.len()
            );
        }
        if p_len + b_len > self.max_exec_rows {
            bail!(
                "forward_mixed_prefill_decode_sampled rows {} + {} > max_exec_rows {}",
                p_len,
                b_len,
                self.max_exec_rows
            );
        }
        self.validate_tokens(prefill_tokens, false)?;
        self.validate_tokens(decode_tokens, false)?;
        if self.last_spec_slot_uid == Some(prefill_slot.slot_uid)
            || decode_slots
                .iter()
                .any(|s| self.last_spec_slot_uid == Some(s.slot_uid))
        {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
        }
        let pos0s: Vec<i32> = decode_slots.iter().map(|s| s.pos as i32).collect();

        // Stage GPU sampling params & repetition/presence penalties for the B decode lanes.
        let sp_bytes = b_len * std::mem::size_of::<SampleTopKpParamsGpu>();
        unsafe {
            let params_p = std::slice::from_raw_parts_mut(
                self.scratch.sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu,
                b_len,
            );
            for bi in 0..b_len {
                params_p[bi] = Self::make_sample_param_gpu(
                    decode_sampling[bi],
                    (pos0s[bi] as u64) ^ ((bi as u64) << 32),
                    true,
                );
            }
        }
        self.scratch.sample_params_dev.copy_from_host_async(
            &self.scratch.sample_params_pinned.as_slice()[..sp_bytes],
            &self.stream,
        )?;
        self.stage_penalties_for_batch_slots(decode_slots, decode_sampling, 1)?;

        let mut all_tokens = Vec::with_capacity(p_len + b_len);
        all_tokens.extend_from_slice(prefill_tokens);
        all_tokens.extend_from_slice(decode_tokens);

        static PIGGYBACK_DF2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let allow_piggyback_df2 = *PIGGYBACK_DF2.get_or_init(|| {
            std::env::var("BARBATOS_QWEN4_PIGGYBACK_DF2")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true)
        });
        let capture_decode_df2 = allow_piggyback_df2
            && b_len <= self.df2_max_batch
            && self.spec_method == SpecMethod::Dflash2
            && self.dflash2.is_some();

        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let eff_passes = self.effective_passes();
        let (_, n_lin_visits, n_full_visits) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            self.weights.geometry.n_layers,
            self.loop_cfg.loop_start,
            self.loop_cfg.loop_end,
            eff_passes,
            &self.weights.geometry.full_pattern,
        );
        let qsa_regime_opt = classify_mixed_qsa_regime(
            prefill_slot.pos,
            p_len,
            self.weights.geometry.indexer_budget,
            self.scratch.qsa_split_buf.bytes(),
        );
        let ple_idx = self.ple_layer_idx()?;
        let can_graph_piggyback = cfg!(target_os = "linux")
            && super::qwen4_graph_piggyback_enabled()
            && qwen4_graphs_enabled()
            && barbatos_cuda_sys::backend_caps().supports_graphs
            && is_graphed_piggyback_bucket(p_len, b_len)
            && qsa_regime_opt.is_some()
            && self.weights.token_embd.is_some()
            && (ple_idx.is_none() || self.weights.ple_table_gpu.is_some())
            && self.weights.geometry.n_head == 16
            && self.weights.geometry.n_head_kv == 2
            && self.weights.geometry.head_dim == 256
            && prefill_slot.kv_quant == self.kv_quant
            && decode_slots.iter().all(|s| s.kv_quant == self.kv_quant)
            && (p_len + b_len) * 4 <= self.scratch.tok_ids_pinned.bytes()
            && (b_len + 1) * 4 <= self.scratch.d_pos_pinned.bytes()
            && n_lin_visits <= 64
            && n_full_visits <= 32;

        if can_graph_piggyback {
            let qsa_regime = qsa_regime_opt.unwrap();
            // Validate bounds & capacity up front before mutating slot PLE history or staging H2D.
            let p_end = prefill_slot
                .pos
                .checked_add(p_len)
                .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu[mixed prefill] pos overflow"))?;
            if p_end > prefill_slot.max_ctx || p_end > max_supported_ctx {
                bail!(
                    "Qwen4SlotStateGpu[mixed prefill] context overflow: pos={} + p={p_len} > max_ctx={} (limit={max_supported_ctx})",
                    prefill_slot.pos,
                    prefill_slot.max_ctx
                );
            }
            if n_lin_visits > prefill_slot.gdn_ssm_len()
                || n_lin_visits > prefill_slot.gdn_conv.len()
                || n_full_visits > prefill_slot.qsa_k.len()
            {
                bail!(
                    "Qwen4SlotStateGpu[mixed prefill] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                    prefill_slot.gdn_ssm_len(),
                    prefill_slot.qsa_k.len()
                );
            }
            for (bi, s) in decode_slots.iter().enumerate() {
                if s.slot_uid == prefill_slot.slot_uid {
                    bail!("Qwen4 mixed target aliases prefill slot with decode slot {bi}");
                }
                let end = s.pos.checked_add(1).ok_or_else(|| {
                    anyhow::anyhow!("Qwen4SlotStateGpu[mixed decode {bi}] pos overflow")
                })?;
                if end > s.max_ctx || end > max_supported_ctx {
                    bail!(
                        "Qwen4SlotStateGpu[mixed decode {bi}] context overflow: pos={} + 1 > max_ctx={} (limit={max_supported_ctx})",
                        s.pos,
                        s.max_ctx
                    );
                }
                if n_lin_visits > s.gdn_ssm_len()
                    || n_lin_visits > s.gdn_conv.len()
                    || n_full_visits > s.qsa_k.len()
                {
                    bail!(
                        "Qwen4SlotStateGpu[mixed decode {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                        s.gdn_ssm_len(),
                        s.qsa_k.len()
                    );
                }
            }

            if needs_batch_lane_grow(b_len, self.scratch.batch_lanes) {
                self.scratch
                    .ensure_batch_lanes(b_len, self.weights.geometry.n_vocab)?;
                self.batch_graphs.clear();
                self.batch_spec_graphs.clear();
                self.packed_spec_graphs.clear();
                self.mixed_graphs.clear();
            }
            prefill_slot.ensure_kv_writable_range(
                prefill_slot.pos,
                prefill_slot.pos + p_len,
                &self.stream,
            )?;
            for s in decode_slots.iter_mut() {
                s.ensure_kv_writable_range(s.pos, s.pos + 1, &self.stream)?;
            }

            // Stage PLE row IDs via pinned memory.
            if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
                let mut all_ids = Vec::with_capacity((p_len + b_len) * 16);
                let p_ids = compute_ple_row_ids(
                    prefill_tokens,
                    &mut prefill_slot.ple_prev_tokens,
                    prefill_slot.eos_token_id,
                    ple_w,
                );
                all_ids.extend_from_slice(&p_ids);
                for (bi, s) in decode_slots.iter_mut().enumerate() {
                    let r_ids = compute_ple_row_ids(
                        &[decode_tokens[bi]],
                        &mut s.ple_prev_tokens,
                        s.eos_token_id,
                        ple_w,
                    );
                    all_ids.extend_from_slice(&r_ids);
                }
                self.stage_ple_row_ids(&all_ids)?;
            }

            // Stage token IDs + dynamic positions (decode slots in d_pos_pinned[..b_len], prefill pos at [b_len]).
            let total_rows = p_len + b_len;
            unsafe {
                let tok_p = std::slice::from_raw_parts_mut(
                    self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32,
                    total_rows,
                );
                for (i, &t) in all_tokens.iter().enumerate() {
                    tok_p[i] = t as i32;
                }
                let pos_p = std::slice::from_raw_parts_mut(
                    self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32,
                    b_len + 1,
                );
                for bi in 0..b_len {
                    pos_p[bi] = pos0s[bi];
                }
                pos_p[b_len] = prefill_slot.pos as i32;
            }
            self.scratch.tok_ids.copy_from_host_async(
                &self.scratch.tok_ids_pinned.as_slice()[..total_rows * 4],
                &self.stream,
            )?;
            self.scratch.d_pos_batch.copy_from_host_async(
                &self.scratch.d_pos_pinned.as_slice()[..b_len * 4],
                &self.stream,
            )?;
            self.scratch.d_pos.copy_from_host_async(
                &self.scratch.d_pos_pinned.as_slice()[b_len * 4..(b_len + 1) * 4],
                &self.stream,
            )?;

            // Stage prefill slot indirect pointer tables (<3 KiB pinned H2D).
            unsafe {
                *(self.scratch.prefill_ple_ptr_pinned.as_mut_ptr() as *mut u64) =
                    prefill_slot.ple_conv_hist.as_ptr() as u64;
                let gdn_p = std::slice::from_raw_parts_mut(
                    self.scratch.prefill_gdn_ptrs_pinned.as_mut_ptr() as *mut u64,
                    n_lin_visits * 2,
                );
                for lin_idx in 0..n_lin_visits {
                    gdn_p[lin_idx] = prefill_slot.gdn_conv[lin_idx].as_ptr() as u64;
                    gdn_p[n_lin_visits + lin_idx] = prefill_slot.gdn_ssm_visit_ptr(lin_idx) as u64;
                }
                let qsa_p = std::slice::from_raw_parts_mut(
                    self.scratch.prefill_qsa_ptrs_pinned.as_mut_ptr() as *mut QsaBatchSlotGpu,
                    n_full_visits,
                );
                for f_idx in 0..n_full_visits {
                    qsa_p[f_idx] = QsaBatchSlotGpu {
                        k_cache: prefill_slot.qsa_k[f_idx].as_ptr() as u64,
                        v_cache: prefill_slot.qsa_v[f_idx].as_ptr() as u64,
                        idx_k_raw_cache: prefill_slot.qsa_idx_k_raw[f_idx].as_ptr() as u64,
                        idx_k_blk_cache: prefill_slot.qsa_idx_k_blk[f_idx].as_ptr() as u64,
                        max_ctx: prefill_slot.max_ctx as i32,
                        pad: 0,
                        k_scl: prefill_slot
                            .qsa_k_scl
                            .get(f_idx)
                            .map(|b| b.as_ptr() as u64)
                            .unwrap_or(0),
                        v_scl: prefill_slot
                            .qsa_v_scl
                            .get(f_idx)
                            .map(|b| b.as_ptr() as u64)
                            .unwrap_or(0),
                    };
                }
            }
            self.scratch.prefill_ple_ptr.copy_from_host_async(
                &self.scratch.prefill_ple_ptr_pinned.as_slice()[..8],
                &self.stream,
            )?;
            self.scratch.prefill_gdn_ptrs.copy_from_host_async(
                &self.scratch.prefill_gdn_ptrs_pinned.as_slice()[..n_lin_visits * 2 * 8],
                &self.stream,
            )?;
            self.scratch.prefill_qsa_ptrs.copy_from_host_async(
                &self.scratch.prefill_qsa_ptrs_pinned.as_slice()
                    [..n_full_visits * std::mem::size_of::<QsaBatchSlotGpu>()],
                &self.stream,
            )?;

            // Stage decode slot pointer tables (reusing cached Batch layout when unchanged!).
            let cur_uids: Vec<u64> = decode_slots.iter().map(|s| s.slot_uid).collect();
            let ptrs_dirty = !self.last_batch_ptrs_key.matches_batch(eff_passes, &cur_uids);
            if ptrs_dirty {
                self.last_batch_ptrs_key = super::BatchPtrsCacheKey::None;
                let ple_ptrs_p = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.scratch.batch_ple_ptrs_pinned.as_mut_ptr() as *mut u64,
                        b_len,
                    )
                };
                for (bi, s) in decode_slots.iter().enumerate() {
                    ple_ptrs_p[bi] = s.ple_conv_hist.as_ptr() as u64;
                }
                let ptrs_len = n_lin_visits * b_len * 2;
                let ptrs_bytes = ptrs_len
                    .checked_mul(8)
                    .ok_or_else(|| anyhow::anyhow!("batch_gdn_ptrs size overflow"))?;
                if ptrs_bytes > self.scratch.batch_gdn_ptrs.bytes() {
                    bail!(
                        "batch_gdn_ptrs overflow: need {ptrs_bytes} B > scratch {} B (n_lin={n_lin_visits}, B={b_len})",
                        self.scratch.batch_gdn_ptrs.bytes()
                    );
                }
                let ptrs_p = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.scratch.batch_gdn_ptrs_pinned.as_mut_ptr() as *mut u64,
                        ptrs_len,
                    )
                };
                let mut p_idx = 0usize;
                for lin_idx in 0..n_lin_visits {
                    for s in decode_slots.iter() {
                        ptrs_p[p_idx] = s.gdn_conv[lin_idx].as_ptr() as u64;
                        p_idx += 1;
                    }
                }
                for lin_idx in 0..n_lin_visits {
                    for s in decode_slots.iter() {
                        ptrs_p[p_idx] = s.gdn_ssm_visit_ptr(lin_idx) as u64;
                        p_idx += 1;
                    }
                }
                let qsa_len = n_full_visits * b_len;
                let qsa_bytes = qsa_len * std::mem::size_of::<QsaBatchSlotGpu>();
                if qsa_bytes > self.scratch.batch_qsa_ptrs.bytes() {
                    bail!(
                        "batch_qsa_ptrs overflow: need {qsa_bytes} B > scratch {} B (n_full={n_full_visits}, B={b_len})",
                        self.scratch.batch_qsa_ptrs.bytes()
                    );
                }
                let qsa_p = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.scratch.batch_qsa_ptrs_pinned.as_mut_ptr() as *mut QsaBatchSlotGpu,
                        qsa_len,
                    )
                };
                let mut q_idx = 0usize;
                for f_idx in 0..n_full_visits {
                    for s in decode_slots.iter() {
                        qsa_p[q_idx] = QsaBatchSlotGpu {
                            k_cache: s.qsa_k[f_idx].as_ptr() as u64,
                            v_cache: s.qsa_v[f_idx].as_ptr() as u64,
                            idx_k_raw_cache: s.qsa_idx_k_raw[f_idx].as_ptr() as u64,
                            idx_k_blk_cache: s.qsa_idx_k_blk[f_idx].as_ptr() as u64,
                            max_ctx: s.max_ctx as i32,
                            pad: 0,
                            k_scl: s
                                .qsa_k_scl
                                .get(f_idx)
                                .map(|b| b.as_ptr() as u64)
                                .unwrap_or(0),
                            v_scl: s
                                .qsa_v_scl
                                .get(f_idx)
                                .map(|b| b.as_ptr() as u64)
                                .unwrap_or(0),
                        };
                        q_idx += 1;
                    }
                }
                self.scratch.batch_ple_ptrs.copy_from_host_async(
                    &self.scratch.batch_ple_ptrs_pinned.as_slice()[..b_len * 8],
                    &self.stream,
                )?;
                self.scratch.batch_gdn_ptrs.copy_from_host_async(
                    &self.scratch.batch_gdn_ptrs_pinned.as_slice()[..ptrs_bytes],
                    &self.stream,
                )?;
                self.scratch.batch_qsa_ptrs.copy_from_host_async(
                    &self.scratch.batch_qsa_ptrs_pinned.as_slice()[..qsa_bytes],
                    &self.stream,
                )?;
                self.last_batch_ptrs_key = super::BatchPtrsCacheKey::Batch {
                    eff_passes,
                    slot_uids: cur_uids,
                };
            }

            let cur_fp = self.loop_fingerprint();
            *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
            prefill_slot.last_loop_fp = cur_fp;
            for s in decode_slots.iter_mut() {
                s.last_loop_fp = cur_fp;
            }
            let graph_key = (
                self.graph_config_key_with_overlay(capture_decode_df2, overlay),
                p_len,
                b_len,
                qsa_regime,
            );
            let shape = GraphShape::new(
                GraphBank::Piggyback,
                p_len + b_len,
                b_len,
                qsa_regime != 0,
            );
            let n_vocab = self.weights.geometry.n_vocab as i32;
            let mut ran_via_graph = false;
            if let Some(graph) = self.mixed_graphs.get(&graph_key) {
                graph.launch(&self.stream)?;
                self.graph_probe.hit(shape);
                self.batch_graph_replays += 1;
                ran_via_graph = true;
            } else {
                self.graph_probe.miss(shape);
                let min_free = graph_capture_min_free_bytes();
                let mut can_capture = has_free_vram_bytes(min_free);
                if !can_capture {
                    let evicted = self.evict_executor_graphs_for_vram();
                    can_capture = has_free_vram_bytes(min_free);
                    if !can_capture {
                        tracing::warn!(
                            p_len,
                            b_len,
                            qsa_regime,
                            evicted,
                            free_mib = cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                            min_free_mib = min_free / (1024 * 1024),
                            "skipping piggyback CUDA graph capture due to low free VRAM; running eager"
                        );
                    }
                }
                if can_capture {
                    let mut measurement = self.graph_probe.start();
                    self.stream.sync()?;
                    measurement.synced();
                    let st = self.stream.raw();
                    CudaGraphExec::begin_capture(&self.stream)?;
                    let cap_res = self
                        .forward_chunk_inner(
                            Qwen4SlotTarget::Mixed {
                                prefill: prefill_slot,
                                prefill_rows: p_len,
                                decode_slots,
                            },
                            &all_tokens,
                            true,
                            true,
                            true,
                            None,
                            false,
                            capture_decode_df2,
                            overlay,
                            None,
                        )
                        .and_then(|()| {
                            self.apply_penalties_and_sample_batch_logits(b_len as i32, n_vocab, st)
                        });
                    measurement.recorded();
                    let exec = CudaGraphExec::end_capture(&self.stream);
                    measurement.instantiated();
                    cap_res?;
                    match exec {
                        Ok(exec) => {
                            let before_insert = self.mixed_graphs.len().saturating_add(1);
                            evict_one_prefer_pred(
                                &mut self.mixed_graphs,
                                QWEN4_MAX_MIXED_GRAPH_CACHE,
                                |_| false,
                            );
                            exec.launch(&self.stream)?;
                            self.mixed_graphs.insert(graph_key, exec);
                            self.graph_probe.filled(
                                shape,
                                measurement,
                                before_insert.saturating_sub(self.mixed_graphs.len()),
                            );
                            self.batch_graph_captures += 1;
                            ran_via_graph = true;
                        }
                        Err(e) => {
                            let evicted = self.evict_executor_graphs_for_vram();
                            tracing::warn!(
                                p_len,
                                b_len,
                                qsa_regime,
                                evicted,
                                error = %e,
                                "piggyback CUDA graph instantiate failed; evicted graphs and falling back to eager"
                            );
                        }
                    }
                }
            }
            if !ran_via_graph {
                let st = self.stream.raw();
                self.forward_chunk_inner(
                    Qwen4SlotTarget::Mixed {
                        prefill: prefill_slot,
                        prefill_rows: p_len,
                        decode_slots,
                    },
                    &all_tokens,
                    true,
                    true,
                    true,
                    None,
                    false,
                    capture_decode_df2,
                    overlay,
                    None,
                )?;
                self.apply_penalties_and_sample_batch_logits(b_len as i32, n_vocab, st)?;
            }
            prefill_slot.pos += p_len;
            for s in decode_slots.iter_mut() {
                s.pos += 1;
            }
        } else {
            self.forward_chunk_inner(
                Qwen4SlotTarget::Mixed {
                    prefill: prefill_slot,
                    prefill_rows: p_len,
                    decode_slots,
                },
                &all_tokens,
                true,
                false,
                false,
                None,
                false,
                capture_decode_df2,
                overlay,
                None,
            )?;

            self.apply_penalties_and_sample_batch_logits(
                b_len as i32,
                self.weights.geometry.n_vocab as i32,
                self.stream.raw(),
            )?;
        }

        self.scratch.sample_out_ids.copy_to_host_async(
            &mut self.scratch.sample_out_pinned.as_mut_slice()[..b_len * 4],
            &self.stream,
        )?;
        self.stream.sync()?;
        let out_ids: Vec<i32> = unsafe {
            std::slice::from_raw_parts(self.scratch.sample_out_pinned.as_ptr() as *const i32, b_len)
        }
        .to_vec();

        // Keep active decode lanes' DFlash2 KV rings 100% hot across piggyback prefill chunks
        // via one async batched 6-launch tap commit (overlapping with CPU token delivery!),
        // while resetting the non-tail prefill slot (tail chunks handle their own tap capture).
        if self.spec_method == SpecMethod::Dflash2 && self.dflash2.is_some() {
            if let Some(ref mut df2_slot) = prefill_slot.spec.dflash2 {
                df2_slot.reset();
            }
            if capture_decode_df2 {
                let backend = Qwen4DraftBackend::stream_only(&self.stream);
                if let Some(ref mut df2) = self.dflash2 {
                    let start_idxs: Vec<usize> = (0..b_len).collect();
                    let counts: Vec<usize> = vec![1; b_len];
                    let pos0s_u: Vec<usize> = pos0s.iter().map(|&p| p as usize).collect();
                    let mut spec_refs: Vec<&mut super::slot::Qwen4SpecSlotState> =
                        decode_slots.iter_mut().map(|s| &mut s.spec).collect();
                    df2.on_commit_batch(&mut spec_refs, &start_idxs, &counts, &pos0s_u, &backend)?;
                }
            } else {
                for s in decode_slots.iter_mut() {
                    if let Some(ref mut df2_slot) = s.spec.dflash2 {
                        df2_slot.reset();
                    }
                }
            }
        }
        Ok(out_ids.into_iter().map(|x| x.max(0) as u32).collect())
    }

    /// Execute one chunk with optional vision-tower embeddings spliced
    /// into the prefill at `<|image_pad|>` positions (Phase 4; see the
    /// `vision_splice` module docs for the exact-match contract).
    /// DFlash2 tap capture is disabled for vision chunks: the drafter's
    /// taps are a text-path mechanism and vision prefill does not feed
    /// them.
    pub fn forward_chunk_with_vision(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        compute_last_logits: bool,
        vision: Option<&Qwen4VisionEmbeddings>,
    ) -> Result<()> {
        self.validate_tokens(tokens, true)?;
        if !tokens.is_empty() && self.last_spec_slot_uid == Some(slot.slot_uid) {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
        }
        self.forward_chunk_inner(
            Qwen4SlotTarget::Single(slot),
            tokens,
            compute_last_logits,
            false,
            false,
            None,
            false,
            false,
            None,
            vision,
        )
    }

    /// `forward_tokens_logits` with optional vision embeddings. The
    /// whole stream is validated up front (vision row count must match
    /// the image_pad count exactly), then chunked like the text path,
    /// with each chunk handed exactly its own vision rows in order.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_logits_with_vision(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        vision: Option<&Qwen4VisionEmbeddings>,
    ) -> Result<Vec<f32>> {
        self.validate_tokens(tokens, false)?;
        let image_token_id = self.weights.geometry.image_token_id.map(|id| id as u32);
        validate_vision_splice(tokens, image_token_id, self.weights.geometry.n_embd, vision)?;
        let mut vision_off = 0usize;
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(self.max_exec_rows);
            let chunk = &tokens[off..off + take];
            let chunk_vision = match (vision, image_token_id) {
                (Some(v), Some(id)) => {
                    let n_here = chunk.iter().filter(|&&t| t == id).count();
                    if n_here == 0 {
                        None
                    } else {
                        let h = v.hidden();
                        let sub = Qwen4VisionEmbeddings::new(
                            v.as_slice()[vision_off * h..(vision_off + n_here) * h].to_vec(),
                            h,
                        )?;
                        vision_off += n_here;
                        Some(sub)
                    }
                }
                _ => None,
            };
            let is_last = off + take == tokens.len();
            self.forward_chunk_with_vision(slot, chunk, is_last, chunk_vision.as_ref())?;
            off += take;
        }
        let n_vocab = self.weights.geometry.n_vocab;
        let mut host = vec![0.0f32; n_vocab];
        let bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, n_vocab * 4) };
        self.scratch
            .logits
            .copy_to_host_async(bytes, &self.stream)?;
        self.stream.sync()?;
        Ok(host)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_chunk_inner(
        &mut self,
        target: Qwen4SlotTarget<'_, '_>,
        tokens: &[u32],
        compute_last_logits: bool,
        use_dpos: bool,
        ple_preloaded: bool,
        topk_in_stream: Option<usize>,
        capture_spec_snaps: bool,
        capture_dflash_taps: bool,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
        vision: Option<&Qwen4VisionEmbeddings>,
    ) -> Result<()> {
        self.forward_chunk_inner_with_spec_opts(
            target,
            tokens,
            compute_last_logits,
            use_dpos,
            ple_preloaded,
            topk_in_stream,
            capture_spec_snaps,
            capture_dflash_taps,
            overlay,
            vision,
            ForwardSpecOpts::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_chunk_inner_with_spec_opts(
        &mut self,
        mut target: Qwen4SlotTarget<'_, '_>,
        tokens: &[u32],
        compute_last_logits: bool,
        use_dpos: bool,
        ple_preloaded: bool,
        topk_in_stream: Option<usize>,
        capture_spec_snaps: bool,
        capture_dflash_taps: bool,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
        vision: Option<&Qwen4VisionEmbeddings>,
        spec_opts: ForwardSpecOpts,
    ) -> Result<()> {
        let rows = tokens.len();
        if rows == 0 {
            return Ok(());
        }
        if rows > self.max_exec_rows {
            bail!(
                "chunk rows {rows} > max_exec_rows {}",
                self.max_exec_rows
            );
        }
        self.validate_tokens(tokens, false)?;
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let is_batch = matches!(target, Qwen4SlotTarget::Batch(_));
        let is_tree_spec = matches!(target, Qwen4SlotTarget::SingleTree { .. });
        let is_batch_spec = matches!(
            target,
            Qwen4SlotTarget::BatchSpec { .. }
                | Qwen4SlotTarget::PackedSpec { .. }
                | Qwen4SlotTarget::MixedSpec { .. }
        );
        let mixed_prefill_rows = match &target {
            Qwen4SlotTarget::Mixed { prefill_rows, .. }
            | Qwen4SlotTarget::MixedSpec { prefill_rows, .. } => *prefill_rows,
            _ => 0,
        };
        let needed_lanes = match &target {
            Qwen4SlotTarget::Single(_) | Qwen4SlotTarget::SingleTree { .. } => 1,
            Qwen4SlotTarget::Batch(slots)
            | Qwen4SlotTarget::BatchSpec { slots, .. }
            | Qwen4SlotTarget::PackedSpec { slots, .. } => slots.len(),
            Qwen4SlotTarget::Mixed { decode_slots, .. }
            | Qwen4SlotTarget::MixedSpec { decode_slots, .. } => decode_slots.len(),
        };
        if needed_lanes > self.scratch.batch_lanes {
            self.scratch
                .ensure_batch_lanes(needed_lanes, self.weights.geometry.n_vocab)?;
            self.batch_graphs.clear();
            self.batch_spec_graphs.clear();
            self.packed_spec_graphs.clear();
            self.mixed_graphs.clear();
        }
        let pos_start: i32 = match &target {
            Qwen4SlotTarget::Single(slot) | Qwen4SlotTarget::SingleTree { slot, .. } => {
                let end = slot
                    .pos
                    .checked_add(rows)
                    .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu pos overflow"))?;
                if end > slot.max_ctx || end > max_supported_ctx {
                    bail!(
                        "Qwen4SlotStateGpu context overflow in prefill: pos={} + rows={} > max_ctx={} (limit={max_supported_ctx})",
                        slot.pos,
                        rows,
                        slot.max_ctx
                    );
                }
                slot.pos as i32
            }
            Qwen4SlotTarget::Batch(slots) => {
                let max_batch = qwen4_max_batch_decode();
                if slots.len() != rows || rows > max_batch {
                    bail!(
                        "Qwen4 batch size mismatch: slots={} tokens={} (max={max_batch})",
                        slots.len(),
                        rows
                    );
                }
                for (bi, s) in slots.iter().enumerate() {
                    let end = s.pos.checked_add(1).ok_or_else(|| {
                        anyhow::anyhow!("Qwen4SlotStateGpu[batch {bi}] pos overflow")
                    })?;
                    if end > s.max_ctx || end > max_supported_ctx {
                        bail!(
                            "Qwen4SlotStateGpu[batch {bi}] context overflow: pos={} + 1 > max_ctx={} (limit={max_supported_ctx})",
                            s.pos,
                            s.max_ctx
                        );
                    }
                }
                0
            }
            Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                let k = *k_steps;
                let max_b = qwen4_batch_spec_max_b();
                if slots.is_empty()
                    || slots.len() > max_b
                    || k < 2
                    || k > qwen4_batch_spec_max_k()
                    || k - 1 > super::batch_draft_limit(slots.len(), max_b)
                    || slots.len() * (k - 1) > super::verify_snap_capacity(max_b)
                    || slots.len() * k != rows
                {
                    bail!(
                        "Qwen4 batch-spec size mismatch: slots={} k={k} rows={rows}",
                        slots.len()
                    );
                }
                for (bi, s) in slots.iter().enumerate() {
                    let end = s.pos.checked_add(k).ok_or_else(|| {
                        anyhow::anyhow!("Qwen4SlotStateGpu[batch-spec {bi}] pos overflow")
                    })?;
                    if end > s.max_ctx || end > max_supported_ctx {
                        bail!(
                            "Qwen4SlotStateGpu[batch-spec {bi}] context overflow: pos={} + k={k} > max_ctx={} (limit={max_supported_ctx})",
                            s.pos,
                            s.max_ctx
                        );
                    }
                }
                0
            }
            Qwen4SlotTarget::PackedSpec {
                slots,
                total_rows,
                total_snaps,
            } => {
                let tr = *total_rows;
                let ts = *total_snaps;
                if slots.is_empty()
                    || slots.len() > super::QWEN4_BATCH_SPEC_MAX_B_EXTENDED
                    || tr != rows
                    || tr < slots.len()
                    || tr > super::packed_verify::layout::MAX_ROWS
                    || ts != tr - slots.len()
                    || ts > super::packed_verify::layout::MAX_SNAPS
                {
                    bail!(
                        "Qwen4 packed-spec size mismatch: slots={} total_rows={tr} total_snaps={ts} rows={rows}",
                        slots.len()
                    );
                }
                for (bi, s) in slots.iter().enumerate() {
                    if s.pos >= s.max_ctx || s.pos >= max_supported_ctx {
                        bail!(
                            "Qwen4SlotStateGpu[packed-spec {bi}] context overflow: pos={} >= max_ctx={} (limit={max_supported_ctx})",
                            s.pos,
                            s.max_ctx
                        );
                    }
                }
                0
            }
            Qwen4SlotTarget::Mixed {
                prefill,
                prefill_rows,
                decode_slots,
            } => {
                let p = *prefill_rows;
                if p == 0
                    || decode_slots.is_empty()
                    || decode_slots.len() > QWEN4_MAX_BATCH_DECODE
                    || p + decode_slots.len() != rows
                {
                    bail!(
                        "Qwen4 mixed size mismatch: prefill_rows={p} decode_slots={} rows={rows}",
                        decode_slots.len()
                    );
                }
                let p_end = prefill
                    .pos
                    .checked_add(p)
                    .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu[mixed prefill] pos overflow"))?;
                if p_end > prefill.max_ctx || p_end > max_supported_ctx {
                    bail!(
                        "Qwen4SlotStateGpu[mixed prefill] context overflow: pos={} + p={p} > max_ctx={} (limit={max_supported_ctx})",
                        prefill.pos,
                        prefill.max_ctx
                    );
                }
                for (bi, s) in decode_slots.iter().enumerate() {
                    if s.slot_uid == prefill.slot_uid {
                        bail!("Qwen4 mixed target aliases prefill slot with decode slot {bi}");
                    }
                    let end = s.pos.checked_add(1).ok_or_else(|| {
                        anyhow::anyhow!("Qwen4SlotStateGpu[mixed decode {bi}] pos overflow")
                    })?;
                    if end > s.max_ctx || end > max_supported_ctx {
                        bail!(
                            "Qwen4SlotStateGpu[mixed decode {bi}] context overflow: pos={} + 1 > max_ctx={} (limit={max_supported_ctx})",
                            s.pos,
                            s.max_ctx
                        );
                    }
                }
                prefill.pos as i32
            }
            Qwen4SlotTarget::MixedSpec {
                prefill,
                prefill_rows,
                decode_slots,
                k_steps,
            } => {
                let p = *prefill_rows;
                let k = *k_steps;
                let b_len = decode_slots.len();
                let max_b = qwen4_batch_spec_max_b();
                let max_k = qwen4_batch_spec_max_k();
                let dec_rows = b_len.saturating_mul(k);
                let draft_ok = if b_len == 1 {
                    k - 1 < max_k
                } else {
                    k - 1 <= super::batch_draft_limit(b_len, max_b)
                };
                if p == 0
                    || b_len == 0
                    || b_len > max_b
                    || k < 2
                    || k > max_k
                    || !draft_ok
                    || b_len * (k - 1) > super::verify_snap_capacity(max_b)
                    || dec_rows > super::verify_row_capacity(max_b)
                    || p + dec_rows != rows
                {
                    bail!(
                        "Qwen4 mixed-spec size mismatch: prefill_rows={p} decode_slots={b_len} k={k} rows={rows}"
                    );
                }
                let p_end = prefill
                    .pos
                    .checked_add(p)
                    .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu[mixed-spec prefill] pos overflow"))?;
                if p_end > prefill.max_ctx || p_end > max_supported_ctx {
                    bail!(
                        "Qwen4SlotStateGpu[mixed-spec prefill] context overflow: pos={} + p={p} > max_ctx={} (limit={max_supported_ctx})",
                        prefill.pos,
                        prefill.max_ctx
                    );
                }
                for (bi, s) in decode_slots.iter().enumerate() {
                    if s.slot_uid == prefill.slot_uid {
                        bail!("Qwen4 mixed-spec target aliases prefill slot with decode slot {bi}");
                    }
                    let end = s.pos.checked_add(k).ok_or_else(|| {
                        anyhow::anyhow!("Qwen4SlotStateGpu[mixed-spec decode {bi}] pos overflow")
                    })?;
                    if end > s.max_ctx || end > max_supported_ctx {
                        bail!(
                            "Qwen4SlotStateGpu[mixed-spec decode {bi}] context overflow: pos={} + k={k} > max_ctx={} (limit={max_supported_ctx})",
                            s.pos,
                            s.max_ctx
                        );
                    }
                }
                prefill.pos as i32
            }
        };
        let eff_passes = self.effective_passes();
        let ple_layer_idx = self.ple_layer_idx()?;
        if eff_passes > 1 {
            if let Some(ple_idx) = ple_layer_idx {
                if self.loop_cfg.loop_start <= ple_idx {
                    bail!(
                        "Invalid Qwen4 loop_start={} (must be > PLE layer_idx={ple_idx} so PLE layer is outside loop)",
                        self.loop_cfg.loop_start
                    );
                }
            }
        }
        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        match &mut target {
            Qwen4SlotTarget::Single(slot) | Qwen4SlotTarget::SingleTree { slot, .. } => {
                slot.last_loop_fp = cur_fp
            }
            Qwen4SlotTarget::Batch(slots)
            | Qwen4SlotTarget::BatchSpec { slots, .. }
            | Qwen4SlotTarget::PackedSpec { slots, .. } => {
                for s in slots.iter_mut() {
                    s.last_loop_fp = cur_fp;
                }
            }
            Qwen4SlotTarget::Mixed {
                prefill,
                decode_slots,
                ..
            }
            | Qwen4SlotTarget::MixedSpec {
                prefill,
                decode_slots,
                ..
            } => {
                prefill.last_loop_fp = cur_fp;
                for s in decode_slots.iter_mut() {
                    s.last_loop_fp = cur_fp;
                }
            }
        }
        let g = self.weights.geometry.clone();
        let h_dim = g.n_embd as i32;
        let hc_c = g.hc_count as i32;
        let hc_dim = h_dim * hc_c;
        let rows_i = rows as i32;

        // Build active visit schedule from runtime `loop_cfg` (clamped to executor/slot capacity)
        let (visits, n_lin_visits, n_full_visits) =
            barbatos_loader::Qwen4ModelGeometry::build_visits(
                g.n_layers,
                self.loop_cfg.loop_start,
                self.loop_cfg.loop_end,
                eff_passes,
                &g.full_pattern,
            );
        match &mut target {
            Qwen4SlotTarget::Single(slot) | Qwen4SlotTarget::SingleTree { slot, .. } => {
                if n_lin_visits > slot.gdn_ssm_len()
                    || n_lin_visits > slot.gdn_conv.len()
                    || n_full_visits > slot.qsa_k.len()
                {
                    bail!(
                        "Qwen4SlotStateGpu capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                        slot.gdn_ssm_len(),
                        slot.qsa_k.len()
                    );
                }
                slot.ensure_kv_writable_range(slot.pos, slot.pos + rows, &self.stream)?;
            }
            Qwen4SlotTarget::Batch(slots) => {
                for (bi, s) in slots.iter_mut().enumerate() {
                    if n_lin_visits > s.gdn_ssm_len()
                        || n_lin_visits > s.gdn_conv.len()
                        || n_full_visits > s.qsa_k.len()
                    {
                        bail!(
                            "Qwen4SlotStateGpu[batch {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                            s.gdn_ssm_len(),
                            s.qsa_k.len()
                        );
                    }
                    s.ensure_kv_writable_range(s.pos, s.pos + 1, &self.stream)?;
                }
            }
            Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                let ks = *k_steps;
                for (bi, s) in slots.iter_mut().enumerate() {
                    if n_lin_visits > s.gdn_ssm_len()
                        || n_lin_visits > s.gdn_conv.len()
                        || n_full_visits > s.qsa_k.len()
                    {
                        bail!(
                            "Qwen4SlotStateGpu[batch {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                            s.gdn_ssm_len(),
                            s.qsa_k.len()
                        );
                    }
                    s.ensure_kv_writable_range(s.pos, s.pos + ks, &self.stream)?;
                }
            }
            Qwen4SlotTarget::PackedSpec { slots, .. } => {
                for (bi, s) in slots.iter_mut().enumerate() {
                    if n_lin_visits > s.gdn_ssm_len()
                        || n_lin_visits > s.gdn_conv.len()
                        || n_full_visits > s.qsa_k.len()
                    {
                        bail!(
                            "Qwen4SlotStateGpu[packed-spec {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                            s.gdn_ssm_len(),
                            s.qsa_k.len()
                        );
                    }
                }
            }
            Qwen4SlotTarget::Mixed {
                prefill,
                decode_slots,
                prefill_rows,
            } => {
                let pf_rows = *prefill_rows;
                if n_lin_visits > prefill.gdn_ssm_len()
                    || n_lin_visits > prefill.gdn_conv.len()
                    || n_full_visits > prefill.qsa_k.len()
                {
                    bail!(
                        "Qwen4SlotStateGpu[mixed prefill] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                        prefill.gdn_ssm_len(),
                        prefill.qsa_k.len()
                    );
                }
                prefill.ensure_kv_writable_range(prefill.pos, prefill.pos + pf_rows, &self.stream)?;
                for (bi, s) in decode_slots.iter_mut().enumerate() {
                    if n_lin_visits > s.gdn_ssm_len()
                        || n_lin_visits > s.gdn_conv.len()
                        || n_full_visits > s.qsa_k.len()
                    {
                        bail!(
                            "Qwen4SlotStateGpu[mixed decode {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                            s.gdn_ssm_len(),
                            s.qsa_k.len()
                        );
                    }
                    s.ensure_kv_writable_range(s.pos, s.pos + 1, &self.stream)?;
                }
            }
            Qwen4SlotTarget::MixedSpec {
                prefill,
                decode_slots,
                prefill_rows,
                k_steps,
            } => {
                let pf_rows = *prefill_rows;
                let ks = *k_steps;
                if n_lin_visits > prefill.gdn_ssm_len()
                    || n_lin_visits > prefill.gdn_conv.len()
                    || n_full_visits > prefill.qsa_k.len()
                {
                    bail!(
                        "Qwen4SlotStateGpu[mixed-spec prefill] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                        prefill.gdn_ssm_len(),
                        prefill.qsa_k.len()
                    );
                }
                prefill.ensure_kv_writable_range(prefill.pos, prefill.pos + pf_rows, &self.stream)?;
                for (bi, s) in decode_slots.iter_mut().enumerate() {
                    if n_lin_visits > s.gdn_ssm_len()
                        || n_lin_visits > s.gdn_conv.len()
                        || n_full_visits > s.qsa_k.len()
                    {
                        bail!(
                            "Qwen4SlotStateGpu[mixed-spec decode {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                            s.gdn_ssm_len(),
                            s.qsa_k.len()
                        );
                    }
                    s.ensure_kv_writable_range(s.pos, s.pos + ks, &self.stream)?;
                }
            }
        }

        // In multi-slot continuous batching / mixed piggyback mode, upload per-slot pointer tables
        // (skipped during CUDA Graph capture when caller already staged `batch_*_ptrs`!).
        if !ple_preloaded {
            let qsa_k_steps = match &target {
                Qwen4SlotTarget::MixedSpec { k_steps, .. } => *k_steps,
                _ => 1,
            };
            let batch_slots_opt = match &target {
                Qwen4SlotTarget::Batch(slots) => Some(&**slots),
                Qwen4SlotTarget::BatchSpec { slots, .. } => Some(&**slots),
                Qwen4SlotTarget::PackedSpec { .. } => {
                    bail!("PackedSpec requires ple_preloaded=true")
                }
                Qwen4SlotTarget::Mixed { decode_slots, .. }
                | Qwen4SlotTarget::MixedSpec { decode_slots, .. } => Some(&**decode_slots),
                Qwen4SlotTarget::Single(_) | Qwen4SlotTarget::SingleTree { .. } => None,
            };
            if let Some(slots) = batch_slots_opt {
                let b_len = slots.len();
                // Invalidate cached graph pointer-table key so subsequent CUDA-Graphed batch steps
                // refresh `batch_*_ptrs` if their slot set differs.
                self.last_batch_ptrs_key = super::BatchPtrsCacheKey::None;
                if mixed_prefill_rows > 0 {
                    let ple_ptrs_p = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.scratch.batch_ple_ptrs_pinned.as_mut_ptr() as *mut u64,
                            b_len,
                        )
                    };
                    for (bi, s) in slots.iter().enumerate() {
                        ple_ptrs_p[bi] = s.ple_conv_hist.as_ptr() as u64;
                    }
                    self.scratch.batch_ple_ptrs.copy_from_host_async(
                        &self.scratch.batch_ple_ptrs_pinned.as_slice()[..b_len * 8],
                        &self.stream,
                    )?;
                }
                let ptrs_len = n_lin_visits * b_len * 2;
                let ptrs_bytes = ptrs_len
                    .checked_mul(8)
                    .ok_or_else(|| anyhow::anyhow!("batch_gdn_ptrs size overflow"))?;
                if ptrs_bytes > self.scratch.batch_gdn_ptrs.bytes()
                    || ptrs_bytes > self.scratch.batch_gdn_ptrs_pinned.bytes()
                {
                    bail!(
                        "batch_gdn_ptrs overflow: need {ptrs_bytes} B > scratch {} B (n_lin={n_lin_visits}, B={b_len})",
                        self.scratch.batch_gdn_ptrs.bytes()
                    );
                }
                let ptrs_p = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.scratch.batch_gdn_ptrs_pinned.as_mut_ptr() as *mut u64,
                        ptrs_len,
                    )
                };
                let mut p_idx = 0usize;
                for lin_idx in 0..n_lin_visits {
                    for s in slots.iter() {
                        ptrs_p[p_idx] = s.gdn_conv[lin_idx].as_ptr() as u64;
                        p_idx += 1;
                    }
                }
                for lin_idx in 0..n_lin_visits {
                    for s in slots.iter() {
                        ptrs_p[p_idx] = s.gdn_ssm_visit_ptr(lin_idx) as u64;
                        p_idx += 1;
                    }
                }
                self.scratch.batch_gdn_ptrs.copy_from_host_async(
                    &self.scratch.batch_gdn_ptrs_pinned.as_slice()[..ptrs_bytes],
                    &self.stream,
                )?;
                if is_batch || mixed_prefill_rows > 0 {
                    let qsa_rows = b_len * qsa_k_steps;
                    let qsa_len = n_full_visits * qsa_rows;
                    let qsa_bytes = qsa_len * std::mem::size_of::<QsaBatchSlotGpu>();
                    if qsa_bytes > self.scratch.batch_qsa_ptrs.bytes()
                        || qsa_bytes > self.scratch.batch_qsa_ptrs_pinned.bytes()
                    {
                        bail!(
                            "batch_qsa_ptrs overflow: need {qsa_bytes} B > scratch {} B",
                            self.scratch.batch_qsa_ptrs.bytes()
                        );
                    }
                    let qsa_p = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.scratch.batch_qsa_ptrs_pinned.as_mut_ptr() as *mut QsaBatchSlotGpu,
                            qsa_len,
                        )
                    };
                    let mut q_idx = 0usize;
                    for f_idx in 0..n_full_visits {
                        for s in slots.iter() {
                            let entry = QsaBatchSlotGpu {
                                k_cache: s.qsa_k[f_idx].as_ptr() as u64,
                                v_cache: s.qsa_v[f_idx].as_ptr() as u64,
                                idx_k_raw_cache: s.qsa_idx_k_raw[f_idx].as_ptr() as u64,
                                idx_k_blk_cache: s.qsa_idx_k_blk[f_idx].as_ptr() as u64,
                                max_ctx: s.max_ctx as i32,
                                pad: 0,
                                k_scl: s
                                    .qsa_k_scl
                                    .get(f_idx)
                                    .map(|b| b.as_ptr() as u64)
                                    .unwrap_or(0),
                                v_scl: s
                                    .qsa_v_scl
                                    .get(f_idx)
                                    .map(|b| b.as_ptr() as u64)
                                    .unwrap_or(0),
                            };
                            for _ in 0..qsa_k_steps {
                                qsa_p[q_idx] = entry;
                                q_idx += 1;
                            }
                        }
                    }
                    self.scratch.batch_qsa_ptrs.copy_from_host_async(
                        &self.scratch.batch_qsa_ptrs_pinned.as_slice()[..qsa_bytes],
                        &self.stream,
                    )?;
                    if !use_dpos {
                        let pos_bytes = qsa_rows * 4;
                        if pos_bytes > self.scratch.d_pos_batch.bytes()
                            || pos_bytes > self.scratch.d_pos_pinned.bytes()
                        {
                            bail!(
                                "d_pos_batch overflow: need {pos_bytes} B > scratch {} B",
                                self.scratch.d_pos_batch.bytes()
                            );
                        }
                        let pos_p = unsafe {
                            std::slice::from_raw_parts_mut(
                                self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32,
                                qsa_rows,
                            )
                        };
                        let mut pi = 0usize;
                        for s in slots.iter() {
                            for r in 0..qsa_k_steps {
                                pos_p[pi] = (s.pos + r) as i32;
                                pi += 1;
                            }
                        }
                        self.scratch.d_pos_batch.copy_from_host_async(
                            &self.scratch.d_pos_pinned.as_slice()[..pos_bytes],
                            &self.stream,
                        )?;
                    }
                }
            }
        }


        let ctx = ForwardCtx {
            #[cfg(not(target_os = "linux"))]
            fast: Default::default(),
            #[cfg(target_os = "linux")]
            fast: match &target {
                Qwen4SlotTarget::BatchSpec { slots, k_steps }
                    if capture_spec_snaps && rows > QWEN4_MAX_BATCH_DECODE =>
                {
                    super::verify_fast::Paths::configured().for_target(
                        barbatos_cuda_sys::backend_caps().backend_kind
                            == barbatos_cuda_sys::GpuBackendKind::Cuda,
                        qwen4_batch_spec_max_b(),
                        Some((slots.len(), *k_steps)),
                        rows,
                        (g.n_embd, g.hc_count, g.hc_lowrank, g.n_ff_shared),
                    )
                }
                Qwen4SlotTarget::Batch(_) => super::verify_fast::Paths::for_batch_decode64(
                    barbatos_cuda_sys::backend_caps().backend_kind
                        == barbatos_cuda_sys::GpuBackendKind::Cuda,
                    qwen4_max_batch_decode(),
                    rows,
                    (g.n_embd, g.hc_count, g.hc_lowrank, g.n_ff_shared),
                ),
                _ => Default::default(),
            },
            rows,
            rows_i,
            h_dim,
            hc_c,
            hc_dim,
            pos_start,
            eff_passes,
            n_lin_visits,
            is_batch,
            is_batch_spec,
            is_tree_spec,
            mixed_prefill_rows,
            mixed_qsa_regime: match &target {
                Qwen4SlotTarget::Mixed {
                    prefill,
                    prefill_rows,
                    ..
                } if use_dpos => {
                    classify_mixed_qsa_regime(
                        prefill.pos,
                        *prefill_rows,
                        g.indexer_budget,
                        self.scratch.qsa_split_buf.bytes(),
                    )
                    .unwrap_or(0)
                }
                _ => 0,
            },
            use_dpos,
            ple_preloaded,
            compute_last_logits,
            topk_in_stream,
            capture_spec_snaps,
            skip_verify_sample_topkp: spec_opts.skip_verify_sample_topkp,
            overlap_tap_commit: spec_opts.overlap_tap_commit,
        };

        let (mut ple_inline, mut ple_handle) =
            self.run_embed_and_ple(&mut target, tokens, ple_layer_idx, &ctx, vision)?;

        let mut prof = ForwardProf::new(&target, rows, use_dpos, ple_preloaded, &self.stream)?;

        let tap_req: SpecTapRequest = match self.spec_method {
            SpecMethod::Dflash2 if capture_dflash_taps => self
                .dflash2
                .as_ref()
                .map(Qwen4Drafter::tap_request)
                .unwrap_or(SpecTapRequest::None),
            _ => SpecTapRequest::None,
        };
        let loop_start = self.loop_cfg.loop_start;
        let loop_end = self.loop_cfg.loop_end;

        let mut next_hc_normed = false;
        let all_taps_mask: u8 = (1u8 << QDF2_TAPS) - 1;
        let mut taps_captured_mask: u8 = 0;
        let mut tap_commit_forked = false;

        let body_res: Result<()> = (|| {
            for (vi, v) in visits.iter().enumerate() {
                let l = v.layer;
                self.run_ple_layer_inject(
                    l,
                    &mut target,
                    &g,
                    &ctx,
                    &mut ple_inline,
                    &mut ple_handle,
                    &mut prof,
                )?;

                let next_attn_tap_slot: Option<usize> =
                    tap_req.next_attn_tap_slot(l, v.pass, eff_passes, loop_start, loop_end);
                let attn_q8_ready = self.run_attn_hc_pre(
                    l,
                    &g,
                    &ctx,
                    &mut next_hc_normed,
                    next_attn_tap_slot,
                    &mut prof,
                )?;
                if let Some(ti) = next_attn_tap_slot {
                    taps_captured_mask |= 1u8 << ti;
                    if !tap_commit_forked && taps_captured_mask == all_taps_mask {
                        if let (Some(ov), Some(ref mut df2)) =
                            (ctx.overlap_tap_commit, self.dflash2.as_mut())
                        {
                            df2.fork_overlapped_commit_taps_batch(ov, &self.stream)?;
                            tap_commit_forked = true;
                        }
                    }
                }

                match &self.weights.layers[l].mixer {
                    Qwen4MixerWeights::Gdn(_) => {
                        self.run_gdn_layer(
                            l,
                            v.linear_visit_idx.unwrap(),
                            &mut target,
                            &g,
                            &ctx,
                            attn_q8_ready,
                            &mut prof,
                        )?;
                    }
                    Qwen4MixerWeights::Qsa(_) => {
                        self.run_qsa_layer(
                            l,
                            v.full_visit_idx.unwrap(),
                            &mut target,
                            &g,
                            &ctx,
                            attn_q8_ready,
                            &mut prof,
                        )?;
                    }
                }

                let ffn_q8_ready = self.run_hc_post(l, &g, &ctx, &mut prof)?;

                let post_layer_tap: Option<(usize, Qwen4TapMode)> =
                    tap_req.post_layer_tap(l, v.pass, eff_passes, loop_start, loop_end);
                self.run_moe_layer(
                    l,
                    vi,
                    &visits,
                    &g,
                    &ctx,
                    ffn_q8_ready,
                    post_layer_tap.is_some(),
                    &mut next_hc_normed,
                    overlay,
                    &mut prof,
                )?;
                self.run_post_layer_hooks(v, &g, &ctx, post_layer_tap, &mut prof)?;
                if let Some((ti, _)) = post_layer_tap {
                    taps_captured_mask |= 1u8 << ti;
                    if !tap_commit_forked && taps_captured_mask == all_taps_mask {
                        if let (Some(ov), Some(ref mut df2)) =
                            (ctx.overlap_tap_commit, self.dflash2.as_mut())
                        {
                            df2.fork_overlapped_commit_taps_batch(ov, &self.stream)?;
                            tap_commit_forked = true;
                        }
                    }
                }
            }

            match &mut target {
                Qwen4SlotTarget::Single(slot) => {
                    if !use_dpos {
                        slot.pos += rows;
                    }
                }
                Qwen4SlotTarget::SingleTree { .. } => {
                    // Tree speculation advances `slot.pos` by `keep_len` after acceptance & compaction.
                }
                Qwen4SlotTarget::Batch(slots) => {
                    if !use_dpos {
                        for s in slots.iter_mut() {
                            s.pos += 1;
                        }
                    }
                }
                Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                    if !use_dpos {
                        for s in slots.iter_mut() {
                            s.pos += *k_steps;
                        }
                    }
                }
                Qwen4SlotTarget::PackedSpec { .. } => {
                    if !use_dpos {
                        bail!("PackedSpec requires use_dpos=true");
                    }
                }
                Qwen4SlotTarget::Mixed {
                    prefill,
                    prefill_rows,
                    decode_slots,
                } => {
                    if !use_dpos {
                        prefill.pos += *prefill_rows;
                        for s in decode_slots.iter_mut() {
                            s.pos += 1;
                        }
                    }
                }
                Qwen4SlotTarget::MixedSpec {
                    prefill,
                    prefill_rows,
                    decode_slots,
                    k_steps,
                } => {
                    if !use_dpos {
                        prefill.pos += *prefill_rows;
                        for s in decode_slots.iter_mut() {
                            s.pos += *k_steps;
                        }
                    }
                }
            }

            self.run_lm_head_and_verify(&g, &ctx, next_hc_normed, &mut prof)?;
            Ok(())
        })();

        // Always join `df2.side_stream` back into `self.stream` if forked, even on error,
        // so CUDA Graph capture never exits with an unjoined side stream.
        if tap_commit_forked {
            if let Some(ref df2) = self.dflash2 {
                let join_res = df2.join_overlapped_commit_taps_batch(&self.stream);
                body_res?;
                join_res?;
            } else {
                body_res?;
            }
        } else {
            body_res?;
        }
        prof.report(rows, visits.len(), &self.stream);
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn run_embed_and_ple(
        &mut self,
        target: &mut Qwen4SlotTarget<'_, '_>,
        tokens: &[u32],
        ple_layer_idx: Option<usize>,
        ctx: &ForwardCtx,
        vision: Option<&Qwen4VisionEmbeddings>,
    ) -> Result<(
        Option<Vec<f32>>,
        Option<std::thread::JoinHandle<Result<Vec<f32>>>>,
    )> {
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let ple_preloaded = ctx.ple_preloaded;
        let st = self.stream.raw();
        // 0a. Vision splice validation (Phase 4): runs before any
        // embedding work so a count/width mismatch aborts the forward
        // cleanly, with no partial splice. Skipped on the preloaded
        // (CUDA-graph capture) path, which stages embeddings ahead of
        // time and never re-embeds; vision embeddings there are an
        // error, since they could not be spliced.
        let image_token_id = self.weights.geometry.image_token_id.map(|id| id as u32);
        let splice_rows = if ple_preloaded {
            if vision.is_some() {
                bail!(
                    "vision splice: embeddings supplied on the preloaded/graph-capture \
                     path, which cannot splice"
                );
            }
            0
        } else {
            let n = validate_vision_splice(tokens, image_token_id, h_dim as usize, vision)?;
            if n > 0 {
                // Flat positions for image rows: `vision_row_position`
                // in vision_splice is the canonical statement of the
                // scheme; assert the assigned positions land inside
                // this chunk's position range.
                let id = image_token_id.expect("validated: image_token_id present");
                for p in image_row_positions(tokens, id, ctx.pos_start) {
                    debug_assert!(p >= ctx.pos_start && p < ctx.pos_start + rows_i);
                }
            }
            n
        };
        // 0. Offloaded PLE gather (skipped during CUDA Graph capture when host already staged `scratch.ple_emb`!)
        let mut ple_inline: Option<Vec<f32>> = None;
        let ple_handle = if ple_preloaded {
            None
        } else if let Some(ple_w) =
            ple_layer_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref())
        {
            let row_ids = match target {
                Qwen4SlotTarget::Single(slot) => {
                    compute_ple_row_ids(tokens, &mut slot.ple_prev_tokens, slot.eos_token_id, ple_w)
                }
                Qwen4SlotTarget::SingleTree { .. } => {
                    bail!("SingleTree requires ple_preloaded=true (GPU PLE tree row_ids)");
                }
                Qwen4SlotTarget::Batch(slots) => {
                    let mut all = Vec::with_capacity(rows * 16);
                    for (bi, s) in slots.iter_mut().enumerate() {
                        let r_ids = compute_ple_row_ids(
                            &[tokens[bi]],
                            &mut s.ple_prev_tokens,
                            s.eos_token_id,
                            ple_w,
                        );
                        all.extend_from_slice(&r_ids);
                    }
                    all
                }
                Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                    let k = *k_steps;
                    let mut all = Vec::with_capacity(rows * 16);
                    for (bi, s) in slots.iter_mut().enumerate() {
                        let r_ids = compute_ple_row_ids(
                            &tokens[bi * k..(bi + 1) * k],
                            &mut s.ple_prev_tokens,
                            s.eos_token_id,
                            ple_w,
                        );
                        all.extend_from_slice(&r_ids);
                    }
                    all
                }
                Qwen4SlotTarget::PackedSpec { .. } => {
                    bail!("PackedSpec requires ple_preloaded=true");
                }
                Qwen4SlotTarget::Mixed {
                    prefill,
                    prefill_rows,
                    decode_slots,
                } => {
                    let p = *prefill_rows;
                    let mut all = Vec::with_capacity(rows * 16);
                    let p_ids = compute_ple_row_ids(
                        &tokens[..p],
                        &mut prefill.ple_prev_tokens,
                        prefill.eos_token_id,
                        ple_w,
                    );
                    all.extend_from_slice(&p_ids);
                    for (bi, s) in decode_slots.iter_mut().enumerate() {
                        let r_ids = compute_ple_row_ids(
                            &[tokens[p + bi]],
                            &mut s.ple_prev_tokens,
                            s.eos_token_id,
                            ple_w,
                        );
                        all.extend_from_slice(&r_ids);
                    }
                    all
                }
                Qwen4SlotTarget::MixedSpec {
                    prefill,
                    prefill_rows,
                    decode_slots,
                    k_steps,
                } => {
                    let p = *prefill_rows;
                    let k = *k_steps;
                    let mut all = Vec::with_capacity(rows * 16);
                    let p_ids = compute_ple_row_ids(
                        &tokens[..p],
                        &mut prefill.ple_prev_tokens,
                        prefill.eos_token_id,
                        ple_w,
                    );
                    all.extend_from_slice(&p_ids);
                    for (bi, s) in decode_slots.iter_mut().enumerate() {
                        let r_ids = compute_ple_row_ids(
                            &tokens[p + bi * k..p + (bi + 1) * k],
                            &mut s.ple_prev_tokens,
                            s.eos_token_id,
                            ple_w,
                        );
                        all.extend_from_slice(&r_ids);
                    }
                    all
                }
            };
            if self.weights.ple_table_gpu.is_some() {
                self.stage_ple_row_ids(&row_ids)?;
                None
            } else if rows <= QWEN4_BATCH_SPEC_MAX_ROWS {
                let mut buf = vec![0.0f32; row_ids.len() * 128];
                self.weights.pack.read_ple_rows_q4_0(&row_ids, &mut buf)?;
                ple_inline = Some(buf);
                None
            } else {
                let pack = Arc::clone(&self.weights.pack);
                Some(std::thread::spawn(move || -> Result<Vec<f32>> {
                    let mut buf = vec![0.0f32; row_ids.len() * 128];
                    pack.read_ple_rows_q4_0(&row_ids, &mut buf)?;
                    Ok(buf)
                }))
            }
        } else {
            None
        };

        // 1. Upload token IDs -> embed (GPU BF16 or host-mmap Q8_0/BF16) -> 4-stream HC expand
        if let Some(ref te_dev) = self.weights.token_embd {
            if !ple_preloaded {
                let tok_bytes_len = rows * 4;
                if tok_bytes_len <= self.scratch.tok_ids_pinned.bytes() {
                    let tok_p = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32,
                            rows,
                        )
                    };
                    for (dst, &src) in tok_p.iter_mut().zip(tokens.iter()) {
                        *dst = src as i32;
                    }
                    self.scratch.tok_ids.copy_from_host_async(
                        &self.scratch.tok_ids_pinned.as_slice()[..tok_bytes_len],
                        &self.stream,
                    )?;
                } else {
                    let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
                    let tok_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(tok_i32.as_ptr() as *const u8, tok_bytes_len)
                    };
                    self.scratch
                        .tok_ids
                        .copy_from_host_async(tok_bytes, &self.stream)?;
                }
            }
            check(unsafe {
                ffi::barbatos_embed_bf16_f32(
                    te_dev.as_ptr() as *const u16,
                    self.scratch.tok_ids.as_ptr() as *const i32,
                    self.scratch.x_emb.as_mut_ptr() as *mut f32,
                    rows_i,
                    h_dim,
                    st,
                )
            })?;
            if splice_rows > 0 {
                splice_vision_rows_device(
                    tokens,
                    image_token_id,
                    &mut self.scratch.x_emb,
                    h_dim as usize,
                    vision,
                    &self.stream,
                )?;
            }
        } else if !ple_preloaded {
            let mut host_x = vec![0.0f32; rows * (h_dim as usize)];
            self.weights
                .pack
                .read_token_embd_rows_f32(tokens, &mut host_x)?;
            if splice_rows > 0 {
                splice_vision_rows_host(
                    tokens,
                    image_token_id,
                    &mut host_x,
                    h_dim as usize,
                    vision,
                )?;
            }
            let x_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(host_x.as_ptr() as *const u8, host_x.len() * 4)
            };
            self.scratch
                .x_emb
                .copy_from_host_async(x_bytes, &self.stream)?;
        }
        check(unsafe {
            ffi::barbatos_qwen4_hc_expand_f32(
                self.scratch.x_emb.as_ptr() as *const f32,
                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                rows_i,
                h_dim,
                hc_c,
                st,
            )
        })?;
        Ok((ple_inline, ple_handle))
    }

    /// Stage PLE row IDs onto device (`scratch.ple_row_ids`) via pinned async H2D when small
    /// (`<= 24 * 16` rows = 3 KiB) or direct async H2D for large prefill chunks (`<= 256 KiB`).
    pub(super) fn stage_ple_row_ids(&mut self, row_ids: &[u64]) -> Result<()> {
        let n_bytes = row_ids
            .len()
            .checked_mul(8)
            .ok_or_else(|| anyhow::anyhow!("PLE row_ids byte length overflow"))?;
        if n_bytes == 0 {
            return Ok(());
        }
        if n_bytes > self.scratch.ple_row_ids.bytes() {
            bail!(
                "PLE row_ids overflow: need {n_bytes} B > scratch {} B",
                self.scratch.ple_row_ids.bytes()
            );
        }
        let src_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(row_ids.as_ptr() as *const u8, n_bytes) };
        if n_bytes <= self.scratch.ple_ids_pinned.bytes() {
            self.scratch.ple_ids_pinned.as_mut_slice()[..n_bytes].copy_from_slice(src_bytes);
            let pinned_slice = &self.scratch.ple_ids_pinned.as_slice()[..n_bytes];
            self.scratch
                .ple_row_ids
                .copy_from_host_async(pinned_slice, &self.stream)?;
        } else {
            self.scratch
                .ple_row_ids
                .copy_from_host_async(src_bytes, &self.stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run_ple_layer_inject(
        &mut self,
        l: usize,
        target: &mut Qwen4SlotTarget<'_, '_>,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        ple_inline: &mut Option<Vec<f32>>,
        ple_handle: &mut Option<std::thread::JoinHandle<Result<Vec<f32>>>>,
        prof: &mut ForwardProf,
    ) -> Result<()> {
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let hc_dim = ctx.hc_dim;
        let ple_preloaded = ctx.ple_preloaded;
        let capture_spec_snaps = ctx.capture_spec_snaps;
        let st = self.stream.raw();
        let lw = &self.weights.layers[l];
        // Optional PLE injection at Layer 1 (before attn_hyper_connection, exact HF order!)
        if let Some(ref ple_w) = lw.ple {
            let run_ple = if let Some(ref ple_gpu) = self.weights.ple_table_gpu {
                check(unsafe {
                    match ple_gpu.format {
                        crate::qwen4_weights::PleGpuFormat::Nvfp4 => {
                            ffi::barbatos_qwen4_ple_gather_nvfp4_f32(
                                ple_gpu.buf.as_ptr() as *const u8,
                                self.scratch.ple_row_ids.as_ptr() as *const u64,
                                self.scratch.ple_emb.as_mut_ptr() as *mut f32,
                                (rows * 16) as i32,
                                ple_gpu.total_rows,
                                st,
                            )
                        }
                        crate::qwen4_weights::PleGpuFormat::Q8_0 => {
                            ffi::barbatos_qwen4_ple_gather_q8_0_f32(
                                ple_gpu.buf.as_ptr() as *const u8,
                                self.scratch.ple_row_ids.as_ptr() as *const u64,
                                self.scratch.ple_emb.as_mut_ptr() as *mut f32,
                                (rows * 16) as i32,
                                ple_gpu.total_rows,
                                st,
                            )
                        }
                        crate::qwen4_weights::PleGpuFormat::Q4_0
                        | crate::qwen4_weights::PleGpuFormat::Bf16 => {
                            ffi::barbatos_qwen4_ple_gather_f32(
                                ple_gpu.buf.as_ptr() as *const u8,
                                self.scratch.ple_row_ids.as_ptr() as *const u64,
                                self.scratch.ple_emb.as_mut_ptr() as *mut f32,
                                (rows * 16) as i32,
                                ple_gpu.total_rows,
                                ple_gpu.format as i32,
                                st,
                            )
                        }
                    }
                })?;
                true
            } else if ple_preloaded {
                true
            } else {
                let host_ple_opt = if let Some(buf) = ple_inline.take() {
                    Some(buf)
                } else if let Some(handle) = ple_handle.take() {
                    Some(
                        handle
                            .join()
                            .map_err(|_| anyhow::anyhow!("PLE prefetch thread panicked"))??,
                    )
                } else {
                    None
                };
                if let Some(host_ple) = host_ple_opt {
                    let ple_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(
                            host_ple.as_ptr() as *const u8,
                            host_ple.len() * 4,
                        )
                    };
                    self.scratch
                        .ple_emb
                        .copy_from_host_async(ple_bytes, &self.stream)?;
                    true
                } else {
                    false
                }
            };
            if run_ple {
                // key = key_proj(ple_emb), value = value_proj(ple_emb)
                let ple_key_route = super::verify_dispatch::bf16_gemm32_route(
                    cfg!(target_os = "linux"),
                    ctx.fast.decode64 || super::verify_fast::bf16_gemm32_enabled(),
                    ctx.fast.decode64,
                    rows,
                    hc_dim as usize,
                    h_dim as usize,
                );
                super::verify_dispatch::launch_bf16_gemm(
                    ple_key_route,
                    ple_w.key_proj.as_ptr() as *const u16,
                    self.scratch.ple_emb.as_ptr() as *const f32,
                    self.scratch.ple_key.as_mut_ptr() as *mut f32,
                    rows_i,
                    hc_dim,
                    h_dim,
                    st,
                )?;
                let ple_val_route = super::verify_dispatch::bf16_gemm32_route(
                    cfg!(target_os = "linux"),
                    ctx.fast.decode64 || super::verify_fast::bf16_gemm32_enabled(),
                    ctx.fast.decode64,
                    rows,
                    h_dim as usize,
                    h_dim as usize,
                );
                super::verify_dispatch::launch_bf16_gemm(
                    ple_val_route,
                    ple_w.value_proj.as_ptr() as *const u16,
                    self.scratch.ple_emb.as_ptr() as *const f32,
                    self.scratch.ple_val.as_mut_ptr() as *mut f32,
                    rows_i,
                    h_dim,
                    h_dim,
                    st,
                )?;
                // norm_key(key) -> hc_up, norm_query(H) -> h_norm
                check(unsafe {
                    ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
                        self.scratch.ple_key.as_ptr() as *const f32,
                        ple_w.norm_key.as_ptr() as *const f32,
                        self.scratch.hc_up.as_mut_ptr() as *mut f32,
                        rows_i,
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
                        self.scratch.h_cur.as_ptr() as *const f32,
                        ple_w.norm_query.as_ptr() as *const f32,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        rows_i,
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_ple_gate_f32(
                        self.scratch.hc_up.as_ptr() as *const f32,
                        self.scratch.h_norm.as_ptr() as *const f32,
                        self.scratch.ple_val.as_ptr() as *const f32,
                        self.scratch.ple_gated.as_mut_ptr() as *mut f32,
                        rows_i,
                        h_dim,
                        hc_c,
                        st,
                    )
                })?;
                // Pitfall #3: conv1d consumes grouped_norm(gated, ple_norm_conv), NOT raw gated!
                check(unsafe {
                    ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
                        self.scratch.ple_gated.as_ptr() as *const f32,
                        ple_w.norm_conv.as_ptr() as *const f32,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        rows_i,
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
                match target {
                    Qwen4SlotTarget::Single(slot) => {
                        if capture_spec_snaps && rows > 1 && self.spec_snap.is_some() {
                            let ple_snaps_ptr = self
                                .spec_snap
                                .as_mut()
                                .ok_or_else(|| {
                                    anyhow::anyhow!("Qwen4 PLE snap: spec_snap scratch is missing")
                                })?
                                .ple_conv_snaps
                                .as_mut_ptr()
                                as *mut f32;
                            check(unsafe {
                                ffi::barbatos_qwen4_ple_dilated_conv_add_snap_f32(
                                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                    self.scratch.ple_gated.as_ptr() as *const f32,
                                    self.scratch.h_norm.as_ptr() as *const f32,
                                    ple_w.conv1d.as_ptr() as *const u16,
                                    slot.ple_conv_hist.as_mut_ptr() as *mut f32,
                                    ple_snaps_ptr,
                                    rows_i,
                                    hc_dim,
                                    st,
                                )
                            })?;
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
                                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                    self.scratch.ple_gated.as_ptr() as *const f32,
                                    self.scratch.h_norm.as_ptr() as *const f32,
                                    ple_w.conv1d.as_ptr() as *const u16,
                                    slot.ple_conv_hist.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    hc_dim,
                                    st,
                                )
                            })?;
                        }
                    }
                    Qwen4SlotTarget::SingleTree { slot, tree_nodes } => {
                        #[cfg(target_os = "linux")]
                        {
                            let ts = self.tree_spec.as_mut().ok_or_else(|| {
                                anyhow::anyhow!("Qwen4 PLE tree: tree_spec scratch is missing")
                            })?;
                            check(unsafe {
                                ffi::barbatos_qwen4_ple_dilated_conv_add_tree_f32(
                                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                    self.scratch.ple_gated.as_ptr() as *const f32,
                                    self.scratch.h_norm.as_ptr() as *const f32,
                                    ple_w.conv1d.as_ptr() as *const u16,
                                    slot.ple_conv_hist.as_ptr() as *const f32,
                                    ts.ple_conv_snaps.as_mut_ptr() as *mut f32,
                                    ts.tree_meta_dev.as_ptr()
                                        as *const ffi::BarbatosQwen4TreeMeta,
                                    *tree_nodes as i32,
                                    hc_dim,
                                    st,
                                )
                            })?;
                        }
                        #[cfg(not(target_os = "linux"))]
                        {
                            let _ = (slot, tree_nodes);
                            bail!("SingleTree is Linux CUDA only");
                        }
                    }
                    Qwen4SlotTarget::Batch(slots) => {
                        check(unsafe {
                            ffi::barbatos_qwen4_ple_dilated_conv_add_batch_f32(
                                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                self.scratch.ple_gated.as_ptr() as *const f32,
                                self.scratch.h_norm.as_ptr() as *const f32,
                                ple_w.conv1d.as_ptr() as *const u16,
                                self.scratch.batch_ple_ptrs.as_ptr() as *const u64,
                                slots.len() as i32,
                                hc_dim,
                                st,
                            )
                        })?;
                    }
                    Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                        let k = *k_steps;
                        let bsnap = self
                            .batch_spec
                            .as_mut()
                            .expect("batch_spec allocated for BatchSpec");
                        let ple_snaps_base = bsnap.ple_conv_snaps.as_mut_ptr() as *mut f32;
                        let ple_max_snaps = bsnap.ple_max_snaps as i32;
                        check(unsafe {
                            ffi::barbatos_qwen4_ple_dilated_conv_add_batch_snap_f32(
                                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                self.scratch.ple_gated.as_ptr() as *const f32,
                                self.scratch.h_norm.as_ptr() as *const f32,
                                ple_w.conv1d.as_ptr() as *const u16,
                                self.scratch.batch_ple_ptrs.as_ptr() as *const u64,
                                ple_snaps_base,
                                slots.len() as i32,
                                k as i32,
                                ple_max_snaps,
                                hc_dim,
                                st,
                            )
                        })?;
                    }
                    Qwen4SlotTarget::PackedSpec {
                        slots,
                        total_rows,
                        total_snaps,
                    } => {
                        #[cfg(target_os = "linux")]
                        {
                            let ple_snaps_base = if *total_snaps == 0 {
                                std::ptr::null_mut()
                            } else {
                                self.batch_spec
                                    .as_mut()
                                    .ok_or_else(|| {
                                        anyhow::anyhow!("batch_spec not allocated for PackedSpec")
                                    })?
                                    .ple_conv_snaps
                                    .as_mut_ptr() as *mut f32
                            };
                            check(unsafe {
                                ffi::barbatos_qwen4_ple_dilated_conv_add_packed_snap_f32(
                                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                    self.scratch.ple_gated.as_ptr() as *const f32,
                                    self.scratch.h_norm.as_ptr() as *const f32,
                                    ple_w.conv1d.as_ptr() as *const u16,
                                    self.scratch.batch_ple_ptrs.as_ptr() as *const u64,
                                    ple_snaps_base,
                                    self.scratch.packed_lanes_dev.as_ptr()
                                        as *const ffi::BarbatosPackedLaneDesc,
                                    slots.len() as i32,
                                    *total_rows as i32,
                                    super::packed_verify::layout::MAX_DRAFTS as i32,
                                    hc_dim,
                                    st,
                                )
                            })?;
                        }
                        #[cfg(not(target_os = "linux"))]
                        {
                            let _ = (slots, total_rows, total_snaps);
                            bail!("PackedSpec is Linux CUDA only");
                        }
                    }
                    Qwen4SlotTarget::Mixed {
                        prefill,
                        prefill_rows,
                        decode_slots,
                    } => {
                        let p = *prefill_rows;
                        let off = p * (hc_dim as usize);
                        #[cfg(target_os = "linux")]
                        if ctx.use_dpos {
                            check(unsafe {
                                ffi::barbatos_qwen4_ple_dilated_conv_add_indirect_f32(
                                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                    self.scratch.ple_gated.as_ptr() as *const f32,
                                    self.scratch.h_norm.as_ptr() as *const f32,
                                    ple_w.conv1d.as_ptr() as *const u16,
                                    self.scratch.prefill_ple_ptr.as_ptr() as *const u64,
                                    p as i32,
                                    hc_dim,
                                    st,
                                )
                            })?;
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
                                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                    self.scratch.ple_gated.as_ptr() as *const f32,
                                    self.scratch.h_norm.as_ptr() as *const f32,
                                    ple_w.conv1d.as_ptr() as *const u16,
                                    prefill.ple_conv_hist.as_mut_ptr() as *mut f32,
                                    p as i32,
                                    hc_dim,
                                    st,
                                )
                            })?;
                        }
                        #[cfg(not(target_os = "linux"))]
                        check(unsafe {
                            ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
                                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                self.scratch.ple_gated.as_ptr() as *const f32,
                                self.scratch.h_norm.as_ptr() as *const f32,
                                ple_w.conv1d.as_ptr() as *const u16,
                                prefill.ple_conv_hist.as_mut_ptr() as *mut f32,
                                p as i32,
                                hc_dim,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_qwen4_ple_dilated_conv_add_batch_f32(
                                (self.scratch.h_cur.as_mut_ptr() as *mut f32).add(off),
                                (self.scratch.ple_gated.as_ptr() as *const f32).add(off),
                                (self.scratch.h_norm.as_ptr() as *const f32).add(off),
                                ple_w.conv1d.as_ptr() as *const u16,
                                self.scratch.batch_ple_ptrs.as_ptr() as *const u64,
                                decode_slots.len() as i32,
                                hc_dim,
                                st,
                            )
                        })?;
                    }
                    Qwen4SlotTarget::MixedSpec {
                        prefill,
                        prefill_rows,
                        decode_slots,
                        k_steps,
                    } => {
                        let p = *prefill_rows;
                        let k = *k_steps;
                        let off = p * (hc_dim as usize);
                        check(unsafe {
                            ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
                                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                self.scratch.ple_gated.as_ptr() as *const f32,
                                self.scratch.h_norm.as_ptr() as *const f32,
                                ple_w.conv1d.as_ptr() as *const u16,
                                prefill.ple_conv_hist.as_mut_ptr() as *mut f32,
                                p as i32,
                                hc_dim,
                                st,
                            )
                        })?;
                        let bsnap = self
                            .batch_spec
                            .as_mut()
                            .ok_or_else(|| anyhow::anyhow!("batch_spec not allocated for MixedSpec"))?;
                        let ple_snaps_base = bsnap.ple_conv_snaps.as_mut_ptr() as *mut f32;
                        let ple_max_snaps = bsnap.ple_max_snaps as i32;
                        check(unsafe {
                            ffi::barbatos_qwen4_ple_dilated_conv_add_batch_snap_f32(
                                (self.scratch.h_cur.as_mut_ptr() as *mut f32).add(off),
                                (self.scratch.ple_gated.as_ptr() as *const f32).add(off),
                                (self.scratch.h_norm.as_ptr() as *const f32).add(off),
                                ple_w.conv1d.as_ptr() as *const u16,
                                self.scratch.batch_ple_ptrs.as_ptr() as *const u64,
                                ple_snaps_base,
                                decode_slots.len() as i32,
                                k as i32,
                                ple_max_snaps,
                                hc_dim,
                                st,
                            )
                        })?;
                    }
                }
            }
            prof.lap(ProfBucket::Ple, &self.stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_attn_hc_pre(
        &mut self,
        l: usize,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        next_hc_normed: &mut bool,
        next_attn_tap_slot: Option<usize>,
        prof: &mut ForwardProf,
    ) -> Result<bool> {
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let hc_dim = ctx.hc_dim;
        let st = self.stream.raw();
        let attn_q8_ready = rows >= 1
            && (rows <= QWEN4_MAX_BATCH_DECODE || ctx.fast.hc || ctx.fast.decode64)
            && hc_c == 4
            && (h_dim & 31) == 0
            && g.hc_lowrank == 256
            && self.weights.layers[l].hc_attn.down_q8_soa.is_some()
            && self.weights.layers[l].hc_attn.up_q8_soa.is_some();
        if attn_q8_ready {
            let hc = &self.weights.layers[l].hc_attn;
            let lr = g.hc_lowrank as i32;
            let inj_ptr = hc
                .inject
                .as_ref()
                .map(|b| b.as_ptr() as *const u16)
                .unwrap_or(std::ptr::null());
            let mixed_dst = if next_attn_tap_slot.is_some() {
                self.scratch.branch_in.as_mut_ptr() as *mut f32
            } else {
                std::ptr::null_mut()
            };
            if rows == 1 {
                if *next_hc_normed {
                    *next_hc_normed = false;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32(
                            self.scratch.h_cur.as_ptr() as *const f32,
                            hc.norm.as_ptr() as *const f32,
                            self.scratch.h_norm.as_mut_ptr() as *mut f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
                check(unsafe {
                    ffi::barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
                        hc.down_q8_soa.as_ref().unwrap().as_ptr(),
                        inj_ptr,
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.h_norm.as_ptr() as *const f32,
                        self.scratch.hc_z.as_mut_ptr() as *mut f32,
                        self.scratch.hc_inj.as_mut_ptr() as *mut f32,
                        lr,
                        hc_dim,
                        hc_c,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_q8_1row_f32(
                        hc.up_q8_soa.as_ref().unwrap().as_ptr(),
                        self.scratch.hc_z.as_ptr() as *const f32,
                        self.scratch.h_norm.as_ptr() as *const f32,
                        mixed_dst,
                        self.scratch.q8_act.as_mut_ptr(),
                        h_dim,
                        lr,
                        st,
                    )
                })?;
            } else {
                if *next_hc_normed {
                    *next_hc_normed = false;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
                            self.scratch.h_cur.as_ptr() as *const f32,
                            hc.norm.as_ptr() as *const f32,
                            self.scratch.h_norm.as_mut_ptr() as *mut f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            rows_i,
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
                super::verify_dispatch::project_multi_hc(
                    ctx.fast,
                    &mut self.scratch,
                    &self.stream,
                    hc,
                    ctx.rows,
                    ctx.rows_i,
                    ctx.h_dim,
                    ctx.hc_c,
                    ctx.hc_dim,
                    true,
                    next_attn_tap_slot.is_some(),
                )?;
            }
        } else {
            let pre_normed = *next_hc_normed;
            *next_hc_normed = false;
            Self::run_hc_pre(
                g,
                &mut self.scratch,
                &self.stream,
                &self.weights.layers[l].hc_attn,
                rows_i,
                true,
                pre_normed,
            )?;
        }
        if let Some(ti) = next_attn_tap_slot {
            if let Some(ref mut df2) = self.dflash2 {
                let tap_row_off = ctx.mixed_prefill_rows;
                let tap_rows = rows - tap_row_off;
                let dst = df2.tap_slot_ptr(ti) as *mut std::ffi::c_void;
                let src = unsafe {
                    (self.scratch.branch_in.as_ptr() as *const f32).add(tap_row_off * QDF2_WIDTH)
                        as *const std::ffi::c_void
                };
                let bytes = tap_rows * QDF2_WIDTH * 4;
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(dst, src, bytes, st)
                })?;
            }
        }
        prof.lap(ProfBucket::Hc, &self.stream)?;
        Ok(attn_q8_ready)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gdn_layer(
        &mut self,
        l: usize,
        lin_idx: usize,
        target: &mut Qwen4SlotTarget<'_, '_>,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        attn_q8_ready: bool,
        prof: &mut ForwardProf,
    ) -> Result<()> {
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let n_lin_visits = ctx.n_lin_visits;
        let capture_spec_snaps = ctx.capture_spec_snaps;
        let st = self.stream.raw();
        let gdn_fp16 = super::qwen4_gdn_state_fp16();
        let lw = &self.weights.layers[l];
        let Qwen4MixerWeights::Gdn(ref gdn) = lw.mixer else {
            unreachable!("run_gdn_layer called on non-GDN layer {l}");
        };
        let conv_dim = (g.ssm_key_heads * 2 + g.ssm_val_heads) * g.ssm_head_dim;
        let v_dim = g.ssm_val_heads * g.ssm_head_dim;
        if !attn_q8_ready {
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    self.scratch.branch_in.as_ptr() as *const f32,
                    self.scratch.q8_act.as_mut_ptr(),
                    rows_i,
                    h_dim,
                    st,
                )
            })?;
        }
        let gemm_tiles = (conv_dim as i32 + 15) / 16
            + (v_dim as i32 + 15) / 16
            + ((g.ssm_val_heads as i32) + 15) / 16 * 2;
        let route = super::verify_dispatch::gemm_q6_route(
            cfg!(target_os = "linux"),
            ctx.fast.gemm,
            ctx.fast.decode64,
            rows,
            h_dim as usize,
            gemm_tiles,
        );
        super::verify_dispatch::launch_gemm_q6(
            route,
            gdn.attn_qkv.as_ptr(),
            self.scratch.qkv_buf.as_mut_ptr() as *mut f32,
            conv_dim as i32,
            gdn.attn_gate.as_ptr(),
            self.scratch.z_gate.as_mut_ptr() as *mut f32,
            v_dim as i32,
            gdn.ssm_alpha.as_ptr(),
            self.scratch.gdn_alpha.as_mut_ptr() as *mut f32,
            g.ssm_val_heads as i32,
            gdn.ssm_beta.as_ptr(),
            self.scratch.gdn_beta.as_mut_ptr() as *mut f32,
            g.ssm_val_heads as i32,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            self.scratch.q8_act.as_ptr(),
            rows_i,
            h_dim,
            st,
        )?;
        prof.lap(ProfBucket::GdnProj, &self.stream)?;
        let mut gdn_q8_fused = false;
        match target {
            Qwen4SlotTarget::SingleTree { slot, tree_nodes } => {
                #[cfg(target_os = "linux")]
                {
                    let ts = self.tree_spec.as_mut().ok_or_else(|| {
                        anyhow::anyhow!("Qwen4 GDN tree: tree_spec scratch is missing")
                    })?;
                    let conv_snap_ptr = unsafe {
                        (ts.gdn_conv_snaps_all.as_mut_ptr() as *mut f32)
                            .add(lin_idx * ts.max_tree_nodes * ts.conv_step_elems)
                    };
                    let gdn_log_ptr = unsafe {
                        (ts.gdn_log_all.as_mut_ptr() as *mut f32)
                            .add(lin_idx * ts.max_tree_nodes * ts.log_row_elems)
                    };
                    let meta_ptr = ts.tree_meta_dev.as_ptr() as *const ffi::BarbatosQwen4TreeMeta;
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_tree_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            slot.gdn_conv[lin_idx].as_ptr() as *const f32,
                            meta_ptr,
                            conv_snap_ptr,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            *tree_nodes as i32,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_recurrence_tree_log_fp16state_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                slot.gdn_ssm_visit_ptr(lin_idx) as *const f32,
                                meta_ptr,
                                gdn_log_ptr,
                                std::ptr::null_mut(),
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                *tree_nodes as i32,
                                super::QWEN4_TREE_SPEC_MAX_BRANCHES as i32,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_recurrence_tree_log_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                slot.gdn_ssm_visit_ptr(lin_idx) as *const f32,
                                meta_ptr,
                                gdn_log_ptr,
                                std::ptr::null_mut(),
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                *tree_nodes as i32,
                                super::QWEN4_TREE_SPEC_MAX_BRANCHES as i32,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                    gdn_q8_fused = true;
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = (slot, tree_nodes);
                    bail!("SingleTree is Linux CUDA only");
                }
            }
            Qwen4SlotTarget::Single(slot) => {
                if capture_spec_snaps && rows > 1 && self.spec_snap.is_some() {
                    let snap = self.spec_snap.as_mut().ok_or_else(|| {
                        anyhow::anyhow!("Qwen4 GDN snap: spec_snap scratch is missing")
                    })?;
                    let conv_snap_ptr = unsafe {
                        (snap.gdn_conv_snaps_all.as_mut_ptr() as *mut f32)
                            .add(lin_idx * QDF2_MAX_DRAFTS * snap.conv_step_elems)
                    };
                    let gdn_log_ptr = unsafe {
                        (snap.gdn_log_all.as_mut_ptr() as *mut f32)
                            .add(lin_idx * QDF2_BLOCK * snap.log_row_elems)
                    };
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_snap_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            slot.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                            conv_snap_ptr,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            rows_i,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    if g.ssm_head_dim == 128 && rows <= 8 {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_ptr(lin_idx) as *const f32,
                                    gdn_log_ptr,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_ptr(lin_idx) as *const f32,
                                    gdn_log_ptr,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                        gdn_q8_fused = true;
                    } else {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_log_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_ptr(lin_idx) as *const f32,
                                    gdn_log_ptr,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_log_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_ptr(lin_idx) as *const f32,
                                    gdn_log_ptr,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                    }
                } else if rows == 1
                    && g.ssm_head_dim == 128
                    && g.ssm_key_heads > 0
                    && g.ssm_val_heads % g.ssm_key_heads == 0
                    && qwen4_gdn_fuse_conv_enabled()
                {
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_fp16state_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                gdn.ssm_conv1d.as_ptr() as *const f32,
                                slot.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                gdn.ssm_conv1d.as_ptr() as *const f32,
                                slot.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                    gdn_q8_fused = true;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            slot.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            rows_i,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    if g.ssm_head_dim == 128 && rows <= 8 {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                        gdn_q8_fused = true;
                    } else if g.ssm_head_dim == 128 {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_prefill_norm_gate_q8_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_prefill_norm_gate_q8_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                        gdn_q8_fused = true;
                    } else {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                    }
                }
            }
            Qwen4SlotTarget::Batch(slots) => {
                let b_len = slots.len();
                let conv_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                        .add(lin_idx * b_len)
                };
                let ssm_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                        .add((n_lin_visits + lin_idx) * b_len)
                };
                if g.ssm_head_dim == 128
                    && g.ssm_key_heads > 0
                    && g.ssm_val_heads % g.ssm_key_heads == 0
                    && b_len * g.ssm_key_heads <= 2048
                    && qwen4_gdn_fuse_conv_enabled()
                {
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_fp16state_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                gdn.ssm_conv1d.as_ptr() as *const f32,
                                conv_ptrs,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                ssm_ptrs,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                rows_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                gdn.ssm_conv1d.as_ptr() as *const f32,
                                conv_ptrs,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                ssm_ptrs,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                rows_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                    gdn_q8_fused = true;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_batch_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            conv_ptrs,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            rows_i,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    if g.ssm_head_dim == 128 {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                        gdn_q8_fused = true;
                    } else {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_batch_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_batch_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                    }
                }
            }
            Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                let b_len = slots.len();
                let k = *k_steps;
                let conv_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                        .add(lin_idx * b_len)
                };
                let ssm_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                        .add((n_lin_visits + lin_idx) * b_len)
                };
                let bsnap = self
                    .batch_spec
                    .as_mut()
                    .expect("batch_spec allocated for BatchSpec");
                let conv_snap_visit = unsafe {
                    (bsnap.gdn_conv_snaps_all.as_mut_ptr() as *mut f32)
                        .add(lin_idx * b_len * (k - 1) * bsnap.conv_step_elems)
                };
                let gdn_log_visit = unsafe {
                    (bsnap.gdn_log_all.as_mut_ptr() as *mut f32)
                        .add(lin_idx * b_len * k * bsnap.log_row_elems)
                };
                if g.ssm_head_dim == 128
                    && k <= 8
                    && g.ssm_key_heads > 0
                    && g.ssm_val_heads % g.ssm_key_heads == 0
                    && b_len * g.ssm_key_heads <= 2048
                    && qwen4_gdn_fuse_conv_enabled()
                {
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_conv_recurrence_batch_log_norm_gate_q8_fp16state_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                gdn.ssm_conv1d.as_ptr() as *const f32,
                                conv_ptrs,
                                conv_snap_visit,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                ssm_ptrs,
                                gdn_log_visit,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                b_len as i32,
                                k as i32,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_conv_recurrence_batch_log_norm_gate_q8_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                gdn.ssm_conv1d.as_ptr() as *const f32,
                                conv_ptrs,
                                conv_snap_visit,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                ssm_ptrs,
                                gdn_log_visit,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                b_len as i32,
                                k as i32,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                    gdn_q8_fused = true;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            conv_ptrs,
                            conv_snap_visit,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            b_len as i32,
                            k as i32,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    if g.ssm_head_dim == 128 && k <= 8 {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    gdn_log_visit,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    b_len as i32,
                                    k as i32,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    gdn_log_visit,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    b_len as i32,
                                    k as i32,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                        gdn_q8_fused = true;
                    } else {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_batch_log_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    gdn_log_visit,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    b_len as i32,
                                    k as i32,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_batch_log_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    gdn_log_visit,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    b_len as i32,
                                    k as i32,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                    }
                }
            }
            Qwen4SlotTarget::PackedSpec {
                slots,
                total_rows,
                total_snaps,
            } => {
                #[cfg(target_os = "linux")]
                {
                    let b_len = slots.len();
                    let conv_ptrs = unsafe {
                        (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                            .add(lin_idx * b_len)
                    };
                    let ssm_ptrs = unsafe {
                        (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                            .add((n_lin_visits + lin_idx) * b_len)
                    };
                    let bsnap = self
                        .batch_spec
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("batch_spec not allocated for PackedSpec"))?;
                    let conv_snap_visit = if *total_snaps == 0 {
                        std::ptr::null_mut()
                    } else {
                        unsafe {
                            (bsnap.gdn_conv_snaps_all.as_mut_ptr() as *mut f32)
                                .add(lin_idx * (*total_snaps) * bsnap.conv_step_elems)
                        }
                    };
                    let gdn_log_visit = unsafe {
                        (bsnap.gdn_log_all.as_mut_ptr() as *mut f32)
                            .add(lin_idx * (*total_rows) * bsnap.log_row_elems)
                    };
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_packed_snap_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            conv_ptrs,
                            conv_snap_visit,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            self.scratch.packed_lanes_dev.as_ptr()
                                as *const ffi::BarbatosPackedLaneDesc,
                            b_len as i32,
                            *total_rows as i32,
                            *total_snaps as i32,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_packed_log_f32(
                            self.scratch.qkv_silu.as_ptr() as *const f32,
                            self.scratch.gdn_alpha.as_ptr() as *const f32,
                            self.scratch.gdn_beta.as_ptr() as *const f32,
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            ssm_ptrs,
                            gdn_log_visit,
                            self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                            self.scratch.packed_lanes_dev.as_ptr()
                                as *const ffi::BarbatosPackedLaneDesc,
                            b_len as i32,
                            *total_rows as i32,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
                            st,
                        )
                    })?;
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = (slots, total_rows, total_snaps);
                    bail!("PackedSpec is Linux CUDA only");
                }
            }
            Qwen4SlotTarget::Mixed {
                prefill,
                prefill_rows,
                decode_slots,
            } => {
                let p = *prefill_rows;
                let p_i = p as i32;
                let b_len = decode_slots.len();
                let b_i = b_len as i32;
                // 1) Prefill slice [0..p] on `prefill` slot
                #[cfg(target_os = "linux")]
                if ctx.use_dpos {
                    let pf_conv_ptr = unsafe {
                        (self.scratch.prefill_gdn_ptrs.as_ptr() as *const u64).add(lin_idx)
                    };
                    let pf_ssm_ptr = unsafe {
                        (self.scratch.prefill_gdn_ptrs.as_ptr() as *const u64)
                            .add(n_lin_visits + lin_idx)
                    };
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_indirect_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            pf_conv_ptr,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            p_i,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_recurrence_fp16state_indirect_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                pf_ssm_ptr,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                p_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_recurrence_indirect_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                pf_ssm_ptr,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                p_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            prefill.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            p_i,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_recurrence_fp16state_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                prefill.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                p_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_recurrence_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                prefill.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                p_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                }
                #[cfg(not(target_os = "linux"))]
                {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            prefill.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            p_i,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_recurrence_fp16state_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                prefill.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                p_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_recurrence_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                prefill.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                p_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                }
                // 2) Decode slice [p..p+b_len] on `decode_slots`
                let conv_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64).add(lin_idx * b_len)
                };
                let ssm_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                        .add((n_lin_visits + lin_idx) * b_len)
                };
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_conv1d_silu_batch_f32(
                        (self.scratch.qkv_buf.as_ptr() as *const f32).add(p * conv_dim),
                        gdn.ssm_conv1d.as_ptr() as *const f32,
                        conv_ptrs,
                        (self.scratch.qkv_silu.as_mut_ptr() as *mut f32).add(p * conv_dim),
                        b_i,
                        conv_dim as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    if gdn_fp16 {
                        ffi::barbatos_qwen4_gdn_recurrence_batch_fp16state_f32(
                            (self.scratch.qkv_silu.as_ptr() as *const f32).add(p * conv_dim),
                            (self.scratch.gdn_alpha.as_ptr() as *const f32).add(p * g.ssm_val_heads),
                            (self.scratch.gdn_beta.as_ptr() as *const f32).add(p * g.ssm_val_heads),
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            ssm_ptrs,
                            (self.scratch.gdn_out.as_mut_ptr() as *mut f32).add(p * v_dim),
                            b_i,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
                            st,
                        )
                    } else {
                        ffi::barbatos_qwen4_gdn_recurrence_batch_f32(
                            (self.scratch.qkv_silu.as_ptr() as *const f32).add(p * conv_dim),
                            (self.scratch.gdn_alpha.as_ptr() as *const f32).add(p * g.ssm_val_heads),
                            (self.scratch.gdn_beta.as_ptr() as *const f32).add(p * g.ssm_val_heads),
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            ssm_ptrs,
                            (self.scratch.gdn_out.as_mut_ptr() as *mut f32).add(p * v_dim),
                            b_i,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
                            st,
                        )
                    }
                })?;
            }
            Qwen4SlotTarget::MixedSpec {
                prefill,
                prefill_rows,
                decode_slots,
                k_steps,
            } => {
                let p = *prefill_rows;
                let p_i = p as i32;
                let b_len = decode_slots.len();
                let k = *k_steps;
                // 1) Prefill slice [0..p] on `prefill` slot
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                        self.scratch.qkv_buf.as_ptr() as *const f32,
                        gdn.ssm_conv1d.as_ptr() as *const f32,
                        prefill.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                        p_i,
                        conv_dim as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    if gdn_fp16 {
                        ffi::barbatos_qwen4_gdn_recurrence_fp16state_f32(
                            self.scratch.qkv_silu.as_ptr() as *const f32,
                            self.scratch.gdn_alpha.as_ptr() as *const f32,
                            self.scratch.gdn_beta.as_ptr() as *const f32,
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            prefill.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                            self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                            p_i,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
                            st,
                        )
                    } else {
                        ffi::barbatos_qwen4_gdn_recurrence_f32(
                            self.scratch.qkv_silu.as_ptr() as *const f32,
                            self.scratch.gdn_alpha.as_ptr() as *const f32,
                            self.scratch.gdn_beta.as_ptr() as *const f32,
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            prefill.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                            self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                            p_i,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
                            st,
                        )
                    }
                })?;
                // 2) Batched speculative verify slice [p..p + b_len * k] on `decode_slots`
                let conv_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64).add(lin_idx * b_len)
                };
                let ssm_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                        .add((n_lin_visits + lin_idx) * b_len)
                };
                let bsnap = self
                    .batch_spec
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("batch_spec not allocated for MixedSpec"))?;
                let conv_snap_visit = unsafe {
                    (bsnap.gdn_conv_snaps_all.as_mut_ptr() as *mut f32)
                        .add(lin_idx * b_len * (k - 1) * bsnap.conv_step_elems)
                };
                let gdn_log_visit = unsafe {
                    (bsnap.gdn_log_all.as_mut_ptr() as *mut f32)
                        .add(lin_idx * b_len * k * bsnap.log_row_elems)
                };
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
                        (self.scratch.qkv_buf.as_ptr() as *const f32).add(p * conv_dim),
                        gdn.ssm_conv1d.as_ptr() as *const f32,
                        conv_ptrs,
                        conv_snap_visit,
                        (self.scratch.qkv_silu.as_mut_ptr() as *mut f32).add(p * conv_dim),
                        b_len as i32,
                        k as i32,
                        conv_dim as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    if gdn_fp16 {
                        ffi::barbatos_qwen4_gdn_recurrence_batch_log_fp16state_f32(
                            (self.scratch.qkv_silu.as_ptr() as *const f32).add(p * conv_dim),
                            (self.scratch.gdn_alpha.as_ptr() as *const f32)
                                .add(p * g.ssm_val_heads),
                            (self.scratch.gdn_beta.as_ptr() as *const f32)
                                .add(p * g.ssm_val_heads),
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            ssm_ptrs,
                            gdn_log_visit,
                            (self.scratch.gdn_out.as_mut_ptr() as *mut f32).add(p * v_dim),
                            b_len as i32,
                            k as i32,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
                            st,
                        )
                    } else {
                        ffi::barbatos_qwen4_gdn_recurrence_batch_log_f32(
                            (self.scratch.qkv_silu.as_ptr() as *const f32).add(p * conv_dim),
                            (self.scratch.gdn_alpha.as_ptr() as *const f32)
                                .add(p * g.ssm_val_heads),
                            (self.scratch.gdn_beta.as_ptr() as *const f32)
                                .add(p * g.ssm_val_heads),
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            ssm_ptrs,
                            gdn_log_visit,
                            (self.scratch.gdn_out.as_mut_ptr() as *mut f32).add(p * v_dim),
                            b_len as i32,
                            k as i32,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
                            st,
                        )
                    }
                })?;
            }
        }
        if gdn_q8_fused {
            prof.lap(ProfBucket::GdnRec, &self.stream)?;
        } else if g.ssm_head_dim == 128 {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
                    self.scratch.gdn_out.as_ptr() as *const f32,
                    self.scratch.z_gate.as_ptr() as *const f32,
                    gdn.ssm_norm.as_ptr() as *const f32,
                    self.scratch.q8_act.as_mut_ptr(),
                    (rows * g.ssm_val_heads) as i32,
                    g.rms_eps,
                    st,
                )
            })?;
            prof.lap(ProfBucket::GdnRec, &self.stream)?;
        } else {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_norm_gate_f32(
                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                    self.scratch.z_gate.as_ptr() as *const f32,
                    gdn.ssm_norm.as_ptr() as *const f32,
                    rows_i,
                    g.ssm_val_heads as i32,
                    g.ssm_head_dim as i32,
                    g.rms_eps,
                    st,
                )
            })?;
            prof.lap(ProfBucket::GdnRec, &self.stream)?;
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    self.scratch.gdn_out.as_ptr() as *const f32,
                    self.scratch.q8_act.as_mut_ptr(),
                    rows_i,
                    v_dim as i32,
                    st,
                )
            })?;
        }
        if let Some(ref ssm_out_nvfp4) = gdn.ssm_out_nvfp4 {
            nvfp4_dense_dispatch_q8_1(
                ssm_out_nvfp4,
                self.scratch.q8_act.as_ptr(),
                self.scratch.branch_out.as_mut_ptr() as *mut f32,
                rows_i,
                self.scratch.moe_scratch_aux.as_mut_ptr(),
                self.scratch.moe_scratch_aux.bytes(),
                st,
            )?;
        } else {
            let ssm_out_q8 = gdn
                .ssm_out
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 GDN ssm_out weight missing"))?;
            let outproj_route = super::verify_dispatch::q8_outproj32_route(
                cfg!(target_os = "linux"),
                ctx.fast.decode64 || super::verify_fast::bf16_gemm32_enabled(),
                ctx.fast.decode64,
                rows,
                h_dim as usize,
                v_dim as usize,
            );
            super::verify_dispatch::launch_q8_outproj32(
                outproj_route,
                ssm_out_q8.as_ptr(),
                self.scratch.q8_act.as_ptr(),
                self.scratch.branch_out.as_mut_ptr() as *mut f32,
                rows_i,
                h_dim,
                v_dim as i32,
                st,
            )?;
        }
        prof.lap(ProfBucket::GdnProj, &self.stream)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_qsa_layer(
        &mut self,
        l: usize,
        full_idx: usize,
        target: &mut Qwen4SlotTarget<'_, '_>,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        attn_q8_ready: bool,
        prof: &mut ForwardProf,
    ) -> Result<()> {
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let pos_start = ctx.pos_start;
        let use_dpos = ctx.use_dpos;
        let st = self.stream.raw();
        let lw = &self.weights.layers[l];
        let Qwen4MixerWeights::Qsa(ref qsa) = lw.mixer else {
            unreachable!("run_qsa_layer called on non-QSA layer {l}");
        };
        let f_idx = full_idx;
        let q_proj_dim = (g.n_head * 2 * g.head_dim) as i32; // 8192
        let kv_dim = (g.n_head_kv * g.head_dim) as i32; // 512
        let q_dim = (g.n_head * g.head_dim) as i32; // 4096
        if !attn_q8_ready {
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    self.scratch.branch_in.as_ptr() as *const f32,
                    self.scratch.q8_act.as_mut_ptr(),
                    rows_i,
                    h_dim,
                    st,
                )
            })?;
        }
        let gemm_tiles = (q_proj_dim + 15) / 16
            + (kv_dim + 15) / 16
            + (kv_dim + 15) / 16
            + ((g.indexer_n_heads * g.indexer_head_dim) as i32 + 15) / 16
            + (g.indexer_head_dim as i32 + 15) / 16;
        let route = super::verify_dispatch::gemm_q6_route(
            cfg!(target_os = "linux"),
            ctx.fast.gemm,
            ctx.fast.decode64,
            rows,
            h_dim as usize,
            gemm_tiles,
        );
        super::verify_dispatch::launch_gemm_q6(
            route,
            qsa.attn_q.as_ptr(),
            self.scratch.qkv_buf.as_mut_ptr() as *mut f32,
            q_proj_dim,
            qsa.attn_k.as_ptr(),
            self.scratch.qsa_k.as_mut_ptr() as *mut f32,
            kv_dim,
            qsa.attn_v.as_ptr(),
            self.scratch.qsa_v.as_mut_ptr() as *mut f32,
            kv_dim,
            qsa.idx_q_proj.as_ptr(),
            self.scratch.idx_q_in.as_mut_ptr() as *mut f32,
            (g.indexer_n_heads * g.indexer_head_dim) as i32,
            qsa.idx_k_proj.as_ptr(),
            self.scratch.idx_k_in.as_mut_ptr() as *mut f32,
            g.indexer_head_dim as i32,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            self.scratch.q8_act.as_ptr(),
            rows_i,
            h_dim,
            st,
        )?;
        prof.lap(ProfBucket::QsaProj, &self.stream)?;
        match target {
            Qwen4SlotTarget::Batch(slots) => {
                let b_len = slots.len();
                let kv4 = slots[0].kv_quant == KvQuant::Nvfp4;
                if slots.iter().any(|s| (s.kv_quant == KvQuant::Nvfp4) != kv4) {
                    bail!("mixed kv_quant formats in one batch target");
                }
                let prep_batch_fn = if kv4 {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_f32
                };
                let attn_batch_fn = if kv4 {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32
                };
                let qsa_slots_visit = unsafe {
                    (self.scratch.batch_qsa_ptrs.as_ptr() as *const QsaBatchSlotGpu)
                        .add(f_idx * b_len)
                        as *const std::ffi::c_void
                };
                check(unsafe {
                    prep_batch_fn(
                        self.scratch.qkv_buf.as_ptr() as *const f32,
                        self.scratch.qsa_k.as_ptr() as *const f32,
                        self.scratch.qsa_v.as_ptr() as *const f32,
                        qsa.attn_q_norm.as_ptr() as *const f32,
                        qsa.attn_k_norm.as_ptr() as *const f32,
                        self.scratch.idx_q_in.as_ptr() as *const f32,
                        self.scratch.idx_k_in.as_ptr() as *const f32,
                        qsa.idx_q_norm.as_ptr() as *const f32,
                        qsa.idx_k_norm.as_ptr() as *const f32,
                        self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                        self.scratch.z_gate.as_mut_ptr() as *mut f32,
                        self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                        qsa_slots_visit,
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        b_len as i32,
                        g.n_head as i32,
                        g.n_head_kv as i32,
                        g.head_dim as i32,
                        g.rope_dim as i32,
                        g.rope_theta,
                        g.rms_eps,
                        st,
                    )
                })?;
                check(unsafe {
                    attn_batch_fn(
                        self.scratch.gdn_out.as_ptr() as *const f32,
                        self.scratch.z_gate.as_ptr() as *const f32,
                        self.scratch.idx_q_out.as_ptr() as *const f32,
                        qsa_slots_visit,
                        self.scratch.q8_act.as_mut_ptr(),
                        self.scratch.qsa_split_buf.as_mut_ptr(),
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        b_len as i32,
                        g.n_head as i32,
                        g.n_head_kv as i32,
                        g.indexer_budget as i32,
                        st,
                    )
                })?;
                prof.lap(ProfBucket::QsaAttn, &self.stream)?;
            }
            Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                let kv4 = slots[0].kv_quant == KvQuant::Nvfp4;
                if slots.iter().any(|s| (s.kv_quant == KvQuant::Nvfp4) != kv4) {
                    bail!("mixed kv_quant formats in one BatchSpec target");
                }
                let k = *k_steps;
                let total_rows = slots.len() * k;
                let prep_batch_multi_fn = if kv4 {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_multi_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_multi_f32
                };
                let attn_batch_multi_fn = if kv4 {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_f32
                };
                let qsa_slots_visit = unsafe {
                    (self.scratch.batch_qsa_ptrs.as_ptr() as *const QsaBatchSlotGpu)
                        .add(f_idx * total_rows)
                        as *const std::ffi::c_void
                };
                check(unsafe {
                    prep_batch_multi_fn(
                        self.scratch.qkv_buf.as_ptr() as *const f32,
                        self.scratch.qsa_k.as_ptr() as *const f32,
                        self.scratch.qsa_v.as_ptr() as *const f32,
                        qsa.attn_q_norm.as_ptr() as *const f32,
                        qsa.attn_k_norm.as_ptr() as *const f32,
                        self.scratch.idx_q_in.as_ptr() as *const f32,
                        self.scratch.idx_k_in.as_ptr() as *const f32,
                        qsa.idx_q_norm.as_ptr() as *const f32,
                        qsa.idx_k_norm.as_ptr() as *const f32,
                        self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                        self.scratch.z_gate.as_mut_ptr() as *mut f32,
                        self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                        qsa_slots_visit,
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        total_rows as i32,
                        k as i32,
                        g.n_head as i32,
                        g.n_head_kv as i32,
                        g.head_dim as i32,
                        g.rope_dim as i32,
                        g.rope_theta,
                        g.rms_eps,
                        st,
                    )
                })?;
                check(unsafe {
                    attn_batch_multi_fn(
                        self.scratch.gdn_out.as_ptr() as *const f32,
                        self.scratch.z_gate.as_ptr() as *const f32,
                        self.scratch.idx_q_out.as_ptr() as *const f32,
                        qsa_slots_visit,
                        self.scratch.q8_act.as_mut_ptr(),
                        self.scratch.qsa_split_buf.as_mut_ptr(),
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        total_rows as i32,
                        k as i32,
                        g.n_head as i32,
                        g.n_head_kv as i32,
                        g.indexer_budget as i32,
                        st,
                    )
                })?;
                prof.lap(ProfBucket::QsaAttn, &self.stream)?;
            }
            Qwen4SlotTarget::PackedSpec {
                slots,
                total_rows,
                ..
            } => {
                #[cfg(target_os = "linux")]
                {
                    let kv4 = slots[0].kv_quant == KvQuant::Nvfp4;
                    if slots.iter().any(|s| (s.kv_quant == KvQuant::Nvfp4) != kv4) {
                        bail!("mixed kv_quant formats in one PackedSpec target");
                    }
                    let tr = *total_rows;
                    let prep_batch_fn = if kv4 {
                        ffi::barbatos_qwen4_qsa_prep_all_packed_nvfp4_f32
                    } else {
                        ffi::barbatos_qwen4_qsa_prep_all_packed_f32
                    };
                    let attn_batch_fn = if kv4 {
                        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32
                    } else {
                        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32
                    };
                    let qsa_slots_visit = unsafe {
                        (self.scratch.batch_qsa_ptrs.as_ptr() as *const QsaBatchSlotGpu)
                            .add(f_idx * tr)
                            as *const std::ffi::c_void
                    };
                    check(unsafe {
                        prep_batch_fn(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            self.scratch.qsa_k.as_ptr() as *const f32,
                            self.scratch.qsa_v.as_ptr() as *const f32,
                            qsa.attn_q_norm.as_ptr() as *const f32,
                            qsa.attn_k_norm.as_ptr() as *const f32,
                            self.scratch.idx_q_in.as_ptr() as *const f32,
                            self.scratch.idx_k_in.as_ptr() as *const f32,
                            qsa.idx_q_norm.as_ptr() as *const f32,
                            qsa.idx_k_norm.as_ptr() as *const f32,
                            self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                            self.scratch.z_gate.as_mut_ptr() as *mut f32,
                            self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                            qsa_slots_visit,
                            self.scratch.d_pos_batch.as_ptr() as *const i32,
                            self.scratch.packed_row_start_len_dev.as_ptr() as *const i32,
                            tr as i32,
                            g.n_head as i32,
                            g.n_head_kv as i32,
                            g.head_dim as i32,
                            g.rope_dim as i32,
                            g.rope_theta,
                            g.rms_eps,
                            st,
                        )
                    })?;
                    check(unsafe {
                        attn_batch_fn(
                            self.scratch.gdn_out.as_ptr() as *const f32,
                            self.scratch.z_gate.as_ptr() as *const f32,
                            self.scratch.idx_q_out.as_ptr() as *const f32,
                            qsa_slots_visit,
                            self.scratch.q8_act.as_mut_ptr(),
                            self.scratch.qsa_split_buf.as_mut_ptr(),
                            self.scratch.d_pos_batch.as_ptr() as *const i32,
                            tr as i32,
                            g.n_head as i32,
                            g.n_head_kv as i32,
                            g.indexer_budget as i32,
                            st,
                        )
                    })?;
                    prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = (slots, total_rows);
                    bail!("PackedSpec is Linux CUDA only");
                }
            }
            Qwen4SlotTarget::SingleTree { slot, tree_nodes } => {
                #[cfg(target_os = "linux")]
                {
                    let ts = self.tree_spec.as_mut().ok_or_else(|| {
                        anyhow::anyhow!("Qwen4 QSA tree: tree_spec scratch is missing")
                    })?;
                    let kv4 = slot.kv_quant == KvQuant::Nvfp4;
                    let dpos_ptr = if use_dpos {
                        self.scratch.d_pos.as_ptr() as *const i32
                    } else {
                        std::ptr::null()
                    };
                    let meta_ptr = ts.tree_meta_dev.as_ptr() as *const ffi::BarbatosQwen4TreeMeta;
                    let idx_k_save_ptr = unsafe {
                        (ts.qsa_idx_k_save_all.as_mut_ptr() as *mut f32)
                            .add(f_idx * ts.max_tree_nodes * 128)
                    };
                    if kv4 {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_prep_tree_nvfp4_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_q_norm.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                self.scratch.idx_q_in.as_ptr() as *const f32,
                                self.scratch.idx_k_in.as_ptr() as *const f32,
                                qsa.idx_q_norm.as_ptr() as *const f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                idx_k_save_ptr,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                meta_ptr,
                                *tree_nodes as i32,
                                pos_start,
                                dpos_ptr,
                                slot.max_ctx as i32,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_attn_gate_tree_nvfp4_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                slot.qsa_k[f_idx].as_ptr() as *const u8,
                                slot.qsa_v[f_idx].as_ptr() as *const u8,
                                slot.qsa_k_scl[f_idx].as_ptr() as *const u8,
                                slot.qsa_v_scl[f_idx].as_ptr() as *const u8,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                std::ptr::null_mut(),
                                self.scratch.q8_act.as_mut_ptr(),
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                meta_ptr,
                                *tree_nodes as i32,
                                pos_start,
                                dpos_ptr,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_prep_tree_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_q_norm.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                self.scratch.idx_q_in.as_ptr() as *const f32,
                                self.scratch.idx_k_in.as_ptr() as *const f32,
                                qsa.idx_q_norm.as_ptr() as *const f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                idx_k_save_ptr,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                meta_ptr,
                                *tree_nodes as i32,
                                pos_start,
                                dpos_ptr,
                                slot.max_ctx as i32,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_attn_gate_tree_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                slot.qsa_k[f_idx].as_ptr() as *const u8,
                                slot.qsa_v[f_idx].as_ptr() as *const u8,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                std::ptr::null_mut(),
                                self.scratch.q8_act.as_mut_ptr(),
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                meta_ptr,
                                *tree_nodes as i32,
                                pos_start,
                                dpos_ptr,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    }
                    prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = (slot, tree_nodes);
                    bail!("SingleTree is Linux CUDA only");
                }
            }
            Qwen4SlotTarget::Single(slot) => {
                let kv4 = slot.kv_quant == KvQuant::Nvfp4;
                let k_scl_ptr = slot
                    .qsa_k_scl
                    .get(f_idx)
                    .map(|b| b.as_ptr() as *const u8)
                    .unwrap_or(std::ptr::null());
                let v_scl_ptr = slot
                    .qsa_v_scl
                    .get(f_idx)
                    .map(|b| b.as_ptr() as *const u8)
                    .unwrap_or(std::ptr::null());
                if rows == 1 && g.head_dim == 256 && g.n_head == 16 && g.n_head_kv == 2 {
                    let dpos_ptr = if use_dpos {
                        self.scratch.d_pos.as_ptr() as *const i32
                    } else {
                        std::ptr::null()
                    };
                    #[cfg(target_os = "linux")]
                    {
                        if kv4 {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_nvfp4_f32(
                                    self.scratch.qkv_buf.as_ptr() as *const f32,
                                    self.scratch.qsa_k.as_ptr() as *const f32,
                                    self.scratch.qsa_v.as_ptr() as *const f32,
                                    qsa.attn_q_norm.as_ptr() as *const f32,
                                    qsa.attn_k_norm.as_ptr() as *const f32,
                                    self.scratch.idx_q_in.as_ptr() as *const f32,
                                    self.scratch.idx_k_in.as_ptr() as *const f32,
                                    qsa.idx_q_norm.as_ptr() as *const f32,
                                    qsa.idx_k_norm.as_ptr() as *const f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                    slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                    self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                    slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                    slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    1,
                                    pos_start,
                                    dpos_ptr,
                                    slot.max_ctx as i32,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.rope_dim as i32,
                                    g.rope_theta,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_nvfp4_f32(
                                    self.scratch.gdn_out.as_ptr() as *const f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    slot.qsa_k[f_idx].as_ptr() as *const u8,
                                    slot.qsa_v[f_idx].as_ptr() as *const u8,
                                    k_scl_ptr,
                                    v_scl_ptr,
                                    self.scratch.idx_q_out.as_ptr() as *const f32,
                                    slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    1,
                                    pos_start,
                                    dpos_ptr,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.indexer_budget as i32,
                                    st,
                                )
                            })?;
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_f32(
                                    self.scratch.qkv_buf.as_ptr() as *const f32,
                                    self.scratch.qsa_k.as_ptr() as *const f32,
                                    self.scratch.qsa_v.as_ptr() as *const f32,
                                    qsa.attn_q_norm.as_ptr() as *const f32,
                                    qsa.attn_k_norm.as_ptr() as *const f32,
                                    self.scratch.idx_q_in.as_ptr() as *const f32,
                                    self.scratch.idx_k_in.as_ptr() as *const f32,
                                    qsa.idx_q_norm.as_ptr() as *const f32,
                                    qsa.idx_k_norm.as_ptr() as *const f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                    slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                    self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                    slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                    slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    1,
                                    pos_start,
                                    dpos_ptr,
                                    slot.max_ctx as i32,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.rope_dim as i32,
                                    g.rope_theta,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_f32(
                                    self.scratch.gdn_out.as_ptr() as *const f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    slot.qsa_k[f_idx].as_ptr() as *const u8,
                                    slot.qsa_v[f_idx].as_ptr() as *const u8,
                                    self.scratch.idx_q_out.as_ptr() as *const f32,
                                    slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    1,
                                    pos_start,
                                    dpos_ptr,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.indexer_budget as i32,
                                    st,
                                )
                            })?;
                        }
                        prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                    }
                    #[cfg(not(target_os = "linux"))]
                    if kv4 {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_prep_all_1row_nvfp4_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_q_norm.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                self.scratch.idx_q_in.as_ptr() as *const f32,
                                self.scratch.idx_k_in.as_ptr() as *const f32,
                                qsa.idx_q_norm.as_ptr() as *const f32,
                                qsa.idx_k_norm.as_ptr() as *const f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                pos_start,
                                dpos_ptr,
                                slot.max_ctx as i32,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_nvfp4_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                slot.qsa_k[f_idx].as_ptr() as *const u8,
                                slot.qsa_v[f_idx].as_ptr() as *const u8,
                                k_scl_ptr,
                                v_scl_ptr,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                self.scratch.q8_act.as_mut_ptr(),
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                pos_start,
                                dpos_ptr,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                        prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_prep_all_1row_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_q_norm.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                self.scratch.idx_q_in.as_ptr() as *const f32,
                                self.scratch.idx_k_in.as_ptr() as *const f32,
                                qsa.idx_q_norm.as_ptr() as *const f32,
                                qsa.idx_k_norm.as_ptr() as *const f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                pos_start,
                                dpos_ptr,
                                slot.max_ctx as i32,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                slot.qsa_k[f_idx].as_ptr() as *const u8,
                                slot.qsa_v[f_idx].as_ptr() as *const u8,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                self.scratch.q8_act.as_mut_ptr(),
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                pos_start,
                                dpos_ptr,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                        prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                    }
                } else {
                    if use_dpos {
                        let dpos_ptr = self.scratch.d_pos.as_ptr() as *const i32;
                        let direct_q8 = rows <= QDF2_BLOCK
                            && g.head_dim == 256
                            && g.n_head == 16
                            && g.n_head_kv == 2;
                        #[cfg(target_os = "linux")]
                        let ran_fused_dpos = if direct_q8 {
                            if kv4 {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_nvfp4_f32(
                                        self.scratch.qkv_buf.as_ptr() as *const f32,
                                        self.scratch.qsa_k.as_ptr() as *const f32,
                                        self.scratch.qsa_v.as_ptr() as *const f32,
                                        qsa.attn_q_norm.as_ptr() as *const f32,
                                        qsa.attn_k_norm.as_ptr() as *const f32,
                                        self.scratch.idx_q_in.as_ptr() as *const f32,
                                        self.scratch.idx_k_in.as_ptr() as *const f32,
                                        qsa.idx_q_norm.as_ptr() as *const f32,
                                        qsa.idx_k_norm.as_ptr() as *const f32,
                                        self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                        self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                        slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                        self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                        slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                        slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        0,
                                        dpos_ptr,
                                        slot.max_ctx as i32,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.rope_dim as i32,
                                        g.rope_theta,
                                        g.rms_eps,
                                        st,
                                    )
                                })?;
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_nvfp4_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        k_scl_ptr,
                                        v_scl_ptr,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.q8_act.as_mut_ptr(),
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        0,
                                        dpos_ptr,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            } else {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_f32(
                                        self.scratch.qkv_buf.as_ptr() as *const f32,
                                        self.scratch.qsa_k.as_ptr() as *const f32,
                                        self.scratch.qsa_v.as_ptr() as *const f32,
                                        qsa.attn_q_norm.as_ptr() as *const f32,
                                        qsa.attn_k_norm.as_ptr() as *const f32,
                                        self.scratch.idx_q_in.as_ptr() as *const f32,
                                        self.scratch.idx_k_in.as_ptr() as *const f32,
                                        qsa.idx_q_norm.as_ptr() as *const f32,
                                        qsa.idx_k_norm.as_ptr() as *const f32,
                                        self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                        self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                        slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                        self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                        slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                        slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        0,
                                        dpos_ptr,
                                        slot.max_ctx as i32,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.rope_dim as i32,
                                        g.rope_theta,
                                        g.rms_eps,
                                        st,
                                    )
                                })?;
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.q8_act.as_mut_ptr(),
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        0,
                                        dpos_ptr,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            }
                            true
                        } else {
                            false
                        };
                        #[cfg(not(target_os = "linux"))]
                        let ran_fused_dpos = false;
                        if !ran_fused_dpos {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_q_prep_dpos_f32(
                                    self.scratch.qkv_buf.as_ptr() as *const f32,
                                    qsa.attn_q_norm.as_ptr() as *const f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    dpos_ptr,
                                    g.n_head as i32,
                                    g.head_dim as i32,
                                    g.rope_dim as i32,
                                    g.rope_theta,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                            if kv4 {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_kv_commit_dpos_nvfp4_f32(
                                        self.scratch.qsa_k.as_ptr() as *const f32,
                                        self.scratch.qsa_v.as_ptr() as *const f32,
                                        qsa.attn_k_norm.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                        rows_i,
                                        dpos_ptr,
                                        slot.max_ctx as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.rope_dim as i32,
                                        g.rope_theta,
                                        g.rms_eps,
                                        st,
                                    )
                                })?;
                            } else {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_kv_commit_dpos_f32(
                                        self.scratch.qsa_k.as_ptr() as *const f32,
                                        self.scratch.qsa_v.as_ptr() as *const f32,
                                        qsa.attn_k_norm.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                        rows_i,
                                        dpos_ptr,
                                        slot.max_ctx as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.rope_dim as i32,
                                        g.rope_theta,
                                        g.rms_eps,
                                        st,
                                    )
                                })?;
                            }
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_indexer_prep_dpos_f32(
                                    self.scratch.idx_q_in.as_ptr() as *const f32,
                                    self.scratch.idx_k_in.as_ptr() as *const f32,
                                    qsa.idx_q_norm.as_ptr() as *const f32,
                                    qsa.idx_k_norm.as_ptr() as *const f32,
                                    self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                    slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                    slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                    rows_i,
                                    dpos_ptr,
                                    slot.max_ctx as i32,
                                    g.rope_dim as i32,
                                    g.rope_theta,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                            if direct_q8 && kv4 {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_nvfp4_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        k_scl_ptr,
                                        v_scl_ptr,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.q8_act.as_mut_ptr(),
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        dpos_ptr,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            } else if direct_q8 {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.q8_act.as_mut_ptr(),
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        dpos_ptr,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            } else if kv4 {
                                let (sh_k, sh_v) = kv4_shadow_ptrs(
                                    &mut self.kv4_shadow_k,
                                    &mut self.kv4_shadow_v,
                                    g,
                                    slot.max_ctx,
                                )?;
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_dpos_nvfp4_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        k_scl_ptr,
                                        v_scl_ptr,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        sh_k,
                                        sh_v,
                                        rows_i,
                                        dpos_ptr,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.indexer_budget as i32,
                                        slot.max_ctx as i32,
                                        st,
                                    )
                                })?;
                                check(unsafe {
                                    ffi::barbatos_quantize_q8_1_f32(
                                        self.scratch.qkv_silu.as_ptr() as *const f32,
                                        self.scratch.q8_act.as_mut_ptr(),
                                        rows_i,
                                        q_dim,
                                        st,
                                    )
                                })?;
                            } else {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_dpos_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        dpos_ptr,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                                check(unsafe {
                                    ffi::barbatos_quantize_q8_1_f32(
                                        self.scratch.qkv_silu.as_ptr() as *const f32,
                                        self.scratch.q8_act.as_mut_ptr(),
                                        rows_i,
                                        q_dim,
                                        st,
                                    )
                                })?;
                            }
                        }
                        prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_q_prep_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                qsa.attn_q_norm.as_ptr() as *const f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32, // Q [R, 4096]
                                self.scratch.z_gate.as_mut_ptr() as *mut f32, // gate [R, 4096]
                                rows_i,
                                pos_start,
                                g.n_head as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                        if kv4 {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_kv_commit_nvfp4_f32(
                                    self.scratch.qsa_k.as_ptr() as *const f32,
                                    self.scratch.qsa_v.as_ptr() as *const f32,
                                    qsa.attn_k_norm.as_ptr() as *const f32,
                                    slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                    rows_i,
                                    pos_start,
                                    slot.max_ctx as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.rope_dim as i32,
                                    g.rope_theta,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_kv_commit_f32(
                                    self.scratch.qsa_k.as_ptr() as *const f32,
                                    self.scratch.qsa_v.as_ptr() as *const f32,
                                    qsa.attn_k_norm.as_ptr() as *const f32,
                                    slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                    rows_i,
                                    pos_start,
                                    slot.max_ctx as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.rope_dim as i32,
                                    g.rope_theta,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                        }
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                                self.scratch.idx_q_in.as_ptr() as *const f32,
                                self.scratch.idx_k_in.as_ptr() as *const f32,
                                qsa.idx_q_norm.as_ptr() as *const f32,
                                qsa.idx_k_norm.as_ptr() as *const f32,
                                self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                rows_i,
                                pos_start,
                                slot.max_ctx as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                        let use_native_2stage = cfg!(target_os = "linux")
                            && rows > 8
                            && rows <= 2048
                            && g.n_head == 16
                            && g.n_head_kv == 2;
                        #[cfg(target_os = "linux")]
                        if use_native_2stage {
                            if kv4 {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_prefill_2stage_nvfp4_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        k_scl_ptr,
                                        v_scl_ptr,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        self.scratch.qsa_split_buf.bytes(),
                                        rows_i,
                                        pos_start,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            } else {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        self.scratch.qsa_split_buf.bytes(),
                                        rows_i,
                                        pos_start,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            }
                        }
                        if !use_native_2stage {
                            if kv4 {
                                let (sh_k, sh_v) = if rows <= 8 && g.n_head == 16 && g.n_head_kv == 2 {
                                    (std::ptr::null_mut(), std::ptr::null_mut())
                                } else {
                                    kv4_shadow_ptrs(
                                        &mut self.kv4_shadow_k,
                                        &mut self.kv4_shadow_v,
                                        g,
                                        slot.max_ctx,
                                    )?
                                };
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_nvfp4_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        k_scl_ptr,
                                        v_scl_ptr,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        sh_k,
                                        sh_v,
                                        rows_i,
                                        pos_start,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            } else {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32, // reuse first [R, 4096]
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        pos_start,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            }
                        }
                        prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                        check(unsafe {
                            ffi::barbatos_quantize_q8_1_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                rows_i,
                                q_dim,
                                st,
                            )
                        })?;
                    }
                }
            }
            Qwen4SlotTarget::Mixed {
                prefill,
                prefill_rows,
                decode_slots,
            } => {
                let p = *prefill_rows;
                let p_i = p as i32;
                let b_len = decode_slots.len();
                let b_i = b_len as i32;
                let kv4_p = prefill.kv_quant == KvQuant::Nvfp4;
                let k_scl_p = prefill
                    .qsa_k_scl
                    .get(f_idx)
                    .map(|b| b.as_ptr() as *const u8)
                    .unwrap_or(std::ptr::null());
                let v_scl_p = prefill
                    .qsa_v_scl
                    .get(f_idx)
                    .map(|b| b.as_ptr() as *const u8)
                    .unwrap_or(std::ptr::null());
                // 1) Prefill slice [0..p] -> writes `q8_act[0..p]`
                #[cfg(target_os = "linux")]
                let ran_prefill_dpos = if use_dpos {
                    let pf_qsa_slot_dev = unsafe {
                        (self.scratch.prefill_qsa_ptrs.as_ptr() as *const QsaBatchSlotGpu)
                            .add(f_idx) as *const std::ffi::c_void
                    };
                    let dpos_ptr = self.scratch.d_pos.as_ptr() as *const i32;
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_q_prep_dpos_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            qsa.attn_q_norm.as_ptr() as *const f32,
                            self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                            self.scratch.z_gate.as_mut_ptr() as *mut f32,
                            p_i,
                            dpos_ptr,
                            g.n_head as i32,
                            g.head_dim as i32,
                            g.rope_dim as i32,
                            g.rope_theta,
                            g.rms_eps,
                            st,
                        )
                    })?;
                    if kv4_p {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_kv_commit_slot_dpos_nvfp4_f32(
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                pf_qsa_slot_dev,
                                dpos_ptr,
                                p_i,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_kv_commit_slot_dpos_f32(
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                pf_qsa_slot_dev,
                                dpos_ptr,
                                p_i,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                    }
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_indexer_prep_slot_dpos_f32(
                            self.scratch.idx_q_in.as_ptr() as *const f32,
                            self.scratch.idx_k_in.as_ptr() as *const f32,
                            qsa.idx_q_norm.as_ptr() as *const f32,
                            qsa.idx_k_norm.as_ptr() as *const f32,
                            self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                            pf_qsa_slot_dev,
                            dpos_ptr,
                            p_i,
                            g.rope_dim as i32,
                            g.rope_theta,
                            g.rms_eps,
                            st,
                        )
                    })?;
                    if kv4_p {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_nvfp4_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                pf_qsa_slot_dev,
                                dpos_ptr,
                                self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                p_i,
                                ctx.mixed_qsa_regime as i32,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                pf_qsa_slot_dev,
                                dpos_ptr,
                                self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                p_i,
                                ctx.mixed_qsa_regime as i32,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    }
                    true
                } else {
                    false
                };
                #[cfg(not(target_os = "linux"))]
                let ran_prefill_dpos = false;
                if !ran_prefill_dpos {
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_q_prep_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            qsa.attn_q_norm.as_ptr() as *const f32,
                            self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                            self.scratch.z_gate.as_mut_ptr() as *mut f32,
                            p_i,
                            pos_start,
                            g.n_head as i32,
                            g.head_dim as i32,
                            g.rope_dim as i32,
                            g.rope_theta,
                            g.rms_eps,
                            st,
                        )
                    })?;
                    if kv4_p {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_kv_commit_nvfp4_f32(
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                prefill.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                prefill.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                prefill.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                prefill.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                p_i,
                                pos_start,
                                prefill.max_ctx as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_kv_commit_f32(
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                prefill.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                prefill.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                p_i,
                                pos_start,
                                prefill.max_ctx as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                    }
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                            self.scratch.idx_q_in.as_ptr() as *const f32,
                            self.scratch.idx_k_in.as_ptr() as *const f32,
                            qsa.idx_q_norm.as_ptr() as *const f32,
                            qsa.idx_k_norm.as_ptr() as *const f32,
                            self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                            prefill.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                            prefill.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                            p_i,
                            pos_start,
                            prefill.max_ctx as i32,
                            g.rope_dim as i32,
                            g.rope_theta,
                            g.rms_eps,
                            st,
                        )
                    })?;
                    let use_native_2stage = cfg!(target_os = "linux")
                        && p > 8
                        && p <= 2048
                        && g.n_head == 16
                        && g.n_head_kv == 2;
                    #[cfg(target_os = "linux")]
                    if use_native_2stage {
                        if kv4_p {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_prefill_2stage_nvfp4_f32(
                                    self.scratch.gdn_out.as_ptr() as *const f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                    prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                    k_scl_p,
                                    v_scl_p,
                                    self.scratch.idx_q_out.as_ptr() as *const f32,
                                    prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                    self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    self.scratch.qsa_split_buf.bytes(),
                                    p_i,
                                    pos_start,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.indexer_budget as i32,
                                    st,
                                )
                            })?;
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                                    self.scratch.gdn_out.as_ptr() as *const f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                    prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                    self.scratch.idx_q_out.as_ptr() as *const f32,
                                    prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                    self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    self.scratch.qsa_split_buf.bytes(),
                                    p_i,
                                    pos_start,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.indexer_budget as i32,
                                    st,
                                )
                            })?;
                        }
                    }
                    if !use_native_2stage {
                        if kv4_p {
                            let (sh_k, sh_v) = if p <= 8 && g.n_head == 16 && g.n_head_kv == 2 {
                                (std::ptr::null_mut(), std::ptr::null_mut())
                            } else {
                                kv4_shadow_ptrs(
                                    &mut self.kv4_shadow_k,
                                    &mut self.kv4_shadow_v,
                                    g,
                                    prefill.max_ctx,
                                )?
                            };
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_attn_gate_splitk_nvfp4_f32(
                                    self.scratch.gdn_out.as_ptr() as *const f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                    prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                    k_scl_p,
                                    v_scl_p,
                                    self.scratch.idx_q_out.as_ptr() as *const f32,
                                    prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                    self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    sh_k,
                                    sh_v,
                                    p_i,
                                    pos_start,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.indexer_budget as i32,
                                    st,
                                )
                            })?;
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                                    self.scratch.gdn_out.as_ptr() as *const f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                    prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                    self.scratch.idx_q_out.as_ptr() as *const f32,
                                    prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                    self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    p_i,
                                    pos_start,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.indexer_budget as i32,
                                    st,
                                )
                            })?;
                        }
                    }
                }
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        self.scratch.qkv_silu.as_ptr() as *const f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        p_i,
                        q_dim,
                        st,
                    )
                })?;

                // 2) Decode slice [p..p+b_len] -> writes directly into `q8_act[p..p+b_len]`
                let kv4_d = decode_slots[0].kv_quant == KvQuant::Nvfp4;
                if decode_slots
                    .iter()
                    .any(|s| (s.kv_quant == KvQuant::Nvfp4) != kv4_d)
                {
                    bail!("mixed kv_quant formats in mixed decode slots");
                }
                let prep_batch_fn = if kv4_d {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_f32
                };
                let attn_batch_fn = if kv4_d {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32
                };
                let qsa_slots_visit = unsafe {
                    (self.scratch.batch_qsa_ptrs.as_ptr() as *const QsaBatchSlotGpu)
                        .add(f_idx * b_len)
                        as *const std::ffi::c_void
                };
                let q_proj_u = q_proj_dim as usize;
                let kv_dim_u = kv_dim as usize;
                let q_dim_u = q_dim as usize;
                let iq_dim_u = g.indexer_n_heads * g.indexer_head_dim;
                let ik_dim_u = g.indexer_head_dim;
                // SmemQ8_1 / QsaSmemQ8_1 is 48 bytes per 32-element block.
                let q8_row_bytes = (q_dim_u / 32) * 48;
                check(unsafe {
                    prep_batch_fn(
                        (self.scratch.qkv_buf.as_ptr() as *const f32).add(p * q_proj_u),
                        (self.scratch.qsa_k.as_ptr() as *const f32).add(p * kv_dim_u),
                        (self.scratch.qsa_v.as_ptr() as *const f32).add(p * kv_dim_u),
                        qsa.attn_q_norm.as_ptr() as *const f32,
                        qsa.attn_k_norm.as_ptr() as *const f32,
                        (self.scratch.idx_q_in.as_ptr() as *const f32).add(p * iq_dim_u),
                        (self.scratch.idx_k_in.as_ptr() as *const f32).add(p * ik_dim_u),
                        qsa.idx_q_norm.as_ptr() as *const f32,
                        qsa.idx_k_norm.as_ptr() as *const f32,
                        (self.scratch.gdn_out.as_mut_ptr() as *mut f32).add(p * q_dim_u),
                        (self.scratch.z_gate.as_mut_ptr() as *mut f32).add(p * q_dim_u),
                        (self.scratch.idx_q_out.as_mut_ptr() as *mut f32).add(p * iq_dim_u),
                        qsa_slots_visit,
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        b_i,
                        g.n_head as i32,
                        g.n_head_kv as i32,
                        g.head_dim as i32,
                        g.rope_dim as i32,
                        g.rope_theta,
                        g.rms_eps,
                        st,
                    )
                })?;
                check(unsafe {
                    attn_batch_fn(
                        (self.scratch.gdn_out.as_ptr() as *const f32).add(p * q_dim_u),
                        (self.scratch.z_gate.as_ptr() as *const f32).add(p * q_dim_u),
                        (self.scratch.idx_q_out.as_ptr() as *const f32).add(p * iq_dim_u),
                        qsa_slots_visit,
                        (self.scratch.q8_act.as_mut_ptr() as *mut u8).add(p * q8_row_bytes)
                            as *mut std::ffi::c_void,
                        self.scratch.qsa_split_buf.as_mut_ptr(),
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        b_i,
                        g.n_head as i32,
                        g.n_head_kv as i32,
                        g.indexer_budget as i32,
                        st,
                    )
                })?;
                prof.lap(ProfBucket::QsaAttn, &self.stream)?;
            }
            Qwen4SlotTarget::MixedSpec {
                prefill,
                prefill_rows,
                decode_slots,
                k_steps,
            } => {
                let p = *prefill_rows;
                let p_i = p as i32;
                let k = *k_steps;
                let b_len = decode_slots.len();
                let dec_rows = b_len * k;
                let kv4_p = prefill.kv_quant == KvQuant::Nvfp4;
                let k_scl_p = prefill
                    .qsa_k_scl
                    .get(f_idx)
                    .map(|b| b.as_ptr() as *const u8)
                    .unwrap_or(std::ptr::null());
                let v_scl_p = prefill
                    .qsa_v_scl
                    .get(f_idx)
                    .map(|b| b.as_ptr() as *const u8)
                    .unwrap_or(std::ptr::null());
                // 1) Prefill slice [0..p] -> writes `q8_act[0..p]`
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_q_prep_f32(
                        self.scratch.qkv_buf.as_ptr() as *const f32,
                        qsa.attn_q_norm.as_ptr() as *const f32,
                        self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                        self.scratch.z_gate.as_mut_ptr() as *mut f32,
                        p_i,
                        pos_start,
                        g.n_head as i32,
                        g.head_dim as i32,
                        g.rope_dim as i32,
                        g.rope_theta,
                        g.rms_eps,
                        st,
                    )
                })?;
                if kv4_p {
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_kv_commit_nvfp4_f32(
                            self.scratch.qsa_k.as_ptr() as *const f32,
                            self.scratch.qsa_v.as_ptr() as *const f32,
                            qsa.attn_k_norm.as_ptr() as *const f32,
                            prefill.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                            prefill.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                            prefill.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                            prefill.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                            p_i,
                            pos_start,
                            prefill.max_ctx as i32,
                            g.n_head_kv as i32,
                            g.head_dim as i32,
                            g.rope_dim as i32,
                            g.rope_theta,
                            g.rms_eps,
                            st,
                        )
                    })?;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_kv_commit_f32(
                            self.scratch.qsa_k.as_ptr() as *const f32,
                            self.scratch.qsa_v.as_ptr() as *const f32,
                            qsa.attn_k_norm.as_ptr() as *const f32,
                            prefill.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                            prefill.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                            p_i,
                            pos_start,
                            prefill.max_ctx as i32,
                            g.n_head_kv as i32,
                            g.head_dim as i32,
                            g.rope_dim as i32,
                            g.rope_theta,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                        self.scratch.idx_q_in.as_ptr() as *const f32,
                        self.scratch.idx_k_in.as_ptr() as *const f32,
                        qsa.idx_q_norm.as_ptr() as *const f32,
                        qsa.idx_k_norm.as_ptr() as *const f32,
                        self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                        prefill.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                        prefill.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                        p_i,
                        pos_start,
                        prefill.max_ctx as i32,
                        g.rope_dim as i32,
                        g.rope_theta,
                        g.rms_eps,
                        st,
                    )
                })?;
                let use_native_2stage = cfg!(target_os = "linux")
                    && p > 8
                    && p <= 2048
                    && g.n_head == 16
                    && g.n_head_kv == 2;
                #[cfg(target_os = "linux")]
                if use_native_2stage {
                    if kv4_p {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_prefill_2stage_nvfp4_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                k_scl_p,
                                v_scl_p,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                self.scratch.qsa_split_buf.bytes(),
                                p_i,
                                pos_start,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                self.scratch.qsa_split_buf.bytes(),
                                p_i,
                                pos_start,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    }
                }
                if !use_native_2stage {
                    if kv4_p {
                        let (sh_k, sh_v) = if p <= 8 && g.n_head == 16 && g.n_head_kv == 2 {
                            (std::ptr::null_mut(), std::ptr::null_mut())
                        } else {
                            kv4_shadow_ptrs(
                                &mut self.kv4_shadow_k,
                                &mut self.kv4_shadow_v,
                                g,
                                prefill.max_ctx,
                            )?
                        };
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_attn_gate_splitk_nvfp4_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                k_scl_p,
                                v_scl_p,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                sh_k,
                                sh_v,
                                p_i,
                                pos_start,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                p_i,
                                pos_start,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    }
                }
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        self.scratch.qkv_silu.as_ptr() as *const f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        p_i,
                        q_dim,
                        st,
                    )
                })?;

                // 2) Batched speculative verify slice [p..p + dec_rows] -> writes `q8_act[p..p + dec_rows]`
                let kv4_d = decode_slots[0].kv_quant == KvQuant::Nvfp4;
                if decode_slots
                    .iter()
                    .any(|s| (s.kv_quant == KvQuant::Nvfp4) != kv4_d)
                {
                    bail!("mixed kv_quant formats in mixed-spec decode slots");
                }
                let prep_batch_multi_fn = if kv4_d {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_multi_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_multi_f32
                };
                let attn_batch_multi_fn = if kv4_d {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_f32
                };
                let qsa_slots_visit = unsafe {
                    (self.scratch.batch_qsa_ptrs.as_ptr() as *const QsaBatchSlotGpu)
                        .add(f_idx * dec_rows)
                        as *const std::ffi::c_void
                };
                let q_proj_u = q_proj_dim as usize;
                let kv_dim_u = kv_dim as usize;
                let q_dim_u = q_dim as usize;
                let iq_dim_u = g.indexer_n_heads * g.indexer_head_dim;
                let ik_dim_u = g.indexer_head_dim;
                let q8_row_bytes = (q_dim_u / 32) * 48;
                check(unsafe {
                    prep_batch_multi_fn(
                        (self.scratch.qkv_buf.as_ptr() as *const f32).add(p * q_proj_u),
                        (self.scratch.qsa_k.as_ptr() as *const f32).add(p * kv_dim_u),
                        (self.scratch.qsa_v.as_ptr() as *const f32).add(p * kv_dim_u),
                        qsa.attn_q_norm.as_ptr() as *const f32,
                        qsa.attn_k_norm.as_ptr() as *const f32,
                        (self.scratch.idx_q_in.as_ptr() as *const f32).add(p * iq_dim_u),
                        (self.scratch.idx_k_in.as_ptr() as *const f32).add(p * ik_dim_u),
                        qsa.idx_q_norm.as_ptr() as *const f32,
                        qsa.idx_k_norm.as_ptr() as *const f32,
                        (self.scratch.gdn_out.as_mut_ptr() as *mut f32).add(p * q_dim_u),
                        (self.scratch.z_gate.as_mut_ptr() as *mut f32).add(p * q_dim_u),
                        (self.scratch.idx_q_out.as_mut_ptr() as *mut f32).add(p * iq_dim_u),
                        qsa_slots_visit,
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        dec_rows as i32,
                        k as i32,
                        g.n_head as i32,
                        g.n_head_kv as i32,
                        g.head_dim as i32,
                        g.rope_dim as i32,
                        g.rope_theta,
                        g.rms_eps,
                        st,
                    )
                })?;
                check(unsafe {
                    attn_batch_multi_fn(
                        (self.scratch.gdn_out.as_ptr() as *const f32).add(p * q_dim_u),
                        (self.scratch.z_gate.as_ptr() as *const f32).add(p * q_dim_u),
                        (self.scratch.idx_q_out.as_ptr() as *const f32).add(p * iq_dim_u),
                        qsa_slots_visit,
                        (self.scratch.q8_act.as_mut_ptr() as *mut u8).add(p * q8_row_bytes)
                            as *mut std::ffi::c_void,
                        self.scratch.qsa_split_buf.as_mut_ptr(),
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        dec_rows as i32,
                        k as i32,
                        g.n_head as i32,
                        g.n_head_kv as i32,
                        g.indexer_budget as i32,
                        st,
                    )
                })?;
                prof.lap(ProfBucket::QsaAttn, &self.stream)?;
            }
        }
        if let Some(ref attn_output_nvfp4) = qsa.attn_output_nvfp4 {
            nvfp4_dense_dispatch_q8_1(
                attn_output_nvfp4,
                self.scratch.q8_act.as_ptr(),
                self.scratch.branch_out.as_mut_ptr() as *mut f32,
                rows_i,
                self.scratch.moe_scratch_aux.as_mut_ptr(),
                self.scratch.moe_scratch_aux.bytes(),
                st,
            )?;
        } else {
            let attn_output_q8 = qsa
                .attn_output
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 QSA attn_output weight missing"))?;
            let outproj_route = super::verify_dispatch::q8_outproj32_route(
                cfg!(target_os = "linux"),
                ctx.fast.decode64 || super::verify_fast::bf16_gemm32_enabled(),
                ctx.fast.decode64,
                rows,
                h_dim as usize,
                q_dim as usize,
            );
            super::verify_dispatch::launch_q8_outproj32(
                outproj_route,
                attn_output_q8.as_ptr(),
                self.scratch.q8_act.as_ptr(),
                self.scratch.branch_out.as_mut_ptr() as *mut f32,
                rows_i,
                h_dim,
                q_dim,
                st,
            )?;
        }
        prof.lap(ProfBucket::QsaProj, &self.stream)?;
        Ok(())
    }

    fn run_hc_post(
        &mut self,
        l: usize,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        prof: &mut ForwardProf,
    ) -> Result<bool> {
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let hc_dim = ctx.hc_dim;
        let st = self.stream.raw();
        // ---- Fused post-attn HC inject-add + pre-FFN HC group RMSNorm/Q8_1 (rows = 1..=16)! ----
        let hc_ffn = &self.weights.layers[l].hc_ffn;
        let mut ffn_q8_ready = false;
        if rows >= 1
            && (rows <= QWEN4_MAX_BATCH_DECODE || ctx.fast.hc || ctx.fast.decode64)
            && hc_c == 4
            && (hc_dim & 31) == 0
            && g.hc_lowrank == 256
            && hc_ffn.down_q8_soa.is_some()
            && hc_ffn.up_q8_soa.is_some()
        {
            let lr = g.hc_lowrank as i32;
            let inj_ptr = hc_ffn
                .inject
                .as_ref()
                .map(|b| b.as_ptr() as *const u16)
                .unwrap_or(std::ptr::null());
            if rows == 1 {
                check(unsafe {
                    ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_1row_f32(
                        self.scratch.h_cur.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_ptr() as *const f32,
                        self.scratch.hc_inj.as_ptr() as *const f32,
                        hc_ffn.norm.as_ptr() as *const f32,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
                        hc_ffn.down_q8_soa.as_ref().unwrap().as_ptr(),
                        inj_ptr,
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.h_norm.as_ptr() as *const f32,
                        self.scratch.hc_z.as_mut_ptr() as *mut f32,
                        self.scratch.hc_inj.as_mut_ptr() as *mut f32,
                        lr,
                        hc_dim,
                        hc_c,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_1row_f32(
                        hc_ffn.up_q8_soa.as_ref().unwrap().as_ptr(),
                        self.scratch.hc_z.as_ptr() as *const f32,
                        self.scratch.h_norm.as_ptr() as *const f32,
                        self.scratch.branch_in.as_mut_ptr() as *mut f32,
                        h_dim,
                        lr,
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                        self.scratch.h_cur.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_ptr() as *const f32,
                        self.scratch.hc_inj.as_ptr() as *const f32,
                        hc_ffn.norm.as_ptr() as *const f32,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        rows_i,
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
                super::verify_dispatch::project_multi_hc(
                    ctx.fast,
                    &mut self.scratch,
                    &self.stream,
                    hc_ffn,
                    ctx.rows,
                    ctx.rows_i,
                    ctx.h_dim,
                    ctx.hc_c,
                    ctx.hc_dim,
                    true,
                    true,
                )?;
                ffn_q8_ready = true;
            }
        } else if hc_c == 4
            && (h_dim & 31) == 0
            && hc_ffn.down_q8_soa.is_some()
            && hc_ffn.up_q8_soa.is_some()
        {
            // Prefill (rows > QDF2_BLOCK): fuse inject_add + group_rmsnorm + Q8_1 quant in ONE launch!
            check(unsafe {
                ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                    self.scratch.branch_out.as_ptr() as *const f32,
                    self.scratch.hc_inj.as_ptr() as *const f32,
                    hc_ffn.norm.as_ptr() as *const f32,
                    self.scratch.h_norm.as_mut_ptr() as *mut f32,
                    self.scratch.q8_act.as_mut_ptr(),
                    rows_i,
                    h_dim,
                    hc_c,
                    g.rms_eps,
                    st,
                )
            })?;
            Self::run_hc_pre(
                g,
                &mut self.scratch,
                &self.stream,
                &self.weights.layers[l].hc_ffn,
                rows_i,
                true,
                true,
            )?;
        } else {
            check(unsafe {
                ffi::barbatos_qwen4_hc_inject_add_f32(
                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                    self.scratch.branch_out.as_ptr() as *const f32,
                    self.scratch.hc_inj.as_ptr() as *const f32,
                    rows_i,
                    h_dim,
                    hc_c,
                    st,
                )
            })?;
            Self::run_hc_pre(
                g,
                &mut self.scratch,
                &self.stream,
                &self.weights.layers[l].hc_ffn,
                rows_i,
                true,
                false,
            )?;
        }
        prof.lap(ProfBucket::Hc, &self.stream)?;
        Ok(ffn_q8_ready)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_layer(
        &mut self,
        l: usize,
        vi: usize,
        visits: &[barbatos_loader::Qwen4Visit],
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        ffn_q8_ready: bool,
        has_post_layer_tap: bool,
        next_hc_normed: &mut bool,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
        prof: &mut ForwardProf,
    ) -> Result<()> {
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let eff_passes = ctx.eff_passes;
        let capture_spec_snaps = ctx.capture_spec_snaps;
        let compute_last_logits = ctx.compute_last_logits;
        let st = self.stream.raw();
        let lw = &self.weights.layers[l];
        let layer_expert_ptrs = overlay
            .or(self.active_overlay.as_deref())
            .and_then(|ov| ov.layer_ptr_buf(lw.layer))
            .unwrap_or(&lw.expert_ptrs);
        #[cfg(target_os = "linux")]
        let ran_fused_router = if fused_moe_router_enabled()
            && lw.experts_quant_type == 40
            && (1..=64).contains(&rows)
            && h_dim == 2048
            && g.n_ff_exp == 512
            && g.n_expert == 256
            && g.n_expert_used == 8
        {
            check(unsafe {
                ffi::barbatos_moe_router_top8_forward_overlay_f32(
                    lw.ffn_gate_inp.as_ptr() as *const u16,
                    self.scratch.branch_in.as_ptr() as *const f32,
                    self.scratch.router_logits.as_mut_ptr() as *mut f32,
                    self.scratch.exp_ids.as_mut_ptr() as *mut i32,
                    self.scratch.exp_weights.as_mut_ptr() as *mut f32,
                    layer_expert_ptrs.as_ptr() as *const u64,
                    self.scratch.moe_scratch_gu.as_mut_ptr() as *mut f32,
                    self.scratch.branch_out.as_mut_ptr() as *mut f32,
                    self.scratch.moe_scratch_aux.as_mut_ptr(),
                    rows_i,
                    h_dim,
                    g.n_ff_exp as i32,
                    g.n_expert as i32,
                    g.n_expert_used as i32,
                    lw.experts_quant_type,
                    0.0, // NO softcaps in Qwen4!
                    0.0,
                    st,
                )
            })?;
            true
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let ran_fused_router = false;

        if !ran_fused_router {
            // Router consumes FP32 activations directly (Pitfall #6!)
            let router_route = super::verify_dispatch::bf16_gemm32_route(
                cfg!(target_os = "linux"),
                ctx.fast.decode64 || super::verify_fast::bf16_gemm32_enabled(),
                ctx.fast.decode64,
                rows,
                g.n_expert,
                h_dim as usize,
            );
            super::verify_dispatch::launch_bf16_gemm(
                router_route,
                lw.ffn_gate_inp.as_ptr() as *const u16,
                self.scratch.branch_in.as_ptr() as *const f32,
                self.scratch.router_logits.as_mut_ptr() as *mut f32,
                rows_i,
                g.n_expert as i32,
                h_dim,
                st,
            )?;
            if rows == 1 && lw.experts_quant_type == 40 {
                check(unsafe {
                    ffi::barbatos_moe_route_softmax_zero_1row(
                        self.scratch.router_logits.as_ptr() as *const f32,
                        self.scratch.exp_ids.as_mut_ptr() as *mut i32,
                        self.scratch.exp_weights.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_mut_ptr() as *mut f32,
                        h_dim,
                        g.n_expert as i32,
                        g.n_expert_used as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_moe_forward_nvfp4_1row_prezeroed(
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.exp_ids.as_ptr() as *const i32,
                        self.scratch.exp_weights.as_ptr() as *const f32,
                        layer_expert_ptrs.as_ptr() as *const u64,
                        self.scratch.moe_scratch_gu.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_mut_ptr() as *mut f32,
                        h_dim,
                        g.n_ff_exp as i32,
                        g.n_expert_used as i32,
                        0.0,
                        0.0,
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_moe_route_softmax(
                        self.scratch.router_logits.as_ptr() as *const f32,
                        self.scratch.exp_ids.as_mut_ptr() as *mut i32,
                        self.scratch.exp_weights.as_mut_ptr() as *mut f32,
                        rows_i,
                        g.n_expert as i32,
                        g.n_expert_used as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_moe_forward_overlay(
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.exp_ids.as_ptr() as *const i32,
                        self.scratch.exp_weights.as_ptr() as *const f32,
                        layer_expert_ptrs.as_ptr() as *const u64,
                        self.scratch.moe_scratch_gu.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_mut_ptr() as *mut f32,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        rows_i,
                        h_dim,
                        g.n_ff_exp as i32,
                        g.n_expert_used as i32,
                        lw.experts_quant_type,
                        0.0, // NO softcaps in Qwen4!
                        0.0,
                        st,
                    )
                })?;
            }
        }
        prof.lap(ProfBucket::MoeR, &self.stream)?;
        // Shared expert: fused 3-4 launch NVFP4 dense path when enabled, else fused Q8_0 paths.
        if let (
            Some(gate_w),
            Some(up_w),
            Some(down_w),
        ) = (
            lw.ffn_gate_shexp_nvfp4.as_ref(),
            lw.ffn_up_shexp_nvfp4.as_ref(),
            lw.ffn_down_shexp_nvfp4.as_ref(),
        ) {
            let n_ff = g.n_ff_shared as i32;
            #[cfg(target_os = "linux")]
            let used_fused_nvfp4_shexp = {
                let need = unsafe {
                    ffi::barbatos_qwen4_nvfp4_shexp_scratch_bytes(rows_i, h_dim, n_ff)
                };
                if need <= self.scratch.moe_scratch_aux.bytes() {
                    check(unsafe {
                        ffi::barbatos_qwen4_nvfp4_shexp_fused_f32(
                            gate_w.buf.as_ptr(),
                            gate_w.global_scale,
                            up_w.buf.as_ptr(),
                            up_w.global_scale,
                            down_w.buf.as_ptr(),
                            down_w.global_scale,
                            lw.ffn_gate_inp_shexp.as_ptr() as *const u16,
                            self.scratch.branch_in.as_ptr() as *const f32,
                            self.scratch.branch_out.as_mut_ptr() as *mut f32,
                            rows_i,
                            h_dim,
                            n_ff,
                            h_dim,
                            self.scratch.moe_scratch_aux.as_mut_ptr(),
                            st,
                        )
                    })?;
                    true
                } else {
                    false
                }
            };
            #[cfg(not(target_os = "linux"))]
            let used_fused_nvfp4_shexp = false;

            if !used_fused_nvfp4_shexp {
                // Fallback when scratch is too small for fused shexp
                nvfp4_dense_dispatch(
                    gate_w,
                    self.scratch.branch_in.as_ptr() as *const f32,
                    self.scratch.shexp_h.as_mut_ptr() as *mut f32,
                    rows_i,
                    self.scratch.moe_scratch_aux.as_mut_ptr(),
                    self.scratch.moe_scratch_aux.bytes(),
                    st,
                )?;
                let up_buf = self.scratch.qkv_silu.as_mut_ptr() as *mut f32;
                nvfp4_dense_dispatch(
                    up_w,
                    self.scratch.branch_in.as_ptr() as *const f32,
                    up_buf,
                    rows_i,
                    self.scratch.moe_scratch_aux.as_mut_ptr(),
                    self.scratch.moe_scratch_aux.bytes(),
                    st,
                )?;
                let n = rows_i * n_ff;
                #[cfg(target_os = "linux")]
                check(unsafe {
                    ffi::barbatos_qwen4_nvfp4_dense_swiglu_f32(
                        self.scratch.shexp_h.as_ptr() as *const f32,
                        up_buf as *const f32,
                        self.scratch.shexp_h.as_mut_ptr() as *mut f32,
                        n,
                        st,
                    )
                })?;
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = n;
                    anyhow::bail!("NVFP4 SwiGLU requires Linux CUDA");
                }
                nvfp4_dense_dispatch(
                    down_w,
                    self.scratch.shexp_h.as_ptr() as *const f32,
                    self.scratch.shexp_out.as_mut_ptr() as *mut f32,
                    rows_i,
                    self.scratch.moe_scratch_aux.as_mut_ptr(),
                    self.scratch.moe_scratch_aux.bytes(),
                    st,
                )?;
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        lw.ffn_gate_inp_shexp.as_ptr() as *const u16,
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.shexp_scalar.as_mut_ptr() as *mut f32,
                        rows_i,
                        1,
                        h_dim,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_shared_expert_gate_add_f32(
                        self.scratch.branch_out.as_mut_ptr() as *mut f32,
                        self.scratch.shexp_out.as_ptr() as *const f32,
                        self.scratch.shexp_scalar.as_ptr() as *const f32,
                        rows_i,
                        h_dim,
                        st,
                    )
                })?;
            }
        } else if rows == 1 && h_dim <= 2048 && g.n_ff_shared <= 1024 {
            let gate_q8 = lw
                .ffn_gate_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp gate weight missing"))?;
            let up_q8 = lw
                .ffn_up_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp up weight missing"))?;
            let down_q8 = lw
                .ffn_down_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp down weight missing"))?;
            check(unsafe {
                ffi::barbatos_q8_0_soa_shexp_fused_1row_f32(
                    gate_q8.as_ptr(),
                    up_q8.as_ptr(),
                    down_q8.as_ptr(),
                    lw.ffn_gate_inp_shexp.as_ptr() as *const u16,
                    self.scratch.branch_in.as_ptr() as *const f32,
                    self.scratch.shexp_h.as_mut_ptr() as *mut f32,
                    self.scratch.shexp_scalar.as_mut_ptr() as *mut f32,
                    self.scratch.branch_out.as_mut_ptr() as *mut f32,
                    h_dim,
                    g.n_ff_shared as i32,
                    h_dim,
                    st,
                )
            })?;
        } else if (rows <= QWEN4_MAX_BATCH_DECODE || ctx.fast.shared || ctx.fast.decode64)
            && (h_dim & 127) == 0
            && (g.n_ff_shared & 31) == 0
            && g.n_ff_shared >= 64
        {
            let gate_q8 = lw
                .ffn_gate_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp gate weight missing"))?;
            let up_q8 = lw
                .ffn_up_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp up weight missing"))?;
            let down_q8 = lw
                .ffn_down_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp down weight missing"))?;
            if !ffn_q8_ready {
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        rows_i,
                        h_dim,
                        st,
                    )
                })?;
            }
            let route = super::verify_dispatch::shexp_route(
                cfg!(target_os = "linux"),
                ctx.fast.shared,
                ctx.fast.decode64,
                rows,
                h_dim as usize,
                g.n_ff_shared,
            );
            super::verify_dispatch::launch_shexp_multi(
                route,
                gate_q8.as_ptr(),
                up_q8.as_ptr(),
                down_q8.as_ptr(),
                lw.ffn_gate_inp_shexp.as_ptr() as *const u16,
                self.scratch.q8_act.as_ptr(),
                self.scratch.branch_in.as_ptr() as *const f32,
                self.scratch.shexp_h.as_mut_ptr(),
                self.scratch.shexp_scalar.as_mut_ptr() as *mut f32,
                self.scratch.branch_out.as_mut_ptr() as *mut f32,
                rows_i,
                h_dim,
                g.n_ff_shared as i32,
                h_dim,
                st,
            )?;
        } else {
            let gate_q8 = lw
                .ffn_gate_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp gate weight missing"))?;
            let up_q8 = lw
                .ffn_up_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp up weight missing"))?;
            let down_q8 = lw
                .ffn_down_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp down weight missing"))?;
            if !ffn_q8_ready {
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        rows_i,
                        h_dim,
                        st,
                    )
                })?;
            }
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    gate_q8.as_ptr(),
                    up_q8.as_ptr(),
                    self.scratch.q8_act.as_ptr(),
                    self.scratch.shexp_h.as_mut_ptr() as *mut f32,
                    rows_i,
                    g.n_ff_shared as i32,
                    h_dim,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    self.scratch.shexp_h.as_ptr() as *const f32,
                    self.scratch.q8_act.as_mut_ptr(),
                    rows_i,
                    g.n_ff_shared as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    down_q8.as_ptr(),
                    self.scratch.q8_act.as_ptr(),
                    self.scratch.shexp_out.as_mut_ptr() as *mut f32,
                    rows_i,
                    h_dim,
                    g.n_ff_shared as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    lw.ffn_gate_inp_shexp.as_ptr() as *const u16,
                    self.scratch.branch_in.as_ptr() as *const f32,
                    self.scratch.shexp_scalar.as_mut_ptr() as *mut f32,
                    rows_i,
                    1,
                    h_dim,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_shared_expert_gate_add_f32(
                    self.scratch.branch_out.as_mut_ptr() as *mut f32,
                    self.scratch.shexp_out.as_ptr() as *const f32,
                    self.scratch.shexp_scalar.as_ptr() as *const f32,
                    rows_i,
                    h_dim,
                    st,
                )
            })?;
        }
        prof.lap(ProfBucket::MoeS, &self.stream)?;
        let has_post_exit =
            (eff_passes > 1 && l + 1 == self.loop_cfg.loop_end) || has_post_layer_tap;
        let next_norm_ptr: Option<*const f32> = if rows >= 1
            && hc_c == 4
            && (h_dim & 31) == 0
            && g.hc_lowrank == 256
            && !has_post_exit
        {
            if vi + 1 < visits.len() {
                let nv = &visits[vi + 1];
                let nl = nv.layer;
                let has_ple = self.weights.layers[nl].ple.is_some();
                if !has_ple
                    && self.weights.layers[nl].hc_attn.down_q8_soa.is_some()
                    && self.weights.layers[nl].hc_attn.up_q8_soa.is_some()
                {
                    Some(self.weights.layers[nl].hc_attn.norm.as_ptr() as *const f32)
                } else {
                    None
                }
            } else if should_fuse_last_layer_output_hc(
                capture_spec_snaps,
                ctx.mixed_prefill_rows,
                compute_last_logits,
                ctx.is_batch,
                rows,
                self.weights.output_q8_soa.is_some() || self.weights.output_nvfp4.is_some(),
                self.weights.output_hc.down_q8_soa.is_some()
                    && self.weights.output_hc.up_q8_soa.is_some(),
            ) {
                Some(self.weights.output_hc.norm.as_ptr() as *const f32)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(nn_ptr) = next_norm_ptr {
            if rows == 1 {
                check(unsafe {
                    ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_1row_f32(
                        self.scratch.h_cur.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_ptr() as *const f32,
                        self.scratch.hc_inj.as_ptr() as *const f32,
                        nn_ptr,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                        self.scratch.h_cur.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_ptr() as *const f32,
                        self.scratch.hc_inj.as_ptr() as *const f32,
                        nn_ptr,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        rows_i,
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
            }
            *next_hc_normed = true;
        } else {
            check(unsafe {
                ffi::barbatos_qwen4_hc_inject_add_f32(
                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                    self.scratch.branch_out.as_ptr() as *const f32,
                    self.scratch.hc_inj.as_ptr() as *const f32,
                    rows_i,
                    h_dim,
                    hc_c,
                    st,
                )
            })?;
        }
        prof.lap(ProfBucket::Hc, &self.stream)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_post_layer_hooks(
        &mut self,
        v: &barbatos_loader::Qwen4Visit,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        post_layer_tap: Option<(usize, Qwen4TapMode)>,
        prof: &mut ForwardProf,
    ) -> Result<()> {
        let l = v.layer;
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let hc_dim = ctx.hc_dim;
        let eff_passes = ctx.eff_passes;
        let st = self.stream.raw();
        // Post-core loop exit hook: native looped Qwen4 blend
        if eff_passes > 1 && l + 1 == self.loop_cfg.loop_end {
            let n_bytes = rows * (hc_dim as usize) * 4;
            if v.pass == 0 {
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        self.scratch.h_pass0.as_mut_ptr(),
                        self.scratch.h_cur.as_ptr(),
                        n_bytes,
                        st,
                    )
                })?;
            } else if v.pass + 1 == eff_passes && self.loop_cfg.alpha < 1.0 {
                if self.loop_cfg.adaptive_blend {
                    check(unsafe {
                        ffi::barbatos_qwen4_loop_adaptive_blend_f32(
                            self.scratch.h_pass0.as_ptr() as *const f32,
                            self.scratch.h_cur.as_mut_ptr() as *mut f32,
                            self.scratch.loop_drift.as_mut_ptr() as *mut f32,
                            rows_i,
                            h_dim,
                            hc_c,
                            self.loop_cfg.alpha,
                            st,
                        )
                    })?;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_loop_exit_blend_f32(
                            self.scratch.h_pass0.as_ptr() as *const f32,
                            self.scratch.h_cur.as_mut_ptr() as *mut f32,
                            rows_i * hc_dim,
                            self.loop_cfg.alpha,
                            st,
                        )
                    })?;
                }
            }
        }
        prof.lap(ProfBucket::V4, &self.stream)?;

        // Capture post-layer DFlash2 target hidden-state tap (`OutputHc` or `HcMean` modes)
        if let Some((ti, mode)) = post_layer_tap {
            match mode {
                Qwen4TapMode::OutputHc => {
                    Self::run_hc_pre(
                        g,
                        &mut self.scratch,
                        &self.stream,
                        &self.weights.output_hc,
                        rows_i,
                        false,
                        false,
                    )?;
                    if let Some(ref mut df2) = self.dflash2 {
                        let tap_row_off = ctx.mixed_prefill_rows;
                        let tap_rows = rows - tap_row_off;
                        let dst = df2.tap_slot_ptr(ti) as *mut std::ffi::c_void;
                        let src = unsafe {
                            (self.scratch.branch_in.as_ptr() as *const f32)
                                .add(tap_row_off * QDF2_WIDTH)
                                as *const std::ffi::c_void
                        };
                        let bytes = tap_rows * QDF2_WIDTH * 4;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(dst, src, bytes, st)
                        })?;
                    }
                }
                Qwen4TapMode::HcMean => {
                    if let Some(ref mut df2) = self.dflash2 {
                        let tap_row_off = ctx.mixed_prefill_rows;
                        let tap_rows = (rows - tap_row_off) as i32;
                        let dst = df2.tap_slot_ptr(ti);
                        let src = unsafe {
                            (self.scratch.h_cur.as_ptr() as *const f32)
                                .add(tap_row_off * (hc_c as usize) * (h_dim as usize))
                        };
                        check(unsafe {
                            ffi::barbatos_qwen4_hc_mean_f32(
                                src,
                                dst,
                                tap_rows,
                                h_dim,
                                hc_c,
                                st,
                            )
                        })?;
                    }
                }
                Qwen4TapMode::NextAttnHc => {}
            }
        }
        Ok(())
    }

    fn run_lm_head_and_verify(
        &mut self,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        next_hc_normed: bool,
        prof: &mut ForwardProf,
    ) -> Result<()> {
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let hc_dim = ctx.hc_dim;
        let is_batch = ctx.is_batch;
        let is_batch_spec = ctx.is_batch_spec;
        let mixed_p = ctx.mixed_prefill_rows;
        let compute_last_logits = ctx.compute_last_logits;
        let capture_spec_snaps = ctx.capture_spec_snaps;
        let topk_in_stream = ctx.topk_in_stream;
        let st = self.stream.raw();
        if (is_batch || mixed_p > 0) && compute_last_logits {
            // Batched multi-slot continuous-batching OR mixed piggyback head:
            // for Mixed, slice ONLY the `B` decode rows `[mixed_p..rows]` so we never waste
            // `lm_head` FLOPs on intermediate prefill rows!
            let dec_rows = rows - mixed_p;
            let dec_rows_i = dec_rows as i32;
            let dec_h_cur_ptr = unsafe {
                (self.scratch.h_cur.as_ptr() as *const f32).add(mixed_p * (hc_dim as usize))
            };
            let has_fast_out =
                self.weights.output_q8_soa.is_some() || self.weights.output_nvfp4.is_some();
            let need_fp32_out = self.weights.output_nvfp4.is_some();
            let out_q8_multi = dec_rows >= 1
                && (dec_rows <= QWEN4_MAX_BATCH_DECODE || ctx.fast.decode64)
                && hc_c == 4
                && (h_dim & 31) == 0
                && g.hc_lowrank == 256
                && has_fast_out
                && self.weights.output_hc.down_q8_soa.is_some()
                && self.weights.output_hc.up_q8_soa.is_some();
            if out_q8_multi {
                let hc = &self.weights.output_hc;
                let lr = g.hc_lowrank as i32;
                if !next_hc_normed || mixed_p > 0 {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
                            dec_h_cur_ptr,
                            hc.norm.as_ptr() as *const f32,
                            self.scratch.h_norm.as_mut_ptr() as *mut f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            dec_rows_i,
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
                if ctx.fast.decode64 {
                    super::verify_dispatch::project_multi_hc(
                        ctx.fast,
                        &mut self.scratch,
                        &self.stream,
                        hc,
                        dec_rows,
                        dec_rows_i,
                        h_dim,
                        hc_c,
                        hc_dim,
                        false,
                        need_fp32_out,
                    )?;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                            hc.down_q8_soa.as_ref().unwrap().as_ptr(),
                            std::ptr::null(),
                            self.scratch.q8_act.as_ptr(),
                            self.scratch.h_norm.as_ptr() as *const f32,
                            self.scratch.hc_z.as_mut_ptr() as *mut f32,
                            self.scratch.hc_inj.as_mut_ptr() as *mut f32,
                            dec_rows_i,
                            lr,
                            hc_dim,
                            hc_c,
                            st,
                        )
                    })?;
                    let mixed_dst = if need_fp32_out {
                        self.scratch.branch_in.as_mut_ptr() as *mut f32
                    } else {
                        std::ptr::null_mut()
                    };
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                            hc.up_q8_soa.as_ref().unwrap().as_ptr(),
                            self.scratch.hc_z.as_ptr() as *const f32,
                            self.scratch.h_norm.as_ptr() as *const f32,
                            mixed_dst,
                            self.scratch.q8_act.as_mut_ptr(),
                            dec_rows_i,
                            h_dim,
                            lr,
                            st,
                        )
                    })?;
                }
            } else {
                if mixed_p > 0 {
                    let dec_bytes = dec_rows * (hc_dim as usize) * 4;
                    if mixed_p >= dec_rows {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.h_cur.as_mut_ptr(),
                                dec_h_cur_ptr as *const std::ffi::c_void,
                                dec_bytes,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.qkv_buf.as_mut_ptr(),
                                dec_h_cur_ptr as *const std::ffi::c_void,
                                dec_bytes,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.h_cur.as_mut_ptr(),
                                self.scratch.qkv_buf.as_ptr(),
                                dec_bytes,
                                st,
                            )
                        })?;
                    }
                }
                Self::run_hc_pre(
                    g,
                    &mut self.scratch,
                    &self.stream,
                    &self.weights.output_hc,
                    dec_rows_i,
                    false,
                    next_hc_normed && mixed_p == 0,
                )?;
            }
            prof.lap(ProfBucket::Hc, &self.stream)?;
            if let Some(ref out_nv) = self.weights.output_nvfp4 {
                if out_q8_multi && dec_rows <= 3 {
                    nvfp4_dense_dispatch_q8_1(
                        out_nv,
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                        dec_rows_i,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        self.scratch.moe_scratch_aux.bytes(),
                        st,
                    )?;
                } else {
                    nvfp4_dense_dispatch(
                        out_nv,
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                        dec_rows_i,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        self.scratch.moe_scratch_aux.bytes(),
                        st,
                    )?;
                }
            } else if let Some(ref out_q8) = self.weights.output_q8_soa {
                if !out_q8_multi {
                    check(unsafe {
                        ffi::barbatos_quantize_q8_1_f32(
                            self.scratch.branch_in.as_ptr() as *const f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            dec_rows_i,
                            h_dim,
                            st,
                        )
                    })?;
                }
                let lm_route = super::verify_dispatch::lm_head_route(
                    cfg!(target_os = "linux"),
                    ctx.fast.gemm,
                    ctx.fast.decode64,
                    dec_rows,
                    h_dim as usize,
                    g.n_vocab,
                );
                super::verify_dispatch::launch_verify_lm_head(
                    lm_route,
                    out_q8.as_ptr(),
                    self.scratch.q8_act.as_ptr(),
                    self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                    dec_rows_i,
                    g.n_vocab as i32,
                    h_dim,
                    st,
                )?;
            } else if let Some(ref out_bf) = self.weights.output {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        out_bf.as_ptr() as *const u16,
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                        dec_rows_i,
                        g.n_vocab as i32,
                        h_dim,
                        st,
                    )
                })?;
            }
            prof.lap(ProfBucket::Lm, &self.stream)?;
        } else if capture_spec_snaps
            && ((ctx.is_tree_spec && self.tree_spec.is_some())
                || (is_batch_spec && self.batch_spec.is_some())
                || (!is_batch_spec && self.spec_snap.is_some()))
        {
            // Batched verification head (single-lane K<=8, multi-lane B*K<=48, OR MixedSpec
            // slicing ONLY the `B*K` decode verify rows `[mixed_p..rows]`): fused multi-row
            // output_hc -> Q8_1, ONE batched lm_head GEMM, + GPU penalties & top-k/top-p sampling!
            let dec_rows = rows - mixed_p;
            let dec_rows_i = dec_rows as i32;
            let dec_h_cur_ptr = unsafe {
                (self.scratch.h_cur.as_ptr() as *const f32).add(mixed_p * (hc_dim as usize))
            };
            let has_fast_out =
                self.weights.output_q8_soa.is_some() || self.weights.output_nvfp4.is_some();
            let need_fp32_out = self.weights.output_nvfp4.is_some();
            let out_q8_multi = dec_rows >= 2
                && (dec_rows <= QWEN4_MAX_BATCH_DECODE || ctx.fast.head || ctx.fast.decode64)
                && hc_c == 4
                && (h_dim & 31) == 0
                && g.hc_lowrank == 256
                && has_fast_out
                && self.weights.output_hc.down_q8_soa.is_some()
                && self.weights.output_hc.up_q8_soa.is_some();
            if out_q8_multi {
                let hc = &self.weights.output_hc;
                if !next_hc_normed || mixed_p > 0 {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
                            dec_h_cur_ptr,
                            hc.norm.as_ptr() as *const f32,
                            self.scratch.h_norm.as_mut_ptr() as *mut f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            dec_rows_i,
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
                super::verify_dispatch::project_multi_hc(
                    ctx.fast,
                    &mut self.scratch,
                    &self.stream,
                    hc,
                    dec_rows,
                    dec_rows_i,
                    ctx.h_dim,
                    ctx.hc_c,
                    ctx.hc_dim,
                    false,
                    need_fp32_out,
                )?;
            } else {
                if mixed_p > 0 {
                    let dec_bytes = dec_rows * (hc_dim as usize) * 4;
                    if mixed_p >= dec_rows {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.h_cur.as_mut_ptr(),
                                dec_h_cur_ptr as *const std::ffi::c_void,
                                dec_bytes,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.qkv_buf.as_mut_ptr(),
                                dec_h_cur_ptr as *const std::ffi::c_void,
                                dec_bytes,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.h_cur.as_mut_ptr(),
                                self.scratch.qkv_buf.as_ptr(),
                                dec_bytes,
                                st,
                            )
                        })?;
                    }
                }
                Self::run_hc_pre(
                    g,
                    &mut self.scratch,
                    &self.stream,
                    &self.weights.output_hc,
                    dec_rows_i,
                    false,
                    next_hc_normed && mixed_p == 0,
                )?;
            }
            prof.lap(ProfBucket::Hc, &self.stream)?;
            let (vlogits_ptr, vargmax_ptr) = if ctx.is_tree_spec {
                let ts = self.tree_spec.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("Qwen4 verify head: tree_spec scratch is missing")
                })?;
                (
                    ts.verify_logits.as_mut_ptr() as *mut f32,
                    ts.verify_argmax.as_mut_ptr() as *mut i32,
                )
            } else if is_batch_spec {
                let bsnap = self.batch_spec.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("Qwen4 verify head: batch_spec scratch is missing")
                })?;
                (
                    bsnap.verify_logits.as_mut_ptr() as *mut f32,
                    bsnap.verify_argmax.as_mut_ptr() as *mut i32,
                )
            } else {
                let snap = self.spec_snap.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("Qwen4 verify head: spec_snap scratch is missing")
                })?;
                (
                    snap.verify_logits.as_mut_ptr() as *mut f32,
                    snap.verify_argmax.as_mut_ptr() as *mut i32,
                )
            };
            if let Some(ref out_nv) = self.weights.output_nvfp4 {
                if out_q8_multi && dec_rows <= 3 {
                    nvfp4_dense_dispatch_q8_1(
                        out_nv,
                        self.scratch.q8_act.as_ptr(),
                        vlogits_ptr,
                        dec_rows_i,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        self.scratch.moe_scratch_aux.bytes(),
                        st,
                    )?;
                } else {
                    nvfp4_dense_dispatch(
                        out_nv,
                        self.scratch.branch_in.as_ptr() as *const f32,
                        vlogits_ptr,
                        dec_rows_i,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        self.scratch.moe_scratch_aux.bytes(),
                        st,
                    )?;
                }
            } else if let Some(ref out_q8) = self.weights.output_q8_soa {
                if !out_q8_multi {
                    check(unsafe {
                        ffi::barbatos_quantize_q8_1_f32(
                            self.scratch.branch_in.as_ptr() as *const f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            dec_rows_i,
                            h_dim,
                            st,
                        )
                    })?;
                }
                let route = super::verify_dispatch::lm_head_route(
                    cfg!(target_os = "linux"),
                    ctx.fast.gemm,
                    ctx.fast.decode64,
                    dec_rows,
                    h_dim as usize,
                    g.n_vocab,
                );
                super::verify_dispatch::launch_verify_lm_head(
                    route,
                    out_q8.as_ptr(),
                    self.scratch.q8_act.as_ptr(),
                    vlogits_ptr,
                    dec_rows_i,
                    g.n_vocab as i32,
                    h_dim,
                    st,
                )?;
            } else if let Some(ref out_bf) = self.weights.output {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        out_bf.as_ptr() as *const u16,
                        self.scratch.branch_in.as_ptr() as *const f32,
                        vlogits_ptr,
                        dec_rows_i,
                        g.n_vocab as i32,
                        h_dim,
                        st,
                    )
                })?;
            }
            // Skip redundant 4-launch `barbatos_sample_topkp_f32` when exact speculative rejection
            // sampling (`barbatos_spec_reject_verify_f32`) consumes verify logits directly!
            if ctx.skip_verify_sample_topkp {
                check(unsafe {
                    ffi::barbatos_apply_penalties_f32(
                        vlogits_ptr,
                        dec_rows_i,
                        g.n_vocab as i32,
                        self.scratch.pen_descs_dev.as_ptr(),
                        self.scratch.pen_ids_dev.as_ptr() as *const i32,
                        self.scratch.pen_counts_dev.as_ptr() as *const u16,
                        st,
                    )
                })?;
            } else {
                self.apply_penalties_and_sample_topkp(
                    vlogits_ptr,
                    vargmax_ptr,
                    dec_rows_i,
                    g.n_vocab as i32,
                    st,
                )?;
            }
            prof.lap(ProfBucket::Lm, &self.stream)?;
        } else if compute_last_logits {
            // Collapse 4 HC streams via `output_hc` for ONLY the final token row (`rows - 1`) -> direct Q8_1!
            let out_q8_ready = hc_c == 4
                && (h_dim & 31) == 0
                && g.hc_lowrank == 256
                && (self.weights.output_q8_soa.is_some() || self.weights.output_nvfp4.is_some())
                && self.weights.output_hc.down_q8_soa.is_some()
                && self.weights.output_hc.up_q8_soa.is_some();
            let last_h_ptr = if out_q8_ready {
                let hc = &self.weights.output_hc;
                let lr = g.hc_lowrank as i32;
                let last_hc_cur = unsafe {
                    (self.scratch.h_cur.as_ptr() as *const f32).add((rows - 1) * (hc_dim as usize))
                };
                if !(rows == 1 && next_hc_normed) {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32(
                            last_hc_cur,
                            hc.norm.as_ptr() as *const f32,
                            self.scratch.h_norm.as_mut_ptr() as *mut f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
                check(unsafe {
                    ffi::barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
                        hc.down_q8_soa.as_ref().unwrap().as_ptr(),
                        std::ptr::null(),
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.h_norm.as_ptr() as *const f32,
                        self.scratch.hc_z.as_mut_ptr() as *mut f32,
                        self.scratch.hc_inj.as_mut_ptr() as *mut f32,
                        lr,
                        hc_dim,
                        hc_c,
                        st,
                    )
                })?;
                let last_branch_dst = unsafe {
                    (self.scratch.branch_in.as_mut_ptr() as *mut f32).add((rows - 1) * g.n_embd)
                };
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_q8_1row_f32(
                        hc.up_q8_soa.as_ref().unwrap().as_ptr(),
                        self.scratch.hc_z.as_ptr() as *const f32,
                        self.scratch.h_norm.as_ptr() as *const f32,
                        last_branch_dst,
                        self.scratch.q8_act.as_mut_ptr(),
                        h_dim,
                        lr,
                        st,
                    )
                })?;
                last_branch_dst as *const f32
            } else {
                Self::run_hc_pre(
                    g,
                    &mut self.scratch,
                    &self.stream,
                    &self.weights.output_hc,
                    rows_i,
                    false,
                    false,
                )?;
                unsafe {
                    (self.scratch.branch_in.as_ptr() as *const f32).add((rows - 1) * g.n_embd)
                }
            };
            prof.lap(ProfBucket::Hc, &self.stream)?;
            // Compute logits for the final token row only (`rows - 1`)
            if let Some(ref out_nv) = self.weights.output_nvfp4 {
                if out_q8_ready {
                    nvfp4_dense_dispatch_q8_1(
                        out_nv,
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.logits.as_mut_ptr() as *mut f32,
                        1,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        self.scratch.moe_scratch_aux.bytes(),
                        st,
                    )?;
                } else {
                    nvfp4_dense_dispatch(
                        out_nv,
                        last_h_ptr,
                        self.scratch.logits.as_mut_ptr() as *mut f32,
                        1,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        self.scratch.moe_scratch_aux.bytes(),
                        st,
                    )?;
                }
            } else if let Some(ref out_q8) = self.weights.output_q8_soa {
                if !out_q8_ready {
                    check(unsafe {
                        ffi::barbatos_quantize_q8_1_f32(
                            last_h_ptr,
                            self.scratch.q8_act.as_mut_ptr(),
                            1,
                            h_dim,
                            st,
                        )
                    })?;
                }
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        out_q8.as_ptr(),
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.logits.as_mut_ptr() as *mut f32,
                        1,
                        g.n_vocab as i32,
                        h_dim,
                        st,
                    )
                })?;
            } else if let Some(ref out_bf) = self.weights.output {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        out_bf.as_ptr() as *const u16,
                        last_h_ptr,
                        self.scratch.logits.as_mut_ptr() as *mut f32,
                        1,
                        g.n_vocab as i32,
                        h_dim,
                        st,
                    )
                })?;
            }
            prof.lap(ProfBucket::Lm, &self.stream)?;
            if let Some(k) = topk_in_stream {
                check(unsafe {
                    ffi::barbatos_topk_logits_f32(
                        self.scratch.logits.as_ptr() as *const f32,
                        self.scratch.topk_ids.as_mut_ptr() as *mut i32,
                        self.scratch.topk_probs.as_mut_ptr() as *mut f32,
                        self.scratch.topk_entropy.as_mut_ptr() as *mut f32,
                        self.scratch.topk_margin.as_mut_ptr() as *mut f32,
                        1,
                        g.n_vocab as i32,
                        k as i32,
                        st,
                    )
                })?;
            }
        }
        Ok(())
    }


    pub fn forward_tokens_logits(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
    ) -> Result<Vec<f32>> {
        self.validate_tokens(tokens, false)?;
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(self.max_exec_rows);
            let is_last = off + take == tokens.len();
            let capture_taps = (tokens.len() - (off + take)) < QDF2_RING_CAP;
            self.forward_chunk_with_taps(slot, &tokens[off..off + take], is_last, capture_taps)?;
            off += take;
        }
        let n_vocab = self.weights.geometry.n_vocab;
        let mut host = vec![0.0f32; n_vocab];
        let bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, n_vocab * 4) };
        self.scratch
            .logits
            .copy_to_host_async(bytes, &self.stream)?;
        self.stream.sync()?;
        Ok(host)
    }

    /// Forward token sequence and extract GPU Top-K ($K \le 64$) + Shannon entropy + top-2 margin
    /// in `<2 µs` (zero full-vocab D2H transfer!), plus optional final hidden state `[2048]`.
    pub fn forward_tokens_topk(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        k: usize,
        capture_hidden: bool,
    ) -> Result<TopKLogitSummary> {
        self.validate_tokens(tokens, false)?;
        let k = k.clamp(1, 64);
        static DISABLE_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static PREFILL_CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let disable_graph = *DISABLE_GRAPH.get_or_init(|| {
            match std::env::var("BARBATOS_QWEN4_DISABLE_GRAPH") {
                Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
                Err(_) => !barbatos_cuda_sys::backend_caps().supports_graphs,
            }
        });
        if tokens.len() == 1
            && !capture_hidden
            && self.spec_method != SpecMethod::Dflash2
            && !disable_graph
        {
            return self.forward_one_token_topk_graph(slot, tokens[0], k);
        }
        let chunk_cap = (*PREFILL_CHUNK.get_or_init(|| {
            std::env::var("BARBATOS_QWEN4_PREFILL_CHUNK")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| v >= 1 && v <= QWEN4_MAX_EXEC_ROWS)
                .unwrap_or(QWEN4_MAX_EXEC_ROWS)
        }))
        .min(self.max_exec_rows);
        let mut off = 0usize;
        let mut last_rows = 1usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(chunk_cap);
            let is_last = off + take == tokens.len();
            let capture_taps = (tokens.len() - (off + take)) < QDF2_RING_CAP;
            self.forward_chunk_with_taps(slot, &tokens[off..off + take], is_last, capture_taps)?;
            last_rows = take;
            off += take;
        }
        let st = self.stream.raw();
        check(unsafe {
            ffi::barbatos_topk_logits_f32(
                self.scratch.logits.as_ptr() as *const f32,
                self.scratch.topk_ids.as_mut_ptr() as *mut i32,
                self.scratch.topk_probs.as_mut_ptr() as *mut f32,
                self.scratch.topk_entropy.as_mut_ptr() as *mut f32,
                self.scratch.topk_margin.as_mut_ptr() as *mut f32,
                1,
                self.weights.geometry.n_vocab as i32,
                k as i32,
                st,
            )
        })?;
        let mut ids_i32 = vec![0i32; k];
        let mut probs = vec![0.0f32; k];
        let mut ent = [0.0f32; 1];
        let mut mar = [0.0f32; 1];
        unsafe {
            self.scratch.topk_ids.copy_to_host_async(
                std::slice::from_raw_parts_mut(ids_i32.as_mut_ptr() as *mut u8, k * 4),
                &self.stream,
            )?;
            self.scratch.topk_probs.copy_to_host_async(
                std::slice::from_raw_parts_mut(probs.as_mut_ptr() as *mut u8, k * 4),
                &self.stream,
            )?;
            self.scratch.topk_entropy.copy_to_host_async(
                std::slice::from_raw_parts_mut(ent.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
            self.scratch.topk_margin.copy_to_host_async(
                std::slice::from_raw_parts_mut(mar.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
        }
        let hidden_state = if capture_hidden {
            let h_dim = self.weights.geometry.n_embd;
            let mut h = vec![0.0f32; h_dim];
            unsafe {
                let src = (self.scratch.branch_in.as_ptr() as *const f32)
                    .add((last_rows - 1) * h_dim)
                    as *const std::ffi::c_void;
                check(ffi::barbatos_cuda_memcpy_d2h_async(
                    h.as_mut_ptr() as *mut std::ffi::c_void,
                    src,
                    h_dim * 4,
                    st,
                ))?;
            }
            Some(h)
        } else {
            None
        };
        let eff_passes = self.effective_passes();
        let mean_drift = if eff_passes > 1
            && self.loop_cfg.adaptive_blend
            && self.loop_cfg.alpha < 1.0
        {
            let mut drift4 = [0.0f32; 4];
            let off = (last_rows - 1) * 4;
            unsafe {
                let src = (self.scratch.loop_drift.as_ptr() as *const f32).add(off)
                    as *const std::ffi::c_void;
                check(ffi::barbatos_cuda_memcpy_d2h_async(
                    drift4.as_mut_ptr() as *mut std::ffi::c_void,
                    src,
                    16,
                    st,
                ))?;
            }
            self.stream.sync()?;
            (drift4[0] + drift4[1] + drift4[2] + drift4[3]) * 0.25
        } else {
            self.stream.sync()?;
            0.0
        };
        Ok(TopKLogitSummary {
            token_ids: ids_i32.into_iter().map(|x| x.max(0) as u32).collect(),
            probs,
            entropy: ent[0],
            margin: mar[0],
            loop_drift: mean_drift,
            hidden_state,
        })
    }

    /// Commit (or roll back) `slot` recurrent states (GDN SSM via 1-launch GPU replay of `gdn_log_all`,
    /// plus 1-launch GPU GDN conv1d rollback & PLE conv1d rollback when `rollback_conv_ple` is true).


    /// Forward `tokens` on a single slot and sample the next token on GPU using exact
    /// `temperature + min_p + top_k + top_p` (`barbatos_sample_topkp_f32`).
    pub fn forward_tokens_sampled(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        sampling: Qwen4SamplingParams,
    ) -> Result<u32> {
        self.forward_tokens_sampled_with_overlay(slot, tokens, sampling, None)
    }

    /// Forward `tokens` on a single slot with an immutable per-call RSI overlay handle and sample next token on GPU.
    pub fn forward_tokens_sampled_with_overlay(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        sampling: Qwen4SamplingParams,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<u32> {
        let (tok, _) = self.forward_tokens_sampled_with_overlay_and_topk(
            slot, tokens, sampling, overlay, None,
        )?;
        Ok(tok)
    }

    /// Forward `tokens` on a single slot, sample the next token on GPU, and optionally extract
    /// exact full-vocab GPU Top-K (`K <= 64`) softmax probabilities + Shannon entropy + top-2 margin
    /// from the same hot `scratch.logits` buffer (`<2 us` extra GPU work).
    pub fn forward_tokens_sampled_with_overlay_and_topk(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        sampling: Qwen4SamplingParams,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
        top_k_logprobs: Option<usize>,
    ) -> Result<(u32, Option<TopKLogitSummary>)> {
        self.validate_tokens(tokens, false)?;
        let clamped_k = top_k_logprobs.map(|k| k.clamp(1, 64));
        if tokens.len() == 1 && clamped_k.is_none() {
            let tok = self.forward_one_token_sampled_graph(slot, tokens[0], sampling, overlay)?;
            return Ok((tok, None));
        }
        if sampling.temperature <= 0.0
            && !sampling.has_logit_modifiers()
            && tokens.len() == 1
            && self.spec_method != SpecMethod::Dflash2
            && overlay.is_none()
            && self.active_overlay.is_none()
        {
            let k = clamped_k.unwrap_or(1);
            let summary = self.forward_tokens_topk(slot, tokens, k, false)?;
            let tok = summary
                .token_ids
                .first()
                .copied()
                .unwrap_or(slot.eos_token_id);
            return Ok((tok, clamped_k.map(|_| summary)));
        }
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(self.max_exec_rows);
            let is_last = off + take == tokens.len();
            let capture_taps = (tokens.len() - (off + take)) < QDF2_RING_CAP;
            self.forward_chunk_with_taps_and_overlay(
                slot,
                &tokens[off..off + take],
                is_last,
                capture_taps,
                overlay,
            )?;
            off += take;
        }
        let p = Self::make_sample_param_gpu(sampling, slot.pos as u64, false);
        unsafe {
            self.scratch.sample_params_dev.copy_from_host_async(
                std::slice::from_raw_parts(
                    &p as *const SampleTopKpParamsGpu as *const u8,
                    std::mem::size_of::<SampleTopKpParamsGpu>(),
                ),
                &self.stream,
            )?;
        }
        self.stage_penalties_for_single_slot(slot, sampling, 1)?;
        self.apply_penalties_and_sample_single_logits(
            self.weights.geometry.n_vocab as i32,
            self.stream.raw(),
        )?;
        let mut out_id = [0i32; 1];
        unsafe {
            self.scratch.sample_out_ids.copy_to_host_async(
                std::slice::from_raw_parts_mut(out_id.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
        }
        let summary_opt = if let Some(k) = clamped_k {
            check(unsafe {
                ffi::barbatos_topk_logits_f32(
                    self.scratch.logits.as_ptr() as *const f32,
                    self.scratch.topk_ids.as_mut_ptr() as *mut i32,
                    self.scratch.topk_probs.as_mut_ptr() as *mut f32,
                    self.scratch.topk_entropy.as_mut_ptr() as *mut f32,
                    self.scratch.topk_margin.as_mut_ptr() as *mut f32,
                    1,
                    self.weights.geometry.n_vocab as i32,
                    k as i32,
                    self.stream.raw(),
                )
            })?;
            let mut ids_i32 = vec![0i32; k];
            let mut probs = vec![0.0f32; k];
            let mut ent = [0.0f32; 1];
            let mut mar = [0.0f32; 1];
            unsafe {
                self.scratch.topk_ids.copy_to_host_async(
                    std::slice::from_raw_parts_mut(ids_i32.as_mut_ptr() as *mut u8, k * 4),
                    &self.stream,
                )?;
                self.scratch.topk_probs.copy_to_host_async(
                    std::slice::from_raw_parts_mut(probs.as_mut_ptr() as *mut u8, k * 4),
                    &self.stream,
                )?;
                self.scratch.topk_entropy.copy_to_host_async(
                    std::slice::from_raw_parts_mut(ent.as_mut_ptr() as *mut u8, 4),
                    &self.stream,
                )?;
                self.scratch.topk_margin.copy_to_host_async(
                    std::slice::from_raw_parts_mut(mar.as_mut_ptr() as *mut u8, 4),
                    &self.stream,
                )?;
            }
            self.stream.sync()?;
            Some(TopKLogitSummary {
                token_ids: ids_i32.into_iter().map(|x| x.max(0) as u32).collect(),
                probs,
                entropy: ent[0],
                margin: mar[0],
                loop_drift: 0.0,
                hidden_state: None,
            })
        } else {
            self.stream.sync()?;
            None
        };
        Ok((out_id[0].max(0) as u32, summary_opt))
    }

    /// Run the GPU top-k kernel over the CURRENT `scratch.logits` last
    /// row and copy the summary to host. Tail helper for the vision
    /// sampled entry below; the text paths keep their own inlined
    /// versions. `hidden_state` / `loop_drift` are not produced here.
    fn topk_summary_from_logits(&mut self, k: usize) -> Result<TopKLogitSummary> {
        let k = k.clamp(1, 64);
        let st = self.stream.raw();
        check(unsafe {
            ffi::barbatos_topk_logits_f32(
                self.scratch.logits.as_ptr() as *const f32,
                self.scratch.topk_ids.as_mut_ptr() as *mut i32,
                self.scratch.topk_probs.as_mut_ptr() as *mut f32,
                self.scratch.topk_entropy.as_mut_ptr() as *mut f32,
                self.scratch.topk_margin.as_mut_ptr() as *mut f32,
                1,
                self.weights.geometry.n_vocab as i32,
                k as i32,
                st,
            )
        })?;
        let mut ids_i32 = vec![0i32; k];
        let mut probs = vec![0.0f32; k];
        let mut ent = [0.0f32; 1];
        let mut mar = [0.0f32; 1];
        unsafe {
            self.scratch.topk_ids.copy_to_host_async(
                std::slice::from_raw_parts_mut(ids_i32.as_mut_ptr() as *mut u8, k * 4),
                &self.stream,
            )?;
            self.scratch.topk_probs.copy_to_host_async(
                std::slice::from_raw_parts_mut(probs.as_mut_ptr() as *mut u8, k * 4),
                &self.stream,
            )?;
            self.scratch.topk_entropy.copy_to_host_async(
                std::slice::from_raw_parts_mut(ent.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
            self.scratch.topk_margin.copy_to_host_async(
                std::slice::from_raw_parts_mut(mar.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
        }
        self.stream.sync()?;
        Ok(TopKLogitSummary {
            token_ids: ids_i32.into_iter().map(|x| x.max(0) as u32).collect(),
            probs,
            entropy: ent[0],
            margin: mar[0],
            loop_drift: 0.0,
            hidden_state: None,
        })
    }

    /// Vision counterpart of `forward_tokens_sampled_with_overlay_and_topk`
    /// (Phase 6): chunks `tokens` through `forward_chunk_with_vision`
    /// (per-chunk vision sub-bundles via `VisionChunkCursor`), then
    /// produces the first generated token from the final logits — GPU
    /// top-k when greedy (temperature <= 0 and no logit modifiers), the
    /// exact penalty + top-k/p sampler otherwise. RSI overlays and
    /// DFlash2 tap capture are not combined with vision prefill in
    /// Phase 6 (taps are a text-path mechanism; see
    /// `forward_chunk_with_vision`).
    pub fn forward_tokens_sampled_with_vision_and_topk(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        sampling: Qwen4SamplingParams,
        vision: Option<&Qwen4VisionEmbeddings>,
        top_k_logprobs: Option<usize>,
    ) -> Result<(u32, Option<TopKLogitSummary>)> {
        self.validate_tokens(tokens, false)?;
        let image_token_id = self.weights.geometry.image_token_id.map(|id| id as u32);
        validate_vision_splice(tokens, image_token_id, self.weights.geometry.n_embd, vision)?;
        let clamped_k = top_k_logprobs.map(|k| k.clamp(1, 64));
        let mut cursor = vision.map(|v| VisionChunkCursor::new(v, image_token_id));
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(self.max_exec_rows);
            let is_last = off + take == tokens.len();
            let chunk = &tokens[off..off + take];
            let sub = match cursor.as_mut() {
                Some(c) => c.take_for(chunk)?,
                None => None,
            };
            self.forward_chunk_with_vision(slot, chunk, is_last, sub.as_ref())?;
            off += take;
        }
        if let Some(c) = cursor {
            c.finish()?;
        }

        if sampling.temperature <= 0.0 && !sampling.has_logit_modifiers() {
            let k = clamped_k.unwrap_or(8);
            let summary = self.topk_summary_from_logits(k)?;
            let tok = summary
                .token_ids
                .first()
                .copied()
                .unwrap_or(slot.eos_token_id);
            return Ok((tok, clamped_k.map(|_| summary)));
        }

        let p = Self::make_sample_param_gpu(sampling, slot.pos as u64, false);
        unsafe {
            self.scratch.sample_params_dev.copy_from_host_async(
                std::slice::from_raw_parts(
                    &p as *const SampleTopKpParamsGpu as *const u8,
                    std::mem::size_of::<SampleTopKpParamsGpu>(),
                ),
                &self.stream,
            )?;
        }
        self.stage_penalties_for_single_slot(slot, sampling, 1)?;
        self.apply_penalties_and_sample_single_logits(
            self.weights.geometry.n_vocab as i32,
            self.stream.raw(),
        )?;
        let mut out_id = [0i32; 1];
        unsafe {
            self.scratch.sample_out_ids.copy_to_host_async(
                std::slice::from_raw_parts_mut(out_id.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
        }
        let summary_opt = if let Some(k) = clamped_k {
            Some(self.topk_summary_from_logits(k)?)
        } else {
            self.stream.sync()?;
            None
        };
        Ok((out_id[0].max(0) as u32, summary_opt))
    }
}

#[cfg(test)]
mod graphed_piggyback_tests {
    use super::{
        classify_mixed_qsa_regime, is_graphed_piggyback_bucket, should_fuse_last_layer_output_hc,
        ProfPhase, ProfPhaseBucket, PROF_BUCKET_COUNT,
    };

    #[test]
    fn last_layer_output_hc_fusion_enables_batch_decode_up_to_128() {
        // Single decode (rows=1) with compute_last_logits -> fuse!
        assert!(should_fuse_last_layer_output_hc(
            false, 0, true, false, 1, true, true
        ));
        // Batch decode B=2..=128 with output_q8_soa -> fuse!
        for b in [2usize, 4, 8, 16, 32, 48, 64, 96, 128] {
            assert!(
                should_fuse_last_layer_output_hc(false, 0, true, true, b, true, true),
                "Batch B={b} should fuse L39 output_hc"
            );
        }
        // Batch > 128 or missing output_q8_soa -> do not fuse multi-row batch.
        assert!(!should_fuse_last_layer_output_hc(
            false, 0, true, true, 129, true, true
        ));
        assert!(!should_fuse_last_layer_output_hc(
            false, 0, true, true, 128, false, true
        ));
        // Single prefill (rows=128, !is_batch, !capture_spec_snaps) -> only computes row rows-1, must NOT fuse all rows!
        assert!(!should_fuse_last_layer_output_hc(
            false, 0, true, false, 128, true, true
        ));
        // Spec verify (capture_spec_snaps, mixed_p=0) -> fuse!
        assert!(should_fuse_last_layer_output_hc(
            true, 0, false, false, 32, true, true
        ));
        // MixedSpec (mixed_p > 0) -> run_lm_head_and_verify slices [mixed_p..rows], do not waste norm pass!
        assert!(!should_fuse_last_layer_output_hc(
            true, 16, false, false, 32, true, true
        ));
        // Missing output_hc Q8 weights -> never fuse.
        assert!(!should_fuse_last_layer_output_hc(
            false, 0, true, true, 128, true, false
        ));
    }

    #[test]
    fn wave3_env_gates_default_enabled() {
        // Default ON for opt-out Wave 3 gates (unless explicitly set to 0/false in env).
        assert!(super::fused_moe_router_enabled());
        assert!(super::fused_pen_argmax_enabled());
    }

    #[test]
    fn graphed_piggyback_buckets_accept_only_aligned_128_and_256() {
        for b in 1..=24usize {
            assert!(is_graphed_piggyback_bucket(128 - b, b), "M=128 B={b}");
            assert!(is_graphed_piggyback_bucket(256 - b, b), "M=256 B={b}");
        }
        assert!(!is_graphed_piggyback_bucket(0, 128));
        assert!(!is_graphed_piggyback_bucket(8, 120));
        assert!(!is_graphed_piggyback_bucket(128, 0));
        assert!(!is_graphed_piggyback_bucket(60, 4));
        assert!(!is_graphed_piggyback_bucket(120, 7));
        assert!(!is_graphed_piggyback_bucket(120, 9));
        assert!(!is_graphed_piggyback_bucket(240, 15));
        assert!(!is_graphed_piggyback_bucket(500, 12));
    }

    #[test]
    fn classify_mixed_qsa_regime_separates_exact_sparse_and_multiwave_fallback() {
        const MIB_12: usize = 12 * 1024 * 1024;
        const MIB_96: usize = 96 * 1024 * 1024;
        const MIB_4: usize = 4 * 1024 * 1024;

        // Exact causal prefill regime: max_seq <= budget (2048).
        assert_eq!(classify_mixed_qsa_regime(0, 120, 2048, MIB_12), Some(0));
        assert_eq!(classify_mixed_qsa_regime(1928, 120, 2048, MIB_12), Some(0));
        assert_eq!(classify_mixed_qsa_regime(1800, 248, 2048, MIB_12), Some(0));
        assert_eq!(classify_mixed_qsa_regime(0, 120, 2048, MIB_4), Some(0));

        // Sparse 1-wave regime with legacy 12 MiB split scratch.
        assert_eq!(classify_mixed_qsa_regime(2048, 120, 2048, MIB_12), Some(1));
        assert_eq!(classify_mixed_qsa_regime(4096, 248, 2048, MIB_12), Some(1));
        assert_eq!(classify_mixed_qsa_regime(60_000, 248, 2048, MIB_12), Some(1));
        assert_eq!(classify_mixed_qsa_regime(120_000, 120, 2048, MIB_12), Some(1));

        // Ultra-long contexts exceed 12 MiB (fail closed to eager), but fit cleanly in 96 MiB up to 262K!
        assert_eq!(classify_mixed_qsa_regime(100_000, 248, 2048, MIB_12), None);
        assert_eq!(classify_mixed_qsa_regime(200_000, 120, 2048, MIB_12), None);
        assert_eq!(classify_mixed_qsa_regime(100_000, 248, 2048, MIB_96), Some(1));
        assert_eq!(classify_mixed_qsa_regime(200_000, 120, 2048, MIB_96), Some(1));
        assert_eq!(classify_mixed_qsa_regime(261_888, 255, 2048, MIB_96), Some(1));

        // Undersized scratch (< OFF_WORK) fails closed cleanly for sparse mode without underflow.
        assert_eq!(classify_mixed_qsa_regime(4096, 120, 2048, MIB_4), None);
        assert_eq!(classify_mixed_qsa_regime(4096, 120, 2048, 0), None);

        // Invalid / out-of-range shapes fail closed (`None`).
        assert_eq!(classify_mixed_qsa_regime(0, 8, 2048, MIB_96), None);
        assert_eq!(classify_mixed_qsa_regime(0, 2049, 2048, MIB_96), None);
        assert_eq!(classify_mixed_qsa_regime(0, 120, 4, MIB_96), None);
        assert_eq!(classify_mixed_qsa_regime(usize::MAX, 120, 2048, MIB_96), None);
    }

    #[test]
    fn prof_phase_buckets_accumulate_and_roll_every_32_steps() {
        let mut seen = std::collections::HashSet::new();
        for phase in [ProfPhase::Decode, ProfPhase::Prefill, ProfPhase::Mixed] {
            assert!(phase.index() < 3);
            assert!(seen.insert(phase.index()));
            assert!(!phase.label().is_empty());
        }

        let mut b = ProfPhaseBucket::new();
        let sample = [1.0f64; PROF_BUCKET_COUNT];
        for step in 1..32usize {
            assert!(!b.record(step, &sample));
        }
        assert!(b.record(64, &sample));
        assert_eq!(b.steps, 32);
        assert_eq!(b.rows_min, 1);
        assert_eq!(b.rows_max, 64);
        assert!((b.totals[0] - 32.0).abs() < 1e-9);
    }
}
