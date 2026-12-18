//! Qwen4 forward pass stages (embed/PLE, HC, GDN, QSA, MoE, Loop v4, LM head) and chunk entrypoints.
//!
//! Organized into cohesive pipeline-stage submodules:
//! - [`dispatch`]: chunk orchestration (`forward_chunk*`, `forward_chunk_inner`) and post-layer hooks
//! - [`mixed`]: piggyback mixed prefill + decode execution and CUDA-Graphed bucket classification
//! - [`tokens`]: high-level token-stream and vision-spliced entrypoints (`forward_tokens_*`)
//! - [`hc_ple`]: token embedding, vision splicing, PLE prefetch/inject, and Hyper-Connections pre/post
//! - [`gdn`]: Gated DeltaNet linear-attention layer execution
//! - [`qsa`]: Qwen Sparse Attention full-attention layer execution
//! - [`moe`]: 256-expert top-8 MoE + shared expert + HC residual inject
//! - [`lm_head`]: output HC + LM head projection + penalty/sampling kernels
//! - [`prof`]: opt-in CUDA event phase profiling (`BARBATOS_QWEN4_PROFILE=1`)

mod dispatch;
mod gdn;
mod hc_ple;
mod lm_head;
mod mixed;
mod moe;
mod prof;
mod qsa;
mod tokens;

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi};

use crate::qwen4_dflash2::OverlapTapCommitSpec;
use crate::qwen4_weights::Nvfp4DenseMatrix;

use super::vision_splice::Qwen4VisionEmbeddings;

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

/// Borrowed, zero-cost options for [`super::Qwen4Executor::forward_chunk_inner`].
#[derive(Clone, Copy, Default)]
pub(super) struct ForwardChunkOpts<'a> {
    pub compute_last_logits: bool,
    pub use_dpos: bool,
    pub ple_preloaded: bool,
    pub topk_in_stream: Option<usize>,
    pub capture_spec_snaps: bool,
    pub capture_dflash_taps: bool,
    pub overlay: Option<&'a barbatos_rsi::DynamicOverlayHandle>,
    pub vision: Option<&'a Qwen4VisionEmbeddings>,
    pub spec: ForwardSpecOpts,
}

/// Optional async CPU PLE prefetch state handed from `run_embed_and_ple` into `run_ple_layer_inject`.
pub(super) type PlePrefetchHandle = std::thread::JoinHandle<Result<Vec<f32>>>;

#[derive(Default)]
pub(super) struct PlePrefetchState {
    pub inline: Option<Vec<f32>>,
    pub handle: Option<PlePrefetchHandle>,
}

/// Zero-cost per-layer mixer dispatch descriptor for GDN and QSA layers.
#[derive(Clone, Copy)]
pub(super) struct LayerMixerStep {
    pub layer: usize,
    pub mixer_idx: usize,
    pub attn_q8_ready: bool,
}

/// Zero-cost per-layer MoE dispatch descriptor.
#[derive(Clone, Copy)]
pub(super) struct MoeLayerStep<'a> {
    pub layer: usize,
    pub visit_idx: usize,
    pub visits: &'a [barbatos_loader::Qwen4Visit],
    pub ffn_q8_ready: bool,
    pub has_post_layer_tap: bool,
    pub overlay: Option<&'a barbatos_rsi::DynamicOverlayHandle>,
}

/// Opt-out flag for fusing `gdn_conv1d_silu` into `gdn_recurrence` prologue
/// (`Single` K=1, `Batch` B=1..64, `BatchSpec` K=2..8). Default ON; set
/// `BARBATOS_QWEN4_GDN_FUSE_CONV=0` to disable.
#[inline]
fn qwen4_gdn_fuse_conv_enabled() -> bool {
    super::runtime_config::global().gdn_fuse_conv
}

/// Opt-out env gate for Wave 3 fused 1-launch MoE `router + top8_softmax + grouped_prep`
/// (`BARBATOS_QWEN4_FUSED_MOE_ROUTER=1`, default ON).
#[inline]
fn fused_moe_router_enabled() -> bool {
    super::runtime_config::global().fused_moe_router
}

/// Opt-out env gate for Wave 3 fused `apply_penalties + argmax_part`
/// (`BARBATOS_QWEN4_FUSED_PEN_ARGMAX=1`, default ON).
#[inline]
pub(super) fn fused_pen_argmax_enabled() -> bool {
    super::runtime_config::global().fused_pen_argmax
}

/// Dispatch one NVFP4 dense GEMM (`out = W_nvfp4 * x_f32`, FP32 activations).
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
        let need = unsafe { ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes(rows, m.in_dim as i32) };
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
        let need = unsafe { ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes(rows, m.in_dim as i32) };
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

#[cfg(test)]
mod graphed_piggyback_tests {
    use super::hc_ple::should_fuse_last_layer_output_hc;
    use super::mixed::{classify_mixed_qsa_regime, is_graphed_piggyback_bucket};
    use super::prof::{ProfPhase, ProfPhaseBucket, PROF_BUCKET_COUNT};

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
    fn graphed_piggyback_buckets_accept_aligned_128_256_and_512() {
        for b in 1..=24usize {
            assert!(is_graphed_piggyback_bucket(128 - b, b), "M=128 B={b}");
            assert!(is_graphed_piggyback_bucket(256 - b, b), "M=256 B={b}");
            assert!(is_graphed_piggyback_bucket(512 - b, b), "M=512 B={b}");
        }
        assert!(!is_graphed_piggyback_bucket(0, 128));
        assert!(!is_graphed_piggyback_bucket(8, 120));
        assert!(!is_graphed_piggyback_bucket(128, 0));
        assert!(!is_graphed_piggyback_bucket(60, 4));
        assert!(!is_graphed_piggyback_bucket(120, 7));
        assert!(!is_graphed_piggyback_bucket(120, 9));
        assert!(!is_graphed_piggyback_bucket(240, 15));
        assert!(is_graphed_piggyback_bucket(500, 12));
        assert!(!is_graphed_piggyback_bucket(500, 13));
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
        assert_eq!(
            classify_mixed_qsa_regime(60_000, 248, 2048, MIB_12),
            Some(1)
        );
        assert_eq!(
            classify_mixed_qsa_regime(120_000, 120, 2048, MIB_12),
            Some(1)
        );

        // Ultra-long contexts exceed 12 MiB (fail closed to eager), but fit cleanly in 96 MiB up to 262K!
        assert_eq!(classify_mixed_qsa_regime(100_000, 248, 2048, MIB_12), None);
        assert_eq!(classify_mixed_qsa_regime(200_000, 120, 2048, MIB_12), None);
        assert_eq!(
            classify_mixed_qsa_regime(100_000, 248, 2048, MIB_96),
            Some(1)
        );
        assert_eq!(
            classify_mixed_qsa_regime(200_000, 120, 2048, MIB_96),
            Some(1)
        );
        assert_eq!(
            classify_mixed_qsa_regime(261_888, 255, 2048, MIB_96),
            Some(1)
        );

        // Undersized scratch (< OFF_WORK) fails closed cleanly for sparse mode without underflow.
        assert_eq!(classify_mixed_qsa_regime(4096, 120, 2048, MIB_4), None);
        assert_eq!(classify_mixed_qsa_regime(4096, 120, 2048, 0), None);

        // Invalid / out-of-range shapes fail closed (`None`).
        assert_eq!(classify_mixed_qsa_regime(0, 8, 2048, MIB_96), None);
        assert_eq!(classify_mixed_qsa_regime(0, 2049, 2048, MIB_96), None);
        assert_eq!(classify_mixed_qsa_regime(0, 120, 4, MIB_96), None);
        assert_eq!(
            classify_mixed_qsa_regime(usize::MAX, 120, 2048, MIB_96),
            None
        );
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
