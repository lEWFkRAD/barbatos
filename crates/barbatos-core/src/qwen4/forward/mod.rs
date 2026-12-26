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

#[cfg(test)]
mod wave5a_cuda_kernel_tests {
    use barbatos_cuda_sys::{ffi, CudaStream, DeviceBuf};
    use std::ffi::c_void;

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x7fffff;
        if exp == 255 {
            return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let h_exp = exp - 127 + 15;
        if h_exp >= 31 {
            return sign | 0x7c00;
        }
        if h_exp <= 0 {
            return sign;
        }
        sign | ((h_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    fn quantize_q8_0_soa(vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
        let nb = cols / 32;
        let total_blocks = rows * nb;
        let mut out = vec![0u8; total_blocks * 34];
        let (qs_all, ds_all) = out.split_at_mut(total_blocks * 32);
        for r in 0..rows {
            for b in 0..nb {
                let src = &vals[r * cols + b * 32..r * cols + b * 32 + 32];
                let amax = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let d = amax / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                let blk = r * nb + b;
                ds_all[blk * 2..blk * 2 + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                for j in 0..32 {
                    qs_all[blk * 32 + j] = (src[j] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        }
        out
    }

    fn deterministic_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as i32) - (1 << 23);
            out.push((u as f32 / (1u32 << 23) as f32) * scale);
        }
        out
    }

    fn upload_f32(buf: &mut DeviceBuf, data: &[f32], stream: &CudaStream) {
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        buf.copy_from_host_async(bytes, stream).expect("upload f32");
    }

    fn upload_u16(buf: &mut DeviceBuf, data: &[u16], stream: &CudaStream) {
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
        buf.copy_from_host_async(bytes, stream).expect("upload u16");
    }

    fn download_f32(buf: &DeviceBuf, len: usize, stream: &CudaStream) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * 4) };
        buf.copy_to_host_async(bytes, stream).expect("download f32");
        stream.sync().expect("sync");
        out
    }

    fn download_u8(buf: &DeviceBuf, len: usize, stream: &CudaStream) -> Vec<u8> {
        let mut out = vec![0u8; len];
        buf.copy_to_host_async(&mut out, stream)
            .expect("download u8");
        stream.sync().expect("sync");
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
    }

    #[test]
    fn wave5a_hc_fused_rmsnorm_inj_silu_up_mix_q8_parity() {
        let Ok(stream) = CudaStream::new() else {
            return;
        };
        let st = stream.raw();
        let h_dim = 2048usize;
        let hc_c = 4usize;
        let hc_dim = h_dim * hc_c;
        let lr = 256usize;
        let eps = 1e-6f32;
        let max_rows = 2048usize;

        let norm_w_f = deterministic_f32(hc_dim, 11, 1.0)
            .into_iter()
            .map(|v| 0.8 + 0.3 * v)
            .collect::<Vec<_>>();
        let inj_w_f = deterministic_f32(hc_c * hc_dim, 22, 0.05);
        let inj_w_bf16: Vec<u16> = inj_w_f.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let down_w_f = deterministic_f32(lr * hc_dim, 33, 0.04);
        let down_q8 = quantize_q8_0_soa(&down_w_f, lr, hc_dim);
        let up_w_f = deterministic_f32(hc_dim * lr, 44, 0.04);
        let up_q8 = quantize_q8_0_soa(&up_w_f, hc_dim, lr);

        let mut d_norm_w = DeviceBuf::alloc(hc_dim * 4).unwrap();
        let mut d_inj_w = DeviceBuf::alloc(inj_w_bf16.len() * 2).unwrap();
        let mut d_down_q8 = DeviceBuf::alloc(down_q8.len()).unwrap();
        let mut d_up_q8 = DeviceBuf::alloc(up_q8.len()).unwrap();
        upload_f32(&mut d_norm_w, &norm_w_f, &stream);
        upload_u16(&mut d_inj_w, &inj_w_bf16, &stream);
        d_down_q8.copy_from_host_async(&down_q8, &stream).unwrap();
        d_up_q8.copy_from_host_async(&up_q8, &stream).unwrap();

        let h_in_f = deterministic_f32(max_rows * hc_dim, 55, 1.0);
        let branch_f = deterministic_f32(max_rows * h_dim, 66, 0.5);
        let inj_in_f = deterministic_f32(max_rows * hc_c, 77, 0.3);
        let mut d_h_in = DeviceBuf::alloc(max_rows * hc_dim * 4).unwrap();
        let mut d_h_ref = DeviceBuf::alloc(max_rows * hc_dim * 4).unwrap();
        let mut d_h_new = DeviceBuf::alloc(max_rows * hc_dim * 4).unwrap();
        let mut d_branch_in = DeviceBuf::alloc(max_rows * h_dim * 4).unwrap();
        let mut d_inj_in = DeviceBuf::alloc(max_rows * hc_c * 4).unwrap();
        upload_f32(&mut d_h_in, &h_in_f, &stream);
        upload_f32(&mut d_branch_in, &branch_f, &stream);
        upload_f32(&mut d_inj_in, &inj_in_f, &stream);

        let mut d_h_norm_ref = DeviceBuf::alloc(max_rows * hc_dim * 4).unwrap();
        let mut d_h_norm_new = DeviceBuf::alloc(max_rows * hc_dim * 4).unwrap();
        let mut d_q8_hc_ref = DeviceBuf::alloc(max_rows * (hc_dim / 32) * 48).unwrap();
        let mut d_q8_hc_new = DeviceBuf::alloc(max_rows * (hc_dim / 32) * 48).unwrap();
        let mut d_hc_z_ref = DeviceBuf::alloc(max_rows * lr * 4).unwrap();
        let mut d_hc_z_new = DeviceBuf::alloc(max_rows * lr * 4).unwrap();
        let mut d_z_q8_ref = DeviceBuf::alloc(max_rows * (lr / 32) * 48).unwrap();
        let mut d_z_q8_new = DeviceBuf::alloc(max_rows * (lr / 32) * 48).unwrap();
        let mut d_inj_partials = DeviceBuf::alloc(max_rows * 16 * 4).unwrap();
        let mut d_hc_inj_ref = DeviceBuf::alloc(max_rows * hc_c * 4).unwrap();
        let mut d_hc_inj_new = DeviceBuf::alloc(max_rows * hc_c * 4).unwrap();
        let mut d_mixed_ref = DeviceBuf::alloc(max_rows * h_dim * 4).unwrap();
        let mut d_mixed_new = DeviceBuf::alloc(max_rows * h_dim * 4).unwrap();
        let mut d_q8_out_ref = DeviceBuf::alloc(max_rows * (h_dim / 32) * 48).unwrap();
        let mut d_q8_out_new = DeviceBuf::alloc(max_rows * (h_dim / 32) * 48).unwrap();
        let mut d_q8_out_null = DeviceBuf::alloc(max_rows * (h_dim / 32) * 48).unwrap();

        for rows in [1usize, 7, 16, 65, 256, 2048] {
            let r_i = rows as i32;
            // ---- Test 1: group_rmsnorm_q8_inj + silu_div_q8 + up_q8_mix_q8_preq ----
            unsafe {
                // Legacy path
                assert_eq!(
                    ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
                        d_h_in.as_ptr() as *const f32,
                        d_norm_w.as_ptr() as *const f32,
                        d_h_norm_ref.as_mut_ptr() as *mut f32,
                        d_q8_hc_ref.as_mut_ptr() as *mut c_void,
                        r_i,
                        h_dim as i32,
                        hc_c as i32,
                        eps,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_bf16_gemm_f32(
                        d_inj_w.as_ptr() as *const u16,
                        d_h_norm_ref.as_ptr() as *const f32,
                        d_hc_inj_ref.as_mut_ptr() as *mut f32,
                        r_i,
                        hc_c as i32,
                        hc_dim as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_down_q8.as_ptr() as *const c_void,
                        d_q8_hc_ref.as_ptr() as *const c_void,
                        d_hc_z_ref.as_mut_ptr() as *mut f32,
                        r_i,
                        lr as i32,
                        hc_dim as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_qwen4_hc_silu_div_f32(
                        d_hc_z_ref.as_mut_ptr() as *mut f32,
                        r_i,
                        lr as i32,
                        hc_c as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_quantize_q8_1_f32(
                        d_hc_z_ref.as_ptr() as *const f32,
                        d_z_q8_ref.as_mut_ptr() as *mut c_void,
                        r_i,
                        lr as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_qwen4_hc_up_q8_mix_preq_f32(
                        d_up_q8.as_ptr() as *const c_void,
                        d_z_q8_ref.as_ptr() as *const c_void,
                        d_h_norm_ref.as_ptr() as *const f32,
                        d_mixed_ref.as_mut_ptr() as *mut f32,
                        r_i,
                        h_dim as i32,
                        lr as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_quantize_q8_1_f32(
                        d_mixed_ref.as_ptr() as *const f32,
                        d_q8_out_ref.as_mut_ptr() as *mut c_void,
                        r_i,
                        h_dim as i32,
                        st,
                    ),
                    0
                );

                // Fused Wave 5A path
                assert_eq!(
                    ffi::barbatos_qwen4_hc_group_rmsnorm_q8_inj_multi_f32(
                        d_h_in.as_ptr() as *const f32,
                        d_norm_w.as_ptr() as *const f32,
                        d_h_norm_new.as_mut_ptr() as *mut f32,
                        d_q8_hc_new.as_mut_ptr() as *mut c_void,
                        d_inj_w.as_ptr() as *const u16,
                        d_inj_partials.as_mut_ptr() as *mut f32,
                        r_i,
                        h_dim as i32,
                        hc_c as i32,
                        eps,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_down_q8.as_ptr() as *const c_void,
                        d_q8_hc_new.as_ptr() as *const c_void,
                        d_hc_z_new.as_mut_ptr() as *mut f32,
                        r_i,
                        lr as i32,
                        hc_dim as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_qwen4_hc_silu_div_q8_f32(
                        d_hc_z_new.as_mut_ptr() as *mut f32,
                        d_z_q8_new.as_mut_ptr() as *mut c_void,
                        d_inj_partials.as_ptr() as *const f32,
                        d_hc_inj_new.as_mut_ptr() as *mut f32,
                        r_i,
                        lr as i32,
                        hc_c as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_qwen4_hc_up_q8_mix_q8_preq_f32(
                        d_up_q8.as_ptr() as *const c_void,
                        d_z_q8_new.as_ptr() as *const c_void,
                        d_h_norm_new.as_ptr() as *const f32,
                        d_mixed_new.as_mut_ptr() as *mut f32,
                        d_q8_out_new.as_mut_ptr() as *mut c_void,
                        r_i,
                        h_dim as i32,
                        lr as i32,
                        st,
                    ),
                    0
                );
                // Also verify mixed_out == NULL produces bit-identical q8_out!
                assert_eq!(
                    ffi::barbatos_qwen4_hc_up_q8_mix_q8_preq_f32(
                        d_up_q8.as_ptr() as *const c_void,
                        d_z_q8_new.as_ptr() as *const c_void,
                        d_h_norm_new.as_ptr() as *const f32,
                        std::ptr::null_mut(),
                        d_q8_out_null.as_mut_ptr() as *mut c_void,
                        r_i,
                        h_dim as i32,
                        lr as i32,
                        st,
                    ),
                    0
                );
            }

            let hn_err = max_abs_diff(
                &download_f32(&d_h_norm_ref, rows * hc_dim, &stream),
                &download_f32(&d_h_norm_new, rows * hc_dim, &stream),
            );
            let inj_err = max_abs_diff(
                &download_f32(&d_hc_inj_ref, rows * hc_c, &stream),
                &download_f32(&d_hc_inj_new, rows * hc_c, &stream),
            );
            let mix_err = max_abs_diff(
                &download_f32(&d_mixed_ref, rows * h_dim, &stream),
                &download_f32(&d_mixed_new, rows * h_dim, &stream),
            );
            let q8_ref = download_u8(&d_q8_out_ref, rows * (h_dim / 32) * 48, &stream);
            let q8_new = download_u8(&d_q8_out_new, rows * (h_dim / 32) * 48, &stream);
            let q8_null = download_u8(&d_q8_out_null, rows * (h_dim / 32) * 48, &stream);
            assert!(hn_err < 1e-6, "rows={rows} h_norm err={hn_err}");
            assert!(inj_err < 1e-3, "rows={rows} hc_inj err={inj_err}");
            assert!(mix_err < 1e-4, "rows={rows} mixed_out err={mix_err}");
            assert_eq!(q8_ref, q8_new, "rows={rows} q8_out mismatch vs legacy");
            assert_eq!(q8_new, q8_null, "rows={rows} q8_out null-mixed mismatch");

            // ---- Test 2: inject_rmsnorm_q8_inj ----
            d_h_ref.copy_from_device_async(&d_h_in, &stream).unwrap();
            d_h_new.copy_from_device_async(&d_h_in, &stream).unwrap();
            unsafe {
                assert_eq!(
                    ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                        d_h_ref.as_mut_ptr() as *mut f32,
                        d_branch_in.as_ptr() as *const f32,
                        d_inj_in.as_ptr() as *const f32,
                        d_norm_w.as_ptr() as *const f32,
                        d_h_norm_ref.as_mut_ptr() as *mut f32,
                        d_q8_hc_ref.as_mut_ptr() as *mut c_void,
                        r_i,
                        h_dim as i32,
                        hc_c as i32,
                        eps,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_bf16_gemm_f32(
                        d_inj_w.as_ptr() as *const u16,
                        d_h_norm_ref.as_ptr() as *const f32,
                        d_hc_inj_ref.as_mut_ptr() as *mut f32,
                        r_i,
                        hc_c as i32,
                        hc_dim as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_inj_multi_f32(
                        d_h_new.as_mut_ptr() as *mut f32,
                        d_branch_in.as_ptr() as *const f32,
                        d_inj_in.as_ptr() as *const f32,
                        d_norm_w.as_ptr() as *const f32,
                        d_h_norm_new.as_mut_ptr() as *mut f32,
                        d_q8_hc_new.as_mut_ptr() as *mut c_void,
                        d_inj_w.as_ptr() as *const u16,
                        d_inj_partials.as_mut_ptr() as *mut f32,
                        r_i,
                        h_dim as i32,
                        hc_c as i32,
                        eps,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_qwen4_hc_silu_div_q8_f32(
                        d_hc_z_new.as_mut_ptr() as *mut f32,
                        d_z_q8_new.as_mut_ptr() as *mut c_void,
                        d_inj_partials.as_ptr() as *const f32,
                        d_hc_inj_new.as_mut_ptr() as *mut f32,
                        r_i,
                        lr as i32,
                        hc_c as i32,
                        st,
                    ),
                    0
                );
            }
            let h_err = max_abs_diff(
                &download_f32(&d_h_ref, rows * hc_dim, &stream),
                &download_f32(&d_h_new, rows * hc_dim, &stream),
            );
            let inj2_err = max_abs_diff(
                &download_f32(&d_hc_inj_ref, rows * hc_c, &stream),
                &download_f32(&d_hc_inj_new, rows * hc_c, &stream),
            );
            assert!(h_err < 1e-6, "rows={rows} inject h err={h_err}");
            assert!(inj2_err < 1e-3, "rows={rows} inject hc_inj err={inj2_err}");
        }

        // Microbenchmark at rows=2048 (80 HC stages = 1 full 40-layer prefill!)
        let rows = 2048i32;
        let iters = 80;
        stream.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            unsafe {
                ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
                    d_h_in.as_ptr() as *const f32,
                    d_norm_w.as_ptr() as *const f32,
                    d_h_norm_ref.as_mut_ptr() as *mut f32,
                    d_q8_hc_ref.as_mut_ptr() as *mut c_void,
                    rows,
                    h_dim as i32,
                    hc_c as i32,
                    eps,
                    st,
                );
                ffi::barbatos_bf16_gemm_f32(
                    d_inj_w.as_ptr() as *const u16,
                    d_h_norm_ref.as_ptr() as *const f32,
                    d_hc_inj_ref.as_mut_ptr() as *mut f32,
                    rows,
                    hc_c as i32,
                    hc_dim as i32,
                    st,
                );
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_down_q8.as_ptr() as *const c_void,
                    d_q8_hc_ref.as_ptr() as *const c_void,
                    d_hc_z_ref.as_mut_ptr() as *mut f32,
                    rows,
                    lr as i32,
                    hc_dim as i32,
                    st,
                );
                ffi::barbatos_qwen4_hc_silu_div_f32(
                    d_hc_z_ref.as_mut_ptr() as *mut f32,
                    rows,
                    lr as i32,
                    hc_c as i32,
                    st,
                );
                ffi::barbatos_quantize_q8_1_f32(
                    d_hc_z_ref.as_ptr() as *const f32,
                    d_z_q8_ref.as_mut_ptr() as *mut c_void,
                    rows,
                    lr as i32,
                    st,
                );
                ffi::barbatos_qwen4_hc_up_q8_mix_preq_f32(
                    d_up_q8.as_ptr() as *const c_void,
                    d_z_q8_ref.as_ptr() as *const c_void,
                    d_h_norm_ref.as_ptr() as *const f32,
                    d_mixed_ref.as_mut_ptr() as *mut f32,
                    rows,
                    h_dim as i32,
                    lr as i32,
                    st,
                );
                ffi::barbatos_quantize_q8_1_f32(
                    d_mixed_ref.as_ptr() as *const f32,
                    d_q8_out_ref.as_mut_ptr() as *mut c_void,
                    rows,
                    h_dim as i32,
                    st,
                );
            }
        }
        stream.sync().unwrap();
        let old_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            unsafe {
                ffi::barbatos_qwen4_hc_group_rmsnorm_q8_inj_multi_f32(
                    d_h_in.as_ptr() as *const f32,
                    d_norm_w.as_ptr() as *const f32,
                    d_h_norm_new.as_mut_ptr() as *mut f32,
                    d_q8_hc_new.as_mut_ptr() as *mut c_void,
                    d_inj_w.as_ptr() as *const u16,
                    d_inj_partials.as_mut_ptr() as *mut f32,
                    rows,
                    h_dim as i32,
                    hc_c as i32,
                    eps,
                    st,
                );
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_down_q8.as_ptr() as *const c_void,
                    d_q8_hc_new.as_ptr() as *const c_void,
                    d_hc_z_new.as_mut_ptr() as *mut f32,
                    rows,
                    lr as i32,
                    hc_dim as i32,
                    st,
                );
                ffi::barbatos_qwen4_hc_silu_div_q8_f32(
                    d_hc_z_new.as_mut_ptr() as *mut f32,
                    d_z_q8_new.as_mut_ptr() as *mut c_void,
                    d_inj_partials.as_ptr() as *const f32,
                    d_hc_inj_new.as_mut_ptr() as *mut f32,
                    rows,
                    lr as i32,
                    hc_c as i32,
                    st,
                );
                ffi::barbatos_qwen4_hc_up_q8_mix_q8_preq_f32(
                    d_up_q8.as_ptr() as *const c_void,
                    d_z_q8_new.as_ptr() as *const c_void,
                    d_h_norm_new.as_ptr() as *const f32,
                    std::ptr::null_mut(),
                    d_q8_out_new.as_mut_ptr() as *mut c_void,
                    rows,
                    h_dim as i32,
                    lr as i32,
                    st,
                );
            }
        }
        stream.sync().unwrap();
        let new_ms = t1.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[Wave 5A HC 2048-row x80] legacy={old_ms:.2} ms -> fused={new_ms:.2} ms (speedup={:.2}x, saved={:.2} ms)",
            old_ms / new_ms,
            old_ms - new_ms
        );
    }

    #[test]
    fn wave5a_q8_0_soa_gemm_coalesced_epilogue_parity() {
        let Ok(stream) = CudaStream::new() else {
            return;
        };
        let st = stream.raw();
        for &(rows, out_dim, in_dim) in &[
            (65usize, 67usize, 256usize),
            (128, 512, 1024),
            (193, 195, 512),
            (1024, 1536, 256), // 192 CTAs -> hits q8_0_soa_gemm_tile64_mma_body!
            (1025, 1539, 256), // 225 CTAs + non-aligned M & N tails -> hits tile64_mma tail bounds!
        ] {
            let w_f = deterministic_f32(out_dim * in_dim, 101 + rows as u64, 0.2);
            let x_f = deterministic_f32(rows * in_dim, 202 + out_dim as u64, 0.5);
            let w_q8 = quantize_q8_0_soa(&w_f, out_dim, in_dim);

            let mut d_w = DeviceBuf::alloc(w_q8.len()).unwrap();
            let mut d_x = DeviceBuf::alloc(x_f.len() * 4).unwrap();
            let mut d_q8 = DeviceBuf::alloc(rows * (in_dim / 32) * 48).unwrap();
            let mut d_out = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
            d_w.copy_from_host_async(&w_q8, &stream).unwrap();
            upload_f32(&mut d_x, &x_f, &stream);

            unsafe {
                assert_eq!(
                    ffi::barbatos_quantize_q8_1_f32(
                        d_x.as_ptr() as *const f32,
                        d_q8.as_mut_ptr() as *mut c_void,
                        rows as i32,
                        in_dim as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_w.as_ptr() as *const c_void,
                        d_q8.as_ptr() as *const c_void,
                        d_out.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        in_dim as i32,
                        st,
                    ),
                    0
                );
            }
            let got = download_f32(&d_out, rows * out_dim, &stream);

            // CPU FP32 reference (Q8_0/Q8_1 quantization noise is ~0.01-0.04 on K=256..1024).
            let mut max_abs = 0.0f32;
            let mut sum_sq_err = 0.0f64;
            let mut sum_sq_ref = 0.0f64;
            for r in 0..rows {
                for o in 0..out_dim {
                    let mut acc = 0.0f32;
                    for k in 0..in_dim {
                        acc += x_f[r * in_dim + k] * w_f[o * in_dim + k];
                    }
                    let err = (got[r * out_dim + o] - acc).abs();
                    max_abs = max_abs.max(err);
                    sum_sq_err += (err as f64) * (err as f64);
                    sum_sq_ref += (acc as f64) * (acc as f64);
                }
            }
            let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
            assert!(
                max_abs < 0.08 && rel_l2 < 0.01,
                "shape=({rows},{out_dim},{in_dim}) max_abs={max_abs} rel_l2={rel_l2}"
            );
        }
    }

    #[test]
    fn wave5a_hc_down_decode_rows_parity_and_timing() {
        let Ok(stream) = CudaStream::new() else {
            return;
        };
        let st = stream.raw();
        let hc_dim = 8192usize;
        let lr = 256usize;
        let hc_c = 4usize;
        let max_rows = 32usize;

        let down_w_f = deterministic_f32(lr * hc_dim, 303, 0.04);
        let down_q8 = quantize_q8_0_soa(&down_w_f, lr, hc_dim);
        let inj_w_f = deterministic_f32(hc_c * hc_dim, 404, 0.04);
        let inj_w_bf16: Vec<u16> = inj_w_f.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let x_f = deterministic_f32(max_rows * hc_dim, 505, 0.7);

        let mut d_down = DeviceBuf::alloc(down_q8.len()).unwrap();
        let mut d_inj = DeviceBuf::alloc(inj_w_bf16.len() * 2).unwrap();
        let mut d_x = DeviceBuf::alloc(x_f.len() * 4).unwrap();
        let mut d_xq8 = DeviceBuf::alloc(max_rows * (hc_dim / 32) * 48).unwrap();
        let mut d_z_ref = DeviceBuf::alloc(max_rows * lr * 4).unwrap();
        let mut d_z_new = DeviceBuf::alloc(max_rows * lr * 4).unwrap();
        let mut d_i_ref = DeviceBuf::alloc(max_rows * hc_c * 4).unwrap();
        let mut d_i_new = DeviceBuf::alloc(max_rows * hc_c * 4).unwrap();
        d_down.copy_from_host_async(&down_q8, &stream).unwrap();
        upload_u16(&mut d_inj, &inj_w_bf16, &stream);
        upload_f32(&mut d_x, &x_f, &stream);
        unsafe {
            assert_eq!(
                ffi::barbatos_quantize_q8_1_f32(
                    d_x.as_ptr() as *const f32,
                    d_xq8.as_mut_ptr() as *mut c_void,
                    max_rows as i32,
                    hc_dim as i32,
                    st,
                ),
                0
            );
        }

        for rows in [4usize, 5, 8, 9, 12, 16, 17, 24, 32] {
            unsafe {
                // Reference: separate gemm + silu_div + bf16_gemm
                assert_eq!(
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_down.as_ptr() as *const c_void,
                        d_xq8.as_ptr() as *const c_void,
                        d_z_ref.as_mut_ptr() as *mut f32,
                        rows as i32,
                        lr as i32,
                        hc_dim as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_qwen4_hc_silu_div_f32(
                        d_z_ref.as_mut_ptr() as *mut f32,
                        rows as i32,
                        lr as i32,
                        hc_c as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_bf16_gemm_f32(
                        d_inj.as_ptr() as *const u16,
                        d_x.as_ptr() as *const f32,
                        d_i_ref.as_mut_ptr() as *mut f32,
                        rows as i32,
                        hc_c as i32,
                        hc_dim as i32,
                        st,
                    ),
                    0
                );
                // Fused kernel under test
                assert_eq!(
                    ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                        d_down.as_ptr() as *const c_void,
                        d_inj.as_ptr() as *const u16,
                        d_xq8.as_ptr() as *const c_void,
                        d_x.as_ptr() as *const f32,
                        d_z_new.as_mut_ptr() as *mut f32,
                        d_i_new.as_mut_ptr() as *mut f32,
                        rows as i32,
                        lr as i32,
                        hc_dim as i32,
                        hc_c as i32,
                        st,
                    ),
                    0
                );
            }
            let z_ref_v = download_f32(&d_z_ref, rows * lr, &stream);
            let z_new_v = download_f32(&d_z_new, rows * lr, &stream);
            let z_err = max_abs_diff(&z_ref_v, &z_new_v);
            if z_err >= 1e-4 {
                if let Some((idx, (&a, &b))) = z_ref_v
                    .iter()
                    .zip(z_new_v.iter())
                    .enumerate()
                    .find(|(_, (&a, &b))| (a - b).abs() >= 1e-4)
                {
                    eprintln!(
                        "MISMATCH rows={rows} idx={idx} (r={}, o={}) ref={a} new={b}",
                        idx / lr,
                        idx % lr
                    );
                }
            }
            let i_err = max_abs_diff(
                &download_f32(&d_i_ref, rows * hc_c, &stream),
                &download_f32(&d_i_new, rows * hc_c, &stream),
            );
            assert!(z_err < 1e-4, "rows={rows} z_err={z_err}");
            assert!(i_err < 1e-3, "rows={rows} i_err={i_err}");
        }

        // Measure 80 calls across 40 distinct weight buffers (88 MiB > 72 MiB L2 -> real HBM-cold 40-layer cost!)
        let mut d_downs: Vec<DeviceBuf> = Vec::with_capacity(40);
        for _ in 0..40 {
            let mut b = DeviceBuf::alloc(down_q8.len()).unwrap();
            b.copy_from_device_async(&d_down, &stream).unwrap();
            d_downs.push(b);
        }
        stream.sync().unwrap();
        for rows in [4usize, 5, 8, 9, 12, 16, 17, 24] {
            // Warm up once
            unsafe {
                ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                    d_downs[0].as_ptr() as *const c_void,
                    d_inj.as_ptr() as *const u16,
                    d_xq8.as_ptr() as *const c_void,
                    d_x.as_ptr() as *const f32,
                    d_z_new.as_mut_ptr() as *mut f32,
                    d_i_new.as_mut_ptr() as *mut f32,
                    rows as i32,
                    lr as i32,
                    hc_dim as i32,
                    hc_c as i32,
                    st,
                );
            }
            stream.sync().unwrap();
            let t0 = std::time::Instant::now();
            for it in 0..80usize {
                unsafe {
                    ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                        d_downs[it % 40].as_ptr() as *const c_void,
                        d_inj.as_ptr() as *const u16,
                        d_xq8.as_ptr() as *const c_void,
                        d_x.as_ptr() as *const f32,
                        d_z_new.as_mut_ptr() as *mut f32,
                        d_i_new.as_mut_ptr() as *mut f32,
                        rows as i32,
                        lr as i32,
                        hc_dim as i32,
                        hc_c as i32,
                        st,
                    );
                }
            }
            stream.sync().unwrap();
            let ms80 = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!("[Wave 5A hc_down HBM-cold x80] rows={rows:2} -> {ms80:.3} ms");
        }
    }

    #[test]
    fn wave5c_swiglu_preq_q8_parity() {
        let Ok(stream) = CudaStream::new() else {
            return;
        };
        let st = stream.raw();
        let in_dim = 2048usize;
        let n_ff = 512usize;
        let wg_f = deterministic_f32(n_ff * in_dim, 701, 0.05);
        let wu_f = deterministic_f32(n_ff * in_dim, 702, 0.05);
        let wg_q8 = quantize_q8_0_soa(&wg_f, n_ff, in_dim);
        let wu_q8 = quantize_q8_0_soa(&wu_f, n_ff, in_dim);
        let mut d_wg = DeviceBuf::alloc(wg_q8.len()).unwrap();
        let mut d_wu = DeviceBuf::alloc(wu_q8.len()).unwrap();
        d_wg.copy_from_host_async(&wg_q8, &stream).unwrap();
        d_wu.copy_from_host_async(&wu_q8, &stream).unwrap();

        for rows in [385usize, 512, 2048] {
            let x_f = deterministic_f32(rows * in_dim, 703 + rows as u64, 0.6);
            let mut d_x = DeviceBuf::alloc(x_f.len() * 4).unwrap();
            let mut d_xq8 = DeviceBuf::alloc(rows * (in_dim / 32) * 48).unwrap();
            let mut d_h_f32 = DeviceBuf::alloc(rows * n_ff * 4).unwrap();
            let mut d_q8_ref = DeviceBuf::alloc(rows * (n_ff / 32) * 48).unwrap();
            let mut d_q8_new = DeviceBuf::alloc(rows * (n_ff / 32) * 48).unwrap();
            d_q8_ref.zero_async(&stream).unwrap();
            d_q8_new.zero_async(&stream).unwrap();
            upload_f32(&mut d_x, &x_f, &stream);
            unsafe {
                assert_eq!(
                    ffi::barbatos_quantize_q8_1_f32(
                        d_x.as_ptr() as *const f32,
                        d_xq8.as_mut_ptr() as *mut c_void,
                        rows as i32,
                        in_dim as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                        d_wg.as_ptr() as *const c_void,
                        d_wu.as_ptr() as *const c_void,
                        d_xq8.as_ptr() as *const c_void,
                        d_h_f32.as_mut_ptr() as *mut f32,
                        rows as i32,
                        n_ff as i32,
                        in_dim as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_quantize_q8_1_f32(
                        d_h_f32.as_ptr() as *const f32,
                        d_q8_ref.as_mut_ptr() as *mut c_void,
                        rows as i32,
                        n_ff as i32,
                        st,
                    ),
                    0
                );
                assert_eq!(
                    ffi::barbatos_q8_0_soa_swiglu_preq_q8_f32(
                        d_wg.as_ptr() as *const c_void,
                        d_wu.as_ptr() as *const c_void,
                        d_xq8.as_ptr() as *const c_void,
                        d_q8_new.as_mut_ptr() as *mut c_void,
                        rows as i32,
                        n_ff as i32,
                        in_dim as i32,
                        st,
                    ),
                    0
                );
            }
            let q_ref = download_u8(&d_q8_ref, rows * (n_ff / 32) * 48, &stream);
            let q_new = download_u8(&d_q8_new, rows * (n_ff / 32) * 48, &stream);
            assert_eq!(q_ref, q_new, "rows={rows} swiglu_preq_q8 mismatch");
        }
    }
}
