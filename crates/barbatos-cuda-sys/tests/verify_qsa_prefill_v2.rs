#![cfg(target_os = "linux")]
mod common;

use barbatos_cuda_sys::{
    check, device_count, ffi, CudaEvent, CudaGraphExec, CudaStream, DeviceBuf,
};
use common::f32_as_bytes;

fn i32_as_bytes(s: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

const CUDA_ERROR_INVALID_VALUE: i32 = 1;
const N_HEAD: usize = 16;
const N_HEAD_KV: usize = 2;
const HEAD_DIM: usize = 256;
const N_ROT: i32 = 64;
const ROPE_THETA: f32 = 1_000_000.0;
const EPS: f32 = 1e-6;
const BUDGET: usize = 2048;

fn has_cuda_gpu() -> bool {
    device_count().unwrap_or(0) > 0
}

#[inline]
fn lcg_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
    u * 2.0 - 1.0
}

fn read_f32(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    buf.copy_to_host_async(&mut bytes, stream).unwrap();
    stream.sync().unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_u8(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<u8> {
    let mut bytes = vec![0u8; n];
    buf.copy_to_host_async(&mut bytes, stream).unwrap();
    stream.sync().unwrap();
    bytes
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut mx = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value: {x} vs {y}"
        );
        mx = mx.max((x - y).abs());
    }
    mx
}

fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let mant = (b & 0x07) as u32;
    if exp == 0 {
        sign * (mant as f32) * 2.0f32.powi(-9)
    } else if exp == 15 && mant == 7 {
        0.0
    } else {
        sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp - 7)
    }
}

fn f32_to_fp8_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let ax = x.abs().min(448.0);
    if ax == 0.0 || ax.is_nan() {
        return sign;
    }
    if ax < 2.0f32.powi(-6) {
        let m = (ax / 2.0f32.powi(-9)).round() as u8;
        return sign | m.min(7);
    }
    let e = ax.log2().floor() as i32;
    let biased = (e + 7).clamp(1, 15);
    let m_f = (ax / 2.0f32.powi(biased - 7) - 1.0) * 8.0;
    let m = m_f.round() as i32;
    let (biased, m) = if m >= 8 { (biased + 1, 0) } else { (biased, m) };
    if biased > 15 || (biased == 15 && m >= 7) {
        return sign | (15 << 3) | 6;
    }
    sign | ((biased as u8) << 3) | (m as u8)
}

/// Exact host mirror of `qwen4_qsa_nvfp4_dequant_kernel` (NVFP4 -> FP8 E4M3 shadow).
fn dequant_nvfp4_to_fp8_host(
    packed: &[u8],
    scl: &[u8],
    seq_len: usize,
    n_head_kv: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; seq_len * n_head_kv * HEAD_DIM];
    for pos in 0..seq_len {
        for hk in 0..n_head_kv {
            let row = pos * n_head_kv + hk;
            for d in 0..HEAD_DIM {
                let m_off = row * 32 + ((d >> 4) << 1);
                let p_off = row * 128 + (d >> 1);
                let mn = fp8_e4m3_to_f32(scl[m_off]);
                let sc = fp8_e4m3_to_f32(scl[m_off + 1]);
                let pb = packed[p_off];
                let code = if (d & 1) != 0 { pb >> 4 } else { pb & 0x0f };
                let val = (code as f32).mul_add(sc, mn);
                out[row * HEAD_DIM + d] = f32_to_fp8_e4m3(val);
            }
        }
    }
    out
}

/// Dequantize 48-byte `QsaSmemQ8_1` blocks (`qs[8]: i32, d: f32, _pad[3]: f32`) to FP32.
fn dequant_smem_q8_1(bytes: &[u8], n_elems: usize) -> Vec<f32> {
    let n_blk = n_elems / 32;
    assert_eq!(bytes.len(), n_blk * 48);
    let mut out = vec![0.0f32; n_elems];
    for b in 0..n_blk {
        let base = b * 48;
        let d = f32::from_le_bytes([
            bytes[base + 32],
            bytes[base + 33],
            bytes[base + 34],
            bytes[base + 35],
        ]);
        for j in 0..32 {
            let q = bytes[base + j] as i8;
            out[b * 32 + j] = (q as f32) * d;
        }
    }
    out
}

fn time_ms<F: FnMut()>(stream: &CudaStream, warmup: usize, iters: usize, mut f: F) -> f32 {
    for _ in 0..warmup.max(10) {
        f();
    }
    stream.sync().unwrap();
    let mut best = f32::INFINITY;
    for _ in 0..3 {
        let t0 = CudaEvent::new().unwrap();
        let t1 = CudaEvent::new().unwrap();
        t0.record(stream).unwrap();
        for _ in 0..iters {
            f();
        }
        t1.record(stream).unwrap();
        stream.sync().unwrap();
        best = best.min(t0.elapsed_ms(&t1).unwrap() / iters as f32);
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn populate_kv_and_idx_caches(
    stream: &CudaStream,
    max_ctx: usize,
    seed: &mut u64,
    d_k_fp8: Option<&mut DeviceBuf>,
    d_v_fp8: Option<&mut DeviceBuf>,
    d_k_nv4: Option<(&mut DeviceBuf, &mut DeviceBuf)>,
    d_v_nv4: Option<(&mut DeviceBuf, &mut DeviceBuf)>,
    d_idx_k_blk: &mut DeviceBuf,
) {
    let chunk = 512usize;
    let kv_dim = N_HEAD_KV * HEAD_DIM;
    let mut d_k_norm = DeviceBuf::alloc(HEAD_DIM * 4).unwrap();
    let mut d_ik_norm = DeviceBuf::alloc(128 * 4).unwrap();
    let mut d_iq_norm = DeviceBuf::alloc(128 * 4).unwrap();
    let ones_256 = vec![1.0f32; HEAD_DIM];
    let ones_128 = vec![1.0f32; 128];
    d_k_norm
        .copy_from_host_async(f32_as_bytes(&ones_256), stream)
        .unwrap();
    d_ik_norm
        .copy_from_host_async(f32_as_bytes(&ones_128), stream)
        .unwrap();
    d_iq_norm
        .copy_from_host_async(f32_as_bytes(&ones_128), stream)
        .unwrap();

    let mut d_k_in = DeviceBuf::alloc(chunk * kv_dim * 4).unwrap();
    let mut d_v_in = DeviceBuf::alloc(chunk * kv_dim * 4).unwrap();
    let mut d_iq_in = DeviceBuf::alloc(chunk * 512 * 4).unwrap();
    let mut d_ik_in = DeviceBuf::alloc(chunk * 128 * 4).unwrap();
    let mut d_iq_out = DeviceBuf::alloc(chunk * 512 * 4).unwrap();
    let mut d_ik_raw = DeviceBuf::alloc(32 * 128 * 4).unwrap();
    d_ik_raw
        .copy_from_host_async(&vec![0u8; 32 * 128 * 4], stream)
        .unwrap();

    let mut k_fp8 = d_k_fp8;
    let mut v_fp8 = d_v_fp8;
    let mut k_nv4 = d_k_nv4;
    let mut v_nv4 = d_v_nv4;

    let mut pos = 0usize;
    while pos < max_ctx {
        let n = chunk.min(max_ctx - pos);
        let h_k: Vec<f32> = (0..n * kv_dim).map(|_| lcg_f32(seed) * 0.5).collect();
        let h_v: Vec<f32> = (0..n * kv_dim).map(|_| lcg_f32(seed) * 0.5).collect();
        let h_iq: Vec<f32> = (0..n * 512).map(|_| 0.25 + lcg_f32(seed) * 0.3).collect();
        let h_ik: Vec<f32> = (0..n * 128).map(|_| 0.25 + lcg_f32(seed) * 0.3).collect();
        d_k_in
            .copy_from_host_async(f32_as_bytes(&h_k), stream)
            .unwrap();
        d_v_in
            .copy_from_host_async(f32_as_bytes(&h_v), stream)
            .unwrap();
        d_iq_in
            .copy_from_host_async(f32_as_bytes(&h_iq), stream)
            .unwrap();
        d_ik_in
            .copy_from_host_async(f32_as_bytes(&h_ik), stream)
            .unwrap();

        if let (Some(kf), Some(vf)) = (k_fp8.as_deref_mut(), v_fp8.as_deref_mut()) {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_kv_commit_f32(
                    d_k_in.as_ptr() as *const f32,
                    d_v_in.as_ptr() as *const f32,
                    d_k_norm.as_ptr() as *const f32,
                    kf.as_mut_ptr() as *mut u8,
                    vf.as_mut_ptr() as *mut u8,
                    n as i32,
                    pos as i32,
                    max_ctx as i32,
                    N_HEAD_KV as i32,
                    HEAD_DIM as i32,
                    N_ROT,
                    ROPE_THETA,
                    EPS,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        if let (Some((kn, ks)), Some((vn, vs))) = (k_nv4.as_mut(), v_nv4.as_mut()) {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_kv_commit_nvfp4_f32(
                    d_k_in.as_ptr() as *const f32,
                    d_v_in.as_ptr() as *const f32,
                    d_k_norm.as_ptr() as *const f32,
                    kn.as_mut_ptr() as *mut u8,
                    vn.as_mut_ptr() as *mut u8,
                    ks.as_mut_ptr() as *mut u8,
                    vs.as_mut_ptr() as *mut u8,
                    n as i32,
                    pos as i32,
                    max_ctx as i32,
                    N_HEAD_KV as i32,
                    HEAD_DIM as i32,
                    N_ROT,
                    ROPE_THETA,
                    EPS,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        check(unsafe {
            ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                d_iq_in.as_ptr() as *const f32,
                d_ik_in.as_ptr() as *const f32,
                d_iq_norm.as_ptr() as *const f32,
                d_ik_norm.as_ptr() as *const f32,
                d_iq_out.as_mut_ptr() as *mut f32,
                d_ik_raw.as_mut_ptr() as *mut f32,
                d_idx_k_blk.as_mut_ptr() as *mut u8,
                n as i32,
                pos as i32,
                max_ctx as i32,
                N_ROT,
                ROPE_THETA,
                EPS,
                stream.raw(),
            )
        })
        .unwrap();
        pos += n;
    }
    stream.sync().unwrap();
}

#[test]
fn test_nvfp4_2stage_prefill_vs_fp8_shadow_exact_and_sparse() {
    if !has_cuda_gpu() {
        eprintln!("skipping CUDA test: no GPU detected");
        return;
    }
    let stream = CudaStream::new().unwrap();
    let max_ctx = 16_384usize;
    let rows = 256usize;
    let q_dim = N_HEAD * HEAD_DIM;
    let split_bytes = 24 * 1024 * 1024usize;

    let mut d_k_nv4 = DeviceBuf::alloc(max_ctx * N_HEAD_KV * 128).unwrap();
    let mut d_v_nv4 = DeviceBuf::alloc(max_ctx * N_HEAD_KV * 128).unwrap();
    let mut d_k_scl = DeviceBuf::alloc(max_ctx * N_HEAD_KV * 32).unwrap();
    let mut d_v_scl = DeviceBuf::alloc(max_ctx * N_HEAD_KV * 32).unwrap();
    let mut d_idx_k_blk = DeviceBuf::alloc((max_ctx / 4) * 128).unwrap();
    let mut d_split = DeviceBuf::alloc(split_bytes).unwrap();

    let mut seed = 0x51a0_0001u64;
    populate_kv_and_idx_caches(
        &stream,
        max_ctx,
        &mut seed,
        None,
        None,
        Some((&mut d_k_nv4, &mut d_k_scl)),
        Some((&mut d_v_nv4, &mut d_v_scl)),
        &mut d_idx_k_blk,
    );

    // Build exact FP8 shadow mirror of the NVFP4 cache (matching qwen4_qsa_nvfp4_dequant_kernel).
    let h_k_nv4 = read_u8(&d_k_nv4, max_ctx * N_HEAD_KV * 128, &stream);
    let h_v_nv4 = read_u8(&d_v_nv4, max_ctx * N_HEAD_KV * 128, &stream);
    let h_k_scl = read_u8(&d_k_scl, max_ctx * N_HEAD_KV * 32, &stream);
    let h_v_scl = read_u8(&d_v_scl, max_ctx * N_HEAD_KV * 32, &stream);
    let h_k_sh = dequant_nvfp4_to_fp8_host(&h_k_nv4, &h_k_scl, max_ctx, N_HEAD_KV);
    let h_v_sh = dequant_nvfp4_to_fp8_host(&h_v_nv4, &h_v_scl, max_ctx, N_HEAD_KV);
    let mut d_k_sh = DeviceBuf::alloc(h_k_sh.len()).unwrap();
    let mut d_v_sh = DeviceBuf::alloc(h_v_sh.len()).unwrap();
    d_k_sh.copy_from_host_async(&h_k_sh, &stream).unwrap();
    d_v_sh.copy_from_host_async(&h_v_sh, &stream).unwrap();

    let h_q: Vec<f32> = (0..rows * q_dim)
        .map(|_| lcg_f32(&mut seed) * 0.4)
        .collect();
    let h_g: Vec<f32> = (0..rows * q_dim)
        .map(|_| lcg_f32(&mut seed) * 0.6)
        .collect();
    let h_iq: Vec<f32> = (0..rows * 512)
        .map(|_| 0.25 + lcg_f32(&mut seed) * 0.3)
        .collect();
    let mut d_q = DeviceBuf::alloc(rows * q_dim * 4).unwrap();
    let mut d_g = DeviceBuf::alloc(rows * q_dim * 4).unwrap();
    let mut d_iq = DeviceBuf::alloc(rows * 512 * 4).unwrap();
    let mut d_out_nv4 = DeviceBuf::alloc(rows * q_dim * 4).unwrap();
    let mut d_out_sh = DeviceBuf::alloc(rows * q_dim * 4).unwrap();
    d_q.copy_from_host_async(f32_as_bytes(&h_q), &stream)
        .unwrap();
    d_g.copy_from_host_async(f32_as_bytes(&h_g), &stream)
        .unwrap();
    d_iq.copy_from_host_async(f32_as_bytes(&h_iq), &stream)
        .unwrap();
    stream.sync().unwrap();

    for &(label, pos_start) in &[
        ("exact_seq768", 512i32),
        ("sparse_seq4096", 3840i32),
        ("sparse_seq16384", 16_128i32),
    ] {
        check(unsafe {
            ffi::barbatos_qwen4_qsa_prefill_2stage_nvfp4_f32(
                d_q.as_ptr() as *const f32,
                d_g.as_ptr() as *const f32,
                d_k_nv4.as_ptr() as *const u8,
                d_v_nv4.as_ptr() as *const u8,
                d_k_scl.as_ptr() as *const u8,
                d_v_scl.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_idx_k_blk.as_ptr() as *const u8,
                d_out_nv4.as_mut_ptr() as *mut f32,
                d_split.as_mut_ptr(),
                split_bytes,
                rows as i32,
                pos_start,
                N_HEAD as i32,
                N_HEAD_KV as i32,
                HEAD_DIM as i32,
                BUDGET as i32,
                stream.raw(),
            )
        })
        .unwrap();

        check(unsafe {
            ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                d_q.as_ptr() as *const f32,
                d_g.as_ptr() as *const f32,
                d_k_sh.as_ptr() as *const u8,
                d_v_sh.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_idx_k_blk.as_ptr() as *const u8,
                d_out_sh.as_mut_ptr() as *mut f32,
                d_split.as_mut_ptr(),
                split_bytes,
                rows as i32,
                pos_start,
                N_HEAD as i32,
                N_HEAD_KV as i32,
                HEAD_DIM as i32,
                BUDGET as i32,
                stream.raw(),
            )
        })
        .unwrap();

        let out_nv4 = read_f32(&d_out_nv4, rows * q_dim, &stream);
        let out_sh = read_f32(&d_out_sh, rows * q_dim, &stream);
        let err = max_abs_diff(&out_nv4, &out_sh);
        let t_nv4 = time_ms(&stream, 3, 15, || {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_prefill_2stage_nvfp4_f32(
                    d_q.as_ptr() as *const f32,
                    d_g.as_ptr() as *const f32,
                    d_k_nv4.as_ptr() as *const u8,
                    d_v_nv4.as_ptr() as *const u8,
                    d_k_scl.as_ptr() as *const u8,
                    d_v_scl.as_ptr() as *const u8,
                    d_iq.as_ptr() as *const f32,
                    d_idx_k_blk.as_ptr() as *const u8,
                    d_out_nv4.as_mut_ptr() as *mut f32,
                    d_split.as_mut_ptr(),
                    split_bytes,
                    rows as i32,
                    pos_start,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    HEAD_DIM as i32,
                    BUDGET as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let t_fp8 = time_ms(&stream, 3, 15, || {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                    d_q.as_ptr() as *const f32,
                    d_g.as_ptr() as *const f32,
                    d_k_sh.as_ptr() as *const u8,
                    d_v_sh.as_ptr() as *const u8,
                    d_iq.as_ptr() as *const f32,
                    d_idx_k_blk.as_ptr() as *const u8,
                    d_out_sh.as_mut_ptr() as *mut f32,
                    d_split.as_mut_ptr(),
                    split_bytes,
                    rows as i32,
                    pos_start,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    HEAD_DIM as i32,
                    BUDGET as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        println!(
            "[nvfp4_2stage] {label}: max_abs_err={err:.3e} | native_nvfp4={t_nv4:.3}ms fp8_only={t_fp8:.3}ms (zero shadow alloc/dequant)"
        );
        // Native NVFP4 decodes directly to FP16 without double-rounding through FP8 E4M3.
        assert!(
            err < 5e-3,
            "{label}: native NVFP4 vs FP8 shadow max_abs_err={err:.3e} >= 5e-3"
        );
    }
}

#[test]
fn test_sparse_merge_2row_vs_1row_parity_and_speedup() {
    if !has_cuda_gpu() {
        eprintln!("skipping CUDA test: no GPU detected");
        return;
    }
    let stream = CudaStream::new().unwrap();
    let max_ctx = 12_288usize;
    let max_rows = 1024usize;
    let q_dim = N_HEAD * HEAD_DIM;
    let split_bytes = 24 * 1024 * 1024usize;

    let mut d_k_fp8 = DeviceBuf::alloc(max_ctx * N_HEAD_KV * HEAD_DIM).unwrap();
    let mut d_v_fp8 = DeviceBuf::alloc(max_ctx * N_HEAD_KV * HEAD_DIM).unwrap();
    let mut d_k_nv4 = DeviceBuf::alloc(max_ctx * N_HEAD_KV * 128).unwrap();
    let mut d_v_nv4 = DeviceBuf::alloc(max_ctx * N_HEAD_KV * 128).unwrap();
    let mut d_k_scl = DeviceBuf::alloc(max_ctx * N_HEAD_KV * 32).unwrap();
    let mut d_v_scl = DeviceBuf::alloc(max_ctx * N_HEAD_KV * 32).unwrap();
    let mut d_idx_k_blk = DeviceBuf::alloc((max_ctx / 4) * 128).unwrap();
    let mut d_split = DeviceBuf::alloc(split_bytes).unwrap();

    let mut seed = 0x51a0_0002u64;
    populate_kv_and_idx_caches(
        &stream,
        max_ctx,
        &mut seed,
        Some(&mut d_k_fp8),
        Some(&mut d_v_fp8),
        Some((&mut d_k_nv4, &mut d_k_scl)),
        Some((&mut d_v_nv4, &mut d_v_scl)),
        &mut d_idx_k_blk,
    );

    let mut d_q = DeviceBuf::alloc(max_rows * q_dim * 4).unwrap();
    let mut d_g = DeviceBuf::alloc(max_rows * q_dim * 4).unwrap();
    let mut d_iq = DeviceBuf::alloc(max_rows * 512 * 4).unwrap();
    let mut d_out_1row = DeviceBuf::alloc(max_rows * q_dim * 4).unwrap();
    let mut d_out_2row = DeviceBuf::alloc(max_rows * q_dim * 4).unwrap();

    // Cases include: high-overlap prompt-like pairs (~90-100% block overlap), uncorrelated pairs,
    // odd rows, boundary straddling seq_len == budget, and adversarial disjoint pairs.
    #[derive(Clone, Copy)]
    enum IqMode {
        HighOverlap,
        Uncorrelated,
        Disjoint,
    }
    struct Case {
        name: &'static str,
        rows: usize,
        pos_start: i32,
        iq_mode: IqMode,
        nvfp4: bool,
        bench: bool,
    }
    let cases = [
        Case {
            name: "fp8_hiovl_256_pos8192",
            rows: 256,
            pos_start: 8192,
            iq_mode: IqMode::HighOverlap,
            nvfp4: false,
            bench: true,
        },
        Case {
            name: "nvfp4_hiovl_256_pos8192",
            rows: 256,
            pos_start: 8192,
            iq_mode: IqMode::HighOverlap,
            nvfp4: true,
            bench: true,
        },
        Case {
            name: "fp8_hiovl_1024_pos8192",
            rows: 1024,
            pos_start: 8192,
            iq_mode: IqMode::HighOverlap,
            nvfp4: false,
            bench: true,
        },
        Case {
            name: "nvfp4_hiovl_1024_pos8192",
            rows: 1024,
            pos_start: 8192,
            iq_mode: IqMode::HighOverlap,
            nvfp4: true,
            bench: true,
        },
        Case {
            name: "fp8_uncorr_256_pos8192",
            rows: 256,
            pos_start: 8192,
            iq_mode: IqMode::Uncorrelated,
            nvfp4: false,
            bench: false,
        },
        Case {
            name: "fp8_odd_129_pos4096",
            rows: 129,
            pos_start: 4096,
            iq_mode: IqMode::Uncorrelated,
            nvfp4: false,
            bench: false,
        },
        Case {
            name: "nvfp4_odd_129_pos4096",
            rows: 129,
            pos_start: 4096,
            iq_mode: IqMode::Uncorrelated,
            nvfp4: true,
            bench: false,
        },
        Case {
            name: "fp8_boundary_even_pos2032",
            rows: 32,
            pos_start: 2032,
            iq_mode: IqMode::Uncorrelated,
            nvfp4: false,
            bench: false,
        },
        Case {
            name: "fp8_boundary_odd_pair_pos2033",
            rows: 32,
            pos_start: 2033,
            iq_mode: IqMode::Uncorrelated,
            nvfp4: false,
            bench: false,
        },
        Case {
            name: "fp8_disjoint_pairs_64_pos6144",
            rows: 64,
            pos_start: 6144,
            iq_mode: IqMode::Disjoint,
            nvfp4: false,
            bench: false,
        },
        Case {
            name: "nvfp4_disjoint_pairs_64_pos6144",
            rows: 64,
            pos_start: 6144,
            iq_mode: IqMode::Disjoint,
            nvfp4: true,
            bench: false,
        },
    ];

    for c in &cases {
        let h_q: Vec<f32> = (0..c.rows * q_dim)
            .map(|_| lcg_f32(&mut seed) * 0.4)
            .collect();
        let h_g: Vec<f32> = (0..c.rows * q_dim)
            .map(|_| lcg_f32(&mut seed) * 0.6)
            .collect();
        let mut h_iq = vec![0.0f32; c.rows * 512];
        for r in 0..c.rows {
            for j in 0..512 {
                h_iq[r * 512 + j] = match c.iq_mode {
                    IqMode::HighOverlap => {
                        if (r & 1) == 0 {
                            0.25 + lcg_f32(&mut seed) * 0.3
                        } else {
                            // Identical idx_q for pair -> measures peak 2-row TC speedup (100% block overlap)
                            h_iq[(r - 1) * 512 + j]
                        }
                    }
                    IqMode::Uncorrelated => 0.25 + lcg_f32(&mut seed) * 0.3,
                    IqMode::Disjoint => {
                        let sign = if (r & 1) == 0 { 1.0f32 } else { -1.0f32 };
                        sign * (0.5 + lcg_f32(&mut seed) * 0.4)
                    }
                };
            }
        }
        d_q.copy_from_host_async(f32_as_bytes(&h_q), &stream)
            .unwrap();
        d_g.copy_from_host_async(f32_as_bytes(&h_g), &stream)
            .unwrap();
        d_iq.copy_from_host_async(f32_as_bytes(&h_iq), &stream)
            .unwrap();
        stream.sync().unwrap();

        let mut run = |two_row: bool, out: &mut DeviceBuf| {
            unsafe { ffi::barbatos_set_qsa_prefill_sparse_2row(if two_row { 1 } else { 0 }) };
            let rc = if c.nvfp4 {
                unsafe {
                    ffi::barbatos_qwen4_qsa_prefill_2stage_nvfp4_f32(
                        d_q.as_ptr() as *const f32,
                        d_g.as_ptr() as *const f32,
                        d_k_nv4.as_ptr() as *const u8,
                        d_v_nv4.as_ptr() as *const u8,
                        d_k_scl.as_ptr() as *const u8,
                        d_v_scl.as_ptr() as *const u8,
                        d_iq.as_ptr() as *const f32,
                        d_idx_k_blk.as_ptr() as *const u8,
                        out.as_mut_ptr() as *mut f32,
                        d_split.as_mut_ptr(),
                        split_bytes,
                        c.rows as i32,
                        c.pos_start,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        HEAD_DIM as i32,
                        BUDGET as i32,
                        stream.raw(),
                    )
                }
            } else {
                unsafe {
                    ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                        d_q.as_ptr() as *const f32,
                        d_g.as_ptr() as *const f32,
                        d_k_fp8.as_ptr() as *const u8,
                        d_v_fp8.as_ptr() as *const u8,
                        d_iq.as_ptr() as *const f32,
                        d_idx_k_blk.as_ptr() as *const u8,
                        out.as_mut_ptr() as *mut f32,
                        d_split.as_mut_ptr(),
                        split_bytes,
                        c.rows as i32,
                        c.pos_start,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        HEAD_DIM as i32,
                        BUDGET as i32,
                        stream.raw(),
                    )
                }
            };
            check(rc).unwrap();
        };

        run(false, &mut d_out_1row);
        run(true, &mut d_out_2row);
        let o1 = read_f32(&d_out_1row, c.rows * q_dim, &stream);
        let o2 = read_f32(&d_out_2row, c.rows * q_dim, &stream);
        let err = max_abs_diff(&o1, &o2);

        if c.bench {
            let t1 = time_ms(&stream, 3, 20, || run(false, &mut d_out_1row));
            let t2 = time_ms(&stream, 3, 20, || run(true, &mut d_out_2row));
            println!(
                "[sparse_2row] {}: max_abs_err={err:.3e} | 1row={t1:.3}ms 2row={t2:.3}ms ({:.2}x)",
                c.name,
                t1 / t2
            );
        } else {
            println!("[sparse_2row] {}: max_abs_err={err:.3e}", c.name);
        }
        assert!(
            err < 1e-3,
            "{}: 2-row vs 1-row max_abs_err={err:.3e} >= 1e-3",
            c.name
        );
    }
    unsafe { ffi::barbatos_set_qsa_prefill_sparse_2row(-1) };
}

#[test]
fn test_dynamic_split_scratch_multiwave_vs_singlewave_parity() {
    if !has_cuda_gpu() {
        eprintln!("skipping CUDA test: no GPU detected");
        return;
    }
    let stream = CudaStream::new().unwrap();
    let max_ctx = 16_384usize;
    let rows = 512usize;
    let pos_start = 15_872i32; // max_seq = 16384 -> max_n_blocks = 3840 -> per_row_bytes ~ 8704 B
    let q_dim = N_HEAD * HEAD_DIM;
    let big_scratch = 32 * 1024 * 1024usize;
    // 5 MiB total -> ~0.99 MiB avail -> wave_rows = 96 -> 6 waves for 512 rows!
    let small_scratch = 5 * 1024 * 1024usize;

    let mut d_k_fp8 = DeviceBuf::alloc(max_ctx * N_HEAD_KV * HEAD_DIM).unwrap();
    let mut d_v_fp8 = DeviceBuf::alloc(max_ctx * N_HEAD_KV * HEAD_DIM).unwrap();
    let mut d_k_nv4 = DeviceBuf::alloc(max_ctx * N_HEAD_KV * 128).unwrap();
    let mut d_v_nv4 = DeviceBuf::alloc(max_ctx * N_HEAD_KV * 128).unwrap();
    let mut d_k_scl = DeviceBuf::alloc(max_ctx * N_HEAD_KV * 32).unwrap();
    let mut d_v_scl = DeviceBuf::alloc(max_ctx * N_HEAD_KV * 32).unwrap();
    let mut d_idx_k_blk = DeviceBuf::alloc((max_ctx / 4) * 128).unwrap();
    let mut d_split = DeviceBuf::alloc(big_scratch).unwrap();

    let mut seed = 0x51a0_0003u64;
    populate_kv_and_idx_caches(
        &stream,
        max_ctx,
        &mut seed,
        Some(&mut d_k_fp8),
        Some(&mut d_v_fp8),
        Some((&mut d_k_nv4, &mut d_k_scl)),
        Some((&mut d_v_nv4, &mut d_v_scl)),
        &mut d_idx_k_blk,
    );

    let h_q: Vec<f32> = (0..rows * q_dim)
        .map(|_| lcg_f32(&mut seed) * 0.4)
        .collect();
    let h_g: Vec<f32> = (0..rows * q_dim)
        .map(|_| lcg_f32(&mut seed) * 0.6)
        .collect();
    let h_iq: Vec<f32> = (0..rows * 512)
        .map(|_| 0.25 + lcg_f32(&mut seed) * 0.3)
        .collect();
    let mut d_q = DeviceBuf::alloc(rows * q_dim * 4).unwrap();
    let mut d_g = DeviceBuf::alloc(rows * q_dim * 4).unwrap();
    let mut d_iq = DeviceBuf::alloc(rows * 512 * 4).unwrap();
    let mut d_out_multi = DeviceBuf::alloc(rows * q_dim * 4).unwrap();
    let mut d_out_single = DeviceBuf::alloc(rows * q_dim * 4).unwrap();
    d_q.copy_from_host_async(f32_as_bytes(&h_q), &stream)
        .unwrap();
    d_g.copy_from_host_async(f32_as_bytes(&h_g), &stream)
        .unwrap();
    d_iq.copy_from_host_async(f32_as_bytes(&h_iq), &stream)
        .unwrap();
    stream.sync().unwrap();

    for &nvfp4 in &[false, true] {
        let mut run = |cap_bytes: usize, out: &mut DeviceBuf| {
            let rc = if nvfp4 {
                unsafe {
                    ffi::barbatos_qwen4_qsa_prefill_2stage_nvfp4_f32(
                        d_q.as_ptr() as *const f32,
                        d_g.as_ptr() as *const f32,
                        d_k_nv4.as_ptr() as *const u8,
                        d_v_nv4.as_ptr() as *const u8,
                        d_k_scl.as_ptr() as *const u8,
                        d_v_scl.as_ptr() as *const u8,
                        d_iq.as_ptr() as *const f32,
                        d_idx_k_blk.as_ptr() as *const u8,
                        out.as_mut_ptr() as *mut f32,
                        d_split.as_mut_ptr(),
                        cap_bytes,
                        rows as i32,
                        pos_start,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        HEAD_DIM as i32,
                        BUDGET as i32,
                        stream.raw(),
                    )
                }
            } else {
                unsafe {
                    ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                        d_q.as_ptr() as *const f32,
                        d_g.as_ptr() as *const f32,
                        d_k_fp8.as_ptr() as *const u8,
                        d_v_fp8.as_ptr() as *const u8,
                        d_iq.as_ptr() as *const f32,
                        d_idx_k_blk.as_ptr() as *const u8,
                        out.as_mut_ptr() as *mut f32,
                        d_split.as_mut_ptr(),
                        cap_bytes,
                        rows as i32,
                        pos_start,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        HEAD_DIM as i32,
                        BUDGET as i32,
                        stream.raw(),
                    )
                }
            };
            check(rc).unwrap();
        };

        run(small_scratch, &mut d_out_multi);
        run(big_scratch, &mut d_out_single);
        let om = read_f32(&d_out_multi, rows * q_dim, &stream);
        let os = read_f32(&d_out_single, rows * q_dim, &stream);
        let err = max_abs_diff(&om, &os);

        let t_multi = time_ms(&stream, 2, 10, || run(small_scratch, &mut d_out_multi));
        let t_single = time_ms(&stream, 2, 10, || run(big_scratch, &mut d_out_single));
        println!(
            "[dynamic_scratch] nvfp4={nvfp4}: multiwave(5MiB)={t_multi:.3}ms vs singlewave(32MiB)={t_single:.3}ms ({:.2}x) | max_abs_err={err:.3e}",
            t_multi / t_single
        );
        assert_eq!(err, 0.0, "multiwave vs singlewave must be bit-identical");
    }
}

#[test]
fn test_b1_pdl_prep_all_dpos_multi_parity_and_cuda_graph() {
    if !has_cuda_gpu() {
        eprintln!("skipping CUDA test: no GPU detected");
        return;
    }
    let stream = CudaStream::new().unwrap();
    let max_ctx = 4200usize;
    let q_proj_dim = N_HEAD * 2 * HEAD_DIM;
    let kv_dim = N_HEAD_KV * HEAD_DIM;
    let q_dim = N_HEAD * HEAD_DIM;
    let split_bytes = 12 * 1024 * 1024usize;
    let q8_row_bytes = (q_dim / 32) * 48;

    let mut d_q_norm = DeviceBuf::alloc(HEAD_DIM * 4).unwrap();
    let mut d_k_norm = DeviceBuf::alloc(HEAD_DIM * 4).unwrap();
    let mut d_iq_norm = DeviceBuf::alloc(128 * 4).unwrap();
    let mut d_ik_norm = DeviceBuf::alloc(128 * 4).unwrap();
    let mut seed = 0x51a0_0004u64;
    let h_qn: Vec<f32> = (0..HEAD_DIM)
        .map(|_| 0.8 + lcg_f32(&mut seed) * 0.2)
        .collect();
    let h_kn: Vec<f32> = (0..HEAD_DIM)
        .map(|_| 0.8 + lcg_f32(&mut seed) * 0.2)
        .collect();
    let h_iqn: Vec<f32> = (0..128).map(|_| 0.8 + lcg_f32(&mut seed) * 0.2).collect();
    let h_ikn: Vec<f32> = (0..128).map(|_| 0.8 + lcg_f32(&mut seed) * 0.2).collect();
    d_q_norm
        .copy_from_host_async(f32_as_bytes(&h_qn), &stream)
        .unwrap();
    d_k_norm
        .copy_from_host_async(f32_as_bytes(&h_kn), &stream)
        .unwrap();
    d_iq_norm
        .copy_from_host_async(f32_as_bytes(&h_iqn), &stream)
        .unwrap();
    d_ik_norm
        .copy_from_host_async(f32_as_bytes(&h_ikn), &stream)
        .unwrap();

    for &nvfp4 in &[false, true] {
        let kv_bytes = if nvfp4 {
            max_ctx * N_HEAD_KV * 128
        } else {
            max_ctx * N_HEAD_KV * HEAD_DIM
        };
        let scl_bytes = max_ctx * N_HEAD_KV * 32;
        let blk_bytes = (max_ctx / 4) * 128;
        let raw_bytes = 32 * 128 * 4;

        // Twin KV + indexer caches: legacy vs fused PDL
        let mut k_ref = DeviceBuf::alloc(kv_bytes).unwrap();
        let mut v_ref = DeviceBuf::alloc(kv_bytes).unwrap();
        let mut ks_ref = DeviceBuf::alloc(scl_bytes).unwrap();
        let mut vs_ref = DeviceBuf::alloc(scl_bytes).unwrap();
        let mut raw_ref = DeviceBuf::alloc(raw_bytes).unwrap();
        let mut blk_ref = DeviceBuf::alloc(blk_bytes).unwrap();

        let mut k_new = DeviceBuf::alloc(kv_bytes).unwrap();
        let mut v_new = DeviceBuf::alloc(kv_bytes).unwrap();
        let mut ks_new = DeviceBuf::alloc(scl_bytes).unwrap();
        let mut vs_new = DeviceBuf::alloc(scl_bytes).unwrap();
        let mut raw_new = DeviceBuf::alloc(raw_bytes).unwrap();
        let mut blk_new = DeviceBuf::alloc(blk_bytes).unwrap();

        // Populate prefix [0..4096) identically in both caches so sparse decode is active!
        if nvfp4 {
            populate_kv_and_idx_caches(
                &stream,
                4096,
                &mut seed,
                None,
                None,
                Some((&mut k_ref, &mut ks_ref)),
                Some((&mut v_ref, &mut vs_ref)),
                &mut blk_ref,
            );
        } else {
            populate_kv_and_idx_caches(
                &stream,
                4096,
                &mut seed,
                Some(&mut k_ref),
                Some(&mut v_ref),
                None,
                None,
                &mut blk_ref,
            );
        }
        // Seed raw ring with deterministic non-zero values to test partial-block carry!
        let h_raw_init: Vec<f32> = (0..32 * 128).map(|_| lcg_f32(&mut seed) * 0.5).collect();
        raw_ref
            .copy_from_host_async(f32_as_bytes(&h_raw_init), &stream)
            .unwrap();
        raw_new
            .copy_from_host_async(f32_as_bytes(&h_raw_init), &stream)
            .unwrap();

        let h_k_init = read_u8(&k_ref, kv_bytes, &stream);
        let h_v_init = read_u8(&v_ref, kv_bytes, &stream);
        let h_ks_init = read_u8(&ks_ref, scl_bytes, &stream);
        let h_vs_init = read_u8(&vs_ref, scl_bytes, &stream);
        let h_blk_init = read_u8(&blk_ref, blk_bytes, &stream);
        k_new.copy_from_host_async(&h_k_init, &stream).unwrap();
        v_new.copy_from_host_async(&h_v_init, &stream).unwrap();
        ks_new.copy_from_host_async(&h_ks_init, &stream).unwrap();
        vs_new.copy_from_host_async(&h_vs_init, &stream).unwrap();
        blk_new.copy_from_host_async(&h_blk_init, &stream).unwrap();

        let mut d_q_proj = DeviceBuf::alloc(8 * q_proj_dim * 4).unwrap();
        let mut d_k_proj = DeviceBuf::alloc(8 * kv_dim * 4).unwrap();
        let mut d_v_proj = DeviceBuf::alloc(8 * kv_dim * 4).unwrap();
        let mut d_iq_in = DeviceBuf::alloc(8 * 512 * 4).unwrap();
        let mut d_ik_in = DeviceBuf::alloc(8 * 128 * 4).unwrap();

        let mut d_q_ref = DeviceBuf::alloc(8 * q_dim * 4).unwrap();
        let mut d_g_ref = DeviceBuf::alloc(8 * q_dim * 4).unwrap();
        let mut d_iq_ref = DeviceBuf::alloc(8 * 512 * 4).unwrap();
        let mut d_q8_ref = DeviceBuf::alloc(8 * q8_row_bytes).unwrap();

        let mut d_q_new = DeviceBuf::alloc(8 * q_dim * 4).unwrap();
        let mut d_g_new = DeviceBuf::alloc(8 * q_dim * 4).unwrap();
        let mut d_iq_new = DeviceBuf::alloc(8 * 512 * 4).unwrap();
        let mut d_q8_new = DeviceBuf::alloc(8 * q8_row_bytes).unwrap();
        let mut d_q8_grp = DeviceBuf::alloc(8 * q8_row_bytes).unwrap();

        let mut d_pos = DeviceBuf::alloc(4).unwrap();
        let mut d_split = DeviceBuf::alloc(split_bytes).unwrap();
        // Poison split_scratch with non-zero bytes so folded zero_hist MUST actually zero g_hist!
        let poison = vec![0x5Au8; split_bytes];
        d_split.copy_from_host_async(&poison, &stream).unwrap();
        stream.sync().unwrap();

        for &(k_rows, pos_start) in &[
            (1usize, 2047i32),
            (4usize, 2046i32),
            (4usize, 4094i32),
            (8usize, 4095i32),
            (8usize, 4098i32),
        ] {
            let h_qp: Vec<f32> = (0..k_rows * q_proj_dim)
                .map(|_| lcg_f32(&mut seed) * 0.4)
                .collect();
            let h_kp: Vec<f32> = (0..k_rows * kv_dim)
                .map(|_| lcg_f32(&mut seed) * 0.4)
                .collect();
            let h_vp: Vec<f32> = (0..k_rows * kv_dim)
                .map(|_| lcg_f32(&mut seed) * 0.4)
                .collect();
            let h_iqi: Vec<f32> = (0..k_rows * 512)
                .map(|_| 0.25 + lcg_f32(&mut seed) * 0.3)
                .collect();
            let h_iki: Vec<f32> = (0..k_rows * 128)
                .map(|_| 0.25 + lcg_f32(&mut seed) * 0.3)
                .collect();
            d_q_proj
                .copy_from_host_async(f32_as_bytes(&h_qp), &stream)
                .unwrap();
            d_k_proj
                .copy_from_host_async(f32_as_bytes(&h_kp), &stream)
                .unwrap();
            d_v_proj
                .copy_from_host_async(f32_as_bytes(&h_vp), &stream)
                .unwrap();
            d_iq_in
                .copy_from_host_async(f32_as_bytes(&h_iqi), &stream)
                .unwrap();
            d_ik_in
                .copy_from_host_async(f32_as_bytes(&h_iki), &stream)
                .unwrap();
            d_pos
                .copy_from_host_async(i32_as_bytes(&[pos_start]), &stream)
                .unwrap();

            // 1) Legacy 3-4 launch prep + splitk (with separate zero_hist)
            d_split.copy_from_host_async(&poison, &stream).unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_qsa_q_prep_dpos_f32(
                    d_q_proj.as_ptr() as *const f32,
                    d_q_norm.as_ptr() as *const f32,
                    d_q_ref.as_mut_ptr() as *mut f32,
                    d_g_ref.as_mut_ptr() as *mut f32,
                    k_rows as i32,
                    d_pos.as_ptr() as *const i32,
                    N_HEAD as i32,
                    HEAD_DIM as i32,
                    N_ROT,
                    ROPE_THETA,
                    EPS,
                    stream.raw(),
                )
            })
            .unwrap();
            if nvfp4 {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_kv_commit_dpos_nvfp4_f32(
                        d_k_proj.as_ptr() as *const f32,
                        d_v_proj.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        k_ref.as_mut_ptr() as *mut u8,
                        v_ref.as_mut_ptr() as *mut u8,
                        ks_ref.as_mut_ptr() as *mut u8,
                        vs_ref.as_mut_ptr() as *mut u8,
                        k_rows as i32,
                        d_pos.as_ptr() as *const i32,
                        max_ctx as i32,
                        N_HEAD_KV as i32,
                        HEAD_DIM as i32,
                        N_ROT,
                        ROPE_THETA,
                        EPS,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_kv_commit_dpos_f32(
                        d_k_proj.as_ptr() as *const f32,
                        d_v_proj.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        k_ref.as_mut_ptr() as *mut u8,
                        v_ref.as_mut_ptr() as *mut u8,
                        k_rows as i32,
                        d_pos.as_ptr() as *const i32,
                        max_ctx as i32,
                        N_HEAD_KV as i32,
                        HEAD_DIM as i32,
                        N_ROT,
                        ROPE_THETA,
                        EPS,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            check(unsafe {
                ffi::barbatos_qwen4_qsa_indexer_prep_dpos_f32(
                    d_iq_in.as_ptr() as *const f32,
                    d_ik_in.as_ptr() as *const f32,
                    d_iq_norm.as_ptr() as *const f32,
                    d_ik_norm.as_ptr() as *const f32,
                    d_iq_ref.as_mut_ptr() as *mut f32,
                    raw_ref.as_mut_ptr() as *mut f32,
                    blk_ref.as_mut_ptr() as *mut u8,
                    k_rows as i32,
                    d_pos.as_ptr() as *const i32,
                    max_ctx as i32,
                    N_ROT,
                    ROPE_THETA,
                    EPS,
                    stream.raw(),
                )
            })
            .unwrap();
            if nvfp4 {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_nvfp4_f32(
                        d_q_ref.as_ptr() as *const f32,
                        d_g_ref.as_ptr() as *const f32,
                        k_ref.as_ptr() as *const u8,
                        v_ref.as_ptr() as *const u8,
                        ks_ref.as_ptr() as *const u8,
                        vs_ref.as_ptr() as *const u8,
                        d_iq_ref.as_ptr() as *const f32,
                        blk_ref.as_ptr() as *const u8,
                        d_q8_ref.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        k_rows as i32,
                        d_pos.as_ptr() as *const i32,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        BUDGET as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_f32(
                        d_q_ref.as_ptr() as *const f32,
                        d_g_ref.as_ptr() as *const f32,
                        k_ref.as_ptr() as *const u8,
                        v_ref.as_ptr() as *const u8,
                        d_iq_ref.as_ptr() as *const f32,
                        blk_ref.as_ptr() as *const u8,
                        d_q8_ref.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        k_rows as i32,
                        d_pos.as_ptr() as *const i32,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        BUDGET as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }

            // 2) Fused PDL prep_all_dpos_multi (folds zero_hist!) + splitk_q8_dpos_prezeroed
            d_split.copy_from_host_async(&poison, &stream).unwrap();
            if nvfp4 {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_nvfp4_f32(
                        d_q_proj.as_ptr() as *const f32,
                        d_k_proj.as_ptr() as *const f32,
                        d_v_proj.as_ptr() as *const f32,
                        d_q_norm.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        d_iq_in.as_ptr() as *const f32,
                        d_ik_in.as_ptr() as *const f32,
                        d_iq_norm.as_ptr() as *const f32,
                        d_ik_norm.as_ptr() as *const f32,
                        d_q_new.as_mut_ptr() as *mut f32,
                        d_g_new.as_mut_ptr() as *mut f32,
                        k_new.as_mut_ptr() as *mut u8,
                        v_new.as_mut_ptr() as *mut u8,
                        ks_new.as_mut_ptr() as *mut u8,
                        vs_new.as_mut_ptr() as *mut u8,
                        d_iq_new.as_mut_ptr() as *mut f32,
                        raw_new.as_mut_ptr() as *mut f32,
                        blk_new.as_mut_ptr() as *mut u8,
                        d_split.as_mut_ptr(),
                        k_rows as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        max_ctx as i32,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        HEAD_DIM as i32,
                        N_ROT,
                        ROPE_THETA,
                        EPS,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_nvfp4_f32(
                        d_q_new.as_ptr() as *const f32,
                        d_g_new.as_ptr() as *const f32,
                        k_new.as_ptr() as *const u8,
                        v_new.as_ptr() as *const u8,
                        ks_new.as_ptr() as *const u8,
                        vs_new.as_ptr() as *const u8,
                        d_iq_new.as_ptr() as *const f32,
                        blk_new.as_ptr() as *const u8,
                        d_q8_new.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        k_rows as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        BUDGET as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_f32(
                        d_q_proj.as_ptr() as *const f32,
                        d_k_proj.as_ptr() as *const f32,
                        d_v_proj.as_ptr() as *const f32,
                        d_q_norm.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        d_iq_in.as_ptr() as *const f32,
                        d_ik_in.as_ptr() as *const f32,
                        d_iq_norm.as_ptr() as *const f32,
                        d_ik_norm.as_ptr() as *const f32,
                        d_q_new.as_mut_ptr() as *mut f32,
                        d_g_new.as_mut_ptr() as *mut f32,
                        k_new.as_mut_ptr() as *mut u8,
                        v_new.as_mut_ptr() as *mut u8,
                        d_iq_new.as_mut_ptr() as *mut f32,
                        raw_new.as_mut_ptr() as *mut f32,
                        blk_new.as_mut_ptr() as *mut u8,
                        d_split.as_mut_ptr(),
                        k_rows as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        max_ctx as i32,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        HEAD_DIM as i32,
                        N_ROT,
                        ROPE_THETA,
                        EPS,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_f32(
                        d_q_new.as_ptr() as *const f32,
                        d_g_new.as_ptr() as *const f32,
                        k_new.as_ptr() as *const u8,
                        v_new.as_ptr() as *const u8,
                        d_iq_new.as_ptr() as *const f32,
                        blk_new.as_ptr() as *const u8,
                        d_q8_new.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        k_rows as i32,
                        0,
                        d_pos.as_ptr() as *const i32,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        BUDGET as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }

            let q_err = max_abs_diff(
                &read_f32(&d_q_ref, k_rows * q_dim, &stream),
                &read_f32(&d_q_new, k_rows * q_dim, &stream),
            );
            let g_err = max_abs_diff(
                &read_f32(&d_g_ref, k_rows * q_dim, &stream),
                &read_f32(&d_g_new, k_rows * q_dim, &stream),
            );
            let iq_err = max_abs_diff(
                &read_f32(&d_iq_ref, k_rows * 512, &stream),
                &read_f32(&d_iq_new, k_rows * 512, &stream),
            );
            let raw_err = max_abs_diff(
                &read_f32(&raw_ref, 32 * 128, &stream),
                &read_f32(&raw_new, 32 * 128, &stream),
            );
            assert_eq!(
                read_u8(&k_ref, kv_bytes, &stream),
                read_u8(&k_new, kv_bytes, &stream),
                "k_cache mismatch"
            );
            assert_eq!(
                read_u8(&v_ref, kv_bytes, &stream),
                read_u8(&v_new, kv_bytes, &stream),
                "v_cache mismatch"
            );
            if nvfp4 {
                assert_eq!(
                    read_u8(&ks_ref, scl_bytes, &stream),
                    read_u8(&ks_new, scl_bytes, &stream),
                    "k_scl mismatch"
                );
                assert_eq!(
                    read_u8(&vs_ref, scl_bytes, &stream),
                    read_u8(&vs_new, scl_bytes, &stream),
                    "v_scl mismatch"
                );
            }
            assert_eq!(
                read_u8(&blk_ref, blk_bytes, &stream),
                read_u8(&blk_new, blk_bytes, &stream),
                "idx_k_blk mismatch"
            );

            let q8_ref_b = read_u8(&d_q8_ref, k_rows * q8_row_bytes, &stream);
            let q8_new_b = read_u8(&d_q8_new, k_rows * q8_row_bytes, &stream);
            let out_err = max_abs_diff(
                &dequant_smem_q8_1(&q8_ref_b, k_rows * q_dim),
                &dequant_smem_q8_1(&q8_new_b, k_rows * q_dim),
            );
            assert!(q_err < 1e-6 && g_err == 0.0 && iq_err < 1e-6 && raw_err == 0.0);
            assert!(
                out_err < 1e-5,
                "nvfp4={nvfp4} K={k_rows} pos={pos_start}: out_err={out_err:.3e}"
            );
            println!(
                "[prep_all_dpos_multi] nvfp4={nvfp4} K={k_rows} pos={pos_start}: q_err={q_err:.1e} iq_err={iq_err:.1e} out_err={out_err:.1e} kv/blk=EXACT"
            );
        }

        // 3) CUDA Graph capture & replay parity (0.0e0 diff!) + timing benchmark for K=8!
        let k_rows = 8usize;
        let pos_cap = 4096i32;
        d_pos
            .copy_from_host_async(i32_as_bytes(&[pos_cap]), &stream)
            .unwrap();
        stream.sync().unwrap();

        CudaGraphExec::begin_capture(&stream).unwrap();
        if nvfp4 {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_nvfp4_f32(
                    d_q_proj.as_ptr() as *const f32,
                    d_k_proj.as_ptr() as *const f32,
                    d_v_proj.as_ptr() as *const f32,
                    d_q_norm.as_ptr() as *const f32,
                    d_k_norm.as_ptr() as *const f32,
                    d_iq_in.as_ptr() as *const f32,
                    d_ik_in.as_ptr() as *const f32,
                    d_iq_norm.as_ptr() as *const f32,
                    d_ik_norm.as_ptr() as *const f32,
                    d_q_new.as_mut_ptr() as *mut f32,
                    d_g_new.as_mut_ptr() as *mut f32,
                    k_new.as_mut_ptr() as *mut u8,
                    v_new.as_mut_ptr() as *mut u8,
                    ks_new.as_mut_ptr() as *mut u8,
                    vs_new.as_mut_ptr() as *mut u8,
                    d_iq_new.as_mut_ptr() as *mut f32,
                    raw_new.as_mut_ptr() as *mut f32,
                    blk_new.as_mut_ptr() as *mut u8,
                    d_split.as_mut_ptr(),
                    k_rows as i32,
                    0,
                    d_pos.as_ptr() as *const i32,
                    max_ctx as i32,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    HEAD_DIM as i32,
                    N_ROT,
                    ROPE_THETA,
                    EPS,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_nvfp4_f32(
                    d_q_new.as_ptr() as *const f32,
                    d_g_new.as_ptr() as *const f32,
                    k_new.as_ptr() as *const u8,
                    v_new.as_ptr() as *const u8,
                    ks_new.as_ptr() as *const u8,
                    vs_new.as_ptr() as *const u8,
                    d_iq_new.as_ptr() as *const f32,
                    blk_new.as_ptr() as *const u8,
                    d_q8_grp.as_mut_ptr(),
                    d_split.as_mut_ptr(),
                    k_rows as i32,
                    0,
                    d_pos.as_ptr() as *const i32,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    BUDGET as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        } else {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_f32(
                    d_q_proj.as_ptr() as *const f32,
                    d_k_proj.as_ptr() as *const f32,
                    d_v_proj.as_ptr() as *const f32,
                    d_q_norm.as_ptr() as *const f32,
                    d_k_norm.as_ptr() as *const f32,
                    d_iq_in.as_ptr() as *const f32,
                    d_ik_in.as_ptr() as *const f32,
                    d_iq_norm.as_ptr() as *const f32,
                    d_ik_norm.as_ptr() as *const f32,
                    d_q_new.as_mut_ptr() as *mut f32,
                    d_g_new.as_mut_ptr() as *mut f32,
                    k_new.as_mut_ptr() as *mut u8,
                    v_new.as_mut_ptr() as *mut u8,
                    d_iq_new.as_mut_ptr() as *mut f32,
                    raw_new.as_mut_ptr() as *mut f32,
                    blk_new.as_mut_ptr() as *mut u8,
                    d_split.as_mut_ptr(),
                    k_rows as i32,
                    0,
                    d_pos.as_ptr() as *const i32,
                    max_ctx as i32,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    HEAD_DIM as i32,
                    N_ROT,
                    ROPE_THETA,
                    EPS,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_f32(
                    d_q_new.as_ptr() as *const f32,
                    d_g_new.as_ptr() as *const f32,
                    k_new.as_ptr() as *const u8,
                    v_new.as_ptr() as *const u8,
                    d_iq_new.as_ptr() as *const f32,
                    blk_new.as_ptr() as *const u8,
                    d_q8_grp.as_mut_ptr(),
                    d_split.as_mut_ptr(),
                    k_rows as i32,
                    0,
                    d_pos.as_ptr() as *const i32,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    BUDGET as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        let graph = CudaGraphExec::end_capture(&stream).unwrap();

        // Replay twice at dynamic pos=4104 and compare bit-exact 0.0e0 diff!
        d_pos
            .copy_from_host_async(i32_as_bytes(&[4104i32]), &stream)
            .unwrap();
        graph.launch(&stream).unwrap();
        let g1 = read_u8(&d_q8_grp, k_rows * q8_row_bytes, &stream);
        graph.launch(&stream).unwrap();
        let g2 = read_u8(&d_q8_grp, k_rows * q8_row_bytes, &stream);
        assert_eq!(g1, g2, "CUDA Graph replay must be bit-exact (0.0e0 diff)");

        // Benchmark fused PDL graph vs legacy eager sequence (K=8)
        let t_fused_graph = time_ms(&stream, 5, 50, || {
            graph.launch(&stream).unwrap();
        });
        let t_legacy = time_ms(&stream, 5, 50, || {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_q_prep_dpos_f32(
                    d_q_proj.as_ptr() as *const f32,
                    d_q_norm.as_ptr() as *const f32,
                    d_q_ref.as_mut_ptr() as *mut f32,
                    d_g_ref.as_mut_ptr() as *mut f32,
                    k_rows as i32,
                    d_pos.as_ptr() as *const i32,
                    N_HEAD as i32,
                    HEAD_DIM as i32,
                    N_ROT,
                    ROPE_THETA,
                    EPS,
                    stream.raw(),
                )
            })
            .unwrap();
            if nvfp4 {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_kv_commit_dpos_nvfp4_f32(
                        d_k_proj.as_ptr() as *const f32,
                        d_v_proj.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        k_ref.as_mut_ptr() as *mut u8,
                        v_ref.as_mut_ptr() as *mut u8,
                        ks_ref.as_mut_ptr() as *mut u8,
                        vs_ref.as_mut_ptr() as *mut u8,
                        k_rows as i32,
                        d_pos.as_ptr() as *const i32,
                        max_ctx as i32,
                        N_HEAD_KV as i32,
                        HEAD_DIM as i32,
                        N_ROT,
                        ROPE_THETA,
                        EPS,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_kv_commit_dpos_f32(
                        d_k_proj.as_ptr() as *const f32,
                        d_v_proj.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        k_ref.as_mut_ptr() as *mut u8,
                        v_ref.as_mut_ptr() as *mut u8,
                        k_rows as i32,
                        d_pos.as_ptr() as *const i32,
                        max_ctx as i32,
                        N_HEAD_KV as i32,
                        HEAD_DIM as i32,
                        N_ROT,
                        ROPE_THETA,
                        EPS,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            check(unsafe {
                ffi::barbatos_qwen4_qsa_indexer_prep_dpos_f32(
                    d_iq_in.as_ptr() as *const f32,
                    d_ik_in.as_ptr() as *const f32,
                    d_iq_norm.as_ptr() as *const f32,
                    d_ik_norm.as_ptr() as *const f32,
                    d_iq_ref.as_mut_ptr() as *mut f32,
                    raw_ref.as_mut_ptr() as *mut f32,
                    blk_ref.as_mut_ptr() as *mut u8,
                    k_rows as i32,
                    d_pos.as_ptr() as *const i32,
                    max_ctx as i32,
                    N_ROT,
                    ROPE_THETA,
                    EPS,
                    stream.raw(),
                )
            })
            .unwrap();
            if nvfp4 {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_nvfp4_f32(
                        d_q_ref.as_ptr() as *const f32,
                        d_g_ref.as_ptr() as *const f32,
                        k_ref.as_ptr() as *const u8,
                        v_ref.as_ptr() as *const u8,
                        ks_ref.as_ptr() as *const u8,
                        vs_ref.as_ptr() as *const u8,
                        d_iq_ref.as_ptr() as *const f32,
                        blk_ref.as_ptr() as *const u8,
                        d_q8_ref.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        k_rows as i32,
                        d_pos.as_ptr() as *const i32,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        BUDGET as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_f32(
                        d_q_ref.as_ptr() as *const f32,
                        d_g_ref.as_ptr() as *const f32,
                        k_ref.as_ptr() as *const u8,
                        v_ref.as_ptr() as *const u8,
                        d_iq_ref.as_ptr() as *const f32,
                        blk_ref.as_ptr() as *const u8,
                        d_q8_ref.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        k_rows as i32,
                        d_pos.as_ptr() as *const i32,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        BUDGET as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
        });
        println!(
            "[prep_all_dpos_multi graph] nvfp4={nvfp4} K=8: graph_replay_diff=0.0e0 | legacy={t_legacy:.3}ms fused_pdl_graph={t_fused_graph:.3}ms ({:.2}x)",
            t_legacy / t_fused_graph
        );
    }
}

#[test]
fn test_invalid_shapes_and_null_ptrs_fail_closed() {
    if !has_cuda_gpu() {
        eprintln!("skipping CUDA test: no GPU detected");
        return;
    }
    let stream = CudaStream::new().unwrap();
    let mut dummy = DeviceBuf::alloc(4096).unwrap();
    let p_f = dummy.as_ptr() as *const f32;
    let p_u = dummy.as_ptr() as *const u8;
    let pm_f = dummy.as_mut_ptr() as *mut f32;
    let pm_u = dummy.as_mut_ptr() as *mut u8;
    let pm_v = dummy.as_mut_ptr();
    let p_i = dummy.as_ptr() as *const i32;

    // 1) prefill_2stage_f32: rows=0 ok; negative rows, rows>2048, head_dim!=256, undersized scratch -> error
    assert_eq!(
        unsafe {
            ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                p_f,
                p_f,
                p_u,
                p_u,
                p_f,
                p_u,
                pm_f,
                pm_v,
                12 * 1024 * 1024,
                0,
                0,
                16,
                2,
                256,
                2048,
                stream.raw(),
            )
        },
        0
    );
    assert_eq!(
        unsafe {
            ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                p_f,
                p_f,
                p_u,
                p_u,
                p_f,
                p_u,
                pm_f,
                pm_v,
                12 * 1024 * 1024,
                -1,
                0,
                16,
                2,
                256,
                2048,
                stream.raw(),
            )
        },
        CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        unsafe {
            ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                p_f,
                p_f,
                p_u,
                p_u,
                p_f,
                p_u,
                pm_f,
                pm_v,
                12 * 1024 * 1024,
                2049,
                0,
                16,
                2,
                256,
                2048,
                stream.raw(),
            )
        },
        CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        unsafe {
            ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                p_f,
                p_f,
                p_u,
                p_u,
                p_f,
                p_u,
                pm_f,
                pm_v,
                0,
                32,
                4096,
                16,
                2,
                256,
                2048,
                stream.raw(),
            )
        },
        CUDA_ERROR_INVALID_VALUE
    );
    // Undersized split_scratch_bytes (< OFF_WORK ~4.01 MiB) in sparse regime must fail closed!
    assert_eq!(
        unsafe {
            ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                p_f,
                p_f,
                p_u,
                p_u,
                p_f,
                p_u,
                pm_f,
                pm_v,
                2 * 1024 * 1024,
                32,
                4096,
                16,
                2,
                256,
                2048,
                stream.raw(),
            )
        },
        CUDA_ERROR_INVALID_VALUE
    );
    // NVFP4 null scales must fail closed
    assert_eq!(
        unsafe {
            ffi::barbatos_qwen4_qsa_prefill_2stage_nvfp4_f32(
                p_f,
                p_f,
                p_u,
                p_u,
                std::ptr::null(),
                p_u,
                p_f,
                p_u,
                pm_f,
                pm_v,
                12 * 1024 * 1024,
                32,
                0,
                16,
                2,
                256,
                2048,
                stream.raw(),
            )
        },
        CUDA_ERROR_INVALID_VALUE
    );

    // 2) prep_all_dpos_multi: rows=0 ok; rows>128, head_dim!=256, null k_scl -> error
    assert_eq!(
        unsafe {
            ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_f32(
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                pm_f,
                pm_f,
                pm_u,
                pm_u,
                pm_f,
                pm_f,
                pm_u,
                pm_v,
                0,
                0,
                p_i,
                4096,
                16,
                2,
                256,
                64,
                ROPE_THETA,
                EPS,
                stream.raw(),
            )
        },
        0
    );
    assert_eq!(
        unsafe {
            ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_f32(
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                pm_f,
                pm_f,
                pm_u,
                pm_u,
                pm_f,
                pm_f,
                pm_u,
                pm_v,
                129,
                0,
                p_i,
                4096,
                16,
                2,
                256,
                64,
                ROPE_THETA,
                EPS,
                stream.raw(),
            )
        },
        CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        unsafe {
            ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_nvfp4_f32(
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                p_f,
                pm_f,
                pm_f,
                pm_u,
                pm_u,
                std::ptr::null_mut(),
                pm_u,
                pm_f,
                pm_f,
                pm_u,
                pm_v,
                4,
                0,
                p_i,
                4096,
                16,
                2,
                256,
                64,
                ROPE_THETA,
                EPS,
                stream.raw(),
            )
        },
        CUDA_ERROR_INVALID_VALUE
    );

    // 3) prezeroed splitk: rows=0, rows>8, n_head!=16, null scales -> error
    assert_eq!(
        unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_f32(
                p_f,
                p_f,
                p_u,
                p_u,
                p_f,
                p_u,
                pm_v,
                pm_v,
                0,
                0,
                p_i,
                16,
                2,
                2048,
                stream.raw(),
            )
        },
        CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_f32(
                p_f,
                p_f,
                p_u,
                p_u,
                p_f,
                p_u,
                pm_v,
                pm_v,
                9,
                0,
                p_i,
                16,
                2,
                2048,
                stream.raw(),
            )
        },
        CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_nvfp4_f32(
                p_f,
                p_f,
                p_u,
                p_u,
                std::ptr::null(),
                p_u,
                p_f,
                p_u,
                pm_v,
                pm_v,
                4,
                0,
                p_i,
                16,
                2,
                2048,
                stream.raw(),
            )
        },
        CUDA_ERROR_INVALID_VALUE
    );
}
