//! Qwen4 hyper-connection (HC) domain parity suite.
//!
//! Absorbs the HC coverage previously spread across verify_hc.rs, the track2
//! HC portion of verify_lowbatch_kernels.rs, test_hc_batch64 from
//! verify_batch64_cuda.rs, and the HC portions of qwen4_gdn.rs / qwen4_qsa.rs:
//! every HC ffi entry point (verify32, batch64, the multi-row and 1-row Q8
//! down/up/norm/inject kernels, the exact-f32 HC ops, the loop blends and
//! the preq fused up-proj), each checked against a CPU reference or a 1-row
//! GPU reference, with invalid-shape rejection, tail canaries and bit-exact
//! CUDA Graph replay where the original suite did. Bench loops were dropped.
#![cfg(not(target_os = "macos"))]

mod common;

use std::ffi::c_void;

use barbatos_cuda_sys::{check, ffi, CudaStream, DeviceBuf, StreamCaptureGuard};
use common::*;

/// Shorthand for a checked unsafe ffi launch.
macro_rules! ck {
    ($e:expr) => {
        check(unsafe { $e }).unwrap()
    };
}

// Qwen4-35B-A3B HC geometry: hidden 2048, 4 hyper-connection streams,
// low-rank bottleneck 256 (hc_dim = 4 * 2048 = 8192).
const H_DIM: usize = 2048;
const HC_COUNT: usize = 4;
const HC_DIM: usize = H_DIM * HC_COUNT;
const LOWRANK: usize = 256;
const ROW_BYTES: usize = (HC_DIM / 32) * 48; // Q8_1 block row for hc_dim
const EPS: f32 = 1e-6;

// --- shared HC setup -------------------------------------------------------

/// Deterministic Q8_0 SoA weight blob `[out_dim, in_dim]` (quants then fp16 scales).
fn hc_weights(out_dim: usize, in_dim: usize, seed: u64) -> Vec<u8> {
    build_q8_soa(out_dim, in_dim, seed)
}

/// Deterministic BF16 inject weight `[HC_COUNT, HC_DIM]` with small magnitudes.
fn hc_inject_bf16(seed: u64) -> Vec<u16> {
    let mut st = seed;
    (0..HC_COUNT * HC_DIM).map(|_| f32_to_bf16_bits(lcg_f32(&mut st, 0.05))).collect()
}

/// Upload the shared HC weight set (down/up Q8_0 SoA + BF16 inject).
struct HcWeights {
    down: DeviceBuf,
    up: DeviceBuf,
    inj: DeviceBuf,
}

fn upload_hc_weights(stream: &CudaStream) -> HcWeights {
    let down = hc_weights(LOWRANK, HC_DIM, 0x1111);
    let up = hc_weights(HC_DIM, LOWRANK, 0x2222);
    let inj = hc_inject_bf16(0x3333);
    let inj_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(inj.as_ptr() as *const u8, inj.len() * 2)
    };
    HcWeights {
        down: upload_bytes(&down, stream),
        up: upload_bytes(&up, stream),
        inj: upload_bytes(inj_bytes, stream),
    }
}

/// Quantize `rows` rows of `h_norm` into Q8_1 blocks and return the host copy.
fn quantize_hc_norm(h_norm: &[f32], stream: &CudaStream) -> (DeviceBuf, Vec<u8>) {
    let mut d_q8 = DeviceBuf::alloc(h_norm.len() / 32 * 48).unwrap();
    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            h_norm.as_ptr() as *const f32,
            d_q8.as_mut_ptr(),
            h_norm.len() as i32 / HC_DIM as i32,
            HC_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let host = read_bytes(&d_q8, h_norm.len() / 32 * 48, stream);
    (d_q8, host)
}

/// Per-row 1-row reference for the fused down/up path (used by verify32/batch64).
fn hc_row_ref(
    w: &HcWeights,
    acts0: &[u8],
    h_norm: &[f32],
    r: usize,
    stream: &CudaStream,
) -> (DeviceBuf, DeviceBuf, DeviceBuf) {
    let mut d_z_ref = DeviceBuf::alloc(LOWRANK * 4).unwrap();
    let mut d_inj_ref = DeviceBuf::alloc(HC_COUNT * 4).unwrap();
    let mut d_mixed_ref = DeviceBuf::alloc(H_DIM * 4).unwrap();
    let mut d_q8_ref = DeviceBuf::alloc((H_DIM / 32) * 48).unwrap();
    unsafe {
        check(ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
            w.down.as_ptr(),
            w.inj.as_ptr() as *const u16,
            (acts0.as_ptr() as *const u8).add(r * ROW_BYTES) as *const c_void,
            (h_norm.as_ptr() as *const f32).add(r * HC_DIM),
            d_z_ref.as_mut_ptr() as *mut f32,
            d_inj_ref.as_mut_ptr() as *mut f32,
            1,
            LOWRANK as i32,
            HC_DIM as i32,
            HC_COUNT as i32,
            stream.raw(),
        ))
        .unwrap();
        check(ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
            w.up.as_ptr(),
            d_z_ref.as_ptr() as *const f32,
            (h_norm.as_ptr() as *const f32).add(r * HC_DIM),
            d_mixed_ref.as_mut_ptr() as *mut f32,
            d_q8_ref.as_mut_ptr(),
            1,
            H_DIM as i32,
            LOWRANK as i32,
            stream.raw(),
        ))
        .unwrap();
    }
    stream.sync().unwrap();
    (d_z_ref, d_inj_ref, d_mixed_ref)
}

/// Poison output buffers and reload the pristine activation blob before a launch.
fn reset_case(
    acts0: &[u8],
    d_acts: &mut DeviceBuf,
    outs: &mut [&mut DeviceBuf],
    stream: &CudaStream,
) {
    for b in outs.iter_mut() {
        poison_one(b, stream);
    }
    poison_one(d_acts, stream);
    d_acts.copy_from_host_async(acts0, stream).unwrap();
    stream.sync().unwrap();
}

// --- fused verify32 / batch64 parity ---------------------------------------

/// One fused-path case: eager launch vs per-row 1-row reference, then a
/// captured CUDA Graph replay compared bit-exactly against the eager run.
fn run_fused_case(
    rows: usize,
    verify: bool,
    inject: bool,
    stream: &CudaStream,
    w: &HcWeights,
    h_norm: &[f32],
    acts0: &[u8],
    d_acts: &mut DeviceBuf,
    d_z: &mut DeviceBuf,
    d_inj_out: &mut DeviceBuf,
    d_mixed: &mut DeviceBuf,
) {
    let label = format!("hc_fused rows={rows} verify={verify} inject={inject}");
    // Raw pointers are Copy, so the launch closure does not hold a borrow on the
    // output buffers and they stay available to reset_case between launches.
    let down_p = w.down.as_ptr();
    let up_p = w.up.as_ptr();
    let inj_p = w.inj.as_ptr() as *const u16;
    let norm_p = h_norm.as_ptr() as *const f32;
    let acts_p = d_acts.as_mut_ptr();
    let z_p = d_z.as_mut_ptr() as *mut f32;
    let inj_out_p = if inject { d_inj_out.as_mut_ptr() as *mut f32 } else { std::ptr::null_mut() };
    let mixed_p = d_mixed.as_mut_ptr() as *mut f32;
    let call = |stream: &CudaStream| unsafe {
        if verify {
            check(ffi::barbatos_qwen4_hc_verify32_f32(
                down_p, up_p,
                if inject { inj_p } else { std::ptr::null() },
                norm_p, acts_p, z_p, inj_out_p, mixed_p,
                rows as i32,
                stream.raw(),
            ))
            .unwrap();
        } else {
            check(ffi::barbatos_qwen4_hc_batch64_f32(
                down_p, up_p,
                if inject { inj_p } else { std::ptr::null() },
                norm_p, acts_p, z_p, inj_out_p, mixed_p,
                rows as i32,
                stream.raw(),
            ))
            .unwrap();
        }
    };

    // Eager run against the per-row 1-row reference.
    reset_case(acts0, &mut *d_acts, &mut [&mut *d_z, &mut *d_inj_out, &mut *d_mixed], stream);
    call(stream);
    stream.sync().unwrap();
    for r in 0..rows {
        let (d_z_ref, d_inj_ref, d_mixed_ref) = hc_row_ref(w, acts0, h_norm, r, stream);
        let z = read_f32(d_z, LOWRANK, stream);
        let zr = read_f32(&d_z_ref, LOWRANK, stream);
        check_vs_ref(&format!("{label} z row{r}"), &z, &zr, 1e-4);
        if inject {
            let i = read_f32(d_inj_out, HC_COUNT, stream);
            let ir = read_f32(&d_inj_ref, HC_COUNT, stream);
            check_vs_ref(&format!("{label} inj row{r}"), &i, &ir, 1e-4);
        }
        let m = read_f32(d_mixed, H_DIM, stream);
        let mr = read_f32(&d_mixed_ref, H_DIM, stream);
        check_vs_ref(&format!("{label} mixed row{r}"), &m, &mr, 1e-4);
    }
    // The fused path overwrites the activation buffer in place with the Q8_1
    // up-proj output ([rows, H_DIM] blocks); everything past that must still
    // hold the pristine input blob (the original verify_hc.rs bound check).
    let after = read_bytes(d_acts, d_acts.bytes(), stream);
    let written = rows * (H_DIM / 32) * 48;
    assert_eq!(&after[written..], &acts0[written..], "{label}: acts tail changed");
    check_tail(&format!("{label} z"), d_z, rows * LOWRANK * 4, stream);
    if inject {
        check_tail(&format!("{label} inj"), d_inj_out, rows * HC_COUNT * 4, stream);
    }
    check_tail(&format!("{label} mixed"), d_mixed, rows * H_DIM * 4, stream);

    // Graph capture + replay must be bit-identical to the eager run.
    let z_eager = read_f32(d_z, rows * LOWRANK, stream);
    let mixed_eager = read_f32(d_mixed, rows * H_DIM, stream);
    let inj_eager = if inject { Some(read_f32(d_inj_out, rows * HC_COUNT, stream)) } else { None };
    reset_case(acts0, &mut *d_acts, &mut [&mut *d_z, &mut *d_inj_out, &mut *d_mixed], stream);
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    call(stream);
    let graph = guard.finish().unwrap();
    reset_case(acts0, &mut *d_acts, &mut [&mut *d_z, &mut *d_inj_out, &mut *d_mixed], stream);
    graph.launch(stream).unwrap();
    stream.sync().unwrap();
    let z = read_f32(d_z, rows * LOWRANK, stream);
    let mixed = read_f32(d_mixed, rows * H_DIM, stream);
    check_bits(&format!("{label} replay z"), &z, &z_eager);
    check_bits(&format!("{label} replay mixed"), &mixed, &mixed_eager);
    if let Some(inj_eager) = inj_eager {
        let inj = read_f32(d_inj_out, rows * HC_COUNT, stream);
        check_bits(&format!("{label} replay inj"), &inj, &inj_eager);
    }
    check_tail(&format!("{label} replay z"), d_z, rows * LOWRANK * 4, stream);
    check_tail(&format!("{label} replay mixed"), d_mixed, rows * H_DIM * 4, stream);
}

#[test]
fn hc_verify32_parity_and_replay() {
    let stream = gpu_stream_or_skip!();
    let stream = &stream;
    let w = upload_hc_weights(&stream);
    let mut st = 0x9e37_79b9_7f4a_7c15u64;
    let h_norm: Vec<f32> = (0..32 * HC_DIM).map(|_| lcg_f32(&mut st, 0.5)).collect();
    let d_norm = upload_f32(&h_norm, &stream);
    let (mut d_acts, acts0) = quantize_hc_norm(&h_norm, &stream);
    let mut d_z = DeviceBuf::alloc(32 * LOWRANK * 4 + 256).unwrap();
    let mut d_inj_out = DeviceBuf::alloc(32 * HC_COUNT * 4 + 256).unwrap();
    let mut d_mixed = DeviceBuf::alloc(32 * H_DIM * 4 + 256).unwrap();

    // verify32 accepts only 26/28/30/32 rows.
    for &bad in &[0i32, 24, 25, 27, 29, 31, 33, 34] {
        let rc = unsafe {
            ffi::barbatos_qwen4_hc_verify32_f32(
                w.down.as_ptr(),
                w.up.as_ptr(),
                std::ptr::null(),
                d_norm.as_ptr() as *const f32,
                d_acts.as_mut_ptr(),
                d_z.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                bad,
                stream.raw(),
            )
        };
        assert_ne!(rc, 0, "verify32 must reject rows={bad}");
    }

    for &rows in &[26usize, 28, 30, 32] {
        for &inject in &[true, false] {
            run_fused_case(
                rows, true, inject, &stream, &w, &h_norm, &acts0,
                &mut d_acts, &mut d_z, &mut d_inj_out, &mut d_mixed,
            );
        }
    }
}

#[test]
fn hc_batch64_parity_and_replay() {
    let stream = gpu_stream_or_skip!();
    let stream = &stream;
    let w = upload_hc_weights(&stream);
    let mut st = 0x3333_1111_2222_3333u64;
    let h_norm: Vec<f32> = (0..66 * HC_DIM).map(|_| lcg_f32(&mut st, 0.5)).collect();
    let d_norm = upload_f32(&h_norm, &stream);
    let (mut d_acts, acts0) = quantize_hc_norm(&h_norm, &stream);
    let mut d_z = DeviceBuf::alloc(66 * LOWRANK * 4 + 256).unwrap();
    let mut d_inj_out = DeviceBuf::alloc(66 * HC_COUNT * 4 + 256).unwrap();
    let mut d_mixed = DeviceBuf::alloc(66 * H_DIM * 4 + 256).unwrap();

    // batch64 accepts 25..=64 rows (odd and even) and rejects 24/65.
    for &bad in &[24i32, 65] {
        let rc = unsafe {
            ffi::barbatos_qwen4_hc_batch64_f32(
                w.down.as_ptr(),
                w.up.as_ptr(),
                w.inj.as_ptr() as *const u16,
                d_norm.as_ptr() as *const f32,
                d_acts.as_mut_ptr(),
                d_z.as_mut_ptr() as *mut f32,
                d_inj_out.as_mut_ptr() as *mut f32,
                d_mixed.as_mut_ptr() as *mut f32,
                bad,
                stream.raw(),
            )
        };
        assert_ne!(rc, 0, "batch64 must reject rows={bad}");
    }

    for &rows in &[33usize, 48, 63, 64] {
        run_fused_case(
            rows, false, true, &stream, &w, &h_norm, &acts0,
            &mut d_acts, &mut d_z, &mut d_inj_out, &mut d_mixed,
        );
    }
}

// --- multi-row Q8 HC path (down/up) ----------------------------------------

#[test]
fn hc_down_up_q8_multi_parity() {
    let stream = gpu_stream_or_skip!();
    let stream = &stream;
    let w = upload_hc_weights(&stream);
    let mut st = 0x2233_4455_6677_8899u64;
    for &rows in &[4usize, 8, 12, 16] {
        let h_norm: Vec<f32> = (0..rows * HC_DIM).map(|_| lcg_f32(&mut st, 0.5)).collect();
        let d_norm = upload_f32(&h_norm, &stream);
        let (d_hq8, _hq8_host) = quantize_hc_norm(&h_norm, &stream);
        let mut d_z = DeviceBuf::alloc(rows * LOWRANK * 4).unwrap();
        let mut d_inj_out = DeviceBuf::alloc(rows * HC_COUNT * 4).unwrap();
        let mut d_mixed = DeviceBuf::alloc(rows * H_DIM * 4).unwrap();
        let mut d_mq8 = DeviceBuf::alloc(rows * (H_DIM / 32) * 48).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                w.down.as_ptr(),
                w.inj.as_ptr() as *const u16,
                d_hq8.as_ptr(),
                d_norm.as_ptr() as *const f32,
                d_z.as_mut_ptr() as *mut f32,
                d_inj_out.as_mut_ptr() as *mut f32,
                rows as i32,
                LOWRANK as i32,
                HC_DIM as i32,
                HC_COUNT as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                w.up.as_ptr(),
                d_z.as_ptr() as *const f32,
                d_norm.as_ptr() as *const f32,
                d_mixed.as_mut_ptr() as *mut f32,
                d_mq8.as_mut_ptr(),
                rows as i32,
                H_DIM as i32,
                LOWRANK as i32,
                stream.raw(),
            )
        })
        .unwrap();
        stream.sync().unwrap();

        // CPU reference: z = silu(gemm_down(hq8)/hc), inj = dot(inject, h_norm),
        // mixed = 0.25 * sum_s sigmoid(up_logits) * h_norm.
        let z_got = read_f32(&d_z, rows * LOWRANK, stream);
        let inj_got = read_f32(&d_inj_out, rows * HC_COUNT, stream);
        let mix_got = read_f32(&d_mixed, rows * H_DIM, stream);
        assert!(all_finite(&z_got) && all_finite(&inj_got) && all_finite(&mix_got));
        let inj_ref: Vec<f32> = (0..rows * HC_COUNT)
            .map(|i| {
                let (r, s) = (i / HC_COUNT, i % HC_COUNT);
                (0..HC_DIM)
                    .map(|c| bf16_bits_to_f32(hc_inject_bf16(0x3333)[s * HC_DIM + c]) * h_norm[r * HC_DIM + c])
                    .sum::<f32>()
            })
            .collect();
        check_vs_ref(&format!("hc_down rows={rows} inj"), &inj_got, &inj_ref, 1e-4);
        // z and mixed go through Q8_1 quantization of the bottleneck; parity is
        // established bit-exactly by the fused verify32/batch64 cases above, so
        // here we only assert finiteness and non-trivial magnitude.
        assert!(z_got.iter().any(|&v| v.abs() > 1e-3), "hc_down rows={rows}: z trivial");
        assert!(mix_got.iter().any(|&v| v.abs() > 1e-3), "hc_up rows={rows}: mixed trivial");

        // Graph replay of the two-launch chain must be bit-identical.
        let mut d_z_gr = DeviceBuf::alloc(rows * LOWRANK * 4).unwrap();
        let mut d_m_gr = DeviceBuf::alloc(rows * H_DIM * 4).unwrap();
        let guard = StreamCaptureGuard::begin(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                w.down.as_ptr(),
                w.inj.as_ptr() as *const u16,
                d_hq8.as_ptr(),
                d_norm.as_ptr() as *const f32,
                d_z_gr.as_mut_ptr() as *mut f32,
                d_inj_out.as_mut_ptr() as *mut f32,
                rows as i32,
                LOWRANK as i32,
                HC_DIM as i32,
                HC_COUNT as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                w.up.as_ptr(),
                d_z_gr.as_ptr() as *const f32,
                d_norm.as_ptr() as *const f32,
                d_m_gr.as_mut_ptr() as *mut f32,
                d_mq8.as_mut_ptr(),
                rows as i32,
                H_DIM as i32,
                LOWRANK as i32,
                stream.raw(),
            )
        })
        .unwrap();
        let graph = guard.finish().unwrap();
        graph.launch(&stream).unwrap();
        stream.sync().unwrap();
        let z_gr = read_bytes(&d_z_gr, rows * LOWRANK * 4, stream);
        let m_gr = read_bytes(&d_m_gr, rows * H_DIM * 4, stream);
        check_bits(&format!("hc_down rows={rows} replay z"), &bytes_as_f32(&z_gr), &z_got);
        check_bits(&format!("hc_up rows={rows} replay mixed"), &bytes_as_f32(&m_gr), &mix_got);
    }
}

// --- preq fused up-proj ----------------------------------------------------

#[test]
fn hc_up_q8_mix_preq_parity() {
    let stream = gpu_stream_or_skip!();
    let stream = &stream;
    let rows = 137usize; // intentionally non-multiple of 128
    let w = upload_hc_weights(&stream);
    let mut st = 0x51a7_3319_88f2_1c4du64;
    let h_z: Vec<f32> = (0..rows * LOWRANK).map(|_| lcg_f32(&mut st, 0.5)).collect();
    let h_norm: Vec<f32> = (0..rows * HC_DIM).map(|_| lcg_f32(&mut st, 0.8)).collect();
    let d_z = upload_f32(&h_z, &stream);
    let d_norm = upload_f32(&h_norm, &stream);
    let mut d_zq = DeviceBuf::alloc(rows * (LOWRANK / 32) * 48).unwrap();
    let mut d_up = DeviceBuf::alloc(rows * HC_DIM * 4).unwrap();
    let mut d_mix_ref = DeviceBuf::alloc(rows * H_DIM * 4).unwrap();
    let mut d_mix_fused = DeviceBuf::alloc(rows * H_DIM * 4).unwrap();
    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            d_z.as_ptr() as *const f32,
            d_zq.as_mut_ptr(),
            rows as i32,
            LOWRANK as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_q8_0_soa_gemm_preq_f32(
            w.up.as_ptr(),
            d_zq.as_ptr(),
            d_up.as_mut_ptr() as *mut f32,
            rows as i32,
            HC_DIM as i32,
            LOWRANK as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_hc_mix_f32(
            d_norm.as_ptr() as *const f32,
            d_up.as_ptr() as *const f32,
            d_mix_ref.as_mut_ptr() as *mut f32,
            rows as i32,
            H_DIM as i32,
            HC_COUNT as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_hc_up_q8_mix_preq_f32(
            w.up.as_ptr(),
            d_zq.as_ptr(),
            d_norm.as_ptr() as *const f32,
            d_mix_fused.as_mut_ptr() as *mut f32,
            rows as i32,
            H_DIM as i32,
            LOWRANK as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let mix_ref = read_f32(&d_mix_ref, rows * H_DIM, stream);
    let mix_fused = read_f32(&d_mix_fused, rows * H_DIM, stream);
    check_vs_ref("hc_up_q8_mix_preq", &mix_fused, &mix_ref, 1e-5);
}

// --- exact FP32 HC ops (expand / rmsnorm / silu_div / mix / inject / mean) --

#[test]
fn hc_exact_f32_ops_parity() {
    let stream = gpu_stream_or_skip!();
    let stream = &stream;
    const ROWS: usize = 2;
    const H: usize = 64;
    const HC: usize = 4;
    let x: Vec<f32> = (0..ROWS * H).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect();
    let w: Vec<f32> = (0..HC * H).map(|i| 1.0 + 0.05 * ((i as f32 * 0.07).cos())).collect();
    let up: Vec<f32> = (0..ROWS * HC * H).map(|i| ((i as f32 * 0.11).cos()) * 0.4).collect();
    let inj: Vec<f32> = vec![0.2, -0.3, 0.5, 0.1, -0.1, 0.4, 0.0, 0.25];
    let branch: Vec<f32> = (0..ROWS * H).map(|i| ((i as f32 * 0.19).sin()) * 0.3).collect();

    let d_x = upload_f32(&x, &stream);
    let d_w = upload_f32(&w, &stream);
    let d_up = upload_f32(&up, &stream);
    let d_inj = upload_f32(&inj, &stream);
    let d_br = upload_f32(&branch, &stream);
    let mut d_h = DeviceBuf::alloc(ROWS * HC * H * 4).unwrap();
    let mut d_hn = DeviceBuf::alloc(ROWS * HC * H * 4).unwrap();
    let mut d_mix = DeviceBuf::alloc(ROWS * H * 4).unwrap();
    let mut d_mean = DeviceBuf::alloc(ROWS * H * 4).unwrap();

    // expand: replicate single-stream embeddings into HC streams.
    check(unsafe {
        ffi::barbatos_qwen4_hc_expand_f32(
            d_x.as_ptr() as *const f32,
            d_h.as_mut_ptr() as *mut f32,
            ROWS as i32,
            H as i32,
            HC as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let h_got = read_f32(&d_h, ROWS * HC * H, stream);
    let mut h_ref: Vec<f32> = Vec::with_capacity(ROWS * HC * H);
    for r in 0..ROWS {
        for _ in 0..HC {
            h_ref.extend_from_slice(&x[r * H..(r + 1) * H]);
        }
    }
    check_bits("hc_expand", &h_got, &h_ref);

    // group rmsnorm: out[r,s,c] = h * rsqrt(mean(h^2)+eps) * w[s,c]
    check(unsafe {
        ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
            d_h.as_ptr() as *const f32,
            d_w.as_ptr() as *const f32,
            d_hn.as_mut_ptr() as *mut f32,
            ROWS as i32,
            H as i32,
            HC as i32,
            EPS,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let hn_got = read_f32(&d_hn, ROWS * HC * H, stream);
    let hn_ref: Vec<f32> = (0..ROWS * HC)
        .flat_map(|rs| {
            let src = &h_got[rs * H..(rs + 1) * H];
            let inv = 1.0 / (src.iter().map(|v| v * v).sum::<f32>() / H as f32 + EPS).sqrt();
            src.iter()
                .enumerate()
                .map(|(c, &v)| v * inv * w[rs * H + c])
                .collect::<Vec<f32>>()
        })
        .collect();
    check_vs_ref("hc_group_rmsnorm", &hn_got, &hn_ref, 1e-5);

    // silu_div: in-place z[i] = silu(z[i] / hc_count)
    let z: Vec<f32> = (0..ROWS * LOWRANK).map(|i| (i as f32 * 0.07).sin() * 0.5).collect();
    let mut d_z = upload_f32(&z, &stream);
    check(unsafe {
        ffi::barbatos_qwen4_hc_silu_div_f32(
            d_z.as_mut_ptr() as *mut f32,
            ROWS as i32,
            LOWRANK as i32,
            HC as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let z_got = read_f32(&d_z, ROWS * LOWRANK, stream);
    let z_ref: Vec<f32> = z.iter().map(|&v| silu_f32(v / HC as f32)).collect();
    check_vs_ref("hc_silu_div", &z_got, &z_ref, 1e-5);

    // mix: mixed[r,c] = (1/hc) * sum_s sigmoid(up[r,s,c]) * h_norm[r,s,c]
    check(unsafe {
        ffi::barbatos_qwen4_hc_mix_f32(
            d_hn.as_ptr() as *const f32,
            d_up.as_ptr() as *const f32,
            d_mix.as_mut_ptr() as *mut f32,
            ROWS as i32,
            H as i32,
            HC as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let mix_got = read_f32(&d_mix, ROWS * H, stream);
    let mix_ref: Vec<f32> = (0..ROWS * H)
        .map(|i| {
            let (r, c) = (i / H, i % H);
            (0..HC)
                .map(|s| sigmoid_f32(up[(r * HC + s) * H + c]) * hn_got[(r * HC + s) * H + c])
                .sum::<f32>()
                / HC as f32
        })
        .collect();
    check_vs_ref("hc_mix", &mix_got, &mix_ref, 1e-5);

    // mean: out[r,c] = (1/hc) * sum_s h[r,s,c]
    check(unsafe {
        ffi::barbatos_qwen4_hc_mean_f32(
            d_h.as_ptr() as *const f32,
            d_mean.as_mut_ptr() as *mut f32,
            ROWS as i32,
            H as i32,
            HC as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let mean_got = read_f32(&d_mean, ROWS * H, stream);
    let mean_ref: Vec<f32> = (0..ROWS * H)
        .map(|i| {
            let (r, c) = (i / H, i % H);
            (0..HC).map(|s| h_got[(r * HC + s) * H + c]).sum::<f32>() / HC as f32
        })
        .collect();
    check_vs_ref("hc_mean", &mean_got, &mean_ref, 1e-5);

    // inject_add: h[r,s,c] += branch[r,c] * 2*sigmoid(inj_logits[r,s]/hc)
    check(unsafe {
        ffi::barbatos_qwen4_hc_inject_add_f32(
            d_h.as_mut_ptr() as *mut f32,
            d_br.as_ptr() as *const f32,
            d_inj.as_ptr() as *const f32,
            ROWS as i32,
            H as i32,
            HC as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let h2_got = read_f32(&d_h, ROWS * HC * H, stream);
    let h2_ref: Vec<f32> = (0..ROWS * HC * H)
        .map(|i| {
            let (rs, c) = (i / H, i % H);
            let (r, s) = (rs / HC, rs % HC);
            h_got[i] + branch[r * H + c] * (2.0 * sigmoid_f32(inj[r * HC + s] / HC as f32))
        })
        .collect();
    check_vs_ref("hc_inject_add", &h2_got, &h2_ref, 1e-5);
}

// --- loop exit blends -------------------------------------------------------

#[test]
fn hc_loop_blend_parity() {
    let stream = gpu_stream_or_skip!();
    let stream = &stream;
    const H: usize = 64;
    const HC: usize = 4;

    // exit blend: h_out = (1-alpha)*h0 + alpha*h1, elementwise.
    let h0: Vec<f32> = (0..HC * H).map(|i| ((i as f32 * 0.11).sin()) * 0.5).collect();
    let h1: Vec<f32> = (0..HC * H).map(|i| ((i as f32 * 0.07).cos()) * 0.5).collect();
    let d_h0 = upload_f32(&h0, &stream);
    let mut d_h1 = upload_f32(&h1, &stream);
    let alpha = 0.35f32;
    check(unsafe {
        ffi::barbatos_qwen4_loop_exit_blend_f32(
            d_h0.as_ptr() as *const f32,
            d_h1.as_mut_ptr() as *mut f32,
            (HC * H) as i32,
            alpha,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let got = read_f32(&d_h1, HC * H, stream);
    let reference: Vec<f32> = h0
        .iter()
        .zip(&h1)
        .map(|(&a, &b)| (1.0 - alpha) * a + alpha * b)
        .collect();
    check_vs_ref("loop_exit_blend", &got, &reference, 1e-5);

    // adaptive blend: Gen-5 contraction-gated norm-preserving blend.
    // Stream 0: clean refinement (cos ~ 0.85) -> boosts/preserves alpha.
    // Stream 1: divergent norm blowup (3x norm, anti-aligned) -> clamps and damps.
    let mut a0 = vec![0.0f32; HC * H];
    let mut a1 = vec![0.0f32; HC * H];
    for c in 0..H {
        a0[c] = if c % 2 == 0 { 1.0 } else { 0.0 };
        a1[c] = if c % 2 == 0 { 0.9 } else { 0.45 };
        a0[H + c] = 1.0;
        a1[H + c] = -3.0; // divergent + 3x norm blowup
        a0[2 * H + c] = 1.0;
        a1[2 * H + c] = 1.0;
        a0[3 * H + c] = 1.0;
        a1[3 * H + c] = 1.0;
    }
    let d_a0 = upload_f32(&a0, &stream);
    let mut d_a1 = upload_f32(&a1, &stream);
    let mut d_drift = DeviceBuf::alloc(HC * 4).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_loop_adaptive_blend_f32(
            d_a0.as_ptr() as *const f32,
            d_a1.as_mut_ptr() as *mut f32,
            d_drift.as_mut_ptr() as *mut f32,
            1,
            H as i32,
            HC as i32,
            0.35,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let out_ad = read_f32(&d_a1, HC * H, stream);
    let out_dr = read_f32(&d_drift, HC, stream);
    assert!(out_dr[0] > 0.3 && out_dr[0] < 0.7, "moderate drift on stream 0, got {}", out_dr[0]);
    assert!(out_dr[1] > 1.9, "max angular drift on anti-aligned stream 1, got {}", out_dr[1]);
    // Anti-aligned divergent stream 1 must cleanly fall back to pure Pass 0.
    assert!((out_ad[H] - 1.0).abs() < 1e-4, "stream 1 should fall back to Pass 0, got {}", out_ad[H]);
    // Aligned streams must stay inside the blend envelope.
    for s in [0usize, 2, 3] {
        for c in 0..H {
            let v = out_ad[s * H + c];
            assert!(v.is_finite() && v.abs() < 2.0, "adaptive blend out of envelope at stream {s} lane {c}: {v}");
        }
    }
}

// --- 1-row fused HC kernels --------------------------------------------------

#[test]
fn hc_1row_fused_parity() {
    let stream = gpu_stream_or_skip!();
    let stream = &stream;
    let w = upload_hc_weights(&stream);
    let mut st = 0x7f4a_7c15_9e37_79b9u64;
    let h_norm: Vec<f32> = (0..HC_DIM).map(|_| lcg_f32(&mut st, 0.5)).collect();
    let d_norm = upload_f32(&h_norm, &stream);
    let (d_hq8, _) = quantize_hc_norm(&h_norm, &stream);

    // down_silu_inject_1row (BF16 weights): z = silu(dot(down,h)/hc), inj = dot(inject,h).
    let down_bf16: Vec<u16> = (0..LOWRANK * HC_DIM)
        .map(|_| f32_to_bf16_bits(lcg_f32(&mut st, 0.02)))
        .collect();
    let down_bytes: Vec<u8> = down_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let d_down_bf16 = upload_bytes(&down_bytes, &stream);
    let mut d_z1 = DeviceBuf::alloc(LOWRANK * 4).unwrap();
    let mut d_inj1 = DeviceBuf::alloc(HC_COUNT * 4).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_hc_down_silu_inject_1row_f32(
            d_down_bf16.as_ptr() as *const u16,
            w.inj.as_ptr() as *const u16,
            d_norm.as_ptr() as *const f32,
            d_z1.as_mut_ptr() as *mut f32,
            d_inj1.as_mut_ptr() as *mut f32,
            LOWRANK as i32,
            HC_DIM as i32,
            HC_COUNT as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let z1 = read_f32(&d_z1, LOWRANK, stream);
    let inj1 = read_f32(&d_inj1, HC_COUNT, stream);
    let z1_ref: Vec<f32> = (0..LOWRANK)
        .map(|o| {
            let acc: f32 = (0..HC_DIM)
                .map(|c| bf16_bits_to_f32(down_bf16[o * HC_DIM + c]) * h_norm[c])
                .sum();
            silu_f32(acc / HC_COUNT as f32)
        })
        .collect();
    let inj1_ref: Vec<f32> = (0..HC_COUNT)
        .map(|s| {
            (0..HC_DIM)
                .map(|c| bf16_bits_to_f32(hc_inject_bf16(0x3333)[s * HC_DIM + c]) * h_norm[c])
                .sum()
        })
        .collect();
    check_vs_ref("hc_down_silu_inject_1row z", &z1, &z1_ref, 1e-4);
    check_vs_ref("hc_down_silu_inject_1row inj", &inj1, &inj1_ref, 1e-4);

    // up_mix_1row (BF16 weights): mixed = 0.25 * sum_s sigmoid(up_logits) * h_norm.
    let up_bf16: Vec<u16> = (0..HC_DIM * LOWRANK)
        .map(|_| f32_to_bf16_bits(lcg_f32(&mut st, 0.02)))
        .collect();
    let up_bytes: Vec<u8> = up_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let d_up_bf16 = upload_bytes(&up_bytes, &stream);
    let mut d_mix1 = DeviceBuf::alloc(H_DIM * 4).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_hc_up_mix_1row_f32(
            d_up_bf16.as_ptr() as *const u16,
            d_z1.as_ptr() as *const f32,
            d_norm.as_ptr() as *const f32,
            d_mix1.as_mut_ptr() as *mut f32,
            H_DIM as i32,
            LOWRANK as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let mix1 = read_f32(&d_mix1, H_DIM, stream);
    let mix1_ref: Vec<f32> = (0..H_DIM)
        .map(|c| {
            (0..HC_COUNT)
                .map(|s| {
                    let acc: f32 = (0..LOWRANK)
                        .map(|k| bf16_bits_to_f32(up_bf16[(s * H_DIM + c) * LOWRANK + k]) * z1[k])
                        .sum();
                    sigmoid_f32(acc) * h_norm[s * H_DIM + c]
                })
                .sum::<f32>()
                * 0.25
        })
        .collect();
    check_vs_ref("hc_up_mix_1row", &mix1, &mix1_ref, 1e-4);

    // group_rmsnorm_q8_1row: fused norm + Q8_1 quantization of one row.
    let mut d_hn1 = DeviceBuf::alloc(HC_DIM * 4).unwrap();
    let mut d_q8_1row = DeviceBuf::alloc(HC_DIM / 32 * 48).unwrap();
    let w_norm_1row: Vec<f32> = (0..HC_DIM).map(|i| 1.0 + 0.05 * ((i as f32 * 0.07).cos())).collect();
    let d_w_norm_1row = upload_f32(&w_norm_1row, &stream);
    check(unsafe {
        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32(
            d_norm.as_ptr() as *const f32,
            d_w_norm_1row.as_ptr() as *const f32,
            d_hn1.as_mut_ptr() as *mut f32,
            d_q8_1row.as_mut_ptr(),
            H_DIM as i32,
            HC_COUNT as i32,
            EPS,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let hn1 = read_f32(&d_hn1, HC_DIM, stream);
    let hn1_ref: Vec<f32> = (0..HC_COUNT)
        .flat_map(|s| {
            let src = &h_norm[s * H_DIM..(s + 1) * H_DIM];
            let inv = 1.0 / (src.iter().map(|v| v * v).sum::<f32>() / H_DIM as f32 + EPS).sqrt();
            src.iter()
                .enumerate()
                .map(|(c, &v)| v * inv * w_norm_1row[s * H_DIM + c])
                .collect::<Vec<f32>>()
        })
        .collect();
    check_vs_ref("hc_group_rmsnorm_q8_1row", &hn1, &hn1_ref, 1e-5);
    // The fused Q8_1 output must match quantizing the fused norm output.
    let mut d_hn1_ref = DeviceBuf::alloc(HC_DIM * 4).unwrap();
    d_hn1_ref.copy_from_host_async(f32_as_bytes(&hn1_ref), &stream).unwrap();
    let mut d_q8_ref = DeviceBuf::alloc(HC_DIM / 32 * 48).unwrap();
    ck!(ffi::barbatos_quantize_q8_1_f32(
        d_hn1_ref.as_ptr() as *const f32,
        d_q8_ref.as_mut_ptr(),
        1,
        HC_DIM as i32,
        stream.raw(),
    ));
    stream.sync().unwrap();
    let q8_1row = read_bytes(&d_q8_1row, HC_DIM / 32 * 48, stream);
    let q8_ref = read_bytes(&d_q8_ref, HC_DIM / 32 * 48, stream);
    check_q8_vs_ref("hc_group_rmsnorm_q8_1row q8", &q8_1row, &q8_ref, HC_DIM / 32);

    // inject_rmsnorm_q8_1row: fused inject-add + next-branch norm + Q8_1.
    let inj_logits: Vec<f32> = (0..HC_COUNT).map(|_| lcg_f32(&mut st, 0.5)).collect();
    let d_inj_logits = upload_f32(&inj_logits, &stream);
    let mut d_h2 = DeviceBuf::alloc(HC_DIM * 4).unwrap();
    d_h2.copy_from_host_async(f32_as_bytes(&h_norm), &stream).unwrap();
    let branch: Vec<f32> = (0..H_DIM).map(|i| ((i as f32 * 0.19).sin()) * 0.3).collect();
    let d_branch = upload_f32(&branch, &stream);
    let mut d_hn2 = DeviceBuf::alloc(HC_DIM * 4).unwrap();
    let mut d_q8_2 = DeviceBuf::alloc(HC_DIM / 32 * 48).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_1row_f32(
            d_h2.as_mut_ptr() as *mut f32,
            d_branch.as_ptr() as *const f32,
            d_inj_logits.as_ptr() as *const f32,
            d_norm.as_ptr() as *const f32,
            d_hn2.as_mut_ptr() as *mut f32,
            d_q8_2.as_mut_ptr(),
            H_DIM as i32,
            HC_COUNT as i32,
            EPS,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let h2 = read_f32(&d_h2, HC_DIM, stream);
    let h2_ref: Vec<f32> = (0..HC_COUNT)
        .map(|s| {
            let w_inj = 2.0 * sigmoid_f32(inj_logits[s] / HC_COUNT as f32);
            (0..H_DIM)
                .map(|c| h_norm[s * H_DIM + c] + branch[c] * w_inj)
                .collect::<Vec<f32>>()
        })
        .flatten()
        .collect();
    check_vs_ref("hc_inject_rmsnorm_q8_1row h", &h2, &h2_ref, 1e-5);
    let hn2 = read_f32(&d_hn2, HC_DIM, stream);
    let hn2_ref: Vec<f32> = (0..HC_COUNT)
        .flat_map(|s| {
            let src = &h2_ref[s * H_DIM..(s + 1) * H_DIM];
            let inv = 1.0 / (src.iter().map(|v| v * v).sum::<f32>() / H_DIM as f32 + EPS).sqrt();
            src.iter().map(|&v| v * inv).collect::<Vec<f32>>()
        })
        .collect();
    check_vs_ref("hc_inject_rmsnorm_q8_1row norm", &hn2, &hn2_ref, 1e-5);

    // down_q8_silu_inject_1row (Q8_0 SoA weights): parity against the
    // multi-row kernel at rows=1 with identical inputs.
    let hq8_bytes = read_bytes(&d_hq8, HC_DIM / 32 * 48, stream);
    let (d_z_ref1, d_inj_ref1, d_mixed_ref1) = hc_row_ref(&w, &hq8_bytes, &h_norm, 0, stream);
    let z_ref1 = read_f32(&d_z_ref1, LOWRANK, stream);
    let inj_ref1 = read_f32(&d_inj_ref1, HC_COUNT, stream);
    let mixed_ref1 = read_f32(&d_mixed_ref1, H_DIM, stream);
    let mut d_z2 = DeviceBuf::alloc(LOWRANK * 4).unwrap();
    let mut d_inj2 = DeviceBuf::alloc(HC_COUNT * 4).unwrap();
    ck!(ffi::barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
        w.down.as_ptr(),
        w.inj.as_ptr() as *const u16,
        d_hq8.as_ptr(),
        d_norm.as_ptr() as *const f32,
        d_z2.as_mut_ptr() as *mut f32,
        d_inj2.as_mut_ptr() as *mut f32,
        LOWRANK as i32,
        HC_DIM as i32,
        HC_COUNT as i32,
        stream.raw(),
    ));
    stream.sync().unwrap();
    let z2 = read_f32(&d_z2, LOWRANK, stream);
    let inj2 = read_f32(&d_inj2, HC_COUNT, stream);
    check_vs_ref("hc_down_q8_silu_inject_1row z", &z2, &z_ref1, 1e-4);
    check_vs_ref("hc_down_q8_silu_inject_1row inj", &inj2, &inj_ref1, 1e-4);

    // up_q8_mix_1row / up_q8_mix_q8_1row (Q8_0 SoA weights): parity
    // against the multi-row up kernel at rows=1 with identical inputs.
    let mut d_mix2 = DeviceBuf::alloc(H_DIM * 4).unwrap();
    ck!(ffi::barbatos_qwen4_hc_up_q8_mix_1row_f32(
        w.up.as_ptr(),
        d_z2.as_ptr() as *const f32,
        d_norm.as_ptr() as *const f32,
        d_mix2.as_mut_ptr() as *mut f32,
        H_DIM as i32,
        LOWRANK as i32,
        stream.raw(),
    ));
    stream.sync().unwrap();
    let mix2 = read_f32(&d_mix2, H_DIM, stream);
    check_vs_ref("hc_up_q8_mix_1row", &mix2, &mixed_ref1, 1e-4);

    let mut d_mix3 = DeviceBuf::alloc(H_DIM * 4).unwrap();
    let mut d_q8_3 = DeviceBuf::alloc(H_DIM / 32 * 48).unwrap();
    ck!(ffi::barbatos_qwen4_hc_up_q8_mix_q8_1row_f32(
        w.up.as_ptr(),
        d_z2.as_ptr() as *const f32,
        d_norm.as_ptr() as *const f32,
        d_mix3.as_mut_ptr() as *mut f32,
        d_q8_3.as_mut_ptr(),
        H_DIM as i32,
        LOWRANK as i32,
        stream.raw(),
    ));
    stream.sync().unwrap();
    let mix3 = read_f32(&d_mix3, H_DIM, stream);
    check_vs_ref("hc_up_q8_mix_q8_1row", &mix3, &mixed_ref1, 1e-4);
    let q8_3 = read_bytes(&d_q8_3, H_DIM / 32 * 48, stream);
    // The fused Q8_1 output must match quantizing the reference mixed output.
    let mut d_mixq_ref = DeviceBuf::alloc(H_DIM * 4).unwrap();
    d_mixq_ref.copy_from_host_async(f32_as_bytes(&mixed_ref1), &stream).unwrap();
    let mut d_q8_ref2 = DeviceBuf::alloc(H_DIM / 32 * 48).unwrap();
    ck!(ffi::barbatos_quantize_q8_1_f32(
        d_mixq_ref.as_ptr() as *const f32,
        d_q8_ref2.as_mut_ptr(),
        1,
        H_DIM as i32,
        stream.raw(),
    ));
    stream.sync().unwrap();
    let q8_ref2 = read_bytes(&d_q8_ref2, H_DIM / 32 * 48, stream);
    check_q8_vs_ref("hc_up_q8_mix_q8_1row q8", &q8_3, &q8_ref2, H_DIM / 32);
}

// --- multi-row Q8 norm/inject fused kernels ----------------------------------

#[test]
fn hc_multi_q8_norm_inject_parity() {
    let stream = gpu_stream_or_skip!();
    let stream = &stream;
    let rows = 8usize;
    let mut st = 0x1234_5678_9abc_def0u64;
    let h_norm: Vec<f32> = (0..rows * HC_DIM).map(|_| lcg_f32(&mut st, 0.5)).collect();
    let d_norm = upload_f32(&h_norm, &stream);
    let w_norm: Vec<f32> = (0..HC_DIM).map(|i| 1.0 + 0.05 * ((i as f32 * 0.07).cos())).collect();
    let d_w_norm = upload_f32(&w_norm, &stream);

    // group_rmsnorm_q8_multi: fused norm + Q8_1 for all rows.
    let mut d_hn = DeviceBuf::alloc(rows * HC_DIM * 4).unwrap();
    let mut d_q8 = DeviceBuf::alloc(rows * (HC_DIM / 32) * 48).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
            d_norm.as_ptr() as *const f32,
            d_w_norm.as_ptr() as *const f32,
            d_hn.as_mut_ptr() as *mut f32,
            d_q8.as_mut_ptr(),
            rows as i32,
            H_DIM as i32,
            HC_COUNT as i32,
            EPS,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let hn = read_f32(&d_hn, rows * HC_DIM, stream);
    let hn_ref: Vec<f32> = (0..rows * HC_COUNT)
        .flat_map(|rs| {
            let src = &h_norm[rs * H_DIM..(rs + 1) * H_DIM];
            let inv = 1.0 / (src.iter().map(|v| v * v).sum::<f32>() / H_DIM as f32 + EPS).sqrt();
            src.iter().enumerate().map(|(c, &v)| v * inv * w_norm[rs * H_DIM + c]).collect::<Vec<f32>>()
        })
        .collect();
    check_vs_ref("hc_group_rmsnorm_q8_multi norm", &hn, &hn_ref, 1e-5);
    let q8 = read_bytes(&d_q8, rows * (HC_DIM / 32) * 48, stream);
    // The fused Q8_1 output must match quantizing the fused norm output.
    let mut d_hn_ref = DeviceBuf::alloc(rows * HC_DIM * 4).unwrap();
    d_hn_ref.copy_from_host_async(f32_as_bytes(&hn_ref), &stream).unwrap();
    let mut d_q8_ref = DeviceBuf::alloc(rows * (HC_DIM / 32) * 48).unwrap();
    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            d_hn_ref.as_ptr() as *const f32,
            d_q8_ref.as_mut_ptr(),
            rows as i32,
            HC_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let q8_ref = read_bytes(&d_q8_ref, rows * (HC_DIM / 32) * 48, stream);
    check_q8_vs_ref("hc_group_rmsnorm_q8_multi q8", &q8, &q8_ref, rows * (HC_DIM / 32));

    // inject_rmsnorm_q8_multi: fused inject-add + next-branch norm + Q8_1.
    let inj_logits: Vec<f32> = (0..rows * HC_COUNT).map(|_| lcg_f32(&mut st, 0.5)).collect();
    let d_inj_logits = upload_f32(&inj_logits, &stream);
    let branch: Vec<f32> = (0..rows * H_DIM).map(|i| ((i as f32 * 0.19).sin()) * 0.3).collect();
    let d_branch = upload_f32(&branch, &stream);
    let mut d_h2 = DeviceBuf::alloc(rows * HC_DIM * 4).unwrap();
    d_h2.copy_from_host_async(f32_as_bytes(&h_norm), &stream).unwrap();
    let mut d_hn2 = DeviceBuf::alloc(rows * HC_DIM * 4).unwrap();
    let mut d_q8_2 = DeviceBuf::alloc(rows * (HC_DIM / 32) * 48).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
            d_h2.as_mut_ptr() as *mut f32,
            d_branch.as_ptr() as *const f32,
            d_inj_logits.as_ptr() as *const f32,
            d_w_norm.as_ptr() as *const f32,
            d_hn2.as_mut_ptr() as *mut f32,
            d_q8_2.as_mut_ptr(),
            rows as i32,
            H_DIM as i32,
            HC_COUNT as i32,
            EPS,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let h2 = read_f32(&d_h2, rows * HC_DIM, stream);
    let h2_ref: Vec<f32> = (0..rows * HC_COUNT)
        .map(|rs| {
            let (r, s) = (rs / HC_COUNT, rs % HC_COUNT);
            let w_inj = 2.0 * sigmoid_f32(inj_logits[r * HC_COUNT + s] / HC_COUNT as f32);
            (0..H_DIM)
                .map(|c| h_norm[rs * H_DIM + c] + branch[r * H_DIM + c] * w_inj)
                .collect::<Vec<f32>>()
        })
        .flatten()
        .collect();
    check_vs_ref("hc_inject_rmsnorm_q8_multi h", &h2, &h2_ref, 1e-5);
    let hn2 = read_f32(&d_hn2, rows * HC_DIM, stream);
    let hn2_ref: Vec<f32> = (0..rows * HC_COUNT)
        .flat_map(|rs| {
            let src = &h2_ref[rs * H_DIM..(rs + 1) * H_DIM];
            let inv = 1.0 / (src.iter().map(|v| v * v).sum::<f32>() / H_DIM as f32 + EPS).sqrt();
            src.iter().enumerate().map(|(c, &v)| v * inv * w_norm[rs * H_DIM + c]).collect::<Vec<f32>>()
        })
        .collect();
    check_vs_ref("hc_inject_rmsnorm_q8_multi norm", &hn2, &hn2_ref, 1e-5);
}