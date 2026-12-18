#![cfg(target_os = "linux")]

mod common;

use barbatos_cuda_sys::*;

const H_DIM: usize = 2048;
const N_FF: usize = 512;
const OUT_DIM: usize = 2048;
const MAX_ROWS: usize = 34;
const CANARY: usize = 32;
const CANARY_VAL: f32 = 1234.5;

fn next_u32(st: &mut u64) -> u32 {
    *st = st
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*st >> 32) as u32
}

fn next_f(st: &mut u64) -> f32 {
    ((next_u32(st) >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.8
}

fn make_soa(out_d: usize, in_d: usize, st: &mut u64, stream: &CudaStream) -> DeviceBuf {
    let nb = in_d / 32;
    let mut h = vec![0u8; out_d * in_d + out_d * nb * 2];
    for v in h[..out_d * in_d].iter_mut() {
        *v = ((next_u32(st) & 0x7F) as i8 - 64) as u8;
    }
    let ds_off = out_d * in_d;
    let scale_f16: u16 = 0x2900; // ~0.008 in fp16
    for i in 0..(out_d * nb) {
        h[ds_off + i * 2..ds_off + i * 2 + 2].copy_from_slice(&scale_f16.to_le_bytes());
    }
    let mut d = DeviceBuf::alloc(h.len()).unwrap();
    d.copy_from_host_async(&h, stream).unwrap();
    stream.sync().unwrap();
    d
}

fn upload_f32(v: &[f32], stream: &CudaStream) -> DeviceBuf {
    let mut d = DeviceBuf::alloc(v.len() * 4).unwrap();
    d.copy_from_host_async(common::f32_as_bytes(v), stream)
        .unwrap();
    d
}

fn read_f32(d: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<f32> {
    let mut b = vec![0u8; n * 4];
    d.copy_to_host_async(&mut b, stream).unwrap();
    stream.sync().unwrap();
    common::bytes_as_f32(&b)
}

fn reset_from(d: &mut DeviceBuf, src: &[f32], stream: &CudaStream) {
    d.copy_from_host_async(common::f32_as_bytes(src), stream)
        .unwrap();
}

fn check_result(label: &str, got: &[f32], base: &[f32], n: usize) {
    assert_eq!(got.len(), n + CANARY, "{label}: bad buffer length");
    for (i, v) in got[..n].iter().enumerate() {
        assert!(v.is_finite(), "{label}: non-finite output at {i}: {v}");
    }
    for (i, v) in base[..n].iter().enumerate() {
        assert!(v.is_finite(), "{label}: non-finite reference at {i}: {v}");
    }
    let max_abs = base[..n].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let max_err = got[..n]
        .iter()
        .zip(base[..n].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs > 1e-3 && max_err < 1e-3 * max_abs.max(1.0),
        "{label}: max_err={max_err} max_abs={max_abs}"
    );
}

fn check_canary(label: &str, got: &[f32], n: usize) {
    for (i, v) in got[n..n + CANARY].iter().enumerate() {
        assert_eq!(
            v.to_bits(),
            CANARY_VAL.to_bits(),
            "{label}: trailing canary corrupted at +{i}: {v}"
        );
    }
}

#[test]
#[ignore = "requires CUDA GPU (wide shared expert parity test)"]
fn wide_verify_shared_parity() {
    let devs = device_count().unwrap_or(0);
    assert!(devs > 0, "no CUDA device available");
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    let mut rng: u64 = 0xfeed_face_cafe_beef;
    let d_wg = make_soa(N_FF, H_DIM, &mut rng, &stream);
    let d_wu = make_soa(N_FF, H_DIM, &mut rng, &stream);
    let d_wd = make_soa(H_DIM, N_FF, &mut rng, &stream);

    // BF16 gate projection weights, uploaded as little-endian u16 bytes.
    let mut gi_bytes = Vec::with_capacity(H_DIM * 2);
    for _ in 0..H_DIM {
        let b = (next_f(&mut rng).to_bits() >> 16) as u16;
        gi_bytes.extend_from_slice(&b.to_le_bytes());
    }
    let mut d_gi = DeviceBuf::alloc(gi_bytes.len()).unwrap();
    d_gi.copy_from_host_async(&gi_bytes, &stream).unwrap();
    stream.sync().unwrap();

    // Shared max-row scratch sized for the largest shape exercised here.
    let mut d_q8 = DeviceBuf::alloc(MAX_ROWS * (H_DIM / 32) * 48).unwrap();
    let mut d_sh = DeviceBuf::alloc(MAX_ROWS * N_FF * 4).unwrap();
    let mut d_so = DeviceBuf::alloc(MAX_ROWS * H_DIM * 4).unwrap();
    let mut d_q8_h = DeviceBuf::alloc(MAX_ROWS * (N_FF / 32) * 48).unwrap();

    // Independent unfused 5-launch reference path.
    let reference = |rows: usize,
                     d_x: &DeviceBuf,
                     d_sig: &mut DeviceBuf,
                     d_out: &mut DeviceBuf,
                     base_full: &[f32],
                     d_q8: &DeviceBuf,
                     d_sh: &mut DeviceBuf,
                     d_so: &mut DeviceBuf,
                     d_q8_h: &mut DeviceBuf| {
        reset_from(d_out, base_full, &stream);
        assert_eq!(
            unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    d_wg.as_ptr(),
                    d_wu.as_ptr(),
                    d_q8.as_ptr(),
                    d_sh.as_mut_ptr() as *mut f32,
                    rows as i32,
                    N_FF as i32,
                    H_DIM as i32,
                    stream.raw(),
                )
            },
            0,
            "reference swiglu_preq rows={rows}"
        );
        assert_eq!(
            unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_sh.as_ptr() as *const f32,
                    d_q8_h.as_mut_ptr(),
                    rows as i32,
                    N_FF as i32,
                    stream.raw(),
                )
            },
            0,
            "reference quantize hidden rows={rows}"
        );
        assert_eq!(
            unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_wd.as_ptr(),
                    d_q8_h.as_ptr(),
                    d_so.as_mut_ptr() as *mut f32,
                    rows as i32,
                    H_DIM as i32,
                    N_FF as i32,
                    stream.raw(),
                )
            },
            0,
            "reference down gemm rows={rows}"
        );
        assert_eq!(
            unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    d_gi.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_sig.as_mut_ptr() as *mut f32,
                    rows as i32,
                    1,
                    H_DIM as i32,
                    stream.raw(),
                )
            },
            0,
            "reference bf16 gate rows={rows}"
        );
        assert_eq!(
            unsafe {
                ffi::barbatos_shared_expert_gate_add_f32(
                    d_out.as_mut_ptr() as *mut f32,
                    d_so.as_ptr() as *const f32,
                    d_sig.as_ptr() as *const f32,
                    rows as i32,
                    H_DIM as i32,
                    stream.raw(),
                )
            },
            0,
            "reference gate add rows={rows}"
        );
    };

    for rows in [24usize, 26, 28, 30, 32] {
        let n = rows * OUT_DIM;
        let use_control = rows == 24;

        let x_h: Vec<f32> = (0..rows * H_DIM).map(|_| next_f(&mut rng)).collect();
        let base_h: Vec<f32> = (0..rows * H_DIM).map(|_| next_f(&mut rng)).collect();
        let mut base_full = base_h.clone();
        base_full.extend(std::iter::repeat_n(CANARY_VAL, CANARY));

        let d_x = upload_f32(&x_h, &stream);
        stream.sync().unwrap();

        assert_eq!(
            unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_x.as_ptr() as *const f32,
                    d_q8.as_mut_ptr(),
                    rows as i32,
                    H_DIM as i32,
                    stream.raw(),
                )
            },
            0,
            "quantize x rows={rows}"
        );

        // Stage 1 must produce fresh FP32 hidden/scalar values on eager AND replay.
        let guarded = |n: usize| {
            let mut host = vec![f32::NAN; n];
            host.resize(n + CANARY, CANARY_VAL);
            host
        };
        let init_hidden = guarded(rows * N_FF);
        let init_sig = guarded(rows);
        let mut d_hidden = upload_f32(&init_hidden, &stream);
        let mut d_sig_ref = DeviceBuf::alloc(rows * 4).unwrap();
        let mut d_sig_fused = upload_f32(&init_sig, &stream);
        let mut d_sig_graph = upload_f32(&init_sig, &stream);
        let mut d_sig_verify = upload_f32(&init_sig, &stream);
        let mut d_sig_verify_graph = upload_f32(&init_sig, &stream);
        let check_stage = |hidden: &DeviceBuf, sig: &DeviceBuf| {
            for (label, buf, count) in [("hidden", hidden, rows * N_FF), ("scalar", sig, rows)] {
                let v = read_f32(buf, count + CANARY, &stream);
                assert!(
                    v[..count].iter().all(|x| x.is_finite()),
                    "{label} missing store: rows={rows}"
                );
                check_canary(label, &v, count);
            }
        };
        let mut d_out_ref = DeviceBuf::alloc((n + CANARY) * 4).unwrap();
        let mut d_out_eager = DeviceBuf::alloc((n + CANARY) * 4).unwrap();
        let mut d_out_graph = DeviceBuf::alloc((n + CANARY) * 4).unwrap();
        // The legacy 24-row, 512-wide branch also writes FP32, not Q8_1.

        reference(
            rows,
            &d_x,
            &mut d_sig_ref,
            &mut d_out_ref,
            &base_full,
            &d_q8,
            &mut d_sh,
            &mut d_so,
            &mut d_q8_h,
        );
        stream.sync().unwrap();
        let ref_full = read_f32(&d_out_ref, n + CANARY, &stream);
        check_canary(&format!("reference rows={rows}"), &ref_full, n);
        let ref_out = &ref_full[..n];
        let ref_max_abs = ref_out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            ref_max_abs > 1e-3,
            "reference output trivially small rows={rows} max_abs={ref_max_abs}"
        );

        if use_control {
            // 24-row control: original 2-launch fused entry point.
            reset_from(&mut d_out_eager, &base_full, &stream);
            assert_eq!(
                unsafe {
                    ffi::barbatos_q8_0_soa_shexp_fused_multi_f32(
                        d_wg.as_ptr(),
                        d_wu.as_ptr(),
                        d_wd.as_ptr(),
                        d_gi.as_ptr() as *const u16,
                        d_q8.as_ptr(),
                        d_x.as_ptr() as *const f32,
                        d_hidden.as_mut_ptr(),
                        d_sig_fused.as_mut_ptr() as *mut f32,
                        d_out_eager.as_mut_ptr() as *mut f32,
                        rows as i32,
                        H_DIM as i32,
                        N_FF as i32,
                        H_DIM as i32,
                        stream.raw(),
                    )
                },
                0,
                "control fused eager rows={rows}"
            );
            stream.sync().unwrap();
            let got = read_f32(&d_out_eager, n + CANARY, &stream);
            check_canary("control fused eager", &got, n);
            check_result(
                &format!("control fused eager rows={rows}"),
                &got,
                ref_out,
                n,
            );

            // Graph replay of the control path.
            stream.sync().unwrap();
            let capture = StreamCaptureGuard::begin(&stream).unwrap();
            assert_eq!(
                unsafe {
                    ffi::barbatos_q8_0_soa_shexp_fused_multi_f32(
                        d_wg.as_ptr(),
                        d_wu.as_ptr(),
                        d_wd.as_ptr(),
                        d_gi.as_ptr() as *const u16,
                        d_q8.as_ptr(),
                        d_x.as_ptr() as *const f32,
                        d_hidden.as_mut_ptr(),
                        d_sig_graph.as_mut_ptr() as *mut f32,
                        d_out_graph.as_mut_ptr() as *mut f32,
                        rows as i32,
                        H_DIM as i32,
                        N_FF as i32,
                        H_DIM as i32,
                        stream.raw(),
                    )
                },
                0,
                "control fused graph capture rows={rows}"
            );
            let graph = capture.finish().unwrap();
            check_stage(
                &d_hidden,
                if use_control {
                    &d_sig_fused
                } else {
                    &d_sig_verify
                },
            );
            reset_from(&mut d_hidden, &init_hidden, &stream);
            reset_from(&mut d_out_graph, &base_full, &stream);
            graph.launch(&stream).unwrap();
            stream.sync().unwrap();
            let got_g = read_f32(&d_out_graph, n + CANARY, &stream);
            check_canary("control fused graph", &got_g, n);
            check_result(
                &format!("control fused graph rows={rows}"),
                &got_g,
                ref_out,
                n,
            );
        } else {
            // 26/28/30/32: dedicated wide shared-expert verification path, eager.
            reset_from(&mut d_out_eager, &base_full, &stream);
            assert_eq!(
                unsafe {
                    ffi::barbatos_qwen4_shexp_verify32_f32(
                        d_wg.as_ptr(),
                        d_wu.as_ptr(),
                        d_wd.as_ptr(),
                        d_gi.as_ptr() as *const u16,
                        d_q8.as_ptr(),
                        d_x.as_ptr() as *const f32,
                        d_hidden.as_mut_ptr() as *mut f32,
                        d_sig_verify.as_mut_ptr() as *mut f32,
                        d_out_eager.as_mut_ptr() as *mut f32,
                        rows as i32,
                        OUT_DIM as i32,
                        N_FF as i32,
                        H_DIM as i32,
                        stream.raw(),
                    )
                },
                0,
                "verify32 eager rows={rows}"
            );
            stream.sync().unwrap();
            let got = read_f32(&d_out_eager, n + CANARY, &stream);
            check_canary(&format!("verify32 eager rows={rows}"), &got, n);
            check_result(&format!("verify32 eager rows={rows}"), &got, ref_out, n);

            // Graph replay: capture once, reset additive branch output to base, replay.
            stream.sync().unwrap();
            let capture = StreamCaptureGuard::begin(&stream).unwrap();
            assert_eq!(
                unsafe {
                    ffi::barbatos_qwen4_shexp_verify32_f32(
                        d_wg.as_ptr(),
                        d_wu.as_ptr(),
                        d_wd.as_ptr(),
                        d_gi.as_ptr() as *const u16,
                        d_q8.as_ptr(),
                        d_x.as_ptr() as *const f32,
                        d_hidden.as_mut_ptr() as *mut f32,
                        d_sig_verify_graph.as_mut_ptr() as *mut f32,
                        d_out_graph.as_mut_ptr() as *mut f32,
                        rows as i32,
                        OUT_DIM as i32,
                        N_FF as i32,
                        H_DIM as i32,
                        stream.raw(),
                    )
                },
                0,
                "verify32 graph capture rows={rows}"
            );
            let graph = capture.finish().unwrap();
            check_stage(
                &d_hidden,
                if use_control {
                    &d_sig_fused
                } else {
                    &d_sig_verify
                },
            );
            reset_from(&mut d_hidden, &init_hidden, &stream);
            reset_from(&mut d_out_graph, &base_full, &stream);
            graph.launch(&stream).unwrap();
            stream.sync().unwrap();
            let got_g = read_f32(&d_out_graph, n + CANARY, &stream);
            check_canary(&format!("verify32 graph rows={rows}"), &got_g, n);
            check_result(&format!("verify32 graph rows={rows}"), &got_g, ref_out, n);
        }
        check_stage(
            &d_hidden,
            if use_control {
                &d_sig_graph
            } else {
                &d_sig_verify_graph
            },
        );
        eprintln!("PASS shared rows={rows} eager+replay");
    }

    // Negative shape cases with real, adequately sized buffers for MAX_ROWS.
    let neg_rows = 26usize;
    let neg_x_h: Vec<f32> = (0..MAX_ROWS * H_DIM).map(|_| next_f(&mut rng)).collect();
    let neg_base_h: Vec<f32> = (0..MAX_ROWS * H_DIM).map(|_| next_f(&mut rng)).collect();
    let d_neg_x = upload_f32(&neg_x_h, &stream);
    stream.sync().unwrap();
    let mut d_neg_hidden = DeviceBuf::alloc(MAX_ROWS * N_FF * 4).unwrap();
    let mut d_neg_sig = DeviceBuf::alloc(MAX_ROWS * 4).unwrap();
    let mut d_neg_out = DeviceBuf::alloc(MAX_ROWS * OUT_DIM * 4).unwrap();
    let mut d_neg_q8 = DeviceBuf::alloc(MAX_ROWS * (H_DIM / 32) * 48).unwrap();
    d_neg_out
        .copy_from_host_async(common::f32_as_bytes(&neg_base_h), &stream)
        .unwrap();
    stream.sync().unwrap();
    assert_eq!(
        unsafe {
            ffi::barbatos_quantize_q8_1_f32(
                d_neg_x.as_ptr() as *const f32,
                d_neg_q8.as_mut_ptr(),
                MAX_ROWS as i32,
                H_DIM as i32,
                stream.raw(),
            )
        },
        0,
        "quantize negative fixture"
    );

    let call_verify = |rows: i32,
                       out_dim: i32,
                       n_ff: i32,
                       in_dim: i32,
                       hidden: &mut DeviceBuf,
                       sig: &mut DeviceBuf,
                       out: &mut DeviceBuf|
     -> i32 {
        unsafe {
            ffi::barbatos_qwen4_shexp_verify32_f32(
                d_wg.as_ptr(),
                d_wu.as_ptr(),
                d_wd.as_ptr(),
                d_gi.as_ptr() as *const u16,
                d_neg_q8.as_ptr(),
                d_neg_x.as_ptr() as *const f32,
                hidden.as_mut_ptr() as *mut f32,
                sig.as_mut_ptr() as *mut f32,
                out.as_mut_ptr() as *mut f32,
                rows,
                out_dim,
                n_ff,
                in_dim,
                stream.raw(),
            )
        }
    };

    let invalid_cases: &[(&str, i32, i32, i32, i32)] = &[
        ("rows=25", 25, OUT_DIM as i32, N_FF as i32, H_DIM as i32),
        ("rows=24", 24, OUT_DIM as i32, N_FF as i32, H_DIM as i32),
        ("rows=27 odd", 27, OUT_DIM as i32, N_FF as i32, H_DIM as i32),
        ("rows=29 odd", 29, OUT_DIM as i32, N_FF as i32, H_DIM as i32),
        ("rows=31 odd", 31, OUT_DIM as i32, N_FF as i32, H_DIM as i32),
        (
            "rows=33 too big",
            33,
            OUT_DIM as i32,
            N_FF as i32,
            H_DIM as i32,
        ),
        (
            "rows=34 too big",
            34,
            OUT_DIM as i32,
            N_FF as i32,
            H_DIM as i32,
        ),
        ("rows=0", 0, OUT_DIM as i32, N_FF as i32, H_DIM as i32),
        (
            "in_dim=1024",
            neg_rows as i32,
            OUT_DIM as i32,
            N_FF as i32,
            1024,
        ),
        (
            "out_dim=1024",
            neg_rows as i32,
            1024,
            N_FF as i32,
            H_DIM as i32,
        ),
        (
            "n_ff=256",
            neg_rows as i32,
            OUT_DIM as i32,
            256,
            H_DIM as i32,
        ),
    ];
    for &(label, rows, out_dim, n_ff, in_dim) in invalid_cases {
        let rc = call_verify(
            rows,
            out_dim,
            n_ff,
            in_dim,
            &mut d_neg_hidden,
            &mut d_neg_sig,
            &mut d_neg_out,
        );
        assert_ne!(rc, 0, "expected rejection for {label}, got rc={rc}");
    }

    // Null pointer rejection with otherwise valid shape and buffers.
    let rc_null = unsafe {
        ffi::barbatos_qwen4_shexp_verify32_f32(
            d_wg.as_ptr(),
            d_wu.as_ptr(),
            d_wd.as_ptr(),
            d_gi.as_ptr() as *const u16,
            d_neg_q8.as_ptr(),
            d_neg_x.as_ptr() as *const f32,
            std::ptr::null_mut(),
            d_neg_sig.as_mut_ptr() as *mut f32,
            d_neg_out.as_mut_ptr() as *mut f32,
            neg_rows as i32,
            OUT_DIM as i32,
            N_FF as i32,
            H_DIM as i32,
            stream.raw(),
        )
    };
    assert_ne!(rc_null, 0, "expected rejection for null hidden buffer");
    stream.sync().unwrap();
}
