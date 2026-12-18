//! Standalone wide-verify parity + per-forward-step microbenchmark for the opt-in
//! rows=25..=32 dense GEMM entries:
//!   - `barbatos_bf16_gemm_32_f32` (MoE router 256x2048, alpha/beta-shaped 32x2048)
//!   - `barbatos_q8_0_soa_gemm_preq_outproj32_f32` (attn_out 2048x4096)
//!
//! Built for `crates/barbatos-cuda-sys/tests/verify_bf16_gemm32.rs` on Linux CUDA.
//! Run with: `cargo test -p barbatos-cuda-sys --test verify_bf16_gemm32 -- --ignored --nocapture`
#![cfg(target_os = "linux")]

mod common;

use barbatos_cuda_sys::*;
use std::ffi::c_void;

const MAX_ROWS: usize = 34;
const TAIL_BYTES: usize = 256;
const POISON: u8 = 0xff;
const ROW_CASES: [usize; 6] = [25, 26, 28, 30, 31, 32];
const BENCH_ROW_CASES: [usize; 3] = [26, 28, 32];

// Qwen4 step call counts (40 MoE layers + 30 GDN layers + 40 attn_out projections).
const ROUTER_CALLS_PER_STEP: usize = 40;
const ALPHA_BETA_CALLS_PER_STEP: usize = 30;
const ATTN_OUT_CALLS_PER_STEP: usize = 40;

const ROUTER_OUT: usize = 256;
const ROUTER_IN: usize = 2048;
const ALPHA_OUT: usize = 32;
const ALPHA_IN: usize = 2048;
const ATTN_OUT_OUT: usize = 2048;
const ATTN_OUT_IN: usize = 4096;

fn next_u32(st: &mut u64) -> u32 {
    *st = st
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*st >> 32) as u32
}

fn next_f32(st: &mut u64) -> f32 {
    ((next_u32(st) >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.8
}

fn f32_to_bf16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let lsb = (b >> 16) & 1;
    (b.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// Deterministic little-endian BF16 weight matrix [out_dim, in_dim].
fn build_bf16(out_dim: usize, in_dim: usize, seed: u64) -> Vec<u8> {
    let mut st = seed;
    let mut bytes = Vec::with_capacity(out_dim * in_dim * 2);
    for _ in 0..(out_dim * in_dim) {
        let b = f32_to_bf16_bits(next_f32(&mut st));
        bytes.extend_from_slice(&b.to_le_bytes());
    }
    bytes
}

/// Deterministic Q8_0 SoA matrix [out_dim, in_dim] matching dense_gemv.cu layout.
fn build_q8_soa(out_dim: usize, in_dim: usize, seed: u64) -> Vec<u8> {
    let nb = in_dim / 32;
    let mut st = seed;
    let mut buf = vec![0u8; out_dim * (in_dim + nb * 2)];
    for b in buf[..out_dim * in_dim].iter_mut() {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *b = (((st >> 56) as i8) / 3) as u8;
    }
    let scales: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2A00];
    let d_off = out_dim * in_dim;
    for i in 0..(out_dim * nb) {
        let sc = scales[i & 3].to_le_bytes();
        buf[d_off + i * 2] = sc[0];
        buf[d_off + i * 2 + 1] = sc[1];
    }
    buf
}

fn upload(bytes: &[u8], stream: &CudaStream) -> DeviceBuf {
    let mut d = DeviceBuf::alloc(bytes.len()).unwrap();
    d.copy_from_host_async(bytes, stream).unwrap();
    stream.sync().unwrap();
    d
}

fn read_f32(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<f32> {
    let mut b = vec![0u8; n * 4];
    buf.copy_to_host_async(&mut b, stream).unwrap();
    stream.sync().unwrap();
    common::bytes_as_f32(&b)
}

fn poison_one(buf: &mut DeviceBuf, stream: &CudaStream) {
    let p = vec![POISON; buf.bytes()];
    buf.copy_from_host_async(&p, stream).unwrap();
    stream.sync().unwrap();
}

fn check_tail(label: &str, buf: &DeviceBuf, used_bytes: usize, stream: &CudaStream) {
    let mut all = vec![0u8; buf.bytes()];
    buf.copy_to_host_async(&mut all, stream).unwrap();
    stream.sync().unwrap();
    if let Some(pos) = all[used_bytes..].iter().position(|&b| b != POISON) {
        let at = used_bytes + pos;
        panic!(
            "{label}: trailing byte corrupted at offset {at} (0x{:02x})",
            all[at]
        );
    }
}

fn check_vs_ref(label: &str, got: &[f32], reference: &[f32]) {
    assert_eq!(got.len(), reference.len(), "{label}: length");
    let mut ref_max = 0.0f32;
    let mut max_err = 0.0f32;
    for (i, (&g, &e)) in got.iter().zip(reference).enumerate() {
        assert!(
            g.is_finite() && e.is_finite(),
            "{label}: non-finite at {i}: got={g} ref={e}"
        );
        let ae = e.abs();
        if ae > ref_max {
            ref_max = ae;
        }
        let d = (g - e).abs();
        if d > max_err {
            max_err = d;
        }
    }
    assert!(
        ref_max > 1e-3,
        "{label}: reference is trivially small max_abs={ref_max}"
    );
    let tol = 5e-3 * ref_max.max(1.0);
    assert!(
        max_err < tol,
        "{label}: max_err={max_err} tol={tol} ref_max={ref_max}"
    );
}

fn check_bits(label: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len(), "{label}: length");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "{label}: bit mismatch at {i}: got={g} exp={e}"
        );
    }
}

struct Bf16Case {
    out_dim: usize,
    in_dim: usize,
    d_w: DeviceBuf,
    d_x: DeviceBuf,
    d_out: DeviceBuf,
    d_ref: DeviceBuf,
}

fn alloc_bf16_case(out_dim: usize, in_dim: usize, seed: u64, stream: &CudaStream) -> Bf16Case {
    let w = build_bf16(out_dim, in_dim, seed);
    let mut st = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut x = Vec::with_capacity(MAX_ROWS * in_dim);
    for _ in 0..(MAX_ROWS * in_dim) {
        x.push(next_f32(&mut st));
    }
    let d_w = upload(&w, stream);
    let d_x = upload(common::f32_as_bytes(&x), stream);
    let bytes = MAX_ROWS * out_dim * 4 + TAIL_BYTES;
    let d_out = DeviceBuf::alloc(bytes).unwrap();
    let d_ref = DeviceBuf::alloc(bytes).unwrap();
    Bf16Case {
        out_dim,
        in_dim,
        d_w,
        d_x,
        d_out,
        d_ref,
    }
}

/// Parity vs row-by-row rows=1 reference + bit-exact CUDA graph replay + tail canary.
fn run_bf16_case(rows: usize, case: &mut Bf16Case, stream: &CudaStream) {
    let out_dim = case.out_dim;
    let in_dim = case.in_dim;
    let label = format!("bf16_32 rows={rows} out_dim={out_dim} in_dim={in_dim}");

    for r in 0..rows {
        let x_row = unsafe { (case.d_x.as_ptr() as *const f32).add(r * in_dim) };
        let out_row = unsafe { (case.d_ref.as_mut_ptr() as *mut f32).add(r * out_dim) };
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                case.d_w.as_ptr() as *const u16,
                x_row,
                out_row,
                1,
                out_dim as i32,
                in_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    stream.sync().unwrap();
    let reference = read_f32(&case.d_ref, rows * out_dim, stream);

    poison_one(&mut case.d_out, stream);
    check(unsafe {
        ffi::barbatos_bf16_gemm_32_f32(
            case.d_w.as_ptr() as *const u16,
            case.d_x.as_ptr() as *const f32,
            case.d_out.as_mut_ptr() as *mut f32,
            rows as i32,
            out_dim as i32,
            in_dim as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let eager = read_f32(&case.d_out, rows * out_dim, stream);
    check_vs_ref(&format!("{label} eager"), &eager, &reference);
    check_tail(
        &format!("{label} eager"),
        &case.d_out,
        rows * out_dim * 4,
        stream,
    );

    // CUDA graph capture + replay must be bit-exact vs eager.
    stream.sync().unwrap();
    poison_one(&mut case.d_out, stream);
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    check(unsafe {
        ffi::barbatos_bf16_gemm_32_f32(
            case.d_w.as_ptr() as *const u16,
            case.d_x.as_ptr() as *const f32,
            case.d_out.as_mut_ptr() as *mut f32,
            rows as i32,
            out_dim as i32,
            in_dim as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let graph = guard.finish().unwrap();
    poison_one(&mut case.d_out, stream);
    graph.launch(stream).unwrap();
    stream.sync().unwrap();
    let replay = read_f32(&case.d_out, rows * out_dim, stream);
    check_vs_ref(&format!("{label} replay"), &replay, &reference);
    check_tail(
        &format!("{label} replay"),
        &case.d_out,
        rows * out_dim * 4,
        stream,
    );
    check_bits(&format!("{label} replay vs eager"), &replay, &eager);
    eprintln!("PASS {label} eager+graph-replay");
}

struct Q8Case {
    out_dim: usize,
    in_dim: usize,
    row_bytes: usize,
    d_w: DeviceBuf,
    d_q8: DeviceBuf,
    d_out: DeviceBuf,
    d_ref: DeviceBuf,
}

fn alloc_q8_case(out_dim: usize, in_dim: usize, seed: u64, stream: &CudaStream) -> Q8Case {
    let w = build_q8_soa(out_dim, in_dim, seed);
    let mut st = seed ^ 0xa5a5_1234_0f0f_5678;
    let mut x = Vec::with_capacity(MAX_ROWS * in_dim);
    for _ in 0..(MAX_ROWS * in_dim) {
        x.push(next_f32(&mut st));
    }
    let d_w = upload(&w, stream);
    let d_x = upload(common::f32_as_bytes(&x), stream);
    let row_bytes = (in_dim / 32) * 48;
    let mut d_q8 = DeviceBuf::alloc(MAX_ROWS * row_bytes).unwrap();
    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            d_x.as_ptr() as *const f32,
            d_q8.as_mut_ptr(),
            MAX_ROWS as i32,
            in_dim as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let bytes = MAX_ROWS * out_dim * 4 + TAIL_BYTES;
    let d_out = DeviceBuf::alloc(bytes).unwrap();
    let d_ref = DeviceBuf::alloc(bytes).unwrap();
    Q8Case {
        out_dim,
        in_dim,
        row_bytes,
        d_w,
        d_q8,
        d_out,
        d_ref,
    }
}

fn run_q8_outproj32_case(rows: usize, case: &mut Q8Case, stream: &CudaStream) {
    let out_dim = case.out_dim;
    let in_dim = case.in_dim;
    let row_bytes = case.row_bytes;
    let label = format!("q8_outproj32 rows={rows} out_dim={out_dim} in_dim={in_dim}");

    for r in 0..rows {
        let x_row =
            unsafe { (case.d_q8.as_ptr() as *const u8).add(r * row_bytes) } as *const c_void;
        let out_row = unsafe { (case.d_ref.as_mut_ptr() as *mut f32).add(r * out_dim) };
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                case.d_w.as_ptr(),
                x_row,
                out_row,
                1,
                out_dim as i32,
                in_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    stream.sync().unwrap();
    let reference = read_f32(&case.d_ref, rows * out_dim, stream);

    poison_one(&mut case.d_out, stream);
    check(unsafe {
        ffi::barbatos_q8_0_soa_gemm_preq_outproj32_f32(
            case.d_w.as_ptr(),
            case.d_q8.as_ptr(),
            case.d_out.as_mut_ptr() as *mut f32,
            rows as i32,
            out_dim as i32,
            in_dim as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let eager = read_f32(&case.d_out, rows * out_dim, stream);
    check_vs_ref(&format!("{label} eager"), &eager, &reference);
    check_tail(
        &format!("{label} eager"),
        &case.d_out,
        rows * out_dim * 4,
        stream,
    );

    stream.sync().unwrap();
    poison_one(&mut case.d_out, stream);
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    check(unsafe {
        ffi::barbatos_q8_0_soa_gemm_preq_outproj32_f32(
            case.d_w.as_ptr(),
            case.d_q8.as_ptr(),
            case.d_out.as_mut_ptr() as *mut f32,
            rows as i32,
            out_dim as i32,
            in_dim as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let graph = guard.finish().unwrap();
    poison_one(&mut case.d_out, stream);
    graph.launch(stream).unwrap();
    stream.sync().unwrap();
    let replay = read_f32(&case.d_out, rows * out_dim, stream);
    check_vs_ref(&format!("{label} replay"), &replay, &reference);
    check_tail(
        &format!("{label} replay"),
        &case.d_out,
        rows * out_dim * 4,
        stream,
    );
    check_bits(&format!("{label} replay vs eager"), &replay, &eager);
    eprintln!("PASS {label} eager+graph-replay");
}

/// GPU event-timed best-of-N ms for a closure that enqueues a full forward-step's
/// worth of calls. Warmup first; stream.sync() after recording the end event and
/// BEFORE elapsed_ms().
fn time_ms<F: FnMut()>(stream: &CudaStream, warmup: usize, reps: usize, mut f: F) -> f32 {
    for _ in 0..warmup {
        f();
    }
    stream.sync().unwrap();
    let start = CudaEvent::new().unwrap();
    let end = CudaEvent::new().unwrap();
    let mut best = f32::MAX;
    for _ in 0..reps {
        start.record(stream).unwrap();
        f();
        end.record(stream).unwrap();
        stream.sync().unwrap();
        let ms = start.elapsed_ms(&end).unwrap();
        if ms < best {
            best = ms;
        }
    }
    best
}

#[test]
#[ignore = "requires CUDA GPU (wide BF16 GEMM32 parity and microbenchmark)"]
fn wide_verify_bf16_gemm32_parity_and_bench() {
    let devs = device_count().unwrap_or(0);
    assert!(devs > 0, "no CUDA device available");
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    let mut router = alloc_bf16_case(ROUTER_OUT, ROUTER_IN, 0x1111_2222_3333_4444, &stream);
    let mut alpha = alloc_bf16_case(ALPHA_OUT, ALPHA_IN, 0x5555_6666_7777_8888, &stream);
    let mut attn_out = alloc_q8_case(ATTN_OUT_OUT, ATTN_OUT_IN, 0x9999_aaaa_bbbb_cccc, &stream);

    // ---- 1. Exact parity vs 1-row reference + bit-exact graph replay + tail canaries ----
    for &rows in &ROW_CASES {
        run_bf16_case(rows, &mut router, &stream);
        run_bf16_case(rows, &mut alpha, &stream);
        run_q8_outproj32_case(rows, &mut attn_out, &stream);
    }

    // ---- 1b. Shape/pointer guards on the new entry points ----
    {
        let st = stream.raw();
        let w_bf = router.d_w.as_ptr() as *const u16;
        let x_bf = router.d_x.as_ptr() as *const f32;
        let o_bf = router.d_out.as_mut_ptr() as *mut f32;
        for (label, rows, out_dim, in_dim, w, x, o) in [
            ("bf16 rows=24", 24, ROUTER_OUT, ROUTER_IN, w_bf, x_bf, o_bf),
            ("bf16 rows=33", 33, ROUTER_OUT, ROUTER_IN, w_bf, x_bf, o_bf),
            ("bf16 out=24", 26, 24, ROUTER_IN, w_bf, x_bf, o_bf),
            ("bf16 out=8208", 26, 8208, ROUTER_IN, w_bf, x_bf, o_bf),
            ("bf16 in=2016", 26, ROUTER_OUT, 2016, w_bf, x_bf, o_bf),
            (
                "bf16 null w",
                26,
                ROUTER_OUT,
                ROUTER_IN,
                std::ptr::null(),
                x_bf,
                o_bf,
            ),
            (
                "bf16 null x",
                26,
                ROUTER_OUT,
                ROUTER_IN,
                w_bf,
                std::ptr::null(),
                o_bf,
            ),
            (
                "bf16 null out",
                26,
                ROUTER_OUT,
                ROUTER_IN,
                w_bf,
                x_bf,
                std::ptr::null_mut(),
            ),
        ] {
            let rc = unsafe {
                ffi::barbatos_bf16_gemm_32_f32(w, x, o, rows, out_dim as i32, in_dim as i32, st)
            };
            assert_ne!(rc, 0, "expected rejection for {label}, got rc={rc}");
        }

        let w_q = attn_out.d_w.as_ptr();
        let x_q = attn_out.d_q8.as_ptr();
        let o_q = attn_out.d_out.as_mut_ptr() as *mut f32;
        for (label, rows, out_dim, in_dim, w, x, o) in [
            ("q8 rows=24", 24, ATTN_OUT_OUT, ATTN_OUT_IN, w_q, x_q, o_q),
            ("q8 rows=33", 33, ATTN_OUT_OUT, ATTN_OUT_IN, w_q, x_q, o_q),
            ("q8 out=256", 26, 256, ATTN_OUT_IN, w_q, x_q, o_q),
            ("q8 out=4112", 26, 4112, ATTN_OUT_IN, w_q, x_q, o_q),
            ("q8 in=4032", 26, ATTN_OUT_OUT, 4032, w_q, x_q, o_q),
            (
                "q8 null w",
                26,
                ATTN_OUT_OUT,
                ATTN_OUT_IN,
                std::ptr::null(),
                x_q,
                o_q,
            ),
            (
                "q8 null x",
                26,
                ATTN_OUT_OUT,
                ATTN_OUT_IN,
                w_q,
                std::ptr::null(),
                o_q,
            ),
            (
                "q8 null out",
                26,
                ATTN_OUT_OUT,
                ATTN_OUT_IN,
                w_q,
                x_q,
                std::ptr::null_mut(),
            ),
        ] {
            let rc = unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_outproj32_f32(
                    w,
                    x,
                    o,
                    rows,
                    out_dim as i32,
                    in_dim as i32,
                    st,
                )
            };
            assert_ne!(rc, 0, "expected rejection for {label}, got rc={rc}");
        }
    }

    // ---- 2. Per-forward-step event-timed microbenchmark (old 25..32 fallback vs new) ----
    let rw = router.d_w.as_ptr() as *const u16;
    let rx = router.d_x.as_ptr() as *const f32;
    let ro = router.d_out.as_mut_ptr() as *mut f32;
    let aw = alpha.d_w.as_ptr() as *const u16;
    let ax = alpha.d_x.as_ptr() as *const f32;
    let ao = alpha.d_out.as_mut_ptr() as *mut f32;
    let qw = attn_out.d_w.as_ptr();
    let qx = attn_out.d_q8.as_ptr();
    let qo = attn_out.d_out.as_mut_ptr() as *mut f32;
    let raw_st = stream.raw();

    for &rows in &BENCH_ROW_CASES {
        let rows_i = rows as i32;

        let router_old = time_ms(&stream, 3, 25, move || {
            for _ in 0..ROUTER_CALLS_PER_STEP {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        rw,
                        rx,
                        ro,
                        rows_i,
                        ROUTER_OUT as i32,
                        ROUTER_IN as i32,
                        raw_st,
                    )
                })
                .unwrap();
            }
        });
        let router_new = time_ms(&stream, 3, 25, move || {
            for _ in 0..ROUTER_CALLS_PER_STEP {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_32_f32(
                        rw,
                        rx,
                        ro,
                        rows_i,
                        ROUTER_OUT as i32,
                        ROUTER_IN as i32,
                        raw_st,
                    )
                })
                .unwrap();
            }
        });

        let alpha_old = time_ms(&stream, 3, 25, move || {
            for _ in 0..ALPHA_BETA_CALLS_PER_STEP {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        aw,
                        ax,
                        ao,
                        rows_i,
                        ALPHA_OUT as i32,
                        ALPHA_IN as i32,
                        raw_st,
                    )
                })
                .unwrap();
            }
        });
        let alpha_new = time_ms(&stream, 3, 25, move || {
            for _ in 0..ALPHA_BETA_CALLS_PER_STEP {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_32_f32(
                        aw,
                        ax,
                        ao,
                        rows_i,
                        ALPHA_OUT as i32,
                        ALPHA_IN as i32,
                        raw_st,
                    )
                })
                .unwrap();
            }
        });

        let attn_old = time_ms(&stream, 3, 25, move || {
            for _ in 0..ATTN_OUT_CALLS_PER_STEP {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        qw,
                        qx,
                        qo,
                        rows_i,
                        ATTN_OUT_OUT as i32,
                        ATTN_OUT_IN as i32,
                        raw_st,
                    )
                })
                .unwrap();
            }
        });
        let attn_new = time_ms(&stream, 3, 25, move || {
            for _ in 0..ATTN_OUT_CALLS_PER_STEP {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_outproj32_f32(
                        qw,
                        qx,
                        qo,
                        rows_i,
                        ATTN_OUT_OUT as i32,
                        ATTN_OUT_IN as i32,
                        raw_st,
                    )
                })
                .unwrap();
            }
        });

        let router_saved = router_old - router_new;
        let alpha_saved = alpha_old - alpha_new;
        let attn_saved = attn_old - attn_new;
        let total_old = router_old + alpha_old + attn_old;
        let total_new = router_new + alpha_new + attn_new;
        let total_saved = total_old - total_new;
        eprintln!(
            "BENCH rows={rows}: router(40) old={router_old:.4}ms new={router_new:.4}ms saved={router_saved:.4}ms | \
             alpha/beta(30) old={alpha_old:.4}ms new={alpha_new:.4}ms saved={alpha_saved:.4}ms | \
             attn_out(40) old={attn_old:.4}ms new={attn_new:.4}ms saved={attn_saved:.4}ms | \
             FORWARD_STEP old={total_old:.4}ms new={total_new:.4}ms saved={total_saved:.4}ms"
        );
        eprintln!(
            "SAVED_PER_FORWARD_STEP rows={rows}: {total_saved:.4} ms \
             (router {router_saved:.4} + alpha/beta {alpha_saved:.4} + attn_out {attn_saved:.4})"
        );
    }
}
