//! Standalone Blackwell SM 12.0a OMMA.SF.16864 (mxf4nvf4) NVFP4 MoE prefill verification.
//!
//! Drop into `crates/barbatos-cuda-sys/tests/verify_moe_mxf4.rs` and run:
//!   cargo test -p barbatos-cuda-sys --test verify_moe_mxf4 -- --ignored --nocapture
//!
//! Tests:
//!   1. Deterministic 1-block identity + single-delta mapping test (proves lane / scale / split-half layout).
//!   2. Full MoE parity vs the existing FP16-dequant NVFP4 Tensor Core path at rows = 128, 512, 2048.
//!   3. Real Blackwell TFLOPs & speedup microbenchmark at rows = 512 and 2048 (40 layers equivalent).

#![cfg(target_os = "linux")]

mod common;

use barbatos_cuda_sys::*;
#[allow(unused_imports)]
use common::{bytes_as_f32, bytes_as_i32, f32_as_bytes};

extern "C" {
    fn barbatos_moe_prefill_mxf4_f32(
        x_f32: *const f32,
        expert_ids: *const i32,
        expert_weights: *const f32,
        expert_ptrs: *const u64,
        scratch_h_f32: *mut f32,
        out_f32: *mut f32,
        scratch_aux: *mut std::ffi::c_void,
        scratch_bytes: usize,
        rows: i32,
        n_embd: i32,
        n_ff: i32,
        k: i32,
        gate_softcap: f32,
        up_softcap: f32,
        stream: *mut std::ffi::c_void,
    ) -> i32;

    fn barbatos_moe_mxf4_matmul_test_f32(
        a_f32: *const f32,
        rows: i32,
        k_dim: i32,
        b_nvfp4: *const u8,
        b_row_tail: *const f32,
        out_f32: *mut f32,
        n_out: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}

const E2M1_1_0: u8 = 0b0010;
const E2M1_3_0: u8 = 0b0101;
const UE4M3_1_0: u8 = 0x38;

/// Write a single E2M1 nibble at (weight_row, k_col) in a Barbatos 36-byte NVFP4 block row.
fn set_weight_nibble(blob: &mut [u8], row: usize, k_col: usize, k_dim: usize, nibble: u8) {
    let n_blocks = k_dim / 64;
    let blk = k_col / 64;
    let within = k_col % 64;
    let sub = within / 16;
    let elem = within % 16;
    let byte_in_sub = elem % 8;
    let hi = elem >= 8;
    let off = (row * n_blocks + blk) * 36;
    // Every sub-block scale is 1.0; zero nibbles stay zero regardless.
    for s in 0..4 {
        blob[off + s] = UE4M3_1_0;
    }
    let b = off + 4 + sub * 8 + byte_in_sub;
    if hi {
        blob[b] = (blob[b] & 0x0F) | ((nibble & 0x0F) << 4);
    } else {
        blob[b] = (blob[b] & 0xF0) | (nibble & 0x0F);
    }
}

fn build_identity_nvfp4(n: usize) -> Vec<u8> {
    let n_blocks = n / 64;
    let mut b = vec![0u8; n * n_blocks * 36];
    for j in 0..n {
        set_weight_nibble(&mut b, j, j, n, E2M1_1_0);
    }
    b
}

fn build_delta_nvfp4(n: usize, j0: usize, k0: usize) -> Vec<u8> {
    let n_blocks = n / 64;
    let mut b = vec![0u8; n * n_blocks * 36];
    for j in 0..n {
        // all scales 1.0
        for blk in 0..n_blocks {
            let off = (j * n_blocks + blk) * 36;
            for s in 0..4 {
                b[off + s] = UE4M3_1_0;
            }
        }
    }
    set_weight_nibble(&mut b, j0, k0, n, E2M1_3_0);
    b
}

fn deterministic_mxf4_layout_checks() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const K_DIM: usize = 64;
    const ROWS: usize = 16;
    const N_OUT: usize = 64;

    // --- Test 1a: identity matrix, constant-per-row activations -> exact row/col/split-half check ---
    // Each row has a distinct constant value, so output must equal that value in every column of the row.
    let row_vals: [f32; ROWS] = [
        0.25, -0.5, 0.75, -1.0, 1.25, -1.5, 1.75, -2.0, 2.25, 0.5, -0.75, 1.0, -1.25, 1.5, -1.75,
        2.0,
    ];
    let mut a_host = vec![0.0f32; ROWS * K_DIM];
    for r in 0..ROWS {
        for k in 0..K_DIM {
            a_host[r * K_DIM + k] = row_vals[r];
        }
    }
    let b_id_host = build_identity_nvfp4(N_OUT);
    let mut a_dev = DeviceBuf::alloc(a_host.len() * 4).unwrap();
    let mut b_dev = DeviceBuf::alloc(b_id_host.len()).unwrap();
    let mut out_dev = DeviceBuf::alloc(ROWS * N_OUT * 4).unwrap();
    a_dev
        .copy_from_host_async(f32_as_bytes(&a_host), &stream)
        .unwrap();
    b_dev.copy_from_host_async(&b_id_host, &stream).unwrap();
    stream.sync().unwrap();

    check(unsafe {
        barbatos_moe_mxf4_matmul_test_f32(
            a_dev.as_ptr() as *const f32,
            ROWS as i32,
            K_DIM as i32,
            b_dev.as_ptr() as *const u8,
            std::ptr::null(),
            out_dev.as_mut_ptr() as *mut f32,
            N_OUT as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let mut out_host = vec![0.0f32; ROWS * N_OUT];
    out_dev
        .copy_to_host_async(f32_as_bytes_mut(&mut out_host), &stream)
        .unwrap();
    stream.sync().unwrap();

    let mut max_err_identity = 0.0f32;
    for r in 0..ROWS {
        for j in 0..N_OUT {
            let got = out_host[r * N_OUT + j];
            let want = row_vals[r];
            assert!(
                got.is_finite(),
                "identity output non-finite at r={r} j={j}: {got}"
            );
            max_err_identity = max_err_identity.max((got - want).abs());
            assert!(
                (got - want).abs() < 2e-3,
                "identity mapping mismatch at r={r} j={j}: got={got} want={want}"
            );
        }
    }
    eprintln!("TEST1 identity (64x64, 16 rows): max_abs_err={max_err_identity:.6} PASS");

    // --- Test 1b: single-delta weight at (j0=5, k0=37) = 3.0 with single-nonzero rows -> exact lanes ---
    const J0: usize = 5;
    const K0: usize = 37;
    let b_delta_host = build_delta_nvfp4(N_OUT, J0, K0);
    b_dev.copy_from_host_async(&b_delta_host, &stream).unwrap();
    let mut a_delta = vec![0.0f32; ROWS * K_DIM];
    let delta_vals: [f32; ROWS] = [
        0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 0.0, 0.25, -0.25, 3.0, -3.0, 4.0, -4.0, 6.0,
    ];
    for r in 0..ROWS {
        a_delta[r * K_DIM + K0] = delta_vals[r];
    }
    a_dev
        .copy_from_host_async(f32_as_bytes(&a_delta), &stream)
        .unwrap();
    stream.sync().unwrap();
    check(unsafe {
        barbatos_moe_mxf4_matmul_test_f32(
            a_dev.as_ptr() as *const f32,
            ROWS as i32,
            K_DIM as i32,
            b_dev.as_ptr() as *const u8,
            std::ptr::null(),
            out_dev.as_mut_ptr() as *mut f32,
            N_OUT as i32,
            stream.raw(),
        )
    })
    .unwrap();
    out_dev
        .copy_to_host_async(f32_as_bytes_mut(&mut out_host), &stream)
        .unwrap();
    stream.sync().unwrap();

    let mut max_delta_err = 0.0f32;
    let mut max_leak = 0.0f32;
    for r in 0..ROWS {
        for j in 0..N_OUT {
            let got = out_host[r * N_OUT + j];
            assert!(
                got.is_finite(),
                "delta output non-finite at r={r} j={j}: {got}"
            );
            if j == J0 {
                let want = 3.0f32 * delta_vals[r];
                max_delta_err = max_delta_err.max((got - want).abs());
                assert!(
                    (got - want).abs() < 2e-3,
                    "delta mismatch at r={r} j={j}: got={got} want={want}"
                );
            } else {
                max_leak = max_leak.max(got.abs());
                assert!(
                    got.abs() < 1e-5,
                    "delta leaked into j={j} at r={r}: got={got}"
                );
            }
        }
    }
    eprintln!(
        "TEST1 delta (j0={J0}, k0={K0}, val=3.0): max_err={max_delta_err:.6} max_leak={max_leak:.3e} PASS"
    );
}

fn f32_as_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len() * 4) }
}

fn make_nvfp4_experts(
    n_embd: usize,
    n_ff: usize,
    n_unique: usize,
    n_exp: usize,
    st: &mut u64,
    stream: &CudaStream,
) -> (Vec<DeviceBuf>, DeviceBuf) {
    let gu_row_bytes = (n_embd / 64) * 36;
    let d_row_bytes = (n_ff / 64) * 36;
    let tail_off = 2 * n_ff * gu_row_bytes + n_embd * d_row_bytes;
    let blob_bytes = (tail_off + 16 + 255) & !255;
    let next_u32 = |st: &mut u64| -> u32 {
        *st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*st >> 32) as u32
    };
    let mut bufs = Vec::with_capacity(n_unique);
    for _ in 0..n_unique {
        let mut h = vec![0u8; blob_bytes];
        for b in 0..(tail_off / 36) {
            let off = b * 36;
            for s in 0..4 {
                h[off + s] = (0x30 + (next_u32(st) & 7)) as u8;
            }
            for q in 0..32 {
                h[off + 4 + q] = (next_u32(st) & 0xFF) as u8;
            }
        }
        let tails: [f32; 4] = [0.15, 0.15, 0.15, 0.0];
        for (i, t) in tails.iter().enumerate() {
            h[tail_off + i * 4..tail_off + (i + 1) * 4].copy_from_slice(&t.to_le_bytes());
        }
        let mut d = DeviceBuf::alloc(blob_bytes).unwrap();
        d.copy_from_host_async(&h, stream).unwrap();
        bufs.push(d);
    }
    let ptrs_h: Vec<u64> = (0..n_exp)
        .map(|e| bufs[e % n_unique].as_ptr() as u64)
        .collect();
    let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
    ptrs_d
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_h.len() * 8) },
            stream,
        )
        .unwrap();
    (bufs, ptrs_d)
}

#[allow(clippy::too_many_arguments)]
fn run_moe_case(
    rows: usize,
    n_embd: usize,
    n_ff: usize,
    k: usize,
    n_exp: usize,
    _n_unique: usize,
    ptrs_d: &DeviceBuf,
    rng: &mut u64,
    stream: &CudaStream,
) -> (Vec<f32>, Vec<f32>) {
    let mut seed = *rng;
    let next_u32 = |st: &mut u64| -> u32 {
        *st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*st >> 32) as u32
    };
    let next_f = |st: &mut u64| -> f32 {
        let u = (next_u32(st) >> 8) as f32 / (1u32 << 24) as f32;
        (u - 0.5) * 1.2
    };
    let x_h: Vec<f32> = (0..rows * n_embd).map(|_| next_f(&mut seed)).collect();
    let mut ids_h = Vec::with_capacity(rows * k);
    let mut wts_h = Vec::with_capacity(rows * k);
    for r in 0..rows {
        let mut chosen = Vec::with_capacity(k);
        while chosen.len() < k {
            let e = ((r * 3 + chosen.len() * 31 + (next_u32(&mut seed) as usize)) % n_exp) as i32;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        for e in chosen {
            ids_h.push(e);
            wts_h.push(1.0f32 / k as f32);
        }
    }
    let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
    let mut d_ids = DeviceBuf::alloc(ids_h.len() * 4).unwrap();
    let mut d_wts = DeviceBuf::alloc(wts_h.len() * 4).unwrap();
    let mut d_out_ref = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
    let mut d_out_mxf = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
    let mut scratch_gu = DeviceBuf::alloc(rows * k * n_ff * 4).unwrap();
    let mut scratch_aux = DeviceBuf::alloc(36 * 1024 * 1024).unwrap();
    d_x.copy_from_host_async(f32_as_bytes(&x_h), stream)
        .unwrap();
    d_ids
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, ids_h.len() * 4) },
            stream,
        )
        .unwrap();
    d_wts
        .copy_from_host_async(f32_as_bytes(&wts_h), stream)
        .unwrap();
    scratch_aux.zero_async(stream).unwrap();
    scratch_gu.zero_async(stream).unwrap();

    // Existing FP16-dequant NVFP4 Tensor Core prefill path (rows > 64 -> large-batch MMA).
    check(unsafe {
        ffi::barbatos_moe_forward_overlay(
            d_x.as_ptr() as *const f32,
            d_ids.as_ptr() as *const i32,
            d_wts.as_ptr() as *const f32,
            ptrs_d.as_ptr() as *const u64,
            scratch_gu.as_mut_ptr() as *mut f32,
            d_out_ref.as_mut_ptr() as *mut f32,
            scratch_aux.as_mut_ptr(),
            rows as i32,
            n_embd as i32,
            n_ff as i32,
            k as i32,
            40,
            0.0,
            0.0,
            stream.raw(),
        )
    })
    .unwrap();

    // Native Blackwell OMMA.SF.16864 mxf4nvf4 prefill.
    check(unsafe {
        barbatos_moe_prefill_mxf4_f32(
            d_x.as_ptr() as *const f32,
            d_ids.as_ptr() as *const i32,
            d_wts.as_ptr() as *const f32,
            ptrs_d.as_ptr() as *const u64,
            scratch_gu.as_mut_ptr() as *mut f32,
            d_out_mxf.as_mut_ptr() as *mut f32,
            scratch_aux.as_mut_ptr(),
            36 * 1024 * 1024,
            rows as i32,
            n_embd as i32,
            n_ff as i32,
            k as i32,
            0.0,
            0.0,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();

    let mut ref_h = vec![0.0f32; rows * n_embd];
    let mut mxf_h = vec![0.0f32; rows * n_embd];
    d_out_ref
        .copy_to_host_async(f32_as_bytes_mut(&mut ref_h), stream)
        .unwrap();
    d_out_mxf
        .copy_to_host_async(f32_as_bytes_mut(&mut mxf_h), stream)
        .unwrap();
    stream.sync().unwrap();
    *rng = seed;
    (ref_h, mxf_h)
}

fn parity_report(label: &str, rows: usize, n_embd: usize, n_ff: usize, a: &[f32], b: &[f32]) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mut abs_ref_sum = 0.0f64;
    let mut max_abs_err = 0.0f32;
    let mut max_abs_ref = 0.0f32;
    let mut max_rel_elem = 0.0f32;
    let mut nonfinite = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            nonfinite += 1;
            continue;
        }
        let e = (x - y).abs();
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
        abs_sum += e as f64;
        abs_ref_sum += x.abs() as f64;
        max_abs_err = max_abs_err.max(e);
        max_abs_ref = max_abs_ref.max(x.abs());
        if x.abs() > 1e-4 {
            max_rel_elem = max_rel_elem.max(e / x.abs());
        }
    }
    assert_eq!(
        nonfinite, 0,
        "{label} rows={rows} ({n_embd}x{n_ff}) produced {nonfinite} NaN/Inf values"
    );
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    let mean_rel = if abs_ref_sum > 0.0 {
        abs_sum / abs_ref_sum
    } else {
        0.0
    };
    let max_rel_norm = if max_abs_ref > 0.0 {
        max_abs_err / max_abs_ref
    } else {
        0.0
    };
    eprintln!(
        "PARITY {label:18} rows={rows:4} ({n_embd}x{n_ff}): cos={cos:.6} mean_rel={mean_rel:.5} max_rel={max_rel_norm:.5} max_elem_rel={max_rel_elem:.4} max_abs_err={max_abs_err:.4} max_abs_ref={max_abs_ref:.4} NaN=0"
    );
    assert!(
        cos >= 0.98,
        "{label} rows={rows} cosine similarity too low: {cos}"
    );
    assert!(
        max_rel_norm < 0.40,
        "{label} rows={rows} max normalized error too high: {max_rel_norm}"
    );
}

#[allow(clippy::too_many_arguments)]
fn bench_one(
    label: &str,
    rows: usize,
    n_embd: usize,
    n_ff: usize,
    k: usize,
    iters: usize,
    x_dev: &DeviceBuf,
    ids_dev: &DeviceBuf,
    wts_dev: &DeviceBuf,
    ptrs_d: &DeviceBuf,
    scratch_gu: &mut DeviceBuf,
    scratch_aux: &mut DeviceBuf,
    out_dev: &mut DeviceBuf,
    stream: &CudaStream,
) {
    let ev0 = CudaEvent::new().unwrap();
    let ev1 = CudaEvent::new().unwrap();

    let run_ref =
        |scratch_gu: &mut DeviceBuf, scratch_aux: &mut DeviceBuf, out_dev: &mut DeviceBuf| {
            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    x_dev.as_ptr() as *const f32,
                    ids_dev.as_ptr() as *const i32,
                    wts_dev.as_ptr() as *const f32,
                    ptrs_d.as_ptr() as *const u64,
                    scratch_gu.as_mut_ptr() as *mut f32,
                    out_dev.as_mut_ptr() as *mut f32,
                    scratch_aux.as_mut_ptr(),
                    rows as i32,
                    n_embd as i32,
                    n_ff as i32,
                    k as i32,
                    40,
                    0.0,
                    0.0,
                    stream.raw(),
                )
            })
            .unwrap();
        };
    let run_mxf =
        |scratch_gu: &mut DeviceBuf, scratch_aux: &mut DeviceBuf, out_dev: &mut DeviceBuf| {
            check(unsafe {
                barbatos_moe_prefill_mxf4_f32(
                    x_dev.as_ptr() as *const f32,
                    ids_dev.as_ptr() as *const i32,
                    wts_dev.as_ptr() as *const f32,
                    ptrs_d.as_ptr() as *const u64,
                    scratch_gu.as_mut_ptr() as *mut f32,
                    out_dev.as_mut_ptr() as *mut f32,
                    scratch_aux.as_mut_ptr(),
                    36 * 1024 * 1024,
                    rows as i32,
                    n_embd as i32,
                    n_ff as i32,
                    k as i32,
                    0.0,
                    0.0,
                    stream.raw(),
                )
            })
            .unwrap();
        };

    for _ in 0..3 {
        run_ref(&mut *scratch_gu, &mut *scratch_aux, &mut *out_dev);
        run_mxf(&mut *scratch_gu, &mut *scratch_aux, &mut *out_dev);
    }
    stream.sync().unwrap();

    ev0.record(stream).unwrap();
    for _ in 0..iters {
        run_ref(&mut *scratch_gu, &mut *scratch_aux, &mut *out_dev);
    }
    ev1.record(stream).unwrap();
    stream.sync().unwrap();
    let ref_ms = ev0.elapsed_ms(&ev1).unwrap() as f64 / iters as f64;

    ev0.record(stream).unwrap();
    for _ in 0..iters {
        run_mxf(&mut *scratch_gu, &mut *scratch_aux, &mut *out_dev);
    }
    ev1.record(stream).unwrap();
    stream.sync().unwrap();
    let mxf_ms = ev0.elapsed_ms(&ev1).unwrap() as f64 / iters as f64;

    stream.sync().unwrap();
    let flops = (rows * k) as f64 * 6.0 * (n_embd as f64) * (n_ff as f64);
    let ref_tflops = flops / (ref_ms * 1e-3) / 1e12;
    let mxf_tflops = flops / (mxf_ms * 1e-3) / 1e12;
    let speedup = ref_ms / mxf_ms;
    eprintln!(
        "BENCH {label:16} rows={rows:4} ({n_embd}x{n_ff}): FP16-dequant {ref_ms:7.4} ms ({ref_tflops:7.1} TFLOPs) | OMMA.SF.16864 {mxf_ms:7.4} ms ({mxf_tflops:7.1} TFLOPs) | speedup={speedup:.3}x | 40-layer equiv: {:.2} ms vs {:.2} ms",
        ref_ms * 40.0,
        mxf_ms * 40.0
    );
}

#[test]
#[ignore = "requires Blackwell SM 12.0a GPU (OMMA.SF.16864 mxf4nvf4)"]
fn wide_verify_moe_mxf4_parity_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        eprintln!("No CUDA device; skipping.");
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    // ---- Test 1: exact 1-block identity + delta mapping test ----
    deterministic_mxf4_layout_checks();

    // ---- Test 2: full MoE parity vs existing FP16-dequant NVFP4 TC path ----
    const N_EMBD: usize = 2048;
    const N_FF: usize = 512;
    const N_EXPERT: usize = 256;
    const K: usize = 8;
    let mut rng: u64 = 0x1357_9bdf_2468_ace0;
    let (_bufs, ptrs_d) = make_nvfp4_experts(N_EMBD, N_FF, 8, N_EXPERT, &mut rng, &stream);
    for &rows in &[128usize, 512, 2048] {
        let mut seed = rng;
        let (ref_h, mxf_h) = run_moe_case(
            rows, N_EMBD, N_FF, K, N_EXPERT, 8, &ptrs_d, &mut seed, &stream,
        );
        rng = seed;
        parity_report("MoE mxf4 vs FP16", rows, N_EMBD, N_FF, &ref_h, &mxf_h);
    }

    // ---- Test 3: real Blackwell TFLOPs & speedup microbenchmark (40-layer equivalent) ----
    let mut bench_rng: u64 = 0xdead_beef_cafe_1357;
    let (_bench_bufs, bench_ptrs) =
        make_nvfp4_experts(N_EMBD, N_FF, 8, N_EXPERT, &mut bench_rng, &stream);
    for &(rows, iters) in &[(512usize, 12usize), (2048usize, 8usize)] {
        let mut seed = bench_rng;
        let next_u32 = |st: &mut u64| -> u32 {
            *st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*st >> 32) as u32
        };
        let next_f = |st: &mut u64| -> f32 {
            let u = (next_u32(st) >> 8) as f32 / (1u32 << 24) as f32;
            (u - 0.5) * 1.2
        };
        let x_h: Vec<f32> = (0..rows * N_EMBD).map(|_| next_f(&mut seed)).collect();
        let mut ids_h = Vec::with_capacity(rows * K);
        let mut wts_h = Vec::with_capacity(rows * K);
        for r in 0..rows {
            let mut chosen = Vec::with_capacity(K);
            while chosen.len() < K {
                let e = ((r / 2) * 3
                    + chosen.len() * 17
                    + (next_u32(&mut seed) as usize % (N_EXPERT / 4)))
                    % N_EXPERT;
                if !chosen.contains(&(e as i32)) {
                    chosen.push(e as i32);
                }
            }
            for e in chosen {
                ids_h.push(e);
                wts_h.push(1.0f32 / K as f32);
            }
        }
        let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
        let mut d_ids = DeviceBuf::alloc(ids_h.len() * 4).unwrap();
        let mut d_wts = DeviceBuf::alloc(wts_h.len() * 4).unwrap();
        let mut d_out = DeviceBuf::alloc(rows * N_EMBD * 4).unwrap();
        let mut scratch_gu = DeviceBuf::alloc(rows * K * N_FF * 4).unwrap();
        let mut scratch_aux = DeviceBuf::alloc(36 * 1024 * 1024).unwrap();
        d_x.copy_from_host_async(f32_as_bytes(&x_h), &stream)
            .unwrap();
        d_ids
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, ids_h.len() * 4) },
                &stream,
            )
            .unwrap();
        d_wts
            .copy_from_host_async(f32_as_bytes(&wts_h), &stream)
            .unwrap();
        scratch_gu.zero_async(&stream).unwrap();
        scratch_aux.zero_async(&stream).unwrap();
        stream.sync().unwrap();

        bench_one(
            "qwen4_moe_mxf4",
            rows,
            N_EMBD,
            N_FF,
            K,
            iters,
            &d_x,
            &d_ids,
            &d_wts,
            &bench_ptrs,
            &mut scratch_gu,
            &mut scratch_aux,
            &mut d_out,
            &stream,
        );
    }
}
