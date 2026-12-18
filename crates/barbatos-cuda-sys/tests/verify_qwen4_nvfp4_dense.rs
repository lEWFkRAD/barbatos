//! Standalone Blackwell SM 12.0a NVFP4 dense GEMM parity + TFLOPs verification for
//! Qwen4-35B-A3B's exact dense shapes.
//!
//! Drop into `crates/barbatos-cuda-sys/tests/verify_qwen4_nvfp4_dense.rs` and run:
//!   cargo test -p barbatos-cuda-sys --test verify_qwen4_nvfp4_dense -- --ignored --nocapture
//!
//! Compares `barbatos_qwen4_nvfp4_dense_gemm_f32` (36-byte NVFP4 weights: dp4a decode
//! path for rows 1..=16, split-half NVFP4 + OMMA.SF.16864 for rows >= 17) against the
//! production `barbatos_q8_0_soa_gemm_preq_f32` reference across:
//!   * LM head   (248320 x 2048) rows = [1, 16, 24, 32, 64]
//!   * attn_out  (2048 x 4096)   rows = [1, 16, 24, 32, 64, 2048]
//!   * QKV       (8192 x 2048)   rows = [1, 16, 24, 32, 64, 2048]
//!
//! Prints cosine similarity, max abs err, real GPU ms, weight GB/s and TFLOPs, and the
//! NVFP4 speedup vs Q8_0 SoA (events are stream-synchronised before elapsed_ms).

#![cfg(target_os = "linux")]

use barbatos_cuda_sys::*;

extern "C" {
    fn barbatos_qwen4_nvfp4_dense_gemm_f32(
        w_nvfp4: *const std::ffi::c_void,
        w_global_scale: f32,
        x_f32: *const f32,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        scratch: *mut std::ffi::c_void,
        stream: *mut std::ffi::c_void,
    ) -> i32;

    fn barbatos_qwen4_nvfp4_dense_scratch_bytes(rows: i32, in_dim: i32) -> usize;
}

// ---------------------------------------------------------------------------
// Compact self-contained NVFP4 encoder (mirrors the proven dsv41 layout)
// ---------------------------------------------------------------------------

const NVFP4_ELEMS: usize = 64;
const NVFP4_BYTES: usize = 36;

fn ue4m3_to_f32(code: u8) -> f32 {
    let e = ((code >> 3) & 15) as u32;
    let m = (code & 7) as u32;
    if e == 0 {
        (m as f32) * (1.0 / 512.0)
    } else {
        f32::from_bits(((e + 120) << 23) | (m << 20))
    }
}

fn ue4m3_round(x: f32) -> u8 {
    let x = x.min(448.0);
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    let (mut lo, mut hi) = (0usize, 127usize);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if ue4m3_to_f32(mid as u8) < x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let i = lo.clamp(1, 126);
    let d_lo = x - ue4m3_to_f32((i - 1) as u8);
    let d_hi = ue4m3_to_f32(i as u8) - x;
    if d_lo > d_hi || (d_lo == d_hi && i % 2 == 0) {
        i as u8
    } else {
        (i - 1) as u8
    }
}

fn e2m1_round(x: f32) -> u8 {
    let a = x.abs();
    let mut c = 0u8;
    if a > 0.25 {
        c += 1;
    }
    if a >= 0.75 {
        c += 1;
    }
    if a > 1.25 {
        c += 1;
    }
    if a >= 1.75 {
        c += 1;
    }
    if a > 2.5 {
        c += 1;
    }
    if a >= 3.5 {
        c += 1;
    }
    if a > 5.0 {
        c += 1;
    }
    if x < 0.0 && c > 0 {
        c |= 8;
    }
    c
}

const E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

const CANDIDATE_OFFSETS: [i32; 25] = [
    0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];

fn encode_nvfp4_block(vals: &[f32], gs: f32, out: &mut [u8]) {
    let six_gs = 6.0 * gs;
    for s in 0..4usize {
        let v = &vals[16 * s..16 * s + 16];
        let abmax = v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let c0 = ue4m3_round(abmax / six_gs) as i32;
        let mut best_err = f32::INFINITY;
        let mut best_code = c0 as u8;
        for &d in CANDIDATE_OFFSETS.iter() {
            let c = (c0 + d).clamp(0, 126) as u8;
            let sd = ue4m3_to_f32(c) * gs;
            let inv = if sd > 0.0 { 1.0 / sd } else { 0.0 };
            let mut err = 0.0f32;
            for &x in v {
                let q = e2m1_round(x * inv);
                let rec = E2M1_MAG[(q & 7) as usize] * sd;
                let e = if q & 8 != 0 { -rec - x } else { rec - x };
                err += e * e;
                if err >= best_err {
                    break;
                }
            }
            if err < best_err {
                best_err = err;
                best_code = c;
            }
        }
        out[s] = best_code;
        let sd = ue4m3_to_f32(best_code) * gs;
        let inv = if sd > 0.0 { 1.0 / sd } else { 0.0 };
        let mut q = [0u8; 16];
        for (dst, &x) in q.iter_mut().zip(v.iter()) {
            *dst = e2m1_round(x * inv);
        }
        for j in 0..8usize {
            out[4 + 8 * s + j] = (q[j] & 0x0f) | ((q[j + 8] & 0x0f) << 4);
        }
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    let m = (mant + 0x0000_1000) >> 13;
    if m >= 0x0400 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | (m as u16)
}

// Deterministic hash-derived dense weight value in [-WEIGHT_AMAX, +WEIGHT_AMAX].
const WEIGHT_AMAX: f32 = 0.05;

fn weight_val(row: usize, col: usize, seed: u64) -> f32 {
    let mut x = (row as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((col as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ seed;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let u = ((x >> 11) as f64 / ((1u64 << 53) as f64)) as f32; // [0,1)
    (u - 0.5) * 2.0 * WEIGHT_AMAX
}

/// Build Qwen4 Q8_0 SoA `[qs_all | ds_all]` directly from the deterministic weights.
fn build_q8_0_soa(out_dim: usize, in_dim: usize, seed: u64) -> Vec<u8> {
    let nb = in_dim / 32;
    let qs_total = out_dim * in_dim;
    let mut soa = vec![0u8; qs_total + out_dim * nb * 2];
    let (qs_all, ds_all) = soa.split_at_mut(qs_total);
    let mut vals = [0.0f32; 32];
    for r in 0..out_dim {
        for b in 0..nb {
            let mut amax = 0.0f32;
            for (j, v) in vals.iter_mut().enumerate() {
                let x = weight_val(r, b * 32 + j, seed);
                *v = x;
                amax = amax.max(x.abs());
            }
            let d = amax / 127.0;
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let bi = r * nb + b;
            let d16 = f32_to_f16_bits(d).to_le_bytes();
            ds_all[bi * 2] = d16[0];
            ds_all[bi * 2 + 1] = d16[1];
            let qout = &mut qs_all[bi * 32..(bi + 1) * 32];
            for j in 0..32 {
                qout[j] = (vals[j] * inv_d).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
    }
    soa
}

/// Build the 36-byte NVFP4 block matrix `[out_dim][in_dim/64][36]` for the same
/// deterministic weights, using the exact proven encoder (25-offset search).
fn build_nvfp4(out_dim: usize, in_dim: usize, seed: u64) -> (Vec<u8>, f32) {
    let nb = in_dim / NVFP4_ELEMS;
    let gs = WEIGHT_AMAX / (6.0 * 448.0);
    let mut packed = vec![0u8; out_dim * nb * NVFP4_BYTES];
    let mut vals = [0.0f32; NVFP4_ELEMS];
    for r in 0..out_dim {
        for b in 0..nb {
            for (j, v) in vals.iter_mut().enumerate() {
                *v = weight_val(r, b * 64 + j, seed);
            }
            let off = (r * nb + b) * NVFP4_BYTES;
            encode_nvfp4_block(&vals, gs, &mut packed[off..off + NVFP4_BYTES]);
        }
    }
    (packed, gs)
}

fn nvfp4_scratch_bytes(rows: usize, in_dim: usize) -> usize {
    let align = |v: usize| (v + 255) & !255usize;
    if rows <= 16 {
        align(rows * (in_dim / 32) * 36)
    } else {
        let scales = align(rows * 4);
        align(scales + rows * (in_dim / 64) * 36)
    }
}

fn bytes_as_f32_mut(s: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len() * 4) }
}

fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

fn next_u64(st: &mut u64) -> u64 {
    *st = st
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *st
}

fn gen_activations(len: usize, st: &mut u64) -> Vec<f32> {
    let mut x = Vec::with_capacity(len);
    for _ in 0..len {
        let u = ((next_u64(st) >> 11) as f64 / ((1u64 << 53) as f64)) as f32;
        x.push((u - 0.5) * 2.0);
    }
    x
}

struct ParityStats {
    cos: f64,
    max_abs_err: f32,
    mean_rel: f64,
    max_rel: f64,
    nonfinite: usize,
}

fn parity_stats(reference: &[f32], got: &[f32]) -> ParityStats {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs_err = 0.0f32;
    let mut max_abs_ref = 0.0f32;
    let mut abs_sum = 0.0f64;
    let mut abs_ref_sum = 0.0f64;
    let mut nonfinite = 0usize;
    for (&a, &b) in reference.iter().zip(got.iter()) {
        if !a.is_finite() || !b.is_finite() {
            nonfinite += 1;
            continue;
        }
        let e = (a - b).abs();
        dot += a as f64 * b as f64;
        na += a as f64 * a as f64;
        nb += b as f64 * b as f64;
        max_abs_err = max_abs_err.max(e);
        max_abs_ref = max_abs_ref.max(a.abs());
        abs_sum += e as f64;
        abs_ref_sum += a.abs() as f64;
    }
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
    let max_rel = if max_abs_ref > 0.0 {
        max_abs_err / max_abs_ref
    } else {
        0.0
    };
    ParityStats {
        cos,
        max_abs_err,
        mean_rel,
        max_rel: max_rel as f64,
        nonfinite,
    }
}

#[test]
#[ignore = "requires Blackwell SM 12.0a GPU (OMMA.SF.16864 mxf4nvf4)"]
fn wide_verify_qwen4_nvfp4_dense_parity_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        eprintln!("No CUDA device; skipping.");
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    // (label, out_dim, in_dim, rows list)
    let shapes: [(&str, usize, usize, &[usize]); 3] = [
        ("lm_head", 248320, 2048, &[1, 16, 24, 32, 64]),
        ("attn_out", 2048, 4096, &[1, 16, 24, 32, 64, 2048]),
        ("qkv", 8192, 2048, &[1, 16, 24, 32, 64, 2048]),
    ];

    let ev0 = CudaEvent::new().unwrap();
    let ev1 = CudaEvent::new().unwrap();
    let mut rng: u64 = 0x51f1_7e2d_9c3b_a406;

    for (label, out_dim, in_dim, rows_list) in shapes {
        eprintln!(
            "\n=== {label} ({out_dim} x {in_dim}): Q8_0 SoA {} MB vs NVFP4 {} MB ===",
            (out_dim * (in_dim / 32) * 34) / (1024 * 1024),
            (out_dim * (in_dim / 64) * 36) / (1024 * 1024),
        );
        let seed = (out_dim as u64) << 20 | in_dim as u64;

        // Build deterministic weights (same values feed both formats).
        let q8_host = build_q8_0_soa(out_dim, in_dim, seed);
        let (nv_host, nv_gs) = build_nvfp4(out_dim, in_dim, seed);
        let q8_bytes = q8_host.len();
        let nv_bytes = nv_host.len();

        let mut d_wq8 = DeviceBuf::alloc(q8_bytes).unwrap();
        let mut d_wnv = DeviceBuf::alloc(nv_bytes).unwrap();
        d_wq8.copy_from_host_async(&q8_host, &stream).unwrap();
        d_wnv.copy_from_host_async(&nv_host, &stream).unwrap();
        stream.sync().unwrap();
        drop(q8_host);
        drop(nv_host);

        let max_rows = *rows_list.iter().max().unwrap();
        let max_out = max_rows * out_dim;
        let mut d_out_ref = DeviceBuf::alloc(max_out * 4).unwrap();
        let mut d_out_nv = DeviceBuf::alloc(max_out * 4).unwrap();
        let mut d_x = DeviceBuf::alloc(max_rows * in_dim * 4).unwrap();
        // Reference activation pre-quantized Q8_1 (48 B per 32 values).
        let mut d_xq8 = DeviceBuf::alloc(max_rows * (in_dim / 32) * 48).unwrap();
        let max_scratch = rows_list
            .iter()
            .map(|&r| nvfp4_scratch_bytes(r, in_dim))
            .max()
            .unwrap();
        let mut d_scratch = DeviceBuf::alloc(max_scratch).unwrap();

        for &rows in rows_list {
            let x_host = gen_activations(rows * in_dim, &mut rng);
            d_x.copy_from_host_async(f32_as_bytes(&x_host), &stream)
                .unwrap();
            stream.sync().unwrap();

            // ---- Reference: production Q8_0 SoA preq GEMM ----
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_x.as_ptr() as *const f32,
                    d_xq8.as_mut_ptr(),
                    rows as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_wq8.as_ptr(),
                    d_xq8.as_ptr(),
                    d_out_ref.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();

            // ---- New NVFP4 dense GEMM (rows<=16 dp4a decode; >=17 OMMA.SF.16864) ----
            let want_scratch = unsafe {
                barbatos_qwen4_nvfp4_dense_scratch_bytes(rows as i32, in_dim as i32)
            };
            assert!(
                max_scratch >= want_scratch,
                "{label} rows={rows}: test scratch {max_scratch} < kernel {want_scratch}"
            );
            check(unsafe {
                barbatos_qwen4_nvfp4_dense_gemm_f32(
                    d_wnv.as_ptr(),
                    nv_gs,
                    d_x.as_ptr() as *const f32,
                    d_out_nv.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    d_scratch.as_mut_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();
            stream.sync().unwrap();

            let n = rows * out_dim;
            let mut ref_h = vec![0.0f32; n];
            let mut nv_h = vec![0.0f32; n];
            d_out_ref
                .copy_to_host_async(bytes_as_f32_mut(&mut ref_h), &stream)
                .unwrap();
            d_out_nv
                .copy_to_host_async(bytes_as_f32_mut(&mut nv_h), &stream)
                .unwrap();
            stream.sync().unwrap();

            let st = parity_stats(&ref_h, &nv_h);
            assert_eq!(
                st.nonfinite, 0,
                "{label} rows={rows}: {}/{} non-finite outputs",
                st.nonfinite, n
            );
            assert!(
                st.cos >= 0.98,
                "{label} rows={rows}: cosine {} < 0.98",
                st.cos
            );
            assert!(
                st.mean_rel < 0.05,
                "{label} rows={rows}: mean_rel {} >= 0.05",
                st.mean_rel
            );

            // ---- Benchmark: warmup, then timed loops ----
            let iters = if rows >= 512 { 5 } else { 20 };
            for _ in 0..3 {
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        d_x.as_ptr() as *const f32,
                        d_xq8.as_mut_ptr(),
                        rows as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_wq8.as_ptr(),
                        d_xq8.as_ptr(),
                        d_out_ref.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    barbatos_qwen4_nvfp4_dense_gemm_f32(
                        d_wnv.as_ptr(),
                        nv_gs,
                        d_x.as_ptr() as *const f32,
                        d_out_nv.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        in_dim as i32,
                        d_scratch.as_mut_ptr(),
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();

            ev0.record(&stream).unwrap();
            for _ in 0..iters {
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        d_x.as_ptr() as *const f32,
                        d_xq8.as_mut_ptr(),
                        rows as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_wq8.as_ptr(),
                        d_xq8.as_ptr(),
                        d_out_ref.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            ev1.record(&stream).unwrap();
            stream.sync().unwrap();
            let q8_ms = ev0.elapsed_ms(&ev1).unwrap() as f64 / iters as f64;

            ev0.record(&stream).unwrap();
            for _ in 0..iters {
                check(unsafe {
                    barbatos_qwen4_nvfp4_dense_gemm_f32(
                        d_wnv.as_ptr(),
                        nv_gs,
                        d_x.as_ptr() as *const f32,
                        d_out_nv.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        in_dim as i32,
                        d_scratch.as_mut_ptr(),
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            ev1.record(&stream).unwrap();
            stream.sync().unwrap();
            let nv_ms = ev0.elapsed_ms(&ev1).unwrap() as f64 / iters as f64;

            let flops = 2.0 * rows as f64 * out_dim as f64 * in_dim as f64;
            let q8_tflops = flops / (q8_ms * 1e-3) / 1e12;
            let nv_tflops = flops / (nv_ms * 1e-3) / 1e12;
            let q8_gbs = q8_bytes as f64 / (q8_ms * 1e-3) / 1e9;
            let nv_gbs = nv_bytes as f64 / (nv_ms * 1e-3) / 1e9;
            let speedup = q8_ms / nv_ms;
            eprintln!(
                "BENCH {label:9} rows={rows:4}: cos={:.6} max_abs_err={:.5} mean_rel={:.5} max_rel={:.4} | \
Q8_0 {q8_ms:7.3} ms ({q8_gbs:7.1} GB/s, {q8_tflops:6.1} TFLOPs) | \
NVFP4 {nv_ms:7.3} ms ({nv_gbs:7.1} GB/s, {nv_tflops:6.1} TFLOPs) | speedup={speedup:.3}x",
                st.cos, st.max_abs_err, st.mean_rel, st.max_rel
            );
        }
    }
}
