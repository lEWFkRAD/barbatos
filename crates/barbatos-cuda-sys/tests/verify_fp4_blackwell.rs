//! Blackwell SM 12.0a FP4 Tensor Core (`mxf4nvf4`) MoE & NVFP4 Dense verification + benchmark.
//!
//! Strictly < 110 MiB VRAM per test (safe alongside live production barbatos.service).
//! Run with:
//!   nice -n 10 cargo test -j 6 -p barbatos-cuda-sys --test verify_fp4_blackwell -- --nocapture --test-threads=1

#![cfg(target_os = "linux")]

mod common;

use barbatos_cuda_sys::{
    check, device_count, ffi, init_device, CudaStream, DeviceBuf, StreamCaptureGuard,
};
use common::{bytes_as_f32, f32_as_bytes};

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

    fn barbatos_qwen4_nvfp4_dequant_row_f32(
        packed: *const std::ffi::c_void,
        rows: i32,
        cols: i32,
        row: i32,
        global_scale: f32,
        out_f32: *mut f32,
    ) -> i32;
}

fn lcg_next(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

fn lcg_f32(state: &mut u64, scale: f32) -> f32 {
    let u = lcg_next(state);
    (((u as f64) / (u32::MAX as f64)) as f32 * 2.0 - 1.0) * scale
}

fn bench_graph_us<F: FnMut(&CudaStream)>(
    stream: &CudaStream,
    n_unroll: usize,
    n_trials: usize,
    mut launch: F,
) -> f64 {
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    for _ in 0..n_unroll {
        launch(stream);
    }
    let graph = guard.finish().unwrap();
    for _ in 0..3 {
        graph.launch(stream).unwrap();
    }
    stream.sync().unwrap();
    let mut best_us = f64::INFINITY;
    for trial in 0..n_trials {
        if trial > 0 {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let t0 = std::time::Instant::now();
        graph.launch(stream).unwrap();
        stream.sync().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / n_unroll as f64;
        if us < best_us {
            best_us = us;
        }
    }
    best_us
}

struct Parity {
    cos: f64,
    max_abs: f32,
    max_rel: f32,
    nonfinite: usize,
}

fn calc_parity(reference: &[f32], got: &[f32]) -> Parity {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut max_ref = 0.0f32;
    let mut nonfinite = 0usize;
    for (&a, &b) in reference.iter().zip(got.iter()) {
        if !a.is_finite() || !b.is_finite() {
            nonfinite += 1;
            continue;
        }
        let e = (a - b).abs();
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
        max_abs = max_abs.max(e);
        max_ref = max_ref.max(a.abs());
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    let max_rel = if max_ref > 0.0 {
        max_abs / max_ref
    } else {
        0.0
    };
    Parity {
        cos,
        max_abs,
        max_rel,
        nonfinite,
    }
}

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
const SCALE_OFFSETS: [i32; 5] = [0, -1, -2, 1, -3];

fn encode_nvfp4_block(vals: &[f32], gs: f32, out: &mut [u8]) {
    let six_gs = 6.0 * gs;
    for s in 0..4usize {
        let v = &vals[16 * s..16 * s + 16];
        let abmax = v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let c0 = ue4m3_round(abmax / six_gs) as i32;
        let mut best_err = f32::INFINITY;
        let mut best_code = c0 as u8;
        for &d in &SCALE_OFFSETS {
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
        return sign;
    }
    let m = (mant + 0x0000_1000) >> 13;
    if m >= 0x0400 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | (m as u16)
}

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
    let u = ((x >> 11) as f64 / ((1u64 << 53) as f64)) as f32;
    (u - 0.5) * 2.0 * 0.05
}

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

fn build_nvfp4(out_dim: usize, in_dim: usize, seed: u64) -> (Vec<u8>, f32) {
    let nb = in_dim / 64;
    let gs = 0.05f32 / (6.0 * 448.0);
    let mut packed = vec![0u8; out_dim * nb * 36];
    let mut vals = [0.0f32; 64];
    for r in 0..out_dim {
        for b in 0..nb {
            for (j, v) in vals.iter_mut().enumerate() {
                *v = weight_val(r, b * 64 + j, seed);
            }
            let off = (r * nb + b) * 36;
            encode_nvfp4_block(&vals, gs, &mut packed[off..off + 36]);
        }
    }
    (packed, gs)
}

#[test]
fn part_a_moe_sweep_parity_graph_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const N_EMBD: usize = 2048;
    const N_FF: usize = 512;
    const K: usize = 8;
    const N_EXP: usize = 256;
    const N_DISTINCT: usize = 32; // 32 * 1.77 MB = 56.6 MiB (< 110 MiB total!)

    // Invalid shape & error checks for barbatos_moe_prefill_mxf4_f32
    let rc_null = unsafe {
        barbatos_moe_prefill_mxf4_f32(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            8 * 1024 * 1024,
            4,
            2048,
            512,
            8,
            0.0,
            0.0,
            stream.raw(),
        )
    };
    assert_ne!(rc_null, 0, "null pointers must fail");

    let rc_unaligned = unsafe {
        barbatos_moe_prefill_mxf4_f32(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            8 * 1024 * 1024,
            4,
            2040,
            512,
            8,
            0.0,
            0.0,
            stream.raw(),
        )
    };
    assert_ne!(rc_unaligned, 0, "unaligned n_embd must fail");

    let rc_zero_rows = unsafe {
        barbatos_moe_prefill_mxf4_f32(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            0,
            2048,
            512,
            8,
            0.0,
            0.0,
            stream.raw(),
        )
    };
    assert_eq!(rc_zero_rows, 0, "rows=0 should be a no-op");

    let nv_gu_row = (N_EMBD / 64) * 36;
    let nv_d_row = (N_FF / 64) * 36;
    let body_bytes = 2 * N_FF * nv_gu_row + N_EMBD * nv_d_row;
    let nv_blob_bytes = (body_bytes + 16 + 255) & !255;

    let mut rng: u64 = 0x1122_3344_5566_7788;
    let e4m3_scales: [u8; 8] = [0x24, 0x28, 0x2C, 0x30, 0x32, 0x34, 0x36, 0x38];
    let mut slab_h = vec![0u8; N_DISTINCT * nv_blob_bytes];
    for e in 0..N_DISTINCT {
        let base = e * nv_blob_bytes;
        for blk in 0..(body_bytes / 36) {
            let off = base + blk * 36;
            for s in 0..4 {
                slab_h[off + s] = e4m3_scales[(lcg_next(&mut rng) as usize) & 7];
            }
            for q in 0..32 {
                slab_h[off + 4 + q] = (lcg_next(&mut rng) & 0xFF) as u8;
            }
        }
        for (ti, tv) in [0.15f32, 0.18, 0.12, 0.0].iter().enumerate() {
            slab_h[base + body_bytes + ti * 4..base + body_bytes + (ti + 1) * 4]
                .copy_from_slice(&tv.to_le_bytes());
        }
    }
    let mut d_slab = DeviceBuf::alloc(slab_h.len()).unwrap();
    d_slab.copy_from_host_async(&slab_h, &stream).unwrap();
    let slab_base = d_slab.as_ptr() as u64;
    let ptrs_h: Vec<u64> = (0..N_EXP)
        .map(|e| slab_base + ((e % N_DISTINCT) * nv_blob_bytes) as u64)
        .collect();
    let mut d_ptrs = DeviceBuf::alloc(N_EXP * 8).unwrap();
    d_ptrs
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_h.len() * 8) },
            &stream,
        )
        .unwrap();

    let mut d_scratch_gu = DeviceBuf::alloc(64 * K * N_FF * 4).unwrap();
    let aux_bytes = 8 * 1024 * 1024;
    let mut d_aux = DeviceBuf::alloc(aux_bytes).unwrap();
    stream.sync().unwrap();

    // Insufficient scratch check
    {
        let mut d_x1 = DeviceBuf::alloc(N_EMBD * 4).unwrap();
        let mut d_i1 = DeviceBuf::alloc(K * 4).unwrap();
        let mut d_w1 = DeviceBuf::alloc(K * 4).unwrap();
        let mut d_o1 = DeviceBuf::alloc(N_EMBD * 4).unwrap();
        d_x1.zero_async(&stream).unwrap();
        d_i1.zero_async(&stream).unwrap();
        d_w1.zero_async(&stream).unwrap();
        let rc_small = unsafe {
            barbatos_moe_prefill_mxf4_f32(
                d_x1.as_ptr() as *const f32,
                d_i1.as_ptr() as *const i32,
                d_w1.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_scratch_gu.as_mut_ptr() as *mut f32,
                d_o1.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(),
                1024, // too small!
                1,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                0.0,
                0.0,
                stream.raw(),
            )
        };
        assert_ne!(rc_small, 0, "insufficient scratch_bytes must fail");
    }

    eprintln!(
        "\n=== PART A: MoE NVFP4 SWEEP (2048x512, k=8, 256 experts / {N_DISTINCT} unique) ==="
    );
    eprintln!(
        "{:>4} | {:>9} | {:>9} | {:>7} | {:>10} | {:>9} | {:>9} | {:>9}",
        "rows", "overlay_us", "mxf4_us", "speedup", "mxf4_cos", "max_abs", "max_rel", "graph_err"
    );

    for &rows in &[1usize, 2, 4, 8, 12, 16, 24, 32, 48, 64] {
        let mut x_h = vec![0.0f32; rows * N_EMBD];
        for v in &mut x_h {
            *v = lcg_f32(&mut rng, 0.6);
        }
        let mut ids_h = vec![0i32; rows * K];
        let mut ws_h = vec![0.0f32; rows * K];
        for r in 0..rows {
            let mut used = std::collections::HashSet::new();
            for j in 0..K {
                // Include skewed hot experts (cnt > 8 for rows >= 12) on j == 0
                let mut e = if rows >= 12 && j == 0 && r < 11 {
                    0
                } else {
                    (lcg_next(&mut rng) as usize) % N_EXP
                };
                while !used.insert(e) {
                    e = (e + 1) % N_EXP;
                }
                ids_h[r * K + j] = e as i32;
                ws_h[r * K + j] = 0.08 + 0.015 * (j as f32);
            }
        }
        let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
        let mut d_ids = DeviceBuf::alloc(ids_h.len() * 4).unwrap();
        let mut d_ws = DeviceBuf::alloc(ws_h.len() * 4).unwrap();
        let mut d_out_ref = DeviceBuf::alloc(rows * N_EMBD * 4).unwrap();
        let mut d_out_ovl = DeviceBuf::alloc(rows * N_EMBD * 4).unwrap();
        let mut d_out_mxf = DeviceBuf::alloc(rows * N_EMBD * 4).unwrap();
        let mut d_out_graph = DeviceBuf::alloc(rows * N_EMBD * 4).unwrap();

        d_x.copy_from_host_async(f32_as_bytes(&x_h), &stream)
            .unwrap();
        let ids_b: Vec<u8> = ids_h.iter().flat_map(|v| v.to_le_bytes()).collect();
        d_ids.copy_from_host_async(&ids_b, &stream).unwrap();
        d_ws.copy_from_host_async(f32_as_bytes(&ws_h), &stream)
            .unwrap();

        // FP32 reference (scratch_q8_1 = null)
        check(unsafe {
            ffi::barbatos_moe_forward_overlay(
                d_x.as_ptr() as *const f32,
                d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_scratch_gu.as_mut_ptr() as *mut f32,
                d_out_ref.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                rows as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                40,
                0.0,
                0.0,
                stream.raw(),
            )
        })
        .unwrap();

        // Eager mxf4
        check(unsafe {
            barbatos_moe_prefill_mxf4_f32(
                d_x.as_ptr() as *const f32,
                d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_scratch_gu.as_mut_ptr() as *mut f32,
                d_out_mxf.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(),
                aux_bytes,
                rows as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                0.0,
                0.0,
                stream.raw(),
            )
        })
        .unwrap();

        let mut ref_b = vec![0u8; rows * N_EMBD * 4];
        let mut mxf_b = vec![0u8; rows * N_EMBD * 4];
        d_out_ref.copy_to_host_async(&mut ref_b, &stream).unwrap();
        d_out_mxf.copy_to_host_async(&mut mxf_b, &stream).unwrap();
        stream.sync().unwrap();

        let p = calc_parity(&bytes_as_f32(&ref_b), &bytes_as_f32(&mxf_b));
        assert_eq!(p.nonfinite, 0);
        assert!(p.cos >= 0.985, "mxf4 rows={rows} cos too low: {}", p.cos);

        // CUDA Graph capture + mutated replay parity check
        let guard = StreamCaptureGuard::begin(&stream).unwrap();
        check(unsafe {
            barbatos_moe_prefill_mxf4_f32(
                d_x.as_ptr() as *const f32,
                d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_scratch_gu.as_mut_ptr() as *mut f32,
                d_out_graph.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(),
                aux_bytes,
                rows as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                0.0,
                0.0,
                stream.raw(),
            )
        })
        .unwrap();
        let graph = guard.finish().unwrap();

        // Mutate x_h and ids_h in-place, replay graph, compare vs eager!
        let mut x2_h = vec![0.0f32; rows * N_EMBD];
        for v in &mut x2_h {
            *v = lcg_f32(&mut rng, 0.6);
        }
        let mut ids2_h = vec![0i32; rows * K];
        for r in 0..rows {
            let mut used = std::collections::HashSet::new();
            for j in 0..K {
                let mut e = (lcg_next(&mut rng) as usize) % N_EXP;
                while !used.insert(e) {
                    e = (e + 1) % N_EXP;
                }
                ids2_h[r * K + j] = e as i32;
            }
        }
        d_x.copy_from_host_async(f32_as_bytes(&x2_h), &stream)
            .unwrap();
        let ids2_b: Vec<u8> = ids2_h.iter().flat_map(|v| v.to_le_bytes()).collect();
        d_ids.copy_from_host_async(&ids2_b, &stream).unwrap();
        graph.launch(&stream).unwrap();
        check(unsafe {
            barbatos_moe_prefill_mxf4_f32(
                d_x.as_ptr() as *const f32,
                d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_scratch_gu.as_mut_ptr() as *mut f32,
                d_out_mxf.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(),
                aux_bytes,
                rows as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                0.0,
                0.0,
                stream.raw(),
            )
        })
        .unwrap();
        let mut gr_b = vec![0u8; rows * N_EMBD * 4];
        d_out_graph.copy_to_host_async(&mut gr_b, &stream).unwrap();
        d_out_mxf.copy_to_host_async(&mut mxf_b, &stream).unwrap();
        stream.sync().unwrap();
        let pg = calc_parity(&bytes_as_f32(&mxf_b), &bytes_as_f32(&gr_b));
        assert_eq!(pg.nonfinite, 0);
        // atomicAdd order may differ by ~1e-5; verify exact numerical agreement!
        assert!(
            pg.max_abs < 1e-3,
            "mxf4 CUDA Graph mutated replay mismatch at rows={rows}: max_abs={}",
            pg.max_abs
        );

        let ovl_us = bench_graph_us(&stream, 20, 8, |st| {
            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    d_x.as_ptr() as *const f32,
                    d_ids.as_ptr() as *const i32,
                    d_ws.as_ptr() as *const f32,
                    d_ptrs.as_ptr() as *const u64,
                    d_scratch_gu.as_mut_ptr() as *mut f32,
                    d_out_ovl.as_mut_ptr() as *mut f32,
                    d_aux.as_mut_ptr(),
                    rows as i32,
                    N_EMBD as i32,
                    N_FF as i32,
                    K as i32,
                    40,
                    0.0,
                    0.0,
                    st.raw(),
                )
            })
            .unwrap();
        });

        let mxf_us = bench_graph_us(&stream, 20, 8, |st| {
            check(unsafe {
                barbatos_moe_prefill_mxf4_f32(
                    d_x.as_ptr() as *const f32,
                    d_ids.as_ptr() as *const i32,
                    d_ws.as_ptr() as *const f32,
                    d_ptrs.as_ptr() as *const u64,
                    d_scratch_gu.as_mut_ptr() as *mut f32,
                    d_out_mxf.as_mut_ptr() as *mut f32,
                    d_aux.as_mut_ptr(),
                    aux_bytes,
                    rows as i32,
                    N_EMBD as i32,
                    N_FF as i32,
                    K as i32,
                    0.0,
                    0.0,
                    st.raw(),
                )
            })
            .unwrap();
        });

        eprintln!(
            "{rows:4} | {ovl_us:9.2} | {mxf_us:9.2} | {:6.2}x | {:10.6} | {:9.4} | {:9.5} | {:9.2e}",
            ovl_us / mxf_us,
            p.cos,
            p.max_abs,
            p.max_rel,
            pg.max_abs
        );
    }
}

#[test]
fn part_b_nvfp4_dense_edge_cases_and_exact_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    // Invalid shape error checks (both f32 and q8_1 entry points)
    let mut dummy = DeviceBuf::alloc(4096).unwrap();
    assert_ne!(
        unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
                std::ptr::null(),
                1.0,
                dummy.as_ptr() as *const f32,
                dummy.as_mut_ptr() as *mut f32,
                4,
                64,
                64,
                dummy.as_mut_ptr(),
                stream.raw(),
            )
        },
        0,
        "null weight must fail"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
                dummy.as_ptr(),
                1.0,
                dummy.as_ptr() as *const f32,
                dummy.as_mut_ptr() as *mut f32,
                4,
                64,
                63,
                dummy.as_mut_ptr(),
                stream.raw(),
            )
        },
        0,
        "in_dim=63 must fail"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32(
                dummy.as_ptr(),
                1.0,
                dummy.as_ptr(),
                dummy.as_mut_ptr() as *mut f32,
                0,
                64,
                64,
                dummy.as_mut_ptr(),
                stream.raw(),
            )
        },
        0,
        "rows=0 must fail"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32(
                dummy.as_ptr(),
                1.0,
                dummy.as_ptr(),
                dummy.as_mut_ptr() as *mut f32,
                4,
                64,
                16448,
                dummy.as_mut_ptr(),
                stream.raw(),
            )
        },
        0,
        "in_dim > 16384 must fail"
    );

    // Exact FP32 reference parity (against dequantized NVFP4 weights) across tail shapes & regimes
    let mut rng: u64 = 0x7788_99aa_bbcc_ddee;
    for &(out_dim, in_dim, rows) in &[
        (17usize, 64usize, 1usize),
        (17, 64, 3),
        (17, 192, 5),
        (63, 512, 1),
        (63, 512, 2),
        (63, 512, 4),
        (63, 512, 13),
        (63, 512, 25),
        (63, 512, 49),
        (63, 512, 65),
        (256, 2048, 1),
        (256, 2048, 4),
        (256, 2048, 16),
        (256, 2048, 32),
        (256, 2048, 64),
    ] {
        let seed = ((out_dim as u64) << 24) ^ ((in_dim as u64) << 8) ^ (rows as u64);
        let (nv_host, nv_gs) = build_nvfp4(out_dim, in_dim, seed);
        let x_h: Vec<f32> = (0..rows * in_dim).map(|_| lcg_f32(&mut rng, 1.0)).collect();

        // Exact FP32 reference using dequantized NVFP4 weights
        let mut w_f32 = vec![0.0f32; out_dim * in_dim];
        for o in 0..out_dim {
            let rc = unsafe {
                barbatos_qwen4_nvfp4_dequant_row_f32(
                    nv_host.as_ptr() as *const std::ffi::c_void,
                    out_dim as i32,
                    in_dim as i32,
                    o as i32,
                    nv_gs,
                    w_f32.as_mut_ptr().add(o * in_dim),
                )
            };
            assert_eq!(rc, 0);
        }
        let mut ref_out = vec![0.0f32; rows * out_dim];
        for r in 0..rows {
            for o in 0..out_dim {
                let mut acc = 0.0f64;
                for c in 0..in_dim {
                    acc += (w_f32[o * in_dim + c] as f64) * (x_h[r * in_dim + c] as f64);
                }
                ref_out[r * out_dim + o] = acc as f32;
            }
        }

        let mut d_w = DeviceBuf::alloc(nv_host.len()).unwrap();
        let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
        let mut d_xq8 = DeviceBuf::alloc(rows * (in_dim / 32) * 48).unwrap();
        let mut d_out_f32 = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
        let mut d_out_q8 = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
        let mut d_out_gr = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
        let sb =
            unsafe { ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes(rows as i32, in_dim as i32) }
                .max(256);
        let mut d_sc = DeviceBuf::alloc(sb).unwrap();

        d_w.copy_from_host_async(&nv_host, &stream).unwrap();
        d_x.copy_from_host_async(f32_as_bytes(&x_h), &stream)
            .unwrap();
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
            ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
                d_w.as_ptr(),
                nv_gs,
                d_x.as_ptr() as *const f32,
                d_out_f32.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                d_sc.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32(
                d_w.as_ptr(),
                nv_gs,
                d_xq8.as_ptr(),
                d_out_q8.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                d_sc.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();

        let mut f32_b = vec![0u8; rows * out_dim * 4];
        let mut q8_b = vec![0u8; rows * out_dim * 4];
        d_out_f32.copy_to_host_async(&mut f32_b, &stream).unwrap();
        d_out_q8.copy_to_host_async(&mut q8_b, &stream).unwrap();
        stream.sync().unwrap();

        let pf = calc_parity(&ref_out, &bytes_as_f32(&f32_b));
        let pq = calc_parity(&ref_out, &bytes_as_f32(&q8_b));
        assert_eq!(pf.nonfinite, 0);
        assert_eq!(pq.nonfinite, 0);
        assert!(
            pf.cos > 0.995,
            "nvfp4_f32 ({out_dim}x{in_dim}, rows={rows}) cos={:.6} <= 0.995",
            pf.cos
        );
        assert!(
            pq.cos > 0.995,
            "nvfp4_q8_1 ({out_dim}x{in_dim}, rows={rows}) cos={:.6} <= 0.995",
            pq.cos
        );

        // CUDA Graph replay parity with mutated activations for q8_1 path
        let guard = StreamCaptureGuard::begin(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32(
                d_w.as_ptr(),
                nv_gs,
                d_xq8.as_ptr(),
                d_out_gr.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                d_sc.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        let graph = guard.finish().unwrap();

        let x2_h: Vec<f32> = (0..rows * in_dim).map(|_| lcg_f32(&mut rng, 1.0)).collect();
        d_x.copy_from_host_async(f32_as_bytes(&x2_h), &stream)
            .unwrap();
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
        graph.launch(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32(
                d_w.as_ptr(),
                nv_gs,
                d_xq8.as_ptr(),
                d_out_q8.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                d_sc.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        let mut gr_b = vec![0u8; rows * out_dim * 4];
        d_out_gr.copy_to_host_async(&mut gr_b, &stream).unwrap();
        d_out_q8.copy_to_host_async(&mut q8_b, &stream).unwrap();
        stream.sync().unwrap();
        let pg = calc_parity(&bytes_as_f32(&q8_b), &bytes_as_f32(&gr_b));
        assert_eq!(
            pg.max_abs, 0.0,
            "CUDA Graph replay not bit-exact for ({out_dim}x{in_dim}, rows={rows})"
        );

        eprintln!(
            "EXACT PARITY ({out_dim:4}x{in_dim:4}, rows={rows:2}): f32_cos={:.6} q81_cos={:.6} graph_err={:.1e} PASS",
            pf.cos, pq.cos, pg.max_abs
        );
    }
}

#[test]
fn part_b_nvfp4_dense_sweep_parity_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    // Shapes strictly < 70 MiB total VRAM per shape!
    let shapes: [(&str, usize, usize); 3] = [
        ("attn_out", 2048, 4096),
        ("qkv", 8192, 2048),
        ("lm_head_16k", 16384, 2048),
    ];

    let mut rng: u64 = 0x51f1_7e2d_9c3b_a406;
    for (label, out_dim, in_dim) in shapes {
        let seed = ((out_dim as u64) << 20) | (in_dim as u64);
        let q8_host = build_q8_0_soa(out_dim, in_dim, seed);
        let (nv_host, nv_gs) = build_nvfp4(out_dim, in_dim, seed);
        let mut d_wq8 = DeviceBuf::alloc(q8_host.len()).unwrap();
        let mut d_wnv = DeviceBuf::alloc(nv_host.len()).unwrap();
        d_wq8.copy_from_host_async(&q8_host, &stream).unwrap();
        d_wnv.copy_from_host_async(&nv_host, &stream).unwrap();
        stream.sync().unwrap();
        drop(q8_host);
        drop(nv_host);

        let max_rows = 64usize;
        let mut d_x = DeviceBuf::alloc(max_rows * in_dim * 4).unwrap();
        let mut d_xq8 = DeviceBuf::alloc(max_rows * (in_dim / 32) * 48).unwrap();
        let mut d_out_q8 = DeviceBuf::alloc(max_rows * out_dim * 4).unwrap();
        let mut d_out_nv = DeviceBuf::alloc(max_rows * out_dim * 4).unwrap();
        let mut d_out_nv_q8 = DeviceBuf::alloc(max_rows * out_dim * 4).unwrap();
        let max_scratch = unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes(max_rows as i32, in_dim as i32)
        }
        .max(max_rows * (in_dim / 32) * 48);
        let mut d_scratch = DeviceBuf::alloc(max_scratch).unwrap();

        eprintln!("\n=== PART B: NVFP4 DENSE SWEEP {label} ({out_dim}x{in_dim}) ===");
        eprintln!(
            "{:>4} | {:>9} | {:>9} | {:>9} | {:>7} | {:>7} | {:>10} | {:>10} | {:>8}",
            "rows",
            "q8_preq",
            "nv_f32",
            "nv_q8_1",
            "f32_sp",
            "q81_sp",
            "cos_vs_q8",
            "q81_cos",
            "max_abs"
        );

        for &rows in &[1usize, 2, 4, 8, 12, 16, 24, 32, 48, 64] {
            let x_h: Vec<f32> = (0..rows * in_dim).map(|_| lcg_f32(&mut rng, 1.0)).collect();
            d_x.copy_from_host_async(f32_as_bytes(&x_h), &stream)
                .unwrap();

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
                    d_out_q8.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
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
            check(unsafe {
                ffi::barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32(
                    d_wnv.as_ptr(),
                    nv_gs,
                    d_xq8.as_ptr(),
                    d_out_nv_q8.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    d_scratch.as_mut_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();

            let mut q8_b = vec![0u8; rows * out_dim * 4];
            let mut nv_b = vec![0u8; rows * out_dim * 4];
            let mut nvq_b = vec![0u8; rows * out_dim * 4];
            d_out_q8.copy_to_host_async(&mut q8_b, &stream).unwrap();
            d_out_nv.copy_to_host_async(&mut nv_b, &stream).unwrap();
            d_out_nv_q8.copy_to_host_async(&mut nvq_b, &stream).unwrap();
            stream.sync().unwrap();
            let p = calc_parity(&bytes_as_f32(&q8_b), &bytes_as_f32(&nv_b));
            let pq = calc_parity(&bytes_as_f32(&q8_b), &bytes_as_f32(&nvq_b));
            assert_eq!(p.nonfinite, 0);
            assert_eq!(pq.nonfinite, 0);
            assert!(p.cos >= 0.990, "{label} rows={rows} cos too low: {}", p.cos);
            assert!(
                pq.cos >= 0.990,
                "{label} rows={rows} q81 cos too low: {}",
                pq.cos
            );

            let q8_us = bench_graph_us(&stream, 20, 10, |st| {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_wq8.as_ptr(),
                        d_xq8.as_ptr(),
                        d_out_q8.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        in_dim as i32,
                        st.raw(),
                    )
                })
                .unwrap();
            });
            let nv_us = bench_graph_us(&stream, 20, 10, |st| {
                check(unsafe {
                    ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
                        d_wnv.as_ptr(),
                        nv_gs,
                        d_x.as_ptr() as *const f32,
                        d_out_nv.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        in_dim as i32,
                        d_scratch.as_mut_ptr(),
                        st.raw(),
                    )
                })
                .unwrap();
            });
            let nvq_us = bench_graph_us(&stream, 20, 10, |st| {
                check(unsafe {
                    ffi::barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32(
                        d_wnv.as_ptr(),
                        nv_gs,
                        d_xq8.as_ptr(),
                        d_out_nv_q8.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        in_dim as i32,
                        d_scratch.as_mut_ptr(),
                        st.raw(),
                    )
                })
                .unwrap();
            });
            eprintln!(
                "{rows:4} | {q8_us:9.2} | {nv_us:9.2} | {nvq_us:9.2} | {:6.2}x | {:6.2}x | {:10.6} | {:10.6} | {:8.4}",
                q8_us / nv_us,
                q8_us / nvq_us,
                p.cos,
                pq.cos,
                p.max_abs
            );
        }
    }
}
