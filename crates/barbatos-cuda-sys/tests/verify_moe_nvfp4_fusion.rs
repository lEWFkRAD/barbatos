//! Blackwell SM 12.0a Wave 3 MoE + NVFP4 Dense + Penalty/Argmax Fusion Verification & Benchmarks.
//!
//! Strictly < 110 MiB VRAM per test (safe alongside live production barbatos.service).
//! Run with:
//!   LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64 nice -n 10 cargo test -j 6 -p barbatos-cuda-sys \
//!     --test verify_moe_nvfp4_fusion -- --test-threads=1 --nocapture

#![cfg(target_os = "linux")]

mod common;

use barbatos_cuda_sys::{
    check, device_count, ffi, init_device, CudaEvent, CudaStream, DeviceBuf, StreamCaptureGuard,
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
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SampleTopKpParamsGpu {
    inv_temp: f32,
    min_p: f32,
    top_p: f32,
    top_k: i32,
    seed: u64,
    per_row: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LogitPenaltyDescGpu {
    presence_penalty: f32,
    frequency_penalty: f32,
    repetition_penalty: f32,
    n_entries: i32,
    entry_offset: i32,
    has_bans: i32,
    _pad1: i32,
    _pad2: i32,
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

fn f32_to_bf16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    let round_bias = 0x7fffu32 + ((bits >> 16) & 1u32);
    ((bits.wrapping_add(round_bias)) >> 16) as u16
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

fn e2m1_to_f32(nib: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(nib & 7) as usize];
    if nib & 8 != 0 {
        -v
    } else {
        v
    }
}

fn pack_nvfp4_matrix(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, f32) {
    assert_eq!(cols % 64, 0);
    let nb = cols / 64;
    let amax = vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let gs = if amax > 0.0 {
        amax / (6.0 * 448.0)
    } else {
        1.0
    };
    let mut out = vec![0u8; rows * nb * 36];
    for r in 0..rows {
        for b in 0..nb {
            let src = &vals[r * cols + b * 64..r * cols + b * 64 + 64];
            let dst = &mut out[(r * nb + b) * 36..(r * nb + b + 1) * 36];
            for s in 0..4 {
                let sub = &src[s * 16..s * 16 + 16];
                let smax = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let code = ue4m3_round(smax / (6.0 * gs));
                dst[s] = code;
                let sd = ue4m3_to_f32(code) * gs;
                let inv = if sd > 0.0 { 1.0 / sd } else { 0.0 };
                let mut q = [0u8; 16];
                for i in 0..16 {
                    q[i] = e2m1_round(sub[i] * inv);
                }
                for j in 0..8 {
                    dst[4 + s * 8 + j] = (q[j] & 0x0f) | ((q[j + 8] & 0x0f) << 4);
                }
            }
        }
    }
    (out, gs)
}

fn dequant_nvfp4_matrix(packed: &[u8], gs: f32, rows: usize, cols: usize) -> Vec<f32> {
    let nb = cols / 64;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for b in 0..nb {
            let blk = &packed[(r * nb + b) * 36..(r * nb + b + 1) * 36];
            for s in 0..4 {
                let sc = ue4m3_to_f32(blk[s]) * gs;
                for j in 0..8 {
                    let byte = blk[4 + s * 8 + j];
                    out[r * cols + b * 64 + s * 16 + j] = e2m1_to_f32(byte & 0x0f) * sc;
                    out[r * cols + b * 64 + s * 16 + j + 8] = e2m1_to_f32(byte >> 4) * sc;
                }
            }
        }
    }
    out
}

/// Pack a synthetic NVFP4 expert blob `[gate(n_ff, n_embd) | up(n_ff, n_embd) | down(n_embd, n_ff) | tail(3 f32)]`.
fn build_synthetic_nvfp4_experts(
    n_unique: usize,
    n_embd: usize,
    n_ff: usize,
    rng: &mut u64,
) -> (Vec<u8>, usize) {
    let gu_row = (n_embd / 64) * 36;
    let d_row = (n_ff / 64) * 36;
    let body = 2 * n_ff * gu_row + n_embd * d_row;
    let blob_bytes = (body + 16 + 255) & !255;
    let mut slab = vec![0u8; n_unique * blob_bytes];
    for e in 0..n_unique {
        let base = e * blob_bytes;
        let wg_f32: Vec<f32> = (0..n_ff * n_embd).map(|_| lcg_f32(rng, 0.08)).collect();
        let wu_f32: Vec<f32> = (0..n_ff * n_embd).map(|_| lcg_f32(rng, 0.08)).collect();
        let wd_f32: Vec<f32> = (0..n_embd * n_ff).map(|_| lcg_f32(rng, 0.08)).collect();
        let (wg, gs_g) = pack_nvfp4_matrix(&wg_f32, n_ff, n_embd);
        let (wu, gs_u) = pack_nvfp4_matrix(&wu_f32, n_ff, n_embd);
        let (wd, gs_d) = pack_nvfp4_matrix(&wd_f32, n_embd, n_ff);
        let gu_bytes = n_ff * gu_row;
        slab[base..base + gu_bytes].copy_from_slice(&wg);
        slab[base + gu_bytes..base + 2 * gu_bytes].copy_from_slice(&wu);
        slab[base + 2 * gu_bytes..base + body].copy_from_slice(&wd);
        let tail = [gs_g, gs_u, gs_d, 0.0f32];
        slab[base + body..base + body + 16].copy_from_slice(f32_as_bytes(&tail));
    }
    (slab, blob_bytes)
}

/// GPU-event microsecond benchmark inside a CUDA Graph replay (jitter-free hardware timing!).
fn bench_graph_event_us<F: FnMut(&CudaStream)>(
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

    let ev0 = CudaEvent::new().unwrap();
    let ev1 = CudaEvent::new().unwrap();
    let mut best_us = f64::INFINITY;
    for trial in 0..n_trials {
        if trial > 0 {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        ev0.record(stream).unwrap();
        graph.launch(stream).unwrap();
        ev1.record(stream).unwrap();
        stream.sync().unwrap();
        let ms = ev0.elapsed_ms(&ev1).unwrap() as f64;
        let us = ms * 1000.0 / n_unroll as f64;
        if us < best_us {
            best_us = us;
        }
    }
    best_us
}

struct Parity {
    cos: f64,
    max_abs: f32,
    nonfinite: usize,
}

fn calc_parity(reference: &[f32], got: &[f32]) -> Parity {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut nonfinite = 0usize;
    for (&a, &b) in reference.iter().zip(got.iter()) {
        if !a.is_finite() || !b.is_finite() {
            nonfinite += 1;
            continue;
        }
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
        max_abs = max_abs.max((a - b).abs());
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    Parity {
        cos,
        max_abs,
        nonfinite,
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
}

// ============================================================================
// (a) Fused MoE Router + Top-8 Softmax + Grouped Prep (rows = 1, 4, 12, 32, 64)
// ============================================================================
#[test]
fn test_a_fused_moe_router_top8_prep_parity_graph_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        eprintln!("[skip] no CUDA GPU");
        return;
    }
    let _info = init_device(0).expect("init_device");
    let stream = CudaStream::new().expect("CudaStream");

    const H: usize = 2048;
    const I: usize = 512;
    const E: usize = 256;
    const K: usize = 8;
    const N_UNIQUE: usize = 16; // 16 * 2.35 MB = 37.6 MiB (< 110 MiB total!)

    // Invalid-shape error checks
    unsafe {
        assert_eq!(
            ffi::barbatos_moe_router_top8_prep_nvfp4_f32(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                H as i32,
                E as i32,
                K as i32,
                0,
                stream.raw(),
            ),
            0,
            "rows=0 must be no-op"
        );
        assert_ne!(
            ffi::barbatos_moe_router_top8_prep_nvfp4_f32(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                4,
                H as i32,
                E as i32,
                K as i32,
                0,
                stream.raw(),
            ),
            0,
            "null ptrs must fail"
        );
        assert_ne!(
            ffi::barbatos_moe_router_top8_prep_nvfp4_f32(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                65,
                H as i32,
                E as i32,
                K as i32,
                0,
                stream.raw(),
            ),
            0,
            "rows=65 must fail"
        );
        assert_ne!(
            ffi::barbatos_moe_router_top8_forward_overlay_f32(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                4,
                H as i32,
                I as i32,
                E as i32,
                K as i32,
                8, // non-NVFP4 quant_type
                0.0,
                0.0,
                stream.raw(),
            ),
            0,
            "non-NVFP4 quant_type must fail"
        );
    }

    let mut rng: u64 = 0x5151_2026_1234_9999;
    let w_router_h: Vec<u16> = (0..E * H)
        .map(|_| f32_to_bf16_rn(lcg_f32(&mut rng, 0.25)))
        .collect();
    let x_h: Vec<f32> = (0..64 * H).map(|_| lcg_f32(&mut rng, 0.8)).collect();
    let (slab_h, blob_bytes) = build_synthetic_nvfp4_experts(N_UNIQUE, H, I, &mut rng);

    let mut d_w_router = DeviceBuf::alloc(E * H * 2).unwrap();
    let mut d_x = DeviceBuf::alloc(64 * H * 4).unwrap();
    let mut d_slab = DeviceBuf::alloc(slab_h.len()).unwrap();
    let mut d_ptrs = DeviceBuf::alloc(E * 8).unwrap();
    let mut d_logits = DeviceBuf::alloc(64 * E * 4).unwrap();
    let mut d_ids_ref = DeviceBuf::alloc(64 * K * 4).unwrap();
    let mut d_wts_ref = DeviceBuf::alloc(64 * K * 4).unwrap();
    let mut d_ids_fus = DeviceBuf::alloc(64 * K * 4).unwrap();
    let mut d_wts_fus = DeviceBuf::alloc(64 * K * 4).unwrap();
    let mut d_gu = DeviceBuf::alloc(64 * K * I * 4).unwrap();
    let mut d_out_ref = DeviceBuf::alloc(64 * H * 4).unwrap();
    let mut d_out_fus = DeviceBuf::alloc(64 * H * 4).unwrap();
    let mut d_out_g1 = DeviceBuf::alloc(64 * H * 4).unwrap();
    let mut d_aux = DeviceBuf::alloc(8 * 1024 * 1024).unwrap();

    unsafe {
        d_w_router
            .copy_from_host_async(
                std::slice::from_raw_parts(w_router_h.as_ptr() as *const u8, E * H * 2),
                &stream,
            )
            .unwrap();
    }
    d_x.copy_from_host_async(f32_as_bytes(&x_h), &stream)
        .unwrap();
    d_slab.copy_from_host_async(&slab_h, &stream).unwrap();
    let base_va = d_slab.as_ptr() as u64;
    let ptrs_h: Vec<u64> = (0..E)
        .map(|e| base_va + ((e % N_UNIQUE) * blob_bytes) as u64)
        .collect();
    unsafe {
        d_ptrs
            .copy_from_host_async(
                std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, E * 8),
                &stream,
            )
            .unwrap();
    }
    stream.sync().unwrap();

    println!("\n=== (a) Fused MoE Router+Top8+Prep (H=2048, I=512, E=256, k=8) ===");
    for &rows in &[1usize, 4, 12, 32, 64] {
        let rows_i = rows as i32;
        // 1. Baseline: bf16_gemm (+ bf16_gemm_64 for rows>24) + route_softmax + moe_forward_overlay
        unsafe {
            if rows >= 25 {
                check(ffi::barbatos_bf16_gemm_64_f32(
                    d_w_router.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_logits.as_mut_ptr() as *mut f32,
                    rows_i,
                    E as i32,
                    H as i32,
                    stream.raw(),
                ))
                .unwrap();
            } else {
                check(ffi::barbatos_bf16_gemm_f32(
                    d_w_router.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_logits.as_mut_ptr() as *mut f32,
                    rows_i,
                    E as i32,
                    H as i32,
                    stream.raw(),
                ))
                .unwrap();
            }
            if rows == 1 {
                check(ffi::barbatos_moe_route_softmax_zero_1row(
                    d_logits.as_ptr() as *const f32,
                    d_ids_ref.as_mut_ptr() as *mut i32,
                    d_wts_ref.as_mut_ptr() as *mut f32,
                    d_out_ref.as_mut_ptr() as *mut f32,
                    H as i32,
                    E as i32,
                    K as i32,
                    stream.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_moe_forward_nvfp4_1row_prezeroed(
                    d_x.as_ptr() as *const f32,
                    d_ids_ref.as_ptr() as *const i32,
                    d_wts_ref.as_ptr() as *const f32,
                    d_ptrs.as_ptr() as *const u64,
                    d_gu.as_mut_ptr() as *mut f32,
                    d_out_ref.as_mut_ptr() as *mut f32,
                    H as i32,
                    I as i32,
                    K as i32,
                    0.0,
                    0.0,
                    stream.raw(),
                ))
                .unwrap();
            } else {
                check(ffi::barbatos_moe_route_softmax(
                    d_logits.as_ptr() as *const f32,
                    d_ids_ref.as_mut_ptr() as *mut i32,
                    d_wts_ref.as_mut_ptr() as *mut f32,
                    rows_i,
                    E as i32,
                    K as i32,
                    stream.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_moe_forward_overlay(
                    d_x.as_ptr() as *const f32,
                    d_ids_ref.as_ptr() as *const i32,
                    d_wts_ref.as_ptr() as *const f32,
                    d_ptrs.as_ptr() as *const u64,
                    d_gu.as_mut_ptr() as *mut f32,
                    d_out_ref.as_mut_ptr() as *mut f32,
                    d_aux.as_mut_ptr(),
                    rows_i,
                    H as i32,
                    I as i32,
                    K as i32,
                    40,
                    0.0,
                    0.0,
                    stream.raw(),
                ))
                .unwrap();
            }
        }
        stream.sync().unwrap();

        // 2. Fused 3-launch end-to-end MoE
        unsafe {
            check(ffi::barbatos_moe_router_top8_forward_overlay_f32(
                d_w_router.as_ptr() as *const u16,
                d_x.as_ptr() as *const f32,
                d_logits.as_mut_ptr() as *mut f32,
                d_ids_fus.as_mut_ptr() as *mut i32,
                d_wts_fus.as_mut_ptr() as *mut f32,
                d_ptrs.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32,
                d_out_fus.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(),
                rows_i,
                H as i32,
                I as i32,
                E as i32,
                K as i32,
                40,
                0.0,
                0.0,
                stream.raw(),
            ))
            .unwrap();
        }
        stream.sync().unwrap();

        let mut ids_ref = vec![0i32; rows * K];
        let mut ids_fus = vec![0i32; rows * K];
        let mut wts_ref_b = vec![0u8; rows * K * 4];
        let mut wts_fus_b = vec![0u8; rows * K * 4];
        let mut out_ref_b = vec![0u8; rows * H * 4];
        let mut out_fus_b = vec![0u8; rows * H * 4];
        unsafe {
            d_ids_ref
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(ids_ref.as_mut_ptr() as *mut u8, rows * K * 4),
                    &stream,
                )
                .unwrap();
            d_ids_fus
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(ids_fus.as_mut_ptr() as *mut u8, rows * K * 4),
                    &stream,
                )
                .unwrap();
        }
        d_wts_ref
            .copy_to_host_async(&mut wts_ref_b, &stream)
            .unwrap();
        d_wts_fus
            .copy_to_host_async(&mut wts_fus_b, &stream)
            .unwrap();
        d_out_ref
            .copy_to_host_async(&mut out_ref_b, &stream)
            .unwrap();
        d_out_fus
            .copy_to_host_async(&mut out_fus_b, &stream)
            .unwrap();
        stream.sync().unwrap();

        assert_eq!(ids_ref, ids_fus, "top-8 expert IDs mismatch at rows={rows}");
        let wts_err = max_abs_diff(&bytes_as_f32(&wts_ref_b), &bytes_as_f32(&wts_fus_b));
        assert!(
            wts_err < 1e-5,
            "top-8 weights max_abs_err={wts_err:e} >= 1e-5 at rows={rows}"
        );
        let out_p = calc_parity(&bytes_as_f32(&out_ref_b), &bytes_as_f32(&out_fus_b));
        assert_eq!(out_p.nonfinite, 0);
        assert!(
            out_p.cos > 0.99999 && out_p.max_abs < 1e-3,
            "MoE out parity failed at rows={rows}: cos={:.6}, max_abs={:e}",
            out_p.cos,
            out_p.max_abs
        );

        // 3. CUDA Graph replay parity:
        //    (3a) Fused 1-launch router+top8+prep MUST be 0.0e0 bit-exact across replays!
        //    (3b) End-to-end MoE (which sums k=8 experts via FP32 atomicAdd) must be <= 1e-5.
        let p_w_router = d_w_router.as_ptr() as *const u16;
        let p_x = d_x.as_ptr() as *const f32;
        let p_logits = d_logits.as_mut_ptr() as *mut f32;
        let p_ids_ref = d_ids_ref.as_mut_ptr() as *mut i32;
        let p_wts_ref = d_wts_ref.as_mut_ptr() as *mut f32;
        let p_ids_fus = d_ids_fus.as_mut_ptr() as *mut i32;
        let p_wts_fus = d_wts_fus.as_mut_ptr() as *mut f32;
        let p_ptrs = d_ptrs.as_ptr() as *const u64;
        let p_gu = d_gu.as_mut_ptr() as *mut f32;
        let p_out_ref = d_out_ref.as_mut_ptr() as *mut f32;
        let p_out_fus = d_out_fus.as_mut_ptr() as *mut f32;
        let p_out_g1 = d_out_g1.as_mut_ptr() as *mut f32;
        let p_aux = d_aux.as_mut_ptr();

        let guard = StreamCaptureGuard::begin(&stream).unwrap();
        unsafe {
            check(ffi::barbatos_moe_router_top8_forward_overlay_f32(
                p_w_router,
                p_x,
                p_logits,
                p_ids_fus,
                p_wts_fus,
                p_ptrs,
                p_gu,
                p_out_g1,
                p_aux,
                rows_i,
                H as i32,
                I as i32,
                E as i32,
                K as i32,
                40,
                0.0,
                0.0,
                stream.raw(),
            ))
            .unwrap();
        }
        let gexec = guard.finish().unwrap();
        gexec.launch(&stream).unwrap();
        stream.sync().unwrap();
        let mut g1_ids = vec![0i32; rows * K];
        let mut g1_wts = vec![0u8; rows * K * 4];
        let mut g1_b = vec![0u8; rows * H * 4];
        unsafe {
            d_ids_fus
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(g1_ids.as_mut_ptr() as *mut u8, rows * K * 4),
                    &stream,
                )
                .unwrap();
        }
        d_wts_fus.copy_to_host_async(&mut g1_wts, &stream).unwrap();
        d_out_g1.copy_to_host_async(&mut g1_b, &stream).unwrap();
        stream.sync().unwrap();

        gexec.launch(&stream).unwrap();
        stream.sync().unwrap();
        let mut g2_ids = vec![0i32; rows * K];
        let mut g2_wts = vec![0u8; rows * K * 4];
        let mut g2_b = vec![0u8; rows * H * 4];
        unsafe {
            d_ids_fus
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(g2_ids.as_mut_ptr() as *mut u8, rows * K * 4),
                    &stream,
                )
                .unwrap();
        }
        d_wts_fus.copy_to_host_async(&mut g2_wts, &stream).unwrap();
        d_out_g1.copy_to_host_async(&mut g2_b, &stream).unwrap();
        stream.sync().unwrap();

        assert_eq!(
            g1_ids, g2_ids,
            "router CUDA Graph replay IDs mismatch at rows={rows}"
        );
        let router_replay_diff = max_abs_diff(&bytes_as_f32(&g1_wts), &bytes_as_f32(&g2_wts));
        assert_eq!(
            router_replay_diff, 0.0,
            "router CUDA Graph replay weights diff={router_replay_diff:e} at rows={rows}"
        );
        let out_replay_diff = max_abs_diff(&bytes_as_f32(&g1_b), &bytes_as_f32(&g2_b));
        assert!(
            out_replay_diff <= 1e-5,
            "MoE out CUDA Graph replay diff={out_replay_diff:e} > 1e-5 at rows={rows}"
        );

        // 4. GPU-event µs benchmark: 3-launch router+softmax+prep vs 1-launch fused, AND 5L vs 3L full MoE!
        let router_3l_us = bench_graph_event_us(&stream, 40, 5, |st| unsafe {
            if rows >= 25 {
                check(ffi::barbatos_bf16_gemm_64_f32(
                    p_w_router,
                    p_x,
                    p_logits,
                    rows_i,
                    E as i32,
                    H as i32,
                    st.raw(),
                ))
                .unwrap();
            } else {
                check(ffi::barbatos_bf16_gemm_f32(
                    p_w_router,
                    p_x,
                    p_logits,
                    rows_i,
                    E as i32,
                    H as i32,
                    st.raw(),
                ))
                .unwrap();
            }
            if rows == 1 {
                check(ffi::barbatos_moe_route_softmax_zero_1row(
                    p_logits,
                    p_ids_ref,
                    p_wts_ref,
                    p_out_ref,
                    H as i32,
                    E as i32,
                    K as i32,
                    st.raw(),
                ))
                .unwrap();
            } else {
                check(ffi::barbatos_moe_route_softmax(
                    p_logits,
                    p_ids_ref,
                    p_wts_ref,
                    rows_i,
                    E as i32,
                    K as i32,
                    st.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_cuda_memset_async(
                    p_out_ref as *mut std::ffi::c_void,
                    0,
                    rows * H * 4,
                    st.raw(),
                ))
                .unwrap();
            }
        });
        let base_moe_us = bench_graph_event_us(&stream, 20, 5, |st| unsafe {
            if rows >= 25 {
                check(ffi::barbatos_bf16_gemm_64_f32(
                    p_w_router,
                    p_x,
                    p_logits,
                    rows_i,
                    E as i32,
                    H as i32,
                    st.raw(),
                ))
                .unwrap();
            } else {
                check(ffi::barbatos_bf16_gemm_f32(
                    p_w_router,
                    p_x,
                    p_logits,
                    rows_i,
                    E as i32,
                    H as i32,
                    st.raw(),
                ))
                .unwrap();
            }
            if rows == 1 {
                check(ffi::barbatos_moe_route_softmax_zero_1row(
                    p_logits,
                    p_ids_ref,
                    p_wts_ref,
                    p_out_ref,
                    H as i32,
                    E as i32,
                    K as i32,
                    st.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_moe_forward_nvfp4_1row_prezeroed(
                    p_x,
                    p_ids_ref,
                    p_wts_ref,
                    p_ptrs,
                    p_gu,
                    p_out_ref,
                    H as i32,
                    I as i32,
                    K as i32,
                    0.0,
                    0.0,
                    st.raw(),
                ))
                .unwrap();
            } else {
                check(ffi::barbatos_moe_route_softmax(
                    p_logits,
                    p_ids_ref,
                    p_wts_ref,
                    rows_i,
                    E as i32,
                    K as i32,
                    st.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_moe_forward_overlay(
                    p_x,
                    p_ids_ref,
                    p_wts_ref,
                    p_ptrs,
                    p_gu,
                    p_out_ref,
                    p_aux,
                    rows_i,
                    H as i32,
                    I as i32,
                    K as i32,
                    40,
                    0.0,
                    0.0,
                    st.raw(),
                ))
                .unwrap();
            }
        });
        let fused_moe_us = bench_graph_event_us(&stream, 20, 5, |st| unsafe {
            check(ffi::barbatos_moe_router_top8_forward_overlay_f32(
                p_w_router,
                p_x,
                p_logits,
                p_ids_fus,
                p_wts_fus,
                p_ptrs,
                p_gu,
                p_out_fus,
                p_aux,
                rows_i,
                H as i32,
                I as i32,
                E as i32,
                K as i32,
                40,
                0.0,
                0.0,
                st.raw(),
            ))
            .unwrap();
        });
        let router_only_us = bench_graph_event_us(&stream, 40, 5, |st| unsafe {
            check(ffi::barbatos_moe_router_top8_prep_nvfp4_f32(
                p_w_router,
                p_x,
                p_logits,
                p_ids_fus,
                p_wts_fus,
                p_out_fus,
                p_aux,
                rows_i,
                H as i32,
                E as i32,
                K as i32,
                0,
                st.raw(),
            ))
            .unwrap();
        });
        println!(
            "  rows={rows:>2}: ids=EXACT wts_err={wts_err:.2e} cos={:.6} router_graph={router_replay_diff:.1e} out_graph={out_replay_diff:.1e} | 1L_router+prep={router_only_us:.1}us (2L_no_prep={router_3l_us:.1}us) | MoE 5L={base_moe_us:.1}us -> 3L={fused_moe_us:.1}us ({:.2}x)",
            out_p.cos,
            base_moe_us / fused_moe_us
        );
    }
}

// ============================================================================
// (b) Epilogue-Fused moe_mxf4 + cg.16 Prefill (rows = 4, 32, 64, 256, 512)
// ============================================================================
#[test]
fn test_b_epilogue_fused_moe_mxf4_parity_graph_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        eprintln!("[skip] no CUDA GPU");
        return;
    }
    let _info = init_device(0).expect("init_device");
    let stream = CudaStream::new().expect("CudaStream");

    const H: usize = 2048;
    const I: usize = 512;
    const E: usize = 256;
    const K: usize = 8;
    const N_UNIQUE: usize = 16; // 37.6 MiB

    let mut rng: u64 = 0xBEEF_CAFE_7788_1122;
    let (slab_h, blob_bytes) = build_synthetic_nvfp4_experts(N_UNIQUE, H, I, &mut rng);

    let max_rows = 512usize;
    let x_h: Vec<f32> = (0..max_rows * H).map(|_| lcg_f32(&mut rng, 0.7)).collect();
    let mut ids_h = vec![0i32; max_rows * K];
    let mut wts_h = vec![0.0f32; max_rows * K];
    for r in 0..max_rows {
        let mut used = [false; E];
        let mut wsum = 0.0f32;
        for j in 0..K {
            let mut e = (lcg_next(&mut rng) as usize) % E;
            while used[e] {
                e = (e + 1) % E;
            }
            used[e] = true;
            ids_h[r * K + j] = e as i32;
            let w = (lcg_next(&mut rng) as f32 / u32::MAX as f32) + 0.1;
            wts_h[r * K + j] = w;
            wsum += w;
        }
        for j in 0..K {
            wts_h[r * K + j] /= wsum;
        }
    }

    let mut d_slab = DeviceBuf::alloc(slab_h.len()).unwrap();
    let mut d_ptrs = DeviceBuf::alloc(E * 8).unwrap();
    let mut d_x = DeviceBuf::alloc(max_rows * H * 4).unwrap();
    let mut d_ids = DeviceBuf::alloc(max_rows * K * 4).unwrap();
    let mut d_wts = DeviceBuf::alloc(max_rows * K * 4).unwrap();
    let mut d_gu = DeviceBuf::alloc(max_rows * K * I * 4).unwrap(); // 8 MiB
    let mut d_out_ref = DeviceBuf::alloc(max_rows * H * 4).unwrap();
    let mut d_out_fp4 = DeviceBuf::alloc(max_rows * H * 4).unwrap();
    let mut d_out_g1 = DeviceBuf::alloc(max_rows * H * 4).unwrap();
    let aux_bytes = 24 * 1024 * 1024usize;
    let mut d_aux = DeviceBuf::alloc(aux_bytes).unwrap();

    d_slab.copy_from_host_async(&slab_h, &stream).unwrap();
    let base_va = d_slab.as_ptr() as u64;
    let ptrs_h: Vec<u64> = (0..E)
        .map(|e| base_va + ((e % N_UNIQUE) * blob_bytes) as u64)
        .collect();
    unsafe {
        d_ptrs
            .copy_from_host_async(
                std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, E * 8),
                &stream,
            )
            .unwrap();
        d_ids
            .copy_from_host_async(
                std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, max_rows * K * 4),
                &stream,
            )
            .unwrap();
    }
    d_x.copy_from_host_async(f32_as_bytes(&x_h), &stream)
        .unwrap();
    d_wts
        .copy_from_host_async(f32_as_bytes(&wts_h), &stream)
        .unwrap();
    stream.sync().unwrap();

    println!("\n=== (b) Epilogue-Fused moe_mxf4 + cg.16 Prefill (H=2048, I=512, k=8) ===");
    for &rows in &[4usize, 32, 64, 256, 512] {
        let rows_i = rows as i32;
        unsafe {
            check(ffi::barbatos_moe_forward_overlay(
                d_x.as_ptr() as *const f32,
                d_ids.as_ptr() as *const i32,
                d_wts.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32,
                d_out_ref.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(),
                rows_i,
                H as i32,
                I as i32,
                K as i32,
                40,
                0.0,
                0.0,
                stream.raw(),
            ))
            .unwrap();
            check(barbatos_moe_prefill_mxf4_f32(
                d_x.as_ptr() as *const f32,
                d_ids.as_ptr() as *const i32,
                d_wts.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32,
                d_out_fp4.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(),
                aux_bytes,
                rows_i,
                H as i32,
                I as i32,
                K as i32,
                0.0,
                0.0,
                stream.raw(),
            ))
            .unwrap();
        }
        stream.sync().unwrap();

        let mut ref_b = vec![0u8; rows * H * 4];
        let mut fp4_b = vec![0u8; rows * H * 4];
        d_out_ref.copy_to_host_async(&mut ref_b, &stream).unwrap();
        d_out_fp4.copy_to_host_async(&mut fp4_b, &stream).unwrap();
        stream.sync().unwrap();

        let p = calc_parity(&bytes_as_f32(&ref_b), &bytes_as_f32(&fp4_b));
        assert_eq!(p.nonfinite, 0);
        assert!(
            p.cos > 0.985,
            "moe_mxf4 parity failed at rows={rows}: cos={:.6} max_abs={:.4e}",
            p.cos,
            p.max_abs
        );

        // CUDA Graph replay 0.0e0 check
        let guard = StreamCaptureGuard::begin(&stream).unwrap();
        unsafe {
            check(barbatos_moe_prefill_mxf4_f32(
                d_x.as_ptr() as *const f32,
                d_ids.as_ptr() as *const i32,
                d_wts.as_ptr() as *const f32,
                d_ptrs.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32,
                d_out_g1.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(),
                aux_bytes,
                rows_i,
                H as i32,
                I as i32,
                K as i32,
                0.0,
                0.0,
                stream.raw(),
            ))
            .unwrap();
        }
        let gexec = guard.finish().unwrap();
        gexec.launch(&stream).unwrap();
        stream.sync().unwrap();
        let mut g1_b = vec![0u8; rows * H * 4];
        d_out_g1.copy_to_host_async(&mut g1_b, &stream).unwrap();
        stream.sync().unwrap();

        gexec.launch(&stream).unwrap();
        stream.sync().unwrap();
        let mut g2_b = vec![0u8; rows * H * 4];
        d_out_g1.copy_to_host_async(&mut g2_b, &stream).unwrap();
        stream.sync().unwrap();
        let replay_diff = max_abs_diff(&bytes_as_f32(&g1_b), &bytes_as_f32(&g2_b));
        assert!(
            replay_diff <= 1e-5,
            "moe_mxf4 graph replay diff={replay_diff:e} > 1e-5 (Stage-2 FP32 atomicAdd across k=8)"
        );

        let n_unroll = if rows <= 64 { 15 } else { 5 };
        let p_x = d_x.as_ptr() as *const f32;
        let p_ids = d_ids.as_ptr() as *const i32;
        let p_wts = d_wts.as_ptr() as *const f32;
        let p_ptrs = d_ptrs.as_ptr() as *const u64;
        let p_gu = d_gu.as_mut_ptr() as *mut f32;
        let p_out_ref = d_out_ref.as_mut_ptr() as *mut f32;
        let p_out_fp4 = d_out_fp4.as_mut_ptr() as *mut f32;
        let p_aux = d_aux.as_mut_ptr();
        let base_us = bench_graph_event_us(&stream, n_unroll, 5, |st| unsafe {
            check(ffi::barbatos_moe_forward_overlay(
                p_x,
                p_ids,
                p_wts,
                p_ptrs,
                p_gu,
                p_out_ref,
                p_aux,
                rows_i,
                H as i32,
                I as i32,
                K as i32,
                40,
                0.0,
                0.0,
                st.raw(),
            ))
            .unwrap();
        });
        let fp4_us = bench_graph_event_us(&stream, n_unroll, 5, |st| unsafe {
            check(barbatos_moe_prefill_mxf4_f32(
                p_x,
                p_ids,
                p_wts,
                p_ptrs,
                p_gu,
                p_out_fp4,
                p_aux,
                aux_bytes,
                rows_i,
                H as i32,
                I as i32,
                K as i32,
                0.0,
                0.0,
                st.raw(),
            ))
            .unwrap();
        });
        println!(
            "  rows={rows:>3}: cos={:.6} max_abs={:.3e} graph_replay={replay_diff:.1e} | overlay={base_us:.1}us -> mxf4_fused={fp4_us:.1}us ({:.2}x)",
            p.cos,
            p.max_abs,
            base_us / fp4_us
        );
    }
}

// ============================================================================
// (c) Fused NVFP4 Shared Expert (3-4 launches vs 9) + cg.16 OMMA (rows = 1, 4, 32, 256)
// ============================================================================
#[test]
fn test_c_fused_nvfp4_shexp_and_cg16_omma_parity_graph_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        eprintln!("[skip] no CUDA GPU");
        return;
    }
    let _info = init_device(0).expect("init_device");
    let stream = CudaStream::new().expect("CudaStream");

    const H: usize = 2048;
    const I: usize = 512;

    // Invalid-shape checks
    unsafe {
        assert_ne!(
            ffi::barbatos_qwen4_nvfp4_shexp_fused_f32(
                std::ptr::null(),
                1.0,
                std::ptr::null(),
                1.0,
                std::ptr::null(),
                1.0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                4,
                H as i32,
                I as i32,
                H as i32,
                std::ptr::null_mut(),
                stream.raw(),
            ),
            0,
            "null ptrs must fail"
        );
        assert_ne!(
            ffi::barbatos_qwen4_nvfp4_shexp_fused_f32(
                0x1000 as *const std::ffi::c_void,
                1.0,
                0x1000 as *const std::ffi::c_void,
                1.0,
                0x1000 as *const std::ffi::c_void,
                1.0,
                0x1000 as *const u16,
                0x1000 as *const f32,
                0x1000 as *mut f32,
                4,
                H as i32,
                500, // unaligned n_ff
                H as i32,
                0x1000 as *mut std::ffi::c_void,
                stream.raw(),
            ),
            0,
            "unaligned n_ff must fail"
        );
    }

    let mut rng: u64 = 0x7777_8888_9999_AAAA;
    let wg_f32: Vec<f32> = (0..I * H).map(|_| lcg_f32(&mut rng, 0.12)).collect();
    let wu_f32: Vec<f32> = (0..I * H).map(|_| lcg_f32(&mut rng, 0.12)).collect();
    let wd_f32: Vec<f32> = (0..H * I).map(|_| lcg_f32(&mut rng, 0.12)).collect();
    let w_inp_bf16: Vec<u16> = (0..H)
        .map(|_| f32_to_bf16_rn(lcg_f32(&mut rng, 0.2)))
        .collect();
    let (wg_p, gs_g) = pack_nvfp4_matrix(&wg_f32, I, H);
    let (wu_p, gs_u) = pack_nvfp4_matrix(&wu_f32, I, H);
    let (wd_p, gs_d) = pack_nvfp4_matrix(&wd_f32, H, I);

    let max_rows = 256usize;
    let x_h: Vec<f32> = (0..max_rows * H).map(|_| lcg_f32(&mut rng, 0.6)).collect();
    let base_out_h: Vec<f32> = (0..max_rows * H).map(|_| lcg_f32(&mut rng, 0.5)).collect();

    let mut d_wg = DeviceBuf::alloc(wg_p.len()).unwrap();
    let mut d_wu = DeviceBuf::alloc(wu_p.len()).unwrap();
    let mut d_wd = DeviceBuf::alloc(wd_p.len()).unwrap();
    let mut d_winp = DeviceBuf::alloc(H * 2).unwrap();
    let mut d_x = DeviceBuf::alloc(max_rows * H * 4).unwrap();
    let mut d_out_ref = DeviceBuf::alloc(max_rows * H * 4).unwrap();
    let mut d_out_fus = DeviceBuf::alloc(max_rows * H * 4).unwrap();
    let mut d_out_g1 = DeviceBuf::alloc(max_rows * H * 4).unwrap();
    let mut d_h = DeviceBuf::alloc(max_rows * I * 4).unwrap();
    let mut d_up = DeviceBuf::alloc(max_rows * I * 4).unwrap();
    let mut d_shexp = DeviceBuf::alloc(max_rows * H * 4).unwrap();
    let mut d_scalar = DeviceBuf::alloc(max_rows * 4).unwrap();
    let scratch_bytes = 8 * 1024 * 1024usize;
    let mut d_scratch = DeviceBuf::alloc(scratch_bytes).unwrap();

    d_wg.copy_from_host_async(&wg_p, &stream).unwrap();
    d_wu.copy_from_host_async(&wu_p, &stream).unwrap();
    d_wd.copy_from_host_async(&wd_p, &stream).unwrap();
    unsafe {
        d_winp
            .copy_from_host_async(
                std::slice::from_raw_parts(w_inp_bf16.as_ptr() as *const u8, H * 2),
                &stream,
            )
            .unwrap();
    }
    d_x.copy_from_host_async(f32_as_bytes(&x_h), &stream)
        .unwrap();
    stream.sync().unwrap();

    println!(
        "\n=== (c1) Fused NVFP4 Shared Expert (3-4 launches vs 9 launches, H=2048, I=512) ==="
    );
    for &rows in &[1usize, 4, 32, 64, 256] {
        let rows_i = rows as i32;
        let need =
            unsafe { ffi::barbatos_qwen4_nvfp4_shexp_scratch_bytes(rows_i, H as i32, I as i32) };
        assert!(need <= scratch_bytes, "scratch {need} > {scratch_bytes}");

        d_out_ref
            .copy_from_host_async(f32_as_bytes(&base_out_h[..rows * H]), &stream)
            .unwrap();
        d_out_fus
            .copy_from_host_async(f32_as_bytes(&base_out_h[..rows * H]), &stream)
            .unwrap();

        // 1. Unfused 9-launch NVFP4 shexp baseline
        let p_wg = d_wg.as_ptr();
        let p_wu = d_wu.as_ptr();
        let p_wd = d_wd.as_ptr();
        let p_winp = d_winp.as_ptr() as *const u16;
        let p_x = d_x.as_ptr() as *const f32;
        let p_h = d_h.as_mut_ptr() as *mut f32;
        let p_up = d_up.as_mut_ptr() as *mut f32;
        let p_shexp = d_shexp.as_mut_ptr() as *mut f32;
        let p_scalar = d_scalar.as_mut_ptr() as *mut f32;
        let p_out_ref = d_out_ref.as_mut_ptr() as *mut f32;
        let p_out_fus = d_out_fus.as_mut_ptr() as *mut f32;
        let p_scratch = d_scratch.as_mut_ptr();
        let run_unfused = |st: &CudaStream| unsafe {
            check(ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
                p_wg,
                gs_g,
                p_x,
                p_h,
                rows_i,
                I as i32,
                H as i32,
                p_scratch,
                st.raw(),
            ))
            .unwrap();
            check(ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
                p_wu,
                gs_u,
                p_x,
                p_up,
                rows_i,
                I as i32,
                H as i32,
                p_scratch,
                st.raw(),
            ))
            .unwrap();
            check(ffi::barbatos_qwen4_nvfp4_dense_swiglu_f32(
                p_h,
                p_up,
                p_h,
                rows_i * I as i32,
                st.raw(),
            ))
            .unwrap();
            check(ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
                p_wd,
                gs_d,
                p_h,
                p_shexp,
                rows_i,
                H as i32,
                I as i32,
                p_scratch,
                st.raw(),
            ))
            .unwrap();
            check(ffi::barbatos_bf16_gemm_f32(
                p_winp,
                p_x,
                p_scalar,
                rows_i,
                1,
                H as i32,
                st.raw(),
            ))
            .unwrap();
            check(ffi::barbatos_shared_expert_gate_add_f32(
                p_out_ref,
                p_shexp,
                p_scalar,
                rows_i,
                H as i32,
                st.raw(),
            ))
            .unwrap();
        };
        run_unfused(&stream);

        // 2. Fused 3-4 launch NVFP4 shexp
        unsafe {
            check(ffi::barbatos_qwen4_nvfp4_shexp_fused_f32(
                p_wg,
                gs_g,
                p_wu,
                gs_u,
                p_wd,
                gs_d,
                p_winp,
                p_x,
                p_out_fus,
                rows_i,
                H as i32,
                I as i32,
                H as i32,
                p_scratch,
                stream.raw(),
            ))
            .unwrap();
        }
        stream.sync().unwrap();

        let mut ref_b = vec![0u8; rows * H * 4];
        let mut fus_b = vec![0u8; rows * H * 4];
        d_out_ref.copy_to_host_async(&mut ref_b, &stream).unwrap();
        d_out_fus.copy_to_host_async(&mut fus_b, &stream).unwrap();
        stream.sync().unwrap();

        let p = calc_parity(&bytes_as_f32(&ref_b), &bytes_as_f32(&fus_b));
        assert_eq!(p.nonfinite, 0);
        assert!(
            p.cos > 0.995,
            "fused NVFP4 shexp parity failed at rows={rows}: cos={:.6} max_abs={:.4e}",
            p.cos,
            p.max_abs
        );

        // CUDA Graph replay 0.0e0 check (zero out_g1 before each replay via cuda_memset_async inside graph!)
        let guard = StreamCaptureGuard::begin(&stream).unwrap();
        unsafe {
            check(ffi::barbatos_cuda_memset_async(
                d_out_g1.as_mut_ptr(),
                0,
                rows * H * 4,
                stream.raw(),
            ))
            .unwrap();
            check(ffi::barbatos_qwen4_nvfp4_shexp_fused_f32(
                p_wg,
                gs_g,
                p_wu,
                gs_u,
                p_wd,
                gs_d,
                p_winp,
                p_x,
                d_out_g1.as_mut_ptr() as *mut f32,
                rows_i,
                H as i32,
                I as i32,
                H as i32,
                p_scratch,
                stream.raw(),
            ))
            .unwrap();
        }
        let gexec = guard.finish().unwrap();
        gexec.launch(&stream).unwrap();
        stream.sync().unwrap();
        let mut g1_b = vec![0u8; rows * H * 4];
        d_out_g1.copy_to_host_async(&mut g1_b, &stream).unwrap();
        stream.sync().unwrap();

        gexec.launch(&stream).unwrap();
        stream.sync().unwrap();
        let mut g2_b = vec![0u8; rows * H * 4];
        d_out_g1.copy_to_host_async(&mut g2_b, &stream).unwrap();
        stream.sync().unwrap();
        let replay_diff = max_abs_diff(&bytes_as_f32(&g1_b), &bytes_as_f32(&g2_b));
        assert_eq!(
            replay_diff, 0.0,
            "NVFP4 shexp graph replay diff={replay_diff:e}"
        );

        let n_unroll = if rows <= 64 { 20 } else { 8 };
        let unfused_us = bench_graph_event_us(&stream, n_unroll, 5, |st| run_unfused(st));
        let fused_us = bench_graph_event_us(&stream, n_unroll, 5, |st| unsafe {
            check(ffi::barbatos_qwen4_nvfp4_shexp_fused_f32(
                p_wg,
                gs_g,
                p_wu,
                gs_u,
                p_wd,
                gs_d,
                p_winp,
                p_x,
                p_out_fus,
                rows_i,
                H as i32,
                I as i32,
                H as i32,
                p_scratch,
                st.raw(),
            ))
            .unwrap();
        });
        println!(
            "  rows={rows:>3}: cos={:.6} max_abs={:.3e} graph_replay={replay_diff:.1e} | 9L={unfused_us:.1}us -> fused={fused_us:.1}us ({:.2}x)",
            p.cos,
            p.max_abs,
            unfused_us / fused_us
        );
    }

    // (c2) cg.16 OMMA dense GEMM parity & benchmark (rows = 256, 2048x2048) vs CPU FP32 dequant ref
    println!("\n=== (c2) cp.async.cg.16 NVFP4 Dense OMMA (rows=256, out=2048, in=2048) ===");
    let w_dense_f32: Vec<f32> = (0..H * H).map(|_| lcg_f32(&mut rng, 0.1)).collect();
    let (w_dense_p, gs_dense) = pack_nvfp4_matrix(&w_dense_f32, H, H);
    let w_dense_deq = dequant_nvfp4_matrix(&w_dense_p, gs_dense, H, H);
    let mut d_w_dense = DeviceBuf::alloc(w_dense_p.len()).unwrap();
    d_w_dense.copy_from_host_async(&w_dense_p, &stream).unwrap();

    unsafe {
        check(ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
            d_w_dense.as_ptr(),
            gs_dense,
            d_x.as_ptr() as *const f32,
            d_out_fus.as_mut_ptr() as *mut f32,
            256,
            H as i32,
            H as i32,
            d_scratch.as_mut_ptr(),
            stream.raw(),
        ))
        .unwrap();
    }
    stream.sync().unwrap();
    let mut got_b = vec![0u8; 256 * H * 4];
    d_out_fus.copy_to_host_async(&mut got_b, &stream).unwrap();
    stream.sync().unwrap();
    let got = bytes_as_f32(&got_b);

    // Check 8 sampled rows against exact FP32 CPU reference
    let mut ref_sample = Vec::with_capacity(8 * H);
    let mut got_sample = Vec::with_capacity(8 * H);
    for &r in &[0usize, 1, 63, 64, 127, 128, 200, 255] {
        for o in 0..H {
            let mut acc = 0.0f32;
            let xr = &x_h[r * H..(r + 1) * H];
            let wr = &w_dense_deq[o * H..(o + 1) * H];
            for c in 0..H {
                acc += xr[c] * wr[c];
            }
            ref_sample.push(acc);
            got_sample.push(got[r * H + o]);
        }
    }
    let p_omma = calc_parity(&ref_sample, &got_sample);
    assert_eq!(p_omma.nonfinite, 0);
    assert!(
        p_omma.cos > 0.992,
        "cg.16 OMMA parity failed: cos={:.6} max_abs={:.4e}",
        p_omma.cos,
        p_omma.max_abs
    );
    let p_w_dense = d_w_dense.as_ptr();
    let p_x_dense = d_x.as_ptr() as *const f32;
    let p_out_dense = d_out_fus.as_mut_ptr() as *mut f32;
    let p_scratch_dense = d_scratch.as_mut_ptr();
    let omma_us = bench_graph_event_us(&stream, 10, 5, |st| unsafe {
        check(ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
            p_w_dense,
            gs_dense,
            p_x_dense,
            p_out_dense,
            256,
            H as i32,
            H as i32,
            p_scratch_dense,
            st.raw(),
        ))
        .unwrap();
    });
    let tflops = (2.0 * 256.0 * H as f64 * H as f64) / (omma_us * 1e6);
    println!(
        "  rows=256 (2048x2048): cos={:.6} max_abs={:.3e} | cg16_omma={omma_us:.1}us ({tflops:.1} TFLOP/s)",
        p_omma.cos, p_omma.max_abs
    );
}

// ============================================================================
// (d) Fused apply_penalties + argmax_part (B = 1, 16, 64, greedy + sampled + penalized)
// ============================================================================
#[test]
fn test_d_fused_apply_penalties_and_argmax_part_bit_exact_graph_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        eprintln!("[skip] no CUDA GPU");
        return;
    }
    let _info = init_device(0).expect("init_device");
    let stream = CudaStream::new().expect("CudaStream");

    const VOCAB: usize = 248_320;
    const MAX_B: usize = 64;
    const PEN_PER_ROW: usize = 256;

    // Invalid-shape checks
    unsafe {
        assert_eq!(
            ffi::barbatos_apply_penalties_and_argmax_part_f32(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
                VOCAB as i32,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                stream.raw(),
            ),
            0,
            "rows=0 must be no-op"
        );
        assert_ne!(
            ffi::barbatos_apply_penalties_and_argmax_part_f32(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                1,
                VOCAB as i32,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                stream.raw(),
            ),
            0,
            "null logits/out_ids must fail"
        );
        assert_ne!(
            ffi::barbatos_apply_penalties_and_argmax_part_f32(
                0x1000 as *mut f32,
                0x1000 as *mut i32,
                -1,
                VOCAB as i32,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                stream.raw(),
            ),
            0,
            "negative rows must fail"
        );
    }

    // Keep VRAM strictly < 110 MiB: ONE 63.6 MiB GPU logits buffer reused cleanly!
    let mut rng: u64 = 0xDEAD_BEEF_4242_1337;
    let mut logits_h = vec![0.0f32; MAX_B * VOCAB];
    for r in 0..MAX_B {
        for v in 0..VOCAB {
            logits_h[r * VOCAB + v] = lcg_f32(&mut rng, 4.0);
        }
        // Plant strong spikes so penalties/bans genuinely flip argmax and top-k order!
        for s in 0..16usize {
            let tok = (r * 3877 + s * 15493 + 17) % VOCAB;
            logits_h[r * VOCAB + tok] = 9.0 + (s as f32) * 0.45;
        }
    }

    let mut descs_h = vec![LogitPenaltyDescGpu::default(); MAX_B];
    let mut pen_ids_h = vec![0i32; MAX_B * PEN_PER_ROW];
    let mut pen_cnts_h = vec![0u16; MAX_B * PEN_PER_ROW];
    for r in 0..MAX_B {
        descs_h[r] = LogitPenaltyDescGpu {
            presence_penalty: 0.6,
            frequency_penalty: 0.25,
            repetition_penalty: 1.2,
            n_entries: PEN_PER_ROW as i32,
            entry_offset: (r * PEN_PER_ROW) as i32,
            has_bans: 1,
            _pad1: 0,
            _pad2: 0,
        };
        let mut seen = std::collections::HashSet::with_capacity(PEN_PER_ROW);
        for i in 0..PEN_PER_ROW {
            let mut tok = if i < 16 {
                // Penalize/ban several planted spikes so argmax MUST change!
                ((r * 3877 + i * 15493 + 17) % VOCAB) as i32
            } else {
                (lcg_next(&mut rng) as usize % VOCAB) as i32
            };
            while !seen.insert(tok) {
                tok = (tok + 1) % VOCAB as i32;
            }
            pen_ids_h[r * PEN_PER_ROW + i] = tok;
            pen_cnts_h[r * PEN_PER_ROW + i] = if i == 15 || i == 14 {
                0xFFFFu16 // hard ban top 2 spikes!
            } else {
                ((i % 7) + 1) as u16
            };
        }
    }

    let mut d_logits = DeviceBuf::alloc(MAX_B * VOCAB * 4).unwrap(); // 63.6 MiB
    let mut d_descs = DeviceBuf::alloc(MAX_B * std::mem::size_of::<LogitPenaltyDescGpu>()).unwrap();
    let mut d_pen_ids = DeviceBuf::alloc(MAX_B * PEN_PER_ROW * 4).unwrap();
    let mut d_pen_cnts = DeviceBuf::alloc(MAX_B * PEN_PER_ROW * 2).unwrap();
    let mut d_params =
        DeviceBuf::alloc(MAX_B * std::mem::size_of::<SampleTopKpParamsGpu>()).unwrap();
    let mut d_out_ref = DeviceBuf::alloc(MAX_B * 4).unwrap();
    let mut d_out_fus = DeviceBuf::alloc(MAX_B * 4).unwrap();

    unsafe {
        d_descs
            .copy_from_host_async(
                std::slice::from_raw_parts(
                    descs_h.as_ptr() as *const u8,
                    MAX_B * std::mem::size_of::<LogitPenaltyDescGpu>(),
                ),
                &stream,
            )
            .unwrap();
        d_pen_ids
            .copy_from_host_async(
                std::slice::from_raw_parts(
                    pen_ids_h.as_ptr() as *const u8,
                    MAX_B * PEN_PER_ROW * 4,
                ),
                &stream,
            )
            .unwrap();
        d_pen_cnts
            .copy_from_host_async(
                std::slice::from_raw_parts(
                    pen_cnts_h.as_ptr() as *const u8,
                    MAX_B * PEN_PER_ROW * 2,
                ),
                &stream,
            )
            .unwrap();
    }
    stream.sync().unwrap();

    let modes: &[(&str, Option<SampleTopKpParamsGpu>)] = &[
        ("greedy_null_params", None),
        (
            "greedy_topkp",
            Some(SampleTopKpParamsGpu {
                inv_temp: 0.0,
                min_p: 0.05,
                top_p: 0.95,
                top_k: 40,
                seed: 0x12345678,
                per_row: 0,
                _pad: 0,
            }),
        ),
        (
            "sampled_topkp",
            Some(SampleTopKpParamsGpu {
                inv_temp: 1.0 / 0.7,
                min_p: 0.05,
                top_p: 0.9,
                top_k: 40,
                seed: 0xABCD_EF01_2345_6789,
                per_row: 0,
                _pad: 0,
            }),
        ),
        (
            "sampled_gumbel",
            Some(SampleTopKpParamsGpu {
                inv_temp: 1.0 / 0.8,
                min_p: 0.05,
                top_p: 1.0,
                top_k: 0,
                seed: 0x9988_7766_5544_3322,
                per_row: 0,
                _pad: 0,
            }),
        ),
    ];

    println!("\n=== (d) Fused apply_penalties + argmax_part (vocab=248320, B=1, 16, 64) ===");
    for &b in &[1usize, 16, 64] {
        let b_i = b as i32;
        for &(mode_name, param_opt) in modes {
            let params_ptr = if let Some(p) = param_opt {
                unsafe {
                    d_params
                        .copy_from_host_async(
                            std::slice::from_raw_parts(
                                &p as *const SampleTopKpParamsGpu as *const u8,
                                std::mem::size_of::<SampleTopKpParamsGpu>(),
                            ),
                            &stream,
                        )
                        .unwrap();
                }
                d_params.as_ptr()
            } else {
                std::ptr::null()
            };

            // 1. Unfused baseline
            d_logits
                .copy_from_host_async(f32_as_bytes(&logits_h[..b * VOCAB]), &stream)
                .unwrap();
            unsafe {
                check(ffi::barbatos_apply_penalties_f32(
                    d_logits.as_mut_ptr() as *mut f32,
                    b_i,
                    VOCAB as i32,
                    d_descs.as_ptr(),
                    d_pen_ids.as_ptr() as *const i32,
                    d_pen_cnts.as_ptr() as *const u16,
                    stream.raw(),
                ))
                .unwrap();
                if params_ptr.is_null() {
                    check(ffi::barbatos_argmax_f32(
                        d_logits.as_ptr() as *const f32,
                        d_out_ref.as_mut_ptr() as *mut i32,
                        b_i,
                        VOCAB as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                } else {
                    check(ffi::barbatos_sample_topkp_f32(
                        d_logits.as_ptr() as *const f32,
                        d_out_ref.as_mut_ptr() as *mut i32,
                        b_i,
                        VOCAB as i32,
                        params_ptr,
                        stream.raw(),
                    ))
                    .unwrap();
                }
            }
            let mut ids_ref = vec![0i32; b];
            unsafe {
                d_out_ref
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(ids_ref.as_mut_ptr() as *mut u8, b * 4),
                        &stream,
                    )
                    .unwrap();
            }
            let mut logits_ref_b = if b == 1 {
                vec![0u8; VOCAB * 4]
            } else {
                Vec::new()
            };
            if b == 1 {
                d_logits
                    .copy_to_host_async(&mut logits_ref_b, &stream)
                    .unwrap();
            }
            stream.sync().unwrap();

            // 2. Fused kernel
            d_logits
                .copy_from_host_async(f32_as_bytes(&logits_h[..b * VOCAB]), &stream)
                .unwrap();
            unsafe {
                check(ffi::barbatos_apply_penalties_and_argmax_part_f32(
                    d_logits.as_mut_ptr() as *mut f32,
                    d_out_fus.as_mut_ptr() as *mut i32,
                    b_i,
                    VOCAB as i32,
                    d_descs.as_ptr(),
                    d_pen_ids.as_ptr() as *const i32,
                    d_pen_cnts.as_ptr() as *const u16,
                    params_ptr,
                    stream.raw(),
                ))
                .unwrap();
            }
            let mut ids_fus = vec![0i32; b];
            unsafe {
                d_out_fus
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(ids_fus.as_mut_ptr() as *mut u8, b * 4),
                        &stream,
                    )
                    .unwrap();
            }
            if b == 1 {
                let mut logits_fus_b = vec![0u8; VOCAB * 4];
                d_logits
                    .copy_to_host_async(&mut logits_fus_b, &stream)
                    .unwrap();
                stream.sync().unwrap();
                assert_eq!(
                    logits_ref_b, logits_fus_b,
                    "in-place penalized logits must be BIT-EXACT ({mode_name})"
                );
            } else {
                stream.sync().unwrap();
            }
            assert_eq!(
                ids_ref, ids_fus,
                "out_ids must be BIT-EXACT at B={b} mode={mode_name}"
            );

            // CUDA Graph replay parity on B=1,16,64 (neutral desc on replay or re-verify idempotency)
            if mode_name == "sampled_topkp" {
                let guard = StreamCaptureGuard::begin(&stream).unwrap();
                unsafe {
                    check(ffi::barbatos_apply_penalties_and_argmax_part_f32(
                        d_logits.as_mut_ptr() as *mut f32,
                        d_out_fus.as_mut_ptr() as *mut i32,
                        b_i,
                        VOCAB as i32,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        params_ptr,
                        stream.raw(),
                    ))
                    .unwrap();
                }
                let gexec = guard.finish().unwrap();
                gexec.launch(&stream).unwrap();
                let mut g1 = vec![0i32; b];
                unsafe {
                    d_out_fus
                        .copy_to_host_async(
                            std::slice::from_raw_parts_mut(g1.as_mut_ptr() as *mut u8, b * 4),
                            &stream,
                        )
                        .unwrap();
                }
                stream.sync().unwrap();
                gexec.launch(&stream).unwrap();
                let mut g2 = vec![0i32; b];
                unsafe {
                    d_out_fus
                        .copy_to_host_async(
                            std::slice::from_raw_parts_mut(g2.as_mut_ptr() as *mut u8, b * 4),
                            &stream,
                        )
                        .unwrap();
                }
                stream.sync().unwrap();
                assert_eq!(g1, g2, "CUDA Graph replay mismatch at B={b}");
            }
        }

        // GPU-event µs benchmark: unfused vs fused (greedy_topkp + sampled_topkp with active penalties!)
        // Use bench penalty descriptors that keep the 16 planted top spikes intact across 20 unrolled
        // graph iterations (so min_p candidate count stays realistic instead of collapsing to 65k noise).
        let mut b_pen_ids_h = pen_ids_h.clone();
        for r in 0..b {
            for i in 0..16 {
                // Shift the first 16 penalized tokens off the planted spikes for steady-state unrolled bench.
                b_pen_ids_h[r * PEN_PER_ROW + i] = ((r * 3877 + i * 15493 + 18) % VOCAB) as i32;
            }
        }
        unsafe {
            d_pen_ids
                .copy_from_host_async(
                    std::slice::from_raw_parts(
                        b_pen_ids_h.as_ptr() as *const u8,
                        b * PEN_PER_ROW * 4,
                    ),
                    &stream,
                )
                .unwrap();
        }
        for &(label, inv_temp) in &[("greedy", 0.0f32), ("sampled_topkp", 1.0f32 / 0.7)] {
            let p = SampleTopKpParamsGpu {
                inv_temp,
                min_p: 0.05,
                top_p: 0.9,
                top_k: 40,
                seed: 0x12345678,
                per_row: 0,
                _pad: 0,
            };
            unsafe {
                d_params
                    .copy_from_host_async(
                        std::slice::from_raw_parts(
                            &p as *const SampleTopKpParamsGpu as *const u8,
                            std::mem::size_of::<SampleTopKpParamsGpu>(),
                        ),
                        &stream,
                    )
                    .unwrap();
            }

            let p_logits = d_logits.as_mut_ptr() as *mut f32;
            let p_descs = d_descs.as_ptr();
            let p_pen_ids = d_pen_ids.as_ptr() as *const i32;
            let p_pen_cnts = d_pen_cnts.as_ptr() as *const u16;
            let p_params = d_params.as_ptr();
            let p_out_ref = d_out_ref.as_mut_ptr() as *mut i32;
            let p_out_fus = d_out_fus.as_mut_ptr() as *mut i32;

            d_logits
                .copy_from_host_async(f32_as_bytes(&logits_h[..b * VOCAB]), &stream)
                .unwrap();
            stream.sync().unwrap();
            let unfused_us = bench_graph_event_us(&stream, 20, 5, |st| unsafe {
                check(ffi::barbatos_apply_penalties_f32(
                    p_logits,
                    b_i,
                    VOCAB as i32,
                    p_descs,
                    p_pen_ids,
                    p_pen_cnts,
                    st.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_sample_topkp_f32(
                    p_logits,
                    p_out_ref,
                    b_i,
                    VOCAB as i32,
                    p_params,
                    st.raw(),
                ))
                .unwrap();
            });
            d_logits
                .copy_from_host_async(f32_as_bytes(&logits_h[..b * VOCAB]), &stream)
                .unwrap();
            stream.sync().unwrap();
            let fused_us = bench_graph_event_us(&stream, 20, 5, |st| unsafe {
                check(ffi::barbatos_apply_penalties_and_argmax_part_f32(
                    p_logits,
                    p_out_fus,
                    b_i,
                    VOCAB as i32,
                    p_descs,
                    p_pen_ids,
                    p_pen_cnts,
                    p_params,
                    st.raw(),
                ))
                .unwrap();
            });
            println!(
                "  B={b:>2} ({label:<13}): BIT-EXACT | unfused={unfused_us:.1}us -> fused={fused_us:.1}us ({:.2}x)",
                unfused_us / fused_us
            );
        }
        // Restore original pen_ids for next B's bit-exact parity checks!
        unsafe {
            d_pen_ids
                .copy_from_host_async(
                    std::slice::from_raw_parts(
                        pen_ids_h.as_ptr() as *const u8,
                        MAX_B * PEN_PER_ROW * 4,
                    ),
                    &stream,
                )
                .unwrap();
        }
    }

    // Small-vocab (< 8192) single-CTA fallback bit-exactness check
    const SMALL_V: usize = 1024;
    let small_logits: Vec<f32> = (0..4 * SMALL_V).map(|_| lcg_f32(&mut rng, 3.0)).collect();
    let mut d_small = DeviceBuf::alloc(4 * SMALL_V * 4).unwrap();
    let mut small_descs = [LogitPenaltyDescGpu::default(); 4];
    let mut small_ids = vec![0i32; 4 * 16];
    let mut small_cnts = [0u16; 4 * 16];
    for r in 0..4 {
        small_descs[r] = LogitPenaltyDescGpu {
            presence_penalty: 0.5,
            frequency_penalty: 0.2,
            repetition_penalty: 1.15,
            n_entries: 16,
            entry_offset: (r * 16) as i32,
            has_bans: 1,
            _pad1: 0,
            _pad2: 0,
        };
        for i in 0..16 {
            small_ids[r * 16 + i] = ((r * 37 + i * 53) % SMALL_V) as i32;
            small_cnts[r * 16 + i] = if i == 0 { 0xFFFF } else { 2 };
        }
    }
    unsafe {
        d_descs
            .copy_from_host_async(
                std::slice::from_raw_parts(
                    small_descs.as_ptr() as *const u8,
                    4 * std::mem::size_of::<LogitPenaltyDescGpu>(),
                ),
                &stream,
            )
            .unwrap();
        d_pen_ids
            .copy_from_host_async(
                std::slice::from_raw_parts(small_ids.as_ptr() as *const u8, 4 * 16 * 4),
                &stream,
            )
            .unwrap();
        d_pen_cnts
            .copy_from_host_async(
                std::slice::from_raw_parts(small_cnts.as_ptr() as *const u8, 4 * 16 * 2),
                &stream,
            )
            .unwrap();
    }
    d_small
        .copy_from_host_async(f32_as_bytes(&small_logits), &stream)
        .unwrap();
    unsafe {
        check(ffi::barbatos_apply_penalties_f32(
            d_small.as_mut_ptr() as *mut f32,
            4,
            SMALL_V as i32,
            d_descs.as_ptr(),
            d_pen_ids.as_ptr() as *const i32,
            d_pen_cnts.as_ptr() as *const u16,
            stream.raw(),
        ))
        .unwrap();
        check(ffi::barbatos_argmax_f32(
            d_small.as_ptr() as *const f32,
            d_out_ref.as_mut_ptr() as *mut i32,
            4,
            SMALL_V as i32,
            stream.raw(),
        ))
        .unwrap();
    }
    let mut s_ref = [0i32; 4];
    unsafe {
        d_out_ref
            .copy_to_host_async(
                std::slice::from_raw_parts_mut(s_ref.as_mut_ptr() as *mut u8, 16),
                &stream,
            )
            .unwrap();
    }
    stream.sync().unwrap();

    d_small
        .copy_from_host_async(f32_as_bytes(&small_logits), &stream)
        .unwrap();
    unsafe {
        check(ffi::barbatos_apply_penalties_and_argmax_part_f32(
            d_small.as_mut_ptr() as *mut f32,
            d_out_fus.as_mut_ptr() as *mut i32,
            4,
            SMALL_V as i32,
            d_descs.as_ptr(),
            d_pen_ids.as_ptr() as *const i32,
            d_pen_cnts.as_ptr() as *const u16,
            std::ptr::null(),
            stream.raw(),
        ))
        .unwrap();
    }
    let mut s_fus = [0i32; 4];
    unsafe {
        d_out_fus
            .copy_to_host_async(
                std::slice::from_raw_parts_mut(s_fus.as_mut_ptr() as *mut u8, 16),
                &stream,
            )
            .unwrap();
    }
    stream.sync().unwrap();
    assert_eq!(s_ref, s_fus, "small-vocab fallback must be BIT-EXACT");
}
