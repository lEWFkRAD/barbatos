//! Hardware parity, CUDA Graph replay, invalid-shape, and GPU-event microbenchmark
//! verification for Barbatos DFlash2 Drafter Turbo kernels:
//!   1. FP16 Tensor Core `m16n8k16` GQA-8 DFlash2 block attention vs scalar FP32 reference
//!      across `B = 1, 4, 8, 16` and `ctx = 512, 2048` (including sliding-window boundary,
//!      post-reset `lo > 0`, ring wraparound, CUDA Graph replay `0.0e0` diff, and invalid shapes).
//!   2. Bit-exact (`0.0e0`) Layer-4 dead-row prune (`out_rows_per_blk = n_drafts + 1` +
//!      strided `conv2_post` / `conv2_pre`) vs full 8-row pass.
//!   3. General O(1) inverse-mapped draft logit penalties (`barbatos_qdf2_apply_penalties_invmap_f32`)
//!      and compact draft head row gather (`gather_q8_soa_rows` / `gather_nvfp4_rows`).
//!   4. NVFP4 dense GEMM with `in_dim = 10240` (`fc.weight` shape `[2048, 10240]`) at rows=1, 8, 32.
//!
//! VRAM budget: < 85 MiB peak (safe to run alongside live production service).
//! Run with:
//!   `LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64 cargo test -p barbatos-cuda-sys --test verify_drafter_turbo -- --test-threads=1 --nocapture`

#![cfg(not(target_os = "macos"))]

mod common;

use barbatos_cuda_sys::*;
use common::{bytes_as_f32, f32_as_bytes};

const BLK: usize = 8;
const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HDIM: usize = 128;
const WIDTH: usize = 2048;
const DYN: usize = 512;
const CAP: usize = 4096;
const WINDOW: usize = 2048;

fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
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

fn u16_as_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
}

fn i32_as_bytes(s: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

fn u64_as_bytes(s: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 8) }
}

fn dequant_smem_q8_1(buf: &[u8]) -> Vec<f32> {
    assert_eq!(buf.len() % 48, 0);
    let n_blks = buf.len() / 48;
    let mut out = Vec::with_capacity(n_blks * 32);
    for blk in 0..n_blks {
        let b = &buf[blk * 48..(blk + 1) * 48];
        let d = f32::from_le_bytes([b[32], b[33], b[34], b[35]]);
        for &byte in b.iter().take(32) {
            out.push((byte as i8) as f32 * d);
        }
    }
    out
}

fn diff_metrics(a: &[f32], b: &[f32]) -> (f32, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value: {x} vs {y}"
        );
        max_abs = max_abs.max((x - y).abs());
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (max_abs, cos)
}

fn det_val(seed: usize, scale: f32) -> f32 {
    let mut x = (seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    let u = ((x >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
    (u * 2.0 - 1.0) * scale
}

#[test]
fn tc_gqa8_attn_parity_graph_invalid_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    // Allocate 16 KV rings once (16 * 2 * 2 MiB = 64 MiB total VRAM!)
    const MAX_B: usize = 16;
    let ring_elems = CAP * KV_HEADS * HDIM;
    let ring_bytes = ring_elems * 2;
    let mut k_rings: Vec<DeviceBuf> = Vec::with_capacity(MAX_B);
    let mut v_rings: Vec<DeviceBuf> = Vec::with_capacity(MAX_B);

    // Build two deterministic FP16 templates and vary slightly per lane via offset rotation.
    let k_host: Vec<u16> = (0..ring_elems)
        .map(|i| f32_to_f16(det_val(i + 17, 0.75)))
        .collect();
    let v_host: Vec<u16> = (0..ring_elems)
        .map(|i| f32_to_f16(det_val(i + 99_991, 0.50)))
        .collect();
    for b in 0..MAX_B {
        let mut kr = DeviceBuf::alloc(ring_bytes).unwrap();
        let mut vr = DeviceBuf::alloc(ring_bytes).unwrap();
        // Shift starting position per lane so every lane has distinct KV data without allocating 64 MiB on host.
        let shift = (b * 257 * KV_HEADS * HDIM) % ring_elems;
        let split_b = (ring_elems - shift) * 2;
        kr.copy_range_h2d_async(0, u16_as_bytes(&k_host[shift..]), &stream)
            .unwrap();
        if shift > 0 {
            kr.copy_range_h2d_async(split_b, u16_as_bytes(&k_host[..shift]), &stream)
                .unwrap();
        }
        vr.copy_range_h2d_async(0, u16_as_bytes(&v_host[shift..]), &stream)
            .unwrap();
        if shift > 0 {
            vr.copy_range_h2d_async(split_b, u16_as_bytes(&v_host[..shift]), &stream)
                .unwrap();
        }
        k_rings.push(kr);
        v_rings.push(vr);
    }

    let q_host: Vec<f32> = (0..MAX_B * BLK * HEADS * HDIM)
        .map(|i| det_val(i + 777_777, 1.25))
        .collect();
    let mut d_q = DeviceBuf::alloc(q_host.len() * 4).unwrap();
    d_q.copy_from_host_async(f32_as_bytes(&q_host), &stream)
        .unwrap();

    let mut d_meta = DeviceBuf::alloc(MAX_B * 3 * 4).unwrap();
    let mut d_k_ptrs = DeviceBuf::alloc(MAX_B * 8).unwrap();
    let mut d_v_ptrs = DeviceBuf::alloc(MAX_B * 8).unwrap();
    let out_bytes = MAX_B * BLK * HEADS * 4 * 48;
    let mut d_out_scalar = DeviceBuf::alloc(out_bytes).unwrap();
    let mut d_out_tc = DeviceBuf::alloc(out_bytes).unwrap();
    let mut d_out_tc_graph = DeviceBuf::alloc(out_bytes).unwrap();

    let k_ptr_vec: Vec<u64> = k_rings.iter().map(|b| b.as_ptr() as u64).collect();
    let v_ptr_vec: Vec<u64> = v_rings.iter().map(|b| b.as_ptr() as u64).collect();
    d_k_ptrs
        .copy_from_host_async(u64_as_bytes(&k_ptr_vec), &stream)
        .unwrap();
    d_v_ptrs
        .copy_from_host_async(u64_as_bytes(&v_ptr_vec), &stream)
        .unwrap();
    stream.sync().unwrap();

    // ---- 1. Invalid-shape rejection checks ----
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_block_attn_q8_tc_batch(
                d_q.as_ptr() as *const f32,
                d_k_ptrs.as_ptr() as *const u64,
                d_v_ptrs.as_ptr() as *const u64,
                d_meta.as_ptr() as *const i32,
                0,
                CAP as i32,
                WINDOW as i32,
                8,
                d_out_tc.as_mut_ptr(),
                stream.raw(),
            )
        },
        0,
        "batch=0 must fail"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_block_attn_q8_tc_batch(
                d_q.as_ptr() as *const f32,
                d_k_ptrs.as_ptr() as *const u64,
                d_v_ptrs.as_ptr() as *const u64,
                d_meta.as_ptr() as *const i32,
                25,
                CAP as i32,
                WINDOW as i32,
                8,
                d_out_tc.as_mut_ptr(),
                stream.raw(),
            )
        },
        0,
        "batch=25 > 24 must fail"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_block_attn_q8_tc_batch(
                d_q.as_ptr() as *const f32,
                d_k_ptrs.as_ptr() as *const u64,
                d_v_ptrs.as_ptr() as *const u64,
                d_meta.as_ptr() as *const i32,
                4,
                CAP as i32,
                WINDOW as i32,
                0,
                d_out_tc.as_mut_ptr(),
                stream.raw(),
            )
        },
        0,
        "out_rows_per_blk=0 must fail"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_block_attn_q8_tc_batch(
                d_q.as_ptr() as *const f32,
                d_k_ptrs.as_ptr() as *const u64,
                d_v_ptrs.as_ptr() as *const u64,
                d_meta.as_ptr() as *const i32,
                4,
                CAP as i32,
                WINDOW as i32,
                9,
                d_out_tc.as_mut_ptr(),
                stream.raw(),
            )
        },
        0,
        "out_rows_per_blk=9 > 8 must fail"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_block_attn_q8_tc_batch(
                d_q.as_ptr() as *const f32,
                d_k_ptrs.as_ptr() as *const u64,
                d_v_ptrs.as_ptr() as *const u64,
                d_meta.as_ptr() as *const i32,
                4,
                3000, // non-power-of-two cap
                WINDOW as i32,
                8,
                d_out_tc.as_mut_ptr(),
                stream.raw(),
            )
        },
        0,
        "non-power-of-two cap must fail"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_block_attn_q8_tc_batch(
                std::ptr::null(),
                d_k_ptrs.as_ptr() as *const u64,
                d_v_ptrs.as_ptr() as *const u64,
                d_meta.as_ptr() as *const i32,
                4,
                CAP as i32,
                WINDOW as i32,
                8,
                d_out_tc.as_mut_ptr(),
                stream.raw(),
            )
        },
        0,
        "null q_rot must fail"
    );

    // ---- 2. Edge-case parity: short ctx, sliding-window boundary, post-reset lo>0, ring wraparound ----
    {
        let edge_b = 4usize;
        // Lane 0: short ctx (pos0=13, lo=0)
        // Lane 1: exact sliding-window boundary (pos0=2047, lo=0 -> row 0 starts at 0, rows 1..7 slide!)
        // Lane 2: post-reset block_win (pos0=5120, lo=4900 -> wraparound across 4096 boundary!)
        // Lane 3: full sliding window past wraparound (pos0=6500, lo=2410 -> k_lo_r slides per row!)
        let meta_edge: [i32; 12] = [0, 13, 0, 0, 2047, 0, 0, 5120, 4900, 0, 6500, 2410];
        d_meta
            .copy_range_h2d_async(0, i32_as_bytes(&meta_edge), &stream)
            .unwrap();
        let active_bytes = edge_b * BLK * HEADS * 4 * 48;
        check(unsafe {
            ffi::barbatos_qdf2_block_attn_q8_batch(
                d_q.as_ptr() as *const f32,
                d_k_ptrs.as_ptr() as *const u64,
                d_v_ptrs.as_ptr() as *const u64,
                d_meta.as_ptr() as *const i32,
                edge_b as i32,
                CAP as i32,
                WINDOW as i32,
                d_out_scalar.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qdf2_block_attn_q8_tc_batch(
                d_q.as_ptr() as *const f32,
                d_k_ptrs.as_ptr() as *const u64,
                d_v_ptrs.as_ptr() as *const u64,
                d_meta.as_ptr() as *const i32,
                edge_b as i32,
                CAP as i32,
                WINDOW as i32,
                8,
                d_out_tc.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        let mut h_sc = vec![0u8; active_bytes];
        let mut h_tc = vec![0u8; active_bytes];
        d_out_scalar
            .copy_range_d2h_async(0, &mut h_sc, &stream)
            .unwrap();
        d_out_tc
            .copy_range_d2h_async(0, &mut h_tc, &stream)
            .unwrap();
        stream.sync().unwrap();
        let v_sc = dequant_smem_q8_1(&h_sc);
        let v_tc = dequant_smem_q8_1(&h_tc);
        let (max_err, cos) = diff_metrics(&v_sc, &v_tc);
        eprintln!(
            "[EDGE] B=4 (short/boundary/block_win/wrap): max_abs_err={max_err:.6e}, cos={cos:.7}"
        );
        assert!(max_err < 2e-3, "edge max_abs_err={max_err} >= 2e-3");
        assert!(cos >= 0.9999, "edge cos={cos} < 0.9999");
    }

    // ---- 3. Parity + CUDA Graph replay 0.0e0 diff + GPU-event us benchmark across B=1,4,8,16 x ctx=512,2048 ----
    let ev0 = CudaEvent::new().unwrap();
    let ev1 = CudaEvent::new().unwrap();
    let warmup = 15;
    let iters = 100;

    for &ctx in &[512usize, 2048usize] {
        for &b in &[1usize, 4, 8, 16] {
            let mut meta_h = vec![0i32; b * 3];
            for bi in 0..b {
                meta_h[bi * 3] = 0;
                // Slightly stagger pos0 across lanes around ctx so sliding-window boundary is exercised at ctx=2048!
                meta_h[bi * 3 + 1] = (ctx + (bi % 4)) as i32;
                meta_h[bi * 3 + 2] = 0;
            }
            d_meta
                .copy_range_h2d_async(0, i32_as_bytes(&meta_h), &stream)
                .unwrap();
            let active_bytes = b * BLK * HEADS * 4 * 48;

            // Eager scalar vs eager TC parity
            check(unsafe {
                ffi::barbatos_qdf2_block_attn_q8_batch(
                    d_q.as_ptr() as *const f32,
                    d_k_ptrs.as_ptr() as *const u64,
                    d_v_ptrs.as_ptr() as *const u64,
                    d_meta.as_ptr() as *const i32,
                    b as i32,
                    CAP as i32,
                    WINDOW as i32,
                    d_out_scalar.as_mut_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qdf2_block_attn_q8_tc_batch(
                    d_q.as_ptr() as *const f32,
                    d_k_ptrs.as_ptr() as *const u64,
                    d_v_ptrs.as_ptr() as *const u64,
                    d_meta.as_ptr() as *const i32,
                    b as i32,
                    CAP as i32,
                    WINDOW as i32,
                    8,
                    d_out_tc.as_mut_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();

            // CUDA Graph capture + replay parity (must be 0.0e0 bit-exact!)
            d_out_tc_graph.zero_async(&stream).unwrap();
            stream.sync().unwrap();
            CudaGraphExec::begin_capture(&stream).unwrap();
            check(unsafe {
                ffi::barbatos_qdf2_block_attn_q8_tc_batch(
                    d_q.as_ptr() as *const f32,
                    d_k_ptrs.as_ptr() as *const u64,
                    d_v_ptrs.as_ptr() as *const u64,
                    d_meta.as_ptr() as *const i32,
                    b as i32,
                    CAP as i32,
                    WINDOW as i32,
                    8,
                    d_out_tc_graph.as_mut_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();
            let graph = CudaGraphExec::end_capture(&stream).unwrap();
            graph.launch(&stream).unwrap();

            let mut h_sc = vec![0u8; active_bytes];
            let mut h_tc = vec![0u8; active_bytes];
            let mut h_gr = vec![0u8; active_bytes];
            d_out_scalar
                .copy_range_d2h_async(0, &mut h_sc, &stream)
                .unwrap();
            d_out_tc
                .copy_range_d2h_async(0, &mut h_tc, &stream)
                .unwrap();
            d_out_tc_graph
                .copy_range_d2h_async(0, &mut h_gr, &stream)
                .unwrap();
            stream.sync().unwrap();

            let v_sc = dequant_smem_q8_1(&h_sc);
            let v_tc = dequant_smem_q8_1(&h_tc);
            let v_gr = dequant_smem_q8_1(&h_gr);
            let (max_err, cos) = diff_metrics(&v_sc, &v_tc);
            let (gr_err, _) = diff_metrics(&v_tc, &v_gr);
            assert!(
                max_err < 2e-3,
                "B={b} ctx={ctx} max_abs_err={max_err} >= 2e-3"
            );
            assert!(cos >= 0.9999, "B={b} ctx={ctx} cos={cos} < 0.9999");
            assert_eq!(
                gr_err, 0.0,
                "B={b} ctx={ctx} CUDA Graph replay diff={gr_err} != 0.0"
            );

            // Benchmark scalar vs TC (GPU events)
            for _ in 0..warmup {
                check(unsafe {
                    ffi::barbatos_qdf2_block_attn_q8_batch(
                        d_q.as_ptr() as *const f32,
                        d_k_ptrs.as_ptr() as *const u64,
                        d_v_ptrs.as_ptr() as *const u64,
                        d_meta.as_ptr() as *const i32,
                        b as i32,
                        CAP as i32,
                        WINDOW as i32,
                        d_out_scalar.as_mut_ptr(),
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            ev0.record(&stream).unwrap();
            for _ in 0..iters {
                check(unsafe {
                    ffi::barbatos_qdf2_block_attn_q8_batch(
                        d_q.as_ptr() as *const f32,
                        d_k_ptrs.as_ptr() as *const u64,
                        d_v_ptrs.as_ptr() as *const u64,
                        d_meta.as_ptr() as *const i32,
                        b as i32,
                        CAP as i32,
                        WINDOW as i32,
                        d_out_scalar.as_mut_ptr(),
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            ev1.record(&stream).unwrap();
            stream.sync().unwrap();
            let scalar_us = ev0.elapsed_ms(&ev1).unwrap() * 1000.0 / iters as f32;

            for _ in 0..warmup {
                check(unsafe {
                    ffi::barbatos_qdf2_block_attn_q8_tc_batch(
                        d_q.as_ptr() as *const f32,
                        d_k_ptrs.as_ptr() as *const u64,
                        d_v_ptrs.as_ptr() as *const u64,
                        d_meta.as_ptr() as *const i32,
                        b as i32,
                        CAP as i32,
                        WINDOW as i32,
                        8,
                        d_out_tc.as_mut_ptr(),
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            ev0.record(&stream).unwrap();
            for _ in 0..iters {
                check(unsafe {
                    ffi::barbatos_qdf2_block_attn_q8_tc_batch(
                        d_q.as_ptr() as *const f32,
                        d_k_ptrs.as_ptr() as *const u64,
                        d_v_ptrs.as_ptr() as *const u64,
                        d_meta.as_ptr() as *const i32,
                        b as i32,
                        CAP as i32,
                        WINDOW as i32,
                        8,
                        d_out_tc.as_mut_ptr(),
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            ev1.record(&stream).unwrap();
            stream.sync().unwrap();
            let tc_us = ev0.elapsed_ms(&ev1).unwrap() * 1000.0 / iters as f32;
            let speedup = scalar_us / tc_us;
            eprintln!(
                "[ATTN] ctx={ctx:4} B={b:2}: scalar={scalar_us:6.1} us  tc={tc_us:6.1} us  speedup={speedup:.2}x  max_err={max_err:.5e}  cos={cos:.7}  graph_diff={gr_err:.1e}"
            );
        }
    }
}

#[test]
fn layer4_dead_row_prune_is_bit_exact() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const MAX_B: usize = 16;
    let eps = 1e-6f32;

    let x_init: Vec<f32> = (0..MAX_B * BLK * WIDTH)
        .map(|i| det_val(i + 101, 0.9))
        .collect();
    let z_attn_full: Vec<f32> = (0..MAX_B * BLK * WIDTH)
        .map(|i| det_val(i + 202, 0.8))
        .collect();
    let dyn_a_full: Vec<f32> = (0..MAX_B * BLK * DYN)
        .map(|i| det_val(i + 303, 0.3))
        .collect();
    let base_a: Vec<f32> = (0..4 * WIDTH).map(|i| det_val(i + 404, 0.25)).collect();
    let post_norm: Vec<f32> = (0..WIDTH).map(|i| 0.8 + 0.0002 * i as f32).collect();
    let dyn_f_full: Vec<f32> = (0..MAX_B * BLK * DYN)
        .map(|i| det_val(i + 505, 0.35))
        .collect();
    let base_f: Vec<f32> = (0..4 * WIDTH).map(|i| det_val(i + 606, 0.2)).collect();
    let z_mlp_full: Vec<f32> = (0..MAX_B * BLK * WIDTH)
        .map(|i| det_val(i + 707, 0.7))
        .collect();
    let final_norm: Vec<f32> = (0..WIDTH).map(|i| 1.1 - 0.0001 * i as f32).collect();

    let mut d_base_a = DeviceBuf::alloc(base_a.len() * 4).unwrap();
    let mut d_post_norm = DeviceBuf::alloc(post_norm.len() * 4).unwrap();
    let mut d_base_f = DeviceBuf::alloc(base_f.len() * 4).unwrap();
    let mut d_final_norm = DeviceBuf::alloc(final_norm.len() * 4).unwrap();
    d_base_a
        .copy_from_host_async(f32_as_bytes(&base_a), &stream)
        .unwrap();
    d_post_norm
        .copy_from_host_async(f32_as_bytes(&post_norm), &stream)
        .unwrap();
    d_base_f
        .copy_from_host_async(f32_as_bytes(&base_f), &stream)
        .unwrap();
    d_final_norm
        .copy_from_host_async(f32_as_bytes(&final_norm), &stream)
        .unwrap();

    let mut d_x_full = DeviceBuf::alloc(x_init.len() * 4).unwrap();
    let mut d_x_prune = DeviceBuf::alloc(x_init.len() * 4).unwrap();
    let mut d_xn_full = DeviceBuf::alloc(x_init.len() * 4).unwrap();
    let mut d_xn_prune = DeviceBuf::alloc(x_init.len() * 4).unwrap();
    let mut d_z_attn = DeviceBuf::alloc(z_attn_full.len() * 4).unwrap();
    let mut d_z_attn_p = DeviceBuf::alloc(z_attn_full.len() * 4).unwrap();
    let mut d_dyn_a = DeviceBuf::alloc(dyn_a_full.len() * 4).unwrap();
    let mut d_dyn_f = DeviceBuf::alloc(dyn_f_full.len() * 4).unwrap();
    let mut d_dyn_f_p = DeviceBuf::alloc(dyn_f_full.len() * 4).unwrap();
    let mut d_z_mlp = DeviceBuf::alloc(z_mlp_full.len() * 4).unwrap();
    let mut d_z_mlp_p = DeviceBuf::alloc(z_mlp_full.len() * 4).unwrap();
    let mut d_q8_full = DeviceBuf::alloc(MAX_B * BLK * 64 * 48).unwrap();
    let mut d_q8_prune = DeviceBuf::alloc(MAX_B * BLK * 64 * 48).unwrap();
    let mut d_hd_full = DeviceBuf::alloc(MAX_B * 7 * WIDTH * 4).unwrap();
    let mut d_hd_prune = DeviceBuf::alloc(MAX_B * 7 * WIDTH * 4).unwrap();

    // Invalid shape checks on strided conv2 kernels
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_conv2_pre_q8_strided(
                d_xn_prune.as_ptr() as *const f32,
                d_dyn_f_p.as_ptr() as *const f32,
                d_base_f.as_ptr() as *const f32,
                4,
                0,
                d_q8_prune.as_mut_ptr(),
                stream.raw(),
            )
        },
        0
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_conv2_post_add_norm_q8_strided(
                d_z_attn_p.as_ptr() as *const f32,
                d_dyn_a.as_ptr() as *const f32,
                d_base_a.as_ptr() as *const f32,
                d_x_prune.as_mut_ptr() as *mut f32,
                d_post_norm.as_ptr() as *const f32,
                eps,
                4,
                5,
                4, // dyn_stride < rows_per_blk must fail
                d_xn_prune.as_mut_ptr() as *mut f32,
                d_q8_prune.as_mut_ptr(),
                stream.raw(),
            )
        },
        0
    );

    for &(b, n_drafts) in &[(1usize, 1usize), (1, 5), (4, 3), (8, 3), (12, 2), (16, 1)] {
        let r_act = n_drafts + 1;
        let full_rows = b * BLK;
        let act_rows = b * r_act;

        // Pack active rows [b, 0..r_act] for pruned inputs
        let mut z_attn_pack = vec![0.0f32; act_rows * WIDTH];
        let mut dyn_f_pack = vec![0.0f32; act_rows * DYN];
        let mut z_mlp_pack = vec![0.0f32; act_rows * WIDTH];
        for bi in 0..b {
            for t in 0..r_act {
                let src_r = bi * BLK + t;
                let dst_r = bi * r_act + t;
                z_attn_pack[dst_r * WIDTH..(dst_r + 1) * WIDTH]
                    .copy_from_slice(&z_attn_full[src_r * WIDTH..(src_r + 1) * WIDTH]);
                dyn_f_pack[dst_r * DYN..(dst_r + 1) * DYN]
                    .copy_from_slice(&dyn_f_full[src_r * DYN..(src_r + 1) * DYN]);
                z_mlp_pack[dst_r * WIDTH..(dst_r + 1) * WIDTH]
                    .copy_from_slice(&z_mlp_full[src_r * WIDTH..(src_r + 1) * WIDTH]);
            }
        }

        d_x_full
            .copy_range_h2d_async(0, f32_as_bytes(&x_init[..full_rows * WIDTH]), &stream)
            .unwrap();
        d_x_prune
            .copy_range_h2d_async(0, f32_as_bytes(&x_init[..full_rows * WIDTH]), &stream)
            .unwrap();
        d_z_attn
            .copy_range_h2d_async(0, f32_as_bytes(&z_attn_full[..full_rows * WIDTH]), &stream)
            .unwrap();
        d_z_attn_p
            .copy_range_h2d_async(0, f32_as_bytes(&z_attn_pack), &stream)
            .unwrap();
        d_dyn_a
            .copy_range_h2d_async(0, f32_as_bytes(&dyn_a_full[..full_rows * DYN]), &stream)
            .unwrap();
        d_dyn_f
            .copy_range_h2d_async(0, f32_as_bytes(&dyn_f_full[..full_rows * DYN]), &stream)
            .unwrap();
        d_dyn_f_p
            .copy_range_h2d_async(0, f32_as_bytes(&dyn_f_pack), &stream)
            .unwrap();
        d_z_mlp
            .copy_range_h2d_async(0, f32_as_bytes(&z_mlp_full[..full_rows * WIDTH]), &stream)
            .unwrap();
        d_z_mlp_p
            .copy_range_h2d_async(0, f32_as_bytes(&z_mlp_pack), &stream)
            .unwrap();

        // Full 8-row Layer-4 pass
        check(unsafe {
            ffi::barbatos_qdf2_conv2_post_add_norm_q8_batch(
                d_z_attn.as_ptr() as *const f32,
                d_dyn_a.as_ptr() as *const f32,
                d_base_a.as_ptr() as *const f32,
                d_x_full.as_mut_ptr() as *mut f32,
                d_post_norm.as_ptr() as *const f32,
                eps,
                b as i32,
                d_xn_full.as_mut_ptr() as *mut f32,
                d_q8_full.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qdf2_conv2_pre_q8_batch(
                d_xn_full.as_ptr() as *const f32,
                d_dyn_f.as_ptr() as *const f32,
                d_base_f.as_ptr() as *const f32,
                b as i32,
                d_q8_full.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qdf2_conv2_post_add_norm_q8_batch(
                d_z_mlp.as_ptr() as *const f32,
                d_dyn_f.as_ptr() as *const f32,
                d_base_f.as_ptr() as *const f32,
                d_x_full.as_mut_ptr() as *mut f32,
                std::ptr::null(),
                eps,
                b as i32,
                d_xn_full.as_mut_ptr() as *mut f32,
                d_q8_full.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qdf2_norm_draft_rows_batch(
                d_x_full.as_ptr() as *const f32,
                d_final_norm.as_ptr() as *const f32,
                eps,
                b as i32,
                n_drafts as i32,
                d_hd_full.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                stream.raw(),
            )
        })
        .unwrap();

        // Pruned (n_drafts + 1)-row Layer-4 pass
        check(unsafe {
            ffi::barbatos_qdf2_conv2_post_add_norm_q8_strided(
                d_z_attn_p.as_ptr() as *const f32,
                d_dyn_a.as_ptr() as *const f32,
                d_base_a.as_ptr() as *const f32,
                d_x_prune.as_mut_ptr() as *mut f32,
                d_post_norm.as_ptr() as *const f32,
                eps,
                b as i32,
                r_act as i32,
                BLK as i32, // dyn_a has full 8-row stride!
                d_xn_prune.as_mut_ptr() as *mut f32,
                d_q8_prune.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qdf2_conv2_pre_q8_strided(
                d_xn_prune.as_ptr() as *const f32,
                d_dyn_f_p.as_ptr() as *const f32,
                d_base_f.as_ptr() as *const f32,
                b as i32,
                r_act as i32,
                d_q8_prune.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qdf2_conv2_post_add_norm_q8_strided(
                d_z_mlp_p.as_ptr() as *const f32,
                d_dyn_f_p.as_ptr() as *const f32,
                d_base_f.as_ptr() as *const f32,
                d_x_prune.as_mut_ptr() as *mut f32,
                std::ptr::null(),
                eps,
                b as i32,
                r_act as i32,
                r_act as i32, // dyn_f has pruned stride!
                d_xn_prune.as_mut_ptr() as *mut f32,
                d_q8_prune.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qdf2_norm_draft_rows_batch(
                d_x_prune.as_ptr() as *const f32,
                d_final_norm.as_ptr() as *const f32,
                eps,
                b as i32,
                n_drafts as i32,
                d_hd_prune.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                stream.raw(),
            )
        })
        .unwrap();

        let hd_bytes = b * n_drafts * WIDTH * 4;
        let mut h_full = vec![0u8; hd_bytes];
        let mut h_prune = vec![0u8; hd_bytes];
        let mut h_q8_f = vec![0u8; full_rows * 64 * 48];
        let mut h_q8_p = vec![0u8; act_rows * 64 * 48];
        d_hd_full
            .copy_range_d2h_async(0, &mut h_full, &stream)
            .unwrap();
        d_hd_prune
            .copy_range_d2h_async(0, &mut h_prune, &stream)
            .unwrap();
        d_q8_full
            .copy_range_d2h_async(0, &mut h_q8_f, &stream)
            .unwrap();
        d_q8_prune
            .copy_range_d2h_async(0, &mut h_q8_p, &stream)
            .unwrap();
        stream.sync().unwrap();

        let f_full = bytes_as_f32(&h_full);
        let f_prune = bytes_as_f32(&h_prune);
        for (i, (&a, &c)) in f_full.iter().zip(f_prune.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                c.to_bits(),
                "L4 prune hd mismatch at B={b} n_drafts={n_drafts} idx={i}: {a} vs {c}"
            );
        }
        // Also verify conv2_pre Q8_1 active rows are bit-exact on payload + scale!
        let row_q8_bytes = 64 * 48;
        for bi in 0..b {
            for t in 0..r_act {
                let s_off = (bi * BLK + t) * row_q8_bytes;
                let p_off = (bi * r_act + t) * row_q8_bytes;
                for blk_i in 0..64 {
                    let sb = &h_q8_f[s_off + blk_i * 48..s_off + blk_i * 48 + 36];
                    let pb = &h_q8_p[p_off + blk_i * 48..p_off + blk_i * 48 + 36];
                    assert_eq!(
                        sb, pb,
                        "L4 conv2_pre Q8_1 mismatch B={b} bi={bi} t={t} blk={blk_i}"
                    );
                }
            }
        }
        eprintln!("[L4_PRUNE] B={b:2} n_drafts={n_drafts} (active={r_act}/8): BIT-EXACT (0.0e0)");
    }
}

#[test]
fn invmap_penalties_gather_and_nvfp4_fc10240_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    // 1. O(1) inverse-mapped logit penalties on a non-contiguous frequency-ranked col_map
    const N_VOCAB: usize = 8192;
    const N_COLS: usize = 1024;
    const ROWS: usize = 3;
    let mut col_map = vec![0i32; N_COLS];
    let mut tok_to_col = vec![-1i32; N_VOCAB];
    for (c, col_slot) in col_map.iter_mut().enumerate().take(N_COLS) {
        // Non-trivial permutation mixing low IDs, mid IDs, and high "special" IDs
        let tok = if c >= N_COLS - 32 {
            (N_VOCAB - 32) + (c - (N_COLS - 32))
        } else {
            (c * 7 + 3) % (N_VOCAB - 32)
        };
        *col_slot = tok as i32;
        tok_to_col[tok] = c as i32;
    }

    let logits_init: Vec<f32> = (0..ROWS * N_COLS).map(|i| det_val(i + 555, 8.0)).collect();
    let mut d_logits = DeviceBuf::alloc(logits_init.len() * 4).unwrap();
    let mut d_t2c = DeviceBuf::alloc(N_VOCAB * 4).unwrap();
    d_logits
        .copy_from_host_async(f32_as_bytes(&logits_init), &stream)
        .unwrap();
    d_t2c
        .copy_from_host_async(i32_as_bytes(&tok_to_col), &stream)
        .unwrap();

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PenaltyDesc {
        presence_penalty: f32,
        frequency_penalty: f32,
        repetition_penalty: f32,
        n_entries: i32,
        entry_offset: i32,
        pad0: i32,
        pad1: i32,
        pad2: i32,
    }
    // Include mapped low token, mapped special token, unmapped token (must be ignored!), and banned token.
    let pen_toks: Vec<i32> = vec![
        col_map[0],
        col_map[500],
        col_map[N_COLS - 5], // special
        1,                   // unmapped!
        99999,               // out of range!
        -3,                  // negative!
    ];
    let pen_cnts: Vec<u16> = vec![3, 0xFFFF, 2, 0xFFFF, 5, 1];
    let descs = [
        PenaltyDesc {
            presence_penalty: 0.5,
            frequency_penalty: 0.25,
            repetition_penalty: 1.2,
            n_entries: pen_toks.len() as i32,
            entry_offset: 0,
            pad0: 1,
            pad1: 0,
            pad2: 0,
        },
        PenaltyDesc {
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            n_entries: 0,
            entry_offset: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        },
        PenaltyDesc {
            presence_penalty: 0.1,
            frequency_penalty: 0.0,
            repetition_penalty: 0.85,
            n_entries: pen_toks.len() as i32,
            entry_offset: 0,
            pad0: 1,
            pad1: 0,
            pad2: 0,
        },
    ];
    let mut d_descs = DeviceBuf::alloc(std::mem::size_of_val(&descs)).unwrap();
    let mut d_ptoks = DeviceBuf::alloc(pen_toks.len() * 4).unwrap();
    let mut d_pcnts = DeviceBuf::alloc(pen_cnts.len() * 2).unwrap();
    d_descs
        .copy_from_host_async(
            unsafe {
                std::slice::from_raw_parts(
                    descs.as_ptr() as *const u8,
                    std::mem::size_of_val(&descs),
                )
            },
            &stream,
        )
        .unwrap();
    d_ptoks
        .copy_from_host_async(i32_as_bytes(&pen_toks), &stream)
        .unwrap();
    d_pcnts
        .copy_from_host_async(u16_as_bytes(&pen_cnts), &stream)
        .unwrap();

    // Invalid shape rejection
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_apply_penalties_invmap_f32(
                d_logits.as_mut_ptr() as *mut f32,
                ROWS as i32,
                0,
                N_VOCAB as i32,
                d_t2c.as_ptr() as *const i32,
                d_descs.as_ptr(),
                d_ptoks.as_ptr() as *const i32,
                d_pcnts.as_ptr() as *const u16,
                stream.raw(),
            )
        },
        0
    );

    check(unsafe {
        ffi::barbatos_qdf2_apply_penalties_invmap_f32(
            d_logits.as_mut_ptr() as *mut f32,
            ROWS as i32,
            N_COLS as i32,
            N_VOCAB as i32,
            d_t2c.as_ptr() as *const i32,
            d_descs.as_ptr(),
            d_ptoks.as_ptr() as *const i32,
            d_pcnts.as_ptr() as *const u16,
            stream.raw(),
        )
    })
    .unwrap();
    let mut h_logits_b = vec![0u8; logits_init.len() * 4];
    d_logits
        .copy_to_host_async(&mut h_logits_b, &stream)
        .unwrap();
    stream.sync().unwrap();
    let got_logits = bytes_as_f32(&h_logits_b);

    // Exact CPU reference
    let mut ref_logits = logits_init.clone();
    for r in 0..ROWS {
        let d = descs[r];
        if d.n_entries <= 0 {
            continue;
        }
        let has_rp = d.repetition_penalty > 0.0 && (d.repetition_penalty - 1.0).abs() > 1e-6;
        for i in 0..d.n_entries as usize {
            let tok = pen_toks[d.entry_offset as usize + i];
            if tok >= 0 && (tok as usize) < N_VOCAB {
                let col = tok_to_col[tok as usize];
                if col >= 0 && (col as usize) < N_COLS {
                    let cnt = pen_cnts[d.entry_offset as usize + i];
                    let slot = &mut ref_logits[r * N_COLS + col as usize];
                    if cnt == 0xFFFF {
                        *slot = -1e30;
                    } else if cnt > 0 {
                        let mut v = *slot;
                        if has_rp {
                            v = if v > 0.0 {
                                v / d.repetition_penalty
                            } else {
                                v * d.repetition_penalty
                            };
                        }
                        v -= d.presence_penalty;
                        v -= d.frequency_penalty * (cnt as f32);
                        *slot = v;
                    }
                }
            }
        }
    }
    let (pen_err, _) = diff_metrics(&ref_logits, &got_logits);
    assert!(pen_err < 1e-6, "invmap penalty err={pen_err}");

    // 2. Q8_0 SoA & NVFP4 GPU row gather bit-exactness
    const SRC_R: usize = 512;
    const DST_R: usize = 128;
    const DIM: usize = 2048;
    let map_h: Vec<i32> = (0..DST_R).map(|i| ((i * 13 + 7) % SRC_R) as i32).collect();
    let mut d_map = DeviceBuf::alloc(DST_R * 4).unwrap();
    d_map
        .copy_from_host_async(i32_as_bytes(&map_h), &stream)
        .unwrap();

    let src_q8: Vec<u8> = (0..SRC_R * (DIM + (DIM / 32) * 2))
        .map(|i| ((i * 31 + 17) & 0xFF) as u8)
        .collect();
    let mut d_src_q8 = DeviceBuf::alloc(src_q8.len()).unwrap();
    let mut d_dst_q8 = DeviceBuf::alloc(DST_R * (DIM + (DIM / 32) * 2)).unwrap();
    d_src_q8.copy_from_host_async(&src_q8, &stream).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_gather_q8_soa_rows(
            d_src_q8.as_ptr(),
            SRC_R as i32,
            d_map.as_ptr() as *const i32,
            DST_R as i32,
            DIM as i32,
            d_dst_q8.as_mut_ptr(),
            stream.raw(),
        )
    })
    .unwrap();
    let mut got_q8 = vec![0u8; DST_R * (DIM + (DIM / 32) * 2)];
    d_dst_q8.copy_to_host_async(&mut got_q8, &stream).unwrap();

    const NV_ROW_BYTES: usize = (DIM / 64) * 36;
    let src_nv: Vec<u8> = (0..SRC_R * NV_ROW_BYTES)
        .map(|i| ((i * 53 + 9) & 0xFF) as u8)
        .collect();
    let mut d_src_nv = DeviceBuf::alloc(src_nv.len()).unwrap();
    let mut d_dst_nv = DeviceBuf::alloc(DST_R * NV_ROW_BYTES).unwrap();
    d_src_nv.copy_from_host_async(&src_nv, &stream).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_gather_nvfp4_rows(
            d_src_nv.as_ptr(),
            SRC_R as i32,
            d_map.as_ptr() as *const i32,
            DST_R as i32,
            NV_ROW_BYTES as i32,
            d_dst_nv.as_mut_ptr(),
            stream.raw(),
        )
    })
    .unwrap();
    let mut got_nv = vec![0u8; DST_R * NV_ROW_BYTES];
    d_dst_nv.copy_to_host_async(&mut got_nv, &stream).unwrap();
    stream.sync().unwrap();

    for (dst_r, &src_r_i) in map_h.iter().enumerate() {
        let src_r = src_r_i as usize;
        assert_eq!(
            &got_q8[dst_r * DIM..(dst_r + 1) * DIM],
            &src_q8[src_r * DIM..(src_r + 1) * DIM]
        );
        let ds_src_off = SRC_R * DIM + src_r * (DIM / 32) * 2;
        let ds_dst_off = DST_R * DIM + dst_r * (DIM / 32) * 2;
        assert_eq!(
            &got_q8[ds_dst_off..ds_dst_off + (DIM / 32) * 2],
            &src_q8[ds_src_off..ds_src_off + (DIM / 32) * 2]
        );
        assert_eq!(
            &got_nv[dst_r * NV_ROW_BYTES..(dst_r + 1) * NV_ROW_BYTES],
            &src_nv[src_r * NV_ROW_BYTES..(src_r + 1) * NV_ROW_BYTES]
        );
    }

    // 3. NVFP4 dense GEMM with in_dim=10240 (DFlash2 fc.weight shape [out_dim=128, in_dim=10240])
    const FC_OUT: usize = 128;
    const FC_IN: usize = 10240;
    const FC_BLK_ROW: usize = (FC_IN / 64) * 36;
    // Construct valid NVFP4 weights with uniform scale=1.0 (UE4M3 code 0x38 = 1.0) and deterministic nibbles.
    let mut w_nv = vec![0u8; FC_OUT * FC_BLK_ROW];
    for o in 0..FC_OUT {
        for b in 0..(FC_IN / 64) {
            let off = o * FC_BLK_ROW + b * 36;
            for s in 0..4 {
                w_nv[off + s] = 0x38; // UE4M3 = 1.0
            }
            for j in 0..32 {
                let lo = ((o * 7 + b * 3 + j) & 7) as u8;
                let hi = (((o * 5 + b * 11 + j) & 7) | 8) as u8; // negative
                w_nv[off + 4 + j] = (lo & 0x0f) | ((hi & 0x0f) << 4);
            }
        }
    }
    let w_gscale = 0.05f32;
    let mut d_w_nv = DeviceBuf::alloc(w_nv.len()).unwrap();
    d_w_nv.copy_from_host_async(&w_nv, &stream).unwrap();

    // Decode weights on CPU for exact dot-product reference
    let e2m1 = |nib: u8| -> f32 {
        const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let v = MAG[(nib & 7) as usize];
        if (nib & 8) != 0 {
            -v
        } else {
            v
        }
    };
    let mut w_f32 = vec![0.0f32; FC_OUT * FC_IN];
    for o in 0..FC_OUT {
        for b in 0..(FC_IN / 64) {
            let off = o * FC_BLK_ROW + b * 36;
            for sb in 0..4 {
                for j in 0..8 {
                    let byte = w_nv[off + 4 + sb * 8 + j];
                    w_f32[o * FC_IN + b * 64 + sb * 16 + j] = e2m1(byte & 0xf) * w_gscale;
                    w_f32[o * FC_IN + b * 64 + sb * 16 + j + 8] = e2m1(byte >> 4) * w_gscale;
                }
            }
        }
    }

    for &rows in &[1usize, 8, 32] {
        let x_h: Vec<f32> = (0..rows * FC_IN).map(|i| det_val(i + 1234, 0.5)).collect();
        let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
        let mut d_y = DeviceBuf::alloc(rows * FC_OUT * 4).unwrap();
        let scr_bytes =
            unsafe { ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes(rows as i32, FC_IN as i32) };
        let mut d_scr = DeviceBuf::alloc(scr_bytes.max(256)).unwrap();
        d_x.copy_from_host_async(f32_as_bytes(&x_h), &stream)
            .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
                d_w_nv.as_ptr(),
                w_gscale,
                d_x.as_ptr() as *const f32,
                d_y.as_mut_ptr() as *mut f32,
                rows as i32,
                FC_OUT as i32,
                FC_IN as i32,
                d_scr.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        let mut h_y_b = vec![0u8; rows * FC_OUT * 4];
        d_y.copy_to_host_async(&mut h_y_b, &stream).unwrap();
        stream.sync().unwrap();
        let got_y = bytes_as_f32(&h_y_b);

        let mut ref_y = vec![0.0f32; rows * FC_OUT];
        for r in 0..rows {
            for o in 0..FC_OUT {
                let mut acc = 0.0f32;
                for k in 0..FC_IN {
                    acc += w_f32[o * FC_IN + k] * x_h[r * FC_IN + k];
                }
                ref_y[r * FC_OUT + o] = acc;
            }
        }
        let (_, cos) = diff_metrics(&ref_y, &got_y);
        assert!(
            cos >= 0.99,
            "NVFP4 fc in_dim=10240 rows={rows} cos={cos} < 0.99"
        );
        eprintln!("[NVFP4_FC10240] rows={rows:2}: cos={cos:.6}");
    }
}
