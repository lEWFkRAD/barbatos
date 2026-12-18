mod common;

use barbatos_cuda_sys::*;
#[allow(unused_imports)]
use common::{bytes_as_f32, bytes_as_i32, f32_as_bytes};

#[test]
fn cuda_moe_large_batch_mma_parity() {
    let count = device_count().unwrap_or(0);
    if count <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const ROWS: usize = 576; // exercises rows > 512 (1024-row bucket, 8-warp MMA, 16 MiB Q8 aux offset)
    const N_EMBD: usize = 256;
    const N_FF: usize = 128;
    const K: usize = 4;
    const N_EXPERTS: usize = 128;

    // Activations, routing (hitting exp_cnt > 64 multi-pass and n_mt = 1..4), and weights
    let mut x_host = vec![0.0f32; ROWS * N_EMBD];
    for (i, v) in x_host.iter_mut().enumerate() {
        *v = (((i * 19 + 7) % 37) as f32 - 18.0) * 0.04;
    }
    let mut ids_host = vec![0i32; ROWS * K];
    let mut ws_host = vec![0.0f32; ROWS * K];
    for r in 0..ROWS {
        for j in 0..K {
            let eid = if j == 0 && r < 145 {
                0 // 145 tokens -> parallel M_TILE=128 tiles (128 + 17)
            } else if j == 1 && r < 100 {
                1 // 100 tokens -> n_mt = 7
            } else if j == 2 && r < 72 {
                2 // 72 tokens -> n_mt = 5
            } else if j == 3 && r < 5 {
                3 // 5 tokens -> n_mt = 1
            } else {
                4 + ((r * 7 + j * 13) % (N_EXPERTS - 4))
            };
            ids_host[r * K + j] = eid as i32;
            ws_host[r * K + j] = 0.15 + 0.05 * (j as f32);
        }
    }

    // Build 4 distinct NVFP4 expert blobs (36B per 64-elem block + 16B FP32 tail)
    let nv_gu_row = (N_EMBD / 64) * 36;
    let nv_d_row = (N_FF / 64) * 36;
    let nv_blob_bytes = 2 * N_FF * nv_gu_row + N_EMBD * nv_d_row + 16;
    let mut nv_slab_host = vec![0u8; 4 * nv_blob_bytes];
    let e4m3_scales: [u8; 4] = [0x28, 0x2C, 0x30, 0x34]; // 0.25, 0.375, 0.5, 0.75
    for e in 0..4 {
        let base = e * nv_blob_bytes;
        let body = nv_blob_bytes - 16;
        for blk in 0..(body / 36) {
            let off = base + blk * 36;
            for s in 0..4 {
                nv_slab_host[off + s] = e4m3_scales[(e + blk + s) & 3];
            }
            for q in 0..32 {
                let lo = ((e * 3 + blk * 5 + q * 7) & 0x0F) as u8;
                let hi = ((e * 11 + blk * 3 + q * 13 + 1) & 0x0F) as u8;
                nv_slab_host[off + 4 + q] = (hi << 4) | lo;
            }
        }
        let tail = [0.25f32, 0.3f32, 0.2f32, 0.0f32];
        for (ti, tv) in tail.iter().enumerate() {
            nv_slab_host[base + body + ti * 4..base + body + (ti + 1) * 4]
                .copy_from_slice(&tv.to_le_bytes());
        }
    }

    // Build 4 distinct Q8_0 expert blobs (34B per 32-elem block: FP16 d + 32x i8)
    let q8_gu_row = (N_EMBD / 32) * 34;
    let q8_d_row = (N_FF / 32) * 34;
    let q8_blob_bytes = 2 * N_FF * q8_gu_row + N_EMBD * q8_d_row;
    let mut q8_slab_host = vec![0u8; 4 * q8_blob_bytes];
    let fp16_scales: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2A00]; // small positive scales
    for e in 0..4 {
        let base = e * q8_blob_bytes;
        for blk in 0..(q8_blob_bytes / 34) {
            let off = base + blk * 34;
            let sc = fp16_scales[(e + blk) & 3].to_le_bytes();
            q8_slab_host[off] = sc[0];
            q8_slab_host[off + 1] = sc[1];
            for q in 0..32 {
                let v = (((e * 17 + blk * 11 + q * 23) % 91) as i32 - 45) as i8;
                q8_slab_host[off + 2 + q] = v as u8;
            }
        }
    }

    let mut x_dev = DeviceBuf::alloc(x_host.len() * 4).unwrap();
    let mut ids_dev = DeviceBuf::alloc(ids_host.len() * 4).unwrap();
    let mut ws_dev = DeviceBuf::alloc(ws_host.len() * 4).unwrap();
    let mut moe_h_dev = DeviceBuf::alloc(ROWS * K * N_FF * 4).unwrap();
    let mut out_ref_dev = DeviceBuf::alloc(ROWS * N_EMBD * 4).unwrap();
    let mut out_mma_dev = DeviceBuf::alloc(ROWS * N_EMBD * 4).unwrap();
    let mut q8_act_dev = DeviceBuf::alloc(24 * 1024 * 1024).unwrap();
    let mut nv_slab_dev = DeviceBuf::alloc(nv_slab_host.len()).unwrap();
    let mut q8_slab_dev = DeviceBuf::alloc(q8_slab_host.len()).unwrap();
    let mut nv_ptrs_dev = DeviceBuf::alloc(N_EXPERTS * 8).unwrap();
    let mut q8_ptrs_dev = DeviceBuf::alloc(N_EXPERTS * 8).unwrap();

    x_dev
        .copy_from_host_async(f32_as_bytes(&x_host), &stream)
        .unwrap();
    let ids_bytes: Vec<u8> = ids_host.iter().flat_map(|x| x.to_le_bytes()).collect();
    ids_dev.copy_from_host_async(&ids_bytes, &stream).unwrap();
    ws_dev
        .copy_from_host_async(f32_as_bytes(&ws_host), &stream)
        .unwrap();
    nv_slab_dev
        .copy_from_host_async(&nv_slab_host, &stream)
        .unwrap();
    q8_slab_dev
        .copy_from_host_async(&q8_slab_host, &stream)
        .unwrap();

    let nv_ptrs: Vec<u64> = (0..N_EXPERTS)
        .map(|i| nv_slab_dev.device_addr() + ((i & 3) * nv_blob_bytes) as u64)
        .collect();
    let q8_ptrs: Vec<u64> = (0..N_EXPERTS)
        .map(|i| q8_slab_dev.device_addr() + ((i & 3) * q8_blob_bytes) as u64)
        .collect();
    let nv_ptr_b: Vec<u8> = nv_ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
    let q8_ptr_b: Vec<u8> = q8_ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
    nv_ptrs_dev
        .copy_from_host_async(&nv_ptr_b, &stream)
        .unwrap();
    q8_ptrs_dev
        .copy_from_host_async(&q8_ptr_b, &stream)
        .unwrap();

    // 1. NVFP4 (quant_type = 40): reference (scratch_q8_1 == null) vs MMA (scratch_q8_1 != null)
    check(unsafe {
        ffi::barbatos_moe_forward_overlay(
            x_dev.as_ptr() as *const f32,
            ids_dev.as_ptr() as *const i32,
            ws_dev.as_ptr() as *const f32,
            nv_ptrs_dev.as_ptr() as *const u64,
            moe_h_dev.as_mut_ptr() as *mut f32,
            out_ref_dev.as_mut_ptr() as *mut f32,
            std::ptr::null_mut(),
            ROWS as i32,
            N_EMBD as i32,
            N_FF as i32,
            K as i32,
            40,
            10.0,
            10.0,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_moe_forward_overlay(
            x_dev.as_ptr() as *const f32,
            ids_dev.as_ptr() as *const i32,
            ws_dev.as_ptr() as *const f32,
            nv_ptrs_dev.as_ptr() as *const u64,
            moe_h_dev.as_mut_ptr() as *mut f32,
            out_mma_dev.as_mut_ptr() as *mut f32,
            q8_act_dev.as_mut_ptr(),
            ROWS as i32,
            N_EMBD as i32,
            N_FF as i32,
            K as i32,
            40,
            10.0,
            10.0,
            stream.raw(),
        )
    })
    .unwrap();

    let nbytes = ROWS * N_EMBD * 4;
    let mut ref_b = vec![0u8; nbytes];
    let mut mma_b = vec![0u8; nbytes];
    out_ref_dev.copy_to_host_async(&mut ref_b, &stream).unwrap();
    out_mma_dev.copy_to_host_async(&mut mma_b, &stream).unwrap();
    stream.sync().unwrap();

    let rf = bytes_as_f32(&ref_b);
    let mm = bytes_as_f32(&mma_b);
    let mut nv_max_err = 0.0f32;
    let mut nv_max_abs = 0.0f32;
    for i in 0..rf.len() {
        assert!(rf[i].is_finite() && mm[i].is_finite());
        nv_max_abs = nv_max_abs.max(rf[i].abs());
        nv_max_err = nv_max_err.max((rf[i] - mm[i]).abs());
    }
    assert!(
        nv_max_abs > 1e-3,
        "NVFP4 reference output unexpectedly near zero: {nv_max_abs}"
    );
    assert!(
        nv_max_err < 0.05 * nv_max_abs.max(1.0),
        "NVFP4 MMA parity err too high: max_err={nv_max_err}, max_abs={nv_max_abs}"
    );

    // 2. Q8_0 (quant_type = 8): reference (scratch_q8_1 == null) vs MMA (scratch_q8_1 != null)
    check(unsafe {
        ffi::barbatos_moe_forward_overlay(
            x_dev.as_ptr() as *const f32,
            ids_dev.as_ptr() as *const i32,
            ws_dev.as_ptr() as *const f32,
            q8_ptrs_dev.as_ptr() as *const u64,
            moe_h_dev.as_mut_ptr() as *mut f32,
            out_ref_dev.as_mut_ptr() as *mut f32,
            std::ptr::null_mut(),
            ROWS as i32,
            N_EMBD as i32,
            N_FF as i32,
            K as i32,
            8,
            10.0,
            10.0,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_moe_forward_overlay(
            x_dev.as_ptr() as *const f32,
            ids_dev.as_ptr() as *const i32,
            ws_dev.as_ptr() as *const f32,
            q8_ptrs_dev.as_ptr() as *const u64,
            moe_h_dev.as_mut_ptr() as *mut f32,
            out_mma_dev.as_mut_ptr() as *mut f32,
            q8_act_dev.as_mut_ptr(),
            ROWS as i32,
            N_EMBD as i32,
            N_FF as i32,
            K as i32,
            8,
            10.0,
            10.0,
            stream.raw(),
        )
    })
    .unwrap();

    out_ref_dev.copy_to_host_async(&mut ref_b, &stream).unwrap();
    out_mma_dev.copy_to_host_async(&mut mma_b, &stream).unwrap();
    stream.sync().unwrap();

    let rf = bytes_as_f32(&ref_b);
    let mm = bytes_as_f32(&mma_b);
    let mut q8_max_err = 0.0f32;
    let mut q8_max_abs = 0.0f32;
    for i in 0..rf.len() {
        assert!(rf[i].is_finite() && mm[i].is_finite());
        q8_max_abs = q8_max_abs.max(rf[i].abs());
        q8_max_err = q8_max_err.max((rf[i] - mm[i]).abs());
    }
    assert!(
        q8_max_abs > 1e-3,
        "Q8_0 reference output unexpectedly near zero: {q8_max_abs}"
    );
    assert!(
        q8_max_err < 0.05 * q8_max_abs.max(1.0),
        "Q8_0 MMA parity err too high: max_err={q8_max_err}, max_abs={q8_max_abs}"
    );

    // 3. Grouped NVFP4 + Q8_0 (rows = 45 <= 64): exercises fused prep, s_ids[512], and PDL!
    const GRP_ROWS: usize = 45;
    let grp_bytes = GRP_ROWS * N_EMBD * 4;
    for &qt in &[40i32, 8i32] {
        let ptrs = if qt == 40 {
            nv_ptrs_dev.as_ptr()
        } else {
            q8_ptrs_dev.as_ptr()
        };
        check(unsafe {
            ffi::barbatos_moe_forward_overlay(
                x_dev.as_ptr() as *const f32,
                ids_dev.as_ptr() as *const i32,
                ws_dev.as_ptr() as *const f32,
                ptrs as *const u64,
                moe_h_dev.as_mut_ptr() as *mut f32,
                out_ref_dev.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                GRP_ROWS as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                qt,
                10.0,
                10.0,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_moe_forward_overlay(
                x_dev.as_ptr() as *const f32,
                ids_dev.as_ptr() as *const i32,
                ws_dev.as_ptr() as *const f32,
                ptrs as *const u64,
                moe_h_dev.as_mut_ptr() as *mut f32,
                out_mma_dev.as_mut_ptr() as *mut f32,
                q8_act_dev.as_mut_ptr(),
                GRP_ROWS as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                qt,
                10.0,
                10.0,
                stream.raw(),
            )
        })
        .unwrap();
        let mut gref = vec![0u8; grp_bytes];
        let mut gopt = vec![0u8; grp_bytes];
        out_ref_dev.copy_to_host_async(&mut gref, &stream).unwrap();
        out_mma_dev.copy_to_host_async(&mut gopt, &stream).unwrap();
        stream.sync().unwrap();
        let rf = bytes_as_f32(&gref);
        let op = bytes_as_f32(&gopt);
        let mut max_err = 0.0f32;
        let mut max_abs = 0.0f32;
        for i in 0..rf.len() {
            assert!(rf[i].is_finite() && op[i].is_finite());
            max_abs = max_abs.max(rf[i].abs());
            max_err = max_err.max((rf[i] - op[i]).abs());
        }
        assert!(max_abs > 1e-3, "Grouped qt={qt} ref near zero");
        assert!(
            max_err < 0.05 * max_abs.max(1.0),
            "Grouped qt={qt} parity err too high: max_err={max_err}, max_abs={max_abs}"
        );
    }
}

#[test]
fn cuda_moe_nvfp4_bench_and_parity() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    let mut rng: u64 = 0x1357_9bdf_2468_ace0;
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

    // Helper: allocate `n_unique` random valid NVFP4 expert blobs of shape (n_embd, n_ff) and map `n_exp` ptrs
    let make_nvfp4_experts = |n_embd: usize,
                              n_ff: usize,
                              n_unique: usize,
                              n_exp: usize,
                              st: &mut u64|
     -> (Vec<DeviceBuf>, DeviceBuf) {
        let gu_row_bytes = (n_embd / 64) * 36;
        let d_row_bytes = (n_ff / 64) * 36;
        let tail_off = 2 * n_ff * gu_row_bytes + n_embd * d_row_bytes;
        let blob_bytes = (tail_off + 16 + 255) & !255;
        let mut bufs = Vec::with_capacity(n_unique);
        for _ in 0..n_unique {
            let mut h = vec![0u8; blob_bytes];
            // Fill valid UE4M3 scales (0x30..0x3c ~ 0.25..1.5) and random FP4 nibbles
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
            d.copy_from_host_async(&h, &stream).unwrap();
            bufs.push(d);
        }
        let ptrs_h: Vec<u64> = (0..n_exp)
            .map(|e| bufs[e % n_unique].as_ptr() as u64)
            .collect();
        let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
        ptrs_d
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_h.len() * 8)
                },
                &stream,
            )
            .unwrap();
        (bufs, ptrs_d)
    };

    // 1. Hardware parity check:
    //    (a) general shape (512, 256) rows=8 (grouped) & rows=128 (prefill MMA) vs rows=1
    //    (b) exact Qwen4 fast512 shape (2048, 512) rows=8 exercising moe_down_sum_nvfp4_grouped_c4_fast512_kernel!
    for &(n_embd, n_ff, row_cases) in &[
        (512usize, 256usize, &[8usize, 128][..]),
        (2048usize, 512usize, &[8usize][..]),
    ] {
        let k = 8usize;
        let n_exp = 32usize;
        let (_bufs, ptrs_d) = make_nvfp4_experts(n_embd, n_ff, 8, n_exp, &mut rng);
        let mut scratch_gu = DeviceBuf::alloc(128 * k * n_ff * 4).unwrap();
        let mut scratch_q8 = DeviceBuf::alloc(24 * 1024 * 1024).unwrap();

        for &rows in row_cases {
            let x_h: Vec<f32> = (0..rows * n_embd).map(|_| next_f(&mut rng)).collect();
            let mut ids_h = Vec::with_capacity(rows * k);
            let mut wts_h = Vec::with_capacity(rows * k);
            for _r in 0..rows {
                let mut chosen = Vec::new();
                while chosen.len() < k {
                    let e = (next_u32(&mut rng) as usize) % n_exp;
                    if !chosen.contains(&e) {
                        chosen.push(e);
                    }
                }
                for e in chosen {
                    ids_h.push(e as i32);
                    wts_h.push(1.0f32 / k as f32);
                }
            }
            let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
            let mut d_ids = DeviceBuf::alloc(ids_h.len() * 4).unwrap();
            let mut d_wts = DeviceBuf::alloc(wts_h.len() * 4).unwrap();
            let mut d_out = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
            let mut d_ref = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
            d_x.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) },
                &stream,
            )
            .unwrap();
            d_ids
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, ids_h.len() * 4)
                    },
                    &stream,
                )
                .unwrap();
            d_wts
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(wts_h.as_ptr() as *const u8, wts_h.len() * 4)
                    },
                    &stream,
                )
                .unwrap();

            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    d_x.as_ptr() as *const f32,
                    d_ids.as_ptr() as *const i32,
                    d_wts.as_ptr() as *const f32,
                    ptrs_d.as_ptr() as *const u64,
                    scratch_gu.as_mut_ptr() as *mut f32,
                    d_out.as_mut_ptr() as *mut f32,
                    scratch_q8.as_mut_ptr(),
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
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_moe_forward_overlay(
                        (d_x.as_ptr() as *const f32).add(r * n_embd),
                        (d_ids.as_ptr() as *const i32).add(r * k),
                        (d_wts.as_ptr() as *const f32).add(r * k),
                        ptrs_d.as_ptr() as *const u64,
                        scratch_gu.as_mut_ptr() as *mut f32,
                        (d_ref.as_mut_ptr() as *mut f32).add(r * n_embd),
                        scratch_q8.as_mut_ptr(),
                        1,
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
            }
            let mut ho = vec![0.0f32; rows * n_embd];
            let mut hr = vec![0.0f32; rows * n_embd];
            unsafe {
                d_out
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(ho.as_mut_ptr() as *mut u8, ho.len() * 4),
                        &stream,
                    )
                    .unwrap();
                d_ref
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(hr.as_mut_ptr() as *mut u8, hr.len() * 4),
                        &stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            let max_abs = hr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let max_err = ho
                .iter()
                .zip(hr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs > 1e-3 && max_err < 2e-2 * max_abs.max(1.0),
                "NVFP4 MoE ({n_embd}x{n_ff}) rows={rows} max_err={max_err} max_abs={max_abs}"
            );
            eprintln!("PARITY NVFP4 MoE ({n_embd}x{n_ff}) rows={rows}: max_err={max_err:.6} / max_abs={max_abs:.4}");
        }
    }
}

#[test]
#[ignore = "heavy GPU microbenchmark (>1.8 GiB VRAM)"]
fn cuda_moe_nvfp4_microbench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut rng: u64 = 0x1357_9bdf_2468_ace0;
    let next_u32 = |st: &mut u64| -> u32 {
        *st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*st >> 32) as u32
    };
    let make_nvfp4_experts = |n_embd: usize,
                              n_ff: usize,
                              n_unique: usize,
                              n_exp: usize,
                              st: &mut u64|
     -> (Vec<DeviceBuf>, DeviceBuf) {
        let gu_row_bytes = (n_embd / 64) * 36;
        let d_row_bytes = (n_ff / 64) * 36;
        let tail_off = 2 * n_ff * gu_row_bytes + n_embd * d_row_bytes;
        let blob_bytes = (tail_off + 16 + 255) & !255;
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
            d.copy_from_host_async(&h, &stream).unwrap();
            bufs.push(d);
        }
        let ptrs_h: Vec<u64> = (0..n_exp)
            .map(|e| bufs[e % n_unique].as_ptr() as u64)
            .collect();
        let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
        ptrs_d
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_h.len() * 8)
                },
                &stream,
            )
            .unwrap();
        (bufs, ptrs_d)
    };

    // 2. Real-shape microbenchmark: Qwen4 (2048, 512, E=256, k=8) & Inkling (2304, 1152, E=128, k=8)
    for &(label, n_embd, n_ff, n_exp) in &[
        ("qwen4_moe", 2048usize, 512usize, 256usize),
        ("inkling_moe", 2304, 1152, 128),
    ] {
        let k = 8usize;
        let (_bufs, ptrs_d) = make_nvfp4_experts(n_embd, n_ff, 8, n_exp, &mut rng);
        let mut scratch_gu = DeviceBuf::alloc(16 * k * n_ff * 4).unwrap();
        let mut scratch_q8 = DeviceBuf::alloc(48 * 1024 * 1024).unwrap();
        scratch_gu.zero_async(&stream).unwrap();
        scratch_q8.zero_async(&stream).unwrap();
        for &rows in &[1usize, 8, 512, 1024] {
            let mut ids_h = Vec::with_capacity(rows * k);
            let mut wts_h = Vec::with_capacity(rows * k);
            for r in 0..rows {
                for s in 0..k {
                    // Zipf-like / realistic routing with locality across adjacent rows
                    let e = ((r / 2) * 3 + s * 17 + (next_u32(&mut rng) as usize % (n_exp / 4)))
                        % n_exp;
                    ids_h.push(e as i32);
                    wts_h.push(0.125f32);
                }
            }
            let mut d_x = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
            let mut d_ids = DeviceBuf::alloc(ids_h.len() * 4).unwrap();
            let mut d_wts = DeviceBuf::alloc(wts_h.len() * 4).unwrap();
            let mut d_out = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
            d_x.zero_async(&stream).unwrap();
            d_out.zero_async(&stream).unwrap();
            d_ids
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, ids_h.len() * 4)
                    },
                    &stream,
                )
                .unwrap();
            d_wts
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(wts_h.as_ptr() as *const u8, wts_h.len() * 4)
                    },
                    &stream,
                )
                .unwrap();
            stream.sync().unwrap();
            for _ in 0..3 {
                check(unsafe {
                    ffi::barbatos_moe_forward_overlay(
                        d_x.as_ptr() as *const f32,
                        d_ids.as_ptr() as *const i32,
                        d_wts.as_ptr() as *const f32,
                        ptrs_d.as_ptr() as *const u64,
                        scratch_gu.as_mut_ptr() as *mut f32,
                        d_out.as_mut_ptr() as *mut f32,
                        scratch_q8.as_mut_ptr(),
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
            }
            stream.sync().unwrap();
            let iters = if rows >= 512 { 15usize } else { 80usize };
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                check(unsafe {
                    ffi::barbatos_moe_forward_overlay(
                        d_x.as_ptr() as *const f32,
                        d_ids.as_ptr() as *const i32,
                        d_wts.as_ptr() as *const f32,
                        ptrs_d.as_ptr() as *const u64,
                        scratch_gu.as_mut_ptr() as *mut f32,
                        d_out.as_mut_ptr() as *mut f32,
                        scratch_q8.as_mut_ptr(),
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
            }
            stream.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!("BENCH {label:12} r={rows:4} ({n_embd}x{n_ff} E={n_exp}): {us:7.2} us");
        }
    }
}

#[test]
#[ignore = "heavy GPU microbenchmark (cold C=12 NVFP4 MoE)"]
fn cuda_moe_nvfp4_cold_c12_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut rng: u64 = 0x55aa_1357_2468_9bdf;
    let next_u32 = |st: &mut u64| -> u32 {
        *st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*st >> 32) as u32
    };
    let n_embd = 2048usize;
    let n_ff = 512usize;
    let n_exp = 256usize;
    let k = 8usize;
    let gu_row_bytes = (n_embd / 64) * 36;
    let d_row_bytes = (n_ff / 64) * 36;
    let tail_off = 2 * n_ff * gu_row_bytes + n_embd * d_row_bytes;
    let blob_bytes = (tail_off + 16 + 255) & !255;
    // 4 layers x 256 distinct experts = 1,024 blobs = ~1.81 GiB (>18x Blackwell 96 MiB L2!)
    let n_layers = 4usize;
    let mut h_blob = vec![0u8; blob_bytes];
    for b in 0..(tail_off / 36) {
        let off = b * 36;
        for s in 0..4 {
            h_blob[off + s] = (0x30 + (next_u32(&mut rng) & 7)) as u8;
        }
        for q in 0..32 {
            h_blob[off + 4 + q] = (next_u32(&mut rng) & 0xFF) as u8;
        }
    }
    let tails: [f32; 4] = [0.15, 0.15, 0.15, 0.0];
    for (i, t) in tails.iter().enumerate() {
        h_blob[tail_off + i * 4..tail_off + (i + 1) * 4].copy_from_slice(&t.to_le_bytes());
    }
    let mut layer_slabs = Vec::with_capacity(n_layers);
    let mut layer_ptrs = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let slab = DeviceBuf::alloc(n_exp * blob_bytes).unwrap();
        let base = slab.as_ptr() as u64;
        // Populate first 4 blobs and D2D-fill rest fast on GPU
        let mut ptrs_h = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            let off = e * blob_bytes;
            ptrs_h.push(base + off as u64);
            if e == 0 {
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_h2d_async(
                        (base + off as u64) as *mut std::ffi::c_void,
                        h_blob.as_ptr() as *const std::ffi::c_void,
                        blob_bytes,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        (base + off as u64) as *mut std::ffi::c_void,
                        base as *const std::ffi::c_void,
                        blob_bytes,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
        }
        let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
        ptrs_d
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_h.len() * 8)
                },
                &stream,
            )
            .unwrap();
        layer_slabs.push(slab);
        layer_ptrs.push(ptrs_d);
    }
    let mut scratch_gu = DeviceBuf::alloc(16 * k * n_ff * 4).unwrap();
    let mut scratch_q8 = DeviceBuf::alloc(48 * 1024 * 1024).unwrap();
    scratch_gu.zero_async(&stream).unwrap();
    scratch_q8.zero_async(&stream).unwrap();
    stream.sync().unwrap();

    for &(label, rows, span) in &[
        ("cold r=1  (u=8)", 1usize, 8usize),
        ("cold r=6  (div)", 6usize, 140usize),
        ("cold r=8  (div)", 8usize, 140usize),
        ("cold r=12 (div)", 12usize, 140usize),
        ("cold r=12 (max)", 12usize, 256usize),
        ("cold r=12 (shr)", 12usize, 16usize),
        ("cold r=24 (pf)", 24usize, 256usize),
        ("cold r=64 (pf)", 64usize, 256usize),
    ] {
        let mut ids_h = Vec::with_capacity(rows * k);
        let mut wts_h = Vec::with_capacity(rows * k);
        let mut uniq = std::collections::HashSet::new();
        for r in 0..rows {
            let mut used = std::collections::HashSet::new();
            for s in 0..k {
                let mut e = ((r * 13 + s * 29 + (next_u32(&mut rng) as usize)) % span) % n_exp;
                while !used.insert(e) {
                    e = (e + 1) % n_exp;
                }
                uniq.insert(e);
                ids_h.push(e as i32);
                wts_h.push(0.125f32);
            }
        }
        let mut d_x = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
        let mut d_ids = DeviceBuf::alloc(ids_h.len() * 4).unwrap();
        let mut d_wts = DeviceBuf::alloc(wts_h.len() * 4).unwrap();
        let mut d_out = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
        d_x.zero_async(&stream).unwrap();
        d_out.zero_async(&stream).unwrap();
        d_ids
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, ids_h.len() * 4) },
                &stream,
            )
            .unwrap();
        d_wts
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(wts_h.as_ptr() as *const u8, wts_h.len() * 4) },
                &stream,
            )
            .unwrap();
        stream.sync().unwrap();
        for layer_ptr in layer_ptrs.iter().take(n_layers) {
            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    d_x.as_ptr() as *const f32,
                    d_ids.as_ptr() as *const i32,
                    d_wts.as_ptr() as *const f32,
                    layer_ptr.as_ptr() as *const u64,
                    scratch_gu.as_mut_ptr() as *mut f32,
                    d_out.as_mut_ptr() as *mut f32,
                    scratch_q8.as_mut_ptr(),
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
        }
        stream.sync().unwrap();
        let rounds = 10usize;
        let total_calls = rounds * n_layers;
        let t0 = std::time::Instant::now();
        for _ in 0..rounds {
            for layer_ptr in layer_ptrs.iter().take(n_layers) {
                check(unsafe {
                    ffi::barbatos_moe_forward_overlay(
                        d_x.as_ptr() as *const f32,
                        d_ids.as_ptr() as *const i32,
                        d_wts.as_ptr() as *const f32,
                        layer_ptr.as_ptr() as *const u64,
                        scratch_gu.as_mut_ptr() as *mut f32,
                        d_out.as_mut_ptr() as *mut f32,
                        scratch_q8.as_mut_ptr(),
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
            }
        }
        stream.sync().unwrap();
        let us_per_layer = t0.elapsed().as_secs_f64() * 1e6 / total_calls as f64;
        let ms_40l = us_per_layer * 40.0 / 1000.0;
        let gb_per_s = (uniq.len() as f64 * blob_bytes as f64) / (us_per_layer * 1e-6) / 1e9;
        eprintln!("COLD {label:16} uniq={:2} | {us_per_layer:6.1} us/L | 40L={ms_40l:5.2} ms | eff_BW={gb_per_s:6.1} GB/s", uniq.len());
    }
    drop(layer_slabs);
}

#[test]
#[ignore = "heavy GPU microbenchmark (cold C=18 MoE)"]
fn cuda_moe_cold_c18_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut rng: u64 = 0x55aa_1357_2468_9bdf;
    let next_u32 = |st: &mut u64| -> u32 {
        *st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*st >> 32) as u32
    };
    let n_embd = 2048usize;
    let n_ff = 512usize;
    let n_exp = 256usize;
    let k = 8usize;

    // 1. NVFP4 (L0..35, 36 layers)
    let nv_gu_row = (n_embd / 64) * 36;
    let nv_d_row = (n_ff / 64) * 36;
    let nv_tail_off = 2 * n_ff * nv_gu_row + n_embd * nv_d_row;
    let nv_blob_bytes = (nv_tail_off + 16 + 255) & !255;
    let n_layers = 4usize;
    let mut h_nv = vec![0u8; nv_blob_bytes];
    for b in 0..(nv_tail_off / 36) {
        let off = b * 36;
        for s in 0..4 {
            h_nv[off + s] = (0x30 + (next_u32(&mut rng) & 7)) as u8;
        }
        for q in 0..32 {
            h_nv[off + 4 + q] = (next_u32(&mut rng) & 0xFF) as u8;
        }
    }
    for (i, t) in [0.15f32, 0.15, 0.15, 0.0].iter().enumerate() {
        h_nv[nv_tail_off + i * 4..nv_tail_off + (i + 1) * 4].copy_from_slice(&t.to_le_bytes());
    }
    let mut nv_slabs = Vec::with_capacity(n_layers);
    let mut nv_ptrs = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let slab = DeviceBuf::alloc(n_exp * nv_blob_bytes).unwrap();
        let base = slab.as_ptr() as u64;
        let mut ptrs_h = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            let off = e * nv_blob_bytes;
            ptrs_h.push(base + off as u64);
            if e == 0 {
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_h2d_async(
                        (base + off as u64) as *mut std::ffi::c_void,
                        h_nv.as_ptr() as *const std::ffi::c_void,
                        nv_blob_bytes,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        (base + off as u64) as *mut std::ffi::c_void,
                        base as *const std::ffi::c_void,
                        nv_blob_bytes,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
        }
        let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
        ptrs_d
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_h.len() * 8)
                },
                &stream,
            )
            .unwrap();
        nv_slabs.push(slab);
        nv_ptrs.push(ptrs_d);
    }

    // 2. Q8_0 Coda (L36..39, 4 layers)
    let q8_gu_row = (n_embd / 32) * 34;
    let q8_d_row = (n_ff / 32) * 34;
    let q8_blob_bytes = 2 * n_ff * q8_gu_row + n_embd * q8_d_row;
    let q8_blob_stride = (q8_blob_bytes + 255) & !255;
    let mut h_q8 = vec![0u8; q8_blob_stride];
    for b in 0..(q8_blob_bytes / 34) {
        let off = b * 34;
        let sc = (0x2800u16).to_le_bytes();
        h_q8[off] = sc[0];
        h_q8[off + 1] = sc[1];
        for q in 0..32 {
            h_q8[off + 2 + q] = (next_u32(&mut rng) & 0x7F) as u8;
        }
    }
    let mut q8_slabs = Vec::with_capacity(2);
    let mut q8_ptrs = Vec::with_capacity(2);
    for _ in 0..2 {
        let slab = DeviceBuf::alloc(n_exp * q8_blob_stride).unwrap();
        let base = slab.as_ptr() as u64;
        let mut ptrs_h = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            let off = e * q8_blob_stride;
            ptrs_h.push(base + off as u64);
            if e == 0 {
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_h2d_async(
                        (base + off as u64) as *mut std::ffi::c_void,
                        h_q8.as_ptr() as *const std::ffi::c_void,
                        q8_blob_stride,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        (base + off as u64) as *mut std::ffi::c_void,
                        base as *const std::ffi::c_void,
                        q8_blob_stride,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
        }
        let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
        ptrs_d
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_h.len() * 8)
                },
                &stream,
            )
            .unwrap();
        q8_slabs.push(slab);
        q8_ptrs.push(ptrs_d);
    }

    let mut scratch_gu = DeviceBuf::alloc(64 * k * n_ff * 4).unwrap();
    let mut scratch_q8 = DeviceBuf::alloc(48 * 1024 * 1024).unwrap();
    scratch_gu.zero_async(&stream).unwrap();
    scratch_q8.zero_async(&stream).unwrap();
    stream.sync().unwrap();

    for &(label, rows, span) in &[
        ("r=16 (div160)", 16usize, 160usize),
        ("r=17 (div160)", 17usize, 160usize),
        ("r=18 (div160)", 18usize, 160usize),
        ("r=18 (max256)", 18usize, 256usize),
        ("r=24 (max256)", 24usize, 256usize),
    ] {
        let mut ids_h = Vec::with_capacity(rows * k);
        let mut wts_h = Vec::with_capacity(rows * k);
        let mut uniq = std::collections::HashSet::new();
        for r in 0..rows {
            let mut used = std::collections::HashSet::new();
            for s in 0..k {
                let mut e = ((r * 13 + s * 29 + (next_u32(&mut rng) as usize)) % span) % n_exp;
                while !used.insert(e) {
                    e = (e + 1) % n_exp;
                }
                uniq.insert(e);
                ids_h.push(e as i32);
                wts_h.push(0.125f32);
            }
        }
        let mut d_x = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
        let mut d_ids = DeviceBuf::alloc(ids_h.len() * 4).unwrap();
        let mut d_wts = DeviceBuf::alloc(wts_h.len() * 4).unwrap();
        let mut d_out = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
        d_x.zero_async(&stream).unwrap();
        d_out.zero_async(&stream).unwrap();
        d_ids
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, ids_h.len() * 4) },
                &stream,
            )
            .unwrap();
        d_wts
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(wts_h.as_ptr() as *const u8, wts_h.len() * 4) },
                &stream,
            )
            .unwrap();
        stream.sync().unwrap();

        // Bench NVFP4 (36 layers)
        for nv_ptr in nv_ptrs.iter().take(n_layers) {
            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    d_x.as_ptr() as *const f32,
                    d_ids.as_ptr() as *const i32,
                    d_wts.as_ptr() as *const f32,
                    nv_ptr.as_ptr() as *const u64,
                    scratch_gu.as_mut_ptr() as *mut f32,
                    d_out.as_mut_ptr() as *mut f32,
                    scratch_q8.as_mut_ptr(),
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
        }
        stream.sync().unwrap();
        let rounds = 15usize;
        let t0 = std::time::Instant::now();
        for _ in 0..rounds {
            for nv_ptr in nv_ptrs.iter().take(n_layers) {
                check(unsafe {
                    ffi::barbatos_moe_forward_overlay(
                        d_x.as_ptr() as *const f32,
                        d_ids.as_ptr() as *const i32,
                        d_wts.as_ptr() as *const f32,
                        nv_ptr.as_ptr() as *const u64,
                        scratch_gu.as_mut_ptr() as *mut f32,
                        d_out.as_mut_ptr() as *mut f32,
                        scratch_q8.as_mut_ptr(),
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
            }
        }
        stream.sync().unwrap();
        let nv_us = t0.elapsed().as_secs_f64() * 1e6 / (rounds * n_layers) as f64;
        let nv_bw = (uniq.len() as f64 * nv_blob_bytes as f64) / (nv_us * 1e-6) / 1e9;

        // Bench Q8_0 coda (4 layers)
        for q8_ptr in q8_ptrs.iter().take(2) {
            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    d_x.as_ptr() as *const f32,
                    d_ids.as_ptr() as *const i32,
                    d_wts.as_ptr() as *const f32,
                    q8_ptr.as_ptr() as *const u64,
                    scratch_gu.as_mut_ptr() as *mut f32,
                    d_out.as_mut_ptr() as *mut f32,
                    scratch_q8.as_mut_ptr(),
                    rows as i32,
                    n_embd as i32,
                    n_ff as i32,
                    k as i32,
                    8,
                    0.0,
                    0.0,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..rounds {
            for q8_ptr in q8_ptrs.iter().take(2) {
                check(unsafe {
                    ffi::barbatos_moe_forward_overlay(
                        d_x.as_ptr() as *const f32,
                        d_ids.as_ptr() as *const i32,
                        d_wts.as_ptr() as *const f32,
                        q8_ptr.as_ptr() as *const u64,
                        scratch_gu.as_mut_ptr() as *mut f32,
                        d_out.as_mut_ptr() as *mut f32,
                        scratch_q8.as_mut_ptr(),
                        rows as i32,
                        n_embd as i32,
                        n_ff as i32,
                        k as i32,
                        8,
                        0.0,
                        0.0,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
        }
        stream.sync().unwrap();
        let q8_us = t1.elapsed().as_secs_f64() * 1e6 / (rounds * 2) as f64;
        let q8_bw = (uniq.len() as f64 * q8_blob_bytes as f64) / (q8_us * 1e-6) / 1e9;
        let total_40l_ms = (nv_us * 36.0 + q8_us * 4.0) / 1000.0;
        eprintln!(
            "C18 {label:14} uniq={:3} | NVFP4={nv_us:6.1}us ({nv_bw:6.1} GB/s, 36L={:4.2}ms) | Q8={q8_us:6.1}us ({q8_bw:6.1} GB/s, 4L={:4.2}ms) | TOT40L={total_40l_ms:5.2}ms",
            uniq.len(),
            nv_us * 36.0 / 1000.0,
            q8_us * 4.0 / 1000.0,
        );
    }
    drop(nv_slabs);
    drop(q8_slabs);
}

#[test]
fn cuda_moe_c18_nvfp4_and_q8_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const ROWS: usize = 18;
    const N_EMBD: usize = 2048;
    const N_FF: usize = 512;
    const K: usize = 8;
    const N_EXP: usize = 64;

    let mut x_host = vec![0.0f32; ROWS * N_EMBD];
    for (i, v) in x_host.iter_mut().enumerate() {
        *v = (((i * 29 + 11) % 41) as f32 - 20.0) * 0.03;
    }
    let mut ids_host = vec![0i32; ROWS * K];
    let mut ws_host = vec![0.0f32; ROWS * K];
    for r in 0..ROWS {
        for j in 0..K {
            // Mix of shared hot experts (cnt=6..8) and singleton experts (cnt=1..2)
            let eid = if j == 0 && r < 8 {
                0
            } else if j == 1 && r < 5 {
                1
            } else if j == 2 && r < 14 {
                2 // triggers cnt=8 + cnt=6 split across 2 groups!
            } else {
                3 + ((r * 7 + j * 11) % (N_EXP - 3))
            };
            ids_host[r * K + j] = eid as i32;
            ws_host[r * K + j] = 0.08 + 0.02 * (j as f32);
        }
    }

    // Build 4 distinct NVFP4 blobs & 4 distinct Q8_0 blobs
    let nv_gu_row = (N_EMBD / 64) * 36;
    let nv_d_row = (N_FF / 64) * 36;
    let nv_blob = (2 * N_FF * nv_gu_row + N_EMBD * nv_d_row + 16 + 255) & !255;
    let mut nv_slab = vec![0u8; 4 * nv_blob];
    let e4m3_scales: [u8; 4] = [0x28, 0x2C, 0x30, 0x34];
    for e in 0..4 {
        let base = e * nv_blob;
        let body = 2 * N_FF * nv_gu_row + N_EMBD * nv_d_row;
        for blk in 0..(body / 36) {
            let off = base + blk * 36;
            for s in 0..4 {
                nv_slab[off + s] = e4m3_scales[(e + blk + s) & 3];
            }
            for q in 0..32 {
                let lo = ((e * 3 + blk * 5 + q * 7) & 0x0F) as u8;
                let hi = ((e * 11 + blk * 3 + q * 13 + 1) & 0x0F) as u8;
                nv_slab[off + 4 + q] = (hi << 4) | lo;
            }
        }
        for (ti, tv) in [0.2f32, 0.25, 0.15, 0.0].iter().enumerate() {
            nv_slab[base + body + ti * 4..base + body + (ti + 1) * 4]
                .copy_from_slice(&tv.to_le_bytes());
        }
    }

    let q8_gu_row = (N_EMBD / 32) * 34;
    let q8_d_row = (N_FF / 32) * 34;
    let q8_blob = 2 * N_FF * q8_gu_row + N_EMBD * q8_d_row;
    let mut q8_slab = vec![0u8; 4 * q8_blob];
    let fp16_scales: [u16; 4] = [0x2200, 0x2400, 0x2600, 0x2800];
    for e in 0..4 {
        let base = e * q8_blob;
        for blk in 0..(q8_blob / 34) {
            let off = base + blk * 34;
            let sc = fp16_scales[(e + blk) & 3].to_le_bytes();
            q8_slab[off] = sc[0];
            q8_slab[off + 1] = sc[1];
            for q in 0..32 {
                let v = (((e * 13 + blk * 7 + q * 19) % 81) as i32 - 40) as i8;
                q8_slab[off + 2 + q] = v as u8;
            }
        }
    }

    let mut d_x = DeviceBuf::alloc(x_host.len() * 4).unwrap();
    let mut d_ids = DeviceBuf::alloc(ids_host.len() * 4).unwrap();
    let mut d_ws = DeviceBuf::alloc(ws_host.len() * 4).unwrap();
    let mut d_gu = DeviceBuf::alloc(ROWS * K * N_FF * 4).unwrap();
    let mut d_out_ref = DeviceBuf::alloc(ROWS * N_EMBD * 4).unwrap();
    let mut d_out_fast = DeviceBuf::alloc(ROWS * N_EMBD * 4).unwrap();
    let mut d_aux = DeviceBuf::alloc(24 * 1024 * 1024).unwrap();
    let mut d_nv_slab = DeviceBuf::alloc(nv_slab.len()).unwrap();
    let mut d_q8_slab = DeviceBuf::alloc(q8_slab.len()).unwrap();
    let mut d_nv_ptrs = DeviceBuf::alloc(N_EXP * 8).unwrap();
    let mut d_q8_ptrs = DeviceBuf::alloc(N_EXP * 8).unwrap();

    d_x.copy_from_host_async(f32_as_bytes(&x_host), &stream)
        .unwrap();
    let ids_b: Vec<u8> = ids_host.iter().flat_map(|x| x.to_le_bytes()).collect();
    d_ids.copy_from_host_async(&ids_b, &stream).unwrap();
    d_ws.copy_from_host_async(f32_as_bytes(&ws_host), &stream)
        .unwrap();
    d_nv_slab.copy_from_host_async(&nv_slab, &stream).unwrap();
    d_q8_slab.copy_from_host_async(&q8_slab, &stream).unwrap();

    let nv_ptrs: Vec<u64> = (0..N_EXP)
        .map(|i| d_nv_slab.device_addr() + ((i & 3) * nv_blob) as u64)
        .collect();
    let q8_ptrs: Vec<u64> = (0..N_EXP)
        .map(|i| d_q8_slab.device_addr() + ((i & 3) * q8_blob) as u64)
        .collect();
    d_nv_ptrs
        .copy_from_host_async(
            &nv_ptrs
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
            &stream,
        )
        .unwrap();
    d_q8_ptrs
        .copy_from_host_async(
            &q8_ptrs
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
            &stream,
        )
        .unwrap();

    for &(name, qtype, ptrs_dev, rel_tol) in &[
        ("NVFP4", 40i32, &d_nv_ptrs, 0.015f32),
        ("Q8_0", 8i32, &d_q8_ptrs, 0.02f32),
    ] {
        check(unsafe {
            ffi::barbatos_moe_forward_overlay(
                d_x.as_ptr() as *const f32,
                d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32,
                ptrs_dev.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32,
                d_out_ref.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                ROWS as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                qtype,
                0.0,
                0.0,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_moe_forward_overlay(
                d_x.as_ptr() as *const f32,
                d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32,
                ptrs_dev.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32,
                d_out_fast.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(),
                ROWS as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                qtype,
                0.0,
                0.0,
                stream.raw(),
            )
        })
        .unwrap();
        stream.sync().unwrap();

        let mut h_ref_b = vec![0u8; ROWS * N_EMBD * 4];
        let mut h_fast_b = vec![0u8; ROWS * N_EMBD * 4];
        d_out_ref.copy_to_host_async(&mut h_ref_b, &stream).unwrap();
        d_out_fast
            .copy_to_host_async(&mut h_fast_b, &stream)
            .unwrap();
        stream.sync().unwrap();
        let h_ref = bytes_as_f32(&h_ref_b);
        let h_fast = bytes_as_f32(&h_fast_b);
        let mut max_err = 0.0f32;
        let mut max_abs = 0.0f32;
        for (&a, &b) in h_ref.iter().zip(h_fast.iter()) {
            assert!(
                a.is_finite() && b.is_finite(),
                "{name} non-finite output: ref={a} fast={b}"
            );
            max_err = max_err.max((a - b).abs());
            max_abs = max_abs.max(a.abs());
        }
        let rel = max_err / max_abs.max(1e-6);
        eprintln!("PARITY C18 {name:5} (2048x512 r=18): max_err={max_err:.5} / max_abs={max_abs:.4} (rel={rel:.5})");
        assert!(max_abs > 1.0, "{name} output unexpectedly near-zero");
        assert!(
            rel < rel_tol,
            "{name} C18 parity failed: rel={rel:.5} >= {rel_tol}"
        );
    }
}
