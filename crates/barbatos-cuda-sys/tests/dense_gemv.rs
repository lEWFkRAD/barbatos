//! Dense GEMV/GEMM and shared-expert kernel parity suite.
//!
//! Covers Q8_0 SoA / Q6 / BF16 / F32 GEMM, SwiGLU, Q8_1 quantization, the
//! rows=25..32 and rows=25..64 verification/batch kernels, and the shared-expert
//! fused gate/up/down paths against CPU/row-reference outputs with invalid-shape
//! rejection, tail canaries and CUDA Graph replay.
#![cfg(not(target_os = "macos"))]
mod common;
use std::ffi::c_void;
use barbatos_cuda_sys::*;
use common::*;
#[test]
fn cuda_q8_0_soa_tile64_mma_parity() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    const ROWS: usize = 161; // exercises 64x128 MMA (128 full + 33 partial tail rows)
    const IN_DIM: usize = 256; // multiple of 128 -> triggers tile64 MMA
    const N_BLOCKS: usize = IN_DIM / 32;
    const DIMS: [usize; 6] = [137, 128, 96, 24, 64, 64]; // includes non-64 multiples (137, 24)
    let mut rng_f: u64 = 0x51a7_9c33_dead_f00d;
    let mut next_f = || -> f32 {
        rng_f = rng_f
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((rng_f >> 40) as u32) as f32 / (1u32 << 24) as f32;
        (u - 0.5) * 2.0
    };
    let mut rng_i8: u64 = 0x8b1e_4721_cafe_babe;
    let mut next_i8 = || -> i8 {
        rng_i8 = rng_i8
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((rng_i8 >> 56) as i8).clamp(-120, 120)
    };
    let make_soa = |out_dim: usize, next_i8: &mut dyn FnMut() -> i8| -> Vec<u8> {
        let qs_bytes = out_dim * IN_DIM;
        let ds_bytes = out_dim * N_BLOCKS * 2;
        let mut buf = vec![0u8; qs_bytes + ds_bytes];
        for b in buf[..qs_bytes].iter_mut() {
            *b = next_i8() as u8;
        }
        // Populate f16 scales (0x3800 = 0.5, 0x3400 = 0.25, 0x3c00 = 1.0)
        let scales: [u16; 4] = [0x3400, 0x3800, 0x3a00, 0x3c00];
        for idx in 0..(out_dim * N_BLOCKS) {
            let s = scales[idx & 3].to_le_bytes();
            buf[qs_bytes + idx * 2] = s[0];
            buf[qs_bytes + idx * 2 + 1] = s[1];
        }
        buf
    };
    let x_host: Vec<f32> = (0..ROWS * IN_DIM).map(|_| next_f()).collect();
    let x_bytes =
        unsafe { std::slice::from_raw_parts(x_host.as_ptr() as *const u8, x_host.len() * 4) };
    let mut x_dev = DeviceBuf::alloc(x_bytes.len()).unwrap();
    x_dev.copy_from_host_async(x_bytes, &stream).unwrap();
    let mut x_q8_dev = DeviceBuf::alloc(ROWS * N_BLOCKS * 48).unwrap();
    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            x_dev.as_ptr() as *const f32,
            x_q8_dev.as_mut_ptr(),
            ROWS as i32,
            IN_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let mut w_devs = Vec::new();
    let mut out_mma_devs = Vec::new();
    let mut out_ref_devs = Vec::new();
    for &d in &DIMS {
        let w_host = make_soa(d, &mut next_i8);
        let mut w_dev = DeviceBuf::alloc(w_host.len()).unwrap();
        w_dev.copy_from_host_async(&w_host, &stream).unwrap();
        w_devs.push(w_dev);
        out_mma_devs.push(DeviceBuf::alloc(ROWS * d * 4).unwrap());
        out_ref_devs.push(DeviceBuf::alloc(ROWS * d * 4).unwrap());
    }
    // 1. Single GEMM tile64 MMA vs row-by-row (rows=1) scalar SoA reference
    check(unsafe {
        ffi::barbatos_q8_0_soa_gemm_preq_f32(
            w_devs[0].as_ptr(),
            x_q8_dev.as_ptr(),
            out_mma_devs[0].as_mut_ptr() as *mut f32,
            ROWS as i32,
            DIMS[0] as i32,
            IN_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    for r in 0..ROWS {
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                w_devs[0].as_ptr(),
                (x_q8_dev.as_ptr() as *const u8).add(r * N_BLOCKS * 48) as *const c_void,
                (out_ref_devs[0].as_mut_ptr() as *mut f32).add(r * DIMS[0]),
                1,
                DIMS[0] as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    let mut mma_b = vec![0u8; ROWS * DIMS[0] * 4];
    let mut ref_b = vec![0u8; ROWS * DIMS[0] * 4];
    out_mma_devs[0]
        .copy_to_host_async(&mut mma_b, &stream)
        .unwrap();
    out_ref_devs[0]
        .copy_to_host_async(&mut ref_b, &stream)
        .unwrap();
    stream.sync().unwrap();
    let mm = bytes_as_f32(&mma_b);
    let rf = bytes_as_f32(&ref_b);
    let mut max_err = 0.0f32;
    let mut max_abs = 0.0f32;
    for i in 0..rf.len() {
        assert!(rf[i].is_finite() && mm[i].is_finite());
        max_abs = max_abs.max(rf[i].abs());
        max_err = max_err.max((rf[i] - mm[i]).abs());
    }
    assert!(max_abs > 1.0, "single SoA reference near zero: {max_abs}");
    assert!(
        max_err < 1e-3 * max_abs.max(1.0),
        "single SoA tile64 MMA parity err too high: max_err={max_err}, max_abs={max_abs}"
    );
    // 2. Fused 6-way GEMM tile64 MMA vs row-by-row (rows=1) q6 reference
    check(unsafe {
        ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
            w_devs[0].as_ptr(),
            out_mma_devs[0].as_mut_ptr() as *mut f32,
            DIMS[0] as i32,
            w_devs[1].as_ptr(),
            out_mma_devs[1].as_mut_ptr() as *mut f32,
            DIMS[1] as i32,
            w_devs[2].as_ptr(),
            out_mma_devs[2].as_mut_ptr() as *mut f32,
            DIMS[2] as i32,
            w_devs[3].as_ptr(),
            out_mma_devs[3].as_mut_ptr() as *mut f32,
            DIMS[3] as i32,
            w_devs[4].as_ptr(),
            out_mma_devs[4].as_mut_ptr() as *mut f32,
            DIMS[4] as i32,
            w_devs[5].as_ptr(),
            out_mma_devs[5].as_mut_ptr() as *mut f32,
            DIMS[5] as i32,
            x_q8_dev.as_ptr(),
            ROWS as i32,
            IN_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    for r in 0..ROWS {
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                w_devs[0].as_ptr(),
                (out_ref_devs[0].as_mut_ptr() as *mut f32).add(r * DIMS[0]),
                DIMS[0] as i32,
                w_devs[1].as_ptr(),
                (out_ref_devs[1].as_mut_ptr() as *mut f32).add(r * DIMS[1]),
                DIMS[1] as i32,
                w_devs[2].as_ptr(),
                (out_ref_devs[2].as_mut_ptr() as *mut f32).add(r * DIMS[2]),
                DIMS[2] as i32,
                w_devs[3].as_ptr(),
                (out_ref_devs[3].as_mut_ptr() as *mut f32).add(r * DIMS[3]),
                DIMS[3] as i32,
                w_devs[4].as_ptr(),
                (out_ref_devs[4].as_mut_ptr() as *mut f32).add(r * DIMS[4]),
                DIMS[4] as i32,
                w_devs[5].as_ptr(),
                (out_ref_devs[5].as_mut_ptr() as *mut f32).add(r * DIMS[5]),
                DIMS[5] as i32,
                (x_q8_dev.as_ptr() as *const u8).add(r * N_BLOCKS * 48) as *const c_void,
                1,
                IN_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    for k in 0..6 {
        let mut mb = vec![0u8; ROWS * DIMS[k] * 4];
        let mut rb = vec![0u8; ROWS * DIMS[k] * 4];
        out_mma_devs[k]
            .copy_to_host_async(&mut mb, &stream)
            .unwrap();
        out_ref_devs[k]
            .copy_to_host_async(&mut rb, &stream)
            .unwrap();
        stream.sync().unwrap();
        let mm = bytes_as_f32(&mb);
        let rf = bytes_as_f32(&rb);
        let mut ke = 0.0f32;
        let mut ka = 0.0f32;
        for i in 0..rf.len() {
            assert!(rf[i].is_finite() && mm[i].is_finite());
            ka = ka.max(rf[i].abs());
            ke = ke.max((rf[i] - mm[i]).abs());
        }
        assert!(ka > 1.0, "q6[{k}] reference near zero: {ka}");
        assert!(
            ke < 1e-3 * ka.max(1.0),
            "q6[{k}] tile64 MMA parity err too high: max_err={ke}, max_abs={ka}"
        );
    }
}
#[test]
fn cuda_f32_and_ctrl_bf16_tile64_mma_parity() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    const ROWS: usize = 73; // >= 32 triggers tile64 MMA; 73%64=9 exercises partial tail
    const IN_DIM: usize = 256;
    const OUT_DIM: usize = 128;
    let mut rng: u64 = 0x7711_3399_aabb_ccdd;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((rng >> 40) as u32) as f32 / (1u32 << 24) as f32;
        (u - 0.5) * 1.2
    };
    let f32_to_bf16 = |v: f32| -> u16 {
        ((v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1))) >> 16) as u16
    };
    let f32_as_bytes = |s: &[f32]| -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
    };
    // ---- 1. barbatos_f32_gemm_f32 (TF32 tile64 MMA vs rows=1 F32 reference) ----
    let w_h: Vec<f32> = (0..OUT_DIM * IN_DIM).map(|_| next_f()).collect();
    let x_h: Vec<f32> = (0..ROWS * IN_DIM).map(|_| next_f()).collect();
    let mut w_dev = DeviceBuf::alloc(w_h.len() * 4).unwrap();
    let mut x_dev = DeviceBuf::alloc(x_h.len() * 4).unwrap();
    let mut out_mma = DeviceBuf::alloc(ROWS * OUT_DIM * 4).unwrap();
    let mut out_ref = DeviceBuf::alloc(ROWS * OUT_DIM * 4).unwrap();
    w_dev
        .copy_from_host_async(f32_as_bytes(&w_h), &stream)
        .unwrap();
    x_dev
        .copy_from_host_async(f32_as_bytes(&x_h), &stream)
        .unwrap();
    check(unsafe {
        ffi::barbatos_f32_gemm_f32(
            w_dev.as_ptr() as *const f32,
            x_dev.as_ptr() as *const f32,
            out_mma.as_mut_ptr() as *mut f32,
            ROWS as i32,
            OUT_DIM as i32,
            IN_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    for r in 0..ROWS {
        check(unsafe {
            ffi::barbatos_f32_gemm_f32(
                w_dev.as_ptr() as *const f32,
                (x_dev.as_ptr() as *const f32).add(r * IN_DIM),
                (out_ref.as_mut_ptr() as *mut f32).add(r * OUT_DIM),
                1,
                OUT_DIM as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    let mut mb = vec![0u8; ROWS * OUT_DIM * 4];
    let mut rb = vec![0u8; ROWS * OUT_DIM * 4];
    out_mma.copy_to_host_async(&mut mb, &stream).unwrap();
    out_ref.copy_to_host_async(&mut rb, &stream).unwrap();
    stream.sync().unwrap();
    let (mm, rf) = (bytes_as_f32(&mb), bytes_as_f32(&rb));
    let mut max_err = 0.0f32;
    let mut max_abs = 0.0f32;
    for i in 0..rf.len() {
        assert!(rf[i].is_finite() && mm[i].is_finite());
        max_abs = max_abs.max(rf[i].abs());
        max_err = max_err.max((rf[i] - mm[i]).abs());
    }
    assert!(max_abs > 1.0);
    assert!(
        max_err < 5e-3 * max_abs,
        "TF32 F32 GEMM err={max_err}, abs={max_abs}"
    );
    // 4. barbatos_bf16_gemm_f32 (lm_head tilek<4, 16> for rows=16, out_dim=4096, in_dim=256)
    const LM_ROWS: usize = 16;
    const LM_OUT: usize = 4096;
    const LM_IN: usize = 256;
    let mut lm_w_bf16 = vec![0u16; LM_OUT * LM_IN];
    let mut lm_w_f32 = vec![0.0f32; LM_OUT * LM_IN];
    for i in 0..lm_w_bf16.len() {
        let v = (((i * 29 + 7) % 31) as f32 - 15.0) * 0.03;
        let b = f32_to_bf16(v);
        lm_w_bf16[i] = b;
        lm_w_f32[i] = f32::from_bits((b as u32) << 16);
    }
    let mut lm_x = vec![0.0f32; LM_ROWS * LM_IN];
    for i in 0..lm_x.len() {
        lm_x[i] = (((i * 19 + 5) % 23) as f32 - 11.0) * 0.04;
    }
    let mut lm_w_dev = DeviceBuf::alloc(LM_OUT * LM_IN * 2).unwrap();
    let mut lm_x_dev = DeviceBuf::alloc(LM_ROWS * LM_IN * 4).unwrap();
    let mut lm_out_dev = DeviceBuf::alloc(LM_ROWS * LM_OUT * 4).unwrap();
    let lm_w_bytes = unsafe {
        std::slice::from_raw_parts(lm_w_bf16.as_ptr() as *const u8, lm_w_bf16.len() * 2)
    };
    let lm_x_bytes =
        unsafe { std::slice::from_raw_parts(lm_x.as_ptr() as *const u8, lm_x.len() * 4) };
    lm_w_dev.copy_from_host_async(lm_w_bytes, &stream).unwrap();
    lm_x_dev.copy_from_host_async(lm_x_bytes, &stream).unwrap();
    check(unsafe {
        ffi::barbatos_bf16_gemm_f32(
            lm_w_dev.as_ptr() as *const u16,
            lm_x_dev.as_ptr() as *const f32,
            lm_out_dev.as_mut_ptr() as *mut f32,
            LM_ROWS as i32,
            LM_OUT as i32,
            LM_IN as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let mut lm_ob = vec![0u8; LM_ROWS * LM_OUT * 4];
    lm_out_dev.copy_to_host_async(&mut lm_ob, &stream).unwrap();
    stream.sync().unwrap();
    let lm_gpu = bytes_as_f32(&lm_ob);
    let mut lm_err = 0.0f32;
    let mut lm_abs = 0.0f32;
    for r in 0..LM_ROWS {
        for o in (0..LM_OUT).step_by(17) {
            let mut acc = 0.0f32;
            for k in 0..LM_IN {
                acc += lm_w_f32[o * LM_IN + k] * lm_x[r * LM_IN + k];
            }
            let got = lm_gpu[r * LM_OUT + o];
            assert!(got.is_finite());
            lm_abs = lm_abs.max(acc.abs());
            lm_err = lm_err.max((got - acc).abs());
        }
    }
    assert!(lm_abs > 0.1);
    assert!(
        lm_err < 2e-2 * lm_abs.max(1.0),
        "lm_head BF16 MMA err={lm_err}, abs={lm_abs}"
    );
}
#[test]
fn cuda_q8_0_soa_swiglu_mma_parity() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    // Exercise SM 12.0 INT8 Tensor Core SwiGLU path (`rows >= 9 && in_dim % 128 == 0`)
    // on DFlash2 batched dimensions (`rows = 32`, plus partial-tile `rows = 16, 24`).
    const OUT_DIM: usize = 512;
    const IN_DIM: usize = 256;
    const N_BLOCKS: usize = IN_DIM / 32;
    let mut rng: u64 = 0x55aa_1234_9876_fedc;
    let mut next_u8 = || -> u8 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((rng >> 56) as i8).clamp(-64, 64)) as u8
    };
    let mut make_soa = |scale_f16: u16| -> Vec<u8> {
        let qs_bytes = OUT_DIM * IN_DIM;
        let ds_bytes = OUT_DIM * N_BLOCKS * 2;
        let mut v = vec![0u8; qs_bytes + ds_bytes];
        for b in v[..qs_bytes].iter_mut() {
            *b = next_u8();
        }
        let sb = scale_f16.to_le_bytes();
        for bi in 0..(OUT_DIM * N_BLOCKS) {
            v[qs_bytes + bi * 2] = sb[0];
            v[qs_bytes + bi * 2 + 1] = sb[1];
        }
        v
    };
    let wg_h = make_soa(0x2800);
    let wu_h = make_soa(0x2800);
    let mut wg_dev = DeviceBuf::alloc(wg_h.len()).unwrap();
    let mut wu_dev = DeviceBuf::alloc(wu_h.len()).unwrap();
    wg_dev.copy_from_host_async(&wg_h, &stream).unwrap();
    wu_dev.copy_from_host_async(&wu_h, &stream).unwrap();
    for &rows in &[16usize, 24usize, 32usize] {
        let x_h: Vec<f32> = (0..rows * IN_DIM)
            .map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let mut x_dev = DeviceBuf::alloc(x_h.len() * 4).unwrap();
        let mut q8_dev = DeviceBuf::alloc(rows * N_BLOCKS * 48).unwrap();
        let mut out_mma = DeviceBuf::alloc(rows * OUT_DIM * 4).unwrap();
        let mut out_ref = DeviceBuf::alloc(rows * OUT_DIM * 4).unwrap();
        x_dev
            .copy_from_host_async(f32_as_bytes(&x_h), &stream)
            .unwrap();
        check(unsafe {
            ffi::barbatos_quantize_q8_1_f32(
                x_dev.as_ptr() as *const f32,
                q8_dev.as_mut_ptr(),
                rows as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
        // Batched MMA kernel
        check(unsafe {
            ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                wg_dev.as_ptr(),
                wu_dev.as_ptr(),
                q8_dev.as_ptr(),
                out_mma.as_mut_ptr() as *mut f32,
                rows as i32,
                OUT_DIM as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
        // Row-by-row dp4a reference (`rows = 1` bypasses MMA)
        for r in 0..rows {
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    wg_dev.as_ptr(),
                    wu_dev.as_ptr(),
                    (q8_dev.as_ptr() as *const u8).add(r * N_BLOCKS * 48) as *const c_void,
                    (out_ref.as_mut_ptr() as *mut f32).add(r * OUT_DIM),
                    1,
                    OUT_DIM as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        let mut mb = vec![0u8; rows * OUT_DIM * 4];
        let mut rb = vec![0u8; rows * OUT_DIM * 4];
        out_mma.copy_to_host_async(&mut mb, &stream).unwrap();
        out_ref.copy_to_host_async(&mut rb, &stream).unwrap();
        stream.sync().unwrap();
        let (mm, rf) = (bytes_as_f32(&mb), bytes_as_f32(&rb));
        let mut max_err = 0.0f32;
        let mut max_abs = 0.0f32;
        for i in 0..rf.len() {
            assert!(rf[i].is_finite() && mm[i].is_finite());
            max_abs = max_abs.max(rf[i].abs());
            max_err = max_err.max((rf[i] - mm[i]).abs());
        }
        assert!(max_abs > 0.05);
        assert!(
            max_err < 1e-4 * max_abs.max(1.0),
            "q8_0_soa_swiglu_mma mismatch for rows={rows}: max_err={max_err}, max_abs={max_abs}"
        );
    }
}
#[test]
fn cuda_q8_0_aos_and_bf16_tile64_mma_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    // Test all 3 N_TILES paths (N_TILES=2 at rows=9, N_TILES=4 at rows=23, N_TILES=8 at rows=73 & out_dim=1088)
    for &(rows, out_dim, in_dim) in &[
        (9usize, 192usize, 256usize),
        (23, 320, 512),
        (73, 1088, 256),
    ] {
        let n_blocks = in_dim / 32;
        let row_bytes = n_blocks * 34;
        let mut w_q8 = vec![0u8; out_dim * row_bytes];
        let mut w_f32 = vec![0.0f32; out_dim * in_dim];
        let mut w_bf16 = vec![0u16; out_dim * in_dim];
        let mut s: u32 = 1337 + (rows as u32) * 31;
        let mut next_u = || -> f32 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };
        // Build exact AoS Q8_0 (scale = 0.015625 = 2^-6 exact in f16!) + exact BF16 weights
        let scale_f16_bits: u16 = 0x2400; // 2^-6 = 0.015625 exactly in IEEE f16
        let scale_f32: f32 = 0.015625;
        for m in 0..out_dim {
            for b in 0..n_blocks {
                let off = m * row_bytes + b * 34;
                w_q8[off..off + 2].copy_from_slice(&scale_f16_bits.to_le_bytes());
                for j in 0..32 {
                    let q = ((next_u() * 100.0).round() as i32).clamp(-127, 127) as i8;
                    w_q8[off + 2 + j] = q as u8;
                    let vf = (q as f32) * scale_f32;
                    let bf = (vf.to_bits() >> 16) as u16;
                    w_bf16[m * in_dim + b * 32 + j] = bf;
                    w_f32[m * in_dim + b * 32 + j] = f32::from_bits((bf as u32) << 16);
                }
            }
        }
        let x_f32: Vec<f32> = (0..rows * in_dim).map(|_| next_u() * 0.5).collect();
        // Verify BF16 tile64 MMA vs CPU reference (for rows >= 16)
        if rows >= 16 {
            let mut d_x = DeviceBuf::alloc(x_f32.len() * 4).unwrap();
            let mut d_out_mma = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
            let mut mma_b = vec![0u8; rows * out_dim * 4];
            d_x.copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(x_f32.as_ptr() as *const u8, x_f32.len() * 4)
                },
                &stream,
            )
            .unwrap();
            let mut d_wbf = DeviceBuf::alloc(w_bf16.len() * 2).unwrap();
            d_wbf
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(
                            w_bf16.as_ptr() as *const u8,
                            w_bf16.len() * 2,
                        )
                    },
                    &stream,
                )
                .unwrap();
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    d_wbf.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_out_mma.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            d_out_mma.copy_to_host_async(&mut mma_b, &stream).unwrap();
            stream.sync().unwrap();
            let y_bf = bytes_as_f32(&mma_b);
            let mut max_bf_err = 0.0f32;
            for r in 0..rows {
                for m in 0..out_dim {
                    let mut acc = 0.0f64;
                    for k in 0..in_dim {
                        // match bf16 activation truncation tolerance
                        let xbf = f32::from_bits(
                            (x_f32[r * in_dim + k].to_bits() + 0x7fff) & 0xffff0000,
                        );
                        acc += (w_f32[m * in_dim + k] as f64) * (xbf as f64);
                    }
                    max_bf_err = max_bf_err.max((y_bf[r * out_dim + m] - acc as f32).abs());
                }
            }
            assert!(
                max_bf_err < 1e-2,
                "BF16 tile64 MMA mismatch (rows={rows}, out={out_dim}, in={in_dim}): max_err={max_bf_err}"
            );
        }
    }
}
#[test]
fn cuda_dense_gemv_rows4to8_bench_and_parity() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut rng: u64 = 0x55aa_1234_9876_fedc;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((rng >> 40) as u32) as f32 / (1u32 << 24) as f32;
        (u - 0.5) * 1.5
    };
    let f32_to_f16 = |v: f32| -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x3ff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        }
    };
    let f32_to_bf16 = |v: f32| -> u16 {
        ((v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1))) >> 16) as u16
    };
    let make_q8_soa =
        |rows_w: usize, in_dim: usize, rng_fn: &mut dyn FnMut() -> f32| -> Vec<u8> {
            let n_blocks = in_dim / 32;
            let qs_bytes = rows_w * in_dim;
            let ds_bytes = rows_w * n_blocks * 2;
            let mut buf = vec![0u8; qs_bytes + ds_bytes];
            for o in 0..rows_w {
                for b in 0..n_blocks {
                    let mut blk = [0.0f32; 32];
                    let mut amax = 0.0f32;
                    for k in 0..32 {
                        blk[k] = rng_fn();
                        amax = amax.max(blk[k].abs());
                    }
                    let d = amax / 127.0;
                    let inv = if d > 0.0 { 127.0 / amax } else { 0.0 };
                    for k in 0..32 {
                        let q = (blk[k] * inv).round().clamp(-127.0, 127.0) as i8;
                        buf[o * in_dim + b * 32 + k] = q as u8;
                    }
                    let d16 = f32_to_f16(d).to_le_bytes();
                    let off = qs_bytes + (o * n_blocks + b) * 2;
                    buf[off] = d16[0];
                    buf[off + 1] = d16[1];
                }
            }
            buf
        };
    // 1. Hardware parity check for rows=4, 5, 7, 8 on q8_0_soa_gemm_preq & swiglu & bf16_gemm(out_dim=1,4)
    for &rows in &[4usize, 5, 7, 8] {
        let out_dim = 256usize;
        let in_dim = 512usize;
        let w_soa = make_q8_soa(out_dim, in_dim, &mut next_f);
        let w2_soa = make_q8_soa(out_dim, in_dim, &mut next_f);
        let x_h: Vec<f32> = (0..rows * in_dim).map(|_| next_f()).collect();
        let mut d_w = DeviceBuf::alloc(w_soa.len()).unwrap();
        let mut d_w2 = DeviceBuf::alloc(w2_soa.len()).unwrap();
        let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
        let mut d_xq = DeviceBuf::alloc(rows * (in_dim / 32) * 48).unwrap();
        let mut d_o = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
        let mut d_ref = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
        d_w.copy_from_host_async(&w_soa, &stream).unwrap();
        d_w2.copy_from_host_async(&w2_soa, &stream).unwrap();
        d_x.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) },
            &stream,
        )
        .unwrap();
        check(unsafe {
            ffi::barbatos_quantize_q8_1_f32(
                d_x.as_ptr() as *const f32,
                d_xq.as_mut_ptr(),
                rows as i32,
                in_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        // GEMM multi vs 1-row reference
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                d_w.as_ptr(),
                d_xq.as_ptr(),
                d_o.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        for r in 0..rows {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_w.as_ptr(),
                    (d_xq.as_ptr() as *const u8).add(r * (in_dim / 32) * 48) as *const c_void,
                    (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim),
                    1,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        let mut ho = vec![0.0f32; rows * out_dim];
        let mut hr = vec![0.0f32; rows * out_dim];
        unsafe {
            d_o.copy_to_host_async(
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
        let err = ho
            .iter()
            .zip(hr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-4, "q8_0_soa_gemm_preq rows={rows} max_err={err}");
        // SwiGLU multi vs 1-row reference
        check(unsafe {
            ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                d_w.as_ptr(),
                d_w2.as_ptr(),
                d_xq.as_ptr(),
                d_o.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        for r in 0..rows {
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    d_w.as_ptr(),
                    d_w2.as_ptr(),
                    (d_xq.as_ptr() as *const u8).add(r * (in_dim / 32) * 48) as *const c_void,
                    (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim),
                    1,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        unsafe {
            d_o.copy_to_host_async(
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
        let err_s = ho
            .iter()
            .zip(hr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_s < 1e-3,
            "q8_0_soa_swiglu_preq rows={rows} max_err={err_s}"
        );
        // BF16 small out_dim=1, 4 parity
        for &od in &[1usize, 4] {
            let wb: Vec<u16> = (0..od * in_dim).map(|_| f32_to_bf16(next_f())).collect();
            let mut d_wb = DeviceBuf::alloc(wb.len() * 2).unwrap();
            let mut d_ob = DeviceBuf::alloc(rows * od * 4).unwrap();
            let mut d_rb = DeviceBuf::alloc(rows * od * 4).unwrap();
            d_wb.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(wb.as_ptr() as *const u8, wb.len() * 2) },
                &stream,
            )
            .unwrap();
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    d_wb.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_ob.as_mut_ptr() as *mut f32,
                    rows as i32,
                    od as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        d_wb.as_ptr() as *const u16,
                        (d_x.as_ptr() as *const f32).add(r * in_dim),
                        (d_rb.as_mut_ptr() as *mut f32).add(r * od),
                        1,
                        od as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            let mut hob = vec![0.0f32; rows * od];
            let mut hrb = vec![0.0f32; rows * od];
            unsafe {
                d_ob.copy_to_host_async(
                    std::slice::from_raw_parts_mut(hob.as_mut_ptr() as *mut u8, hob.len() * 4),
                    &stream,
                )
                .unwrap();
                d_rb.copy_to_host_async(
                    std::slice::from_raw_parts_mut(hrb.as_mut_ptr() as *mut u8, hrb.len() * 4),
                    &stream,
                )
                .unwrap();
            }
            stream.sync().unwrap();
            let eb = hob
                .iter()
                .zip(hrb.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(eb < 1e-4, "bf16_gemm rows={rows} od={od} max_err={eb}");
        }
        // BF16 rows=4..8 MMA parity (od=256 -> splitk, od=4096 -> nosmem)
        for &od in &[256usize, 4096] {
            let wb: Vec<u16> = (0..od * in_dim).map(|_| f32_to_bf16(next_f())).collect();
            let mut d_wb = DeviceBuf::alloc(wb.len() * 2).unwrap();
            let mut d_ob = DeviceBuf::alloc(rows * od * 4).unwrap();
            let mut d_rb = DeviceBuf::alloc(rows * od * 4).unwrap();
            d_wb.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(wb.as_ptr() as *const u8, wb.len() * 2) },
                &stream,
            )
            .unwrap();
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    d_wb.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_ob.as_mut_ptr() as *mut f32,
                    rows as i32,
                    od as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        d_wb.as_ptr() as *const u16,
                        (d_x.as_ptr() as *const f32).add(r * in_dim),
                        (d_rb.as_mut_ptr() as *mut f32).add(r * od),
                        1,
                        od as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            let mut hob = vec![0.0f32; rows * od];
            let mut hrb = vec![0.0f32; rows * od];
            unsafe {
                d_ob.copy_to_host_async(
                    std::slice::from_raw_parts_mut(hob.as_mut_ptr() as *mut u8, hob.len() * 4),
                    &stream,
                )
                .unwrap();
                d_rb.copy_to_host_async(
                    std::slice::from_raw_parts_mut(hrb.as_mut_ptr() as *mut u8, hrb.len() * 4),
                    &stream,
                )
                .unwrap();
            }
            stream.sync().unwrap();
            let max_abs = hrb.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let eb = hob
                .iter()
                .zip(hrb.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                eb < 2e-2 * max_abs.max(1.0),
                "bf16_gemm MMA rows={rows} od={od} max_err={eb} abs={max_abs}"
            );
        }
    }
    // 1b. Prefill tile32 MMA parity (rows=73, out_dim=256, in_dim=512)
    {
        let rows = 73usize;
        let out_dim = 256usize;
        let in_dim = 512usize;
        let w_soa = make_q8_soa(out_dim, in_dim, &mut next_f);
        let w2_soa = make_q8_soa(out_dim, in_dim, &mut next_f);
        let wb: Vec<u16> = (0..out_dim * in_dim)
            .map(|_| f32_to_bf16(next_f()))
            .collect();
        let x_h: Vec<f32> = (0..rows * in_dim).map(|_| next_f()).collect();
        let mut d_w = DeviceBuf::alloc(w_soa.len()).unwrap();
        let mut d_w2 = DeviceBuf::alloc(w2_soa.len()).unwrap();
        let mut d_wb = DeviceBuf::alloc(wb.len() * 2).unwrap();
        let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
        let mut d_xq = DeviceBuf::alloc(rows * (in_dim / 32) * 48).unwrap();
        let mut d_o = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
        let mut d_ref = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
        d_w.copy_from_host_async(&w_soa, &stream).unwrap();
        d_w2.copy_from_host_async(&w2_soa, &stream).unwrap();
        d_wb.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(wb.as_ptr() as *const u8, wb.len() * 2) },
            &stream,
        )
        .unwrap();
        d_x.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) },
            &stream,
        )
        .unwrap();
        check(unsafe {
            ffi::barbatos_quantize_q8_1_f32(
                d_x.as_ptr() as *const f32,
                d_xq.as_mut_ptr(),
                rows as i32,
                in_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        // Q8 tile32 GEMM
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                d_w.as_ptr(),
                d_xq.as_ptr(),
                d_o.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        for r in 0..rows {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_w.as_ptr(),
                    (d_xq.as_ptr() as *const u8).add(r * (in_dim / 32) * 48) as *const c_void,
                    (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim),
                    1,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        let mut ho = vec![0.0f32; rows * out_dim];
        let mut hr = vec![0.0f32; rows * out_dim];
        unsafe {
            d_o.copy_to_host_async(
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
        let err = ho
            .iter()
            .zip(hr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-4, "q8 tile32 GEMM max_err={err}");
        // Q8 tile32 SwiGLU
        check(unsafe {
            ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                d_w.as_ptr(),
                d_w2.as_ptr(),
                d_xq.as_ptr(),
                d_o.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        for r in 0..rows {
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    d_w.as_ptr(),
                    d_w2.as_ptr(),
                    (d_xq.as_ptr() as *const u8).add(r * (in_dim / 32) * 48) as *const c_void,
                    (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim),
                    1,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        unsafe {
            d_o.copy_to_host_async(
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
        let err_s = ho
            .iter()
            .zip(hr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_s < 1e-3, "q8 tile32 SwiGLU max_err={err_s}");
        // BF16 tile32 GEMM
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                d_wb.as_ptr() as *const u16,
                d_x.as_ptr() as *const f32,
                d_o.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        for r in 0..rows {
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    d_wb.as_ptr() as *const u16,
                    (d_x.as_ptr() as *const f32).add(r * in_dim),
                    (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim),
                    1,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        unsafe {
            d_o.copy_to_host_async(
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
        let eb = ho
            .iter()
            .zip(hr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            eb < 2e-2 * max_abs.max(1.0),
            "bf16 tile32 max_err={eb} abs={max_abs}"
        );
    }
}
#[test]
fn cuda_q8_0_soa_shexp_fused_multi_parity_and_bench() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let h_dim = 2048usize;
    let n_ff = 512usize;
    let mut rng: u64 = 0xfeed_face_cafe_beef;
    let next_u32 = |st: &mut u64| -> u32 {
        *st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*st >> 32) as u32
    };
    let next_f = |st: &mut u64| -> f32 {
        ((next_u32(st) >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.8
    };
    let make_soa = |out_d: usize, in_d: usize, st: &mut u64| -> DeviceBuf {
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
        d.copy_from_host_async(&h, &stream).unwrap();
        d
    };
    let d_wg = make_soa(n_ff, h_dim, &mut rng);
    let d_wu = make_soa(n_ff, h_dim, &mut rng);
    let d_wd = make_soa(h_dim, n_ff, &mut rng);
    let gate_inp_h: Vec<u16> = (0..h_dim)
        .map(|_| (next_f(&mut rng).to_bits() >> 16) as u16)
        .collect();
    let mut d_gi = DeviceBuf::alloc(h_dim * 2).unwrap();
    d_gi.copy_from_host_async(
        unsafe { std::slice::from_raw_parts(gate_inp_h.as_ptr() as *const u8, h_dim * 2) },
        &stream,
    )
    .unwrap();
    let mut d_q8 = DeviceBuf::alloc(16 * (h_dim / 32) * 48).unwrap();
    let mut d_sh = DeviceBuf::alloc(16 * n_ff * 4).unwrap();
    let mut d_so = DeviceBuf::alloc(16 * h_dim * 4).unwrap();
    let mut d_sig = DeviceBuf::alloc(16 * 4).unwrap();
    let mut d_q8_h = DeviceBuf::alloc(16 * (n_ff / 32) * 48).unwrap();
    for &rows in &[2usize, 5, 8, 9, 12, 16] {
        let x_h: Vec<f32> = (0..rows * h_dim).map(|_| next_f(&mut rng)).collect();
        let base_h: Vec<f32> = (0..rows * h_dim).map(|_| next_f(&mut rng)).collect();
        let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
        let mut d_out_fused = DeviceBuf::alloc(base_h.len() * 4).unwrap();
        let mut d_out_ref = DeviceBuf::alloc(base_h.len() * 4).unwrap();
        d_x.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) },
            &stream,
        )
        .unwrap();
        d_out_fused
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(base_h.as_ptr() as *const u8, base_h.len() * 4)
                },
                &stream,
            )
            .unwrap();
        d_out_ref
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(base_h.as_ptr() as *const u8, base_h.len() * 4)
                },
                &stream,
            )
            .unwrap();
        // Pre-quantize input x once (same as executor after hc_up_q8)
        check(unsafe {
            ffi::barbatos_quantize_q8_1_f32(
                d_x.as_ptr() as *const f32,
                d_q8.as_mut_ptr(),
                rows as i32,
                h_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        // Reference 5-launch path
        check(unsafe {
            ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                d_wg.as_ptr(),
                d_wu.as_ptr(),
                d_q8.as_ptr(),
                d_sh.as_mut_ptr() as *mut f32,
                rows as i32,
                n_ff as i32,
                h_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_quantize_q8_1_f32(
                d_sh.as_ptr() as *const f32,
                d_q8_h.as_mut_ptr(),
                rows as i32,
                n_ff as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                d_wd.as_ptr(),
                d_q8_h.as_ptr(),
                d_so.as_mut_ptr() as *mut f32,
                rows as i32,
                h_dim as i32,
                n_ff as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                d_gi.as_ptr() as *const u16,
                d_x.as_ptr() as *const f32,
                d_sig.as_mut_ptr() as *mut f32,
                rows as i32,
                1,
                h_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_shared_expert_gate_add_f32(
                d_out_ref.as_mut_ptr() as *mut f32,
                d_so.as_ptr() as *const f32,
                d_sig.as_ptr() as *const f32,
                rows as i32,
                h_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        // New 2-launch fused path
        check(unsafe {
            ffi::barbatos_q8_0_soa_shexp_fused_multi_f32(
                d_wg.as_ptr(),
                d_wu.as_ptr(),
                d_wd.as_ptr(),
                d_gi.as_ptr() as *const u16,
                d_q8.as_ptr(),
                d_x.as_ptr() as *const f32,
                d_sh.as_mut_ptr(),
                d_sig.as_mut_ptr() as *mut f32,
                d_out_fused.as_mut_ptr() as *mut f32,
                rows as i32,
                h_dim as i32,
                n_ff as i32,
                h_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        let mut hf = vec![0.0f32; rows * h_dim];
        let mut hr = vec![0.0f32; rows * h_dim];
        unsafe {
            d_out_fused
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(hf.as_mut_ptr() as *mut u8, hf.len() * 4),
                    &stream,
                )
                .unwrap();
            d_out_ref
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(hr.as_mut_ptr() as *mut u8, hr.len() * 4),
                    &stream,
                )
                .unwrap();
        }
        stream.sync().unwrap();
        let max_abs = hr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let max_err = hf
            .iter()
            .zip(hr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs > 1e-3 && max_err < 1e-3 * max_abs.max(1.0),
            "shexp_fused_multi rows={rows} max_err={max_err} max_abs={max_abs}"
        );
        eprintln!(
            "PARITY shexp_fused_multi rows={rows}: max_err={max_err:.6} / max_abs={max_abs:.4}"
        );
    }
}
// ---------------------------------------------------------------------------
// rows=25..=32 verification family + batch64 family + shared-expert verify
// (absorbed from verify_gemm32.rs, verify_bf16_gemm32.rs, verify_shared.rs,
// verify_lowbatch_kernels.rs track2 and verify_batch64_cuda.rs).
// ---------------------------------------------------------------------------
#[test]
fn cuda_gemm_verify32_family_parity() {
    let stream = gpu_stream_or_skip!();
    const IN: usize = 2048;
    const MAX_ROWS: usize = 34;
    const TAIL: usize = 256;
    const ROW_BYTES: usize = (IN / 32) * 48;
    let mut st = 0x9e37_79b9_7f4a_7c15u64;
    let x: Vec<f32> = (0..MAX_ROWS * IN).map(|_| lcg_signed(&mut st) * 0.4).collect();
    let d_x = upload_f32(&x, &stream);
    let mut d_xq = DeviceBuf::alloc(MAX_ROWS * ROW_BYTES).unwrap();
    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            d_x.as_ptr() as *const f32, d_xq.as_mut_ptr(),
            MAX_ROWS as i32, IN as i32, stream.raw(),
        )
    })
    .unwrap();
    let xq_row = |r: usize| unsafe {
        (d_xq.as_ptr() as *const u8).add(r * ROW_BYTES) as *const c_void
    };
    // ---- 1. qwen4_gemm_preq_verify32 (out_dim=4096, rows 26/28/30/32) ----
    {
        let out_dim = 4096usize;
        let w = build_q8_soa(out_dim, IN, 0x1010_0000);
        let d_w = upload_bytes(&w, &stream);
        let mut d_out = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL).unwrap();
        let mut d_ref = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL).unwrap();
        let w_ptr = d_w.as_ptr();
        let o_ptr = d_out.as_mut_ptr() as *mut f32;
        let r_ptr = d_ref.as_mut_ptr() as *mut f32;
        for &r in &[0i32, 24, 25, 27, 29, 31, 33, 34] {
            let rc = unsafe {
                ffi::barbatos_qwen4_gemm_preq_verify32_f32(
                    w_ptr, xq_row(0), o_ptr, r, out_dim as i32, IN as i32, stream.raw(),
                )
            };
            assert_ne!(rc, 0, "preq_verify32 must reject rows={r}");
        }
        let rc = unsafe {
            ffi::barbatos_qwen4_gemm_preq_verify32_f32(
                w_ptr, xq_row(0), o_ptr, 26, 2048, IN as i32, stream.raw(),
            )
        };
        assert_ne!(rc, 0, "preq_verify32 must reject out_dim=2048");
        let rc = unsafe {
            ffi::barbatos_qwen4_gemm_preq_verify32_f32(
                std::ptr::null(), xq_row(0), o_ptr, 26, out_dim as i32, IN as i32, stream.raw(),
            )
        };
        assert_ne!(rc, 0, "preq_verify32 must reject null w");
        for &rows in &[26usize, 28, 30, 32] {
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        w_ptr, xq_row(r), r_ptr.add(r * out_dim),
                        1, out_dim as i32, IN as i32, stream.raw(),
                    )
                })
                .unwrap();
            }
            poison_one(&mut d_out, &stream);
            check(unsafe {
                ffi::barbatos_qwen4_gemm_preq_verify32_f32(
                    w_ptr, xq_row(0), o_ptr, rows as i32, out_dim as i32, IN as i32, stream.raw(),
                )
            })
            .unwrap();
            let got = read_f32(&d_out, rows * out_dim, &stream);
            let rf = read_f32(&d_ref, rows * out_dim, &stream);
            check_vs_ref(&format!("preq_verify32 rows={rows}"), &got, &rf, 1e-3);
            check_tail(&format!("preq_verify32 rows={rows}"), &d_out, rows * out_dim * 4, &stream);
        }
        let guard = StreamCaptureGuard::begin(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gemm_preq_verify32_f32(
                w_ptr, xq_row(0), o_ptr, 26, out_dim as i32, IN as i32, stream.raw(),
            )
        })
        .unwrap();
        let graph = guard.finish().unwrap();
        poison_one(&mut d_out, &stream);
        graph.launch(&stream).unwrap();
        let got = read_f32(&d_out, 26 * out_dim, &stream);
        let rf = read_f32(&d_ref, 26 * out_dim, &stream);
        check_vs_ref("preq_verify32 graph rows=26", &got, &rf, 1e-3);
    }
    // ---- 2. qwen4_gemm_q6_verify32 (six-way Q6 topology, rows 26/28/30/32) ----
    {
        let dims: [usize; 6] = [8192, 512, 512, 512, 128, 0];
        let mut d = [0i32; 6];
        let mut w_bufs: Vec<DeviceBuf> = Vec::new();
        for (k, &dim) in dims.iter().enumerate() {
            d[k] = dim as i32;
            if dim > 0 {
                w_bufs.push(upload_bytes(&build_q8_soa(dim, IN, 0x2200 + k as u64), &stream));
            }
        }
        let mut w_ptr: [*const c_void; 6] = [std::ptr::null(); 6];
        let mut wi = 0usize;
        for k in 0..6 {
            if dims[k] > 0 {
                w_ptr[k] = w_bufs[wi].as_ptr();
                wi += 1;
            }
        }
        let mut out_bufs: Vec<DeviceBuf> = dims.iter().filter(|&&v| v > 0)
            .map(|&v| DeviceBuf::alloc(MAX_ROWS * v * 4 + TAIL).unwrap()).collect();
        let mut ref_bufs: Vec<DeviceBuf> = dims.iter().filter(|&&v| v > 0)
            .map(|&v| DeviceBuf::alloc(MAX_ROWS * v * 4 + TAIL).unwrap()).collect();
        let mut out_p: [*mut f32; 6] = [std::ptr::null_mut(); 6];
        let mut ref_p: [*mut f32; 6] = [std::ptr::null_mut(); 6];
        let mut oi = 0usize;
        for k in 0..6 {
            if dims[k] > 0 {
                out_p[k] = out_bufs[oi].as_mut_ptr() as *mut f32;
                ref_p[k] = ref_bufs[oi].as_mut_ptr() as *mut f32;
                oi += 1;
            }
        }
        macro_rules! q6_call {
            ($f:ident, $arr:ident, $xq:expr, $rows:expr) => {
                unsafe {
                    ffi::$f(
                        w_ptr[0], $arr[0], d[0], w_ptr[1], $arr[1], d[1],
                        w_ptr[2], $arr[2], d[2], w_ptr[3], $arr[3], d[3],
                        w_ptr[4], $arr[4], d[4], w_ptr[5], $arr[5], d[5],
                        $xq, $rows, IN as i32, stream.raw(),
                    )
                }
            };
        }
        for &r in &[0i32, 24, 25, 27, 29, 31, 33, 34] {
            let rc = q6_call!(barbatos_qwen4_gemm_q6_verify32_f32, out_p, xq_row(0), r);
            assert_ne!(rc, 0, "q6_verify32 must reject rows={r}");
        }
        let rc = q6_call!(barbatos_qwen4_gemm_q6_verify32_f32, out_p, xq_row(0), 26);
        assert_eq!(rc, 0, "q6_verify32 accepts even rows=26");
        for &rows in &[26usize, 28, 30, 32] {
            for r in 0..rows {
                let mut row_ref: [*mut f32; 6] = [std::ptr::null_mut(); 6];
                for k in 0..6 {
                    if dims[k] > 0 { row_ref[k] = ref_p[k].wrapping_add(r * dims[k]); }
                }
                let rc = q6_call!(barbatos_q8_0_soa_gemm_q6_preq_f32, row_ref, xq_row(r), 1);
                assert_eq!(rc, 0, "q6 reference rows={r}");
            }
            let rc = q6_call!(barbatos_qwen4_gemm_q6_verify32_f32, out_p, xq_row(0), rows as i32);
            assert_eq!(rc, 0, "q6_verify32 rows={rows}");
            let mut idx = 0usize;
            for (k, &dim) in dims.iter().enumerate() {
                if dim == 0 { continue; }
                let got = read_f32(&out_bufs[idx], rows * dim, &stream);
                let rf = read_f32(&ref_bufs[idx], rows * dim, &stream);
                check_vs_ref(&format!("q6_verify32 rows={rows} slot={k}"), &got, &rf, 1e-3);
                check_tail(&format!("q6_verify32 rows={rows} slot={k}"),
                    &out_bufs[idx], rows * dim * 4, &stream);
                idx += 1;
            }
        }
    }
    // ---- 3. bf16_gemm_32 (rows 25..=32, rejection outside window) ----
    {
        let out_dim = 256usize;
        let w = build_bf16(out_dim, IN, 0xb000);
        let d_w = upload_bytes(&w, &stream);
        let mut d_out = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL).unwrap();
        let mut d_ref = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL).unwrap();
        let wb = d_w.as_ptr() as *const u16;
        let xb = d_x.as_ptr() as *const f32;
        let o = d_out.as_mut_ptr() as *mut f32;
        let rf = d_ref.as_mut_ptr() as *mut f32;
        for (label, rows, od, id) in [
            ("rows=24", 24, out_dim, IN), ("rows=33", 33, out_dim, IN),
            ("out=8208", 26, 8208, IN), ("in=2016", 26, out_dim, 2016),
        ] {
            let rc = unsafe {
                ffi::barbatos_bf16_gemm_32_f32(
                    wb, xb, o, rows as i32, od as i32, id as i32, stream.raw(),
                )
            };
            assert_ne!(rc, 0, "bf16_gemm_32 must reject {label}");
        }
        for &rows in &[25usize, 26, 28, 30, 31, 32] {
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        wb, xb.add(r * IN), rf.add(r * out_dim),
                        1, out_dim as i32, IN as i32, stream.raw(),
                    )
                })
                .unwrap();
            }
            poison_one(&mut d_out, &stream);
            check(unsafe {
                ffi::barbatos_bf16_gemm_32_f32(
                    wb, xb, o, rows as i32, out_dim as i32, IN as i32, stream.raw(),
                )
            })
            .unwrap();
            let got = read_f32(&d_out, rows * out_dim, &stream);
            let rf_v = read_f32(&d_ref, rows * out_dim, &stream);
            check_vs_ref(&format!("bf16_gemm_32 rows={rows}"), &got, &rf_v, 1e-3);
            check_tail(&format!("bf16_gemm_32 rows={rows}"), &d_out, rows * out_dim * 4, &stream);
        }
    }
    // ---- 4. q8_0_soa_gemm_preq_outproj32 (2048x4096, rows 25..=32) ----
    {
        let out_dim = 2048usize;
        let in_dim = 4096usize;
        let mut st2 = 0xc000u64;
        let xo: Vec<f32> = (0..MAX_ROWS * in_dim).map(|_| lcg_signed(&mut st2) * 0.4).collect();
        let d_ox = upload_f32(&xo, &stream);
        let rb = (in_dim / 32) * 48;
        let mut d_oq = DeviceBuf::alloc(MAX_ROWS * rb).unwrap();
        check(unsafe {
            ffi::barbatos_quantize_q8_1_f32(
                d_ox.as_ptr() as *const f32, d_oq.as_mut_ptr(),
                MAX_ROWS as i32, in_dim as i32, stream.raw(),
            )
        })
        .unwrap();
        let w = build_q8_soa(out_dim, in_dim, 0xc100);
        let d_w = upload_bytes(&w, &stream);
        let mut d_out = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL).unwrap();
        let mut d_ref = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL).unwrap();
        let w_ptr = d_w.as_ptr();
        let xq = |r: usize| unsafe { (d_oq.as_ptr() as *const u8).add(r * rb) as *const c_void };
        let o = d_out.as_mut_ptr() as *mut f32;
        let rf = d_ref.as_mut_ptr() as *mut f32;
        for (label, rows, od, id) in [
            ("rows=24", 24, out_dim, in_dim), ("rows=33", 33, out_dim, in_dim),
            ("out=256", 26, 256, in_dim), ("in=4032", 26, out_dim, 4032),
        ] {
            let rc = unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_outproj32_f32(
                    w_ptr, xq(0), o, rows as i32, od as i32, id as i32, stream.raw(),
                )
            };
            assert_ne!(rc, 0, "outproj32 must reject {label}");
        }
        for &rows in &[25usize, 26, 28, 30, 31, 32] {
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        w_ptr, xq(r), rf.add(r * out_dim),
                        1, out_dim as i32, in_dim as i32, stream.raw(),
                    )
                })
                .unwrap();
            }
            poison_one(&mut d_out, &stream);
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_outproj32_f32(
                    w_ptr, xq(0), o, rows as i32, out_dim as i32, in_dim as i32, stream.raw(),
                )
            })
            .unwrap();
            let got = read_f32(&d_out, rows * out_dim, &stream);
            let rf_v = read_f32(&d_ref, rows * out_dim, &stream);
            check_vs_ref(&format!("outproj32 rows={rows}"), &got, &rf_v, 1e-3);
            check_tail(&format!("outproj32 rows={rows}"), &d_out, rows * out_dim * 4, &stream);
        }
    }
}
#[test]
fn cuda_batch64_and_shexp_family_parity() {
    let stream = gpu_stream_or_skip!();
    const IN: usize = 2048;
    const MAX_ROWS: usize = 64;
    const TAIL: usize = 256;
    const ROW_BYTES: usize = (IN / 32) * 48;
    let mut st = 0xb100u64;
    let x: Vec<f32> = (0..MAX_ROWS * IN).map(|_| lcg_signed(&mut st) * 0.4).collect();
    let d_x = upload_f32(&x, &stream);
    let mut d_xq = DeviceBuf::alloc(MAX_ROWS * ROW_BYTES).unwrap();
    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            d_x.as_ptr() as *const f32, d_xq.as_mut_ptr(),
            MAX_ROWS as i32, IN as i32, stream.raw(),
        )
    })
    .unwrap();
    let xq_row = |r: usize| unsafe {
        (d_xq.as_ptr() as *const u8).add(r * ROW_BYTES) as *const c_void
    };
    let rows64 = [33usize, 48, 63, 64];
    // ---- 1. qwen4_gemm_preq_batch64 (2048 & 4096 out_dim) ----
    for &out_dim in &[2048usize, 4096] {
        let w = build_q8_soa(out_dim, IN, 0x9000 + out_dim as u64);
        let d_w = upload_bytes(&w, &stream);
        let mut d_out = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL).unwrap();
        let mut d_ref = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL).unwrap();
        let w_ptr = d_w.as_ptr();
        let o = d_out.as_mut_ptr() as *mut f32;
        let rf = d_ref.as_mut_ptr() as *mut f32;
        for &bad in &[0i32, 24, 65] {
            let rc = unsafe {
                ffi::barbatos_qwen4_gemm_preq_batch64_f32(
                    w_ptr, xq_row(0), o, bad, out_dim as i32, IN as i32, stream.raw(),
                )
            };
            assert_ne!(rc, 0, "preq_batch64 out_dim={out_dim} rejects rows={bad}");
        }
        for &rows in &rows64 {
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        w_ptr, xq_row(r), rf.add(r * out_dim),
                        1, out_dim as i32, IN as i32, stream.raw(),
                    )
                })
                .unwrap();
            }
            poison_one(&mut d_out, &stream);
            check(unsafe {
                ffi::barbatos_qwen4_gemm_preq_batch64_f32(
                    w_ptr, xq_row(0), o, rows as i32, out_dim as i32, IN as i32, stream.raw(),
                )
            })
            .unwrap();
            let got = read_f32(&d_out, rows * out_dim, &stream);
            let rf_v = read_f32(&d_ref, rows * out_dim, &stream);
            check_vs_ref(&format!("preq_batch64 rows={rows} out={out_dim}"), &got, &rf_v, 1e-3);
            check_tail(&format!("preq_batch64 rows={rows} out={out_dim}"),
                &d_out, rows * out_dim * 4, &stream);
        }
    }
    // ---- 2. qwen4_gemm_q6_batch64 ----
    {
        let dims: [usize; 6] = [8192, 512, 512, 512, 128, 0];
        let mut d = [0i32; 6];
        let mut w_bufs: Vec<DeviceBuf> = Vec::new();
        for (k, &dim) in dims.iter().enumerate() {
            d[k] = dim as i32;
            if dim > 0 {
                w_bufs.push(upload_bytes(&build_q8_soa(dim, IN, 0xc200 + k as u64), &stream));
            }
        }
        let mut w_ptr: [*const c_void; 6] = [std::ptr::null(); 6];
        let mut wi = 0usize;
        for k in 0..6 {
            if dims[k] > 0 { w_ptr[k] = w_bufs[wi].as_ptr(); wi += 1; }
        }
        let mut out_bufs: Vec<DeviceBuf> = dims.iter().filter(|&&v| v > 0)
            .map(|&v| DeviceBuf::alloc(MAX_ROWS * v * 4 + TAIL).unwrap()).collect();
        let mut ref_bufs: Vec<DeviceBuf> = dims.iter().filter(|&&v| v > 0)
            .map(|&v| DeviceBuf::alloc(MAX_ROWS * v * 4 + TAIL).unwrap()).collect();
        let mut out_p: [*mut f32; 6] = [std::ptr::null_mut(); 6];
        let mut ref_p: [*mut f32; 6] = [std::ptr::null_mut(); 6];
        let mut idx = 0usize;
        for k in 0..6 {
            if dims[k] > 0 {
                out_p[k] = out_bufs[idx].as_mut_ptr() as *mut f32;
                ref_p[k] = ref_bufs[idx].as_mut_ptr() as *mut f32;
                idx += 1;
            }
        }
        macro_rules! q6b {
            ($f:ident, $arr:ident, $xq:expr, $rows:expr) => {
                unsafe {
                    ffi::$f(
                        w_ptr[0], $arr[0], d[0], w_ptr[1], $arr[1], d[1],
                        w_ptr[2], $arr[2], d[2], w_ptr[3], $arr[3], d[3],
                        w_ptr[4], $arr[4], d[4], w_ptr[5], $arr[5], d[5],
                        $xq, $rows, IN as i32, stream.raw(),
                    )
                }
            };
        }
        for &bad in &[0i32, 24, 65] {
            let rc = q6b!(barbatos_qwen4_gemm_q6_batch64_f32, out_p, xq_row(0), bad);
            assert_ne!(rc, 0, "q6_batch64 must reject rows={bad}");
        }
        for &rows in &rows64 {
            for r in 0..rows {
                let mut row_ref: [*mut f32; 6] = [std::ptr::null_mut(); 6];
                for k in 0..6 {
                    if dims[k] > 0 { row_ref[k] = ref_p[k].wrapping_add(r * dims[k]); }
                }
                let rc = q6b!(barbatos_q8_0_soa_gemm_q6_preq_f32, row_ref, xq_row(r), 1);
                assert_eq!(rc, 0, "q6_batch64 reference rows={r}");
            }
            let rc = q6b!(barbatos_qwen4_gemm_q6_batch64_f32, out_p, xq_row(0), rows as i32);
            assert_eq!(rc, 0, "q6_batch64 rows={rows}");
            let mut idx = 0usize;
            for (k, &dim) in dims.iter().enumerate() {
                if dim == 0 { continue; }
                let got = read_f32(&out_bufs[idx], rows * dim, &stream);
                let rf = read_f32(&ref_bufs[idx], rows * dim, &stream);
                check_vs_ref(&format!("q6_batch64 rows={rows} slot={k}"), &got, &rf, 1e-3);
                check_tail(&format!("q6_batch64 rows={rows} slot={k}"),
                    &out_bufs[idx], rows * dim * 4, &stream);
                idx += 1;
            }
        }
    }
    // ---- 3. bf16_gemm_64 (256x2048 and 32x2048) ----
    for &(out_dim, in_dim) in &[(256usize, IN), (32, IN)] {
        let w = build_bf16(out_dim, in_dim, 0xb000 + out_dim as u64);
        let d_w = upload_bytes(&w, &stream);
        let mut d_out = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL).unwrap();
        let mut d_ref = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL).unwrap();
        let wb = d_w.as_ptr() as *const u16;
        let xb = d_x.as_ptr() as *const f32;
        let o = d_out.as_mut_ptr() as *mut f32;
        let rf = d_ref.as_mut_ptr() as *mut f32;
        for &bad in &[0i32, 24, 65] {
            let rc = unsafe {
                ffi::barbatos_bf16_gemm_64_f32(
                    wb, xb, o, bad, out_dim as i32, in_dim as i32, stream.raw(),
                )
            };
            assert_ne!(rc, 0, "bf16_gemm_64 {out_dim} rejects rows={bad}");
        }
        for &rows in &rows64 {
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        wb, xb.add(r * in_dim), rf.add(r * out_dim),
                        1, out_dim as i32, in_dim as i32, stream.raw(),
                    )
                })
                .unwrap();
            }
            poison_one(&mut d_out, &stream);
            check(unsafe {
                ffi::barbatos_bf16_gemm_64_f32(
                    wb, xb, o, rows as i32, out_dim as i32, in_dim as i32, stream.raw(),
                )
            })
            .unwrap();
            let got = read_f32(&d_out, rows * out_dim, &stream);
            let rf_v = read_f32(&d_ref, rows * out_dim, &stream);
            check_vs_ref(&format!("bf16_gemm_64 rows={rows} out={out_dim}"), &got, &rf_v, 1e-3);
            check_tail(&format!("bf16_gemm_64 rows={rows} out={out_dim}"),
                &d_out, rows * out_dim * 4, &stream);
        }
    }
    // ---- 4. Shared expert: verify32, batch64 and fused 1-row ----
    {
        const OUT_DIM: usize = 2048;
        const N_FF: usize = 512;
        let d_wg = upload_bytes(&build_q8_soa(N_FF, IN, 0x4444), &stream);
        let d_wu = upload_bytes(&build_q8_soa(N_FF, IN, 0x5555), &stream);
        let d_wd = upload_bytes(&build_q8_soa(OUT_DIM, N_FF, 0x6666), &stream);
        let mut st2 = 0x7777u64;
        let gate_inp: Vec<u16> = (0..IN).map(|_| f32_to_bf16_bits(lcg_signed(&mut st2) * 0.05)).collect();
        let d_gi = upload_bytes(u16_as_bytes(&gate_inp), &stream);
        let mut d_hidden = DeviceBuf::alloc(MAX_ROWS * N_FF * 4 + TAIL).unwrap();
        let mut d_hid_ref = DeviceBuf::alloc(MAX_ROWS * N_FF * 4 + TAIL).unwrap();
        let mut d_sig = DeviceBuf::alloc(MAX_ROWS * 4 + TAIL).unwrap();
        let mut d_sig_ref = DeviceBuf::alloc(MAX_ROWS * 4 + TAIL).unwrap();
        let mut d_out = DeviceBuf::alloc(MAX_ROWS * OUT_DIM * 4 + TAIL).unwrap();
        let mut d_out_ref = DeviceBuf::alloc(MAX_ROWS * OUT_DIM * 4 + TAIL).unwrap();
        let mut d_hq = DeviceBuf::alloc(MAX_ROWS * (N_FF / 32) * 48).unwrap();
        let mut d_so = DeviceBuf::alloc(MAX_ROWS * OUT_DIM * 4).unwrap();
        let zero_with_tail = |rows: usize, elems: usize| -> Vec<u8> {
            let used = rows * elems * 4;
            let mut v = vec![0u8; used + TAIL];
            v[used..].fill(POISON);
            v
        };
        let reference = |rows: usize, d_hidden: &mut DeviceBuf, d_sig: &mut DeviceBuf,
                         d_out: &mut DeviceBuf, d_hq: &mut DeviceBuf, d_so: &mut DeviceBuf| {
            let zero_h = vec![0u8; rows * OUT_DIM * 4];
            d_out.copy_from_host_async(&zero_h, &stream).unwrap();
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    d_wg.as_ptr(), d_wu.as_ptr(), d_xq.as_ptr(),
                    d_hidden.as_mut_ptr() as *mut f32,
                    rows as i32, N_FF as i32, IN as i32, stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_hidden.as_ptr() as *const f32, d_hq.as_mut_ptr(),
                    rows as i32, N_FF as i32, stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_wd.as_ptr(), d_hq.as_ptr(), d_so.as_mut_ptr() as *mut f32,
                    rows as i32, OUT_DIM as i32, N_FF as i32, stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    d_gi.as_ptr() as *const u16, d_x.as_ptr() as *const f32,
                    d_sig.as_mut_ptr() as *mut f32,
                    rows as i32, 1, IN as i32, stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_shared_expert_gate_add_f32(
                    d_out.as_mut_ptr() as *mut f32, d_so.as_ptr() as *const f32,
                    d_sig.as_ptr() as *const f32,
                    rows as i32, OUT_DIM as i32, stream.raw(),
                )
            })
            .unwrap();
        };
        // verify32 (rows 26/28/30/32) & batch64 (rows 33/48/63/64)
        let cases: [(&str, &[usize], bool); 2] = [
            ("shexp_verify32", &[26, 28, 30, 32], false),
            ("shexp_batch64", &[33, 48, 63, 64], true),
        ];
        for &(label, rows_list, batch64) in &cases {
            for &rows in rows_list {
                reference(rows, &mut d_hid_ref, &mut d_sig_ref, &mut d_out_ref, &mut d_hq, &mut d_so);
                let base = zero_with_tail(rows, OUT_DIM);
                d_out.copy_from_host_async(&base, &stream).unwrap();
                d_hidden.copy_from_host_async(&vec![POISON; d_hidden.bytes()], &stream).unwrap();
                let rc = unsafe {
                    if batch64 {
                        ffi::barbatos_qwen4_shexp_batch64_f32(
                            d_wg.as_ptr(), d_wu.as_ptr(), d_wd.as_ptr(),
                            d_gi.as_ptr() as *const u16, d_xq.as_ptr(),
                            d_x.as_ptr() as *const f32,
                            d_hidden.as_mut_ptr() as *mut f32,
                            d_sig.as_mut_ptr() as *mut f32,
                            d_out.as_mut_ptr() as *mut f32,
                            rows as i32, OUT_DIM as i32, N_FF as i32, IN as i32, stream.raw(),
                        )
                    } else {
                        ffi::barbatos_qwen4_shexp_verify32_f32(
                            d_wg.as_ptr(), d_wu.as_ptr(), d_wd.as_ptr(),
                            d_gi.as_ptr() as *const u16, d_xq.as_ptr(),
                            d_x.as_ptr() as *const f32,
                            d_hidden.as_mut_ptr() as *mut f32,
                            d_sig.as_mut_ptr() as *mut f32,
                            d_out.as_mut_ptr() as *mut f32,
                            rows as i32, OUT_DIM as i32, N_FF as i32, IN as i32, stream.raw(),
                        )
                    }
                };
                assert_eq!(rc, 0, "{label} rows={rows}");
                let got_h = read_f32(&d_hidden, rows * N_FF, &stream);
                let ref_h = read_f32(&d_hid_ref, rows * N_FF, &stream);
                check_vs_ref(&format!("{label} hidden rows={rows}"), &got_h, &ref_h, 2e-3);
                let got_s = read_f32(&d_sig, rows, &stream);
                let ref_s = read_f32(&d_sig_ref, rows, &stream);
                check_vs_ref(&format!("{label} sig rows={rows}"), &got_s, &ref_s, 1e-3);
                let got = read_f32(&d_out, rows * OUT_DIM, &stream);
                let rf = read_f32(&d_out_ref, rows * OUT_DIM, &stream);
                check_vs_ref(&format!("{label} out rows={rows}"), &got, &rf, 2e-3);
                check_tail(&format!("{label} out rows={rows}"), &d_out, rows * OUT_DIM * 4, &stream);
            }
            for &bad in &[0i32, 24, 25, 33, 65] {
                let rc = unsafe {
                    if batch64 {
                        ffi::barbatos_qwen4_shexp_batch64_f32(
                            d_wg.as_ptr(), d_wu.as_ptr(), d_wd.as_ptr(),
                            d_gi.as_ptr() as *const u16, d_xq.as_ptr(),
                            d_x.as_ptr() as *const f32,
                            d_hidden.as_mut_ptr() as *mut f32,
                            d_sig.as_mut_ptr() as *mut f32,
                            d_out.as_mut_ptr() as *mut f32,
                            bad, OUT_DIM as i32, N_FF as i32, IN as i32, stream.raw(),
                        )
                    } else {
                        ffi::barbatos_qwen4_shexp_verify32_f32(
                            d_wg.as_ptr(), d_wu.as_ptr(), d_wd.as_ptr(),
                            d_gi.as_ptr() as *const u16, d_xq.as_ptr(),
                            d_x.as_ptr() as *const f32,
                            d_hidden.as_mut_ptr() as *mut f32,
                            d_sig.as_mut_ptr() as *mut f32,
                            d_out.as_mut_ptr() as *mut f32,
                            bad, OUT_DIM as i32, N_FF as i32, IN as i32, stream.raw(),
                        )
                    }
                };
                assert_ne!(rc, 0, "{label} must reject rows={bad}");
            }
        }
        // fused 1-row path vs assembled 1-row reference
        {
            let zero = vec![0u8; OUT_DIM * 4];
            d_out_ref.copy_from_host_async(&zero, &stream).unwrap();
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    d_wg.as_ptr(), d_wu.as_ptr(), d_xq.as_ptr(),
                    d_hid_ref.as_mut_ptr() as *mut f32, 1, N_FF as i32, IN as i32, stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_hid_ref.as_ptr() as *const f32, d_hq.as_mut_ptr(),
                    1, N_FF as i32, stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_wd.as_ptr(), d_hq.as_ptr(), d_so.as_mut_ptr() as *mut f32,
                    1, OUT_DIM as i32, N_FF as i32, stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    d_gi.as_ptr() as *const u16, d_x.as_ptr() as *const f32,
                    d_sig_ref.as_mut_ptr() as *mut f32, 1, 1, IN as i32, stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_shared_expert_gate_add_f32(
                    d_out_ref.as_mut_ptr() as *mut f32, d_so.as_ptr() as *const f32,
                    d_sig_ref.as_ptr() as *const f32, 1, OUT_DIM as i32, stream.raw(),
                )
            })
            .unwrap();
            d_out.copy_from_host_async(&zero, &stream).unwrap();
            let rc = unsafe {
                ffi::barbatos_q8_0_soa_shexp_fused_1row_f32(
                    d_wg.as_ptr(), d_wu.as_ptr(), d_wd.as_ptr(),
                    d_gi.as_ptr() as *const u16, d_x.as_ptr() as *const f32,
                    d_hidden.as_mut_ptr() as *mut f32, d_sig.as_mut_ptr() as *mut f32,
                    d_out.as_mut_ptr() as *mut f32,
                    OUT_DIM as i32, N_FF as i32, IN as i32, stream.raw(),
                )
            };
            assert_eq!(rc, 0, "shexp_fused_1row");
            let got = read_f32(&d_out, OUT_DIM, &stream);
            let rf = read_f32(&d_out_ref, OUT_DIM, &stream);
            check_vs_ref("shexp_fused_1row", &got, &rf, 2e-3);
            let rc = unsafe {
                ffi::barbatos_q8_0_soa_shexp_fused_1row_f32(
                    std::ptr::null(), d_wu.as_ptr(), d_wd.as_ptr(),
                    d_gi.as_ptr() as *const u16, d_x.as_ptr() as *const f32,
                    d_hidden.as_mut_ptr() as *mut f32, d_sig.as_mut_ptr() as *mut f32,
                    d_out.as_mut_ptr() as *mut f32,
                    OUT_DIM as i32, N_FF as i32, IN as i32, stream.raw(),
                )
            };
            assert_ne!(rc, 0, "shexp_fused_1row must reject null gate weight");
        }
    }
}
