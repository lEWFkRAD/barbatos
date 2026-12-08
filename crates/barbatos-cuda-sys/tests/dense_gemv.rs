mod common;

use std::ffi::c_void;

use barbatos_cuda_sys::*;
#[allow(unused_imports)]
use common::{bytes_as_f32, bytes_as_i32, f32_as_bytes};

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
    const RANK: usize = 64;
    const CTRL_DIM: usize = 137; // non-64 multiple tail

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
    let u16_as_bytes = |s: &[u16]| -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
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

    // ---- 2. barbatos_ctrl_down_bf16 (BF16 tile64 MMA vs rows=1 reference, 3 slots) ----
    let d_h: Vec<Vec<u16>> = (0..3)
        .map(|_| (0..RANK * IN_DIM).map(|_| f32_to_bf16(next_f())).collect())
        .collect();
    let pair_h: Vec<f32> = (0..3 * ROWS * IN_DIM).map(|_| next_f()).collect();
    let mut d_devs: Vec<DeviceBuf> = Vec::new();
    for s in 0..3 {
        let mut b = DeviceBuf::alloc(d_h[s].len() * 2).unwrap();
        b.copy_from_host_async(u16_as_bytes(&d_h[s]), &stream)
            .unwrap();
        d_devs.push(b);
    }
    let mut pair_dev = DeviceBuf::alloc(pair_h.len() * 4).unwrap();
    pair_dev
        .copy_from_host_async(f32_as_bytes(&pair_h), &stream)
        .unwrap();
    let mut z_mma = DeviceBuf::alloc(3 * ROWS * RANK * 4).unwrap();
    let mut z_ref = DeviceBuf::alloc(3 * ROWS * RANK * 4).unwrap();

    check(unsafe {
        ffi::barbatos_ctrl_down_bf16(
            d_devs[0].as_ptr() as *const u16,
            d_devs[1].as_ptr() as *const u16,
            d_devs[2].as_ptr() as *const u16,
            pair_dev.as_ptr() as *const f32,
            z_mma.as_mut_ptr() as *mut f32,
            3,
            ROWS as i32,
            RANK as i32,
            IN_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    for s in 0..3 {
        for r in 0..ROWS {
            check(unsafe {
                ffi::barbatos_ctrl_down_bf16(
                    d_devs[s].as_ptr() as *const u16,
                    d_devs[s].as_ptr() as *const u16,
                    d_devs[s].as_ptr() as *const u16,
                    (pair_dev.as_ptr() as *const f32).add((s * ROWS + r) * IN_DIM),
                    (z_ref.as_mut_ptr() as *mut f32).add((s * ROWS + r) * RANK),
                    1,
                    1,
                    RANK as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
    }
    let mut zmb = vec![0u8; 3 * ROWS * RANK * 4];
    let mut zrb = vec![0u8; 3 * ROWS * RANK * 4];
    z_mma.copy_to_host_async(&mut zmb, &stream).unwrap();
    z_ref.copy_to_host_async(&mut zrb, &stream).unwrap();
    stream.sync().unwrap();
    let (zm, zr) = (bytes_as_f32(&zmb), bytes_as_f32(&zrb));
    let mut z_err = 0.0f32;
    let mut z_abs = 0.0f32;
    for i in 0..zr.len() {
        assert!(zr[i].is_finite() && zm[i].is_finite());
        z_abs = z_abs.max(zr[i].abs());
        z_err = z_err.max((zr[i] - zm[i]).abs());
    }
    assert!(z_abs > 1.0);
    assert!(
        z_err < 2e-2 * z_abs,
        "ctrl_down BF16 MMA err={z_err}, abs={z_abs}"
    );

    // ---- 3. barbatos_ctrl_gfb_3x_bf16 (BF16 tile64 MMA vs rows=1 reference, non-64 dim=137) ----
    let dest_h: Vec<f32> = (0..3 * ROWS * CTRL_DIM).map(|_| next_f()).collect();
    let msg_h: Vec<f32> = (0..3 * ROWS * CTRL_DIM).map(|_| next_f()).collect();
    let z_in_h: Vec<f32> = (0..3 * ROWS * RANK).map(|_| next_f() * 0.25).collect();
    let mut dest_dev = DeviceBuf::alloc(dest_h.len() * 4).unwrap();
    let mut msg_dev = DeviceBuf::alloc(msg_h.len() * 4).unwrap();
    let mut zin_dev = DeviceBuf::alloc(z_in_h.len() * 4).unwrap();
    dest_dev
        .copy_from_host_async(f32_as_bytes(&dest_h), &stream)
        .unwrap();
    msg_dev
        .copy_from_host_async(f32_as_bytes(&msg_h), &stream)
        .unwrap();
    zin_dev
        .copy_from_host_async(f32_as_bytes(&z_in_h), &stream)
        .unwrap();

    let mut g_devs = Vec::new();
    let mut f_devs = Vec::new();
    for _ in 0..3 {
        let gh: Vec<u16> = (0..CTRL_DIM * RANK)
            .map(|_| f32_to_bf16(next_f() * 0.3))
            .collect();
        let fh: Vec<u16> = (0..CTRL_DIM * RANK)
            .map(|_| f32_to_bf16(next_f() * 0.3))
            .collect();
        let mut gd = DeviceBuf::alloc(gh.len() * 2).unwrap();
        let mut fd = DeviceBuf::alloc(fh.len() * 2).unwrap();
        gd.copy_from_host_async(u16_as_bytes(&gh), &stream).unwrap();
        fd.copy_from_host_async(u16_as_bytes(&fh), &stream).unwrap();
        g_devs.push(gd);
        f_devs.push(fd);
    }
    let mut gfb_mma = DeviceBuf::alloc(3 * ROWS * CTRL_DIM * 4).unwrap();
    let mut gfb_ref = DeviceBuf::alloc(3 * ROWS * CTRL_DIM * 4).unwrap();

    check(unsafe {
        ffi::barbatos_ctrl_gfb_3x_bf16(
            dest_dev.as_ptr() as *const f32,
            1,
            msg_dev.as_ptr() as *const f32,
            zin_dev.as_ptr() as *const f32,
            g_devs[0].as_ptr() as *const u16,
            f_devs[0].as_ptr() as *const u16,
            g_devs[1].as_ptr() as *const u16,
            f_devs[1].as_ptr() as *const u16,
            g_devs[2].as_ptr() as *const u16,
            f_devs[2].as_ptr() as *const u16,
            gfb_mma.as_mut_ptr() as *mut f32,
            ROWS as i32,
            CTRL_DIM as i32,
            RANK as i32,
            stream.raw(),
        )
    })
    .unwrap();
    for s in 0..3 {
        for r in 0..ROWS {
            check(unsafe {
                ffi::barbatos_ctrl_gain_forget_blend_bf16(
                    (dest_dev.as_ptr() as *const f32).add((s * ROWS + r) * CTRL_DIM),
                    (msg_dev.as_ptr() as *const f32).add((s * ROWS + r) * CTRL_DIM),
                    (zin_dev.as_ptr() as *const f32).add((s * ROWS + r) * RANK),
                    g_devs[s].as_ptr() as *const u16,
                    f_devs[s].as_ptr() as *const u16,
                    (gfb_ref.as_mut_ptr() as *mut f32).add((s * ROWS + r) * CTRL_DIM),
                    1,
                    CTRL_DIM as i32,
                    RANK as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
    }
    let mut gmb = vec![0u8; 3 * ROWS * CTRL_DIM * 4];
    let mut grb = vec![0u8; 3 * ROWS * CTRL_DIM * 4];
    gfb_mma.copy_to_host_async(&mut gmb, &stream).unwrap();
    gfb_ref.copy_to_host_async(&mut grb, &stream).unwrap();
    stream.sync().unwrap();
    let (gm, gr) = (bytes_as_f32(&gmb), bytes_as_f32(&grb));
    let mut g_err = 0.0f32;
    let mut g_abs = 0.0f32;
    for i in 0..gr.len() {
        assert!(gr[i].is_finite() && gm[i].is_finite());
        g_abs = g_abs.max(gr[i].abs());
        g_err = g_err.max((gr[i] - gm[i]).abs());
    }
    assert!(g_abs > 0.1);
    assert!(
        g_err < 2e-2 * g_abs.max(1.0),
        "ctrl_gfb_3x BF16 MMA err={g_err}, abs={g_abs}"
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

        // 1. Verify Q8_0 AoS MMA vs single-row Q8_0 GEMV reference (exact bit/FP32 match!)
        let mut d_wq8 = DeviceBuf::alloc(w_q8.len()).unwrap();
        let mut d_x = DeviceBuf::alloc(x_f32.len() * 4).unwrap();
        let mut d_xq8 = DeviceBuf::alloc(rows * n_blocks * 48).unwrap();
        let mut d_out_mma = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
        let mut d_out_ref = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
        d_wq8.copy_from_host_async(&w_q8, &stream).unwrap();
        d_x.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(x_f32.as_ptr() as *const u8, x_f32.len() * 4) },
            &stream,
        )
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
            ffi::barbatos_q8_0_gemm_preq_f32(
                d_wq8.as_ptr(),
                d_xq8.as_ptr(),
                d_out_mma.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        // Compare against row-by-row `rows=1` reference path!
        for r in 0..rows {
            unsafe {
                let xr = (d_xq8.as_ptr() as *const u8).add(r * n_blocks * 48)
                    as *const std::ffi::c_void;
                let yr = (d_out_ref.as_mut_ptr() as *mut f32).add(r * out_dim);
                check(ffi::barbatos_q8_0_gemm_preq_f32(
                    d_wq8.as_ptr(),
                    xr,
                    yr,
                    1,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            }
        }
        let mut mma_b = vec![0u8; rows * out_dim * 4];
        let mut ref_b = vec![0u8; rows * out_dim * 4];
        d_out_mma.copy_to_host_async(&mut mma_b, &stream).unwrap();
        d_out_ref.copy_to_host_async(&mut ref_b, &stream).unwrap();
        stream.sync().unwrap();
        let y_mma = bytes_as_f32(&mma_b);
        let y_ref = bytes_as_f32(&ref_b);
        let mut max_q8_err = 0.0f32;
        for i in 0..y_mma.len() {
            max_q8_err = max_q8_err.max((y_mma[i] - y_ref[i]).abs());
        }
        assert!(
            max_q8_err < 1e-4,
            "Q8_0 AoS MMA mismatch (rows={rows}, out={out_dim}, in={in_dim}): max_err={max_q8_err}"
        );

        // 2. Verify BF16 tile64 MMA vs CPU reference (for rows >= 16)
        if rows >= 16 {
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
#[ignore = "heavy GPU microbenchmark (>1.8 GiB VRAM)"]
fn cuda_dense_gemv_rows4to8_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    // 2. Microbenchmark real shapes at rows=4, 8
    let bench_gemm = |label: &str, rows: usize, out_dim: usize, in_dim: usize| {
        let n_blocks = in_dim / 32;
        let mut d_w = DeviceBuf::alloc(out_dim * in_dim + out_dim * n_blocks * 2).unwrap();
        let mut d_xq = DeviceBuf::alloc(rows * n_blocks * 48).unwrap();
        let mut d_o = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
        d_w.zero_async(&stream).unwrap();
        d_xq.zero_async(&stream).unwrap();
        d_o.zero_async(&stream).unwrap();
        stream.sync().unwrap();
        for _ in 0..10 {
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
        }
        stream.sync().unwrap();
        let iters = 200usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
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
        }
        stream.sync().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("BENCH gemm {label:22} r={rows} ({out_dim}x{in_dim}): {us:6.2} us");
    };
    for &r in &[4usize, 8] {
        bench_gemm("qwen4_ssm_out", r, 2048, 4096);
        bench_gemm("qwen4_attn_out", r, 2048, 2048);
        bench_gemm("qwen4_shexp_down", r, 2048, 512);
        bench_gemm("inkling_wo", r, 2304, 3072);
        bench_gemm("lm_head_32k", r, 32768, 2048);
    }

    let bench_swiglu = |label: &str, rows: usize, n_ff: usize, in_dim: usize| {
        let n_blocks = in_dim / 32;
        let mut d_w1 = DeviceBuf::alloc(n_ff * in_dim + n_ff * n_blocks * 2).unwrap();
        let mut d_w2 = DeviceBuf::alloc(n_ff * in_dim + n_ff * n_blocks * 2).unwrap();
        let mut d_xq = DeviceBuf::alloc(rows * n_blocks * 48).unwrap();
        let mut d_o = DeviceBuf::alloc(rows * n_ff * 4).unwrap();
        d_w1.zero_async(&stream).unwrap();
        d_w2.zero_async(&stream).unwrap();
        d_xq.zero_async(&stream).unwrap();
        d_o.zero_async(&stream).unwrap();
        stream.sync().unwrap();
        for _ in 0..10 {
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    d_w1.as_ptr(),
                    d_w2.as_ptr(),
                    d_xq.as_ptr(),
                    d_o.as_mut_ptr() as *mut f32,
                    rows as i32,
                    n_ff as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let iters = 200usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    d_w1.as_ptr(),
                    d_w2.as_ptr(),
                    d_xq.as_ptr(),
                    d_o.as_mut_ptr() as *mut f32,
                    rows as i32,
                    n_ff as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("BENCH swiglu {label:20} r={rows} ({n_ff}x{in_dim}): {us:6.2} us");
    };
    for &r in &[4usize, 8] {
        bench_swiglu("qwen4_shexp", r, 512, 2048);
        bench_swiglu("qwen4_df2_mlp", r, 6144, 2048);
        bench_swiglu("inkling_df2_mlp", r, 6144, 2304);
    }

    // BF16 small_out benchmark (rows=7, 1x2048)
    {
        let mut d_wb = DeviceBuf::alloc(2048 * 2).unwrap();
        let mut d_x = DeviceBuf::alloc(8 * 2048 * 4).unwrap();
        let mut d_o = DeviceBuf::alloc(8 * 4).unwrap();
        d_wb.zero_async(&stream).unwrap();
        d_x.zero_async(&stream).unwrap();
        d_o.zero_async(&stream).unwrap();
        for &r in &[1usize, 4, 7, 8] {
            for _ in 0..10 {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        d_wb.as_ptr() as *const u16,
                        d_x.as_ptr() as *const f32,
                        d_o.as_mut_ptr() as *mut f32,
                        r as i32,
                        1,
                        2048,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            let iters = 500usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        d_wb.as_ptr() as *const u16,
                        d_x.as_ptr() as *const f32,
                        d_o.as_mut_ptr() as *mut f32,
                        r as i32,
                        1,
                        2048,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!("BENCH bf16_small_out       r={r} (1x2048): {us:6.2} us");
        }
    }

    // 3. Prefill & quantize benchmarks (rows=512, 1024)
    for &r in &[512usize, 1024] {
        bench_gemm("prefill_hc_down", r, 256, 8192);
        bench_gemm("prefill_ssm_out", r, 2048, 4096);
        bench_swiglu("prefill_shexp", r, 512, 2048);
    }
    // BF16 prefill router (256x2048) & hc_down (256x8192) + F32 inkling router (128x2304)
    for &(label, rows, od, id) in &[
        ("bf16_router_r8", 8usize, 256usize, 2048usize),
        ("bf16_router_r512", 512, 256, 2048),
        ("bf16_hc_down_r512", 512, 256, 8192),
        ("bf16_lmhead32k_r8", 8, 32768, 2048),
    ] {
        let mut d_wb = DeviceBuf::alloc(od * id * 2).unwrap();
        let mut d_x = DeviceBuf::alloc(rows * id * 4).unwrap();
        let mut d_o = DeviceBuf::alloc(rows * od * 4).unwrap();
        d_wb.zero_async(&stream).unwrap();
        d_x.zero_async(&stream).unwrap();
        d_o.zero_async(&stream).unwrap();
        stream.sync().unwrap();
        for _ in 0..5 {
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    d_wb.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_o.as_mut_ptr() as *mut f32,
                    rows as i32,
                    od as i32,
                    id as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let iters = 100usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    d_wb.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_o.as_mut_ptr() as *mut f32,
                    rows as i32,
                    od as i32,
                    id as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("BENCH bf16 {label:22} r={rows} ({od}x{id}): {us:7.2} us");
    }
    // Quantize Q8_1 benchmark
    for &(rows, id) in &[(1usize, 8192usize), (8, 2048), (8, 8192), (512, 2048)] {
        let mut d_x = DeviceBuf::alloc(rows * id * 4).unwrap();
        let mut d_xq = DeviceBuf::alloc(rows * (id / 32) * 48).unwrap();
        d_x.zero_async(&stream).unwrap();
        d_xq.zero_async(&stream).unwrap();
        for _ in 0..10 {
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_x.as_ptr() as *const f32,
                    d_xq.as_mut_ptr(),
                    rows as i32,
                    id as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let iters = 500usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_x.as_ptr() as *const f32,
                    d_xq.as_mut_ptr(),
                    rows as i32,
                    id as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("BENCH quantize_q8_1        r={rows:3} (id={id}): {us:6.2} us");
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


#[test]
#[ignore = "heavy GPU microbenchmark (>1.8 GiB VRAM)"]
fn cuda_q8_0_soa_shexp_fused_multi_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let h_dim = 2048usize;
    let n_ff = 512usize;
    let mut d_wg = DeviceBuf::alloc(n_ff * h_dim + n_ff * (h_dim / 32) * 2).unwrap();
    let mut d_wu = DeviceBuf::alloc(n_ff * h_dim + n_ff * (h_dim / 32) * 2).unwrap();
    let mut d_wd = DeviceBuf::alloc(h_dim * n_ff + h_dim * (n_ff / 32) * 2).unwrap();
    let mut d_gi = DeviceBuf::alloc(h_dim * 2).unwrap();
    let mut d_q8 = DeviceBuf::alloc(8 * (h_dim / 32) * 48).unwrap();
    let mut d_sh = DeviceBuf::alloc(8 * n_ff * 4).unwrap();
    let mut d_so = DeviceBuf::alloc(8 * h_dim * 4).unwrap();
    let mut d_sig = DeviceBuf::alloc(8 * 4).unwrap();
    let mut d_q8_h = DeviceBuf::alloc(8 * (n_ff / 32) * 48).unwrap();
    let mut d_x = DeviceBuf::alloc(8 * h_dim * 4).unwrap();
    let mut d_out_fused = DeviceBuf::alloc(8 * h_dim * 4).unwrap();
    let mut d_out_ref = DeviceBuf::alloc(8 * h_dim * 4).unwrap();
    for b in [
        &mut d_wg,
        &mut d_wu,
        &mut d_wd,
        &mut d_gi,
        &mut d_q8,
        &mut d_sh,
        &mut d_so,
        &mut d_sig,
        &mut d_q8_h,
        &mut d_x,
        &mut d_out_fused,
        &mut d_out_ref,
    ] {
        b.zero_async(&stream).unwrap();
    }
    stream.sync().unwrap();

    fn meas<F: FnMut()>(s: &CudaStream, n: usize, mut f: F) -> f64 {
        for _ in 0..8 {
            f();
        }
        s.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            f();
        }
        s.sync().unwrap();
        t0.elapsed().as_secs_f64() * 1e6 / n as f64
    }
    let us_5 = meas(&stream, 100, || {
        check(unsafe {
            ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                d_wg.as_ptr(),
                d_wu.as_ptr(),
                d_q8.as_ptr(),
                d_sh.as_mut_ptr() as *mut f32,
                8,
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
                8,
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
                8,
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
                8,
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
                8,
                h_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
    });
    let us_2 = meas(&stream, 100, || {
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
                8,
                h_dim as i32,
                n_ff as i32,
                h_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
    });
    eprintln!("BENCH shexp r=8 (x72/step): 5-launch={us_5:.2}us ({:.2}ms) vs 2-launch fused={us_2:.2}us ({:.2}ms) -> {:.2}x",
        us_5 * 72.0 / 1000.0, us_2 * 72.0 / 1000.0, us_5 / us_2);
}

