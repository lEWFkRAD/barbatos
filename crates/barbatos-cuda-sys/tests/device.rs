mod common;

use barbatos_cuda_sys::*;
#[allow(unused_imports)]
use common::{bytes_as_f32, bytes_as_i32, f32_as_bytes};

#[test]
fn cuda_blackwell_smoke_vec_add() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    let info = init_device(0).expect("init_device(0)");
    assert!(info.compute_major >= 8);
    let stream = CudaStream::new().unwrap();
    let a_host: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
    let b_host: Vec<f32> = (0..1024).map(|i| 100.0 - i as f32 * 0.25).collect();
    let bytes = a_host.len() * 4;
    let mut a_dev = DeviceBuf::alloc(bytes).unwrap();
    let mut b_dev = DeviceBuf::alloc(bytes).unwrap();
    let mut out_dev = DeviceBuf::alloc(bytes).unwrap();
    a_dev
        .copy_from_host_async(f32_as_bytes(&a_host), &stream)
        .unwrap();
    b_dev
        .copy_from_host_async(f32_as_bytes(&b_host), &stream)
        .unwrap();
    vec_add_f32(&a_dev, &b_dev, &mut out_dev, a_host.len(), &stream).unwrap();
    let mut pinned = PinnedBuf::alloc(bytes).unwrap();
    out_dev
        .copy_to_host_async(pinned.as_mut_slice(), &stream)
        .unwrap();
    stream.sync().unwrap();
    let out = bytes_as_f32(pinned.as_slice());
    for i in 0..a_host.len() {
        assert!((out[i] - (a_host[i] + b_host[i])).abs() < 1e-5);
    }
}


#[test]
fn cuda_pdl_chain_coherency_parity() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const DIM: usize = 2304;
    const N_BLOCKS: usize = DIM / 32;
    const STEPS: usize = 48;

    let mut rng: u64 = 0x1234_5678_9abc_def0;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((rng >> 40) as u32) as f32 / (1u32 << 24) as f32;
        (u - 0.5) * 0.25
    };

    // Q8_0 SoA square weight [DIM, DIM]
    let qs_bytes = DIM * DIM;
    let ds_bytes = DIM * N_BLOCKS * 2;
    let mut w_soa = vec![0u8; qs_bytes + ds_bytes];
    let mut rng_w: u64 = 0xfeed_face_cafe_babe;
    for b in w_soa[..qs_bytes].iter_mut() {
        rng_w = rng_w
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *b = (((rng_w >> 56) as i8).clamp(-64, 64)) as u8;
    }
    let scale_f16: u16 = 0x2400; // small scale so 48 iterations stay bounded
    for bi in 0..(DIM * N_BLOCKS) {
        let b = scale_f16.to_le_bytes();
        w_soa[qs_bytes + bi * 2] = b[0];
        w_soa[qs_bytes + bi * 2 + 1] = b[1];
    }
    let mut w_soa_dev = DeviceBuf::alloc(w_soa.len()).unwrap();
    w_soa_dev.copy_from_host_async(&w_soa, &stream).unwrap();

    let nw_host = vec![1.0f32; DIM];
    let mut nw_dev = DeviceBuf::alloc(DIM * 4).unwrap();
    nw_dev
        .copy_from_host_async(f32_as_bytes(&nw_host), &stream)
        .unwrap();

    for &rows in &[1usize, 4usize, 8usize] {
        let x_init: Vec<f32> = (0..rows * DIM).map(|_| next_f()).collect();
        let mut x_ref = DeviceBuf::alloc(rows * DIM * 4).unwrap();
        let mut x_pdl = DeviceBuf::alloc(rows * DIM * 4).unwrap();
        let mut y_tmp = DeviceBuf::alloc(rows * DIM * 4).unwrap();
        let mut q8_buf = DeviceBuf::alloc(rows * N_BLOCKS * 48).unwrap();

        // 1. Strictly serialized reference (stream.sync() after EVERY kernel)
        x_ref
            .copy_from_host_async(f32_as_bytes(&x_init), &stream)
            .unwrap();
        stream.sync().unwrap();
        for _ in 0..STEPS {
            check(unsafe {
                ffi::barbatos_rmsnorm_f32(
                    x_ref.as_ptr() as *const f32,
                    nw_dev.as_ptr() as *const f32,
                    y_tmp.as_mut_ptr() as *mut f32,
                    rows as i32,
                    DIM as i32,
                    1e-6,
                    stream.raw(),
                )
            })
            .unwrap();
            stream.sync().unwrap();
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    y_tmp.as_ptr() as *const f32,
                    q8_buf.as_mut_ptr(),
                    rows as i32,
                    DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            stream.sync().unwrap();
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    w_soa_dev.as_ptr(),
                    q8_buf.as_ptr(),
                    x_ref.as_mut_ptr() as *mut f32,
                    rows as i32,
                    DIM as i32,
                    DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            stream.sync().unwrap();
        }

        // 2. Full 48-step PDL CUDA Graph reusing exact same scratch buffers back-to-back!
        x_pdl
            .copy_from_host_async(f32_as_bytes(&x_init), &stream)
            .unwrap();
        stream.sync().unwrap();
        CudaGraphExec::begin_capture(&stream).unwrap();
        for _ in 0..STEPS {
            check(unsafe {
                ffi::barbatos_rmsnorm_f32(
                    x_pdl.as_ptr() as *const f32,
                    nw_dev.as_ptr() as *const f32,
                    y_tmp.as_mut_ptr() as *mut f32,
                    rows as i32,
                    DIM as i32,
                    1e-6,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    y_tmp.as_ptr() as *const f32,
                    q8_buf.as_mut_ptr(),
                    rows as i32,
                    DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    w_soa_dev.as_ptr(),
                    q8_buf.as_ptr(),
                    x_pdl.as_mut_ptr() as *mut f32,
                    rows as i32,
                    DIM as i32,
                    DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        let graph = CudaGraphExec::end_capture(&stream).unwrap();
        // Replay 5 times from same initial state to catch any non-deterministic race!
        for trial in 0..5 {
            x_pdl
                .copy_from_host_async(f32_as_bytes(&x_init), &stream)
                .unwrap();
            graph.launch(&stream).unwrap();
            let mut ref_b = vec![0u8; rows * DIM * 4];
            let mut pdl_b = vec![0u8; rows * DIM * 4];
            x_ref.copy_to_host_async(&mut ref_b, &stream).unwrap();
            x_pdl.copy_to_host_async(&mut pdl_b, &stream).unwrap();
            stream.sync().unwrap();
            let rf = bytes_as_f32(&ref_b);
            let pf = bytes_as_f32(&pdl_b);
            let mut max_err = 0.0f32;
            for i in 0..rf.len() {
                max_err = max_err.max((rf[i] - pf[i]).abs());
            }
            assert_eq!(
                max_err, 0.0,
                "PDL coherency mismatch for rows={rows} trial={trial}: max_err={max_err}"
            );
        }
    }
}


#[test]
fn cuda_sample_gumbel_parity() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const ROWS: usize = 8;
    const VOCAB: usize = 4096;
    let mut logits = vec![-10.0f32; ROWS * VOCAB];
    for r in 0..ROWS {
        logits[r * VOCAB + (r * 317 + 42)] = 12.0; // sharp peak
        logits[r * VOCAB + (r * 317 + 43)] = 11.5; // close runner-up
    }
    let logits_b =
        unsafe { std::slice::from_raw_parts(logits.as_ptr() as *const u8, logits.len() * 4) };
    let mut logits_dev = DeviceBuf::alloc(logits_b.len()).unwrap();
    logits_dev.copy_from_host_async(logits_b, &stream).unwrap();
    let mut out_dev = DeviceBuf::alloc(ROWS * 4).unwrap();
    let mut params_dev = DeviceBuf::alloc(16).unwrap();

    // 1. Greedy mode (inv_temp = 0.0) -> must pick exact peaks
    let mut params_b = [0u8; 16];
    params_dev.copy_from_host_async(&params_b, &stream).unwrap();
    check(unsafe {
        ffi::barbatos_sample_gumbel_f32(
            logits_dev.as_ptr() as *const f32,
            out_dev.as_mut_ptr() as *mut i32,
            ROWS as i32,
            VOCAB as i32,
            params_dev.as_ptr(),
            stream.raw(),
        )
    })
    .unwrap();
    let mut out_b = vec![0u8; ROWS * 4];
    out_dev.copy_to_host_async(&mut out_b, &stream).unwrap();
    stream.sync().unwrap();
    for r in 0..ROWS {
        let id = i32::from_le_bytes(out_b[r * 4..(r + 1) * 4].try_into().unwrap());
        assert_eq!(id, (r * 317 + 42) as i32, "greedy mismatch at row {r}");
    }

    // 2. Sampled mode (temp = 0.5 -> inv_temp = 2.0): top-2 peaks have >99.99% mass; over 16 seeds both should appear
    let inv_t: f32 = 2.0;
    params_b[0..4].copy_from_slice(&inv_t.to_le_bytes());
    let mut saw_first = 0usize;
    let mut saw_second = 0usize;
    for s in 1u64..=16 {
        params_b[8..16].copy_from_slice(&(s.wrapping_mul(0x517cc1b727220a95u64)).to_le_bytes());
        params_dev.copy_from_host_async(&params_b, &stream).unwrap();
        check(unsafe {
            ffi::barbatos_sample_gumbel_f32(
                logits_dev.as_ptr() as *const f32,
                out_dev.as_mut_ptr() as *mut i32,
                ROWS as i32,
                VOCAB as i32,
                params_dev.as_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        out_dev.copy_to_host_async(&mut out_b, &stream).unwrap();
        stream.sync().unwrap();
        for r in 0..ROWS {
            let id = i32::from_le_bytes(out_b[r * 4..(r + 1) * 4].try_into().unwrap());
            let p0 = (r * 317 + 42) as i32;
            let p1 = p0 + 1;
            assert!(
                id == p0 || id == p1,
                "unexpected low-prob token {id} at row {r}"
            );
            if id == p0 {
                saw_first += 1;
            }
            if id == p1 {
                saw_second += 1;
            }
        }
    }
    assert!(
        saw_first > 0 && saw_second > 0,
        "Gumbel sampler failed to explore both peaks: {saw_first}/{saw_second}"
    );

    // 3. Per-row mixed mode (`_pad = 1`): even rows greedy (inv_temp=0.0), odd rows sampled (inv_temp=2.0)
    let mut per_row_dev = DeviceBuf::alloc(ROWS * 16).unwrap();
    let mut per_row_b = vec![0u8; ROWS * 16];
    let mut odd_p0 = 0usize;
    let mut odd_p1 = 0usize;
    for s in 1u64..=16 {
        for r in 0..ROWS {
            let inv_r: f32 = if r % 2 == 0 { 0.0 } else { 2.0 };
            let seed_r: u64 = (s * 17 + r as u64).wrapping_mul(0x517cc1b727220a95u64);
            per_row_b[r * 16..r * 16 + 4].copy_from_slice(&inv_r.to_le_bytes());
            per_row_b[r * 16 + 4..r * 16 + 8].copy_from_slice(&1u32.to_le_bytes());
            per_row_b[r * 16 + 8..r * 16 + 16].copy_from_slice(&seed_r.to_le_bytes());
        }
        per_row_dev
            .copy_from_host_async(&per_row_b, &stream)
            .unwrap();
        check(unsafe {
            ffi::barbatos_sample_gumbel_f32(
                logits_dev.as_ptr() as *const f32,
                out_dev.as_mut_ptr() as *mut i32,
                ROWS as i32,
                VOCAB as i32,
                per_row_dev.as_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        out_dev.copy_to_host_async(&mut out_b, &stream).unwrap();
        stream.sync().unwrap();
        for r in 0..ROWS {
            let id = i32::from_le_bytes(out_b[r * 4..(r + 1) * 4].try_into().unwrap());
            let p0 = (r * 317 + 42) as i32;
            let p1 = p0 + 1;
            if r % 2 == 0 {
                assert_eq!(id, p0, "per-row greedy row {r} drifted to {id}");
            } else {
                assert!(
                    id == p0 || id == p1,
                    "per-row sampled row {r} picked unexpected {id}"
                );
                if id == p0 {
                    odd_p0 += 1;
                }
                if id == p1 {
                    odd_p1 += 1;
                }
            }
        }
    }
    assert!(
        odd_p0 > 0 && odd_p1 > 0,
        "per-row Gumbel failed to explore both peaks: {odd_p0}/{odd_p1}"
    );
}


#[test]
fn cuda_apply_penalties_f32_parity() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let vocab = 1024usize;
    let rows = 2usize;
    let mut logits_h = vec![-2.0f32; rows * vocab];
    // Row 0: token 10 = +4.0 (count=2), token 11 = -3.0 (count=1), token 12 = +3.5 (unseen)
    logits_h[10] = 4.0;
    logits_h[11] = -3.0;
    logits_h[12] = 3.5;
    // Row 1: neutral penalties -> unchanged
    logits_h[vocab + 10] = 4.0;

    let mut d_logits = DeviceBuf::alloc(logits_h.len() * 4).unwrap();
    d_logits
        .copy_from_host_async(
            unsafe {
                std::slice::from_raw_parts(logits_h.as_ptr() as *const u8, logits_h.len() * 4)
            },
            &stream,
        )
        .unwrap();
    let descs_h = [
        BarbatosLogitPenaltyDesc {
            presence_penalty: 1.0,
            frequency_penalty: 0.25,
            repetition_penalty: 2.0,
            n_entries: 2,
            entry_offset: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        },
        BarbatosLogitPenaltyDesc::default(),
    ];
    let ids_h = [10i32, 11i32];
    let cnts_h = [2u16, 1u16];
    let mut d_descs = DeviceBuf::alloc(std::mem::size_of_val(&descs_h)).unwrap();
    let mut d_ids = DeviceBuf::alloc(std::mem::size_of_val(&ids_h)).unwrap();
    let mut d_cnts = DeviceBuf::alloc(std::mem::size_of_val(&cnts_h)).unwrap();
    unsafe {
        d_descs
            .copy_from_host_async(
                std::slice::from_raw_parts(
                    descs_h.as_ptr() as *const u8,
                    std::mem::size_of_val(&descs_h),
                ),
                &stream,
            )
            .unwrap();
        d_ids
            .copy_from_host_async(
                std::slice::from_raw_parts(
                    ids_h.as_ptr() as *const u8,
                    std::mem::size_of_val(&ids_h),
                ),
                &stream,
            )
            .unwrap();
        d_cnts
            .copy_from_host_async(
                std::slice::from_raw_parts(
                    cnts_h.as_ptr() as *const u8,
                    std::mem::size_of_val(&cnts_h),
                ),
                &stream,
            )
            .unwrap();
    }
    check(unsafe {
        ffi::barbatos_apply_penalties_f32(
            d_logits.as_mut_ptr() as *mut f32,
            rows as i32,
            vocab as i32,
            d_descs.as_ptr(),
            d_ids.as_ptr() as *const i32,
            d_cnts.as_ptr() as *const u16,
            stream.raw(),
        )
    })
    .unwrap();
    let mut out_h = vec![0.0f32; rows * vocab];
    unsafe {
        d_logits
            .copy_to_host_async(
                std::slice::from_raw_parts_mut(out_h.as_mut_ptr() as *mut u8, out_h.len() * 4),
                &stream,
            )
            .unwrap();
    }
    stream.sync().unwrap();
    // Row 0, tok 10: (4.0 / 2.0) - 1.0 - 0.25*2 = 0.5
    assert!((out_h[10] - 0.5).abs() < 1e-5, "tok 10 got {}", out_h[10]);
    // Row 0, tok 11: (-3.0 * 2.0) - 1.0 - 0.25*1 = -7.25
    assert!(
        (out_h[11] - (-7.25)).abs() < 1e-5,
        "tok 11 got {}",
        out_h[11]
    );
    // Row 0, tok 12: untouched -> 3.5 (now beats tok 10!)
    assert!((out_h[12] - 3.5).abs() < 1e-5, "tok 12 got {}", out_h[12]);
    // Row 1, tok 10: neutral desc -> untouched 4.0
    assert!(
        (out_h[vocab + 10] - 4.0).abs() < 1e-5,
        "row 1 tok 10 got {}",
        out_h[vocab + 10]
    );
}


#[test]
fn sampler_param_structs_abi_layout() {
    assert_eq!(std::mem::size_of::<BarbatosGumbelParams>(), 16);
    assert_eq!(std::mem::size_of::<BarbatosTopKpParams>(), 32);
    assert_eq!(std::mem::align_of::<BarbatosTopKpParams>(), 16);
    assert_eq!(std::mem::size_of::<BarbatosKvEncoding>(), 1);
}


#[test]
fn zero_sized_device_and_pinned_buf_alloc_and_drop() {
    let dev = DeviceBuf::alloc(0).expect("DeviceBuf::alloc(0) should succeed without panic");
    assert_eq!(dev.bytes(), 0);
    drop(dev);

    let mut pinned =
        PinnedBuf::alloc(0).expect("PinnedBuf::alloc(0) should succeed without panic");
    assert_eq!(pinned.bytes(), 0);
    assert!(pinned.as_slice().is_empty());
    assert!(pinned.as_mut_slice().is_empty());
    drop(pinned);
}


#[test]
fn copy_range_overflow_overlap_and_size_mismatch_rejected() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    let mut buf = DeviceBuf::alloc(32).unwrap();
    buf.zero_async(&stream).unwrap();

    // Integer overflow in copy_range_h2d_async / copy_range_d2h_async
    let src = [1u8; 4];
    let mut dst = [0u8; 4];
    assert!(matches!(
        buf.copy_range_h2d_async(usize::MAX - 1, &src, &stream),
        Err(CudaError::SizeMismatch { .. })
    ));
    assert!(matches!(
        buf.copy_range_d2h_async(usize::MAX - 1, &mut dst, &stream),
        Err(CudaError::SizeMismatch { .. })
    ));
    assert!(matches!(
        buf.copy_range_h2d_async(30, &src, &stream),
        Err(CudaError::SizeMismatch { .. })
    ));
    assert!(matches!(
        buf.copy_range_d2h_async(30, &mut dst, &stream),
        Err(CudaError::SizeMismatch { .. })
    ));

    // Integer overflow and overlap rejection in copy_within_d2d_async
    assert!(matches!(
        buf.copy_within_d2d_async(usize::MAX - 1, 0, 4, &stream),
        Err(CudaError::SizeMismatch { .. })
    ));
    assert!(matches!(
        buf.copy_within_d2d_async(0, usize::MAX - 1, 4, &stream),
        Err(CudaError::SizeMismatch { .. })
    ));
    // Partial overlap [4..12) vs [0..8)
    assert!(matches!(
        buf.copy_within_d2d_async(4, 0, 8, &stream),
        Err(CudaError::Runtime { .. })
    ));
    // Exact overlap [0..8) vs [0..8)
    assert!(matches!(
        buf.copy_within_d2d_async(0, 0, 8, &stream),
        Err(CudaError::Runtime { .. })
    ));
    // Non-overlapping [16..24) <- [0..8) succeeds
    buf.copy_within_d2d_async(16, 0, 8, &stream).unwrap();
    // Zero-byte copy succeeds even when dst_off == src_off
    buf.copy_within_d2d_async(4, 4, 0, &stream).unwrap();

    // copy_from_device_async rejects src larger than dst
    let mut small = DeviceBuf::alloc(16).unwrap();
    assert!(matches!(
        small.copy_from_device_async(&buf, &stream),
        Err(CudaError::SizeMismatch {
            expected: 16,
            actual: 32
        })
    ));
    // Zero-sized DeviceBuf operations are no-ops
    let mut zero_dev = DeviceBuf::alloc(0).unwrap();
    zero_dev.zero_async(&stream).unwrap();
    zero_dev.copy_from_host_async(&[], &stream).unwrap();
    zero_dev.copy_to_host_async(&mut [], &stream).unwrap();
    buf.copy_from_device_async(&zero_dev, &stream).unwrap();
    stream.sync().unwrap();
}


#[test]
fn vec_add_and_residual_compact_bounds_checked() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    let a = DeviceBuf::alloc(16).unwrap();
    let b = DeviceBuf::alloc(16).unwrap();
    let mut out = DeviceBuf::alloc(12).unwrap();
    // out is too small for n = 4 (needs 16 bytes)
    assert!(matches!(
        vec_add_f32(&a, &b, &mut out, 4, &stream),
        Err(CudaError::SizeMismatch {
            expected: 16,
            actual: 12
        })
    ));
    // n > i32::MAX rejected
    assert!(matches!(
        vec_add_f32(&a, &b, &mut out, (i32::MAX as usize) + 1, &stream),
        Err(CudaError::Runtime { .. })
    ));
    // n = 0 succeeds
    vec_add_f32(&a, &b, &mut out, 0, &stream).unwrap();

    // residual_compact_page bounds & overflow checks
    let fp8_small = DeviceBuf::alloc(BARBATOS_FP8_PAGE_BYTES).unwrap();
    let mut res2_small = DeviceBuf::alloc(BARBATOS_RES2_PAGE_BYTES).unwrap();
    assert!(matches!(
        residual_compact_page(&fp8_small, 1, &mut res2_small, 0, &stream),
        Err(CudaError::SizeMismatch { .. })
    ));
    assert!(matches!(
        residual_compact_page(&fp8_small, 0, &mut res2_small, 1, &stream),
        Err(CudaError::SizeMismatch { .. })
    ));
    assert!(matches!(
        residual_compact_page(&fp8_small, u32::MAX, &mut res2_small, 0, &stream),
        Err(CudaError::SizeMismatch { .. })
    ));
    stream.sync().unwrap();
}

