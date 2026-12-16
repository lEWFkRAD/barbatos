//! Device-ops domain suite: vec_add, sampling (gumbel / topkp / topk_logits),
//! logit penalties, PDL chain coherency, sampler struct ABI layout, zero-sized
//! buffers, copy_range bounds rejection, and VMM invalid-shape rejections.
//!
//! All tests skip gracefully when no CUDA device is present via [`gpu_stream_or_skip!`].

mod common;

use barbatos_cuda_sys::*;
use common::*;

#[test]
fn cuda_blackwell_smoke_vec_add() {
    let stream = gpu_stream_or_skip!();
    let info = init_device(0).unwrap();
    assert!(info.compute_major >= 8, "Blackwell suite requires SM80+");
    const N: usize = 1024;
    let a: Vec<f32> = (0..N).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..N).map(|i| 100.0 - i as f32 * 0.25).collect();
    let a_dev = upload_f32(&a, &stream);
    let b_dev = upload_f32(&b, &stream);
    let mut out_dev = DeviceBuf::alloc(N * 4).unwrap();
    vec_add_f32(&a_dev, &b_dev, &mut out_dev, N, &stream).unwrap();
    let mut pinned = PinnedBuf::alloc(N * 4).unwrap();
    out_dev.copy_to_host_async(pinned.as_mut_slice(), &stream).unwrap();
    stream.sync().unwrap();
    let out = bytes_as_f32(pinned.as_slice());
    for i in 0..N {
        assert!((out[i] - (a[i] + b[i])).abs() < 1e-5);
    }
}

#[test]
fn cuda_pdl_chain_coherency_parity() {
    let stream = gpu_stream_or_skip!();
    const DIM: usize = 2304;
    const N_BLOCKS: usize = DIM / 32;
    const STEPS: usize = 48;
    // Q8_0 SoA square weight [DIM, DIM]; small fp16 scales keep 48 iterations bounded.
    let w_dev = upload_bytes(&build_q8_soa(DIM, DIM, 0xfeed_face_cafe_babe), &stream);
    let nw_dev = upload_f32(&vec![1.0f32; DIM], &stream);
    let mut rng: u64 = 0x1234_5678_9abc_def0;
    for &rows in &[1usize, 4usize, 8usize] {
        let x_init: Vec<f32> = (0..rows * DIM).map(|_| lcg_f32(&mut rng, 0.125)).collect();
        let mut x_ref = DeviceBuf::alloc(rows * DIM * 4).unwrap();
        let mut x_pdl = DeviceBuf::alloc(rows * DIM * 4).unwrap();
        let mut y_tmp = DeviceBuf::alloc(rows * DIM * 4).unwrap();
        let mut q8_buf = DeviceBuf::alloc(rows * N_BLOCKS * 48).unwrap();
        // One rmsnorm -> q8_1 quantize -> q8_0 GEMM chain step over the shared scratch buffers.
        let mut chain = |x_in: *const f32, x_out: *mut f32| {
            check(unsafe {
                ffi::barbatos_rmsnorm_f32(x_in, nw_dev.as_ptr() as *const f32, y_tmp.as_mut_ptr() as *mut f32, rows as i32, DIM as i32, 1e-6, stream.raw())
            }).unwrap();
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(y_tmp.as_ptr() as *const f32, q8_buf.as_mut_ptr(), rows as i32, DIM as i32, stream.raw())
            }).unwrap();
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(w_dev.as_ptr(), q8_buf.as_ptr(), x_out, rows as i32, DIM as i32, DIM as i32, stream.raw())
            }).unwrap();
        };
        // 1. Strictly serialized reference: stream.sync() after EVERY kernel.
        x_ref.copy_from_host_async(f32_as_bytes(&x_init), &stream).unwrap();
        stream.sync().unwrap();
        for _ in 0..STEPS {
            chain(x_ref.as_ptr() as *const f32, x_ref.as_mut_ptr() as *mut f32);
            for _ in 0..3 {
                stream.sync().unwrap();
            }
        }
        // 2. Full 48-step PDL CUDA Graph reusing the exact same scratch buffers back-to-back.
        x_pdl.copy_from_host_async(f32_as_bytes(&x_init), &stream).unwrap();
        stream.sync().unwrap();
        CudaGraphExec::begin_capture(&stream).unwrap();
        for _ in 0..STEPS {
            chain(x_pdl.as_ptr() as *const f32, x_pdl.as_mut_ptr() as *mut f32);
        }
        let graph = CudaGraphExec::end_capture(&stream).unwrap();
        // Replay 5 times from the same initial state to catch any non-deterministic race.
        for trial in 0..5 {
            x_pdl.copy_from_host_async(f32_as_bytes(&x_init), &stream).unwrap();
            graph.launch(&stream).unwrap();
            let rf = read_f32(&x_ref, rows * DIM, &stream);
            let pf = read_f32(&x_pdl, rows * DIM, &stream);
            assert_eq!(max_abs_diff(&rf, &pf), 0.0, "PDL coherency mismatch for rows={rows} trial={trial}");
        }
    }
}

#[test]
fn cuda_sample_gumbel_parity() {
    let stream = gpu_stream_or_skip!();
    const ROWS: usize = 8;
    const VOCAB: usize = 4096;
    let mut logits = vec![-10.0f32; ROWS * VOCAB];
    for r in 0..ROWS {
        logits[r * VOCAB + (r * 317 + 42)] = 12.0; // sharp peak
        logits[r * VOCAB + (r * 317 + 43)] = 11.5; // close runner-up
    }
    let logits_dev = upload_f32(&logits, &stream);
    let mut out_dev = DeviceBuf::alloc(ROWS * 4).unwrap();
    // Sample once with `params` on device, then read the sampled ids back.
    let mut sample = |params: *const std::ffi::c_void| {
        check(unsafe {
            ffi::barbatos_sample_gumbel_f32(logits_dev.as_ptr() as *const f32, out_dev.as_mut_ptr() as *mut i32, ROWS as i32, VOCAB as i32, params, stream.raw())
        }).unwrap();
        read_i32(&out_dev, ROWS, &stream)
    };
    // 1. Greedy mode (inv_temp = 0.0) must pick the exact peaks.
    let greedy = upload_struct(&BarbatosGumbelParams { inv_temp: 0.0, per_row: 0, seed: 0 }, &stream);
    let ids = sample(greedy.as_ptr());
    for r in 0..ROWS {
        assert_eq!(ids[r], (r * 317 + 42) as i32, "greedy mismatch at row {r}");
    }
    // 2. Sampled mode (inv_temp = 2.0): the top-2 peaks hold >99.99% of the mass;
    //    over 16 seeds both must appear.
    let mut saw = [0usize; 2];
    for s in 1u64..=16 {
        let p = upload_struct(&BarbatosGumbelParams { inv_temp: 2.0, per_row: 0, seed: s.wrapping_mul(0x517cc1b727220a95) }, &stream);
        for (r, &id) in sample(p.as_ptr()).iter().enumerate() {
            let p0 = (r * 317 + 42) as i32;
            assert!(id == p0 || id == p0 + 1, "unexpected low-prob token {id} at row {r}");
            saw[usize::from(id == p0)] += 1;
        }
    }
    assert!(saw[0] > 0 && saw[1] > 0, "Gumbel sampler failed to explore both peaks: {saw:?}");
    // 3. Per-row mixed mode (per_row = 1): even rows greedy, odd rows sampled.
    let mut odd_saw = [0usize; 2];
    for s in 1u64..=16 {
        let per_row: [BarbatosGumbelParams; ROWS] = core::array::from_fn(|r| BarbatosGumbelParams {
            inv_temp: if r % 2 == 0 { 0.0 } else { 2.0 },
            per_row: 1,
            seed: (s * 17 + r as u64).wrapping_mul(0x517cc1b727220a95),
        });
        let per_row_dev = upload_struct(&per_row, &stream);
        for (r, &id) in sample(per_row_dev.as_ptr()).iter().enumerate() {
            let p0 = (r * 317 + 42) as i32;
            if r % 2 == 0 {
                assert_eq!(id, p0, "per-row greedy row {r} drifted to {id}");
            } else {
                assert!(id == p0 || id == p0 + 1, "per-row sampled row {r} picked unexpected {id}");
                odd_saw[usize::from(id == p0)] += 1;
            }
        }
    }
    assert!(odd_saw[0] > 0 && odd_saw[1] > 0, "per-row Gumbel failed to explore both peaks: {odd_saw:?}");
}

#[test]
fn cuda_sample_topkp_parity() {
    let stream = gpu_stream_or_skip!();
    const ROWS: usize = 4;
    // vocab >= kSplitMinVocab (8192) with rows <= kSplitMaxRows (64) exercises the
    // split-vocab multi-CTA Pass-1/Pass-2 path.
    const VOCAB: usize = 8192;
    let mut logits = vec![-2.0f32; ROWS * VOCAB];
    let mut expected = vec![0i32; ROWS];
    for r in 0..ROWS {
        let peak = 1000 + r * 317;
        logits[r * VOCAB + peak] = 12.5 + r as f32;
        logits[r * VOCAB + peak + 1] = 10.25 + r as f32;
        expected[r] = peak as i32;
    }
    let logits_dev = upload_f32(&logits, &stream);
    let mut out_dev = DeviceBuf::alloc(ROWS * 4).unwrap();
    let mut topkp = |params: *const std::ffi::c_void| {
        check(unsafe {
            ffi::barbatos_sample_topkp_f32(logits_dev.as_ptr() as *const f32, out_dev.as_mut_ptr() as *mut i32, ROWS as i32, VOCAB as i32, params, stream.raw())
        }).unwrap();
        read_i32(&out_dev, ROWS, &stream)
    };
    // Greedy (inv_temp = 0, top_p = 1.0, top_k = 0) must pick the exact argmax.
    let greedy = upload_struct(&BarbatosTopKpParams { inv_temp: 0.0, min_p: 0.0, top_p: 1.0, top_k: 0, seed: 42, per_row: 0, pad: 0 }, &stream);
    assert_eq!(topkp(greedy.as_ptr()), expected, "split-vocab topkp greedy mismatch");
    // Stochastic (temp = 1.0, min_p = 0.05, top_p = 0.95, top_k = 16): the two
    // peaks dominate the candidate set, so every draw must land on one of them.
    let stoch = upload_struct(&BarbatosTopKpParams { inv_temp: 1.0, min_p: 0.05, top_p: 0.95, top_k: 16, seed: 12345, per_row: 0, pad: 0 }, &stream);
    for (r, &tok) in topkp(stoch.as_ptr()).iter().enumerate() {
        let pk = expected[r];
        assert!(tok == pk || tok == pk + 1, "topkp stochastic row {r} picked unexpected {tok} (expected {pk}/{})", pk + 1);
    }
}

#[test]
fn cuda_topk_logits_parity_and_bounds() {
    let stream = gpu_stream_or_skip!();
    const ROWS: usize = 4;
    const VOCAB: usize = 1024;
    const K: usize = 8;
    // Strictly descending staircase per row: all logits distinct, so the exact
    // top-K order is known (ids 0..K) and the softmax/entropy references are stable.
    let logits: Vec<f32> = (0..ROWS * VOCAB)
        .map(|i| {
            let (r, j) = (i / VOCAB, i % VOCAB);
            (VOCAB - 1 - j) as f32 * 0.01 + r as f32 * 0.25
        })
        .collect();
    let logits_dev = upload_f32(&logits, &stream);
    let mut ids_dev = DeviceBuf::alloc(ROWS * K * 4).unwrap();
    let mut probs_dev = DeviceBuf::alloc(ROWS * K * 4).unwrap();
    let mut ent_dev = DeviceBuf::alloc(ROWS * 4).unwrap();
    let mut mrg_dev = DeviceBuf::alloc(ROWS * 4).unwrap();
    check(unsafe {
        ffi::barbatos_topk_logits_f32(logits_dev.as_ptr() as *const f32, ids_dev.as_mut_ptr() as *mut i32, probs_dev.as_mut_ptr() as *mut f32, ent_dev.as_mut_ptr() as *mut f32, mrg_dev.as_mut_ptr() as *mut f32, ROWS as i32, VOCAB as i32, K as i32, stream.raw())
    }).unwrap();
    let ids = read_i32(&ids_dev, ROWS * K, &stream);
    for r in 0..ROWS {
        for t in 0..K {
            assert_eq!(ids[r * K + t], t as i32, "topk id row {r} slot {t}");
        }
    }
    // Exact full-vocab softmax probabilities, Shannon entropy, and top-2 margin.
    let mut probs_ref = vec![0.0f32; ROWS * K];
    let mut ent_ref = vec![0.0f32; ROWS];
    for r in 0..ROWS {
        let row = &logits[r * VOCAB..(r + 1) * VOCAB];
        let gmax = row[0]; // descending staircase -> max is slot 0
        let z: f64 = row.iter().map(|&x| ((x - gmax) as f64).exp()).sum();
        let lw: f64 = row.iter().map(|&x| { let dx = (x - gmax) as f64; dx * dx.exp() }).sum();
        ent_ref[r] = (z.ln() - lw / z) as f32;
        for t in 0..K {
            probs_ref[r * K + t] = (((row[t] - gmax) as f64).exp() / z) as f32;
        }
    }
    let probs = read_f32(&probs_dev, ROWS * K, &stream);
    check_vs_ref("topk probs", &probs, &probs_ref, 1e-4);
    check_vs_ref("topk entropy", &read_f32(&ent_dev, ROWS, &stream), &ent_ref, 1e-4);
    let mrg = read_f32(&mrg_dev, ROWS, &stream);
    for r in 0..ROWS {
        let expect = probs_ref[r * K] - probs_ref[r * K + 1];
        assert!((mrg[r] - expect).abs() < 1e-5, "topk margin row {r}: got {} expected {expect}", mrg[r]);
    }
    // Bounds: k > 64, k > vocab, and k <= 0 are rejected; rows <= 0 is a no-op.
    let mut topk = |rows: i32, vocab: i32, k: i32| {
        check(unsafe {
            ffi::barbatos_topk_logits_f32(logits_dev.as_ptr() as *const f32, ids_dev.as_mut_ptr() as *mut i32, probs_dev.as_mut_ptr() as *mut f32, ent_dev.as_mut_ptr() as *mut f32, mrg_dev.as_mut_ptr() as *mut f32, rows, vocab, k, stream.raw())
        })
    };
    for (rows, vocab, k) in [(ROWS as i32, VOCAB as i32, 65), (ROWS as i32, VOCAB as i32, (VOCAB + 1) as i32), (ROWS as i32, VOCAB as i32, 0)] {
        assert!(matches!(topk(rows, vocab, k), Err(CudaError::Runtime { .. })));
    }
    topk(0, VOCAB as i32, K as i32).unwrap();
}

#[test]
fn cuda_apply_penalties_f32_parity() {
    let stream = gpu_stream_or_skip!();
    const VOCAB: usize = 1024;
    const ROWS: usize = 2;
    let mut logits = vec![-2.0f32; ROWS * VOCAB];
    // Row 0: token 10 = +4.0 (count=2), token 11 = -3.0 (count=1), token 12 = +3.5 (unseen).
    logits[10] = 4.0;
    logits[11] = -3.0;
    logits[12] = 3.5;
    // Row 1: neutral penalties -> unchanged.
    logits[VOCAB + 10] = 4.0;
    let mut d_logits = upload_f32(&logits, &stream);
    let descs = [
        BarbatosLogitPenaltyDesc { presence_penalty: 1.0, frequency_penalty: 0.25, repetition_penalty: 2.0, n_entries: 2, entry_offset: 0, pad0: 0, pad1: 0, pad2: 0 },
        BarbatosLogitPenaltyDesc::default(),
    ];
    let d_descs = upload_struct(&descs, &stream);
    let d_ids = upload_struct(&[10i32, 11], &stream);
    let d_cnts = upload_struct(&[2u16, 1], &stream);
    check(unsafe {
        ffi::barbatos_apply_penalties_f32(d_logits.as_mut_ptr() as *mut f32, ROWS as i32, VOCAB as i32, d_descs.as_ptr(), d_ids.as_ptr() as *const i32, d_cnts.as_ptr() as *const u16, stream.raw())
    }).unwrap();
    let out = read_f32(&d_logits, ROWS * VOCAB, &stream);
    // Row 0, tok 10: (4.0 / 2.0) - 1.0 - 0.25*2 = 0.5
    assert!((out[10] - 0.5).abs() < 1e-5, "tok 10 got {}", out[10]);
    // Row 0, tok 11: (-3.0 * 2.0) - 1.0 - 0.25*1 = -7.25
    assert!((out[11] + 7.25).abs() < 1e-5, "tok 11 got {}", out[11]);
    // Row 0, tok 12: untouched -> 3.5 (now beats tok 10!).
    assert!((out[12] - 3.5).abs() < 1e-5, "tok 12 got {}", out[12]);
    // Row 1, tok 10: neutral desc -> untouched 4.0
    assert!((out[VOCAB + 10] - 4.0).abs() < 1e-5, "row 1 tok 10 got {}", out[VOCAB + 10]);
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
    let mut pinned = PinnedBuf::alloc(0).expect("PinnedBuf::alloc(0) should succeed without panic");
    assert_eq!(pinned.bytes(), 0);
    assert!(pinned.as_slice().is_empty());
    assert!(pinned.as_mut_slice().is_empty());
    drop(pinned);
}

#[test]
fn copy_range_overflow_overlap_and_size_mismatch_rejected() {
    let stream = gpu_stream_or_skip!();
    let mut buf = DeviceBuf::alloc(32).unwrap();
    buf.zero_async(&stream).unwrap();
    // Integer overflow in copy_range_h2d_async / copy_range_d2h_async.
    let src = [1u8; 4];
    let mut dst = [0u8; 4];
    assert!(matches!(buf.copy_range_h2d_async(usize::MAX - 1, &src, &stream), Err(CudaError::SizeMismatch { .. })));
    assert!(matches!(buf.copy_range_d2h_async(usize::MAX - 1, &mut dst, &stream), Err(CudaError::SizeMismatch { .. })));
    assert!(matches!(buf.copy_range_h2d_async(30, &src, &stream), Err(CudaError::SizeMismatch { .. })));
    assert!(matches!(buf.copy_range_d2h_async(30usize, &mut dst, &stream), Err(CudaError::SizeMismatch { .. })));
    // Integer overflow and overlap rejection in copy_within_d2d_async.
    assert!(matches!(buf.copy_within_d2d_async(usize::MAX - 1, 0, 4, &stream), Err(CudaError::SizeMismatch { .. })));
    assert!(matches!(buf.copy_within_d2d_async(0, usize::MAX - 1, 4, &stream), Err(CudaError::SizeMismatch { .. })));
    // Partial overlap [4..12) vs [0..8) and exact overlap [0..8) vs [0..8) rejected.
    assert!(matches!(buf.copy_within_d2d_async(4, 0, 8, &stream), Err(CudaError::Runtime { .. })));
    assert!(matches!(buf.copy_within_d2d_async(0, 0, 8, &stream), Err(CudaError::Runtime { .. })));
    // Non-overlapping [16..24) <- [0..8) succeeds; zero-byte copy succeeds even when dst_off == src_off.
    buf.copy_within_d2d_async(16, 0, 8, &stream).unwrap();
    buf.copy_within_d2d_async(4, 4, 0, &stream).unwrap();
    // copy_from_device_async rejects src larger than dst.
    let mut small = DeviceBuf::alloc(16).unwrap();
    assert!(matches!(small.copy_from_device_async(&buf, &stream), Err(CudaError::SizeMismatch { expected: 16, actual: 32 })));
    // Zero-sized DeviceBuf operations are no-ops.
    let mut zero_dev = DeviceBuf::alloc(0).unwrap();
    zero_dev.zero_async(&stream).unwrap();
    zero_dev.copy_from_host_async(&[], &stream).unwrap();
    zero_dev.copy_to_host_async(&mut [], &stream).unwrap();
    buf.copy_from_device_async(&zero_dev, &stream).unwrap();
    stream.sync().unwrap();
}

#[test]
fn vec_add_bounds_checked() {
    let stream = gpu_stream_or_skip!();
    let a = DeviceBuf::alloc(16).unwrap();
    let b = DeviceBuf::alloc(16).unwrap();
    let mut out = DeviceBuf::alloc(12).unwrap();
    // out is too small for n = 4 (needs 16 bytes).
    assert!(matches!(vec_add_f32(&a, &b, &mut out, 4, &stream), Err(CudaError::SizeMismatch { expected: 16, actual: 12 })));
    // n > i32::MAX rejected.
    assert!(matches!(vec_add_f32(&a, &b, &mut out, (i32::MAX as usize) + 1, &stream), Err(CudaError::Runtime { .. })));
    // n = 0 succeeds.
    vec_add_f32(&a, &b, &mut out, 0, &stream).unwrap();
    stream.sync().unwrap();
}

#[test]
fn vmm_invalid_shapes_rejected() {
    gpu_stream_or_skip!();
    // Null output pointer is rejected without touching CUDA state.
    assert_ne!(unsafe { ffi::barbatos_vmm_granularity(0, std::ptr::null_mut()) }, 0);
    let mut va = 0u64;
    // Zero-size reservation is rejected.
    assert_ne!(unsafe { ffi::barbatos_vmm_reserve(0, 4096, &mut va) }, 0);
    // Non-power-of-two alignment is rejected by cuMemAddressReserve.
    assert_ne!(unsafe { ffi::barbatos_vmm_reserve(1 << 20, 3, &mut va) }, 0);
    // A valid reservation round-trips: reserve then free the VA range.
    let gran = VmmBuf::granularity(0).unwrap();
    assert!(gran.is_power_of_two(), "granularity {gran} is not a power of two");
    assert_eq!(unsafe { ffi::barbatos_vmm_reserve(gran, gran, &mut va) }, 0);
    assert_ne!(va, 0);
    assert_eq!(unsafe { ffi::barbatos_vmm_free_va(va, gran) }, 0);
}

/// Upload a `repr(C)` params struct to device memory (private helper: the shared
/// harness has no struct-upload codec).
fn upload_struct<T>(v: &T, stream: &CudaStream) -> DeviceBuf {
    let bytes = unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) };
    upload_bytes(bytes, stream)
}
