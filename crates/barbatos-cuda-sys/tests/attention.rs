mod common;

use barbatos_cuda_sys::*;
#[allow(unused_imports)]
use common::{bytes_as_f32, bytes_as_i32, f32_as_bytes};

#[test]
fn cuda_residual_compact_and_paged_full_attn_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    // Build a synthetic 1-page FP8 pool where Pass 0 (visit 1) is highly correlated with Pass 2 (visit 5)
    // (simulating real cross-loop KV correlation in Inkling 2!).
    let mut fp8_host = vec![0u8; BARBATOS_FP8_PAGE_BYTES];
    let visit_stride = 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    let kv_stride = BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;

    // Fill visit 5 (L11 pass 2 anchor) and visit 1 (L11 pass 0):
    // Use realistic ~10% cross-loop drift (e.g., 1.0 -> 1.125, -1.0 -> -0.875) across 128 dims.
    // E4M3 codes: 0x38=1.0, 0x39=1.125, 0xB8=-1.0, 0xB6=-0.875, 0x34=0.75, 0x35=0.8125, 0xB4=-0.75, 0xB5=-0.8125
    let anc_pal: [u8; 4] = [0x38, 0xB8, 0x34, 0xB4];
    let p0_pal: [u8; 4] = [0x39, 0xB6, 0x35, 0xB5];
    for kv in 0..2 {
        for t in 0..BARBATOS_PAGE_TOKENS {
            for h in 0..BARBATOS_KV_HEADS {
                for d in 0..BARBATOS_HEAD_DIM {
                    let off =
                        kv * kv_stride + ((t * BARBATOS_KV_HEADS + h) * BARBATOS_HEAD_DIM + d);
                    let sel = ((t * 7 + h * 13 + d * 3) ^ (d >> 2)) & 3;
                    fp8_host[5 * visit_stride + off] = anc_pal[sel];
                    fp8_host[1 * visit_stride + off] = if (d & 3) == 0 {
                        p0_pal[sel]
                    } else {
                        anc_pal[sel]
                    };
                }
            }
        }
    }

    let mut fp8_dev = DeviceBuf::alloc(BARBATOS_FP8_PAGE_BYTES).unwrap();
    let mut res2_dev = DeviceBuf::alloc(BARBATOS_RES2_PAGE_BYTES).unwrap();
    fp8_dev.copy_from_host_async(&fp8_host, &stream).unwrap();
    res2_dev.zero_async(&stream).unwrap();

    // Compact page 0 -> res2 page 0 on GPU via Walsh-Hadamard ResidualQuant
    residual_compact_page(&fp8_dev, 0, &mut res2_dev, 0, &stream).unwrap();

    // Run Paged Full Attention on visit 1 in BOTH Fp8Exact and LoopResidualInt2 modes and compare outputs!
    let q_host = vec![0.25f32; BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM];
    let r_host = vec![0.0f32; BARBATOS_Q_HEADS * 16];
    let sink_host = vec![0.0f32; BARBATOS_Q_HEADS];
    let gate_host = vec![1.0f32; BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM];
    let rel_host = vec![0.0f32; 16 * 1024];
    let pos_host = [15i32];
    let page_ids_host = [0u32];
    let res2_ids_host = [0u32];
    let enc_exact = [BarbatosKvEncoding::Fp8Exact as u8];
    let enc_res2 = [BarbatosKvEncoding::LoopResidualInt2 as u8];

    let mut q_dev = DeviceBuf::alloc(q_host.len() * 4).unwrap();
    let mut r_dev = DeviceBuf::alloc(r_host.len() * 4).unwrap();
    let mut sink_dev = DeviceBuf::alloc(sink_host.len() * 4).unwrap();
    let mut gate_dev = DeviceBuf::alloc(gate_host.len() * 4).unwrap();
    let mut rel_dev = DeviceBuf::alloc(rel_host.len() * 4).unwrap();
    let mut pos_dev = DeviceBuf::alloc(4).unwrap();
    let mut pids_dev = DeviceBuf::alloc(4).unwrap();
    let mut rids_dev = DeviceBuf::alloc(4).unwrap();
    let mut enc_dev = DeviceBuf::alloc(1).unwrap();
    let mut out_exact_dev = DeviceBuf::alloc(BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4).unwrap();
    let mut out_res2_dev = DeviceBuf::alloc(BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4).unwrap();

    q_dev
        .copy_from_host_async(f32_as_bytes(&q_host), &stream)
        .unwrap();
    r_dev
        .copy_from_host_async(f32_as_bytes(&r_host), &stream)
        .unwrap();
    sink_dev
        .copy_from_host_async(f32_as_bytes(&sink_host), &stream)
        .unwrap();
    gate_dev
        .copy_from_host_async(f32_as_bytes(&gate_host), &stream)
        .unwrap();
    rel_dev
        .copy_from_host_async(f32_as_bytes(&rel_host), &stream)
        .unwrap();
    pos_dev
        .copy_from_host_async(&pos_host[0].to_le_bytes(), &stream)
        .unwrap();
    pids_dev
        .copy_from_host_async(&page_ids_host[0].to_le_bytes(), &stream)
        .unwrap();
    rids_dev
        .copy_from_host_async(&res2_ids_host[0].to_le_bytes(), &stream)
        .unwrap();

    // Exact FP8 run
    enc_dev.copy_from_host_async(&enc_exact, &stream).unwrap();
    check(unsafe {
        ffi::barbatos_paged_full_attn_f32(
            q_dev.as_ptr() as *const f32,
            r_dev.as_ptr() as *const f32,
            sink_dev.as_ptr() as *const f32,
            gate_dev.as_ptr() as *const f32,
            rel_dev.as_ptr() as *const f32,
            fp8_dev.as_ptr() as *const u8,
            res2_dev.as_ptr() as *const u8,
            pids_dev.as_ptr() as *const u32,
            rids_dev.as_ptr() as *const u32,
            enc_dev.as_ptr() as *const u8,
            pos_dev.as_ptr() as *const i32,
            1,
            1, // full_visit_idx = L11 pass 0
            5, // anchor_visit_idx = L11 pass 2
            0, // res_slot_idx = 0
            out_exact_dev.as_mut_ptr() as *mut f32,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            stream.raw(),
        )
    })
    .unwrap();

    // ResidualQuant INT2 run
    enc_dev.copy_from_host_async(&enc_res2, &stream).unwrap();
    check(unsafe {
        ffi::barbatos_paged_full_attn_f32(
            q_dev.as_ptr() as *const f32,
            r_dev.as_ptr() as *const f32,
            sink_dev.as_ptr() as *const f32,
            gate_dev.as_ptr() as *const f32,
            rel_dev.as_ptr() as *const f32,
            fp8_dev.as_ptr() as *const u8,
            res2_dev.as_ptr() as *const u8,
            pids_dev.as_ptr() as *const u32,
            rids_dev.as_ptr() as *const u32,
            enc_dev.as_ptr() as *const u8,
            pos_dev.as_ptr() as *const i32,
            1,
            1,
            5,
            0,
            out_res2_dev.as_mut_ptr() as *mut f32,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            stream.raw(),
        )
    })
    .unwrap();

    let mut out_exact_bytes = vec![0u8; BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4];
    let mut out_res2_bytes = vec![0u8; BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4];
    out_exact_dev
        .copy_to_host_async(&mut out_exact_bytes, &stream)
        .unwrap();
    out_res2_dev
        .copy_to_host_async(&mut out_res2_bytes, &stream)
        .unwrap();
    stream.sync().unwrap();

    let ex = bytes_as_f32(&out_exact_bytes);
    let r2 = bytes_as_f32(&out_res2_bytes);
    let mut mae = 0.0f32;
    for i in 0..ex.len() {
        assert!(ex[i].is_finite() && r2[i].is_finite());
        mae += (ex[i] - r2[i]).abs();
    }
    mae /= ex.len() as f32;
    println!("ResidualQuant INT2 vs FP8 exact attention MAE = {mae:.6}");
    assert!(mae < 0.015, "ResidualQuant attention MAE too high: {mae}");
}


#[test]
fn cuda_gqa3_splitk_paged_full_attn_parity() {
    let count = device_count().unwrap_or(0);
    if count <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const NUM_PAGES: usize = 5;
    const ROWS: usize = 16;
    let mut fp8_host = vec![0u8; NUM_PAGES * BARBATOS_FP8_PAGE_BYTES];
    let visit_stride = 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    let kv_stride = BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    let pal: [u8; 8] = [0x38, 0xB8, 0x34, 0xB4, 0x3A, 0xBA, 0x30, 0xB0];
    for pg in 0..NUM_PAGES {
        for kv in 0..2 {
            for t in 0..BARBATOS_PAGE_TOKENS {
                for h in 0..BARBATOS_KV_HEADS {
                    for d in 0..BARBATOS_HEAD_DIM {
                        let off = pg * BARBATOS_FP8_PAGE_BYTES
                            + kv * kv_stride
                            + ((t * BARBATOS_KV_HEADS + h) * BARBATOS_HEAD_DIM + d);
                        fp8_host[off] = pal[(pg * 5 + kv * 3 + t * 7 + h * 11 + d) & 7];
                    }
                }
            }
        }
    }
    let _ = visit_stride;

    let mut q_host = vec![0.0f32; ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM];
    let mut r_host = vec![0.0f32; ROWS * BARBATOS_Q_HEADS * 16];
    let mut sink_host = vec![0.0f32; ROWS * BARBATOS_Q_HEADS];
    let mut gate_host = vec![0.0f32; ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM];
    let mut rel_host = vec![0.0f32; 16 * 1024];
    for (i, v) in q_host.iter_mut().enumerate() {
        *v = (((i * 17) % 29) as f32 - 14.0) * 0.05;
    }
    for (i, v) in r_host.iter_mut().enumerate() {
        *v = (((i * 13) % 19) as f32 - 9.0) * 0.04;
    }
    for (i, v) in sink_host.iter_mut().enumerate() {
        *v = (((i * 7) % 11) as f32 - 5.0) * 0.1;
    }
    for (i, v) in gate_host.iter_mut().enumerate() {
        *v = (((i * 23) % 31) as f32 - 15.0) * 0.06;
    }
    for (i, v) in rel_host.iter_mut().enumerate() {
        *v = (((i * 11) % 17) as f32 - 8.0) * 0.03;
    }
    let pos_host: Vec<i32> = (0..ROWS).map(|r| (60 + r as i32).min(79)).collect();
    let page_ids_host: Vec<u32> = (0..NUM_PAGES as u32).collect();
    let enc_host = vec![BarbatosKvEncoding::Fp8Exact as u8; NUM_PAGES];

    let mut fp8_dev = DeviceBuf::alloc(fp8_host.len()).unwrap();
    let mut q_dev = DeviceBuf::alloc(q_host.len() * 4).unwrap();
    let mut r_dev = DeviceBuf::alloc(r_host.len() * 4).unwrap();
    let mut sink_dev = DeviceBuf::alloc(sink_host.len() * 4).unwrap();
    let mut gate_dev = DeviceBuf::alloc(gate_host.len() * 4).unwrap();
    let mut rel_dev = DeviceBuf::alloc(rel_host.len() * 4).unwrap();
    let mut pos_dev = DeviceBuf::alloc(pos_host.len() * 4).unwrap();
    let mut pids_dev = DeviceBuf::alloc(page_ids_host.len() * 4).unwrap();
    let mut enc_dev = DeviceBuf::alloc(enc_host.len()).unwrap();
    let mut splitk_dev = DeviceBuf::alloc(ROWS * BARBATOS_Q_HEADS * 8 * 132 * 4).unwrap();
    let mut out_ref_dev =
        DeviceBuf::alloc(ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4).unwrap();
    let mut out_gqa_sk_dev =
        DeviceBuf::alloc(ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4).unwrap();
    let mut out_gqa_1_dev =
        DeviceBuf::alloc(ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4).unwrap();

    fp8_dev.copy_from_host_async(&fp8_host, &stream).unwrap();
    q_dev
        .copy_from_host_async(f32_as_bytes(&q_host), &stream)
        .unwrap();
    r_dev
        .copy_from_host_async(f32_as_bytes(&r_host), &stream)
        .unwrap();
    sink_dev
        .copy_from_host_async(f32_as_bytes(&sink_host), &stream)
        .unwrap();
    gate_dev
        .copy_from_host_async(f32_as_bytes(&gate_host), &stream)
        .unwrap();
    rel_dev
        .copy_from_host_async(f32_as_bytes(&rel_host), &stream)
        .unwrap();
    let pos_bytes: Vec<u8> = pos_host.iter().flat_map(|x| x.to_le_bytes()).collect();
    let pid_bytes: Vec<u8> = page_ids_host.iter().flat_map(|x| x.to_le_bytes()).collect();
    pos_dev.copy_from_host_async(&pos_bytes, &stream).unwrap();
    pids_dev.copy_from_host_async(&pid_bytes, &stream).unwrap();
    enc_dev.copy_from_host_async(&enc_host, &stream).unwrap();

    // Reference: rows=1 per row using single-head paged_full_attn_f32_kernel
    for row in 0..ROWS {
        check(unsafe {
            ffi::barbatos_paged_full_attn_f32(
                (q_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                (r_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS * 16),
                (sink_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS),
                (gate_dev.as_ptr() as *const f32)
                    .add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                rel_dev.as_ptr() as *const f32,
                fp8_dev.as_ptr() as *const u8,
                std::ptr::null(),
                pids_dev.as_ptr() as *const u32,
                std::ptr::null(),
                enc_dev.as_ptr() as *const u8,
                (pos_dev.as_ptr() as *const i32).add(row),
                1,
                0,
                -1,
                -1,
                (out_ref_dev.as_mut_ptr() as *mut f32)
                    .add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                stream.raw(),
            )
        })
        .unwrap();
    }

    // GQA-3 SPLIT_K=3 path (rows=16 with splitk_scratch != null)
    check(unsafe {
        ffi::barbatos_paged_full_attn_f32(
            q_dev.as_ptr() as *const f32,
            r_dev.as_ptr() as *const f32,
            sink_dev.as_ptr() as *const f32,
            gate_dev.as_ptr() as *const f32,
            rel_dev.as_ptr() as *const f32,
            fp8_dev.as_ptr() as *const u8,
            std::ptr::null(),
            pids_dev.as_ptr() as *const u32,
            std::ptr::null(),
            enc_dev.as_ptr() as *const u8,
            pos_dev.as_ptr() as *const i32,
            ROWS as i32,
            0,
            -1,
            -1,
            out_gqa_sk_dev.as_mut_ptr() as *mut f32,
            std::ptr::null_mut(),
            splitk_dev.as_mut_ptr() as *mut f32,
            stream.raw(),
        )
    })
    .unwrap();

    // GQA-3 SPLIT_K=1 path (rows=16 with splitk_scratch == null)
    check(unsafe {
        ffi::barbatos_paged_full_attn_f32(
            q_dev.as_ptr() as *const f32,
            r_dev.as_ptr() as *const f32,
            sink_dev.as_ptr() as *const f32,
            gate_dev.as_ptr() as *const f32,
            rel_dev.as_ptr() as *const f32,
            fp8_dev.as_ptr() as *const u8,
            std::ptr::null(),
            pids_dev.as_ptr() as *const u32,
            std::ptr::null(),
            enc_dev.as_ptr() as *const u8,
            pos_dev.as_ptr() as *const i32,
            ROWS as i32,
            0,
            -1,
            -1,
            out_gqa_1_dev.as_mut_ptr() as *mut f32,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            stream.raw(),
        )
    })
    .unwrap();

    let nbytes = ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4;
    let mut ref_b = vec![0u8; nbytes];
    let mut sk_b = vec![0u8; nbytes];
    let mut g1_b = vec![0u8; nbytes];
    out_ref_dev.copy_to_host_async(&mut ref_b, &stream).unwrap();
    out_gqa_sk_dev
        .copy_to_host_async(&mut sk_b, &stream)
        .unwrap();
    out_gqa_1_dev
        .copy_to_host_async(&mut g1_b, &stream)
        .unwrap();
    stream.sync().unwrap();

    let rf = bytes_as_f32(&ref_b);
    let sk = bytes_as_f32(&sk_b);
    let g1 = bytes_as_f32(&g1_b);
    let mut max_sk = 0.0f32;
    let mut max_g1 = 0.0f32;
    for i in 0..rf.len() {
        assert!(rf[i].is_finite() && sk[i].is_finite() && g1[i].is_finite());
        max_sk = max_sk.max((rf[i] - sk[i]).abs());
        max_g1 = max_g1.max((rf[i] - g1[i]).abs());
    }
    assert!(max_sk < 1e-4, "GQA-3 SPLIT_K=3 max err too high: {max_sk}");
    assert!(max_g1 < 1e-4, "GQA-3 SPLIT_K=1 max err too high: {max_g1}");

    // Batch GQA-3 SPLIT_K=3 path (rows=6 & rows=16 with per-row page tables)
    let mut bpids_host = Vec::with_capacity(ROWS * NUM_PAGES);
    let mut benc_host = Vec::with_capacity(ROWS * NUM_PAGES);
    for _ in 0..ROWS {
        bpids_host.extend_from_slice(&page_ids_host);
        benc_host.extend_from_slice(&enc_host);
    }
    let mut bpids_dev = DeviceBuf::alloc(bpids_host.len() * 4).unwrap();
    let mut benc_dev = DeviceBuf::alloc(benc_host.len()).unwrap();
    let bpid_bytes: Vec<u8> = bpids_host.iter().flat_map(|x| x.to_le_bytes()).collect();
    bpids_dev
        .copy_from_host_async(&bpid_bytes, &stream)
        .unwrap();
    benc_dev.copy_from_host_async(&benc_host, &stream).unwrap();
    for &brows in &[6usize, ROWS] {
        check(unsafe {
            ffi::barbatos_paged_full_attn_batch_f32(
                q_dev.as_ptr() as *const f32,
                r_dev.as_ptr() as *const f32,
                sink_dev.as_ptr() as *const f32,
                gate_dev.as_ptr() as *const f32,
                rel_dev.as_ptr() as *const f32,
                fp8_dev.as_ptr() as *const u8,
                std::ptr::null(),
                bpids_dev.as_ptr() as *const u32,
                std::ptr::null(),
                benc_dev.as_ptr() as *const u8,
                NUM_PAGES as i32,
                pos_dev.as_ptr() as *const i32,
                brows as i32,
                0,
                -1,
                -1,
                out_gqa_sk_dev.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                splitk_dev.as_mut_ptr() as *mut f32,
                stream.raw(),
            )
        })
        .unwrap();
        let bnbytes = brows * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4;
        let mut bsk_b = vec![0u8; bnbytes];
        out_gqa_sk_dev
            .copy_to_host_async(&mut bsk_b, &stream)
            .unwrap();
        stream.sync().unwrap();
        let bsk = bytes_as_f32(&bsk_b);
        let mut max_bsk = 0.0f32;
        for i in 0..bsk.len() {
            assert!(bsk[i].is_finite());
            max_bsk = max_bsk.max((rf[i] - bsk[i]).abs());
        }
        assert!(
            max_bsk < 1e-4,
            "Batch GQA-3 SPLIT_K=3 rows={brows} max err too high: {max_bsk}"
        );
    }
}


#[test]
fn cuda_prefill_attn_mma_parity() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const ROWS: usize = 73; // > 32 triggers flash_prefill_gqa3_mma_kernel; 73%16 = 9 tests tail > 8
    const POS0: usize = 80;
    const NUM_PAGES: usize = 10; // covers pos 0..159 (pos0 + rows - 1 = 152)
    const SWA_CAP: usize = 256;
    const SWA_WIN: usize = 64;

    let mut rng: u64 = 0x1357_2468_abcd_ef01;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((rng >> 40) as u32) as f32 / (1u32 << 24) as f32;
        (u - 0.5) * 1.5
    };

    let f32_as_bytes = |s: &[f32]| -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
    };

    let q_h: Vec<f32> = (0..ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM)
        .map(|_| next_f())
        .collect();
    let r_h: Vec<f32> = (0..ROWS * BARBATOS_Q_HEADS * 16)
        .map(|_| next_f() * 0.2)
        .collect();
    let sink_h: Vec<f32> = (0..ROWS * BARBATOS_Q_HEADS)
        .map(|_| next_f() * 0.5)
        .collect();
    let gate_h: Vec<f32> = (0..ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM)
        .map(|_| next_f())
        .collect();
    let rel_h: Vec<f32> = (0..1024 * 16).map(|_| next_f() * 0.2).collect();
    let pos_h: Vec<i32> = (0..ROWS).map(|i| (POS0 + i) as i32).collect();
    let pos_bytes: Vec<u8> = pos_h.iter().flat_map(|x| x.to_le_bytes()).collect();

    // Safe finite FP8 E4M3 codes (0x20..0x4f, +/- 0.0625..3.75)
    let mut fp8_rng: u64 = 0x9988_7766_5544_3322;
    let mut next_fp8 = || -> u8 {
        fp8_rng = fp8_rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mag = 0x20u8 + (((fp8_rng >> 56) as u8) % 0x28u8);
        let sign = (((fp8_rng >> 48) & 1) as u8) << 7;
        sign | mag
    };

    let mut q_dev = DeviceBuf::alloc(q_h.len() * 4).unwrap();
    let mut r_dev = DeviceBuf::alloc(r_h.len() * 4).unwrap();
    let mut sink_dev = DeviceBuf::alloc(sink_h.len() * 4).unwrap();
    let mut gate_dev = DeviceBuf::alloc(gate_h.len() * 4).unwrap();
    let mut rel_dev = DeviceBuf::alloc(rel_h.len() * 4).unwrap();
    let mut pos_dev = DeviceBuf::alloc(pos_bytes.len()).unwrap();
    q_dev
        .copy_from_host_async(f32_as_bytes(&q_h), &stream)
        .unwrap();
    r_dev
        .copy_from_host_async(f32_as_bytes(&r_h), &stream)
        .unwrap();
    sink_dev
        .copy_from_host_async(f32_as_bytes(&sink_h), &stream)
        .unwrap();
    gate_dev
        .copy_from_host_async(f32_as_bytes(&gate_h), &stream)
        .unwrap();
    rel_dev
        .copy_from_host_async(f32_as_bytes(&rel_h), &stream)
        .unwrap();
    pos_dev.copy_from_host_async(&pos_bytes, &stream).unwrap();

    let out_bytes = ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4;
    let q8_bytes = ROWS * (BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM / 32) * 48;
    let mut out_mma_dev = DeviceBuf::alloc(out_bytes).unwrap();
    let mut out_ref_dev = DeviceBuf::alloc(out_bytes).unwrap();
    let mut out_q8_dev = DeviceBuf::alloc(q8_bytes).unwrap();

    // ---- 1. SWA FlashAttention-2 MMA vs rows=1 scalar reference ----
    let swa_bytes = SWA_CAP * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    let k_ring_h: Vec<u8> = (0..swa_bytes).map(|_| next_fp8()).collect();
    let v_ring_h: Vec<u8> = (0..swa_bytes).map(|_| next_fp8()).collect();
    let mut k_ring_dev = DeviceBuf::alloc(swa_bytes).unwrap();
    let mut v_ring_dev = DeviceBuf::alloc(swa_bytes).unwrap();
    k_ring_dev.copy_from_host_async(&k_ring_h, &stream).unwrap();
    v_ring_dev.copy_from_host_async(&v_ring_h, &stream).unwrap();

    check(unsafe {
        ffi::barbatos_swa_attn_f32(
            q_dev.as_ptr() as *const f32,
            r_dev.as_ptr() as *const f32,
            sink_dev.as_ptr() as *const f32,
            gate_dev.as_ptr() as *const f32,
            rel_dev.as_ptr() as *const f32,
            k_ring_dev.as_ptr() as *const u8,
            v_ring_dev.as_ptr() as *const u8,
            pos_dev.as_ptr() as *const i32,
            ROWS as i32,
            SWA_CAP as i32,
            SWA_WIN as i32,
            out_mma_dev.as_mut_ptr() as *mut f32,
            out_q8_dev.as_mut_ptr(),
            std::ptr::null_mut(),
            stream.raw(),
        )
    })
    .unwrap();

    for row in 0..ROWS {
        check(unsafe {
            ffi::barbatos_swa_attn_f32(
                (q_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                (r_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS * 16),
                (sink_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS),
                (gate_dev.as_ptr() as *const f32)
                    .add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                rel_dev.as_ptr() as *const f32,
                k_ring_dev.as_ptr() as *const u8,
                v_ring_dev.as_ptr() as *const u8,
                (pos_dev.as_ptr() as *const i32).add(row),
                1,
                SWA_CAP as i32,
                SWA_WIN as i32,
                (out_ref_dev.as_mut_ptr() as *mut f32)
                    .add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                stream.raw(),
            )
        })
        .unwrap();
    }
    let mut mma_b = vec![0u8; out_bytes];
    let mut ref_b = vec![0u8; out_bytes];
    out_mma_dev.copy_to_host_async(&mut mma_b, &stream).unwrap();
    out_ref_dev.copy_to_host_async(&mut ref_b, &stream).unwrap();
    stream.sync().unwrap();

    let mm = bytes_as_f32(&mma_b);
    let rf = bytes_as_f32(&ref_b);
    let mut swa_err = 0.0f32;
    let mut swa_abs = 0.0f32;
    for i in 0..rf.len() {
        assert!(rf[i].is_finite() && mm[i].is_finite(), "SWA NaN/Inf at {i}");
        swa_abs = swa_abs.max(rf[i].abs());
        swa_err = swa_err.max((rf[i] - mm[i]).abs());
    }
    assert!(swa_abs > 1e-2, "SWA ref unexpectedly near zero: {swa_abs}");
    assert!(
        swa_err < 5e-3 * swa_abs.max(1.0),
        "SWA FlashAttention MMA parity err too high: max_err={swa_err}, max_abs={swa_abs}"
    );

    // ---- 2. Paged Full FlashAttention-2 MMA (FP8 + Residual INT2) vs rows=1 reference ----
    let fp8_pool_h: Vec<u8> = (0..NUM_PAGES * BARBATOS_FP8_PAGE_BYTES)
        .map(|_| next_fp8())
        .collect();
    let mut fp8_dev = DeviceBuf::alloc(fp8_pool_h.len()).unwrap();
    fp8_dev.copy_from_host_async(&fp8_pool_h, &stream).unwrap();
    let mut res2_dev = DeviceBuf::alloc(NUM_PAGES * BARBATOS_RES2_PAGE_BYTES).unwrap();
    // Compact pages 0..3 into res2 pool to exercise BARBATOS_KV_LOOP_RESIDUAL_INT2 path too!
    for pg in 0..4u32 {
        check(unsafe {
            ffi::barbatos_residual_compact_page(
                fp8_dev.as_ptr() as *const u8,
                pg,
                res2_dev.as_mut_ptr() as *mut u8,
                pg,
                stream.raw(),
            )
        })
        .unwrap();
    }
    let pids_h: Vec<u32> = (0..NUM_PAGES as u32).collect();
    let rids_h: Vec<u32> = (0..NUM_PAGES as u32)
        .map(|p| if p < 4 { p } else { 0xFFFFFFFFu32 })
        .collect();
    let enc_h: Vec<u8> = (0..NUM_PAGES)
        .map(|p| if p < 4 { 1u8 } else { 0u8 })
        .collect();
    let pids_b: Vec<u8> = pids_h.iter().flat_map(|x| x.to_le_bytes()).collect();
    let rids_b: Vec<u8> = rids_h.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut pids_dev = DeviceBuf::alloc(pids_b.len()).unwrap();
    let mut rids_dev = DeviceBuf::alloc(rids_b.len()).unwrap();
    let mut enc_dev = DeviceBuf::alloc(enc_h.len()).unwrap();
    pids_dev.copy_from_host_async(&pids_b, &stream).unwrap();
    rids_dev.copy_from_host_async(&rids_b, &stream).unwrap();
    enc_dev.copy_from_host_async(&enc_h, &stream).unwrap();

    check(unsafe {
        ffi::barbatos_paged_full_attn_f32(
            q_dev.as_ptr() as *const f32,
            r_dev.as_ptr() as *const f32,
            sink_dev.as_ptr() as *const f32,
            gate_dev.as_ptr() as *const f32,
            rel_dev.as_ptr() as *const f32,
            fp8_dev.as_ptr() as *const u8,
            res2_dev.as_ptr() as *const u8,
            pids_dev.as_ptr() as *const u32,
            rids_dev.as_ptr() as *const u32,
            enc_dev.as_ptr() as *const u8,
            pos_dev.as_ptr() as *const i32,
            ROWS as i32,
            1, // full_visit_idx = 1 (res_slot = 0, anchor = 5)
            5,
            0,
            out_mma_dev.as_mut_ptr() as *mut f32,
            out_q8_dev.as_mut_ptr(),
            std::ptr::null_mut(),
            stream.raw(),
        )
    })
    .unwrap();

    for row in 0..ROWS {
        check(unsafe {
            ffi::barbatos_paged_full_attn_f32(
                (q_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                (r_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS * 16),
                (sink_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS),
                (gate_dev.as_ptr() as *const f32)
                    .add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                rel_dev.as_ptr() as *const f32,
                fp8_dev.as_ptr() as *const u8,
                res2_dev.as_ptr() as *const u8,
                pids_dev.as_ptr() as *const u32,
                rids_dev.as_ptr() as *const u32,
                enc_dev.as_ptr() as *const u8,
                (pos_dev.as_ptr() as *const i32).add(row),
                1,
                1,
                5,
                0,
                (out_ref_dev.as_mut_ptr() as *mut f32)
                    .add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                stream.raw(),
            )
        })
        .unwrap();
    }
    out_mma_dev.copy_to_host_async(&mut mma_b, &stream).unwrap();
    out_ref_dev.copy_to_host_async(&mut ref_b, &stream).unwrap();
    stream.sync().unwrap();

    let mm = bytes_as_f32(&mma_b);
    let rf = bytes_as_f32(&ref_b);
    let mut full_err = 0.0f32;
    let mut full_abs = 0.0f32;
    for i in 0..rf.len() {
        assert!(
            rf[i].is_finite() && mm[i].is_finite(),
            "Paged Full NaN/Inf at {i}"
        );
        full_abs = full_abs.max(rf[i].abs());
        full_err = full_err.max((rf[i] - mm[i]).abs());
    }
    assert!(
        full_abs > 1e-2,
        "Paged Full ref unexpectedly near zero: {full_abs}"
    );
    assert!(
        full_err < 5e-3 * full_abs.max(1.0),
        "Paged Full FlashAttention MMA parity err too high: max_err={full_err}, max_abs={full_abs}"
    );
}

