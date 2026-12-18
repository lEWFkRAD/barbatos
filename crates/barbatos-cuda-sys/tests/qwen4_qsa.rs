mod common;

use barbatos_cuda_sys::*;
#[allow(unused_imports)]
use common::{bytes_as_f32, bytes_as_i32, f32_as_bytes};

#[test]
fn cuda_qwen4_wy16_gdn_and_splitk_qsa_hardware_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut seed: u64 = 0x51A7_BEEF_CAFE_1234;
    let mut next_f = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((seed >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };

    // 1. WY-16 TF32 Tensor Core GDN Prefill vs Exact Token-by-Token Reference (rows=77 -> 4 full + 13 tail!)
    let rows = 77usize;
    let nk = 16usize;
    let nv = 32usize;
    let d = 128usize;
    let conv_dim = (nk * 2 + nv) * d; // 8192

    let qkv: Vec<f32> = (0..rows * conv_dim).map(|_| next_f() * 0.5).collect();
    let alpha: Vec<f32> = (0..rows * nv).map(|_| next_f() * 0.5 - 1.0).collect();
    let beta: Vec<f32> = (0..rows * nv).map(|_| next_f() * 0.8).collect();
    let ssm_a: Vec<f32> = (0..nv).map(|_| -0.1 - 0.3 * (next_f().abs())).collect();
    let dt_bias: Vec<f32> = (0..nv).map(|_| next_f() * 0.2).collect();
    let init_state: Vec<f32> = (0..nv * d * d).map(|_| next_f() * 0.05).collect();

    let to_bytes =
        |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    let mut d_qkv = DeviceBuf::alloc(qkv.len() * 4).unwrap();
    let mut d_a = DeviceBuf::alloc(alpha.len() * 4).unwrap();
    let mut d_b = DeviceBuf::alloc(beta.len() * 4).unwrap();
    let mut d_sa = DeviceBuf::alloc(ssm_a.len() * 4).unwrap();
    let mut d_dt = DeviceBuf::alloc(dt_bias.len() * 4).unwrap();
    let mut d_st_wy = DeviceBuf::alloc(init_state.len() * 4).unwrap();
    let mut d_st_ref = DeviceBuf::alloc(init_state.len() * 4).unwrap();
    let mut d_out_wy = DeviceBuf::alloc(rows * nv * d * 4).unwrap();
    let mut d_out_ref = DeviceBuf::alloc(rows * nv * d * 4).unwrap();

    d_qkv.copy_from_host_async(to_bytes(&qkv), &stream).unwrap();
    d_a.copy_from_host_async(to_bytes(&alpha), &stream).unwrap();
    d_b.copy_from_host_async(to_bytes(&beta), &stream).unwrap();
    d_sa.copy_from_host_async(to_bytes(&ssm_a), &stream)
        .unwrap();
    d_dt.copy_from_host_async(to_bytes(&dt_bias), &stream)
        .unwrap();
    d_st_wy
        .copy_from_host_async(to_bytes(&init_state), &stream)
        .unwrap();
    d_st_ref
        .copy_from_host_async(to_bytes(&init_state), &stream)
        .unwrap();

    // Run WY-16 (rows=77 >= 32)
    check(unsafe {
        ffi::barbatos_qwen4_gdn_recurrence_f32(
            d_qkv.as_ptr() as *const f32,
            d_a.as_ptr() as *const f32,
            d_b.as_ptr() as *const f32,
            d_sa.as_ptr() as *const f32,
            d_dt.as_ptr() as *const f32,
            d_st_wy.as_mut_ptr() as *mut f32,
            d_out_wy.as_mut_ptr() as *mut f32,
            rows as i32,
            nk as i32,
            nv as i32,
            d as i32,
            stream.raw(),
        )
    })
    .unwrap();

    // Run exact serial token-by-token (rows=1 x 77)
    for r in 0..rows {
        unsafe {
            check(ffi::barbatos_qwen4_gdn_recurrence_f32(
                (d_qkv.as_ptr() as *const f32).add(r * conv_dim),
                (d_a.as_ptr() as *const f32).add(r * nv),
                (d_b.as_ptr() as *const f32).add(r * nv),
                d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                d_st_ref.as_mut_ptr() as *mut f32,
                (d_out_ref.as_mut_ptr() as *mut f32).add(r * nv * d),
                1,
                nk as i32,
                nv as i32,
                d as i32,
                stream.raw(),
            ))
            .unwrap();
        }
    }

    let mut out_wy_b = vec![0u8; rows * nv * d * 4];
    let mut out_ref_b = vec![0u8; rows * nv * d * 4];
    let mut st_wy_b = vec![0u8; init_state.len() * 4];
    let mut st_ref_b = vec![0u8; init_state.len() * 4];
    d_out_wy.copy_to_host_async(&mut out_wy_b, &stream).unwrap();
    d_out_ref
        .copy_to_host_async(&mut out_ref_b, &stream)
        .unwrap();
    d_st_wy.copy_to_host_async(&mut st_wy_b, &stream).unwrap();
    d_st_ref.copy_to_host_async(&mut st_ref_b, &stream).unwrap();
    stream.sync().unwrap();

    let o_wy = bytes_as_f32(&out_wy_b);
    let o_rf = bytes_as_f32(&out_ref_b);
    let s_wy = bytes_as_f32(&st_wy_b);
    let s_rf = bytes_as_f32(&st_ref_b);
    let max_o_err = o_wy
        .iter()
        .zip(o_rf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let mut max_s_err = 0.0f32;
    let mut worst_i = 0usize;
    for (i, (&a, &b)) in s_wy.iter().zip(s_rf.iter()).enumerate() {
        let e = (a - b).abs();
        if e > max_s_err {
            max_s_err = e;
            worst_i = i;
        }
    }
    eprintln!(
        "WY-16 TF32 GDN Prefill (rows=77): max_out_err={max_o_err:.6}, max_state_err={max_s_err:.6} at idx={worst_i} (hv={}, k={}, v={}): wy={:.6} vs ref={:.6}",
        worst_i / 16384, (worst_i % 16384) / 128, worst_i % 128, s_wy[worst_i], s_rf[worst_i]
    );
    assert!(
        max_o_err < 2e-3,
        "WY-16 GDN output error too high: {max_o_err}"
    );
    assert!(
        max_s_err < 2e-3,
        "WY-16 GDN state error too high: {max_s_err}"
    );

    // 2. FlashDecoding Split-KV QSA (exact pos=713 AND sparse pos=2500!) vs reference GQA-8 kernel!
    let max_ctx = 2560usize;
    let q: Vec<f32> = (0..16 * 256).map(|_| next_f() * 0.5).collect();
    let gate: Vec<f32> = (0..16 * 256).map(|_| next_f() * 0.5).collect();
    let idx_q: Vec<f32> = (0..4 * 128).map(|_| next_f() * 0.5).collect();
    // Valid FP8 E4M3 bytes (avoid NaN 0x7f / 0xff)
    let k_fp8: Vec<u8> = (0..max_ctx * 2 * 256)
        .map(|_| (((next_f().abs() * 60.0) as u8) & 0x3f) | 0x20)
        .collect();
    let v_fp8: Vec<u8> = (0..max_ctx * 2 * 256)
        .map(|_| (((next_f().abs() * 60.0) as u8) & 0x3f) | 0x20)
        .collect();
    let idx_k_fp8: Vec<u8> = (0..(max_ctx / 4) * 128)
        .map(|_| (((next_f().abs() * 60.0) as u8) & 0x3f) | 0x20)
        .collect();

    let mut d_q = DeviceBuf::alloc(q.len() * 4).unwrap();
    let mut d_g = DeviceBuf::alloc(gate.len() * 4).unwrap();
    let mut d_iq = DeviceBuf::alloc(idx_q.len() * 4).unwrap();
    let mut d_kc = DeviceBuf::alloc(k_fp8.len()).unwrap();
    let mut d_vc = DeviceBuf::alloc(v_fp8.len()).unwrap();
    let mut d_ik = DeviceBuf::alloc(idx_k_fp8.len()).unwrap();
    let mut d_o_sk = DeviceBuf::alloc(16 * 256 * 4).unwrap();
    let mut d_o_rf = DeviceBuf::alloc(16 * 256 * 4).unwrap();
    let mut d_split = DeviceBuf::alloc(1536 * 1024).unwrap();

    d_q.copy_from_host_async(to_bytes(&q), &stream).unwrap();
    d_g.copy_from_host_async(to_bytes(&gate), &stream).unwrap();
    d_iq.copy_from_host_async(to_bytes(&idx_q), &stream)
        .unwrap();
    d_kc.copy_from_host_async(&k_fp8, &stream).unwrap();
    d_vc.copy_from_host_async(&v_fp8, &stream).unwrap();
    d_ik.copy_from_host_async(&idx_k_fp8, &stream).unwrap();

    for pos in [713i32, 2500i32] {
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                d_q.as_ptr() as *const f32,
                d_g.as_ptr() as *const f32,
                d_kc.as_ptr() as *const u8,
                d_vc.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_ik.as_ptr() as *const u8,
                d_o_sk.as_mut_ptr() as *mut f32,
                d_split.as_mut_ptr(),
                1,
                pos,
                16,
                2,
                256,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_f32(
                d_q.as_ptr() as *const f32,
                d_g.as_ptr() as *const f32,
                d_kc.as_ptr() as *const u8,
                d_vc.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_ik.as_ptr() as *const u8,
                d_o_rf.as_mut_ptr() as *mut f32,
                1,
                pos,
                16,
                2,
                256,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
        let mut sk_b = vec![0u8; 16 * 256 * 4];
        let mut rf_b = vec![0u8; 16 * 256 * 4];
        d_o_sk.copy_to_host_async(&mut sk_b, &stream).unwrap();
        d_o_rf.copy_to_host_async(&mut rf_b, &stream).unwrap();
        stream.sync().unwrap();
        let osk = bytes_as_f32(&sk_b);
        let orf = bytes_as_f32(&rf_b);
        let max_e = osk
            .iter()
            .zip(orf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("FlashDecoding Split-KV QSA (pos={pos}): max_err={max_e:.6}");
        let tol = if pos < 2048 { 1e-4 } else { 5e-3 };
        assert!(
            max_e < tol,
            "Split-KV QSA mismatch at pos={pos}: max_err={max_e}"
        );
    }

    // 3. FP16 Tensor Core QSA Prefill FlashAttention (rows=37, pos_start=13) vs exact rows=1 reference!
    let pf_rows = 37usize;
    let pf_pos0 = 13i32;
    let pf_q: Vec<f32> = (0..pf_rows * 16 * 256).map(|_| next_f() * 0.5).collect();
    let pf_g: Vec<f32> = (0..pf_rows * 16 * 256).map(|_| next_f() * 0.5).collect();
    let mut d_pf_q = DeviceBuf::alloc(pf_q.len() * 4).unwrap();
    let mut d_pf_g = DeviceBuf::alloc(pf_g.len() * 4).unwrap();
    let mut d_pf_mma = DeviceBuf::alloc(pf_q.len() * 4).unwrap();
    let mut d_pf_ref = DeviceBuf::alloc(pf_q.len() * 4).unwrap();
    d_pf_q
        .copy_from_host_async(to_bytes(&pf_q), &stream)
        .unwrap();
    d_pf_g
        .copy_from_host_async(to_bytes(&pf_g), &stream)
        .unwrap();

    check(unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_f32(
            d_pf_q.as_ptr() as *const f32,
            d_pf_g.as_ptr() as *const f32,
            d_kc.as_ptr() as *const u8,
            d_vc.as_ptr() as *const u8,
            d_iq.as_ptr() as *const f32,
            d_ik.as_ptr() as *const u8,
            d_pf_mma.as_mut_ptr() as *mut f32,
            pf_rows as i32,
            pf_pos0,
            16,
            2,
            256,
            2048,
            stream.raw(),
        )
    })
    .unwrap();
    for r in 0..pf_rows {
        unsafe {
            check(ffi::barbatos_qwen4_qsa_attn_gate_f32(
                (d_pf_q.as_ptr() as *const f32).add(r * 16 * 256),
                (d_pf_g.as_ptr() as *const f32).add(r * 16 * 256),
                d_kc.as_ptr() as *const u8,
                d_vc.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_ik.as_ptr() as *const u8,
                (d_pf_ref.as_mut_ptr() as *mut f32).add(r * 16 * 256),
                1,
                pf_pos0 + r as i32,
                16,
                2,
                256,
                2048,
                stream.raw(),
            ))
            .unwrap();
        }
    }
    let mut mma_b = vec![0u8; pf_q.len() * 4];
    let mut ref_b = vec![0u8; pf_q.len() * 4];
    d_pf_mma.copy_to_host_async(&mut mma_b, &stream).unwrap();
    d_pf_ref.copy_to_host_async(&mut ref_b, &stream).unwrap();
    stream.sync().unwrap();
    let o_mma = bytes_as_f32(&mma_b);
    let o_ref = bytes_as_f32(&ref_b);
    let max_pf_err = o_mma
        .iter()
        .zip(o_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("FP16 MMA QSA Prefill (rows={pf_rows}, pos0={pf_pos0}): max_err={max_pf_err:.6}");
    assert!(
        max_pf_err < 5e-3,
        "FP16 MMA QSA prefill mismatch: {max_pf_err}"
    );
}

#[test]
fn cuda_qwen4_sparse_prefill_mma_hardware_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    let _ = init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut seed = 0x5150_9a5a_1234_5678u64;
    let mut next_f = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (u32::MAX >> 1) as f32) * 2.0 - 1.0
    };
    let to_bytes = |s: &[f32]| -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
    };

    let rows = 37usize; // tests both full 16-row tiles and partial 5-row tail!
    let pos_start = 4096usize;
    let max_ctx = 4352usize;
    let budget = 2048i32;
    let q: Vec<f32> = (0..rows * 16 * 256).map(|_| next_f() * 0.4).collect();
    let gate: Vec<f32> = (0..rows * 16 * 256).map(|_| next_f() * 0.5).collect();
    let idx_q: Vec<f32> = (0..rows * 4 * 128).map(|_| next_f() * 0.6).collect();
    let k_fp8: Vec<u8> = (0..max_ctx * 2 * 256)
        .map(|_| (((next_f().abs() * 60.0) as u8) & 0x3f) | 0x20)
        .collect();
    let v_fp8: Vec<u8> = (0..max_ctx * 2 * 256)
        .map(|_| (((next_f().abs() * 60.0) as u8) & 0x3f) | 0x20)
        .collect();
    let idx_k_fp8: Vec<u8> = (0..(max_ctx / 4) * 128)
        .map(|_| (((next_f().abs() * 60.0) as u8) & 0x3f) | 0x20)
        .collect();

    let mut d_q = DeviceBuf::alloc(q.len() * 4).unwrap();
    let mut d_g = DeviceBuf::alloc(gate.len() * 4).unwrap();
    let mut d_iq = DeviceBuf::alloc(idx_q.len() * 4).unwrap();
    let mut d_kc = DeviceBuf::alloc(k_fp8.len()).unwrap();
    let mut d_vc = DeviceBuf::alloc(v_fp8.len()).unwrap();
    let mut d_ik = DeviceBuf::alloc(idx_k_fp8.len()).unwrap();
    let mut d_o_mma = DeviceBuf::alloc(q.len() * 4).unwrap();
    let mut d_o_ref = DeviceBuf::alloc(q.len() * 4).unwrap();
    let mut d_split = DeviceBuf::alloc(12 * 1024 * 1024).unwrap();

    d_q.copy_from_host_async(to_bytes(&q), &stream).unwrap();
    d_g.copy_from_host_async(to_bytes(&gate), &stream).unwrap();
    d_iq.copy_from_host_async(to_bytes(&idx_q), &stream)
        .unwrap();
    d_kc.copy_from_host_async(&k_fp8, &stream).unwrap();
    d_vc.copy_from_host_async(&v_fp8, &stream).unwrap();
    d_ik.copy_from_host_async(&idx_k_fp8, &stream).unwrap();

    check(unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
            d_q.as_ptr() as *const f32,
            d_g.as_ptr() as *const f32,
            d_kc.as_ptr() as *const u8,
            d_vc.as_ptr() as *const u8,
            d_iq.as_ptr() as *const f32,
            d_ik.as_ptr() as *const u8,
            d_o_mma.as_mut_ptr() as *mut f32,
            d_split.as_mut_ptr(),
            rows as i32,
            pos_start as i32,
            16,
            2,
            256,
            budget,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_f32(
            d_q.as_ptr() as *const f32,
            d_g.as_ptr() as *const f32,
            d_kc.as_ptr() as *const u8,
            d_vc.as_ptr() as *const u8,
            d_iq.as_ptr() as *const f32,
            d_ik.as_ptr() as *const u8,
            d_o_ref.as_mut_ptr() as *mut f32,
            rows as i32,
            pos_start as i32,
            16,
            2,
            256,
            budget,
            stream.raw(),
        )
    })
    .unwrap();

    let mut omma = vec![0.0f32; q.len()];
    let mut oref = vec![0.0f32; q.len()];
    unsafe {
        d_o_mma
            .copy_to_host_async(
                std::slice::from_raw_parts_mut(omma.as_mut_ptr() as *mut u8, q.len() * 4),
                &stream,
            )
            .unwrap();
        d_o_ref
            .copy_to_host_async(
                std::slice::from_raw_parts_mut(oref.as_mut_ptr() as *mut u8, q.len() * 4),
                &stream,
            )
            .unwrap();
    }
    stream.sync().unwrap();
    let max_err = omma
        .iter()
        .zip(oref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let mean_err = omma
        .iter()
        .zip(oref.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / (omma.len() as f32);
    eprintln!("Sparse Prefill MMA QSA (rows={rows}, pos={pos_start}): max_err={max_err:.6}, mean_err={mean_err:.7}");
    // Note: exact 15-bit FP16 radix top-K selection is strictly MORE accurate than the
    // legacy 64-bin scalar tie-breaker; on uniform-positive random keys, cut_bin tie-breaks account for ~1.5e-2 max diff.
    assert!(
        max_err < 2.0e-2 && mean_err < 1e-3,
        "Sparse Prefill MMA QSA mismatch: max={max_err} mean={mean_err}"
    );
}

#[test]
#[ignore = "heavy GPU microbenchmark (>1.8 GiB VRAM)"]
fn cuda_qwen4_sparse_prefill_41k_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    let _ = init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let budget = 2048i32;

    // Microbenchmark at 41K context (rows=512, pos_start=40960): MMA Indexer + 8KB Attn vs Legacy GQA8
    let bm_rows = 512usize;
    let bm_pos = 40960usize;
    let bm_ctx = 41472usize;
    let mut d_bq = DeviceBuf::alloc(bm_rows * 16 * 256 * 4).unwrap();
    let mut d_bg = DeviceBuf::alloc(bm_rows * 16 * 256 * 4).unwrap();
    let mut d_biq = DeviceBuf::alloc(bm_rows * 4 * 128 * 4).unwrap();
    let mut d_bkc = DeviceBuf::alloc(bm_ctx * 2 * 256).unwrap();
    let mut d_bvc = DeviceBuf::alloc(bm_ctx * 2 * 256).unwrap();
    let mut d_bik = DeviceBuf::alloc((bm_ctx / 4) * 128).unwrap();
    let mut d_bo = DeviceBuf::alloc(bm_rows * 16 * 256 * 4).unwrap();
    let mut d_bsplit = DeviceBuf::alloc(12 * 1024 * 1024).unwrap();
    d_bq.zero_async(&stream).unwrap();
    d_bg.zero_async(&stream).unwrap();
    d_biq.zero_async(&stream).unwrap();
    d_bkc.zero_async(&stream).unwrap();
    d_bvc.zero_async(&stream).unwrap();
    d_bik.zero_async(&stream).unwrap();
    d_bo.zero_async(&stream).unwrap();
    d_bsplit.zero_async(&stream).unwrap();
    stream.sync().unwrap();
    // Warmup
    for _ in 0..2 {
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                d_bq.as_ptr() as *const f32,
                d_bg.as_ptr() as *const f32,
                d_bkc.as_ptr() as *const u8,
                d_bvc.as_ptr() as *const u8,
                d_biq.as_ptr() as *const f32,
                d_bik.as_ptr() as *const u8,
                d_bo.as_mut_ptr() as *mut f32,
                d_bsplit.as_mut_ptr(),
                bm_rows as i32,
                bm_pos as i32,
                16,
                2,
                256,
                budget,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_f32(
                d_bq.as_ptr() as *const f32,
                d_bg.as_ptr() as *const f32,
                d_bkc.as_ptr() as *const u8,
                d_bvc.as_ptr() as *const u8,
                d_biq.as_ptr() as *const f32,
                d_bik.as_ptr() as *const u8,
                d_bo.as_mut_ptr() as *mut f32,
                bm_rows as i32,
                bm_pos as i32,
                16,
                2,
                256,
                budget,
                stream.raw(),
            )
        })
        .unwrap();
    }
    stream.sync().unwrap();
    let iters = 5usize;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                d_bq.as_ptr() as *const f32,
                d_bg.as_ptr() as *const f32,
                d_bkc.as_ptr() as *const u8,
                d_bvc.as_ptr() as *const u8,
                d_biq.as_ptr() as *const f32,
                d_bik.as_ptr() as *const u8,
                d_bo.as_mut_ptr() as *mut f32,
                d_bsplit.as_mut_ptr(),
                bm_rows as i32,
                bm_pos as i32,
                16,
                2,
                256,
                budget,
                stream.raw(),
            )
        })
        .unwrap();
    }
    stream.sync().unwrap();
    let ms_mma = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_f32(
                d_bq.as_ptr() as *const f32,
                d_bg.as_ptr() as *const f32,
                d_bkc.as_ptr() as *const u8,
                d_bvc.as_ptr() as *const u8,
                d_biq.as_ptr() as *const f32,
                d_bik.as_ptr() as *const u8,
                d_bo.as_mut_ptr() as *mut f32,
                bm_rows as i32,
                bm_pos as i32,
                16,
                2,
                256,
                budget,
                stream.raw(),
            )
        })
        .unwrap();
    }
    stream.sync().unwrap();
    let ms_ref = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    eprintln!("41K QSA Prefill (rows={bm_rows}, pos={bm_pos}): MMA+8KB={ms_mma:.2}ms vs Legacy={ms_ref:.2}ms (speedup={:.2}x)", ms_ref / ms_mma);
}

#[test]
fn cuda_qwen4_qsa_batch_parity_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QsaBatchSlot {
        k_cache: u64,
        v_cache: u64,
        idx_k_raw_cache: u64,
        idx_k_blk_cache: u64,
        max_ctx: i32,
        pad: i32,
        k_scl: u64,
        v_scl: u64,
    }

    let b_len = 12usize;
    let n_head = 16usize;
    let n_head_kv = 2usize;
    let head_dim = 256usize;
    let n_rot = 64usize;
    let max_ctx = 4096usize;
    let budget = 2048usize;
    let q_dim = n_head * head_dim; // 4096
    let q_proj_dim = q_dim * 2; // 8192
    let kv_dim = n_head_kv * head_dim; // 512
    let q8_row_bytes = (q_dim / 32) * 48;

    let mut rng: u64 = 0xfeed_beef_1234_5678;
    let mut rng_u8: u64 = 0x1234_5678_feed_beef;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((rng >> 40) as u32) as f32 / (1u32 << 24) as f32 - 0.5) * 1.2
    };

    let make_f32_buf = |n: usize, nf: &mut dyn FnMut() -> f32| -> DeviceBuf {
        let h: Vec<f32> = (0..n).map(|_| nf()).collect();
        let mut d = DeviceBuf::alloc(n * 4).unwrap();
        d.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(h.as_ptr() as *const u8, n * 4) },
            &stream,
        )
        .unwrap();
        d
    };
    let make_u8_buf = |n: usize, rng_st: &mut u64| -> DeviceBuf {
        let mut h = vec![0u8; n];
        for v in h.iter_mut() {
            *rng_st = rng_st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Safe non-NaN FP8 E4M3 range (0x18..0x57)
            *v = (0x20 + ((*rng_st >> 32) & 0x2F)) as u8;
        }
        let mut d = DeviceBuf::alloc(n).unwrap();
        d.copy_from_host_async(&h, &stream).unwrap();
        d
    };

    let d_q_proj = make_f32_buf(b_len * q_proj_dim, &mut next_f);
    let d_k_proj = make_f32_buf(b_len * kv_dim, &mut next_f);
    let d_v_proj = make_f32_buf(b_len * kv_dim, &mut next_f);
    let d_q_norm = make_f32_buf(head_dim, &mut next_f);
    let d_k_norm = make_f32_buf(head_dim, &mut next_f);
    let d_idx_q_in = make_f32_buf(b_len * 512, &mut next_f);
    let d_idx_k_in = make_f32_buf(b_len * 128, &mut next_f);
    let d_idx_q_norm = make_f32_buf(128, &mut next_f);
    let d_idx_k_norm = make_f32_buf(128, &mut next_f);

    // Mix dense (pos < 2048) and sparse (pos > 2048, including (pos & 3) == 3 block compress!)
    let pos_h: Vec<i32> = vec![
        15, 63, 127, 255, 511, 1023, 2047, 2503, 3000, 3199, 3555, 4091,
    ];
    let mut d_pos = DeviceBuf::alloc(b_len * 4).unwrap();
    d_pos
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(pos_h.as_ptr() as *const u8, b_len * 4) },
            &stream,
        )
        .unwrap();

    let mut k_ref = Vec::with_capacity(b_len);
    let mut v_ref = Vec::with_capacity(b_len);
    let mut raw_ref = Vec::with_capacity(b_len);
    let mut blk_ref = Vec::with_capacity(b_len);
    let mut k_bat = Vec::with_capacity(b_len);
    let mut v_bat = Vec::with_capacity(b_len);
    let mut raw_bat = Vec::with_capacity(b_len);
    let mut blk_bat = Vec::with_capacity(b_len);
    let mut slots_h = Vec::with_capacity(b_len);

    for _ in 0..b_len {
        let kr = make_u8_buf(max_ctx * kv_dim, &mut rng_u8);
        let vr = make_u8_buf(max_ctx * kv_dim, &mut rng_u8);
        let rr = make_f32_buf(32 * 128, &mut next_f);
        let br = make_u8_buf((max_ctx / 4) * 128, &mut rng_u8);
        let mut kb = DeviceBuf::alloc(kr.bytes()).unwrap();
        let mut vb = DeviceBuf::alloc(vr.bytes()).unwrap();
        let mut rb = DeviceBuf::alloc(rr.bytes()).unwrap();
        let mut bb = DeviceBuf::alloc(br.bytes()).unwrap();
        kb.copy_from_device_async(&kr, &stream).unwrap();
        vb.copy_from_device_async(&vr, &stream).unwrap();
        rb.copy_from_device_async(&rr, &stream).unwrap();
        bb.copy_from_device_async(&br, &stream).unwrap();
        slots_h.push(QsaBatchSlot {
            k_cache: kb.as_ptr() as u64,
            v_cache: vb.as_ptr() as u64,
            idx_k_raw_cache: rb.as_ptr() as u64,
            idx_k_blk_cache: bb.as_ptr() as u64,
            max_ctx: max_ctx as i32,
            pad: 0,
            k_scl: 0,
            v_scl: 0,
        });
        k_ref.push(kr);
        v_ref.push(vr);
        raw_ref.push(rr);
        blk_ref.push(br);
        k_bat.push(kb);
        v_bat.push(vb);
        raw_bat.push(rb);
        blk_bat.push(bb);
    }
    let mut d_slots = DeviceBuf::alloc(b_len * std::mem::size_of::<QsaBatchSlot>()).unwrap();
    d_slots
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(slots_h.as_ptr() as *const u8, d_slots.bytes()) },
            &stream,
        )
        .unwrap();

    let mut d_q_out_ref = DeviceBuf::alloc(b_len * q_dim * 4).unwrap();
    let mut d_gate_ref = DeviceBuf::alloc(b_len * q_dim * 4).unwrap();
    let mut d_idx_q_out_ref = DeviceBuf::alloc(b_len * 512 * 4).unwrap();
    let mut d_q8_ref = DeviceBuf::alloc(b_len * q8_row_bytes).unwrap();

    let mut d_q_out_bat = DeviceBuf::alloc(b_len * q_dim * 4).unwrap();
    let mut d_gate_bat = DeviceBuf::alloc(b_len * q_dim * 4).unwrap();
    let mut d_idx_q_out_bat = DeviceBuf::alloc(b_len * 512 * 4).unwrap();
    let mut d_q8_bat = DeviceBuf::alloc(b_len * q8_row_bytes).unwrap();

    let mut d_split = DeviceBuf::alloc(16 * 1536 * 1024).unwrap();
    d_split.zero_async(&stream).unwrap();

    // 1. Reference 12 x serial 1-row calls
    for bi in 0..b_len {
        check(unsafe {
            ffi::barbatos_qwen4_qsa_prep_all_1row_f32(
                (d_q_proj.as_ptr() as *const f32).add(bi * q_proj_dim),
                (d_k_proj.as_ptr() as *const f32).add(bi * kv_dim),
                (d_v_proj.as_ptr() as *const f32).add(bi * kv_dim),
                d_q_norm.as_ptr() as *const f32,
                d_k_norm.as_ptr() as *const f32,
                (d_idx_q_in.as_ptr() as *const f32).add(bi * 512),
                (d_idx_k_in.as_ptr() as *const f32).add(bi * 128),
                d_idx_q_norm.as_ptr() as *const f32,
                d_idx_k_norm.as_ptr() as *const f32,
                (d_q_out_ref.as_mut_ptr() as *mut f32).add(bi * q_dim),
                (d_gate_ref.as_mut_ptr() as *mut f32).add(bi * q_dim),
                k_ref[bi].as_mut_ptr() as *mut u8,
                v_ref[bi].as_mut_ptr() as *mut u8,
                (d_idx_q_out_ref.as_mut_ptr() as *mut f32).add(bi * 512),
                raw_ref[bi].as_mut_ptr() as *mut f32,
                blk_ref[bi].as_mut_ptr() as *mut u8,
                0,
                (d_pos.as_ptr() as *const i32).add(bi),
                max_ctx as i32,
                n_head as i32,
                n_head_kv as i32,
                head_dim as i32,
                n_rot as i32,
                1_000_000.0,
                1e-6,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_f32(
                (d_q_out_ref.as_ptr() as *const f32).add(bi * q_dim),
                (d_gate_ref.as_ptr() as *const f32).add(bi * q_dim),
                k_ref[bi].as_ptr() as *const u8,
                v_ref[bi].as_ptr() as *const u8,
                (d_idx_q_out_ref.as_ptr() as *const f32).add(bi * 512),
                blk_ref[bi].as_ptr() as *const u8,
                (d_q8_ref.as_mut_ptr() as *mut u8).add(bi * q8_row_bytes) as *mut std::ffi::c_void,
                d_split.as_mut_ptr(),
                0,
                (d_pos.as_ptr() as *const i32).add(bi),
                n_head as i32,
                n_head_kv as i32,
                budget as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }

    // 2. New batched multi-slot calls (1 prep + 1 attn for all 12 slots!)
    check(unsafe {
        ffi::barbatos_qwen4_qsa_prep_all_batch_f32(
            d_q_proj.as_ptr() as *const f32,
            d_k_proj.as_ptr() as *const f32,
            d_v_proj.as_ptr() as *const f32,
            d_q_norm.as_ptr() as *const f32,
            d_k_norm.as_ptr() as *const f32,
            d_idx_q_in.as_ptr() as *const f32,
            d_idx_k_in.as_ptr() as *const f32,
            d_idx_q_norm.as_ptr() as *const f32,
            d_idx_k_norm.as_ptr() as *const f32,
            d_q_out_bat.as_mut_ptr() as *mut f32,
            d_gate_bat.as_mut_ptr() as *mut f32,
            d_idx_q_out_bat.as_mut_ptr() as *mut f32,
            d_slots.as_ptr(),
            d_pos.as_ptr() as *const i32,
            b_len as i32,
            n_head as i32,
            n_head_kv as i32,
            head_dim as i32,
            n_rot as i32,
            1_000_000.0,
            1e-6,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
            d_q_out_bat.as_ptr() as *const f32,
            d_gate_bat.as_ptr() as *const f32,
            d_idx_q_out_bat.as_ptr() as *const f32,
            d_slots.as_ptr(),
            d_q8_bat.as_mut_ptr(),
            d_split.as_mut_ptr(),
            d_pos.as_ptr() as *const i32,
            b_len as i32,
            n_head as i32,
            n_head_kv as i32,
            budget as i32,
            stream.raw(),
        )
    })
    .unwrap();

    let mut h_ref = vec![0u8; b_len * q8_row_bytes];
    let mut h_bat = vec![0u8; b_len * q8_row_bytes];
    d_q8_ref.copy_to_host_async(&mut h_ref, &stream).unwrap();
    d_q8_bat.copy_to_host_async(&mut h_bat, &stream).unwrap();
    stream.sync().unwrap();

    // Dequantize Q8_1 blocks (32 int8 + f32 scale at offset 32, stride 48) and compare!
    let n_blk = b_len * (q_dim / 32);
    let mut max_err = 0.0f32;
    let mut max_abs = 0.0f32;
    for blk in 0..n_blk {
        let off = blk * 48;
        let dr = f32::from_le_bytes(h_ref[off + 32..off + 36].try_into().unwrap());
        let db = f32::from_le_bytes(h_bat[off + 32..off + 36].try_into().unwrap());
        for j in 0..32 {
            let vr = (h_ref[off + j] as i8) as f32 * dr;
            let vb = (h_bat[off + j] as i8) as f32 * db;
            max_abs = max_abs.max(vr.abs());
            max_err = max_err.max((vr - vb).abs());
        }
    }
    assert!(
        max_abs > 1e-3 && max_err < 1e-2 * max_abs.max(1.0),
        "QSA batch parity failed: max_err={max_err} max_abs={max_abs}"
    );

    // 3. Speed comparison (10 QSA layers x 20 iters)
    let iters = 200usize;
    stream.sync().unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for bi in 0..b_len {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_prep_all_1row_f32(
                    (d_q_proj.as_ptr() as *const f32).add(bi * q_proj_dim),
                    (d_k_proj.as_ptr() as *const f32).add(bi * kv_dim),
                    (d_v_proj.as_ptr() as *const f32).add(bi * kv_dim),
                    d_q_norm.as_ptr() as *const f32,
                    d_k_norm.as_ptr() as *const f32,
                    (d_idx_q_in.as_ptr() as *const f32).add(bi * 512),
                    (d_idx_k_in.as_ptr() as *const f32).add(bi * 128),
                    d_idx_q_norm.as_ptr() as *const f32,
                    d_idx_k_norm.as_ptr() as *const f32,
                    (d_q_out_ref.as_mut_ptr() as *mut f32).add(bi * q_dim),
                    (d_gate_ref.as_mut_ptr() as *mut f32).add(bi * q_dim),
                    k_ref[bi].as_mut_ptr() as *mut u8,
                    v_ref[bi].as_mut_ptr() as *mut u8,
                    (d_idx_q_out_ref.as_mut_ptr() as *mut f32).add(bi * 512),
                    raw_ref[bi].as_mut_ptr() as *mut f32,
                    blk_ref[bi].as_mut_ptr() as *mut u8,
                    0,
                    (d_pos.as_ptr() as *const i32).add(bi),
                    max_ctx as i32,
                    n_head as i32,
                    n_head_kv as i32,
                    head_dim as i32,
                    n_rot as i32,
                    1_000_000.0,
                    1e-6,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_f32(
                    (d_q_out_ref.as_ptr() as *const f32).add(bi * q_dim),
                    (d_gate_ref.as_ptr() as *const f32).add(bi * q_dim),
                    k_ref[bi].as_ptr() as *const u8,
                    v_ref[bi].as_ptr() as *const u8,
                    (d_idx_q_out_ref.as_ptr() as *const f32).add(bi * 512),
                    blk_ref[bi].as_ptr() as *const u8,
                    (d_q8_ref.as_mut_ptr() as *mut u8).add(bi * q8_row_bytes)
                        as *mut std::ffi::c_void,
                    d_split.as_mut_ptr(),
                    0,
                    (d_pos.as_ptr() as *const i32).add(bi),
                    n_head as i32,
                    n_head_kv as i32,
                    budget as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
    }
    stream.sync().unwrap();
    let serial_10l_ms = t0.elapsed().as_secs_f64() * 1000.0 * 10.0 / iters as f64;

    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        check(unsafe {
            ffi::barbatos_qwen4_qsa_prep_all_batch_f32(
                d_q_proj.as_ptr() as *const f32,
                d_k_proj.as_ptr() as *const f32,
                d_v_proj.as_ptr() as *const f32,
                d_q_norm.as_ptr() as *const f32,
                d_k_norm.as_ptr() as *const f32,
                d_idx_q_in.as_ptr() as *const f32,
                d_idx_k_in.as_ptr() as *const f32,
                d_idx_q_norm.as_ptr() as *const f32,
                d_idx_k_norm.as_ptr() as *const f32,
                d_q_out_bat.as_mut_ptr() as *mut f32,
                d_gate_bat.as_mut_ptr() as *mut f32,
                d_idx_q_out_bat.as_mut_ptr() as *mut f32,
                d_slots.as_ptr(),
                d_pos.as_ptr() as *const i32,
                b_len as i32,
                n_head as i32,
                n_head_kv as i32,
                head_dim as i32,
                n_rot as i32,
                1_000_000.0,
                1e-6,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
                d_q_out_bat.as_ptr() as *const f32,
                d_gate_bat.as_ptr() as *const f32,
                d_idx_q_out_bat.as_ptr() as *const f32,
                d_slots.as_ptr(),
                d_q8_bat.as_mut_ptr(),
                d_split.as_mut_ptr(),
                d_pos.as_ptr() as *const i32,
                b_len as i32,
                n_head as i32,
                n_head_kv as i32,
                budget as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    stream.sync().unwrap();
    let batch_10l_ms = t1.elapsed().as_secs_f64() * 1000.0 * 10.0 / iters as f64;
    eprintln!(
        "PARITY+BENCH QSA batch B={b_len} (mixed dense+sparse): max_err={max_err:.6}/{max_abs:.4} | 10L serial={serial_10l_ms:.2}ms -> batch={batch_10l_ms:.2}ms ({:.2}x faster!)",
        serial_10l_ms / batch_10l_ms
    );
}

#[test]
#[ignore = "C=18 long-context QSA microbenchmark"]
fn cuda_qwen4_qsa_c18_longctx_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QsaBatchSlot {
        k_cache: u64,
        v_cache: u64,
        idx_k_raw_cache: u64,
        idx_k_blk_cache: u64,
        max_ctx: i32,
        pad: i32,
        k_scl: u64,
        v_scl: u64,
    }

    let b_len = 18usize;
    let n_head = 16usize;
    let n_head_kv = 2usize;
    let head_dim = 256usize;
    let budget = 2048usize;
    let max_ctx = 160_000usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let q8_row_bytes = (q_dim / 32) * 48;

    let d_q = DeviceBuf::alloc(b_len * q_dim * 4).unwrap();
    let d_gate = DeviceBuf::alloc(b_len * q_dim * 4).unwrap();
    let mut d_idx_q = DeviceBuf::alloc(b_len * 512 * 4).unwrap();
    let mut d_q8 = DeviceBuf::alloc(b_len * q8_row_bytes).unwrap();
    let mut d_split = DeviceBuf::alloc(b_len * 1536 * 1024).unwrap();

    // Put a realistic needle peak so 99% of blocks land in bin 0 (worst-case tie_cnt/hist contention!)
    let h_idx_q = vec![1.0f32; b_len * 512];
    d_idx_q
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(h_idx_q.as_ptr() as *const u8, h_idx_q.len() * 4) },
            &stream,
        )
        .unwrap();

    // Share 1 large 160K KV/indexer buffer across slots (160K * 512B * 2 = 164 MB + 5 MB idx_blk)
    let d_k = DeviceBuf::alloc(max_ctx * kv_dim).unwrap();
    let d_v = DeviceBuf::alloc(max_ctx * kv_dim).unwrap();
    let d_raw = DeviceBuf::alloc(32 * 128 * 4).unwrap();
    let mut d_blk = DeviceBuf::alloc((max_ctx / 4) * 128).unwrap();
    let mut h_blk = vec![0x30u8; (max_ctx / 4) * 128]; // uniform baseline FP8 ~0.5
                                                       // Plant 16 needle blocks with large FP8 value (0x68) so 99.9% of blocks cluster in bin 0!
    for nb in 0..16 {
        let off = (nb * 1000) * 128;
        for j in 0..128 {
            h_blk[off + j] = 0x68u8;
        }
    }
    d_blk.copy_from_host_async(&h_blk, &stream).unwrap();

    let slots_h: Vec<QsaBatchSlot> = (0..b_len)
        .map(|_| QsaBatchSlot {
            k_cache: d_k.as_ptr() as u64,
            v_cache: d_v.as_ptr() as u64,
            idx_k_raw_cache: d_raw.as_ptr() as u64,
            idx_k_blk_cache: d_blk.as_ptr() as u64,
            max_ctx: max_ctx as i32,
            pad: 0,
            k_scl: 0,
            v_scl: 0,
        })
        .collect();
    let mut d_slots = DeviceBuf::alloc(b_len * std::mem::size_of::<QsaBatchSlot>()).unwrap();
    d_slots
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(slots_h.as_ptr() as *const u8, d_slots.bytes()) },
            &stream,
        )
        .unwrap();
    let mut d_pos = DeviceBuf::alloc(b_len * 4).unwrap();

    for &(label, pos_long, n_long) in &[
        ("all18_short(200)", 200i32, 0usize),
        ("17x200+1x150K", 150_000i32, 1usize),
        ("all18_8K", 8_192i32, 18usize),
        ("all18_150K", 150_000i32, 18usize),
    ] {
        let mut pos_h = vec![200i32; b_len];
        for pos_slot in pos_h.iter_mut().take(n_long) {
            *pos_slot = pos_long;
        }
        d_pos
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(pos_h.as_ptr() as *const u8, b_len * 4) },
                &stream,
            )
            .unwrap();
        for &sk in &[32i32, 16, 8] {
            unsafe { ffi::barbatos_set_qsa_split_k(sk) };
            // Warmup
            for _ in 0..10 {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
                        d_q.as_ptr() as *const f32,
                        d_gate.as_ptr() as *const f32,
                        d_idx_q.as_ptr() as *const f32,
                        d_slots.as_ptr(),
                        d_q8.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        d_pos.as_ptr() as *const i32,
                        b_len as i32,
                        n_head as i32,
                        n_head_kv as i32,
                        budget as i32,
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
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
                        d_q.as_ptr() as *const f32,
                        d_gate.as_ptr() as *const f32,
                        d_idx_q.as_ptr() as *const f32,
                        d_slots.as_ptr(),
                        d_q8.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        d_pos.as_ptr() as *const i32,
                        b_len as i32,
                        n_head as i32,
                        n_head_kv as i32,
                        budget as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            let ms_10l = t0.elapsed().as_secs_f64() * 1000.0 * 10.0 / iters as f64;
            eprintln!("QSA_C18 {label:16} split_k={sk:2} -> 10L = {ms_10l:6.3} ms");
        }
    }
    unsafe { ffi::barbatos_set_qsa_split_k(32) };
}

#[test]
fn cuda_qwen4_qsa_nvfp4_storage_and_attention_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    let n_head = 16usize;
    let n_head_kv = 2usize;
    let head_dim = 256usize;
    let n_rot = 64usize;
    let max_ctx = 1024usize;
    let seq = 128usize;
    let budget = 2048usize;
    let q_dim = n_head * head_dim; // 4096
    let q_proj_dim = q_dim * 2; // 8192
    let kv_dim = n_head_kv * head_dim; // 512
    let q8_row_bytes = (q_dim / 32) * 48;

    let mut rng: u64 = 0xabcd_ef01_2345_6789;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((rng >> 40) as u32) as f32 / (1u32 << 24) as f32 - 0.5) * 1.2
    };
    let to_bytes =
        |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    let make_f32 = |h: &[f32]| -> DeviceBuf {
        let mut d = DeviceBuf::alloc(h.len() * 4).unwrap();
        d.copy_from_host_async(to_bytes(h), &stream).unwrap();
        d
    };

    // Host inputs: one projection row per position.
    let q_proj_h: Vec<f32> = (0..seq * q_proj_dim).map(|_| next_f()).collect();
    let k_proj_h: Vec<f32> = (0..seq * kv_dim).map(|_| next_f()).collect();
    // V rows get a per-row gain cycle so the cache sees varied dynamic range.
    let v_proj_h: Vec<f32> = (0..seq * kv_dim)
        .map(|i| {
            let row = i / kv_dim;
            let gain = 0.35 + 0.45 * ((row % 7) as f32);
            next_f() * gain
        })
        .collect();
    let q_norm_h: Vec<f32> = (0..head_dim).map(|_| 0.9 + 0.2 * next_f().abs()).collect();
    let k_norm_h: Vec<f32> = (0..head_dim).map(|_| 0.9 + 0.2 * next_f().abs()).collect();
    let idx_q_in_h: Vec<f32> = (0..512).map(|_| next_f()).collect();
    let idx_k_in_h: Vec<f32> = (0..128).map(|_| next_f()).collect();
    let idx_q_norm_h: Vec<f32> = (0..128).map(|_| 0.9 + 0.2 * next_f().abs()).collect();
    let idx_k_norm_h: Vec<f32> = (0..128).map(|_| 0.9 + 0.2 * next_f().abs()).collect();
    let pos_h: Vec<i32> = (0..seq as i32).collect();

    let d_q_proj = make_f32(&q_proj_h);
    let d_k_proj = make_f32(&k_proj_h);
    let d_v_proj = make_f32(&v_proj_h);
    let d_q_norm = make_f32(&q_norm_h);
    let d_k_norm = make_f32(&k_norm_h);
    let d_idx_q_in = make_f32(&idx_q_in_h);
    let d_idx_k_in = make_f32(&idx_k_in_h);
    let d_idx_q_norm = make_f32(&idx_q_norm_h);
    let d_idx_k_norm = make_f32(&idx_k_norm_h);
    let mut d_pos = DeviceBuf::alloc(seq * 4).unwrap();
    d_pos
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(pos_h.as_ptr() as *const u8, seq * 4) },
            &stream,
        )
        .unwrap();

    // FP8 caches.
    let mut d_k8 = DeviceBuf::alloc(max_ctx * kv_dim).unwrap();
    let mut d_v8 = DeviceBuf::alloc(max_ctx * kv_dim).unwrap();
    let mut d_raw8 = DeviceBuf::alloc(32 * 128 * 4).unwrap();
    let mut d_blk8 = DeviceBuf::alloc((max_ctx / 4) * 128).unwrap();
    // 4-bit asymmetric KV caches: packed rows are head_dim/2 bytes per head,
    // metadata is (head_dim/16)*2 bytes per head ([min_fp8, scale_fp8] pairs).
    let meta_per_th = (head_dim / 16) * 2;
    let mut d_k4 = DeviceBuf::alloc(max_ctx * kv_dim / 2).unwrap();
    let mut d_v4 = DeviceBuf::alloc(max_ctx * kv_dim / 2).unwrap();
    let mut d_kscl = DeviceBuf::alloc(max_ctx * n_head_kv * meta_per_th).unwrap();
    let mut d_vscl = DeviceBuf::alloc(max_ctx * n_head_kv * meta_per_th).unwrap();
    let mut d_raw4 = DeviceBuf::alloc(32 * 128 * 4).unwrap();
    let mut d_blk4 = DeviceBuf::alloc((max_ctx / 4) * 128).unwrap();
    d_k8.zero_async(&stream).unwrap();
    d_v8.zero_async(&stream).unwrap();
    d_k4.zero_async(&stream).unwrap();
    d_v4.zero_async(&stream).unwrap();
    d_kscl.zero_async(&stream).unwrap();
    d_vscl.zero_async(&stream).unwrap();

    let mut d_q_out = DeviceBuf::alloc(q_dim * 4).unwrap();
    let mut d_gate = DeviceBuf::alloc(q_dim * 4).unwrap();
    let mut d_q_out4 = DeviceBuf::alloc(q_dim * 4).unwrap();
    let mut d_gate4 = DeviceBuf::alloc(q_dim * 4).unwrap();
    let mut d_idx_q_out = DeviceBuf::alloc(512 * 4).unwrap();
    let mut d_idx_q_out4 = DeviceBuf::alloc(512 * 4).unwrap();

    // Commit seq rows into both caches with identical inputs.
    for p in 0..seq {
        let pos_dev = unsafe { (d_pos.as_ptr() as *const i32).add(p) };
        check(unsafe {
            ffi::barbatos_qwen4_qsa_prep_all_1row_f32(
                (d_q_proj.as_ptr() as *const f32).add(p * q_proj_dim),
                (d_k_proj.as_ptr() as *const f32).add(p * kv_dim),
                (d_v_proj.as_ptr() as *const f32).add(p * kv_dim),
                d_q_norm.as_ptr() as *const f32,
                d_k_norm.as_ptr() as *const f32,
                d_idx_q_in.as_ptr() as *const f32,
                d_idx_k_in.as_ptr() as *const f32,
                d_idx_q_norm.as_ptr() as *const f32,
                d_idx_k_norm.as_ptr() as *const f32,
                d_q_out.as_mut_ptr() as *mut f32,
                d_gate.as_mut_ptr() as *mut f32,
                d_k8.as_mut_ptr() as *mut u8,
                d_v8.as_mut_ptr() as *mut u8,
                d_idx_q_out.as_mut_ptr() as *mut f32,
                d_raw8.as_mut_ptr() as *mut f32,
                d_blk8.as_mut_ptr() as *mut u8,
                0,
                pos_dev,
                max_ctx as i32,
                n_head as i32,
                n_head_kv as i32,
                head_dim as i32,
                n_rot as i32,
                1_000_000.0,
                1e-6,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_prep_all_1row_nvfp4_f32(
                (d_q_proj.as_ptr() as *const f32).add(p * q_proj_dim),
                (d_k_proj.as_ptr() as *const f32).add(p * kv_dim),
                (d_v_proj.as_ptr() as *const f32).add(p * kv_dim),
                d_q_norm.as_ptr() as *const f32,
                d_k_norm.as_ptr() as *const f32,
                d_idx_q_in.as_ptr() as *const f32,
                d_idx_k_in.as_ptr() as *const f32,
                d_idx_q_norm.as_ptr() as *const f32,
                d_idx_k_norm.as_ptr() as *const f32,
                d_q_out4.as_mut_ptr() as *mut f32,
                d_gate4.as_mut_ptr() as *mut f32,
                d_k4.as_mut_ptr() as *mut u8,
                d_v4.as_mut_ptr() as *mut u8,
                d_kscl.as_mut_ptr() as *mut u8,
                d_vscl.as_mut_ptr() as *mut u8,
                d_idx_q_out4.as_mut_ptr() as *mut f32,
                d_raw4.as_mut_ptr() as *mut f32,
                d_blk4.as_mut_ptr() as *mut u8,
                0,
                pos_dev,
                max_ctx as i32,
                n_head as i32,
                n_head_kv as i32,
                head_dim as i32,
                n_rot as i32,
                1_000_000.0,
                1e-6,
                stream.raw(),
            )
        })
        .unwrap();
    }

    // Decode attention at the final position. Both runs share the FP8 run's
    // q/gate and indexer state so only the KV storage format differs.
    let mut d_split = DeviceBuf::alloc(16 * 1536 * 1024).unwrap();
    d_split.zero_async(&stream).unwrap();
    let mut d_q8_a = DeviceBuf::alloc(q8_row_bytes).unwrap();
    let mut d_q8_b = DeviceBuf::alloc(q8_row_bytes).unwrap();
    let pos_last = unsafe { (d_pos.as_ptr() as *const i32).add(seq - 1) };
    check(unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_f32(
            d_q_out.as_ptr() as *const f32,
            d_gate.as_ptr() as *const f32,
            d_k8.as_ptr() as *const u8,
            d_v8.as_ptr() as *const u8,
            d_idx_q_out.as_ptr() as *const f32,
            d_blk8.as_ptr() as *const u8,
            d_q8_a.as_mut_ptr(),
            d_split.as_mut_ptr(),
            0,
            pos_last,
            n_head as i32,
            n_head_kv as i32,
            budget as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_nvfp4_f32(
            d_q_out.as_ptr() as *const f32,
            d_gate.as_ptr() as *const f32,
            d_k4.as_ptr() as *const u8,
            d_v4.as_ptr() as *const u8,
            d_kscl.as_ptr() as *const u8,
            d_vscl.as_ptr() as *const u8,
            d_idx_q_out.as_ptr() as *const f32,
            d_blk8.as_ptr() as *const u8,
            d_q8_b.as_mut_ptr(),
            d_split.as_mut_ptr(),
            0,
            pos_last,
            n_head as i32,
            n_head_kv as i32,
            budget as i32,
            stream.raw(),
        )
    })
    .unwrap();

    // Read everything back.
    let mut h_k8 = vec![0u8; max_ctx * kv_dim];
    let mut h_v8 = vec![0u8; max_ctx * kv_dim];
    let mut h_k4 = vec![0u8; max_ctx * kv_dim / 2];
    let mut h_v4 = vec![0u8; max_ctx * kv_dim / 2];
    let mut h_ks = vec![0u8; max_ctx * n_head_kv * meta_per_th];
    let mut h_vs = vec![0u8; max_ctx * n_head_kv * meta_per_th];
    let mut h_q8a = vec![0u8; q8_row_bytes];
    let mut h_q8b = vec![0u8; q8_row_bytes];
    d_k8.copy_to_host_async(&mut h_k8, &stream).unwrap();
    d_v8.copy_to_host_async(&mut h_v8, &stream).unwrap();
    d_k4.copy_to_host_async(&mut h_k4, &stream).unwrap();
    d_v4.copy_to_host_async(&mut h_v4, &stream).unwrap();
    d_kscl.copy_to_host_async(&mut h_ks, &stream).unwrap();
    d_vscl.copy_to_host_async(&mut h_vs, &stream).unwrap();
    d_q8_a.copy_to_host_async(&mut h_q8a, &stream).unwrap();
    d_q8_b.copy_to_host_async(&mut h_q8b, &stream).unwrap();
    stream.sync().unwrap();

    fn e4m3(b: u8) -> f32 {
        let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let exp = ((b >> 3) & 0xF) as i32;
        let man = (b & 0x7) as f32;
        if exp == 0 {
            sign * (man / 8.0) * (1.0f32 / 64.0)
        } else if exp == 15 && man == 7.0 {
            f32::NAN
        } else {
            sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7)
        }
    }
    // Storage error: 4-bit asymmetric decode (min_fp8 + nib * scale_fp8) vs FP8 decode.
    let (mut k_max, mut k_sq, mut v_max, mut v_sq, mut v8_true_sq, mut v4_true_sq) =
        (0.0f32, 0.0f64, 0.0f32, 0.0f64, 0.0f64, 0.0f64);
    let (mut k_ref_max, mut v_ref_max) = (0.0f32, 0.0f32);
    let mut n = 0usize;
    for pos in 0..seq {
        for hk in 0..n_head_kv {
            let row = pos * n_head_kv + hk;
            for d in 0..head_dim {
                let f8k = e4m3(h_k8[row * head_dim + d]);
                let f8v = e4m3(h_v8[row * head_dim + d]);
                let byte = h_k4[row * (head_dim / 2) + (d >> 1)];
                let nib = if d & 1 == 0 { byte & 0xF } else { byte >> 4 };
                let m_off = row * meta_per_th + ((d >> 4) << 1);
                let mn_k = e4m3(h_ks[m_off]);
                let scl_k = e4m3(h_ks[m_off + 1]);
                let f4k = mn_k + (nib as f32) * scl_k;
                let bytev = h_v4[row * (head_dim / 2) + (d >> 1)];
                let nibv = if d & 1 == 0 { bytev & 0xF } else { bytev >> 4 };
                let mn_v = e4m3(h_vs[m_off]);
                let scl_v = e4m3(h_vs[m_off + 1]);
                let f4v = mn_v + (nibv as f32) * scl_v;
                k_ref_max = k_ref_max.max(f8k.abs());
                v_ref_max = v_ref_max.max(f8v.abs());
                k_max = k_max.max((f4k - f8k).abs());
                v_max = v_max.max((f4v - f8v).abs());
                k_sq += ((f4k - f8k) as f64).powi(2);
                v_sq += ((f4v - f8v) as f64).powi(2);
                let true_v = v_proj_h[pos * kv_dim + hk * head_dim + d];
                v8_true_sq += ((f8v - true_v) as f64).powi(2);
                v4_true_sq += ((f4v - true_v) as f64).powi(2);
                n += 1;
            }
        }
    }
    let nf = n as f64;
    let k_rms = (k_sq / nf).sqrt() as f32;
    let v_rms = (v_sq / nf).sqrt() as f32;
    let v8_true_rms = (v8_true_sq / nf).sqrt() as f32;
    let v4_true_rms = (v4_true_sq / nf).sqrt() as f32;

    // Attention output error (dequantized Q8 blocks, same scheme as the
    // batch parity test).
    let (mut a_max, mut a_sq, mut a_ref_max) = (0.0f32, 0.0f64, 0.0f32);
    let mut na = 0usize;
    for blk in 0..(q_dim / 32) {
        let off = blk * 48;
        let da = f32::from_le_bytes(h_q8a[off + 32..off + 36].try_into().unwrap());
        let db = f32::from_le_bytes(h_q8b[off + 32..off + 36].try_into().unwrap());
        for j in 0..32 {
            let va = (h_q8a[off + j] as i8) as f32 * da;
            let vb = (h_q8b[off + j] as i8) as f32 * db;
            a_ref_max = a_ref_max.max(va.abs());
            a_max = a_max.max((va - vb).abs());
            a_sq += ((va - vb) as f64).powi(2);
            na += 1;
        }
    }
    let a_rms = (a_sq / na as f64).sqrt() as f32;
    eprintln!(
        "NVFP4 parity: K store max={k_max:.5} rms={k_rms:.5} (refmax {k_ref_max:.3}) | \
         V store max={v_max:.5} rms={v_rms:.5} (refmax {v_ref_max:.3}) | \
         V vs true: fp8 rms={v8_true_rms:.5} nvfp4 rms={v4_true_rms:.5} | \
         attn out max={a_max:.5} rms={a_rms:.5} (refmax {a_ref_max:.3})"
    );
    assert!(k_ref_max > 0.1 && v_ref_max > 0.1, "caches look empty");
    assert!(
        k_max < 0.22 * k_ref_max && v_max < 0.22 * v_ref_max,
        "NVFP4 storage error too large: K {k_max} V {v_max}"
    );
    assert!(
        a_max < 0.08 * a_ref_max.max(1.0),
        "NVFP4 attention drift too large: {a_max} vs refmax {a_ref_max}"
    );

    // Also verify 8-row dpos verify (DFlash2 verify path) matches 1-row sequential
    // NVFP4 bit-for-bit, AND prefill shadow bridge (rows=16) matches FP8 closely!
    let verify_rows = 8usize;
    let d_pos_verify = unsafe { (d_pos.as_ptr() as *const i32).add(seq - verify_rows) };
    let mut d_q_v = DeviceBuf::alloc(verify_rows * q_dim * 4).unwrap();
    let mut d_g_v = DeviceBuf::alloc(verify_rows * q_dim * 4).unwrap();
    let mut d_q8_v = DeviceBuf::alloc(verify_rows * (q_dim / 32) * 48).unwrap();
    d_q8_v.zero_async(&stream).unwrap();
    let mut d_k4_v = DeviceBuf::alloc(max_ctx * kv_dim / 2).unwrap();
    let mut d_v4_v = DeviceBuf::alloc(max_ctx * kv_dim / 2).unwrap();
    let mut d_ks_v = DeviceBuf::alloc(max_ctx * n_head_kv * meta_per_th).unwrap();
    let mut d_vs_v = DeviceBuf::alloc(max_ctx * n_head_kv * meta_per_th).unwrap();
    check(unsafe {
        ffi::barbatos_cuda_memcpy_d2d_async(
            d_k4_v.as_mut_ptr(),
            d_k4.as_ptr(),
            d_k4.bytes(),
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_cuda_memcpy_d2d_async(
            d_v4_v.as_mut_ptr(),
            d_v4.as_ptr(),
            d_v4.bytes(),
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_cuda_memcpy_d2d_async(
            d_ks_v.as_mut_ptr(),
            d_kscl.as_ptr(),
            d_kscl.bytes(),
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_cuda_memcpy_d2d_async(
            d_vs_v.as_mut_ptr(),
            d_vscl.as_ptr(),
            d_vscl.bytes(),
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_qsa_q_prep_dpos_f32(
            (d_q_proj.as_ptr() as *const f32).add((seq - verify_rows) * q_proj_dim),
            d_q_norm.as_ptr() as *const f32,
            d_q_v.as_mut_ptr() as *mut f32,
            d_g_v.as_mut_ptr() as *mut f32,
            verify_rows as i32,
            d_pos_verify,
            n_head as i32,
            head_dim as i32,
            n_rot as i32,
            1_000_000.0,
            1e-6,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_qsa_kv_commit_dpos_nvfp4_f32(
            (d_k_proj.as_ptr() as *const f32).add((seq - verify_rows) * kv_dim),
            (d_v_proj.as_ptr() as *const f32).add((seq - verify_rows) * kv_dim),
            d_k_norm.as_ptr() as *const f32,
            d_k4_v.as_mut_ptr() as *mut u8,
            d_v4_v.as_mut_ptr() as *mut u8,
            d_ks_v.as_mut_ptr() as *mut u8,
            d_vs_v.as_mut_ptr() as *mut u8,
            verify_rows as i32,
            d_pos_verify,
            max_ctx as i32,
            n_head_kv as i32,
            head_dim as i32,
            n_rot as i32,
            1_000_000.0,
            1e-6,
            stream.raw(),
        )
    })
    .unwrap();
    let mut d_idx_qv = DeviceBuf::alloc(verify_rows * 512 * 4).unwrap();
    for r in 0..verify_rows {
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                (d_idx_qv.as_mut_ptr() as *mut f32).add(r * 512) as *mut std::ffi::c_void,
                d_idx_q_out4.as_ptr(),
                512 * 4,
                stream.raw(),
            )
        })
        .unwrap();
    }
    check(unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_nvfp4_f32(
            d_q_v.as_ptr() as *const f32,
            d_g_v.as_ptr() as *const f32,
            d_k4_v.as_ptr() as *const u8,
            d_v4_v.as_ptr() as *const u8,
            d_ks_v.as_ptr() as *const u8,
            d_vs_v.as_ptr() as *const u8,
            d_idx_qv.as_ptr() as *const f32,
            d_blk4.as_ptr() as *const u8,
            d_q8_v.as_mut_ptr(),
            d_split.as_mut_ptr(),
            verify_rows as i32,
            d_pos_verify,
            n_head as i32,
            n_head_kv as i32,
            budget as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let mut h_q8v = vec![0u8; verify_rows * (q_dim / 32) * 48];
    d_q8_v.copy_to_host_async(&mut h_q8v, &stream).unwrap();
    stream.sync().unwrap();
    let last_off = (verify_rows - 1) * (q_dim / 32) * 48;
    assert_eq!(
        &h_q8v[last_off..last_off + (q_dim / 32) * 48],
        &h_q8b[..],
        "8-row dpos NVFP4 verify last row must match 1-row NVFP4 bit-for-bit"
    );

    // Prefill shadow dequant bridge check (rows = 16 > 8):
    let pf_rows = 16usize;
    let mut d_pf_q = DeviceBuf::alloc(pf_rows * q_dim * 4).unwrap();
    let mut d_pf_g = DeviceBuf::alloc(pf_rows * q_dim * 4).unwrap();
    let mut d_pf_iq = DeviceBuf::alloc(pf_rows * 512 * 4).unwrap();
    let mut d_pf_out8 = DeviceBuf::alloc(pf_rows * q_dim * 4).unwrap();
    let mut d_pf_out4 = DeviceBuf::alloc(pf_rows * q_dim * 4).unwrap();
    let mut d_shadow_k = DeviceBuf::alloc(max_ctx * kv_dim).unwrap();
    let mut d_shadow_v = DeviceBuf::alloc(max_ctx * kv_dim).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_qsa_q_prep_f32(
            (d_q_proj.as_ptr() as *const f32).add((seq - pf_rows) * q_proj_dim),
            d_q_norm.as_ptr() as *const f32,
            d_pf_q.as_mut_ptr() as *mut f32,
            d_pf_g.as_mut_ptr() as *mut f32,
            pf_rows as i32,
            (seq - pf_rows) as i32,
            n_head as i32,
            head_dim as i32,
            n_rot as i32,
            1_000_000.0,
            1e-6,
            stream.raw(),
        )
    })
    .unwrap();
    d_pf_iq.zero_async(&stream).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
            d_pf_q.as_ptr() as *const f32,
            d_pf_g.as_ptr() as *const f32,
            d_k8.as_ptr() as *const u8,
            d_v8.as_ptr() as *const u8,
            d_pf_iq.as_ptr() as *const f32,
            d_blk8.as_ptr() as *const u8,
            d_pf_out8.as_mut_ptr() as *mut f32,
            d_split.as_mut_ptr(),
            pf_rows as i32,
            (seq - pf_rows) as i32,
            n_head as i32,
            n_head_kv as i32,
            head_dim as i32,
            budget as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_splitk_nvfp4_f32(
            d_pf_q.as_ptr() as *const f32,
            d_pf_g.as_ptr() as *const f32,
            d_k4.as_ptr() as *const u8,
            d_v4.as_ptr() as *const u8,
            d_kscl.as_ptr() as *const u8,
            d_vscl.as_ptr() as *const u8,
            d_pf_iq.as_ptr() as *const f32,
            d_blk4.as_ptr() as *const u8,
            d_pf_out4.as_mut_ptr() as *mut f32,
            d_split.as_mut_ptr(),
            d_shadow_k.as_mut_ptr() as *mut u8,
            d_shadow_v.as_mut_ptr() as *mut u8,
            pf_rows as i32,
            (seq - pf_rows) as i32,
            n_head as i32,
            n_head_kv as i32,
            head_dim as i32,
            budget as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let mut h_pf8 = vec![0.0f32; pf_rows * q_dim];
    let mut h_pf4 = vec![0.0f32; pf_rows * q_dim];
    d_pf_out8
        .copy_to_host_async(
            unsafe {
                std::slice::from_raw_parts_mut(h_pf8.as_mut_ptr() as *mut u8, h_pf8.len() * 4)
            },
            &stream,
        )
        .unwrap();
    d_pf_out4
        .copy_to_host_async(
            unsafe {
                std::slice::from_raw_parts_mut(h_pf4.as_mut_ptr() as *mut u8, h_pf4.len() * 4)
            },
            &stream,
        )
        .unwrap();
    stream.sync().unwrap();
    let mut pf_max = 0.0f32;
    let mut pf_ref_max = 0.0f32;
    for (&a, &b) in h_pf8.iter().zip(h_pf4.iter()) {
        pf_ref_max = pf_ref_max.max(a.abs());
        pf_max = pf_max.max((a - b).abs());
    }
    eprintln!("NVFP4 shadow prefill parity (rows=16): max={pf_max:.5} (refmax {pf_ref_max:.3})");
    assert!(
        pf_max < 0.08 * pf_ref_max.max(1.0),
        "NVFP4 shadow prefill drift too large: {pf_max} vs refmax {pf_ref_max}"
    );
}

#[test]
fn cuda_qwen4_ple_gather_bit_exact_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = ((bits >> 15) & 1) as u32;
        let exp = ((bits >> 10) & 0x1F) as u32;
        let mant = (bits & 0x3FF) as u32;
        let f_bits = if exp == 0 {
            if mant == 0 {
                sign << 31
            } else {
                let mut m = mant;
                let mut e: i32 = -14;
                while (m & 0x400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3FF;
                (sign << 31) | (((e + 127) as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            (sign << 31) | (0xFF << 23) | (mant << 13)
        } else {
            (sign << 31) | ((exp + 112) << 23) | (mant << 13)
        };
        f32::from_bits(f_bits)
    }

    let total_rows = 257u64;
    let n_rows = 64usize;
    let mut seed = 0x5EED_CAFE_u64;
    let mut next_u8 = || -> u8 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u8
    };
    let scales_f16: [u16; 8] = [
        0x3C00, 0x3800, 0xBC00, 0x3400, 0x4000, 0xB800, 0x2E66, 0x3E00,
    ];

    // Q4_0 (72 B/row)
    let mut h_q4 = vec![0u8; total_rows as usize * 72];
    for r in 0..total_rows as usize {
        for b in 0..4 {
            let off = r * 72 + b * 18;
            let sb = scales_f16[(r * 7 + b) % scales_f16.len()].to_le_bytes();
            h_q4[off] = sb[0];
            h_q4[off + 1] = sb[1];
            for j in 0..16 {
                h_q4[off + 2 + j] = next_u8();
            }
        }
    }
    let mut row_ids = Vec::with_capacity(n_rows);
    for i in 0..n_rows {
        if i == n_rows - 1 {
            row_ids.push(total_rows + 5);
        } else {
            row_ids.push(((i * 37 + 13) as u64) % total_rows);
        }
    }
    let mut d_q4 = DeviceBuf::alloc(h_q4.len()).unwrap();
    let mut d_ids = DeviceBuf::alloc(n_rows * 8).unwrap();
    let mut d_out = DeviceBuf::alloc(n_rows * 128 * 4).unwrap();
    d_q4.copy_from_host_async(&h_q4, &stream).unwrap();
    d_ids
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(row_ids.as_ptr() as *const u8, n_rows * 8) },
            &stream,
        )
        .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_ple_gather_f32(
            d_q4.as_ptr() as *const u8,
            d_ids.as_ptr() as *const u64,
            d_out.as_mut_ptr() as *mut f32,
            n_rows as i32,
            total_rows,
            0,
            stream.raw(),
        )
    })
    .unwrap();
    let mut h_out = vec![0.0f32; n_rows * 128];
    d_out
        .copy_to_host_async(
            unsafe {
                std::slice::from_raw_parts_mut(h_out.as_mut_ptr() as *mut u8, h_out.len() * 4)
            },
            &stream,
        )
        .unwrap();
    stream.sync().unwrap();

    for (i, &rid) in row_ids.iter().enumerate() {
        for d in 0..128 {
            let expected = if rid >= total_rows {
                0.0f32
            } else {
                let b = d / 32;
                let lane = d % 32;
                let off = rid as usize * 72 + b * 18;
                let sc = f16_to_f32(u16::from_le_bytes([h_q4[off], h_q4[off + 1]]));
                let byte = h_q4[off + 2 + (lane & 15)];
                let q = if lane < 16 {
                    (byte & 0x0f) as i32 - 8
                } else {
                    (byte >> 4) as i32 - 8
                };
                q as f32 * sc
            };
            assert_eq!(
                h_out[i * 128 + d].to_bits(),
                expected.to_bits(),
                "Q4_0 PLE gather mismatch at row={i} rid={rid} d={d}: got {} vs {}",
                h_out[i * 128 + d],
                expected
            );
        }
    }

    // Q8_0 (136 B/row)
    let mut h_q8 = vec![0u8; total_rows as usize * 136];
    for r in 0..total_rows as usize {
        for b in 0..4 {
            let off = r * 136 + b * 34;
            let sb = scales_f16[(r * 5 + b) % scales_f16.len()].to_le_bytes();
            h_q8[off] = sb[0];
            h_q8[off + 1] = sb[1];
            for j in 0..32 {
                h_q8[off + 2 + j] = next_u8();
            }
        }
    }
    let mut d_q8 = DeviceBuf::alloc(h_q8.len()).unwrap();
    d_q8.copy_from_host_async(&h_q8, &stream).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_ple_gather_f32(
            d_q8.as_ptr() as *const u8,
            d_ids.as_ptr() as *const u64,
            d_out.as_mut_ptr() as *mut f32,
            n_rows as i32,
            total_rows,
            1,
            stream.raw(),
        )
    })
    .unwrap();
    d_out
        .copy_to_host_async(
            unsafe {
                std::slice::from_raw_parts_mut(h_out.as_mut_ptr() as *mut u8, h_out.len() * 4)
            },
            &stream,
        )
        .unwrap();
    stream.sync().unwrap();

    for (i, &rid) in row_ids.iter().enumerate() {
        for d in 0..128 {
            let expected = if rid >= total_rows {
                0.0f32
            } else {
                let b = d / 32;
                let lane = d % 32;
                let off = rid as usize * 136 + b * 34;
                let sc = f16_to_f32(u16::from_le_bytes([h_q8[off], h_q8[off + 1]]));
                let q = h_q8[off + 2 + lane] as i8;
                q as f32 * sc
            };
            assert_eq!(
                h_out[i * 128 + d].to_bits(),
                expected.to_bits(),
                "Q8_0 PLE gather mismatch at row={i} rid={rid} d={d}: got {} vs {}",
                h_out[i * 128 + d],
                expected
            );
        }
    }
    // BF16 (256 B/row = 128 x uint16)
    let mut h_bf16 = vec![0u8; total_rows as usize * 256];
    for r in 0..total_rows as usize {
        for d in 0..128 {
            let val =
                ((r as f32 * 0.13) - (d as f32 * 0.07)) * if (r + d) % 2 == 0 { 1.0 } else { -1.0 };
            let bits = (val.to_bits() >> 16) as u16;
            let b = bits.to_le_bytes();
            let off = r * 256 + d * 2;
            h_bf16[off] = b[0];
            h_bf16[off + 1] = b[1];
        }
    }
    let mut d_bf16 = DeviceBuf::alloc(h_bf16.len()).unwrap();
    d_bf16.copy_from_host_async(&h_bf16, &stream).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_ple_gather_f32(
            d_bf16.as_ptr() as *const u8,
            d_ids.as_ptr() as *const u64,
            d_out.as_mut_ptr() as *mut f32,
            n_rows as i32,
            total_rows,
            2,
            stream.raw(),
        )
    })
    .unwrap();
    d_out
        .copy_to_host_async(
            unsafe {
                std::slice::from_raw_parts_mut(h_out.as_mut_ptr() as *mut u8, h_out.len() * 4)
            },
            &stream,
        )
        .unwrap();
    stream.sync().unwrap();
    for (i, &rid) in row_ids.iter().enumerate() {
        for d in 0..128 {
            let expected = if rid >= total_rows {
                0.0f32
            } else {
                let off = rid as usize * 256 + d * 2;
                let bits = u16::from_le_bytes([h_bf16[off], h_bf16[off + 1]]);
                f32::from_bits((bits as u32) << 16)
            };
            assert_eq!(
                h_out[i * 128 + d].to_bits(),
                expected.to_bits(),
                "BF16 PLE gather mismatch at row={i} rid={rid} d={d}: got {} vs {}",
                h_out[i * 128 + d],
                expected
            );
        }
    }
    eprintln!("PLE gather Q4_0 + Q8_0 + BF16 bit-exact parity PASS (n_rows={n_rows})");
}

#[test]
fn cuda_qwen4_hc_up_q8_mix_preq_parity() {
    let stream = CudaStream::new().unwrap();
    let rows = 137usize; // intentionally non-multiple of 128
    let h_dim = 2048usize;
    let hc_c = 4usize;
    let lowrank = 256usize;
    let hc_dim = h_dim * hc_c;
    let n_blocks = lowrank / 32;

    let mut state = 0x51a7_3319_88f2_1c4du64;
    let mut next_f = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((state >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };

    // Build synthetic Q8_0 SoA weight [hc_dim, lowrank] + fp16 scales [hc_dim, lowrank/32]
    let w_bytes = hc_dim * lowrank + hc_dim * n_blocks * 2;
    let mut h_w = vec![0u8; w_bytes];
    for b in h_w[..hc_dim * lowrank].iter_mut() {
        *b = ((next_f() * 60.0) as i8) as u8;
    }
    let sc_off = hc_dim * lowrank;
    for i in 0..(hc_dim * n_blocks) {
        // small positive fp16 scale ~0.015625 (0x2400) .. ~0.03125 (0x2800)
        let bits: u16 = 0x2200u16 + ((i as u16) & 0x03ff);
        h_w[sc_off + i * 2..sc_off + i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
    }
    let h_z: Vec<f32> = (0..rows * lowrank).map(|_| next_f() * 0.5).collect();
    let h_norm: Vec<f32> = (0..rows * hc_dim).map(|_| next_f() * 0.8).collect();
    let to_bytes =
        |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };

    let mut d_w = DeviceBuf::alloc(w_bytes).unwrap();
    let mut d_z = DeviceBuf::alloc(h_z.len() * 4).unwrap();
    let mut d_zq = DeviceBuf::alloc(rows * n_blocks * 48).unwrap();
    let mut d_hnorm = DeviceBuf::alloc(h_norm.len() * 4).unwrap();
    let mut d_up = DeviceBuf::alloc(rows * hc_dim * 4).unwrap();
    let mut d_mix_ref = DeviceBuf::alloc(rows * h_dim * 4).unwrap();
    let mut d_mix_fused = DeviceBuf::alloc(rows * h_dim * 4).unwrap();

    d_w.copy_from_host_async(&h_w, &stream).unwrap();
    d_z.copy_from_host_async(to_bytes(&h_z), &stream).unwrap();
    d_hnorm
        .copy_from_host_async(to_bytes(&h_norm), &stream)
        .unwrap();

    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            d_z.as_ptr() as *const f32,
            d_zq.as_mut_ptr(),
            rows as i32,
            lowrank as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_q8_0_soa_gemm_preq_f32(
            d_w.as_ptr(),
            d_zq.as_ptr(),
            d_up.as_mut_ptr() as *mut f32,
            rows as i32,
            hc_dim as i32,
            lowrank as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_hc_mix_f32(
            d_hnorm.as_ptr() as *const f32,
            d_up.as_ptr() as *const f32,
            d_mix_ref.as_mut_ptr() as *mut f32,
            rows as i32,
            h_dim as i32,
            hc_c as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_hc_up_q8_mix_preq_f32(
            d_w.as_ptr(),
            d_zq.as_ptr(),
            d_hnorm.as_ptr() as *const f32,
            d_mix_fused.as_mut_ptr() as *mut f32,
            rows as i32,
            h_dim as i32,
            lowrank as i32,
            stream.raw(),
        )
    })
    .unwrap();

    let mut out_ref = vec![0.0f32; rows * h_dim];
    let mut out_fused = vec![0.0f32; rows * h_dim];
    d_mix_ref
        .copy_to_host_async(
            unsafe {
                std::slice::from_raw_parts_mut(out_ref.as_mut_ptr() as *mut u8, out_ref.len() * 4)
            },
            &stream,
        )
        .unwrap();
    d_mix_fused
        .copy_to_host_async(
            unsafe {
                std::slice::from_raw_parts_mut(
                    out_fused.as_mut_ptr() as *mut u8,
                    out_fused.len() * 4,
                )
            },
            &stream,
        )
        .unwrap();
    stream.sync().unwrap();

    let mut max_err = 0.0f32;
    for (&a, &b) in out_ref.iter().zip(out_fused.iter()) {
        max_err = max_err.max((a - b).abs());
    }
    eprintln!("Fused HC up_q8_mix_preq (rows={rows}, h_dim={h_dim}): max_err={max_err:.3e}");
    assert!(
        max_err < 1e-5,
        "hc_up_q8_mix_preq parity failed: max_err={max_err}"
    );
}

#[test]
fn cuda_qwen4_indexer_prep_parallel_bit_exact_parity() {
    let stream = CudaStream::new().unwrap();
    let total_rows = 2072usize;
    let max_ctx = 4096usize;
    let n_rot = 64i32;
    let rope_theta = 10_000_000.0f32;
    let eps = 1e-6f32;

    let mut state = 0x99d1_2f04_7a5e_0031u64;
    let mut next_f = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((state >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let h_iq_in: Vec<f32> = (0..total_rows * 512).map(|_| next_f()).collect();
    let h_ik_in: Vec<f32> = (0..total_rows * 128).map(|_| next_f()).collect();
    let h_iq_norm: Vec<f32> = (0..128).map(|_| 0.8 + next_f() * 0.2).collect();
    let h_ik_norm: Vec<f32> = (0..128).map(|_| 0.8 + next_f() * 0.2).collect();
    let to_bytes =
        |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };

    let mut d_iq_in = DeviceBuf::alloc(h_iq_in.len() * 4).unwrap();
    let mut d_ik_in = DeviceBuf::alloc(h_ik_in.len() * 4).unwrap();
    let mut d_iq_n = DeviceBuf::alloc(128 * 4).unwrap();
    let mut d_ik_n = DeviceBuf::alloc(128 * 4).unwrap();
    let mut d_iq_ser = DeviceBuf::alloc(h_iq_in.len() * 4).unwrap();
    let mut d_iq_par = DeviceBuf::alloc(h_iq_in.len() * 4).unwrap();
    let mut d_raw_ser = DeviceBuf::alloc(32 * 128 * 4).unwrap();
    let mut d_raw_par = DeviceBuf::alloc(32 * 128 * 4).unwrap();
    let mut d_blk_ser = DeviceBuf::alloc((max_ctx / 4) * 128).unwrap();
    let mut d_blk_par = DeviceBuf::alloc((max_ctx / 4) * 128).unwrap();

    d_iq_in
        .copy_from_host_async(to_bytes(&h_iq_in), &stream)
        .unwrap();
    d_ik_in
        .copy_from_host_async(to_bytes(&h_ik_in), &stream)
        .unwrap();
    d_iq_n
        .copy_from_host_async(to_bytes(&h_iq_norm), &stream)
        .unwrap();
    d_ik_n
        .copy_from_host_async(to_bytes(&h_ik_norm), &stream)
        .unwrap();
    d_raw_ser.zero_async(&stream).unwrap();
    d_raw_par.zero_async(&stream).unwrap();
    d_blk_ser.zero_async(&stream).unwrap();
    d_blk_par.zero_async(&stream).unwrap();

    // Reference: 1-row serial calls (hits rows <= 4 serial path)
    for r in 0..total_rows {
        check(unsafe {
            ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                (d_iq_in.as_ptr() as *const f32).add(r * 512),
                (d_ik_in.as_ptr() as *const f32).add(r * 128),
                d_iq_n.as_ptr() as *const f32,
                d_ik_n.as_ptr() as *const f32,
                (d_iq_ser.as_mut_ptr() as *mut f32).add(r * 512),
                d_raw_ser.as_mut_ptr() as *mut f32,
                d_blk_ser.as_mut_ptr() as *mut u8,
                1,
                r as i32,
                max_ctx as i32,
                n_rot,
                rope_theta,
                eps,
                stream.raw(),
            )
        })
        .unwrap();
    }

    // Parallel chunks across unaligned boundaries: 5 + 2048 + 19 = 2072
    for &(pos0, chunk) in &[(0usize, 5usize), (5usize, 2048usize), (2053usize, 19usize)] {
        check(unsafe {
            ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                (d_iq_in.as_ptr() as *const f32).add(pos0 * 512),
                (d_ik_in.as_ptr() as *const f32).add(pos0 * 128),
                d_iq_n.as_ptr() as *const f32,
                d_ik_n.as_ptr() as *const f32,
                (d_iq_par.as_mut_ptr() as *mut f32).add(pos0 * 512),
                d_raw_par.as_mut_ptr() as *mut f32,
                d_blk_par.as_mut_ptr() as *mut u8,
                chunk as i32,
                pos0 as i32,
                max_ctx as i32,
                n_rot,
                rope_theta,
                eps,
                stream.raw(),
            )
        })
        .unwrap();
    }

    let mut iq_s = vec![0.0f32; total_rows * 512];
    let mut iq_p = vec![0.0f32; total_rows * 512];
    let mut raw_s = vec![0.0f32; 32 * 128];
    let mut raw_p = vec![0.0f32; 32 * 128];
    let mut blk_s = vec![0u8; (max_ctx / 4) * 128];
    let mut blk_p = vec![0u8; (max_ctx / 4) * 128];
    d_iq_ser
        .copy_to_host_async(
            unsafe { std::slice::from_raw_parts_mut(iq_s.as_mut_ptr() as *mut u8, iq_s.len() * 4) },
            &stream,
        )
        .unwrap();
    d_iq_par
        .copy_to_host_async(
            unsafe { std::slice::from_raw_parts_mut(iq_p.as_mut_ptr() as *mut u8, iq_p.len() * 4) },
            &stream,
        )
        .unwrap();
    d_raw_ser
        .copy_to_host_async(
            unsafe {
                std::slice::from_raw_parts_mut(raw_s.as_mut_ptr() as *mut u8, raw_s.len() * 4)
            },
            &stream,
        )
        .unwrap();
    d_raw_par
        .copy_to_host_async(
            unsafe {
                std::slice::from_raw_parts_mut(raw_p.as_mut_ptr() as *mut u8, raw_p.len() * 4)
            },
            &stream,
        )
        .unwrap();
    d_blk_ser.copy_to_host_async(&mut blk_s, &stream).unwrap();
    d_blk_par.copy_to_host_async(&mut blk_p, &stream).unwrap();
    stream.sync().unwrap();

    assert_eq!(iq_s, iq_p, "parallel indexer_prep idx_q_out mismatch");
    assert_eq!(raw_s, raw_p, "parallel indexer_prep ring cache mismatch");
    assert_eq!(
        blk_s, blk_p,
        "parallel indexer_prep idx_k_blk_cache mismatch"
    );
    eprintln!("Parallel indexer_prep (chunks 5+2048+19) bit-exact parity PASS");
}

#[test]
fn cuda_qwen4_qsa_nvfp4_prefill_2stage_boundary_parity() {
    let stream = CudaStream::new().unwrap();
    // Straddle budget=2048 AND exceed budget+budget/2=3072 in ONE chunk: pos_start=2000, rows=1536!
    let pos_start = 2000usize;
    let rows = 1536usize;
    let seq_len = pos_start + rows;
    let n_head = 16usize;
    let n_head_kv = 2usize;
    let head_dim = 256usize;
    let budget = 2048i32;

    let mut state = 0x3a1c_90e5_44b2_7711u64;
    let mut next_f = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((state >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    let to_bytes =
        |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };

    let h_k: Vec<f32> = (0..seq_len * n_head_kv * head_dim)
        .map(|_| next_f() * 0.7)
        .collect();
    let h_v: Vec<f32> = (0..seq_len * n_head_kv * head_dim)
        .map(|_| next_f() * 0.7)
        .collect();
    let h_kn = vec![1.0f32; head_dim];
    let h_q: Vec<f32> = (0..rows * n_head * head_dim)
        .map(|_| next_f() * 0.5)
        .collect();
    let h_gate: Vec<f32> = (0..rows * n_head * head_dim)
        .map(|_| next_f() * 0.5)
        .collect();
    let h_iq: Vec<f32> = (0..rows * 4 * 128).map(|_| next_f() * 0.4).collect();
    let h_ik: Vec<u8> = (0..(seq_len / 4) * 128)
        .map(|_| (((next_f().abs() * 40.0) as u8) & 0x3f) | 0x20)
        .collect();

    let mut d_k_in = DeviceBuf::alloc(h_k.len() * 4).unwrap();
    let mut d_v_in = DeviceBuf::alloc(h_v.len() * 4).unwrap();
    let mut d_kn = DeviceBuf::alloc(head_dim * 4).unwrap();
    let mut d_k_fp8 = DeviceBuf::alloc(seq_len * n_head_kv * head_dim).unwrap();
    let mut d_v_fp8 = DeviceBuf::alloc(seq_len * n_head_kv * head_dim).unwrap();
    let mut d_k_nv4 = DeviceBuf::alloc(seq_len * n_head_kv * (head_dim / 2)).unwrap();
    let mut d_v_nv4 = DeviceBuf::alloc(seq_len * n_head_kv * (head_dim / 2)).unwrap();
    let mut d_ks_nv4 = DeviceBuf::alloc(seq_len * n_head_kv * 32).unwrap();
    let mut d_vs_nv4 = DeviceBuf::alloc(seq_len * n_head_kv * 32).unwrap();
    let mut d_q = DeviceBuf::alloc(h_q.len() * 4).unwrap();
    let mut d_gate = DeviceBuf::alloc(h_gate.len() * 4).unwrap();
    let mut d_iq = DeviceBuf::alloc(h_iq.len() * 4).unwrap();
    let mut d_ik = DeviceBuf::alloc(h_ik.len()).unwrap();
    let mut d_out_fp8 = DeviceBuf::alloc(rows * n_head * head_dim * 4).unwrap();
    let mut d_out_nv4 = DeviceBuf::alloc(rows * n_head * head_dim * 4).unwrap();
    let mut d_split = DeviceBuf::alloc(12 * 1024 * 1024).unwrap();

    d_k_in
        .copy_from_host_async(to_bytes(&h_k), &stream)
        .unwrap();
    d_v_in
        .copy_from_host_async(to_bytes(&h_v), &stream)
        .unwrap();
    d_kn.copy_from_host_async(to_bytes(&h_kn), &stream).unwrap();
    d_q.copy_from_host_async(to_bytes(&h_q), &stream).unwrap();
    d_gate
        .copy_from_host_async(to_bytes(&h_gate), &stream)
        .unwrap();
    d_iq.copy_from_host_async(to_bytes(&h_iq), &stream).unwrap();
    d_ik.copy_from_host_async(&h_ik, &stream).unwrap();

    // Commit identical K/V into both FP8 and NVFP4 caches
    check(unsafe {
        ffi::barbatos_qwen4_qsa_kv_commit_f32(
            d_k_in.as_ptr() as *const f32,
            d_v_in.as_ptr() as *const f32,
            d_kn.as_ptr() as *const f32,
            d_k_fp8.as_mut_ptr() as *mut u8,
            d_v_fp8.as_mut_ptr() as *mut u8,
            seq_len as i32,
            0,
            seq_len as i32,
            n_head_kv as i32,
            head_dim as i32,
            64,
            10_000_000.0,
            1e-6,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_qsa_kv_commit_nvfp4_f32(
            d_k_in.as_ptr() as *const f32,
            d_v_in.as_ptr() as *const f32,
            d_kn.as_ptr() as *const f32,
            d_k_nv4.as_mut_ptr() as *mut u8,
            d_v_nv4.as_mut_ptr() as *mut u8,
            d_ks_nv4.as_mut_ptr() as *mut u8,
            d_vs_nv4.as_mut_ptr() as *mut u8,
            seq_len as i32,
            0,
            seq_len as i32,
            n_head_kv as i32,
            head_dim as i32,
            64,
            10_000_000.0,
            1e-6,
            stream.raw(),
        )
    })
    .unwrap();

    // FP8 2-stage reference
    check(unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
            d_q.as_ptr() as *const f32,
            d_gate.as_ptr() as *const f32,
            d_k_fp8.as_ptr() as *const u8,
            d_v_fp8.as_ptr() as *const u8,
            d_iq.as_ptr() as *const f32,
            d_ik.as_ptr() as *const u8,
            d_out_fp8.as_mut_ptr() as *mut f32,
            d_split.as_mut_ptr(),
            rows as i32,
            pos_start as i32,
            n_head as i32,
            n_head_kv as i32,
            head_dim as i32,
            budget,
            stream.raw(),
        )
    })
    .unwrap();

    // Native NVFP4 2-stage prefill with NULL shadow pointers (proves zero shadow dequant!)
    check(unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_splitk_nvfp4_f32(
            d_q.as_ptr() as *const f32,
            d_gate.as_ptr() as *const f32,
            d_k_nv4.as_ptr() as *const u8,
            d_v_nv4.as_ptr() as *const u8,
            d_ks_nv4.as_ptr() as *const u8,
            d_vs_nv4.as_ptr() as *const u8,
            d_iq.as_ptr() as *const f32,
            d_ik.as_ptr() as *const u8,
            d_out_nv4.as_mut_ptr() as *mut f32,
            d_split.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            rows as i32,
            pos_start as i32,
            n_head as i32,
            n_head_kv as i32,
            head_dim as i32,
            budget,
            stream.raw(),
        )
    })
    .unwrap();

    let mut out_fp8 = vec![0.0f32; rows * n_head * head_dim];
    let mut out_nv4 = vec![0.0f32; rows * n_head * head_dim];
    d_out_fp8
        .copy_to_host_async(
            unsafe {
                std::slice::from_raw_parts_mut(out_fp8.as_mut_ptr() as *mut u8, out_fp8.len() * 4)
            },
            &stream,
        )
        .unwrap();
    d_out_nv4
        .copy_to_host_async(
            unsafe {
                std::slice::from_raw_parts_mut(out_nv4.as_mut_ptr() as *mut u8, out_nv4.len() * 4)
            },
            &stream,
        )
        .unwrap();
    stream.sync().unwrap();

    let mut max_err = 0.0f32;
    let mut sum_sq = 0.0f64;
    for (&a, &b) in out_fp8.iter().zip(out_nv4.iter()) {
        assert!(b.is_finite(), "non-finite NVFP4 2-stage output");
        let e = (a - b).abs();
        max_err = max_err.max(e);
        sum_sq += (e as f64) * (e as f64);
    }
    let rms = (sum_sq / out_fp8.len() as f64).sqrt();
    eprintln!(
        "NVFP4 2-stage budget-straddling prefill (pos={pos_start}, rows={rows}, null shadow): max_err={max_err:.5}, rms={rms:.5}"
    );
    assert!(
        rms < 0.01 && max_err < 0.05,
        "NVFP4 2-stage parity failed: max={max_err}, rms={rms}"
    );
}

static QSA_CFG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn fp8_e4m3_to_f32_cpu(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (2.0f32).powi(-6) * (mant / 8.0)
    } else if exp == 15 && (b & 0x07) == 7 {
        f32::NAN
    } else {
        sign * (2.0f32).powi(exp - 7) * (1.0 + mant / 8.0)
    }
}

fn f32_to_f16_bits_nonneg_cpu(x: f32) -> u16 {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    let x = x.min(65504.0);
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x007f_ffff;
    if exp < -14 {
        let shift = (-14 - exp) + 13;
        if shift >= 26 {
            return 0;
        }
        let full = 0x0080_0000u32 | mant;
        let half = 1u32 << (shift - 1);
        let rem = full & ((1u32 << shift) - 1);
        let mut q = full >> shift;
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        q as u16
    } else {
        let h_exp = (exp + 15) as u32;
        let rem = mant & 0x1fff;
        let mut h_mant = mant >> 13;
        if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
            h_mant += 1;
            if h_mant == 0x400 {
                let nh = h_exp + 1;
                return if nh >= 31 { 0x7bff } else { (nh << 10) as u16 };
            }
        }
        ((h_exp << 10) | h_mant) as u16
    }
}

fn cpu_indexer_scores_u16(idx_q_row: &[f32], idx_k_blk: &[u8], n_blocks: usize) -> Vec<u16> {
    let mut scores = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let blk = &idx_k_blk[b * 128..(b + 1) * 128];
        let mut kf = [0.0f32; 128];
        for d in 0..128 {
            kf[d] = fp8_e4m3_to_f32_cpu(blk[d]);
        }
        let mut sc = 0.0f32;
        for ih in 0..4 {
            let qh = &idx_q_row[ih * 128..(ih + 1) * 128];
            let mut dot = 0.0f32;
            for d in 0..128 {
                dot += qh[d] * kf[d];
            }
            if dot > 0.0 {
                sc += dot;
            }
        }
        scores.push(f32_to_f16_bits_nonneg_cpu(sc));
    }
    scores
}

fn verify_exact_fp16_topk(label: &str, sel: &[i32], scores_u16: &[u16], keep_blocks: usize) {
    let n_blocks = scores_u16.len();
    let expected_cnt = n_blocks.min(keep_blocks);
    assert_eq!(
        sel.len(),
        expected_cnt,
        "{label}: expected {expected_cnt} selected blocks, got {}",
        sel.len()
    );
    // Must be strictly ascending & in range [0, n_blocks)
    for w in sel.windows(2) {
        assert!(
            w[0] < w[1],
            "{label}: sel_blocks not strictly ascending: {} >= {}",
            w[0],
            w[1]
        );
    }
    for &b in sel {
        assert!(
            b >= 0 && (b as usize) < n_blocks,
            "{label}: out-of-range block {b} (n_blocks={n_blocks})"
        );
    }
    if n_blocks <= keep_blocks {
        for (i, &b) in sel.iter().enumerate() {
            assert_eq!(b as usize, i, "{label}: identity fast-path mismatch at {i}");
        }
        return;
    }

    // Exact CPU reference: sort (score_u16 DESC, block_id ASC)
    let mut ranked: Vec<(u16, usize)> = scores_u16
        .iter()
        .copied()
        .enumerate()
        .map(|(b, sc)| (sc, b))
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let kth_u16 = ranked[keep_blocks - 1].0;

    // Allow +/- 1 ULP FP16 tolerance ONLY on elements right at the FP32-summation rounding boundary
    // (because quarter-warp FMA summation order vs scalar left-to-right can differ by 1e-6).
    let mut gpu_sorted_scores: Vec<u16> = sel.iter().map(|&b| scores_u16[b as usize]).collect();
    gpu_sorted_scores.sort_unstable_by(|a, b| b.cmp(a));
    let mut exact_above_missed = 0usize;
    let sel_set: std::collections::HashSet<usize> = sel.iter().map(|&b| b as usize).collect();
    for &(sc, b) in ranked.iter().take(keep_blocks) {
        if sc > kth_u16.saturating_add(1) && !sel_set.contains(&b) {
            exact_above_missed += 1;
        }
    }
    assert_eq!(
        exact_above_missed, 0,
        "{label}: missed {exact_above_missed} blocks strictly above kth+1 (kth_u16={kth_u16:#06x})"
    );
    let gpu_min_sel = *gpu_sorted_scores.last().unwrap();
    assert!(
        gpu_min_sel.saturating_add(1) >= kth_u16,
        "{label}: selected block with score {gpu_min_sel:#06x} < kth_u16 {kth_u16:#06x}"
    );
}

#[test]
fn cuda_qwen4_qsa_radix_topk_exact_parity() {
    let _guard = QSA_CFG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    set_qsa_radix_decode(1);
    let stream = CudaStream::new().unwrap();

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QsaBatchSlot {
        k_cache: u64,
        v_cache: u64,
        idx_k_raw_cache: u64,
        idx_k_blk_cache: u64,
        max_ctx: i32,
        pad: i32,
        k_scl: u64,
        v_scl: u64,
    }

    let mut row_stride = 0usize;
    let mut off_sel_blk = 0usize;
    let mut off_sel_cnt = 0usize;
    unsafe {
        ffi::barbatos_qwen4_qsa_scratch_sel_layout(
            &mut row_stride,
            &mut off_sel_blk,
            &mut off_sel_cnt,
        );
    }
    assert_eq!(row_stride, 1536 * 1024);
    assert!(off_sel_blk < row_stride && off_sel_cnt < row_stride);

    let budget = 2048i32;
    let keep_blocks = ((budget / 2) >> 2) as usize; // 256
    let max_ctx = 262_144usize;
    let max_blocks = max_ctx / 4; // 65,536 (8 MiB FP8)

    // Invalid-shape error checks on new entrypoints
    {
        let mut dummy_scratch = DeviceBuf::alloc(row_stride).unwrap();
        let dummy_q = DeviceBuf::alloc(512 * 4).unwrap();
        let dummy_k = DeviceBuf::alloc(128).unwrap();
        let dummy_pos = DeviceBuf::alloc(4).unwrap();
        let dummy_slots = DeviceBuf::alloc(std::mem::size_of::<QsaBatchSlot>()).unwrap();
        unsafe {
            assert_ne!(
                ffi::barbatos_qwen4_qsa_sparse_select_f32(
                    dummy_q.as_ptr() as *const f32,
                    dummy_k.as_ptr() as *const u8,
                    dummy_scratch.as_mut_ptr(),
                    9, // rows > 8
                    4095,
                    std::ptr::null(),
                    budget,
                    stream.raw(),
                ),
                0
            );
            assert_ne!(
                ffi::barbatos_qwen4_qsa_sparse_select_f32(
                    dummy_q.as_ptr() as *const f32,
                    dummy_k.as_ptr() as *const u8,
                    std::ptr::null_mut(),
                    1,
                    4095,
                    std::ptr::null(),
                    budget,
                    stream.raw(),
                ),
                0
            );
            assert_ne!(
                ffi::barbatos_qwen4_qsa_sparse_select_batch_f32(
                    dummy_q.as_ptr() as *const f32,
                    dummy_slots.as_ptr(),
                    dummy_scratch.as_mut_ptr(),
                    dummy_pos.as_ptr() as *const i32,
                    12,
                    5, // 12 % 5 != 0
                    budget,
                    stream.raw(),
                ),
                0
            );
            assert_ne!(
                ffi::barbatos_qwen4_qsa_sparse_select_batch_f32(
                    dummy_q.as_ptr() as *const f32,
                    dummy_slots.as_ptr(),
                    dummy_scratch.as_mut_ptr(),
                    dummy_pos.as_ptr() as *const i32,
                    9,
                    9, // k_steps > 8
                    budget,
                    stream.raw(),
                ),
                0
            );
            assert_ne!(
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_f32(
                    dummy_q.as_ptr() as *const f32,
                    dummy_q.as_ptr() as *const f32,
                    dummy_q.as_ptr() as *const f32,
                    dummy_slots.as_ptr(),
                    dummy_scratch.as_mut_ptr(),
                    dummy_scratch.as_mut_ptr(),
                    dummy_pos.as_ptr() as *const i32,
                    10,
                    3, // 10 % 3 != 0
                    16,
                    2,
                    budget,
                    stream.raw(),
                ),
                0
            );
        }
    }

    // Build 3 distinct 262K FP8 idx_k_blk distributions (3 x 8 MiB = 24 MiB VRAM):
    //   0: needle-in-haystack (sharp needles buried in tiny haystack; kills 64-bin tie-collapse)
    //   1: skewed (heavy-tailed random amplitudes)
    //   2: uniform / massive ties (exercises tie_mode == 2 & tie_mode == 3)
    let mut seed: u64 = 0xD00D_F00D_1234_5678;
    let mut next_u64 = || -> u64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };

    let valid_fp8_pos = |code: u8| -> u8 {
        // Positive finite FP8 E4M3 codes: 0x08..=0x76
        0x08 + (code % 0x60)
    };

    let mut h_k_needle = vec![0x10u8; max_blocks * 128]; // tiny uniform haystack (~2^-5)
                                                         // Inject 16 strong needles scattered across all seq_len checkpoints
    let needle_positions: [usize; 16] = [
        3, 17, 199, 255, 311, 509, 767, 1023, 4091, 7900, 16001, 31999, 45000, 58123, 64000, 65000,
    ];
    for (ni, &b) in needle_positions.iter().enumerate() {
        let code = 0x58u8 + (ni as u8); // high magnitude needles (~20..80)
        for d in 0..128 {
            h_k_needle[b * 128 + d] = code;
        }
    }
    // Also inject 300 medium-magnitude distractors so the 256th boundary sits inside narrow values
    for i in 0..300usize {
        let b = ((next_u64() as usize) % (max_blocks - 512)) + 1;
        if needle_positions.contains(&b) {
            continue;
        }
        let code = 0x24u8 + ((i % 24) as u8);
        for d in 0..128 {
            h_k_needle[b * 128 + d] = code;
        }
    }

    let mut h_k_skewed = vec![0u8; max_blocks * 128];
    for b in 0..max_blocks {
        let r = next_u64();
        let tier = if (r & 0x3ff) == 0 {
            0x50u8
        } else if (r & 0x3f) == 0 {
            0x38u8
        } else {
            0x18u8
        };
        for d in 0..128 {
            let jitter = ((next_u64() >> 56) as u8) & 0x0f;
            h_k_skewed[b * 128 + d] = valid_fp8_pos(tier.wrapping_add(jitter));
        }
    }

    // Uniform / heavy ties: 99.9% identical blocks (0x20) + 12 slightly higher blocks (0x38)
    let mut h_k_uniform = vec![0x20u8; max_blocks * 128];
    for &b in &[
        5usize, 101, 257, 700, 2000, 7777, 12345, 32000, 48000, 61000, 64900, 65200,
    ] {
        for d in 0..128 {
            h_k_uniform[b * 128 + d] = 0x38u8;
        }
    }

    let dists: [(&str, &Vec<u8>); 3] = [
        ("needle", &h_k_needle),
        ("skewed", &h_k_skewed),
        ("uniform_ties", &h_k_uniform),
    ];

    let d_k_dists: Vec<DeviceBuf> = dists
        .iter()
        .map(|(_, h)| {
            let mut buf = DeviceBuf::alloc(h.len()).unwrap();
            buf.copy_from_host_async(h, &stream).unwrap();
            buf
        })
        .collect();

    let max_rows = 24usize; // supports B=8, K=3 and B=4, K=4 and B=1, K=8
    let mut h_idx_q = vec![0.0f32; max_rows * 512];
    for r in 0..max_rows {
        for i in 0..512 {
            // Mostly positive weights with per-row variation so every row in K gets distinct scores
            let u = ((next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            h_idx_q[r * 512 + i] = 0.05 + 0.15 * u + 0.01 * (r as f32);
        }
    }
    let mut d_idx_q = DeviceBuf::alloc(h_idx_q.len() * 4).unwrap();
    d_idx_q
        .copy_from_host_async(f32_as_bytes(&h_idx_q), &stream)
        .unwrap();
    let mut d_split = DeviceBuf::alloc(max_rows * row_stride).unwrap();

    // 1. Single (B=1) for K = 1, 4, 8 across seq_len = 2048, 4096, 32768, 131072, 262144
    let seq_lens = [2048i32, 4096, 32768, 131072, 262144];
    for (di, (dname, h_k)) in dists.iter().enumerate() {
        for &seq_len in &seq_lens {
            for &k_rows in &[1i32, 4, 8] {
                let pos_start = seq_len - k_rows;
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_sparse_select_f32(
                        d_idx_q.as_ptr() as *const f32,
                        d_k_dists[di].as_ptr() as *const u8,
                        d_split.as_mut_ptr(),
                        k_rows,
                        pos_start,
                        std::ptr::null(),
                        budget,
                        stream.raw(),
                    )
                })
                .unwrap();
                stream.sync().unwrap();

                // Verify row 0 and last row (and all rows for K<=4)
                let check_rows: Vec<usize> = if k_rows <= 4 {
                    (0..k_rows as usize).collect()
                } else {
                    vec![0, 3, 7]
                };
                for r in check_rows {
                    let pos = pos_start + r as i32;
                    let sl = pos + 1;
                    if sl <= budget {
                        continue;
                    }
                    let n_blocks = (((sl - (budget / 2)) & !3) >> 2) as usize;
                    let mut raw_row = vec![0u8; off_sel_cnt + 4 - off_sel_blk];
                    // Copy just [off_sel_blk .. off_sel_cnt + 4) from device scratch
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2h_async(
                            raw_row.as_mut_ptr() as *mut std::ffi::c_void,
                            d_split.as_ptr().add(r * row_stride + off_sel_blk),
                            raw_row.len(),
                            stream.raw(),
                        )
                    })
                    .unwrap();
                    stream.sync().unwrap();
                    let sel_cnt = i32::from_le_bytes(
                        raw_row[off_sel_cnt - off_sel_blk..off_sel_cnt - off_sel_blk + 4]
                            .try_into()
                            .unwrap(),
                    ) as usize;
                    let sel_all = bytes_as_i32(&raw_row[0..512 * 4]);
                    let sel = &sel_all[..sel_cnt];
                    let cpu_scores =
                        cpu_indexer_scores_u16(&h_idx_q[r * 512..(r + 1) * 512], h_k, n_blocks);
                    verify_exact_fp16_topk(
                        &format!("single({dname}, sl={sl}, K={k_rows}, r={r})"),
                        sel,
                        &cpu_scores,
                        keep_blocks,
                    );
                }
            }
        }
    }

    // 2. BatchSpec: (B=4, K=4) and (B=8, K=3) mixing all 3 distributions + different seq_lens!
    for &(b_slots, k_steps) in &[(4usize, 4usize), (8usize, 3usize)] {
        let total_rows = b_slots * k_steps;
        let mut slots_h = Vec::with_capacity(total_rows);
        let mut pos_h = Vec::with_capacity(total_rows);
        for s in 0..b_slots {
            let di = s % dists.len();
            let base_sl = seq_lens[s % seq_lens.len()];
            let slot = QsaBatchSlot {
                k_cache: 0,
                v_cache: 0,
                idx_k_raw_cache: 0,
                idx_k_blk_cache: d_k_dists[di].as_ptr() as u64,
                max_ctx: max_ctx as i32,
                pad: 0,
                k_scl: 0,
                v_scl: 0,
            };
            for j in 0..k_steps {
                slots_h.push(slot);
                pos_h.push(base_sl - (k_steps as i32) + (j as i32));
            }
        }
        let mut d_slots =
            DeviceBuf::alloc(total_rows * std::mem::size_of::<QsaBatchSlot>()).unwrap();
        d_slots
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(slots_h.as_ptr() as *const u8, d_slots.bytes())
                },
                &stream,
            )
            .unwrap();
        let mut d_pos = DeviceBuf::alloc(total_rows * 4).unwrap();
        d_pos
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(pos_h.as_ptr() as *const u8, d_pos.bytes()) },
                &stream,
            )
            .unwrap();

        check(unsafe {
            ffi::barbatos_qwen4_qsa_sparse_select_batch_f32(
                d_idx_q.as_ptr() as *const f32,
                d_slots.as_ptr(),
                d_split.as_mut_ptr(),
                d_pos.as_ptr() as *const i32,
                total_rows as i32,
                k_steps as i32,
                budget,
                stream.raw(),
            )
        })
        .unwrap();
        stream.sync().unwrap();

        for r in 0..total_rows {
            let s = r / k_steps;
            let di = s % dists.len();
            let sl = pos_h[r] + 1;
            if sl <= budget {
                continue;
            }
            let n_blocks = (((sl - (budget / 2)) & !3) >> 2) as usize;
            let mut raw_row = vec![0u8; off_sel_cnt + 4 - off_sel_blk];
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2h_async(
                    raw_row.as_mut_ptr() as *mut std::ffi::c_void,
                    d_split.as_ptr().add(r * row_stride + off_sel_blk),
                    raw_row.len(),
                    stream.raw(),
                )
            })
            .unwrap();
            stream.sync().unwrap();
            let sel_cnt = i32::from_le_bytes(
                raw_row[off_sel_cnt - off_sel_blk..off_sel_cnt - off_sel_blk + 4]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let sel_all = bytes_as_i32(&raw_row[0..512 * 4]);
            let sel = &sel_all[..sel_cnt];
            let cpu_scores =
                cpu_indexer_scores_u16(&h_idx_q[r * 512..(r + 1) * 512], dists[di].1, n_blocks);
            verify_exact_fp16_topk(
                &format!(
                    "batch_spec(B={b_slots}, K={k_steps}, s={s}, dist={}, sl={sl}, r={r})",
                    dists[di].0
                ),
                sel,
                &cpu_scores,
                keep_blocks,
            );
        }
    }

    set_qsa_radix_decode(-1);
    eprintln!("PASS: 15-bit FP16-radix exact top-256 parity across needle/skewed/uniform @ 2K..262K for B=1(K=1,4,8) & BatchSpec(B=4x4, B=8x3)!");
}

#[test]
fn cuda_qwen4_qsa_splitk_64_parity_and_graph_replay() {
    let _guard = QSA_CFG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    set_qsa_radix_decode(1);
    let stream = CudaStream::new().unwrap();

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QsaBatchSlot {
        k_cache: u64,
        v_cache: u64,
        idx_k_raw_cache: u64,
        idx_k_blk_cache: u64,
        max_ctx: i32,
        pad: i32,
        k_scl: u64,
        v_scl: u64,
    }

    let n_head = 16usize;
    let n_head_kv = 2usize;
    let head_dim = 256usize;
    let q_dim = n_head * head_dim; // 4096
    let budget = 2048i32;
    let max_ctx = 4200usize;
    let max_rows = 12usize; // B=4, K=3
    let q8_row_bytes = (q_dim / 32) * 48;

    let mut seed: u64 = 0xCAFE_BABE_9876_5432;
    let mut next_f = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((seed >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };

    let q: Vec<f32> = (0..max_rows * q_dim).map(|_| next_f() * 0.4).collect();
    let gate: Vec<f32> = (0..max_rows * q_dim).map(|_| next_f() * 0.5).collect();
    let idx_q: Vec<f32> = (0..max_rows * 512)
        .map(|_| 0.1 + next_f().abs() * 0.3)
        .collect();
    let k_fp8: Vec<u8> = (0..max_ctx * n_head_kv * head_dim)
        .map(|_| (((next_f().abs() * 55.0) as u8) & 0x3f) | 0x20)
        .collect();
    let v_fp8: Vec<u8> = (0..max_ctx * n_head_kv * head_dim)
        .map(|_| (((next_f().abs() * 55.0) as u8) & 0x3f) | 0x20)
        .collect();
    let idx_k_fp8: Vec<u8> = (0..(max_ctx / 4) * 128)
        .map(|_| (((next_f().abs() * 55.0) as u8) & 0x3f) | 0x20)
        .collect();

    let mut d_q = DeviceBuf::alloc(q.len() * 4).unwrap();
    let mut d_gate = DeviceBuf::alloc(gate.len() * 4).unwrap();
    let mut d_iq = DeviceBuf::alloc(idx_q.len() * 4).unwrap();
    let mut d_kc = DeviceBuf::alloc(k_fp8.len()).unwrap();
    let mut d_vc = DeviceBuf::alloc(v_fp8.len()).unwrap();
    let mut d_ik = DeviceBuf::alloc(idx_k_fp8.len()).unwrap();
    let mut d_out_ref = DeviceBuf::alloc(max_rows * q_dim * 4).unwrap();
    let mut d_out_sk = DeviceBuf::alloc(max_rows * q_dim * 4).unwrap();
    let mut d_out_gr = DeviceBuf::alloc(max_rows * q_dim * 4).unwrap();
    let mut d_split = DeviceBuf::alloc(max_rows * 1536 * 1024).unwrap();
    let mut d_pos = DeviceBuf::alloc(max_rows * 4).unwrap();
    let mut d_q8_ref = DeviceBuf::alloc(max_rows * q8_row_bytes).unwrap();
    let mut d_q8_gr = DeviceBuf::alloc(max_rows * q8_row_bytes).unwrap();

    d_q.copy_from_host_async(f32_as_bytes(&q), &stream).unwrap();
    d_gate
        .copy_from_host_async(f32_as_bytes(&gate), &stream)
        .unwrap();
    d_iq.copy_from_host_async(f32_as_bytes(&idx_q), &stream)
        .unwrap();
    d_kc.copy_from_host_async(&k_fp8, &stream).unwrap();
    d_vc.copy_from_host_async(&v_fp8, &stream).unwrap();
    d_ik.copy_from_host_async(&idx_k_fp8, &stream).unwrap();

    // 1. Parity across SPLIT_K = 8, 16, 32, 64, and 0 (auto) for rows=1, 4, 8 at dense & sparse!
    for &rows in &[1i32, 4, 8] {
        for &pos_start in &[713i32, 2046, 4090] {
            // Baseline: SPLIT_K = 8 (radix mode) AND exact dense FP32 reference when dense
            set_qsa_split_k(8);
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                    d_q.as_ptr() as *const f32,
                    d_gate.as_ptr() as *const f32,
                    d_kc.as_ptr() as *const u8,
                    d_vc.as_ptr() as *const u8,
                    d_iq.as_ptr() as *const f32,
                    d_ik.as_ptr() as *const u8,
                    d_out_ref.as_mut_ptr() as *mut f32,
                    d_split.as_mut_ptr(),
                    rows,
                    pos_start,
                    n_head as i32,
                    n_head_kv as i32,
                    head_dim as i32,
                    budget,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut ref_b = vec![0u8; rows as usize * q_dim * 4];
            d_out_ref.copy_to_host_async(&mut ref_b, &stream).unwrap();
            stream.sync().unwrap();
            let o_ref = bytes_as_f32(&ref_b);

            // Also cross-check dense pos=713 against non-splitk exact FP32 kernel!
            if pos_start + rows <= budget {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_f32(
                        d_q.as_ptr() as *const f32,
                        d_gate.as_ptr() as *const f32,
                        d_kc.as_ptr() as *const u8,
                        d_vc.as_ptr() as *const u8,
                        d_iq.as_ptr() as *const f32,
                        d_ik.as_ptr() as *const u8,
                        d_out_sk.as_mut_ptr() as *mut f32,
                        rows,
                        pos_start,
                        n_head as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        budget,
                        stream.raw(),
                    )
                })
                .unwrap();
                let mut exact_b = vec![0u8; rows as usize * q_dim * 4];
                d_out_sk.copy_to_host_async(&mut exact_b, &stream).unwrap();
                stream.sync().unwrap();
                let o_exact = bytes_as_f32(&exact_b);
                let e_exact = o_ref
                    .iter()
                    .zip(o_exact.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    e_exact < 1e-4,
                    "dense exact FP32 mismatch rows={rows} pos={pos_start}: {e_exact}"
                );
            }

            for &sk in &[8i32, 16, 32, 64, 0] {
                set_qsa_split_k(sk);
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                        d_q.as_ptr() as *const f32,
                        d_gate.as_ptr() as *const f32,
                        d_kc.as_ptr() as *const u8,
                        d_vc.as_ptr() as *const u8,
                        d_iq.as_ptr() as *const f32,
                        d_ik.as_ptr() as *const u8,
                        d_out_sk.as_mut_ptr() as *mut f32,
                        d_split.as_mut_ptr(),
                        rows,
                        pos_start,
                        n_head as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        budget,
                        stream.raw(),
                    )
                })
                .unwrap();
                let mut sk_b = vec![0u8; rows as usize * q_dim * 4];
                d_out_sk.copy_to_host_async(&mut sk_b, &stream).unwrap();
                stream.sync().unwrap();
                let o_sk = bytes_as_f32(&sk_b);
                let max_e = o_sk
                    .iter()
                    .zip(o_ref.iter())
                    .map(|(a, b)| {
                        assert!(a.is_finite(), "non-finite output for split_k={sk}");
                        (a - b).abs()
                    })
                    .fold(0.0f32, f32::max);
                assert!(
                    max_e < 1e-4,
                    "SPLIT_K={sk} parity failed (rows={rows}, pos={pos_start}): max_err={max_e}"
                );
            }
        }
    }

    // 2. CUDA Graph capture/replay BIT-EXACTNESS with changing pos_dev (dense -> boundary -> sparse)!
    for &rows in &[1i32, 4] {
        set_qsa_split_k(64);
        let init_pos = 512i32;
        d_pos
            .copy_from_host_async(&init_pos.to_le_bytes(), &stream)
            .unwrap();
        stream.sync().unwrap();

        CudaGraphExec::begin_capture(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_dpos_f32(
                d_q.as_ptr() as *const f32,
                d_gate.as_ptr() as *const f32,
                d_kc.as_ptr() as *const u8,
                d_vc.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_ik.as_ptr() as *const u8,
                d_out_gr.as_mut_ptr() as *mut f32,
                d_split.as_mut_ptr(),
                rows,
                d_pos.as_ptr() as *const i32,
                n_head as i32,
                n_head_kv as i32,
                head_dim as i32,
                budget,
                stream.raw(),
            )
        })
        .unwrap();
        let graph = CudaGraphExec::end_capture(&stream).unwrap();

        // Replay the SINGLE captured graph at 4 different pos_dev values!
        for &test_pos in &[512i32, 2046, 3072, 4090] {
            d_pos
                .copy_from_host_async(&test_pos.to_le_bytes(), &stream)
                .unwrap();
            // Eager run
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_dpos_f32(
                    d_q.as_ptr() as *const f32,
                    d_gate.as_ptr() as *const f32,
                    d_kc.as_ptr() as *const u8,
                    d_vc.as_ptr() as *const u8,
                    d_iq.as_ptr() as *const f32,
                    d_ik.as_ptr() as *const u8,
                    d_out_ref.as_mut_ptr() as *mut f32,
                    d_split.as_mut_ptr(),
                    rows,
                    d_pos.as_ptr() as *const i32,
                    n_head as i32,
                    n_head_kv as i32,
                    head_dim as i32,
                    budget,
                    stream.raw(),
                )
            })
            .unwrap();
            // Graph replay #1
            graph.launch(&stream).unwrap();
            let mut eager_b = vec![0u8; rows as usize * q_dim * 4];
            let mut graph1_b = vec![0u8; rows as usize * q_dim * 4];
            let mut graph2_b = vec![0u8; rows as usize * q_dim * 4];
            d_out_ref.copy_to_host_async(&mut eager_b, &stream).unwrap();
            d_out_gr.copy_to_host_async(&mut graph1_b, &stream).unwrap();
            // Graph replay #2 (checks repeatability)
            graph.launch(&stream).unwrap();
            d_out_gr.copy_to_host_async(&mut graph2_b, &stream).unwrap();
            stream.sync().unwrap();

            assert_eq!(
                eager_b, graph1_b,
                "CUDA Graph replay not bit-exact vs eager (rows={rows}, pos={test_pos})"
            );
            assert_eq!(
                graph1_b, graph2_b,
                "CUDA Graph replay #1 vs #2 not bit-exact (rows={rows}, pos={test_pos})"
            );
        }
    }

    // 3. BatchSpec (B=4, K=3 -> 12 rows) with batch-adaptive auto SPLIT_K + CUDA Graph replay!
    {
        set_qsa_split_k(0); // auto: 12 rows -> SPLIT_K=16
        let b_slots = 4usize;
        let k_steps = 3usize;
        let total_rows = b_slots * k_steps;
        let slot = QsaBatchSlot {
            k_cache: d_kc.as_ptr() as u64,
            v_cache: d_vc.as_ptr() as u64,
            idx_k_raw_cache: 0,
            idx_k_blk_cache: d_ik.as_ptr() as u64,
            max_ctx: max_ctx as i32,
            pad: 0,
            k_scl: 0,
            v_scl: 0,
        };
        let slots_h = vec![slot; total_rows];
        let mut d_slots =
            DeviceBuf::alloc(total_rows * std::mem::size_of::<QsaBatchSlot>()).unwrap();
        d_slots
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(slots_h.as_ptr() as *const u8, d_slots.bytes())
                },
                &stream,
            )
            .unwrap();

        let pos_init: Vec<i32> = vec![
            500, 501, 502, 2046, 2047, 2048, 3000, 3001, 3002, 4090, 4091, 4092,
        ];
        d_pos
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(pos_init.as_ptr() as *const u8, total_rows * 4)
                },
                &stream,
            )
            .unwrap();
        stream.sync().unwrap();

        CudaGraphExec::begin_capture(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_f32(
                d_q.as_ptr() as *const f32,
                d_gate.as_ptr() as *const f32,
                d_iq.as_ptr() as *const f32,
                d_slots.as_ptr(),
                d_q8_gr.as_mut_ptr(),
                d_split.as_mut_ptr(),
                d_pos.as_ptr() as *const i32,
                total_rows as i32,
                k_steps as i32,
                n_head as i32,
                n_head_kv as i32,
                budget,
                stream.raw(),
            )
        })
        .unwrap();
        let graph = CudaGraphExec::end_capture(&stream).unwrap();

        for pos_vec in [
            vec![
                500i32, 501, 502, 2046, 2047, 2048, 3000, 3001, 3002, 4090, 4091, 4092,
            ],
            vec![
                3500i32, 3501, 3502, 100, 101, 102, 4100, 4101, 4102, 2047, 2048, 2049,
            ],
        ] {
            d_pos
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(pos_vec.as_ptr() as *const u8, total_rows * 4)
                    },
                    &stream,
                )
                .unwrap();
            // Compare batch_multi (K-row shared Stage-0 + Stage-1) vs batch (k_steps=1):
            //   1) numerical parity (different SPLIT_K / shared-KV reduction order -> <=1 Q8_1 LSB, scale err < 1e-4)
            //   2) graph replay vs eager batch_multi -> MUST be byte-for-byte BIT-EXACT!
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
                    d_q.as_ptr() as *const f32,
                    d_gate.as_ptr() as *const f32,
                    d_iq.as_ptr() as *const f32,
                    d_slots.as_ptr(),
                    d_q8_ref.as_mut_ptr(),
                    d_split.as_mut_ptr(),
                    d_pos.as_ptr() as *const i32,
                    total_rows as i32,
                    n_head as i32,
                    n_head_kv as i32,
                    budget,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut b_ref = vec![0u8; total_rows * q8_row_bytes];
            d_q8_ref.copy_to_host_async(&mut b_ref, &stream).unwrap();

            // Eager batch_multi (reuse d_q8_ref after D2H completes on stream)
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_f32(
                    d_q.as_ptr() as *const f32,
                    d_gate.as_ptr() as *const f32,
                    d_iq.as_ptr() as *const f32,
                    d_slots.as_ptr(),
                    d_q8_ref.as_mut_ptr(),
                    d_split.as_mut_ptr(),
                    d_pos.as_ptr() as *const i32,
                    total_rows as i32,
                    k_steps as i32,
                    n_head as i32,
                    n_head_kv as i32,
                    budget,
                    stream.raw(),
                )
            })
            .unwrap();
            graph.launch(&stream).unwrap();
            let mut b_eager = vec![0u8; total_rows * q8_row_bytes];
            let mut b_gr = vec![0u8; total_rows * q8_row_bytes];
            d_q8_ref.copy_to_host_async(&mut b_eager, &stream).unwrap();
            d_q8_gr.copy_to_host_async(&mut b_gr, &stream).unwrap();
            stream.sync().unwrap();
            for (bi, (ea, gr)) in b_eager
                .as_chunks::<48>()
                .0
                .iter()
                .zip(b_gr.as_chunks::<48>().0.iter())
                .enumerate()
            {
                assert_eq!(
                    &ea[..36],
                    &gr[..36],
                    "BatchSpec K-row shared graph replay != eager batch_multi at blk={bi}!"
                );
            }
            let mut max_scale_err = 0.0f32;
            let mut max_q_diff = 0i32;
            for (rf, gr) in b_ref
                .as_chunks::<48>()
                .0
                .iter()
                .zip(b_gr.as_chunks::<48>().0.iter())
            {
                let dr = f32::from_le_bytes(rf[32..36].try_into().unwrap());
                let dg = f32::from_le_bytes(gr[32..36].try_into().unwrap());
                max_scale_err = max_scale_err.max((dr - dg).abs());
                for j in 0..32 {
                    max_q_diff = max_q_diff.max((rf[j] as i8 as i32 - gr[j] as i8 as i32).abs());
                }
            }
            assert!(
                max_scale_err < 1e-4 && max_q_diff <= 1,
                "BatchSpec K-row shared graph replay != k_steps=1 reference (max_scale_err={max_scale_err}, max_q_diff={max_q_diff})!"
            );
        }
    }

    set_qsa_split_k(0);
    set_qsa_radix_decode(-1);
    eprintln!("PASS: SPLIT_K={{8,16,32,64,auto}} parity (<1e-4) + bit-exact CUDA Graph replay across changing pos_dev!");
}

#[test]
fn cuda_qwen4_qsa_radix_indexer_microbench() {
    let _guard = QSA_CFG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QsaBatchSlot {
        k_cache: u64,
        v_cache: u64,
        idx_k_raw_cache: u64,
        idx_k_blk_cache: u64,
        max_ctx: i32,
        pad: i32,
        k_scl: u64,
        v_scl: u64,
    }

    let budget = 2048i32;
    let max_ctx = 262_144usize;
    let max_blocks = max_ctx / 4; // 65,536 blocks = 8 MiB per slot
    let b_slots = 8usize;
    let k_batch = 3usize;
    let total_batch_rows = b_slots * k_batch; // 24 rows

    // 8 distinct 8 MiB idx_k_blk buffers (64 MiB) + 24 * 1.5 MiB scratch (36 MiB) = ~100 MiB VRAM!
    let mut h_k = vec![0x18u8; max_blocks * 128];
    for i in 0..16usize {
        let b = (i + 1) * 3900;
        for d in 0..128 {
            h_k[b * 128 + d] = 0x58u8;
        }
    }
    let d_k_slots: Vec<DeviceBuf> = (0..b_slots)
        .map(|_| {
            let mut buf = DeviceBuf::alloc(h_k.len()).unwrap();
            buf.copy_from_host_async(&h_k, &stream).unwrap();
            buf
        })
        .collect();

    let h_iq = vec![0.125f32; total_batch_rows * 512];
    let mut d_iq = DeviceBuf::alloc(h_iq.len() * 4).unwrap();
    d_iq.copy_from_host_async(f32_as_bytes(&h_iq), &stream)
        .unwrap();
    let mut d_split = DeviceBuf::alloc(total_batch_rows * 1536 * 1024).unwrap();
    let mut d_pos = DeviceBuf::alloc(total_batch_rows * 4).unwrap();

    let mut slots_h = Vec::with_capacity(total_batch_rows);
    for d_k_slot in d_k_slots.iter().take(b_slots) {
        let sl = QsaBatchSlot {
            k_cache: 0,
            v_cache: 0,
            idx_k_raw_cache: 0,
            idx_k_blk_cache: d_k_slot.as_ptr() as u64,
            max_ctx: max_ctx as i32,
            pad: 0,
            k_scl: 0,
            v_scl: 0,
        };
        for _ in 0..k_batch {
            slots_h.push(sl);
        }
    }
    let mut d_slots =
        DeviceBuf::alloc(total_batch_rows * std::mem::size_of::<QsaBatchSlot>()).unwrap();
    d_slots
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(slots_h.as_ptr() as *const u8, d_slots.bytes()) },
            &stream,
        )
        .unwrap();

    let ev0 = CudaEvent::new().unwrap();
    let ev1 = CudaEvent::new().unwrap();
    let warmup = 5usize;
    let iters = 30usize;

    for &ctx in &[131_072i32, 262_144i32] {
        // Case A: B=1, K=8 (single verify)
        let mut us_single = [0.0f32; 2];
        for (mi, &mode) in [0i32, 1i32].iter().enumerate() {
            set_qsa_radix_decode(mode);
            for _ in 0..warmup {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_sparse_select_f32(
                        d_iq.as_ptr() as *const f32,
                        d_k_slots[0].as_ptr() as *const u8,
                        d_split.as_mut_ptr(),
                        8,
                        ctx - 8,
                        std::ptr::null(),
                        budget,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            ev0.record(&stream).unwrap();
            for _ in 0..iters {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_sparse_select_f32(
                        d_iq.as_ptr() as *const f32,
                        d_k_slots[0].as_ptr() as *const u8,
                        d_split.as_mut_ptr(),
                        8,
                        ctx - 8,
                        std::ptr::null(),
                        budget,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            ev1.record(&stream).unwrap();
            stream.sync().unwrap();
            us_single[mi] = ev0.elapsed_ms(&ev1).unwrap() * 1000.0 / iters as f32;
        }
        eprintln!(
            "QSA_RADIX_BENCH ctx={ctx:6} B=1,K=8 : legacy={:7.1} us/L ({:5.2} ms/10L) -> radix={:7.1} us/L ({:5.2} ms/10L) | {:.2}x faster",
            us_single[0],
            us_single[0] * 0.01,
            us_single[1],
            us_single[1] * 0.01,
            us_single[0] / us_single[1].max(1e-3),
        );

        // Case B: B=8, K=3 (BatchSpec)
        let mut pos_h = Vec::with_capacity(total_batch_rows);
        for _ in 0..b_slots {
            for j in 0..k_batch {
                pos_h.push(ctx - (k_batch as i32) + (j as i32));
            }
        }
        d_pos
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(pos_h.as_ptr() as *const u8, d_pos.bytes()) },
                &stream,
            )
            .unwrap();
        let mut us_batch = [0.0f32; 2];
        for (mi, &mode) in [0i32, 1i32].iter().enumerate() {
            set_qsa_radix_decode(mode);
            for _ in 0..warmup {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_sparse_select_batch_f32(
                        d_iq.as_ptr() as *const f32,
                        d_slots.as_ptr(),
                        d_split.as_mut_ptr(),
                        d_pos.as_ptr() as *const i32,
                        total_batch_rows as i32,
                        k_batch as i32,
                        budget,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            ev0.record(&stream).unwrap();
            for _ in 0..iters {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_sparse_select_batch_f32(
                        d_iq.as_ptr() as *const f32,
                        d_slots.as_ptr(),
                        d_split.as_mut_ptr(),
                        d_pos.as_ptr() as *const i32,
                        total_batch_rows as i32,
                        k_batch as i32,
                        budget,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            ev1.record(&stream).unwrap();
            stream.sync().unwrap();
            us_batch[mi] = ev0.elapsed_ms(&ev1).unwrap() * 1000.0 / iters as f32;
        }
        eprintln!(
            "QSA_RADIX_BENCH ctx={ctx:6} B=8,K=3 : legacy={:7.1} us/L ({:5.2} ms/10L) -> radix={:7.1} us/L ({:5.2} ms/10L) | {:.2}x faster",
            us_batch[0],
            us_batch[0] * 0.01,
            us_batch[1],
            us_batch[1] * 0.01,
            us_batch[0] / us_batch[1].max(1e-3),
        );
    }

    set_qsa_radix_decode(-1);
}

#[test]
fn qwen4_qsa_batch_spec_shared_kv_parity_graph_and_bench() {
    let _cfg_lock = QSA_CFG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    struct QsaResetGuard;
    impl Drop for QsaResetGuard {
        fn drop(&mut self) {
            unsafe {
                ffi::barbatos_set_qsa_batch_shared_kv(-1);
                ffi::barbatos_set_qsa_radix_decode(-1);
            }
            set_qsa_split_k(0);
        }
    }
    let _guard = QsaResetGuard;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QsaBatchSlot {
        k_cache: u64,
        v_cache: u64,
        idx_k_raw_cache: u64,
        idx_k_blk_cache: u64,
        max_ctx: i32,
        pad: i32,
        k_scl: u64,
        v_scl: u64,
    }

    const N_HEAD: usize = 16;
    const N_HEAD_KV: usize = 2;
    const HEAD_DIM: usize = 256;
    const Q_DIM: usize = N_HEAD * HEAD_DIM; // 4096
    const IQ_DIM: usize = 4 * 128; // 512
    const BUDGET: i32 = 2048;
    const Q8_ROW_BYTES: usize = (Q_DIM / 32) * 48; // 6144
    const ROW_SCRATCH: usize = 1536 * 1024; // 1.5 MiB

    // 1. Invalid-shape / null-pointer checks on batch_multi NVFP4 & FP8.
    {
        let d_dummy = DeviceBuf::alloc(256).unwrap();
        let mut d_dummy_mut = DeviceBuf::alloc(256).unwrap();
        for &(b_len, k_steps) in &[(12i32, 0i32), (12, 9), (68, 4), (10, 3)] {
            let e = unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_nvfp4_f32(
                    d_dummy.as_ptr() as *const f32,
                    d_dummy.as_ptr() as *const f32,
                    d_dummy.as_ptr() as *const f32,
                    d_dummy.as_ptr(),
                    d_dummy_mut.as_mut_ptr(),
                    d_dummy_mut.as_mut_ptr(),
                    d_dummy.as_ptr() as *const i32,
                    b_len,
                    k_steps,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    BUDGET,
                    stream.raw(),
                )
            };
            assert_ne!(
                e, 0,
                "must reject invalid (b_len={b_len}, k_steps={k_steps})"
            );
        }
        let e_null = unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_nvfp4_f32(
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                std::ptr::null(),
                d_dummy_mut.as_mut_ptr(),
                d_dummy_mut.as_mut_ptr(),
                d_dummy.as_ptr() as *const i32,
                8,
                4,
                N_HEAD as i32,
                N_HEAD_KV as i32,
                BUDGET,
                stream.raw(),
            )
        };
        assert_ne!(e_null, 0, "must reject null slots_dev");
    }

    // 2. Numerical parity (NVFP4 & FP8, radix=1 & radix=0, K in {2,3,4,6}, dense + boundary + sparse)
    //    plus CUDA Graph capture & replay bit-exactness (~62 MiB total VRAM).
    {
        const MAX_CTX: usize = 8192;
        const MAX_ROWS: usize = 32; // up to B=8, K=4 or B=4, K=6

        // Populate FP8 KV [MAX_CTX, 2, 256] (4 MiB x 2 = 8 MiB) & NVFP4 KV [MAX_CTX, 2, 128] + scales [MAX_CTX, 2, 32] (5 MiB)
        let fp8_bytes = MAX_CTX * N_HEAD_KV * HEAD_DIM;
        let nv4_data_bytes = MAX_CTX * N_HEAD_KV * (HEAD_DIM / 2);
        let nv4_scl_bytes = MAX_CTX * N_HEAD_KV * (HEAD_DIM / 16) * 2;
        let ik_bytes = (MAX_CTX / 4) * 128;

        // Valid FP8 e4m3 bytes (avoid 0x7f/0xff NaN, keep modest magnitude in ~[-1, 1] -> codes 0x18..0x3c)
        let kc_fp8_h: Vec<u8> = (0..fp8_bytes)
            .map(|i| {
                let sign = if (i * 13 + 7) % 2 == 0 { 0u8 } else { 0x80u8 };
                sign | (0x20u8 + ((i * 17 + 3) % 24) as u8)
            })
            .collect();
        let vc_fp8_h: Vec<u8> = (0..fp8_bytes)
            .map(|i| {
                let sign = if (i * 19 + 5) % 2 == 0 { 0u8 } else { 0x80u8 };
                sign | (0x20u8 + ((i * 23 + 11) % 24) as u8)
            })
            .collect();
        let kc_nv4_h: Vec<u8> = (0..nv4_data_bytes)
            .map(|i| (((i * 37 + 11) & 0xf) | (((i * 29 + 5) & 0xf) << 4)) as u8)
            .collect();
        let vc_nv4_h: Vec<u8> = (0..nv4_data_bytes)
            .map(|i| (((i * 41 + 3) & 0xf) | (((i * 19 + 7) & 0xf) << 4)) as u8)
            .collect();
        // Packed [min_fp8, scale_fp8]: min in [-0.5, 0], scale in [0.03, 0.08] (e4m3 0x1c..0x24)
        let mut ks_nv4_h = vec![0u8; nv4_scl_bytes];
        let mut vs_nv4_h = vec![0u8; nv4_scl_bytes];
        for i in 0..(nv4_scl_bytes / 2) {
            ks_nv4_h[i * 2] = 0x80u8 | (0x24u8 + (i % 8) as u8);
            ks_nv4_h[i * 2 + 1] = 0x1cu8 + (i % 8) as u8;
            vs_nv4_h[i * 2] = 0x80u8 | (0x24u8 + ((i * 3) % 8) as u8);
            vs_nv4_h[i * 2 + 1] = 0x1cu8 + ((i * 5) % 8) as u8;
        }
        let ik_h: Vec<u8> = (0..ik_bytes)
            .map(|i| {
                let sign = if (i * 11 + 3) % 2 == 0 { 0u8 } else { 0x80u8 };
                sign | (0x24u8 + ((i * 31 + 13) % 20) as u8)
            })
            .collect();

        // Distinct per-row Q, gate, and idx_q so sparse block selections differ across verify rows!
        let q_h: Vec<f32> = (0..MAX_ROWS * Q_DIM)
            .map(|i| (((i * 29 + 7) % 199) as f32 - 99.0) * 0.015)
            .collect();
        let gate_h: Vec<f32> = (0..MAX_ROWS * Q_DIM)
            .map(|i| (((i * 17 + 5) % 101) as f32 - 50.0) * 0.04)
            .collect();
        let iq_h: Vec<f32> = (0..MAX_ROWS * IQ_DIM)
            .map(|i| {
                let r = i / IQ_DIM;
                let d = i % IQ_DIM;
                let base = (((d * 43 + 19) % 151) as f32 - 75.0) * 0.02;
                let delta = (((r * 67 + d * 13 + 3) % 73) as f32 - 36.0) * 0.012;
                base + delta
            })
            .collect();

        let mut d_kc_fp8 = DeviceBuf::alloc(fp8_bytes).unwrap();
        let mut d_vc_fp8 = DeviceBuf::alloc(fp8_bytes).unwrap();
        let mut d_kc_nv4 = DeviceBuf::alloc(nv4_data_bytes).unwrap();
        let mut d_vc_nv4 = DeviceBuf::alloc(nv4_data_bytes).unwrap();
        let mut d_ks_nv4 = DeviceBuf::alloc(nv4_scl_bytes).unwrap();
        let mut d_vs_nv4 = DeviceBuf::alloc(nv4_scl_bytes).unwrap();
        let mut d_ik = DeviceBuf::alloc(ik_bytes).unwrap();
        let mut d_q = DeviceBuf::alloc(q_h.len() * 4).unwrap();
        let mut d_gate = DeviceBuf::alloc(gate_h.len() * 4).unwrap();
        let mut d_iq = DeviceBuf::alloc(iq_h.len() * 4).unwrap();
        let mut d_split = DeviceBuf::alloc(MAX_ROWS * ROW_SCRATCH).unwrap(); // 48 MiB
        let mut d_q8_leg = DeviceBuf::alloc(MAX_ROWS * Q8_ROW_BYTES).unwrap();
        let mut d_q8_shr = DeviceBuf::alloc(MAX_ROWS * Q8_ROW_BYTES).unwrap();
        let mut d_q8_gr = DeviceBuf::alloc(MAX_ROWS * Q8_ROW_BYTES).unwrap();
        let mut d_pos = DeviceBuf::alloc(MAX_ROWS * 4).unwrap();
        let mut d_slots = DeviceBuf::alloc(MAX_ROWS * std::mem::size_of::<QsaBatchSlot>()).unwrap();

        d_kc_fp8.copy_from_host_async(&kc_fp8_h, &stream).unwrap();
        d_vc_fp8.copy_from_host_async(&vc_fp8_h, &stream).unwrap();
        d_kc_nv4.copy_from_host_async(&kc_nv4_h, &stream).unwrap();
        d_vc_nv4.copy_from_host_async(&vc_nv4_h, &stream).unwrap();
        d_ks_nv4.copy_from_host_async(&ks_nv4_h, &stream).unwrap();
        d_vs_nv4.copy_from_host_async(&vs_nv4_h, &stream).unwrap();
        d_ik.copy_from_host_async(&ik_h, &stream).unwrap();
        d_q.copy_from_host_async(f32_as_bytes(&q_h), &stream)
            .unwrap();
        d_gate
            .copy_from_host_async(f32_as_bytes(&gate_h), &stream)
            .unwrap();
        d_iq.copy_from_host_async(f32_as_bytes(&iq_h), &stream)
            .unwrap();

        let cases: &[(usize, usize, &[i32])] = &[
            // (B, K, base pos per slot covering dense + boundary + sparse)
            (4, 2, &[400, 2047, 4096, 8180]),
            (4, 3, &[512, 2046, 3500, 8100]),
            (4, 4, &[300, 2046, 4200, 8150]),
            (8, 4, &[250, 1900, 2046, 2500, 3800, 5200, 6700, 8180]),
            (4, 6, &[350, 2045, 4500, 8160]), // exercises groups_per_slot = 2!
        ];

        for &nvfp4 in &[true, false] {
            let slot = QsaBatchSlot {
                k_cache: if nvfp4 {
                    d_kc_nv4.as_ptr() as u64
                } else {
                    d_kc_fp8.as_ptr() as u64
                },
                v_cache: if nvfp4 {
                    d_vc_nv4.as_ptr() as u64
                } else {
                    d_vc_fp8.as_ptr() as u64
                },
                idx_k_raw_cache: 0,
                idx_k_blk_cache: d_ik.as_ptr() as u64,
                max_ctx: MAX_CTX as i32,
                pad: 0,
                k_scl: if nvfp4 { d_ks_nv4.as_ptr() as u64 } else { 0 },
                v_scl: if nvfp4 { d_vs_nv4.as_ptr() as u64 } else { 0 },
            };
            let slots_h = vec![slot; MAX_ROWS];
            d_slots
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(
                            slots_h.as_ptr() as *const u8,
                            MAX_ROWS * std::mem::size_of::<QsaBatchSlot>(),
                        )
                    },
                    &stream,
                )
                .unwrap();

            for &radix_mode in &[1i32, 0i32] {
                if !nvfp4 && radix_mode == 0 {
                    continue; // radix=0 already covered by nvfp4
                }
                unsafe { ffi::barbatos_set_qsa_radix_decode(radix_mode) };
                for &(b_slots, k_steps, base_pos) in cases {
                    let total_rows = b_slots * k_steps;
                    let mut pos_h = Vec::with_capacity(total_rows);
                    for &p0 in base_pos {
                        for r in 0..k_steps {
                            pos_h.push(p0 + r as i32);
                        }
                    }
                    d_pos
                        .copy_from_host_async(
                            unsafe {
                                std::slice::from_raw_parts(
                                    pos_h.as_ptr() as *const u8,
                                    total_rows * 4,
                                )
                            },
                            &stream,
                        )
                        .unwrap();

                    let mut run_one = |dst_q8: *mut std::ffi::c_void, st: *mut std::ffi::c_void| {
                        if nvfp4 {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_nvfp4_f32(
                                    d_q.as_ptr() as *const f32,
                                    d_gate.as_ptr() as *const f32,
                                    d_iq.as_ptr() as *const f32,
                                    d_slots.as_ptr(),
                                    dst_q8,
                                    d_split.as_mut_ptr(),
                                    d_pos.as_ptr() as *const i32,
                                    total_rows as i32,
                                    k_steps as i32,
                                    N_HEAD as i32,
                                    N_HEAD_KV as i32,
                                    BUDGET,
                                    st,
                                )
                            })
                            .unwrap();
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_f32(
                                    d_q.as_ptr() as *const f32,
                                    d_gate.as_ptr() as *const f32,
                                    d_iq.as_ptr() as *const f32,
                                    d_slots.as_ptr(),
                                    dst_q8,
                                    d_split.as_mut_ptr(),
                                    d_pos.as_ptr() as *const i32,
                                    total_rows as i32,
                                    k_steps as i32,
                                    N_HEAD as i32,
                                    N_HEAD_KV as i32,
                                    BUDGET,
                                    st,
                                )
                            })
                            .unwrap();
                        }
                    };

                    // Legacy independent B*K Stage-1
                    unsafe { ffi::barbatos_set_qsa_batch_shared_kv(0) };
                    run_one(d_q8_leg.as_mut_ptr(), stream.raw());

                    // New Shared-KV BatchSpec Stage-1
                    unsafe { ffi::barbatos_set_qsa_batch_shared_kv(1) };
                    run_one(d_q8_shr.as_mut_ptr(), stream.raw());

                    let mut h_leg = vec![0u8; total_rows * Q8_ROW_BYTES];
                    let mut h_shr = vec![0u8; total_rows * Q8_ROW_BYTES];
                    d_q8_leg.copy_to_host_async(&mut h_leg, &stream).unwrap();
                    d_q8_shr.copy_to_host_async(&mut h_shr, &stream).unwrap();
                    stream.sync().unwrap();

                    let mut max_err = 0.0f32;
                    let mut max_scale_err = 0.0f32;
                    let mut max_q_diff = 0i32;
                    let mut q_diff_count = 0usize;
                    let mut sum_sq = 0.0f64;
                    let mut n_elems = 0usize;
                    for (bl, bs) in h_leg
                        .as_chunks::<48>()
                        .0
                        .iter()
                        .zip(h_shr.as_chunks::<48>().0.iter())
                    {
                        let dl = f32::from_le_bytes(bl[32..36].try_into().unwrap());
                        let ds = f32::from_le_bytes(bs[32..36].try_into().unwrap());
                        assert!(dl.is_finite() && ds.is_finite(), "non-finite Q8_1 scale!");
                        max_scale_err = max_scale_err.max((dl - ds).abs());
                        for j in 0..32 {
                            let ql = bl[j] as i8 as i32;
                            let qs = bs[j] as i8 as i32;
                            let qd = (ql - qs).abs();
                            if qd > 0 {
                                q_diff_count += 1;
                                max_q_diff = max_q_diff.max(qd);
                            }
                            let vl = (ql as f32) * dl;
                            let vs = (qs as f32) * ds;
                            let e = (vl - vs).abs();
                            max_err = max_err.max(e);
                            sum_sq += (e as f64) * (e as f64);
                            n_elems += 1;
                        }
                    }
                    let rmse = (sum_sq / (n_elems as f64)).sqrt() as f32;
                    assert!(
                        max_scale_err < 1e-4 && max_q_diff <= 1 && rmse < 1e-3,
                        "BatchSpec Shared-KV parity failed (nvfp4={nvfp4} radix={radix_mode} B={b_slots} K={k_steps}): max_abs={max_err} max_scale_err={max_scale_err} max_q_diff={max_q_diff} q_diffs={q_diff_count}/{n_elems} rmse={rmse}"
                    );
                    eprintln!(
                        "PARITY BatchSpec Shared-KV QSA (nvfp4={nvfp4}, radix={radix_mode}, B={b_slots}, K={k_steps}): max_scale_err={max_scale_err:.7} max_q_diff={max_q_diff} ({q_diff_count}/{n_elems}) rmse={rmse:.7} max_abs={max_err:.7} PASS!"
                    );
                }
            }
        }

        // 3. CUDA Graph capture + replay bit-exactness with dynamically mutating pos_dev (dense -> boundary -> sparse)!
        unsafe {
            ffi::barbatos_set_qsa_radix_decode(1);
            ffi::barbatos_set_qsa_batch_shared_kv(1);
        }
        let b_gr = 4usize;
        let k_gr = 4usize;
        let tr_gr = b_gr * k_gr;
        let nv4_slot = QsaBatchSlot {
            k_cache: d_kc_nv4.as_ptr() as u64,
            v_cache: d_vc_nv4.as_ptr() as u64,
            idx_k_raw_cache: 0,
            idx_k_blk_cache: d_ik.as_ptr() as u64,
            max_ctx: MAX_CTX as i32,
            pad: 0,
            k_scl: d_ks_nv4.as_ptr() as u64,
            v_scl: d_vs_nv4.as_ptr() as u64,
        };
        let slots_h = vec![nv4_slot; tr_gr];
        d_slots
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(
                        slots_h.as_ptr() as *const u8,
                        tr_gr * std::mem::size_of::<QsaBatchSlot>(),
                    )
                },
                &stream,
            )
            .unwrap();
        let pos_sets: &[&[i32]] = &[
            &[
                400, 401, 402, 403, 900, 901, 902, 903, 1500, 1501, 1502, 1503, 2000, 2001, 2002,
                2003,
            ],
            &[
                2046, 2047, 2048, 2049, 4000, 4001, 4002, 4003, 6000, 6001, 6002, 6003, 8180, 8181,
                8182, 8183,
            ],
        ];
        d_pos
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(pos_sets[0].as_ptr() as *const u8, tr_gr * 4) },
                &stream,
            )
            .unwrap();
        stream.sync().unwrap();

        CudaGraphExec::begin_capture(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_nvfp4_f32(
                d_q.as_ptr() as *const f32,
                d_gate.as_ptr() as *const f32,
                d_iq.as_ptr() as *const f32,
                d_slots.as_ptr(),
                d_q8_gr.as_mut_ptr(),
                d_split.as_mut_ptr(),
                d_pos.as_ptr() as *const i32,
                tr_gr as i32,
                k_gr as i32,
                N_HEAD as i32,
                N_HEAD_KV as i32,
                BUDGET,
                stream.raw(),
            )
        })
        .unwrap();
        let graph = CudaGraphExec::end_capture(&stream).unwrap();

        for (pi, &pset) in pos_sets.iter().enumerate() {
            d_pos
                .copy_from_host_async(
                    unsafe { std::slice::from_raw_parts(pset.as_ptr() as *const u8, tr_gr * 4) },
                    &stream,
                )
                .unwrap();
            // Eager
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_nvfp4_f32(
                    d_q.as_ptr() as *const f32,
                    d_gate.as_ptr() as *const f32,
                    d_iq.as_ptr() as *const f32,
                    d_slots.as_ptr(),
                    d_q8_shr.as_mut_ptr(),
                    d_split.as_mut_ptr(),
                    d_pos.as_ptr() as *const i32,
                    tr_gr as i32,
                    k_gr as i32,
                    N_HEAD as i32,
                    N_HEAD_KV as i32,
                    BUDGET,
                    stream.raw(),
                )
            })
            .unwrap();
            graph.launch(&stream).unwrap();
            let mut h_e = vec![0u8; tr_gr * Q8_ROW_BYTES];
            let mut h_g = vec![0u8; tr_gr * Q8_ROW_BYTES];
            d_q8_shr.copy_to_host_async(&mut h_e, &stream).unwrap();
            d_q8_gr.copy_to_host_async(&mut h_g, &stream).unwrap();
            stream.sync().unwrap();
            for (bi, (a, b)) in h_e
                .as_chunks::<48>()
                .0
                .iter()
                .zip(h_g.as_chunks::<48>().0.iter())
                .enumerate()
            {
                assert_eq!(
                    &a[..36],
                    &b[..36],
                    "CUDA Graph replay mismatch pset={pi} blk={bi}"
                );
            }
        }
        eprintln!("PARITY BatchSpec Shared-KV QSA NVFP4 CUDA Graph replay (dense->sparse): BIT-EXACT PASS!");
    } // drop parity buffers before microbenchmark so peak VRAM stays strictly < 110 MiB!

    // 4. Blackwell SM 12.0 NVFP4 Microbenchmark (ctx=32K & 131K, B=2..16, K=2..4; peak VRAM < 109 MiB!)
    unsafe { ffi::barbatos_set_qsa_radix_decode(1) };
    set_qsa_split_k(0);
    let ev0 = CudaEvent::new().unwrap();
    let ev1 = CudaEvent::new().unwrap();

    eprintln!("--- Blackwell NVFP4 BatchSpec Shared-KV QSA Microbenchmark (per layer, us) ---");
    // Pass A: ctx = 32768 (21 MiB KV) + up to 32 rows (48 MiB scratch) => ~71 MiB; plus B=16,K=4 at ctx=16384 (~107 MiB)
    // Pass B: ctx = 131072 (84 MiB KV) + up to 16 rows (24 MiB scratch) => ~109 MiB
    #[allow(clippy::type_complexity)]
    let bench_configs: &[(usize, usize, &[(usize, usize)])] = &[
        (16_384, 64, &[(16, 4), (16, 3), (16, 2)]),
        (
            32_768,
            32,
            &[
                (2, 4),
                (4, 2),
                (4, 3),
                (4, 4),
                (8, 2),
                (8, 3),
                (8, 4),
                (16, 2),
            ],
        ),
        (131_072, 16, &[(2, 4), (4, 2), (4, 3), (4, 4), (8, 2)]),
    ];

    for &(ctx, max_rows, shapes) in bench_configs {
        let nv4_data_bytes = ctx * N_HEAD_KV * (HEAD_DIM / 2);
        let nv4_scl_bytes = ctx * N_HEAD_KV * (HEAD_DIM / 16) * 2;
        let ik_bytes = (ctx / 4) * 128;

        let mut d_kc = DeviceBuf::alloc(nv4_data_bytes).unwrap();
        let mut d_vc = DeviceBuf::alloc(nv4_data_bytes).unwrap();
        let mut d_ks = DeviceBuf::alloc(nv4_scl_bytes).unwrap();
        let mut d_vs = DeviceBuf::alloc(nv4_scl_bytes).unwrap();
        let mut d_ik = DeviceBuf::alloc(ik_bytes).unwrap();
        let mut d_q = DeviceBuf::alloc(max_rows * Q_DIM * 4).unwrap();
        let mut d_gate = DeviceBuf::alloc(max_rows * Q_DIM * 4).unwrap();
        let mut d_iq = DeviceBuf::alloc(max_rows * IQ_DIM * 4).unwrap();
        let mut d_split = DeviceBuf::alloc(max_rows * ROW_SCRATCH).unwrap();
        let mut d_q8 = DeviceBuf::alloc(max_rows * Q8_ROW_BYTES).unwrap();
        let mut d_pos = DeviceBuf::alloc(max_rows * 4).unwrap();
        let mut d_slots = DeviceBuf::alloc(max_rows * std::mem::size_of::<QsaBatchSlot>()).unwrap();

        d_kc.zero_async(&stream).unwrap();
        d_vc.zero_async(&stream).unwrap();
        d_ks.zero_async(&stream).unwrap();
        d_vs.zero_async(&stream).unwrap();
        // Seed non-trivial idx_k_blk so sparse selection has realistic spread
        let ik_tile: Vec<u8> = (0..4096)
            .map(|i| {
                let sign = if (i * 11 + 3) % 2 == 0 { 0u8 } else { 0x80u8 };
                sign | (0x24u8 + ((i * 29 + 7) % 20) as u8)
            })
            .collect();
        let mut ik_full = vec![0u8; ik_bytes];
        for chunk in ik_full.chunks_mut(4096) {
            chunk.copy_from_slice(&ik_tile[..chunk.len()]);
        }
        d_ik.copy_from_host_async(&ik_full, &stream).unwrap();
        let q_h: Vec<f32> = (0..max_rows * Q_DIM)
            .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.02)
            .collect();
        // Realistic speculative-verify idx_q: adjacent verify rows in the same slot share ~80-90%
        // of top sparse blocks (small per-row delta around per-slot base vector).
        let iq_h: Vec<f32> = (0..max_rows * IQ_DIM)
            .map(|i| {
                let r = i / IQ_DIM;
                let d = i % IQ_DIM;
                let slot_g = r / 4;
                let base = (((slot_g * 53 + d * 31 + 13) % 101) as f32 - 50.0) * 0.02;
                let delta = (((r * 17 + d * 7 + 3) % 31) as f32 - 15.0) * 0.0025;
                base + delta
            })
            .collect();
        d_q.copy_from_host_async(f32_as_bytes(&q_h), &stream)
            .unwrap();
        d_gate
            .copy_from_host_async(f32_as_bytes(&q_h), &stream)
            .unwrap();
        d_iq.copy_from_host_async(f32_as_bytes(&iq_h), &stream)
            .unwrap();

        let slot = QsaBatchSlot {
            k_cache: d_kc.as_ptr() as u64,
            v_cache: d_vc.as_ptr() as u64,
            idx_k_raw_cache: 0,
            idx_k_blk_cache: d_ik.as_ptr() as u64,
            max_ctx: ctx as i32,
            pad: 0,
            k_scl: d_ks.as_ptr() as u64,
            v_scl: d_vs.as_ptr() as u64,
        };
        let slots_h = vec![slot; max_rows];
        d_slots
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(
                        slots_h.as_ptr() as *const u8,
                        max_rows * std::mem::size_of::<QsaBatchSlot>(),
                    )
                },
                &stream,
            )
            .unwrap();

        for &(b_slots, k_steps) in shapes {
            let total_rows = b_slots * k_steps;
            let mut pos_h = Vec::with_capacity(total_rows);
            for _ in 0..b_slots {
                for r in 0..k_steps {
                    pos_h.push((ctx - k_steps + r) as i32);
                }
            }
            d_pos
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(pos_h.as_ptr() as *const u8, total_rows * 4)
                    },
                    &stream,
                )
                .unwrap();

            const WARMUP: usize = 15;
            const ITERS: usize = 80;
            let mut full_us = [0.0f32; 2];
            for (mi, &mode) in [0i32, 1i32].iter().enumerate() {
                unsafe { ffi::barbatos_set_qsa_batch_shared_kv(mode) };
                stream.sync().unwrap();
                CudaGraphExec::begin_capture(&stream).unwrap();
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_nvfp4_f32(
                        d_q.as_ptr() as *const f32,
                        d_gate.as_ptr() as *const f32,
                        d_iq.as_ptr() as *const f32,
                        d_slots.as_ptr(),
                        d_q8.as_mut_ptr(),
                        d_split.as_mut_ptr(),
                        d_pos.as_ptr() as *const i32,
                        total_rows as i32,
                        k_steps as i32,
                        N_HEAD as i32,
                        N_HEAD_KV as i32,
                        BUDGET,
                        stream.raw(),
                    )
                })
                .unwrap();
                let g = CudaGraphExec::end_capture(&stream).unwrap();
                for _ in 0..WARMUP {
                    g.launch(&stream).unwrap();
                }
                stream.sync().unwrap();
                let mut best = f32::INFINITY;
                for _ in 0..3 {
                    ev0.record(&stream).unwrap();
                    for _ in 0..ITERS {
                        g.launch(&stream).unwrap();
                    }
                    ev1.record(&stream).unwrap();
                    stream.sync().unwrap();
                    let us = ev0.elapsed_ms(&ev1).unwrap() * 1000.0 / ITERS as f32;
                    if us < best {
                        best = us;
                    }
                }
                full_us[mi] = best;
            }
            // Also measure Stage-0 alone so we can report exact Stage-1 speedup!
            stream.sync().unwrap();
            CudaGraphExec::begin_capture(&stream).unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_qsa_sparse_select_batch_f32(
                    d_iq.as_ptr() as *const f32,
                    d_slots.as_ptr(),
                    d_split.as_mut_ptr(),
                    d_pos.as_ptr() as *const i32,
                    total_rows as i32,
                    k_steps as i32,
                    BUDGET,
                    stream.raw(),
                )
            })
            .unwrap();
            let g0 = CudaGraphExec::end_capture(&stream).unwrap();
            for _ in 0..WARMUP {
                g0.launch(&stream).unwrap();
            }
            stream.sync().unwrap();
            let mut st0_us = f32::INFINITY;
            for _ in 0..3 {
                ev0.record(&stream).unwrap();
                for _ in 0..ITERS {
                    g0.launch(&stream).unwrap();
                }
                ev1.record(&stream).unwrap();
                stream.sync().unwrap();
                let us = ev0.elapsed_ms(&ev1).unwrap() * 1000.0 / ITERS as f32;
                if us < st0_us {
                    st0_us = us;
                }
            }
            let st1_leg = (full_us[0] - st0_us).max(0.1);
            let st1_shr = (full_us[1] - st0_us).max(0.1);
            eprintln!(
                "  ctx={ctx:6} B={b_slots:2} K={k_steps}: total {:6.1}us -> {:6.1}us ({:.2}x) | stage1 {:6.1}us -> {:6.1}us ({:.2}x) [stage0={:5.1}us]",
                full_us[0],
                full_us[1],
                full_us[0] / full_us[1].max(1e-3),
                st1_leg,
                st1_shr,
                st1_leg / st1_shr,
                st0_us,
            );
        }
    }
}
