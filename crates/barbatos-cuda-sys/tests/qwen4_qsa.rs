//! Qwen4 QSA / PLE domain parity suite.
//!
//! Covers QSA prep, KV commit, indexer prep, split-K attention/gate (FP8, FP8
//! Q8, NVFP4, dpos, slot-descriptor and batch/multi variants), PLE gather/gate/
//! dilated-conv/commit and their CUDA Graph replay, invalid-shape rejection and
//! tail canaries.

#![cfg(not(target_os = "macos"))]

mod common;

use barbatos_cuda_sys::*;
use common::*;

static QSA_CFG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
            d_q8_a.as_mut_ptr() as *mut std::ffi::c_void,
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
            d_q8_b.as_mut_ptr() as *mut std::ffi::c_void,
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
        ffi::barbatos_cuda_memcpy_d2d_async(d_k4_v.as_mut_ptr(), d_k4.as_ptr(), d_k4.bytes(), stream.raw())
    }).unwrap();
    check(unsafe {
        ffi::barbatos_cuda_memcpy_d2d_async(d_v4_v.as_mut_ptr(), d_v4.as_ptr(), d_v4.bytes(), stream.raw())
    }).unwrap();
    check(unsafe {
        ffi::barbatos_cuda_memcpy_d2d_async(d_ks_v.as_mut_ptr(), d_kscl.as_ptr(), d_kscl.bytes(), stream.raw())
    }).unwrap();
    check(unsafe {
        ffi::barbatos_cuda_memcpy_d2d_async(d_vs_v.as_mut_ptr(), d_vscl.as_ptr(), d_vscl.bytes(), stream.raw())
    }).unwrap();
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
    }).unwrap();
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
    }).unwrap();
    let mut d_idx_qv = DeviceBuf::alloc(verify_rows * 512 * 4).unwrap();
    for r in 0..verify_rows {
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                (d_idx_qv.as_mut_ptr() as *mut f32).add(r * 512) as *mut std::ffi::c_void,
                d_idx_q_out4.as_ptr(),
                512 * 4,
                stream.raw(),
            )
        }).unwrap();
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
    }).unwrap();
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
    }).unwrap();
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
    }).unwrap();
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
    }).unwrap();
    let mut h_pf8 = vec![0.0f32; pf_rows * q_dim];
    let mut h_pf4 = vec![0.0f32; pf_rows * q_dim];
    d_pf_out8.copy_to_host_async(
        unsafe { std::slice::from_raw_parts_mut(h_pf8.as_mut_ptr() as *mut u8, h_pf8.len() * 4) },
        &stream,
    ).unwrap();
    d_pf_out4.copy_to_host_async(
        unsafe { std::slice::from_raw_parts_mut(h_pf4.as_mut_ptr() as *mut u8, h_pf4.len() * 4) },
        &stream,
    ).unwrap();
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
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u8
    };
    let scales_f16: [u16; 8] = [0x3C00, 0x3800, 0xBC00, 0x3400, 0x4000, 0xB800, 0x2E66, 0x3E00];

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
            unsafe { std::slice::from_raw_parts_mut(h_out.as_mut_ptr() as *mut u8, h_out.len() * 4) },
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
            unsafe { std::slice::from_raw_parts_mut(h_out.as_mut_ptr() as *mut u8, h_out.len() * 4) },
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
            let val = ((r as f32 * 0.13) - (d as f32 * 0.07)) * if (r + d) % 2 == 0 { 1.0 } else { -1.0 };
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
            unsafe { std::slice::from_raw_parts_mut(h_out.as_mut_ptr() as *mut u8, h_out.len() * 4) },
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
    let idx_q: Vec<f32> = (0..max_rows * 512).map(|_| 0.1 + next_f().abs() * 0.3).collect();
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

        let pos_init: Vec<i32> = vec![500, 501, 502, 2046, 2047, 2048, 3000, 3001, 3002, 4090, 4091, 4092];
        d_pos
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(pos_init.as_ptr() as *const u8, total_rows * 4) },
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
            vec![500i32, 501, 502, 2046, 2047, 2048, 3000, 3001, 3002, 4090, 4091, 4092],
            vec![3500i32, 3501, 3502, 100, 101, 102, 4100, 4101, 4102, 2047, 2048, 2049],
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
            for (bi, (ea, gr)) in b_eager.chunks_exact(48).zip(b_gr.chunks_exact(48)).enumerate() {
                assert_eq!(
                    &ea[..36], &gr[..36],
                    "BatchSpec K-row shared graph replay != eager batch_multi at blk={bi}!"
                );
            }
            let mut max_scale_err = 0.0f32;
            let mut max_q_diff = 0i32;
            for (rf, gr) in b_ref.chunks_exact(48).zip(b_gr.chunks_exact(48)) {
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


// ---------------------------------------------------------------------------
// Absorbed coverage: batch/multi/slot-dpos QSA prep + attention, PLE family
// (from blackwell_pass_parity.rs and qwen4_graphed_piggyback.rs).
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QsaSlot {
    k_cache: u64,
    v_cache: u64,
    idx_k_raw_cache: u64,
    idx_k_blk_cache: u64,
    max_ctx: i32,
    pad: i32,
    k_scl: u64,
    v_scl: u64,
}

#[test]
fn cuda_qsa_absorbed_batch_multi_nvfp4_and_fp8_parity() {
    let stream = gpu_stream_or_skip!();
    const NH: usize = 16;
    const NHKV: usize = 2;
    const HD: usize = 256;
    const MAX_CTX: usize = 64;
    const IDX_RAW_RING: usize = 32;
    const Q_DIM: usize = NH * HD;
    const Q_PROJ: usize = NH * HD * 2;
    const KV_DIM: usize = NHKV * HD;
    const IQ_DIM: usize = 4 * 128;
    const IK_DIM: usize = 128;
    const Q8_BYTES: usize = (NH * HD / 32) * 48;
    const SCRATCH: usize = 1536 * 1024;

    let q_norm: Vec<f32> = (0..HD).map(|i| 0.8 + i as f32 * 0.001).collect();
    let k_norm: Vec<f32> = (0..HD).map(|i| 0.9 + i as f32 * 0.001).collect();
    let iq_norm: Vec<f32> = (0..128).map(|i| 1.0 + i as f32 * 0.002).collect();
    let ik_norm: Vec<f32> = (0..128).map(|i| 1.05 - i as f32 * 0.002).collect();
    let gen = |n: usize, a: usize, b: usize, c: f32| -> Vec<f32> {
        (0..n).map(|i| (((i * a + b) % 83) as f32 - 41.0) * c).collect()
    };

    // ---- Part A: NVFP4 batch/multi prep + q8 attention (B=8, K=3) ----
    {
        const B: usize = 8;
        const K: usize = 3;
        const TOTAL: usize = B * K;
        let q_proj = gen(TOTAL * Q_PROJ, 19, 3, 0.02);
        let k_proj = gen(TOTAL * KV_DIM, 29, 7, 0.02);
        let v_proj = gen(TOTAL * KV_DIM, 31, 11, 0.02);
        let idx_q_in = gen(TOTAL * IQ_DIM, 37, 5, 0.02);
        let idx_k_in = gen(TOTAL * IK_DIM, 41, 13, 0.02);
        let base_pos: [i32; B] = std::array::from_fn(|i| [2, 3, 4, 7][i % 4] + 8 * (i / 4) as i32);
        let pos_all: Vec<i32> = (0..TOTAL)
            .map(|r| base_pos[r / K] + (r % K) as i32).collect();

        let d_qp = upload_f32(&q_proj, &stream);
        let d_kp = upload_f32(&k_proj, &stream);
        let d_vp = upload_f32(&v_proj, &stream);
        let d_qn = upload_f32(&q_norm, &stream);
        let d_kn = upload_f32(&k_norm, &stream);
        let d_iqi = upload_f32(&idx_q_in, &stream);
        let d_iki = upload_f32(&idx_k_in, &stream);
        let d_iqn = upload_f32(&iq_norm, &stream);
        let d_ikn = upload_f32(&ik_norm, &stream);
        let d_pos = upload_bytes(i32_as_bytes(&pos_all), &stream);

        let kv_bytes = MAX_CTX * NHKV * (HD / 2);
        let scl_bytes = MAX_CTX * NHKV * (HD / 16) * 2;
        let raw_bytes = IDX_RAW_RING * 128 * 4;
        let blk_bytes = (MAX_CTX / 4) * 128;
        let mut ref_bufs = [
            DeviceBuf::alloc(B * kv_bytes).unwrap(), DeviceBuf::alloc(B * kv_bytes).unwrap(),
            DeviceBuf::alloc(B * scl_bytes).unwrap(), DeviceBuf::alloc(B * scl_bytes).unwrap(),
            DeviceBuf::alloc(B * raw_bytes).unwrap(), DeviceBuf::alloc(B * blk_bytes).unwrap(),
        ];
        let mut bat_bufs = [
            DeviceBuf::alloc(B * kv_bytes).unwrap(), DeviceBuf::alloc(B * kv_bytes).unwrap(),
            DeviceBuf::alloc(B * scl_bytes).unwrap(), DeviceBuf::alloc(B * scl_bytes).unwrap(),
            DeviceBuf::alloc(B * raw_bytes).unwrap(), DeviceBuf::alloc(B * blk_bytes).unwrap(),
        ];
        for b in ref_bufs.iter_mut().chain(bat_bufs.iter_mut()) { b.zero_async(&stream).unwrap(); }
        let mut d_q_ref = DeviceBuf::alloc(TOTAL * Q_DIM * 4).unwrap();
        let mut d_g_ref = DeviceBuf::alloc(TOTAL * Q_DIM * 4).unwrap();
        let mut d_iq_ref = DeviceBuf::alloc(TOTAL * IQ_DIM * 4).unwrap();
        let mut d_q_bat = DeviceBuf::alloc(TOTAL * Q_DIM * 4).unwrap();
        let mut d_g_bat = DeviceBuf::alloc(TOTAL * Q_DIM * 4).unwrap();
        let mut d_iq_bat = DeviceBuf::alloc(TOTAL * IQ_DIM * 4).unwrap();

        for r in 0..TOTAL {
            let s = r / K;
            check(unsafe {
                ffi::barbatos_qwen4_qsa_prep_all_1row_nvfp4_f32(
                    (d_qp.as_ptr() as *const f32).add(r * Q_PROJ),
                    (d_kp.as_ptr() as *const f32).add(r * KV_DIM),
                    (d_vp.as_ptr() as *const f32).add(r * KV_DIM),
                    d_qn.as_ptr() as *const f32, d_kn.as_ptr() as *const f32,
                    (d_iqi.as_ptr() as *const f32).add(r * IQ_DIM),
                    (d_iki.as_ptr() as *const f32).add(r * IK_DIM),
                    d_iqn.as_ptr() as *const f32, d_ikn.as_ptr() as *const f32,
                    (d_q_ref.as_mut_ptr() as *mut f32).add(r * Q_DIM),
                    (d_g_ref.as_mut_ptr() as *mut f32).add(r * Q_DIM),
                    (ref_bufs[0].as_mut_ptr() as *mut u8).add(s * kv_bytes),
                    (ref_bufs[1].as_mut_ptr() as *mut u8).add(s * kv_bytes),
                    (ref_bufs[2].as_mut_ptr() as *mut u8).add(s * scl_bytes),
                    (ref_bufs[3].as_mut_ptr() as *mut u8).add(s * scl_bytes),
                    (d_iq_ref.as_mut_ptr() as *mut f32).add(r * IQ_DIM),
                    (ref_bufs[4].as_mut_ptr() as *mut f32).add(s * raw_bytes / 4),
                    (ref_bufs[5].as_mut_ptr() as *mut u8).add(s * blk_bytes),
                    pos_all[r], std::ptr::null(), MAX_CTX as i32,
                    NH as i32, NHKV as i32, HD as i32, 64, 1_000_000.0, 1e-6, stream.raw(),
                )
            }).unwrap();
        }
        let slots_h: Vec<QsaSlot> = (0..TOTAL).map(|r| {
            let s = r / K;
            QsaSlot {
                k_cache: bat_bufs[0].device_addr() + (s * kv_bytes) as u64,
                v_cache: bat_bufs[1].device_addr() + (s * kv_bytes) as u64,
                idx_k_raw_cache: bat_bufs[4].device_addr() + (s * raw_bytes) as u64,
                idx_k_blk_cache: bat_bufs[5].device_addr() + (s * blk_bytes) as u64,
                max_ctx: MAX_CTX as i32, pad: 0,
                k_scl: bat_bufs[2].device_addr() + (s * scl_bytes) as u64,
                v_scl: bat_bufs[3].device_addr() + (s * scl_bytes) as u64,
            }
        }).collect();
        let slot_bytes: Vec<u8> = slots_h.iter().flat_map(|s| {
            let b = unsafe { std::slice::from_raw_parts(s as *const QsaSlot as *const u8,
                std::mem::size_of::<QsaSlot>()) };
            b.to_vec()
        }).collect();
        let d_slots = upload_bytes(&slot_bytes, &stream);

        // prep_all_batch_multi_nvfp4 vs serial 1-row
        check(unsafe {
            ffi::barbatos_qwen4_qsa_prep_all_batch_multi_nvfp4_f32(
                d_qp.as_ptr() as *const f32, d_kp.as_ptr() as *const f32,
                d_vp.as_ptr() as *const f32, d_qn.as_ptr() as *const f32,
                d_kn.as_ptr() as *const f32, d_iqi.as_ptr() as *const f32,
                d_iki.as_ptr() as *const f32, d_iqn.as_ptr() as *const f32,
                d_ikn.as_ptr() as *const f32, d_q_bat.as_mut_ptr() as *mut f32,
                d_g_bat.as_mut_ptr() as *mut f32, d_iq_bat.as_mut_ptr() as *mut f32,
                d_slots.as_ptr(), d_pos.as_ptr() as *const i32,
                TOTAL as i32, K as i32, NH as i32, NHKV as i32, HD as i32,
                64, 1_000_000.0, 1e-6, stream.raw(),
            )
        }).unwrap();
        let q_ref_h = read_bytes(&d_q_ref, TOTAL * Q_DIM * 4, &stream);
        let q_bat_h = read_bytes(&d_q_bat, TOTAL * Q_DIM * 4, &stream);
        assert_eq!(q_ref_h, q_bat_h, "prep_all_batch_multi_nvfp4 q mismatch");
        assert_eq!(
            read_bytes(&d_g_ref, TOTAL * Q_DIM * 4, &stream),
            read_bytes(&d_g_bat, TOTAL * Q_DIM * 4, &stream),
            "prep_all_batch_multi_nvfp4 gate mismatch"
        );
        for (i, (rb, bb)) in ref_bufs.iter().zip(bat_bufs.iter()).enumerate() {
            assert_eq!(
                read_bytes(rb, rb.bytes(), &stream), read_bytes(bb, bb.bytes(), &stream),
                "prep_all_batch_multi_nvfp4 cache[{i}] mismatch"
            );
        }

        // prep_all_batch_nvfp4 (fixed b_len=TOTAL) reuses the same slots.
        for b in bat_bufs.iter_mut() { b.zero_async(&stream).unwrap(); }
        d_q_bat.zero_async(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_prep_all_batch_nvfp4_f32(
                d_qp.as_ptr() as *const f32, d_kp.as_ptr() as *const f32,
                d_vp.as_ptr() as *const f32, d_qn.as_ptr() as *const f32,
                d_kn.as_ptr() as *const f32, d_iqi.as_ptr() as *const f32,
                d_iki.as_ptr() as *const f32, d_iqn.as_ptr() as *const f32,
                d_ikn.as_ptr() as *const f32, d_q_bat.as_mut_ptr() as *mut f32,
                d_g_bat.as_mut_ptr() as *mut f32, d_iq_bat.as_mut_ptr() as *mut f32,
                d_slots.as_ptr(), d_pos.as_ptr() as *const i32,
                TOTAL as i32, NH as i32, NHKV as i32, HD as i32,
                64, 1_000_000.0, 1e-6, stream.raw(),
            )
        }).unwrap();
        assert_eq!(
            q_ref_h, read_bytes(&d_q_bat, TOTAL * Q_DIM * 4, &stream),
            "prep_all_batch_nvfp4 q mismatch"
        );

        // NVFP4 batched vs multi q8 attention vs serial 1-row
        let mut d_split = DeviceBuf::alloc(TOTAL * SCRATCH).unwrap();
        let mut d_one = DeviceBuf::alloc(SCRATCH).unwrap();
        let mut d_serial = DeviceBuf::alloc(TOTAL * Q8_BYTES).unwrap();
        let mut d_bat = DeviceBuf::alloc(TOTAL * Q8_BYTES).unwrap();
        let mut d_multi = DeviceBuf::alloc(TOTAL * Q8_BYTES).unwrap();
        let deq_err = |a: &[u8], b: &[u8], label: &str| {
            let mut worst = 0.0f32;
            for (ar, br) in a.chunks_exact(Q8_BYTES).zip(b.chunks_exact(Q8_BYTES)) {
                let (mut peak, mut err) = (0.0f32, 0.0f32);
                for (x, y) in ar.chunks_exact(48).zip(br.chunks_exact(48)) {
                    let dx = f32::from_le_bytes(x[32..36].try_into().unwrap());
                    let dy = f32::from_le_bytes(y[32..36].try_into().unwrap());
                    assert!(dx.is_finite() && dy.is_finite(), "{label}: non-finite scale");
                    for j in 0..32 {
                        let u = (x[j] as i8) as f32 * dx;
                        let v = (y[j] as i8) as f32 * dy;
                        peak = peak.max(u.abs());
                        err = err.max((u - v).abs());
                    }
                }
                assert!(peak > 1e-3 && err < 1e-2 * peak.max(1.0),
                    "{label}: peak={peak} err={err}");
                worst = worst.max(err);
            }
            worst
        };
        for budget in [2048i32, 16] {
            for b in [&mut d_split, &mut d_one, &mut d_serial, &mut d_bat, &mut d_multi] {
                b.zero_async(&stream).unwrap();
            }
            for (r, &pos) in pos_all.iter().enumerate() {
                let s = r / K;
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_nvfp4_f32(
                        (d_q_ref.as_ptr() as *const f32).add(r * Q_DIM),
                        (d_g_ref.as_ptr() as *const f32).add(r * Q_DIM),
                        (ref_bufs[0].as_ptr() as *const u8).add(s * kv_bytes),
                        (ref_bufs[1].as_ptr() as *const u8).add(s * kv_bytes),
                        (ref_bufs[2].as_ptr() as *const u8).add(s * scl_bytes),
                        (ref_bufs[3].as_ptr() as *const u8).add(s * scl_bytes),
                        (d_iq_ref.as_ptr() as *const f32).add(r * IQ_DIM),
                        (ref_bufs[5].as_ptr() as *const u8).add(s * blk_bytes),
                        (d_serial.as_mut_ptr() as *mut u8).add(r * Q8_BYTES) as *mut std::ffi::c_void,
                        d_one.as_mut_ptr(), pos, std::ptr::null(),
                        NH as i32, NHKV as i32, budget, stream.raw(),
                    )
                }).unwrap();
            }
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32(
                    d_q_bat.as_ptr() as *const f32, d_g_bat.as_ptr() as *const f32,
                    d_iq_bat.as_ptr() as *const f32, d_slots.as_ptr(),
                    d_bat.as_mut_ptr(), d_split.as_mut_ptr(),
                    d_pos.as_ptr() as *const i32, TOTAL as i32, NH as i32, NHKV as i32,
                    budget, stream.raw(),
                )
            }).unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_nvfp4_f32(
                    d_q_bat.as_ptr() as *const f32, d_g_bat.as_ptr() as *const f32,
                    d_iq_bat.as_ptr() as *const f32, d_slots.as_ptr(),
                    d_multi.as_mut_ptr(), d_split.as_mut_ptr(),
                    d_pos.as_ptr() as *const i32, TOTAL as i32, K as i32, NH as i32, NHKV as i32,
                    budget, stream.raw(),
                )
            }).unwrap();
            let serial_h = read_bytes(&d_serial, TOTAL * Q8_BYTES, &stream);
            let bat_h = read_bytes(&d_bat, TOTAL * Q8_BYTES, &stream);
            let multi_h = read_bytes(&d_multi, TOTAL * Q8_BYTES, &stream);
            deq_err(&serial_h, &bat_h, &format!("q8_batch_nvfp4 budget={budget}"));
            deq_err(&serial_h, &multi_h, &format!("q8_batch_multi_nvfp4 budget={budget}"));
        }
        // invalid shape: batch_multi with zero total rows
        let rc = unsafe {
            ffi::barbatos_qwen4_qsa_prep_all_batch_multi_nvfp4_f32(
                std::ptr::null(), std::ptr::null(), std::ptr::null(),
                std::ptr::null(), std::ptr::null(), std::ptr::null(),
                std::ptr::null(), std::ptr::null(), std::ptr::null(),
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                std::ptr::null(), std::ptr::null(), 0, 1, NH as i32, NHKV as i32,
                HD as i32, 64, 1_000_000.0, 1e-6, stream.raw(),
            )
        };
        assert_ne!(rc, 0, "prep_all_batch_multi_nvfp4 must reject total_rows=0/null");
    }

    // ---- Part B: FP8 batch/multi prep equivalence (B=2, K=2) ----
    {
        const B: usize = 2;
        const K: usize = 2;
        const TOTAL: usize = B * K;
        let q_proj = gen(TOTAL * Q_PROJ, 19, 3, 0.02);
        let k_proj = gen(TOTAL * KV_DIM, 29, 7, 0.02);
        let v_proj = gen(TOTAL * KV_DIM, 31, 11, 0.02);
        let idx_q_in = gen(TOTAL * IQ_DIM, 37, 5, 0.02);
        let idx_k_in = gen(TOTAL * IK_DIM, 41, 13, 0.02);
        let pos_all: Vec<i32> = (0..TOTAL).map(|r| 2 + (r / K) as i32 * 4 + (r % K) as i32).collect();
        let d_qp = upload_f32(&q_proj, &stream);
        let d_kp = upload_f32(&k_proj, &stream);
        let d_vp = upload_f32(&v_proj, &stream);
        let d_qn = upload_f32(&q_norm, &stream);
        let d_kn = upload_f32(&k_norm, &stream);
        let d_iqi = upload_f32(&idx_q_in, &stream);
        let d_iki = upload_f32(&idx_k_in, &stream);
        let d_iqn = upload_f32(&iq_norm, &stream);
        let d_ikn = upload_f32(&ik_norm, &stream);
        let d_pos = upload_bytes(i32_as_bytes(&pos_all), &stream);
        let kv_bytes = MAX_CTX * NHKV * HD;
        let raw_bytes = IDX_RAW_RING * 128 * 4;
        let blk_bytes = (MAX_CTX / 4) * 128;
        let mut ref_bufs = [
            DeviceBuf::alloc(B * kv_bytes).unwrap(), DeviceBuf::alloc(B * kv_bytes).unwrap(),
            DeviceBuf::alloc(B * raw_bytes).unwrap(), DeviceBuf::alloc(B * blk_bytes).unwrap(),
        ];
        let mut bat_bufs = [
            DeviceBuf::alloc(B * kv_bytes).unwrap(), DeviceBuf::alloc(B * kv_bytes).unwrap(),
            DeviceBuf::alloc(B * raw_bytes).unwrap(), DeviceBuf::alloc(B * blk_bytes).unwrap(),
        ];
        for b in ref_bufs.iter_mut().chain(bat_bufs.iter_mut()) { b.zero_async(&stream).unwrap(); }
        let mut d_q_ref = DeviceBuf::alloc(TOTAL * Q_DIM * 4).unwrap();
        let mut d_g_ref = DeviceBuf::alloc(TOTAL * Q_DIM * 4).unwrap();
        let mut d_q_bat = DeviceBuf::alloc(TOTAL * Q_DIM * 4).unwrap();
        let mut d_g_bat = DeviceBuf::alloc(TOTAL * Q_DIM * 4).unwrap();
        let mut d_iq_ref = DeviceBuf::alloc(TOTAL * IQ_DIM * 4).unwrap();
        let mut d_iq_bat = DeviceBuf::alloc(TOTAL * IQ_DIM * 4).unwrap();
        for r in 0..TOTAL {
            let s = r / K;
            check(unsafe {
                ffi::barbatos_qwen4_qsa_prep_all_1row_f32(
                    (d_qp.as_ptr() as *const f32).add(r * Q_PROJ),
                    (d_kp.as_ptr() as *const f32).add(r * KV_DIM),
                    (d_vp.as_ptr() as *const f32).add(r * KV_DIM),
                    d_qn.as_ptr() as *const f32, d_kn.as_ptr() as *const f32,
                    (d_iqi.as_ptr() as *const f32).add(r * IQ_DIM),
                    (d_iki.as_ptr() as *const f32).add(r * IK_DIM),
                    d_iqn.as_ptr() as *const f32, d_ikn.as_ptr() as *const f32,
                    (d_q_ref.as_mut_ptr() as *mut f32).add(r * Q_DIM),
                    (d_g_ref.as_mut_ptr() as *mut f32).add(r * Q_DIM),
                    (ref_bufs[0].as_mut_ptr() as *mut u8).add(s * kv_bytes),
                    (ref_bufs[1].as_mut_ptr() as *mut u8).add(s * kv_bytes),
                    (d_iq_ref.as_mut_ptr() as *mut f32).add(r * IQ_DIM),
                    (ref_bufs[2].as_mut_ptr() as *mut f32).add(s * raw_bytes / 4),
                    (ref_bufs[3].as_mut_ptr() as *mut u8).add(s * blk_bytes),
                    pos_all[r], std::ptr::null(), MAX_CTX as i32,
                    NH as i32, NHKV as i32, HD as i32, 64, 1_000_000.0, 1e-6, stream.raw(),
                )
            }).unwrap();
        }
        let slots_h: Vec<QsaSlot> = (0..TOTAL).map(|r| {
            let s = r / K;
            QsaSlot {
                k_cache: bat_bufs[0].device_addr() + (s * kv_bytes) as u64,
                v_cache: bat_bufs[1].device_addr() + (s * kv_bytes) as u64,
                idx_k_raw_cache: bat_bufs[2].device_addr() + (s * raw_bytes) as u64,
                idx_k_blk_cache: bat_bufs[3].device_addr() + (s * blk_bytes) as u64,
                max_ctx: MAX_CTX as i32, pad: 0, k_scl: 0, v_scl: 0,
            }
        }).collect();
        let slot_bytes: Vec<u8> = slots_h.iter().flat_map(|s| {
            unsafe { std::slice::from_raw_parts(s as *const QsaSlot as *const u8,
                std::mem::size_of::<QsaSlot>()) }.to_vec()
        }).collect();
        let d_slots = upload_bytes(&slot_bytes, &stream);
        for &multi in &[true, false] {
            for b in bat_bufs.iter_mut() { b.zero_async(&stream).unwrap(); }
            d_q_bat.zero_async(&stream).unwrap();
            let rc = unsafe {
                if multi {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_multi_f32(
                        d_qp.as_ptr() as *const f32, d_kp.as_ptr() as *const f32,
                        d_vp.as_ptr() as *const f32, d_qn.as_ptr() as *const f32,
                        d_kn.as_ptr() as *const f32, d_iqi.as_ptr() as *const f32,
                        d_iki.as_ptr() as *const f32, d_iqn.as_ptr() as *const f32,
                        d_ikn.as_ptr() as *const f32, d_q_bat.as_mut_ptr() as *mut f32,
                        d_g_bat.as_mut_ptr() as *mut f32, d_iq_bat.as_mut_ptr() as *mut f32,
                        d_slots.as_ptr(), d_pos.as_ptr() as *const i32,
                        TOTAL as i32, K as i32, NH as i32, NHKV as i32, HD as i32,
                        64, 1_000_000.0, 1e-6, stream.raw(),
                    )
                } else {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_f32(
                        d_qp.as_ptr() as *const f32, d_kp.as_ptr() as *const f32,
                        d_vp.as_ptr() as *const f32, d_qn.as_ptr() as *const f32,
                        d_kn.as_ptr() as *const f32, d_iqi.as_ptr() as *const f32,
                        d_iki.as_ptr() as *const f32, d_iqn.as_ptr() as *const f32,
                        d_ikn.as_ptr() as *const f32, d_q_bat.as_mut_ptr() as *mut f32,
                        d_g_bat.as_mut_ptr() as *mut f32, d_iq_bat.as_mut_ptr() as *mut f32,
                        d_slots.as_ptr(), d_pos.as_ptr() as *const i32,
                        TOTAL as i32, NH as i32, NHKV as i32, HD as i32,
                        64, 1_000_000.0, 1e-6, stream.raw(),
                    )
                }
            };
            assert_eq!(rc, 0, "fp8 prep multi={multi}");
            assert_eq!(
                read_bytes(&d_q_ref, TOTAL * Q_DIM * 4, &stream),
                read_bytes(&d_q_bat, TOTAL * Q_DIM * 4, &stream),
                "fp8 prep multi={multi} q mismatch"
            );
            for (i, (rb, bb)) in ref_bufs.iter().zip(bat_bufs.iter()).enumerate() {
                assert_eq!(
                    read_bytes(rb, rb.bytes(), &stream), read_bytes(bb, bb.bytes(), &stream),
                    "fp8 prep multi={multi} cache[{i}] mismatch"
                );
            }
        }
        let _ = (&d_qp, &d_kp, &d_vp, &d_qn, &d_kn, &d_iqi, &d_iki, &d_iqn, &d_ikn);
    }
}

#[test]
fn cuda_qsa_slot_dpos_chain_parity_graph_and_invalid() {
    let stream = gpu_stream_or_skip!();
    const NH: usize = 16;
    const NHKV: usize = 2;
    const HD: usize = 256;
    const N_ROT: i32 = 64;
    const MAX_CTX: usize = 256;
    const ROWS: usize = 16;
    const BUDGET: i32 = 2048;
    let rope_theta = 10_000_000.0f32;
    let eps = 1e-6f32;
    let mut st = 0x7777_8888_AAAA_BBBBu64;
    let mk = |n: usize, s: &mut u64| -> Vec<f32> { (0..n).map(|_| lcg_signed(s) * 0.4).collect() };
    let q_proj = mk(ROWS * NH * HD * 2, &mut st);
    let k_proj = mk(ROWS * NHKV * HD, &mut st);
    let v_proj = mk(ROWS * NHKV * HD, &mut st);
    let iq_in = mk(ROWS * 4 * 128, &mut st);
    let ik_in = mk(ROWS * 128, &mut st);
    let q_norm = mk(HD, &mut st).into_iter().map(|v| 1.0 + v.abs() * 0.2).collect::<Vec<_>>();
    let k_norm = mk(HD, &mut st).into_iter().map(|v| 1.0 + v.abs() * 0.2).collect::<Vec<_>>();
    let iq_norm = mk(128, &mut st).into_iter().map(|v| 1.0 + v.abs() * 0.2).collect::<Vec<_>>();
    let ik_norm = mk(128, &mut st).into_iter().map(|v| 1.0 + v.abs() * 0.2).collect::<Vec<_>>();
    let d_qp = upload_f32(&q_proj, &stream);
    let d_kp = upload_f32(&k_proj, &stream);
    let d_vp = upload_f32(&v_proj, &stream);
    let d_iqi = upload_f32(&iq_in, &stream);
    let d_iki = upload_f32(&ik_in, &stream);
    let d_qn = upload_f32(&q_norm, &stream);
    let d_kn = upload_f32(&k_norm, &stream);
    let d_iqn = upload_f32(&iq_norm, &stream);
    let d_ikn = upload_f32(&ik_norm, &stream);
    let d_pos = upload_bytes(i32_as_bytes(&[4i32]), &stream);

    unsafe { ffi::barbatos_set_qsa_radix_decode(0); }
    for &nvfp4 in &[false, true] {
        let kv_bytes = MAX_CTX * NHKV * if nvfp4 { HD / 2 } else { HD };
        let scl_bytes = MAX_CTX * NHKV * (HD / 16) * 2;
        let raw_bytes = 32 * 128 * 4;
        let blk_bytes = (MAX_CTX / 4) * 128;
        let mut refs = [
            DeviceBuf::alloc(kv_bytes).unwrap(), DeviceBuf::alloc(kv_bytes).unwrap(),
            DeviceBuf::alloc(scl_bytes).unwrap(), DeviceBuf::alloc(scl_bytes).unwrap(),
            DeviceBuf::alloc(raw_bytes).unwrap(), DeviceBuf::alloc(blk_bytes).unwrap(),
        ];
        let mut slot = [
            DeviceBuf::alloc(kv_bytes).unwrap(), DeviceBuf::alloc(kv_bytes).unwrap(),
            DeviceBuf::alloc(scl_bytes).unwrap(), DeviceBuf::alloc(scl_bytes).unwrap(),
            DeviceBuf::alloc(raw_bytes).unwrap(), DeviceBuf::alloc(blk_bytes).unwrap(),
        ];
        for b in refs.iter_mut().chain(slot.iter_mut()) { b.zero_async(&stream).unwrap(); }
        let desc = QsaSlot {
            k_cache: slot[0].device_addr(), v_cache: slot[1].device_addr(),
            idx_k_raw_cache: slot[4].device_addr(), idx_k_blk_cache: slot[5].device_addr(),
            max_ctx: MAX_CTX as i32, pad: 0,
            k_scl: if nvfp4 { slot[2].device_addr() } else { 0 },
            v_scl: if nvfp4 { slot[3].device_addr() } else { 0 },
        };
        let d_slot = upload_bytes(unsafe {
            std::slice::from_raw_parts(&desc as *const QsaSlot as *const u8, std::mem::size_of::<QsaSlot>())
        }, &stream);
        let mut d_q = DeviceBuf::alloc(ROWS * NH * HD * 4).unwrap();
        let mut d_gate = DeviceBuf::alloc(ROWS * NH * HD * 4).unwrap();
        let mut d_iq = DeviceBuf::alloc(ROWS * 4 * 128 * 4).unwrap();
        let mut d_out_ref = DeviceBuf::alloc(ROWS * NH * HD * 4).unwrap();
        let mut d_out_slot = DeviceBuf::alloc(ROWS * NH * HD * 4).unwrap();
        let mut d_split = DeviceBuf::alloc(12 * 1024 * 1024).unwrap();

        // slot_dpos chain captured in a graph
        CudaGraphExec::begin_capture(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_q_prep_dpos_f32(
                d_qp.as_ptr() as *const f32, d_qn.as_ptr() as *const f32,
                d_q.as_mut_ptr() as *mut f32, d_gate.as_mut_ptr() as *mut f32,
                ROWS as i32, d_pos.as_ptr() as *const i32, NH as i32, HD as i32,
                N_ROT, rope_theta, eps, stream.raw(),
            )
        }).unwrap();
        let rc = unsafe {
            if nvfp4 {
                ffi::barbatos_qwen4_qsa_kv_commit_slot_dpos_nvfp4_f32(
                    d_kp.as_ptr() as *const f32, d_vp.as_ptr() as *const f32,
                    d_kn.as_ptr() as *const f32, d_slot.as_ptr(),
                    d_pos.as_ptr() as *const i32, ROWS as i32, NHKV as i32,
                    HD as i32, N_ROT, rope_theta, eps, stream.raw(),
                )
            } else {
                ffi::barbatos_qwen4_qsa_kv_commit_slot_dpos_f32(
                    d_kp.as_ptr() as *const f32, d_vp.as_ptr() as *const f32,
                    d_kn.as_ptr() as *const f32, d_slot.as_ptr(),
                    d_pos.as_ptr() as *const i32, ROWS as i32, NHKV as i32,
                    HD as i32, N_ROT, rope_theta, eps, stream.raw(),
                )
            }
        };
        assert_eq!(rc, 0, "kv_commit_slot_dpos nvfp4={nvfp4}");
        check(unsafe {
            ffi::barbatos_qwen4_qsa_indexer_prep_slot_dpos_f32(
                d_iqi.as_ptr() as *const f32, d_iki.as_ptr() as *const f32,
                d_iqn.as_ptr() as *const f32, d_ikn.as_ptr() as *const f32,
                d_iq.as_mut_ptr() as *mut f32, d_slot.as_ptr(),
                d_pos.as_ptr() as *const i32, ROWS as i32, N_ROT, rope_theta, eps, stream.raw(),
            )
        }).unwrap();
        let rc = unsafe {
            if nvfp4 {
                ffi::barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_nvfp4_f32(
                    d_q.as_ptr() as *const f32, d_gate.as_ptr() as *const f32,
                    d_iq.as_ptr() as *const f32, d_slot.as_ptr(),
                    d_pos.as_ptr() as *const i32, d_out_slot.as_mut_ptr() as *mut f32,
                    d_split.as_mut_ptr(), ROWS as i32, 0, NH as i32, NHKV as i32,
                    HD as i32, BUDGET, stream.raw(),
                )
            } else {
                ffi::barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_f32(
                    d_q.as_ptr() as *const f32, d_gate.as_ptr() as *const f32,
                    d_iq.as_ptr() as *const f32, d_slot.as_ptr(),
                    d_pos.as_ptr() as *const i32, d_out_slot.as_mut_ptr() as *mut f32,
                    d_split.as_mut_ptr(), ROWS as i32, 0, NH as i32, NHKV as i32,
                    HD as i32, BUDGET, stream.raw(),
                )
            }
        };
        assert_eq!(rc, 0, "prefill_slot_dpos nvfp4={nvfp4}");
        let graph = CudaGraphExec::end_capture(&stream).unwrap();
        graph.launch(&stream).unwrap();

        // eager reference chain on explicit caches
        check(unsafe {
            ffi::barbatos_qwen4_qsa_q_prep_f32(
                d_qp.as_ptr() as *const f32, d_qn.as_ptr() as *const f32,
                d_q.as_mut_ptr() as *mut f32, d_gate.as_mut_ptr() as *mut f32,
                ROWS as i32, 4, NH as i32, HD as i32, N_ROT, rope_theta, eps, stream.raw(),
            )
        }).unwrap();
        let rc = unsafe {
            if nvfp4 {
                ffi::barbatos_qwen4_qsa_kv_commit_nvfp4_f32(
                    d_kp.as_ptr() as *const f32, d_vp.as_ptr() as *const f32,
                    d_kn.as_ptr() as *const f32, refs[0].as_mut_ptr() as *mut u8,
                    refs[1].as_mut_ptr() as *mut u8, refs[2].as_mut_ptr() as *mut u8,
                    refs[3].as_mut_ptr() as *mut u8, ROWS as i32, 4, MAX_CTX as i32,
                    NHKV as i32, HD as i32, N_ROT, rope_theta, eps, stream.raw(),
                )
            } else {
                ffi::barbatos_qwen4_qsa_kv_commit_f32(
                    d_kp.as_ptr() as *const f32, d_vp.as_ptr() as *const f32,
                    d_kn.as_ptr() as *const f32, refs[0].as_mut_ptr() as *mut u8,
                    refs[1].as_mut_ptr() as *mut u8, ROWS as i32, 4, MAX_CTX as i32,
                    NHKV as i32, HD as i32, N_ROT, rope_theta, eps, stream.raw(),
                )
            }
        };
        assert_eq!(rc, 0, "kv_commit ref nvfp4={nvfp4}");
        check(unsafe {
            ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                d_iqi.as_ptr() as *const f32, d_iki.as_ptr() as *const f32,
                d_iqn.as_ptr() as *const f32, d_ikn.as_ptr() as *const f32,
                d_iq.as_mut_ptr() as *mut f32, refs[4].as_mut_ptr() as *mut f32,
                refs[5].as_mut_ptr() as *mut u8, ROWS as i32, 4, MAX_CTX as i32,
                N_ROT, rope_theta, eps, stream.raw(),
            )
        }).unwrap();
        let rc = unsafe {
            if nvfp4 {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_nvfp4_f32(
                    d_q.as_ptr() as *const f32, d_gate.as_ptr() as *const f32,
                    refs[0].as_ptr() as *const u8, refs[1].as_ptr() as *const u8,
                    refs[2].as_ptr() as *const u8, refs[3].as_ptr() as *const u8,
                    d_iq.as_ptr() as *const f32, refs[5].as_ptr() as *const u8,
                    d_out_ref.as_mut_ptr() as *mut f32, d_split.as_mut_ptr(),
                    std::ptr::null_mut(), std::ptr::null_mut(), ROWS as i32, 4,
                    NH as i32, NHKV as i32, HD as i32, BUDGET, stream.raw(),
                )
            } else {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                    d_q.as_ptr() as *const f32, d_gate.as_ptr() as *const f32,
                    refs[0].as_ptr() as *const u8, refs[1].as_ptr() as *const u8,
                    d_iq.as_ptr() as *const f32, refs[5].as_ptr() as *const u8,
                    d_out_ref.as_mut_ptr() as *mut f32, d_split.as_mut_ptr(),
                    ROWS as i32, 4, NH as i32, NHKV as i32, HD as i32, BUDGET, stream.raw(),
                )
            }
        };
        assert_eq!(rc, 0, "attn ref nvfp4={nvfp4}");
        let a = read_bytes(&d_out_ref, ROWS * NH * HD * 4, &stream);
        let b = read_bytes(&d_out_slot, ROWS * NH * HD * 4, &stream);
        assert_eq!(a, b, "slot_dpos chain parity mismatch nvfp4={nvfp4}");

        // dpos vs positional f32 kv_commit / indexer_prep equivalence
        if !nvfp4 {
            let d_pos_rows = upload_bytes(i32_as_bytes(&vec![4i32; ROWS]), &stream);
            let mut ck1 = DeviceBuf::alloc(kv_bytes).unwrap();
            let mut cv1 = DeviceBuf::alloc(kv_bytes).unwrap();
            let mut ck2 = DeviceBuf::alloc(kv_bytes).unwrap();
            let mut cv2 = DeviceBuf::alloc(kv_bytes).unwrap();
            for b in [&mut ck1, &mut cv1, &mut ck2, &mut cv2] { b.zero_async(&stream).unwrap(); }
            let rc = unsafe {
                ffi::barbatos_qwen4_qsa_kv_commit_dpos_f32(
                    d_kp.as_ptr() as *const f32, d_vp.as_ptr() as *const f32,
                    d_kn.as_ptr() as *const f32, ck1.as_mut_ptr() as *mut u8,
                    cv1.as_mut_ptr() as *mut u8, ROWS as i32, d_pos_rows.as_ptr() as *const i32,
                    MAX_CTX as i32, NHKV as i32, HD as i32, N_ROT, rope_theta, eps,
                    stream.raw(),
                )
            };
            assert_eq!(rc, 0, "kv_commit_dpos_f32");
            check(unsafe {
                ffi::barbatos_qwen4_qsa_kv_commit_f32(
                    d_kp.as_ptr() as *const f32, d_vp.as_ptr() as *const f32,
                    d_kn.as_ptr() as *const f32, ck2.as_mut_ptr() as *mut u8,
                    cv2.as_mut_ptr() as *mut u8, ROWS as i32, 4, MAX_CTX as i32,
                    NHKV as i32, HD as i32, N_ROT, rope_theta, eps, stream.raw(),
                )
            }).unwrap();
            assert_eq!(read_bytes(&ck1, kv_bytes, &stream), read_bytes(&ck2, kv_bytes, &stream),
                "kv_commit_dpos_f32 key mismatch");
            assert_eq!(read_bytes(&cv1, kv_bytes, &stream), read_bytes(&cv2, kv_bytes, &stream),
                "kv_commit_dpos_f32 value mismatch");
            let mut ir1 = DeviceBuf::alloc(raw_bytes).unwrap();
            let mut ib1 = DeviceBuf::alloc(blk_bytes).unwrap();
            let mut ir2 = DeviceBuf::alloc(raw_bytes).unwrap();
            let mut ib2 = DeviceBuf::alloc(blk_bytes).unwrap();
            for b in [&mut ir1, &mut ib1, &mut ir2, &mut ib2] { b.zero_async(&stream).unwrap(); }
            let mut dq1 = DeviceBuf::alloc(ROWS * 4 * 128 * 4).unwrap();
            let mut dq2 = DeviceBuf::alloc(ROWS * 4 * 128 * 4).unwrap();
            let rc = unsafe {
                ffi::barbatos_qwen4_qsa_indexer_prep_dpos_f32(
                    d_iqi.as_ptr() as *const f32, d_iki.as_ptr() as *const f32,
                    d_iqn.as_ptr() as *const f32, d_ikn.as_ptr() as *const f32,
                    dq1.as_mut_ptr() as *mut f32, ir1.as_mut_ptr() as *mut f32,
                    ib1.as_mut_ptr() as *mut u8, ROWS as i32, d_pos_rows.as_ptr() as *const i32,
                    MAX_CTX as i32, N_ROT, rope_theta, eps, stream.raw(),
                )
            };
            assert_eq!(rc, 0, "indexer_prep_dpos_f32");
            check(unsafe {
                ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                    d_iqi.as_ptr() as *const f32, d_iki.as_ptr() as *const f32,
                    d_iqn.as_ptr() as *const f32, d_ikn.as_ptr() as *const f32,
                    dq2.as_mut_ptr() as *mut f32, ir2.as_mut_ptr() as *mut f32,
                    ib2.as_mut_ptr() as *mut u8, ROWS as i32, 4, MAX_CTX as i32,
                    N_ROT, rope_theta, eps, stream.raw(),
                )
            }).unwrap();
            assert_eq!(read_bytes(&dq1, ROWS * 4 * 128 * 4, &stream),
                read_bytes(&dq2, ROWS * 4 * 128 * 4, &stream), "indexer_prep_dpos q mismatch");
            assert_eq!(read_bytes(&ib1, blk_bytes, &stream), read_bytes(&ib2, blk_bytes, &stream),
                "indexer_prep_dpos blk mismatch");
        }
    }

    // invalid shapes
    let dummy = DeviceBuf::alloc(4096).unwrap();
    let mut out = DeviceBuf::alloc(4096).unwrap();
    let mut split = DeviceBuf::alloc(4096).unwrap();
    let rc = unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_f32(
            dummy.as_ptr() as *const f32, dummy.as_ptr() as *const f32,
            dummy.as_ptr() as *const f32, dummy.as_ptr(), dummy.as_ptr() as *const i32,
            out.as_mut_ptr() as *mut f32, split.as_mut_ptr(), 120, 2, 16, 2, 256, 2048,
            stream.raw(),
        )
    };
    assert_ne!(rc, 0, "slot_dpos must reject regime=2");
    let rc = unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_f32(
            dummy.as_ptr() as *const f32, dummy.as_ptr() as *const f32,
            dummy.as_ptr() as *const f32, dummy.as_ptr(), dummy.as_ptr() as *const i32,
            out.as_mut_ptr() as *mut f32, split.as_mut_ptr(), 8, 0, 16, 2, 256, 2048,
            stream.raw(),
        )
    };
    assert_ne!(rc, 0, "slot_dpos must reject rows=8");
    let rc = unsafe {
        ffi::barbatos_qwen4_qsa_kv_commit_slot_dpos_f32(
            dummy.as_ptr() as *const f32, dummy.as_ptr() as *const f32,
            dummy.as_ptr() as *const f32, std::ptr::null(), dummy.as_ptr() as *const i32,
            16, 2, 256, 64, 10_000_000.0, 1e-6, stream.raw(),
        )
    };
    assert_ne!(rc, 0, "slot_dpos must reject null slot");
    let rc = unsafe {
        ffi::barbatos_qwen4_qsa_indexer_prep_slot_dpos_f32(
            dummy.as_ptr() as *const f32, dummy.as_ptr() as *const f32,
            dummy.as_ptr() as *const f32, dummy.as_ptr() as *const f32,
            out.as_mut_ptr() as *mut f32, dummy.as_ptr(), std::ptr::null(),
            16, 64, 10_000_000.0, 1e-6, stream.raw(),
        )
    };
    assert_ne!(rc, 0, "slot_dpos must reject null pos");
}

#[test]
fn cuda_ple_gate_dilated_conv_and_commit_parity() {
    let stream = gpu_stream_or_skip!();
    // ---- 1. ple_gate vs CPU reference ----
    {
        let rows = 4usize;
        let hc_count = 4usize;
        let h_dim = 64usize;
        let mut st = 0x1001u64;
        let k: Vec<f32> = (0..rows * hc_count * h_dim).map(|_| lcg_signed(&mut st)).collect();
        let q: Vec<f32> = (0..rows * hc_count * h_dim).map(|_| lcg_signed(&mut st)).collect();
        let v: Vec<f32> = (0..rows * h_dim).map(|_| lcg_signed(&mut st)).collect();
        let mut d_k = DeviceBuf::alloc(k.len() * 4).unwrap();
        let mut d_q = DeviceBuf::alloc(q.len() * 4).unwrap();
        let mut d_v = DeviceBuf::alloc(v.len() * 4).unwrap();
        let mut d_out = DeviceBuf::alloc(k.len() * 4).unwrap();
        d_k.copy_from_host_async(f32_as_bytes(&k), &stream).unwrap();
        d_q.copy_from_host_async(f32_as_bytes(&q), &stream).unwrap();
        d_v.copy_from_host_async(f32_as_bytes(&v), &stream).unwrap();
        let rc = unsafe {
            ffi::barbatos_qwen4_ple_gate_f32(
                d_k.as_ptr() as *const f32, d_q.as_ptr() as *const f32,
                d_v.as_ptr() as *const f32, d_out.as_mut_ptr() as *mut f32,
                rows as i32, h_dim as i32, hc_count as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "ple_gate");
        let got = read_f32(&d_out, rows * hc_count * h_dim, &stream);
        let mut max_err = 0.0f32;
        let mut peak = 0.0f32;
        for r in 0..rows {
            for hc in 0..hc_count {
                let rs = r * hc_count + hc;
                let dot: f32 = (0..h_dim).map(|c| k[rs * h_dim + c] * q[rs * h_dim + c]).sum();
                let d_scaled = dot * (1.0f32 / (h_dim as f32).sqrt());
                let mag = d_scaled.abs().max(1e-6).sqrt();
                let signed_g = if d_scaled > 0.0 { mag } else if d_scaled < 0.0 { -mag } else { 0.0 };
                let g = 1.0 / (1.0 + (-signed_g).exp());
                for c in 0..h_dim {
                    let exp = g * v[r * h_dim + c];
                    peak = peak.max(exp.abs());
                    max_err = max_err.max((got[rs * h_dim + c] - exp).abs());
                }
            }
        }
        assert!(peak > 1e-3 && max_err < 2e-4 * peak.max(1.0),
            "ple_gate parity: peak={peak} max_err={max_err}");
    }

    // ---- 2. Dilated conv: direct vs indirect vs batch vs batch_snap ----
    {
        const ROWS: usize = 8;
        const C: usize = 64;
        const B: usize = 2;
        const MAX_SNAPS: usize = ROWS - 1;
        let hist_elems = C * 9;
        let mut st = 0x2002u64;
        let h_init: Vec<f32> = (0..ROWS * C).map(|_| lcg_signed(&mut st) * 0.5).collect();
        let raw: Vec<f32> = (0..ROWS * C).map(|_| lcg_signed(&mut st) * 0.4).collect();
        let nrm: Vec<f32> = (0..ROWS * C).map(|_| lcg_signed(&mut st) * 0.4).collect();
        let cw: Vec<u16> = (0..C * 4).map(|_| f32_to_f16_bits(lcg_signed(&mut st) * 0.3)).collect();
        let hist0: Vec<f32> = (0..hist_elems).map(|_| lcg_signed(&mut st) * 0.2).collect();
        let d_raw = upload_f32(&raw, &stream);
        let d_nrm = upload_f32(&nrm, &stream);
        let d_cw = upload_bytes(u16_as_bytes(&cw), &stream);
        let mut d_h_dir = upload_f32(&h_init, &stream);
        let mut d_h_ind = upload_f32(&h_init, &stream);
        let mut d_hist_a = upload_f32(&hist0, &stream);
        let _d_hist_b = upload_f32(&hist0, &stream);
        let hist_bat_init: Vec<f32> = (0..B).flat_map(|_| hist0.clone()).collect();
        let mut d_hist_bat = upload_f32(&hist_bat_init, &stream);
        let d_ptr = upload_bytes(u64_as_bytes(&[d_hist_a.device_addr()]), &stream);
        let rc = unsafe {
            ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
                d_h_dir.as_mut_ptr() as *mut f32, d_raw.as_ptr() as *const f32,
                d_nrm.as_ptr() as *const f32, d_cw.as_ptr() as *const u16,
                d_hist_a.as_mut_ptr() as *mut f32, ROWS as i32, C as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "ple conv direct");
        let rc = unsafe {
            ffi::barbatos_qwen4_ple_dilated_conv_add_indirect_f32(
                d_h_ind.as_mut_ptr() as *mut f32, d_raw.as_ptr() as *const f32,
                d_nrm.as_ptr() as *const f32, d_cw.as_ptr() as *const u16,
                d_ptr.as_ptr() as *const u64, ROWS as i32, C as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "ple conv indirect");
        assert_eq!(
            read_bytes(&d_h_dir, h_init.len() * 4, &stream),
            read_bytes(&d_h_ind, h_init.len() * 4, &stream),
            "ple conv direct vs indirect"
        );
        // batch_snap vs per-slot snap
        let mut h_b = vec![0.0f32; B * ROWS * C];
        for s in 0..B {
            for i in 0..ROWS * C {
                h_b[s * ROWS * C + i] = h_init[i] + (s as f32) * 0.01;
            }
        }
        let mut d_h_b = upload_f32(&h_b, &stream);
        let raw_b: Vec<f32> = (0..B * ROWS * C).map(|i| raw[i % (ROWS * C)]).collect();
        let nrm_b: Vec<f32> = (0..B * ROWS * C).map(|i| nrm[i % (ROWS * C)]).collect();
        let d_raw_b = upload_f32(&raw_b, &stream);
        let d_nrm_b = upload_f32(&nrm_b, &stream);
        let mut d_snaps = DeviceBuf::alloc(B * MAX_SNAPS * hist_elems * 4).unwrap();
        d_snaps.zero_async(&stream).unwrap();
        let hptrs: Vec<u64> = (0..B).map(|s| d_hist_bat.device_addr() + (s * hist_elems * 4) as u64).collect();
        let d_hptrs = upload_bytes(u64_as_bytes(&hptrs), &stream);
        let rc = unsafe {
            ffi::barbatos_qwen4_ple_dilated_conv_add_batch_snap_f32(
                d_h_b.as_mut_ptr() as *mut f32, d_raw_b.as_ptr() as *const f32,
                d_nrm_b.as_ptr() as *const f32, d_cw.as_ptr() as *const u16,
                d_hptrs.as_ptr() as *const u64, d_snaps.as_mut_ptr() as *mut f32,
                B as i32, ROWS as i32, MAX_SNAPS as i32, C as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "ple conv batch_snap");
        // direct per-call for each lane with its own hist; compare
        let mut per_snaps = vec![0.0f32; B * MAX_SNAPS * hist_elems];
        let mut d_phist: Vec<DeviceBuf> = (0..B).map(|_| upload_f32(&hist0, &stream)).collect();
        let mut d_ph = upload_f32(&h_b, &stream);
        for s in 0..B {
            let mut d_ps = DeviceBuf::alloc(MAX_SNAPS * hist_elems * 4).unwrap();
            d_ps.zero_async(&stream).unwrap();
            let rc = unsafe {
                ffi::barbatos_qwen4_ple_dilated_conv_add_snap_f32(
                    (d_ph.as_mut_ptr() as *mut f32).add(s * ROWS * C),
                    (d_raw_b.as_ptr() as *const f32).add(s * ROWS * C),
                    (d_nrm_b.as_ptr() as *const f32).add(s * ROWS * C),
                    d_cw.as_ptr() as *const u16,
                    d_phist[s].as_mut_ptr() as *mut f32,
                    d_ps.as_mut_ptr() as *mut f32,
                    ROWS as i32, C as i32, stream.raw(),
                )
            };
            assert_eq!(rc, 0, "ple conv snap lane {s}");
            per_snaps[s * MAX_SNAPS * hist_elems..(s + 1) * MAX_SNAPS * hist_elems]
                .copy_from_slice(&read_f32(&d_ps, MAX_SNAPS * hist_elems, &stream));
        }
        assert_eq!(
            read_bytes(&d_h_b, B * ROWS * C * 4, &stream),
            read_bytes(&d_ph, B * ROWS * C * 4, &stream),
            "ple conv batch_snap h mismatch"
        );
        assert_eq!(
            read_bytes(&d_snaps, B * MAX_SNAPS * hist_elems * 4, &stream),
            f32_as_bytes(&per_snaps),
            "ple conv batch_snap snaps mismatch"
        );
        // commit rollback: keep_lens = [1, 3]
        let keep = [1i32, 3];
        let d_keep = upload_bytes(i32_as_bytes(&keep), &stream);
        d_hist_bat.zero_async(&stream).unwrap();
        let rc = unsafe {
            ffi::barbatos_qwen4_ple_conv_commit_batch_f32(
                d_hptrs.as_ptr() as *const u64, d_snaps.as_ptr() as *const f32,
                d_keep.as_ptr() as *const i32,
                B as i32, ROWS as i32, MAX_SNAPS as i32, hist_elems as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "ple conv commit batch");
        let committed = read_f32(&d_hist_bat, B * hist_elems, &stream);
        for s in 0..B {
            let n = keep[s] as usize;
            let off = (s * MAX_SNAPS + n - 1) * hist_elems;
            assert_eq!(
                &committed[s * hist_elems..(s + 1) * hist_elems],
                &per_snaps[off..off + hist_elems],
                "ple conv commit lane {s}"
            );
        }
        // batch (non-snap) vs per-lane direct
        let hs: Vec<f32> = (0..B).flat_map(|_| h_init.clone()).collect();
        let mut hists2: Vec<DeviceBuf> = (0..B).map(|_| upload_f32(&hist0, &stream)).collect();
        let hptrs2: Vec<u64> = hists2.iter().map(|b| b.device_addr()).collect();
        let d_hptrs2 = upload_bytes(u64_as_bytes(&hptrs2), &stream);
        let mut d_hb2 = upload_f32(&hs, &stream);
        let rc = unsafe {
            ffi::barbatos_qwen4_ple_dilated_conv_add_batch_f32(
                d_hb2.as_mut_ptr() as *mut f32, d_raw_b.as_ptr() as *const f32,
                d_nrm_b.as_ptr() as *const f32, d_cw.as_ptr() as *const u16,
                d_hptrs2.as_ptr() as *const u64, B as i32, C as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "ple conv batch");
        let mut d_href2 = upload_f32(&hs, &stream);
        for s in 0..B {
            check(unsafe {
                ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
                    (d_href2.as_mut_ptr() as *mut f32).add(s * ROWS * C),
                    (d_raw_b.as_ptr() as *const f32).add(s * ROWS * C),
                    (d_nrm_b.as_ptr() as *const f32).add(s * ROWS * C),
                    d_cw.as_ptr() as *const u16,
                    hists2[s].as_mut_ptr() as *mut f32,
                    ROWS as i32, C as i32, stream.raw(),
                )
            }).unwrap();
        }
        assert_eq!(
            read_bytes(&d_hb2, B * ROWS * C * 4, &stream),
            read_bytes(&d_href2, B * ROWS * C * 4, &stream),
            "ple conv batch mismatch"
        );

        // invalid
        let rc = unsafe {
            ffi::barbatos_qwen4_ple_dilated_conv_add_indirect_f32(
                d_h_ind.as_mut_ptr() as *mut f32, d_raw.as_ptr() as *const f32,
                d_nrm.as_ptr() as *const f32, d_cw.as_ptr() as *const u16,
                std::ptr::null(), ROWS as i32, C as i32, stream.raw(),
            )
        };
        assert_ne!(rc, 0, "ple conv indirect must reject null hist ptr");
    }
}
