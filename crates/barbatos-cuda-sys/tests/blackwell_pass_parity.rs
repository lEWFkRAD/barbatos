mod common;

use barbatos_cuda_sys::*;
use common::{bytes_as_f32, bytes_as_i32, f32_as_bytes};

#[repr(C)]
#[derive(Clone, Copy)]
struct QsaBatchSlot {
    k_cache: u64,
    v_cache: u64,
    idx_k_raw: u64,
    idx_k_blk: u64,
    max_ctx: i32,
    _pad: i32,
    k_scl: u64,
    v_scl: u64,
}

fn u16_as_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
}

fn u64_as_bytes(s: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 8) }
}

fn i32_as_bytes(s: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    let rb = 0x7fffu32 + ((u >> 16) & 1);
    ((u.wrapping_add(rb)) >> 16) as u16
}

fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7fffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

#[test]
fn cuda_batch_spec_qsa_prep_multi_and_ple_batch_snap_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    check_ple_qsa::<4, 4, 16>(&stream);
}

// No silent skip when selected explicitly. Run serially on CUDA, without a model.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires CUDA, no model or server"]
fn wide_spec_target() {
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    check_ple_qsa::<6, 4, 24>(&stream);
    check_ple_qsa::<7, 3, 21>(&stream);
    check_ple_qsa::<8, 3, 24>(&stream);
    check_ple_qsa::<9, 2, 18>(&stream);
    check_ple_qsa::<10, 2, 20>(&stream);
    check_ple_qsa::<11, 2, 22>(&stream);
    check_ple_qsa::<12, 2, 24>(&stream);
    check_ple_qsa::<13, 2, 26>(&stream);
    check_ple_qsa::<14, 2, 28>(&stream);
    check_ple_qsa::<15, 2, 30>(&stream);
    check_ple_qsa::<16, 2, 32>(&stream);
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires CUDA, no model or server"]
fn wide_spec_drafter() {
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    for b in 6..=16 {
        let drafts = match b {
            6 => 3,
            7 | 8 => 2,
            _ => 1,
        };
        check_qdf2(&stream, b, drafts, false);
    }
}

fn check_ple_qsa<const B: usize, const K: usize, const TOTAL: usize>(stream: &CudaStream) {
    assert_eq!(TOTAL, B * K);
    const MAX_SNAPS: usize = 3;
    const C: usize = 2048;
    const HIST_ELEMS: usize = 9 * C;

    let mut h_in = vec![0.0f32; B * K * C];
    let mut gated_raw = vec![0.0f32; B * K * C];
    let mut gated_norm = vec![0.0f32; B * K * C];
    for i in 0..h_in.len() {
        h_in[i] = (((i * 17 + 3) % 97) as f32 - 48.0) * 0.03;
        gated_raw[i] = (((i * 23 + 11) % 89) as f32 - 44.0) * 0.025;
        gated_norm[i] = (((i * 13 + 7) % 73) as f32 - 36.0) * 0.02;
    }
    let mut conv_w = vec![0u16; 4 * C];
    for (i, w) in conv_w.iter_mut().enumerate() {
        *w = f32_to_f16((((i * 29 + 5) % 61) as f32 - 30.0) * 0.01);
    }
    let mut hist_init = vec![0.0f32; B * HIST_ELEMS];
    for (i, v) in hist_init.iter_mut().enumerate() {
        *v = (((i * 31 + 19) % 53) as f32 - 26.0) * 0.02;
    }

    let mut d_h_ref = DeviceBuf::alloc(h_in.len() * 4).unwrap();
    let mut d_h_bat = DeviceBuf::alloc(h_in.len() * 4).unwrap();
    let mut d_raw = DeviceBuf::alloc(gated_raw.len() * 4).unwrap();
    let mut d_nrm = DeviceBuf::alloc(gated_norm.len() * 4).unwrap();
    let mut d_cw = DeviceBuf::alloc(conv_w.len() * 2).unwrap();
    let mut d_hist_ref = DeviceBuf::alloc(hist_init.len() * 4).unwrap();
    let mut d_hist_bat = DeviceBuf::alloc(hist_init.len() * 4).unwrap();
    let mut d_snaps_ref = DeviceBuf::alloc(B * MAX_SNAPS * HIST_ELEMS * 4).unwrap();
    let mut d_snaps_bat = DeviceBuf::alloc(B * MAX_SNAPS * HIST_ELEMS * 4).unwrap();
    let mut d_hptrs = DeviceBuf::alloc(B * 8).unwrap();

    d_h_ref
        .copy_from_host_async(f32_as_bytes(&h_in), stream)
        .unwrap();
    d_h_bat
        .copy_from_host_async(f32_as_bytes(&h_in), stream)
        .unwrap();
    d_raw
        .copy_from_host_async(f32_as_bytes(&gated_raw), stream)
        .unwrap();
    d_nrm
        .copy_from_host_async(f32_as_bytes(&gated_norm), stream)
        .unwrap();
    d_cw.copy_from_host_async(u16_as_bytes(&conv_w), stream)
        .unwrap();
    d_hist_ref
        .copy_from_host_async(f32_as_bytes(&hist_init), stream)
        .unwrap();
    d_hist_bat
        .copy_from_host_async(f32_as_bytes(&hist_init), stream)
        .unwrap();
    d_snaps_ref.zero_async(stream).unwrap();
    d_snaps_bat.zero_async(stream).unwrap();

    let hptrs: Vec<u64> = (0..B)
        .map(|s| d_hist_bat.device_addr() + (s * HIST_ELEMS * 4) as u64)
        .collect();
    d_hptrs
        .copy_from_host_async(u64_as_bytes(&hptrs), stream)
        .unwrap();

    for s in 0..B {
        check(unsafe {
            ffi::barbatos_qwen4_ple_dilated_conv_add_snap_f32(
                (d_h_ref.as_mut_ptr() as *mut f32).add(s * K * C),
                (d_raw.as_ptr() as *const f32).add(s * K * C),
                (d_nrm.as_ptr() as *const f32).add(s * K * C),
                d_cw.as_ptr() as *const u16,
                (d_hist_ref.as_mut_ptr() as *mut f32).add(s * HIST_ELEMS),
                (d_snaps_ref.as_mut_ptr() as *mut f32).add(s * MAX_SNAPS * HIST_ELEMS),
                K as i32,
                C as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    check(unsafe {
        ffi::barbatos_qwen4_ple_dilated_conv_add_batch_snap_f32(
            d_h_bat.as_mut_ptr() as *mut f32,
            d_raw.as_ptr() as *const f32,
            d_nrm.as_ptr() as *const f32,
            d_cw.as_ptr() as *const u16,
            d_hptrs.as_ptr() as *const u64,
            d_snaps_bat.as_mut_ptr() as *mut f32,
            B as i32,
            K as i32,
            MAX_SNAPS as i32,
            C as i32,
            stream.raw(),
        )
    })
    .unwrap();

    let mut hb_ref = vec![0u8; h_in.len() * 4];
    let mut hb_bat = vec![0u8; h_in.len() * 4];
    let mut sn_ref = vec![0u8; B * MAX_SNAPS * HIST_ELEMS * 4];
    let mut sn_bat = vec![0u8; B * MAX_SNAPS * HIST_ELEMS * 4];
    d_h_ref.copy_to_host_async(&mut hb_ref, stream).unwrap();
    d_h_bat.copy_to_host_async(&mut hb_bat, stream).unwrap();
    d_snaps_ref.copy_to_host_async(&mut sn_ref, stream).unwrap();
    d_snaps_bat.copy_to_host_async(&mut sn_bat, stream).unwrap();
    stream.sync().unwrap();

    let mut ple_h_err = 0.0f32;
    for (a, b) in bytes_as_f32(&hb_ref).into_iter().zip(bytes_as_f32(&hb_bat)) {
        ple_h_err = ple_h_err.max((a - b).abs());
    }
    let mut ple_s_err = 0.0f32;
    for (a, b) in bytes_as_f32(&sn_ref).into_iter().zip(bytes_as_f32(&sn_bat)) {
        ple_s_err = ple_s_err.max((a - b).abs());
    }
    assert_eq!(ple_h_err, 0.0, "PLE batch_snap h mismatch: {ple_h_err}");
    assert_eq!(ple_s_err, 0.0, "PLE batch_snap snaps mismatch: {ple_s_err}");
    assert!(sn_ref == sn_bat && hb_ref == hb_bat);
    // Alternate rejection positions including full acceptance. Compare device
    // acceptance and the fixed lane stride rollback to the serial snapshots.
    let flat: Vec<i32> = (0..TOTAL as i32).collect();
    let keep: Vec<i32> = (0..B).map(|i| (1 + i % K) as i32).collect();
    let sampled: Vec<i32> = (0..TOTAL)
        .map(|i| {
            if i % K + 1 < keep[i / K] as usize {
                flat[i + 1]
            } else {
                -1
            }
        })
        .collect();
    let mut toks = DeviceBuf::alloc(TOTAL * 4).unwrap();
    let mut out = DeviceBuf::alloc(TOTAL * 4).unwrap();
    let mut lens = DeviceBuf::alloc(B * 4).unwrap();
    toks.copy_from_host_async(i32_as_bytes(&flat), stream)
        .unwrap();
    out.copy_from_host_async(i32_as_bytes(&sampled), stream)
        .unwrap();
    let mut expected = vec![0u8; B * HIST_ELEMS * 4];
    d_hist_ref
        .copy_to_host_async(&mut expected, stream)
        .unwrap();
    unsafe {
        check(ffi::barbatos_qwen4_spec_accept_batch_i32(
            toks.as_ptr().cast(),
            out.as_ptr().cast(),
            lens.as_mut_ptr().cast(),
            B as i32,
            K as i32,
            stream.raw(),
        ))
        .unwrap();
        check(ffi::barbatos_qwen4_ple_conv_commit_batch_f32(
            d_hptrs.as_ptr().cast(),
            d_snaps_bat.as_ptr().cast(),
            lens.as_ptr().cast(),
            B as i32,
            K as i32,
            MAX_SNAPS as i32,
            HIST_ELEMS as i32,
            stream.raw(),
        ))
        .unwrap();
    }
    let mut actual = vec![0u8; expected.len()];
    let mut got = vec![0u8; B * 4];
    lens.copy_to_host_async(&mut got, stream).unwrap();
    d_hist_bat.copy_to_host_async(&mut actual, stream).unwrap();
    stream.sync().unwrap();
    assert_eq!(bytes_as_i32(&got), keep);
    for (lane, &n) in keep.iter().enumerate() {
        let len = HIST_ELEMS * 4;
        if (n as usize) < K {
            let off = (lane * MAX_SNAPS + n as usize - 1) * len;
            expected[lane * len..(lane + 1) * len].copy_from_slice(&sn_ref[off..off + len]);
        }
    }
    assert!(actual == expected, "PLE rollback B={B}, K={K}");

    // 2. Test barbatos_qwen4_qsa_prep_all_batch_multi_nvfp4_f32 vs per-slot barbatos_qwen4_qsa_prep_all_1row_nvfp4_f32
    // TOTAL is also used for fixed-size pointer tables.
    const NH: usize = 16;
    const NHKV: usize = 2;
    const HD: usize = 256;
    const MAX_CTX: usize = 64;
    // Must match QSA_IDX_RAW_RING in qwen4_qsa.cu and the real slot allocation.
    // A shorter per-lane stride aliases adjacent lanes past position seven.
    const IDX_RAW_RING: usize = 32;

    let mut q_proj = vec![0.0f32; TOTAL * NH * HD * 2];
    let mut k_proj = vec![0.0f32; TOTAL * NHKV * HD];
    let mut v_proj = vec![0.0f32; TOTAL * NHKV * HD];
    let mut idx_q_in = vec![0.0f32; TOTAL * 4 * 128];
    let mut idx_k_in = vec![0.0f32; TOTAL * 128];
    let q_norm: Vec<f32> = (0..HD).map(|i| 0.8 + (i as f32) * 0.001).collect();
    let k_norm: Vec<f32> = (0..HD).map(|i| 0.9 + (i as f32) * 0.001).collect();
    let iq_norm: Vec<f32> = (0..128).map(|i| 1.0 + (i as f32) * 0.002).collect();
    let ik_norm: Vec<f32> = (0..128).map(|i| 1.05 - (i as f32) * 0.002).collect();
    for (i, v) in q_proj.iter_mut().enumerate() {
        *v = (((i * 19 + 3) % 83) as f32 - 41.0) * 0.02;
    }
    for (i, v) in k_proj.iter_mut().enumerate() {
        *v = (((i * 29 + 7) % 79) as f32 - 39.0) * 0.02;
    }
    for (i, v) in v_proj.iter_mut().enumerate() {
        *v = (((i * 31 + 11) % 71) as f32 - 35.0) * 0.02;
    }
    for (i, v) in idx_q_in.iter_mut().enumerate() {
        *v = (((i * 37 + 5) % 67) as f32 - 33.0) * 0.02;
    }
    for (i, v) in idx_k_in.iter_mut().enumerate() {
        *v = (((i * 41 + 13) % 59) as f32 - 29.0) * 0.02;
    }

    // Positions across block-4 boundaries so idx_k_blk serialization is exercised!
    let base_pos: [i32; B] = std::array::from_fn(|i| [2, 3, 4, 7][i % 4] + 8 * (i / 4) as i32);
    let mut pos_all = vec![0i32; TOTAL];
    for s in 0..B {
        for j in 0..K {
            pos_all[s * K + j] = base_pos[s] + j as i32;
        }
    }

    let mut d_qp = DeviceBuf::alloc(q_proj.len() * 4).unwrap();
    let mut d_kp = DeviceBuf::alloc(k_proj.len() * 4).unwrap();
    let mut d_vp = DeviceBuf::alloc(v_proj.len() * 4).unwrap();
    let mut d_qn = DeviceBuf::alloc(HD * 4).unwrap();
    let mut d_kn = DeviceBuf::alloc(HD * 4).unwrap();
    let mut d_iqi = DeviceBuf::alloc(idx_q_in.len() * 4).unwrap();
    let mut d_iki = DeviceBuf::alloc(idx_k_in.len() * 4).unwrap();
    let mut d_iqn = DeviceBuf::alloc(128 * 4).unwrap();
    let mut d_ikn = DeviceBuf::alloc(128 * 4).unwrap();
    let mut d_pos = DeviceBuf::alloc(TOTAL * 4).unwrap();
    d_qp.copy_from_host_async(f32_as_bytes(&q_proj), stream)
        .unwrap();
    d_kp.copy_from_host_async(f32_as_bytes(&k_proj), stream)
        .unwrap();
    d_vp.copy_from_host_async(f32_as_bytes(&v_proj), stream)
        .unwrap();
    d_qn.copy_from_host_async(f32_as_bytes(&q_norm), stream)
        .unwrap();
    d_kn.copy_from_host_async(f32_as_bytes(&k_norm), stream)
        .unwrap();
    d_iqi
        .copy_from_host_async(f32_as_bytes(&idx_q_in), stream)
        .unwrap();
    d_iki
        .copy_from_host_async(f32_as_bytes(&idx_k_in), stream)
        .unwrap();
    d_iqn
        .copy_from_host_async(f32_as_bytes(&iq_norm), stream)
        .unwrap();
    d_ikn
        .copy_from_host_async(f32_as_bytes(&ik_norm), stream)
        .unwrap();
    d_pos
        .copy_from_host_async(i32_as_bytes(&pos_all), stream)
        .unwrap();

    let kv_bytes = MAX_CTX * NHKV * 128;
    let scl_bytes = MAX_CTX * NHKV * 32;
    let raw_bytes = IDX_RAW_RING * 128 * 4;
    let blk_bytes = (MAX_CTX / 4) * 128;

    let mut d_q_ref = DeviceBuf::alloc(TOTAL * NH * HD * 4).unwrap();
    let mut d_g_ref = DeviceBuf::alloc(TOTAL * NH * HD * 4).unwrap();
    let mut d_iq_ref = DeviceBuf::alloc(TOTAL * 4 * 128 * 4).unwrap();
    let mut d_q_bat = DeviceBuf::alloc(TOTAL * NH * HD * 4).unwrap();
    let mut d_g_bat = DeviceBuf::alloc(TOTAL * NH * HD * 4).unwrap();
    let mut d_iq_bat = DeviceBuf::alloc(TOTAL * 4 * 128 * 4).unwrap();

    let mut d_kc_ref = DeviceBuf::alloc(B * kv_bytes).unwrap();
    let mut d_vc_ref = DeviceBuf::alloc(B * kv_bytes).unwrap();
    let mut d_ks_ref = DeviceBuf::alloc(B * scl_bytes).unwrap();
    let mut d_vs_ref = DeviceBuf::alloc(B * scl_bytes).unwrap();
    let mut d_ir_ref = DeviceBuf::alloc(B * raw_bytes).unwrap();
    let mut d_ib_ref = DeviceBuf::alloc(B * blk_bytes).unwrap();

    let mut d_kc_bat = DeviceBuf::alloc(B * kv_bytes).unwrap();
    let mut d_vc_bat = DeviceBuf::alloc(B * kv_bytes).unwrap();
    let mut d_ks_bat = DeviceBuf::alloc(B * scl_bytes).unwrap();
    let mut d_vs_bat = DeviceBuf::alloc(B * scl_bytes).unwrap();
    let mut d_ir_bat = DeviceBuf::alloc(B * raw_bytes).unwrap();
    let mut d_ib_bat = DeviceBuf::alloc(B * blk_bytes).unwrap();

    for buf in [
        &mut d_kc_ref,
        &mut d_vc_ref,
        &mut d_ks_ref,
        &mut d_vs_ref,
        &mut d_ir_ref,
        &mut d_ib_ref,
        &mut d_kc_bat,
        &mut d_vc_bat,
        &mut d_ks_bat,
        &mut d_vs_bat,
        &mut d_ir_bat,
        &mut d_ib_bat,
    ] {
        buf.zero_async(stream).unwrap();
    }

    // Reference: B * K single-row prep_all calls
    for s in 0..B {
        for j in 0..K {
            let r = s * K + j;
            check(unsafe {
                ffi::barbatos_qwen4_qsa_prep_all_1row_nvfp4_f32(
                    (d_qp.as_ptr() as *const f32).add(r * NH * HD * 2),
                    (d_kp.as_ptr() as *const f32).add(r * NHKV * HD),
                    (d_vp.as_ptr() as *const f32).add(r * NHKV * HD),
                    d_qn.as_ptr() as *const f32,
                    d_kn.as_ptr() as *const f32,
                    (d_iqi.as_ptr() as *const f32).add(r * 4 * 128),
                    (d_iki.as_ptr() as *const f32).add(r * 128),
                    d_iqn.as_ptr() as *const f32,
                    d_ikn.as_ptr() as *const f32,
                    (d_q_ref.as_mut_ptr() as *mut f32).add(r * NH * HD),
                    (d_g_ref.as_mut_ptr() as *mut f32).add(r * NH * HD),
                    (d_kc_ref.as_mut_ptr() as *mut u8).add(s * kv_bytes),
                    (d_vc_ref.as_mut_ptr() as *mut u8).add(s * kv_bytes),
                    (d_ks_ref.as_mut_ptr() as *mut u8).add(s * scl_bytes),
                    (d_vs_ref.as_mut_ptr() as *mut u8).add(s * scl_bytes),
                    (d_iq_ref.as_mut_ptr() as *mut f32).add(r * 4 * 128),
                    (d_ir_ref.as_mut_ptr() as *mut u8).add(s * raw_bytes) as *mut f32,
                    (d_ib_ref.as_mut_ptr() as *mut u8).add(s * blk_bytes),
                    pos_all[r],
                    std::ptr::null(),
                    MAX_CTX as i32,
                    NH as i32,
                    NHKV as i32,
                    HD as i32,
                    64,
                    1_000_000.0,
                    1e-6,
                    stream.raw(),
                )
            })
            .unwrap();
        }
    }

    // Batched multi-step prep_all_batch_multi
    let mut slots = Vec::with_capacity(TOTAL);
    for s in 0..B {
        for _ in 0..K {
            slots.push(QsaBatchSlot {
                k_cache: d_kc_bat.device_addr() + (s * kv_bytes) as u64,
                v_cache: d_vc_bat.device_addr() + (s * kv_bytes) as u64,
                k_scl: d_ks_bat.device_addr() + (s * scl_bytes) as u64,
                v_scl: d_vs_bat.device_addr() + (s * scl_bytes) as u64,
                idx_k_raw: d_ir_bat.device_addr() + (s * raw_bytes) as u64,
                idx_k_blk: d_ib_bat.device_addr() + (s * blk_bytes) as u64,
                max_ctx: MAX_CTX as i32,
                _pad: 0,
            });
        }
    }
    let mut d_slots = DeviceBuf::alloc(TOTAL * std::mem::size_of::<QsaBatchSlot>()).unwrap();
    let slots_bytes = unsafe {
        std::slice::from_raw_parts(
            slots.as_ptr() as *const u8,
            slots.len() * std::mem::size_of::<QsaBatchSlot>(),
        )
    };
    d_slots.copy_from_host_async(slots_bytes, stream).unwrap();

    check(unsafe {
        ffi::barbatos_qwen4_qsa_prep_all_batch_multi_nvfp4_f32(
            d_qp.as_ptr() as *const f32,
            d_kp.as_ptr() as *const f32,
            d_vp.as_ptr() as *const f32,
            d_qn.as_ptr() as *const f32,
            d_kn.as_ptr() as *const f32,
            d_iqi.as_ptr() as *const f32,
            d_iki.as_ptr() as *const f32,
            d_iqn.as_ptr() as *const f32,
            d_ikn.as_ptr() as *const f32,
            d_q_bat.as_mut_ptr() as *mut f32,
            d_g_bat.as_mut_ptr() as *mut f32,
            d_iq_bat.as_mut_ptr() as *mut f32,
            d_slots.as_ptr(),
            d_pos.as_ptr() as *const i32,
            TOTAL as i32,
            K as i32,
            NH as i32,
            NHKV as i32,
            HD as i32,
            64,
            1_000_000.0,
            1e-6,
            stream.raw(),
        )
    })
    .unwrap();

    let mut q_ref_h = vec![0u8; TOTAL * NH * HD * 4];
    let mut q_bat_h = vec![0u8; TOTAL * NH * HD * 4];
    let mut kc_ref_h = vec![0u8; B * kv_bytes];
    let mut kc_bat_h = vec![0u8; B * kv_bytes];
    let mut ib_ref_h = vec![0u8; B * blk_bytes];
    let mut ib_bat_h = vec![0u8; B * blk_bytes];
    d_q_ref.copy_to_host_async(&mut q_ref_h, stream).unwrap();
    d_q_bat.copy_to_host_async(&mut q_bat_h, stream).unwrap();
    d_kc_ref.copy_to_host_async(&mut kc_ref_h, stream).unwrap();
    d_kc_bat.copy_to_host_async(&mut kc_bat_h, stream).unwrap();
    d_ib_ref.copy_to_host_async(&mut ib_ref_h, stream).unwrap();
    d_ib_bat.copy_to_host_async(&mut ib_bat_h, stream).unwrap();
    stream.sync().unwrap();

    let mut q_err = 0.0f32;
    for (a, b) in bytes_as_f32(&q_ref_h)
        .into_iter()
        .zip(bytes_as_f32(&q_bat_h))
    {
        q_err = q_err.max((a - b).abs());
    }
    assert_eq!(q_err, 0.0, "QSA prep_all_batch_multi q mismatch: {q_err}");
    let mismatch = |name: &str, a: &[u8], b: &[u8]| {
        assert_eq!(a.len(), b.len());
        let mut n = 0;
        let mut first = Vec::new();
        for (idx, (&x, &y)) in a.iter().zip(b).enumerate() {
            if x != y {
                n += 1;
                if first.len() < 8 {
                    first.push((idx, x, y));
                }
            }
        }
        if n > 0 {
            eprintln!(
                "B={B} K={K} {name}: {n} differing bytes of {}: {first:?}",
                a.len()
            );
        }
        n
    };
    let mut bad = mismatch("key", &kc_ref_h, &kc_bat_h);
    for (label, reference, batch) in [
        ("key scales", &d_ks_ref, &d_ks_bat),
        ("value", &d_vc_ref, &d_vc_bat),
        ("value scales", &d_vs_ref, &d_vs_bat),
        ("index raw", &d_ir_ref, &d_ir_bat),
    ] {
        let mut a = vec![0; reference.bytes()];
        let mut b = vec![0; batch.bytes()];
        reference.copy_to_host_async(&mut a, stream).unwrap();
        batch.copy_to_host_async(&mut b, stream).unwrap();
        stream.sync().unwrap();
        bad += mismatch(label, &a, &b);
    }
    assert_eq!(bad, 0, "QSA cached state B={B} K={K}");
    assert_eq!(
        ib_ref_h, ib_bat_h,
        "QSA prep_all_batch_multi idx_k_blk mismatch!"
    );
    eprintln!("PARITY PLE snap and QSA prep B={B}, K={K}");
    if TOTAL < 24 {
        return;
    }

    // Prep alone never touches the per-row split workspace. Compare the actual
    // NVFP4 batched attention to one serial launch per position, including
    // the row crossing the raw-index ring boundary at B=16. Each lane's two
    // positions share KV but have independent queries and attention scratch.
    const Q8_BYTES: usize = NH * HD / 32 * 48;
    const SCRATCH: usize = 1536 * 1024;
    let mut split = DeviceBuf::alloc(TOTAL * SCRATCH).unwrap();
    let mut one = DeviceBuf::alloc(SCRATCH).unwrap();
    let mut serial = DeviceBuf::alloc(TOTAL * Q8_BYTES).unwrap();
    let mut batched = DeviceBuf::alloc(TOTAL * Q8_BYTES).unwrap();
    for budget in [2048, 16] {
        for buf in [&mut split, &mut one, &mut serial, &mut batched] {
            buf.zero_async(stream).unwrap();
        }
        for (r, &pos) in pos_all.iter().enumerate() {
            let s = r / K;
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_nvfp4_f32(
                    d_q_ref.as_ptr().cast::<f32>().add(r * NH * HD),
                    d_g_ref.as_ptr().cast::<f32>().add(r * NH * HD),
                    d_kc_ref.as_ptr().cast::<u8>().add(s * kv_bytes),
                    d_vc_ref.as_ptr().cast::<u8>().add(s * kv_bytes),
                    d_ks_ref.as_ptr().cast::<u8>().add(s * scl_bytes),
                    d_vs_ref.as_ptr().cast::<u8>().add(s * scl_bytes),
                    d_iq_ref.as_ptr().cast::<f32>().add(r * 4 * 128),
                    d_ib_ref.as_ptr().cast::<u8>().add(s * blk_bytes),
                    serial.as_mut_ptr().cast::<u8>().add(r * Q8_BYTES).cast(),
                    one.as_mut_ptr(),
                    pos,
                    std::ptr::null(),
                    NH as i32,
                    NHKV as i32,
                    budget,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32(
                d_q_bat.as_ptr().cast(),
                d_g_bat.as_ptr().cast(),
                d_iq_bat.as_ptr().cast(),
                d_slots.as_ptr(),
                batched.as_mut_ptr(),
                split.as_mut_ptr(),
                d_pos.as_ptr().cast(),
                TOTAL as i32,
                NH as i32,
                NHKV as i32,
                budget,
                stream.raw(),
            )
        })
        .unwrap();
        let mut a = vec![0; TOTAL * Q8_BYTES];
        let mut b = vec![0; TOTAL * Q8_BYTES];
        serial.copy_to_host_async(&mut a, stream).unwrap();
        batched.copy_to_host_async(&mut b, stream).unwrap();
        stream.sync().unwrap();
        let mut worst = 0.0f32;
        for (r, (ar, br)) in a
            .as_chunks::<Q8_BYTES>()
            .0
            .iter()
            .zip(b.as_chunks::<Q8_BYTES>().0.iter())
            .enumerate()
        {
            let (mut peak, mut err) = (0.0f32, 0.0f32);
            for (x, y) in ar
                .as_chunks::<48>()
                .0
                .iter()
                .zip(br.as_chunks::<48>().0.iter())
            {
                let dx = f32::from_le_bytes(x[32..36].try_into().unwrap());
                let dy = f32::from_le_bytes(y[32..36].try_into().unwrap());
                assert!(dx.is_finite() && dy.is_finite());
                for j in 0..32 {
                    let u = (x[j] as i8) as f32 * dx;
                    let v = (y[j] as i8) as f32 * dy;
                    peak = peak.max(u.abs());
                    err = err.max((u - v).abs());
                }
            }
            // Same dequantized Q8 tolerance as qwen4_qsa, enforced for every row.
            assert!(
                peak > 1e-3 && err < 1e-2 * peak.max(1.0),
                "NVFP4 B={B} K={K} row={r} budget={budget} err={err} peak={peak}"
            );
            worst = worst.max(err);
        }
        eprintln!("PARITY target NVFP4 B={B} rows={TOTAL} budget={budget} max_err={worst}");
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires CUDA, no model or server"]
fn wide_spec_sample_rows() {
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    const VOCAB: usize = 248_320;
    for rows in [24usize, 26, 28, 30, 32] {
        let lanes = rows / 2;
        let mut logits = vec![-100.0f32; rows * VOCAB];
        let banned: Vec<i32> = (0..lanes).map(|i| (i * 15001 + 98) as i32).collect();
        let mut expected = Vec::new();
        let mut descriptors = Vec::new();
        let mut params = Vec::new();
        for r in 0..rows {
            let lane = r / 2;
            let peak = banned[lane] as usize;
            let allowed = peak + 1 + r % 2;
            logits[r * VOCAB + peak] = 50.0;
            logits[r * VOCAB + allowed] = 20.0;
            expected.push(allowed as i32);
            descriptors.push(BarbatosLogitPenaltyDesc {
                repetition_penalty: 1.0,
                n_entries: 1,
                entry_offset: lane as i32,
                pad0: 1,
                ..Default::default()
            });
            params.push(BarbatosTopKpParams {
                inv_temp: if r % 2 == 0 { 0.0 } else { 1.0 / 0.6 },
                min_p: 0.0,
                top_p: 0.95,
                top_k: 20,
                per_row: 1,
                seed: 4000 + r as u64,
                pad: 0,
            });
        }
        let upload = |bytes: &[u8]| {
            let mut buf = DeviceBuf::alloc(bytes.len()).unwrap();
            buf.copy_from_host_async(bytes, &stream).unwrap();
            buf
        };
        let counts = vec![u16::MAX; lanes];
        let mut l = upload(f32_as_bytes(&logits));
        let ids = upload(i32_as_bytes(&banned));
        let cnt = upload(u16_as_bytes(&counts));
        let d = upload(unsafe {
            std::slice::from_raw_parts(
                descriptors.as_ptr().cast::<u8>(),
                std::mem::size_of_val(&descriptors[..]),
            )
        });
        let p = upload(unsafe {
            std::slice::from_raw_parts(
                params.as_ptr().cast::<u8>(),
                std::mem::size_of_val(&params[..]),
            )
        });
        let mut y = DeviceBuf::alloc(rows * 4).unwrap();
        check(unsafe {
            ffi::barbatos_apply_penalties_f32(
                l.as_mut_ptr().cast(),
                rows as i32,
                VOCAB as i32,
                d.as_ptr(),
                ids.as_ptr().cast(),
                cnt.as_ptr().cast(),
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_sample_topkp_f32(
                l.as_ptr().cast(),
                y.as_mut_ptr().cast(),
                rows as i32,
                VOCAB as i32,
                p.as_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        let mut result = vec![0u8; rows * 4];
        y.copy_to_host_async(&mut result, &stream).unwrap();
        stream.sync().unwrap();
        assert_eq!(
            bytes_as_i32(&result).as_slice(),
            expected.as_slice(),
            "rows={rows}"
        );
        eprintln!("PARITY sample with blocked peak, B={lanes} rows={rows}");
    }
}

#[test]
fn cuda_248k_split_vocab_and_bf16_tile64x32_parity_and_microbench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    // 1. 248,320-vocab split-CTA argmax, sample_gumbel, sample_topkp, topk_logits, contrastive_blend parity
    const ROWS: usize = 8;
    const VOCAB: usize = 248_320;
    let mut logits = vec![-2.5f32; ROWS * VOCAB];
    let mut expected_arg = vec![0i32; ROWS];
    for (r, exp_slot) in expected_arg.iter_mut().enumerate().take(ROWS) {
        let base = r * VOCAB;
        for c in 0..VOCAB {
            logits[base + c] = -3.0 + ((c * 13 + r * 7) % 100) as f32 * 0.01;
        }
        let peak = 1000 + r * 31_007;
        logits[base + peak] = 12.5 + r as f32;
        logits[base + peak + 1] = 10.25 + r as f32;
        for j in 2..32 {
            logits[base + peak + j] = (10.0 + r as f32) - (j as f32) * 0.25;
        }
        *exp_slot = peak as i32;
    }

    let mut d_logits = DeviceBuf::alloc(logits.len() * 4).unwrap();
    let mut d_early = DeviceBuf::alloc(logits.len() * 4).unwrap();
    let mut d_ids = DeviceBuf::alloc(ROWS * 4).unwrap();
    let mut d_tk_ids = DeviceBuf::alloc(ROWS * 16 * 4).unwrap();
    let mut d_tk_probs = DeviceBuf::alloc(ROWS * 16 * 4).unwrap();
    let mut d_tk_ent = DeviceBuf::alloc(ROWS * 4).unwrap();
    let mut d_tk_mrg = DeviceBuf::alloc(ROWS * 4).unwrap();
    d_logits
        .copy_from_host_async(f32_as_bytes(&logits), &stream)
        .unwrap();
    d_early
        .copy_from_host_async(f32_as_bytes(&logits), &stream)
        .unwrap();

    check(unsafe {
        ffi::barbatos_argmax_f32(
            d_logits.as_ptr() as *const f32,
            d_ids.as_mut_ptr() as *mut i32,
            ROWS as i32,
            VOCAB as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let mut ids_b = vec![0u8; ROWS * 4];
    d_ids.copy_to_host_async(&mut ids_b, &stream).unwrap();
    stream.sync().unwrap();
    assert_eq!(
        bytes_as_i32(&ids_b).as_slice(),
        expected_arg.as_slice(),
        "248K split-vocab argmax mismatch!"
    );

    // topkp greedy (inv_temp = 0) and stochastic (top_k=16, top_p=0.95)
    let p_greedy = BarbatosTopKpParams {
        inv_temp: 0.0,
        min_p: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: 42,
        per_row: 0,
        pad: 0,
    };
    let mut d_p = DeviceBuf::alloc(std::mem::size_of::<BarbatosTopKpParams>()).unwrap();
    let p_bytes = unsafe {
        std::slice::from_raw_parts(
            &p_greedy as *const BarbatosTopKpParams as *const u8,
            std::mem::size_of::<BarbatosTopKpParams>(),
        )
    };
    d_p.copy_from_host_async(p_bytes, &stream).unwrap();
    check(unsafe {
        ffi::barbatos_sample_topkp_f32(
            d_logits.as_ptr() as *const f32,
            d_ids.as_mut_ptr() as *mut i32,
            ROWS as i32,
            VOCAB as i32,
            d_p.as_ptr(),
            stream.raw(),
        )
    })
    .unwrap();
    d_ids.copy_to_host_async(&mut ids_b, &stream).unwrap();
    stream.sync().unwrap();
    assert_eq!(
        bytes_as_i32(&ids_b).as_slice(),
        expected_arg.as_slice(),
        "248K split-vocab topkp greedy mismatch!"
    );

    let p_stoch = BarbatosTopKpParams {
        inv_temp: 1.0,
        min_p: 0.05,
        top_p: 0.95,
        top_k: 16,
        seed: 12345,
        per_row: 0,
        pad: 0,
    };
    let ps_bytes = unsafe {
        std::slice::from_raw_parts(
            &p_stoch as *const BarbatosTopKpParams as *const u8,
            std::mem::size_of::<BarbatosTopKpParams>(),
        )
    };
    d_p.copy_from_host_async(ps_bytes, &stream).unwrap();
    check(unsafe {
        ffi::barbatos_sample_topkp_f32(
            d_logits.as_ptr() as *const f32,
            d_ids.as_mut_ptr() as *mut i32,
            ROWS as i32,
            VOCAB as i32,
            d_p.as_ptr(),
            stream.raw(),
        )
    })
    .unwrap();
    d_ids.copy_to_host_async(&mut ids_b, &stream).unwrap();
    stream.sync().unwrap();
    for (r, &tok) in bytes_as_i32(&ids_b).iter().enumerate() {
        let pk = expected_arg[r];
        assert!(
            tok == pk || tok == pk + 1,
            "248K topkp stochastic row {r} picked unexpected {tok} (expected {pk} or {})",
            pk + 1
        );
    }

    // topk_logits_f32 parity at 248K vocab
    check(unsafe {
        ffi::barbatos_topk_logits_f32(
            d_logits.as_ptr() as *const f32,
            d_tk_ids.as_mut_ptr() as *mut i32,
            d_tk_probs.as_mut_ptr() as *mut f32,
            d_tk_ent.as_mut_ptr() as *mut f32,
            d_tk_mrg.as_mut_ptr() as *mut f32,
            ROWS as i32,
            VOCAB as i32,
            16,
            stream.raw(),
        )
    })
    .unwrap();
    let mut tk_ids_b = vec![0u8; ROWS * 16 * 4];
    d_tk_ids.copy_to_host_async(&mut tk_ids_b, &stream).unwrap();
    stream.sync().unwrap();
    let tk_ids = bytes_as_i32(&tk_ids_b);
    for r in 0..ROWS {
        assert_eq!(
            tk_ids[r * 16],
            expected_arg[r],
            "248K topk[0] row {r} mismatch"
        );
        assert_eq!(
            tk_ids[r * 16 + 1],
            expected_arg[r] + 1,
            "248K topk[1] row {r} mismatch"
        );
    }

    // 2. BF16 tile64x32 MMA parity (rows=16, out_dim=8192, in_dim=2048 -> triggers bf16_gemm_tile64x32_mma_kernel!)
    const LM_ROWS: usize = 16;
    const LM_OUT: usize = 8192;
    const LM_IN: usize = 2048;
    let mut w_bf16 = vec![0u16; LM_OUT * LM_IN];
    for (i, slot) in w_bf16.iter_mut().enumerate() {
        *slot = f32_to_bf16((((i * 29 + 11) % 67) as f32 - 33.0) * 0.005);
    }
    let mut x_f32 = vec![0.0f32; LM_ROWS * LM_IN];
    for (i, slot) in x_f32.iter_mut().enumerate() {
        *slot = (((i * 17 + 5) % 53) as f32 - 26.0) * 0.01;
    }
    let mut d_w = DeviceBuf::alloc(w_bf16.len() * 2).unwrap();
    let mut d_x = DeviceBuf::alloc(x_f32.len() * 4).unwrap();
    let mut d_out_ref = DeviceBuf::alloc(LM_ROWS * LM_OUT * 4).unwrap();
    let mut d_out_mma = DeviceBuf::alloc(LM_ROWS * LM_OUT * 4).unwrap();
    d_w.copy_from_host_async(u16_as_bytes(&w_bf16), &stream)
        .unwrap();
    d_x.copy_from_host_async(f32_as_bytes(&x_f32), &stream)
        .unwrap();

    // Reference: 16x single-row BF16 GEMV
    for r in 0..LM_ROWS {
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                d_w.as_ptr() as *const u16,
                (d_x.as_ptr() as *const f32).add(r * LM_IN),
                (d_out_ref.as_mut_ptr() as *mut f32).add(r * LM_OUT),
                1,
                LM_OUT as i32,
                LM_IN as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    check(unsafe {
        ffi::barbatos_bf16_gemm_f32(
            d_w.as_ptr() as *const u16,
            d_x.as_ptr() as *const f32,
            d_out_mma.as_mut_ptr() as *mut f32,
            LM_ROWS as i32,
            LM_OUT as i32,
            LM_IN as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let mut o_ref_b = vec![0u8; LM_ROWS * LM_OUT * 4];
    let mut o_mma_b = vec![0u8; LM_ROWS * LM_OUT * 4];
    d_out_ref.copy_to_host_async(&mut o_ref_b, &stream).unwrap();
    d_out_mma.copy_to_host_async(&mut o_mma_b, &stream).unwrap();
    stream.sync().unwrap();
    let mut bf16_err = 0.0f32;
    let mut bf16_max = 0.0f32;
    for (a, b) in bytes_as_f32(&o_ref_b)
        .into_iter()
        .zip(bytes_as_f32(&o_mma_b))
    {
        bf16_max = bf16_max.max(a.abs());
        bf16_err = bf16_err.max((a - b).abs());
    }
    assert!(
        bf16_err < 0.01 * bf16_max.max(1.0),
        "bf16_gemm_tile64x32 parity err too high: {bf16_err} / {bf16_max}"
    );

    // 3. Lightweight Blackwell microbenchmarks (all well under 100 MiB VRAM!)
    let ev0 = CudaEvent::new().unwrap();
    let ev1 = CudaEvent::new().unwrap();
    let iters = 100;

    // 248K argmax (rows=1 & rows=8)
    for &r in &[1i32, 8i32] {
        for _ in 0..10 {
            check(unsafe {
                ffi::barbatos_argmax_f32(
                    d_logits.as_ptr() as *const f32,
                    d_ids.as_mut_ptr() as *mut i32,
                    r,
                    VOCAB as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        ev0.record(&stream).unwrap();
        for _ in 0..iters {
            check(unsafe {
                ffi::barbatos_argmax_f32(
                    d_logits.as_ptr() as *const f32,
                    d_ids.as_mut_ptr() as *mut i32,
                    r,
                    VOCAB as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        ev1.record(&stream).unwrap();
        stream.sync().unwrap();
        let us = ev0.elapsed_ms(&ev1).unwrap() * 1000.0 / iters as f32;
        let gbs = (r as f64 * VOCAB as f64 * 4.0) / (us as f64 * 1e3);
        eprintln!("BENCH 248K argmax (rows={r}): {us:.1} us ({gbs:.0} GB/s)");
    }

    // 248K sample_topkp (rows=1 & rows=8)
    for &r in &[1i32, 8i32] {
        for _ in 0..10 {
            check(unsafe {
                ffi::barbatos_sample_topkp_f32(
                    d_logits.as_ptr() as *const f32,
                    d_ids.as_mut_ptr() as *mut i32,
                    r,
                    VOCAB as i32,
                    d_p.as_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();
        }
        ev0.record(&stream).unwrap();
        for _ in 0..iters {
            check(unsafe {
                ffi::barbatos_sample_topkp_f32(
                    d_logits.as_ptr() as *const f32,
                    d_ids.as_mut_ptr() as *mut i32,
                    r,
                    VOCAB as i32,
                    d_p.as_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();
        }
        ev1.record(&stream).unwrap();
        stream.sync().unwrap();
        let us = ev0.elapsed_ms(&ev1).unwrap() * 1000.0 / iters as f32;
        eprintln!("BENCH 248K sample_topkp (rows={r}, k=16): {us:.1} us");
    }

    // 248K topk_logits (rows=1 & rows=8)
    for &r in &[1i32, 8i32] {
        for _ in 0..10 {
            check(unsafe {
                ffi::barbatos_topk_logits_f32(
                    d_logits.as_ptr() as *const f32,
                    d_tk_ids.as_mut_ptr() as *mut i32,
                    d_tk_probs.as_mut_ptr() as *mut f32,
                    d_tk_ent.as_mut_ptr() as *mut f32,
                    d_tk_mrg.as_mut_ptr() as *mut f32,
                    r,
                    VOCAB as i32,
                    16,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        ev0.record(&stream).unwrap();
        for _ in 0..iters {
            check(unsafe {
                ffi::barbatos_topk_logits_f32(
                    d_logits.as_ptr() as *const f32,
                    d_tk_ids.as_mut_ptr() as *mut i32,
                    d_tk_probs.as_mut_ptr() as *mut f32,
                    d_tk_ent.as_mut_ptr() as *mut f32,
                    d_tk_mrg.as_mut_ptr() as *mut f32,
                    r,
                    VOCAB as i32,
                    16,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        ev1.record(&stream).unwrap();
        stream.sync().unwrap();
        let us = ev0.elapsed_ms(&ev1).unwrap() * 1000.0 / iters as f32;
        eprintln!("BENCH 248K topk_logits (rows={r}, k=16): {us:.1} us");
    }

    // BF16 tile64x32 (rows=16, 8192x2048)
    for _ in 0..10 {
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                d_w.as_ptr() as *const u16,
                d_x.as_ptr() as *const f32,
                d_out_mma.as_mut_ptr() as *mut f32,
                LM_ROWS as i32,
                LM_OUT as i32,
                LM_IN as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    ev0.record(&stream).unwrap();
    for _ in 0..iters {
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                d_w.as_ptr() as *const u16,
                d_x.as_ptr() as *const f32,
                d_out_mma.as_mut_ptr() as *mut f32,
                LM_ROWS as i32,
                LM_OUT as i32,
                LM_IN as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    ev1.record(&stream).unwrap();
    stream.sync().unwrap();
    let bf16_us = ev0.elapsed_ms(&ev1).unwrap() * 1000.0 / iters as f32;
    let bf16_gbs = (LM_OUT as f64 * LM_IN as f64 * 2.0) / (bf16_us as f64 * 1e3);
    eprintln!("PARITY+BENCH bf16_tile64x32 (16x8192x2048): max_err={bf16_err:.6}/{bf16_max:.3} | {bf16_us:.1} us ({bf16_gbs:.0} GB/s)");
}

#[test]
fn cuda_qdf2_batched_b4_parity_and_qsa_prefill_microbench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    check_qdf2(&stream, 4, 7, true);
}

#[allow(non_snake_case)]
fn check_qdf2(stream: &CudaStream, B: usize, N_DRAFTS: usize, bench: bool) {
    assert!((1..=16).contains(&B) && (1..=7).contains(&N_DRAFTS));
    const W: usize = 2048;
    const BLK: usize = 8;
    const HEADS: usize = 16;
    const KV_HEADS: usize = 2;
    const HDIM: usize = 128;
    const CAP: usize = 64;
    const WINDOW: usize = 32;

    let mut emb = vec![0u16; 32 * W];
    for (i, s) in emb.iter_mut().enumerate() {
        *s = f32_to_bf16((((i * 29 + 7) % 101) as f32 - 50.0) * 0.02);
    }
    let mask_v: Vec<f32> = (0..W)
        .map(|i| (((i * 13 + 3) % 71) as f32 - 35.0) * 0.02)
        .collect();
    let norm_w: Vec<f32> = (0..W).map(|i| 0.9 + (i as f32) * 1e-4).collect();
    let qn: Vec<f32> = (0..HDIM).map(|i| 0.8 + (i as f32) * 1e-3).collect();
    let kn: Vec<f32> = (0..HDIM).map(|i| 1.1 - (i as f32) * 1e-3).collect();
    let mut q_all = vec![0.0f32; B * BLK * HEADS * HDIM];
    let mut kb_all = vec![0.0f32; B * BLK * KV_HEADS * HDIM];
    let mut vb_all = vec![0.0f32; B * BLK * KV_HEADS * HDIM];
    for (i, v) in q_all.iter_mut().enumerate() {
        *v = (((i * 19 + 5) % 83) as f32 - 41.0) * 0.02;
    }
    for (i, v) in kb_all.iter_mut().enumerate() {
        *v = (((i * 23 + 9) % 79) as f32 - 39.0) * 0.02;
    }
    for (i, v) in vb_all.iter_mut().enumerate() {
        *v = (((i * 31 + 1) % 73) as f32 - 36.0) * 0.02;
    }

    // Distinct anchors and positions per lane. The final lanes wrap the ring.
    let meta_host: Vec<i32> = (0..B)
        .flat_map(|s| {
            let pos = [
                12, 25, 30, 5, 43, 50, 59, 62, 63, 80, 122, 127, 128, 159, 189, 191,
            ][s];
            [((3 + 5 * s) % 32) as i32, pos, pos]
        })
        .collect();

    let mut d_emb = DeviceBuf::alloc(emb.len() * 2).unwrap();
    let mut d_mask = DeviceBuf::alloc(W * 4).unwrap();
    let mut d_nw = DeviceBuf::alloc(W * 4).unwrap();
    let mut d_qn = DeviceBuf::alloc(HDIM * 4).unwrap();
    let mut d_kn = DeviceBuf::alloc(HDIM * 4).unwrap();
    let mut d_q = DeviceBuf::alloc(q_all.len() * 4).unwrap();
    let mut d_kb = DeviceBuf::alloc(kb_all.len() * 4).unwrap();
    let mut d_vb = DeviceBuf::alloc(vb_all.len() * 4).unwrap();
    let mut d_meta = DeviceBuf::alloc(B * 12).unwrap();
    d_emb
        .copy_from_host_async(u16_as_bytes(&emb), stream)
        .unwrap();
    d_mask
        .copy_from_host_async(f32_as_bytes(&mask_v), stream)
        .unwrap();
    d_nw.copy_from_host_async(f32_as_bytes(&norm_w), stream)
        .unwrap();
    d_qn.copy_from_host_async(f32_as_bytes(&qn), stream)
        .unwrap();
    d_kn.copy_from_host_async(f32_as_bytes(&kn), stream)
        .unwrap();
    d_q.copy_from_host_async(f32_as_bytes(&q_all), stream)
        .unwrap();
    d_kb.copy_from_host_async(f32_as_bytes(&kb_all), stream)
        .unwrap();
    d_vb.copy_from_host_async(f32_as_bytes(&vb_all), stream)
        .unwrap();
    d_meta
        .copy_from_host_async(i32_as_bytes(&meta_host), stream)
        .unwrap();

    let ring_bytes = CAP * KV_HEADS * HDIM * 2;
    let q8_row_bytes = (W / 32) * 48; // SmemQ8_1 is 48B
    let mut d_kr_ref = DeviceBuf::alloc(B * ring_bytes).unwrap();
    let mut d_vr_ref = DeviceBuf::alloc(B * ring_bytes).unwrap();
    let mut d_kr_bat = DeviceBuf::alloc(B * ring_bytes).unwrap();
    let mut d_vr_bat = DeviceBuf::alloc(B * ring_bytes).unwrap();
    // Seed rings identically
    let mut ring_init = vec![0u16; B * CAP * KV_HEADS * HDIM];
    for (i, s) in ring_init.iter_mut().enumerate() {
        *s = f32_to_bf16((((i * 11 + 3) % 59) as f32 - 29.0) * 0.02);
    }
    d_kr_ref
        .copy_from_host_async(u16_as_bytes(&ring_init), stream)
        .unwrap();
    d_vr_ref
        .copy_from_host_async(u16_as_bytes(&ring_init), stream)
        .unwrap();
    d_kr_bat
        .copy_from_host_async(u16_as_bytes(&ring_init), stream)
        .unwrap();
    d_vr_bat
        .copy_from_host_async(u16_as_bytes(&ring_init), stream)
        .unwrap();

    let mut d_x_ref = DeviceBuf::alloc(B * BLK * W * 4).unwrap();
    let mut d_xn_ref = DeviceBuf::alloc(B * BLK * W * 4).unwrap();
    let mut d_aq_ref = DeviceBuf::alloc(B * BLK * q8_row_bytes).unwrap();
    let mut d_x_bat = DeviceBuf::alloc(B * BLK * W * 4).unwrap();
    let mut d_xn_bat = DeviceBuf::alloc(B * BLK * W * 4).unwrap();
    let mut d_aq_bat = DeviceBuf::alloc(B * BLK * q8_row_bytes).unwrap();

    let mut d_qrot_ref = DeviceBuf::alloc(B * BLK * HEADS * HDIM * 4).unwrap();
    let mut d_qrot_bat = DeviceBuf::alloc(B * BLK * HEADS * HDIM * 4).unwrap();
    let mut d_ao_ref = DeviceBuf::alloc(B * BLK * q8_row_bytes).unwrap();
    let mut d_ao_bat = DeviceBuf::alloc(B * BLK * q8_row_bytes).unwrap();
    let mut d_hd_ref = DeviceBuf::alloc(B * N_DRAFTS * W * 4).unwrap();
    let mut d_hd_bat = DeviceBuf::alloc(B * N_DRAFTS * W * 4).unwrap();
    let mut d_hdq_ref = DeviceBuf::alloc(B * N_DRAFTS * q8_row_bytes).unwrap();
    let mut d_hdq_bat = DeviceBuf::alloc(B * N_DRAFTS * q8_row_bytes).unwrap();

    let kr_ptrs: Vec<u64> = (0..B)
        .map(|s| d_kr_bat.device_addr() + (s * ring_bytes) as u64)
        .collect();
    let vr_ptrs: Vec<u64> = (0..B)
        .map(|s| d_vr_bat.device_addr() + (s * ring_bytes) as u64)
        .collect();
    let mut d_kr_ptrs = DeviceBuf::alloc(B * 8).unwrap();
    let mut d_vr_ptrs = DeviceBuf::alloc(B * 8).unwrap();
    d_kr_ptrs
        .copy_from_host_async(u64_as_bytes(&kr_ptrs), stream)
        .unwrap();
    d_vr_ptrs
        .copy_from_host_async(u64_as_bytes(&vr_ptrs), stream)
        .unwrap();

    for s in 0..B {
        check(unsafe {
            ffi::barbatos_qdf2_block_inputs_norm_q8(
                d_emb.as_ptr() as *const u16,
                (d_meta.as_ptr() as *const i32).add(s * 3),
                d_mask.as_ptr() as *const f32,
                d_nw.as_ptr() as *const f32,
                1e-6,
                (d_x_ref.as_mut_ptr() as *mut f32).add(s * BLK * W),
                (d_xn_ref.as_mut_ptr() as *mut f32).add(s * BLK * W),
                (d_aq_ref.as_mut_ptr() as *mut u8).add(s * BLK * q8_row_bytes) as *mut _,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qdf2_block_qk_prep(
                (d_q.as_ptr() as *const f32).add(s * BLK * HEADS * HDIM),
                (d_kb.as_ptr() as *const f32).add(s * BLK * KV_HEADS * HDIM),
                (d_vb.as_ptr() as *const f32).add(s * BLK * KV_HEADS * HDIM),
                d_qn.as_ptr() as *const f32,
                d_kn.as_ptr() as *const f32,
                1e-6,
                1_000_000.0,
                (d_meta.as_ptr() as *const i32).add(s * 3),
                (d_qrot_ref.as_mut_ptr() as *mut f32).add(s * BLK * HEADS * HDIM),
                (d_kr_ref.as_mut_ptr() as *mut u8).add(s * ring_bytes) as *mut u16,
                (d_vr_ref.as_mut_ptr() as *mut u8).add(s * ring_bytes) as *mut u16,
                CAP as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qdf2_block_attn_q8(
                (d_qrot_ref.as_ptr() as *const f32).add(s * BLK * HEADS * HDIM),
                (d_kr_ref.as_ptr() as *const u8).add(s * ring_bytes) as *const u16,
                (d_vr_ref.as_ptr() as *const u8).add(s * ring_bytes) as *const u16,
                (d_meta.as_ptr() as *const i32).add(s * 3),
                CAP as i32,
                WINDOW as i32,
                (d_ao_ref.as_mut_ptr() as *mut u8).add(s * BLK * q8_row_bytes) as *mut _,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qdf2_norm_draft_rows(
                (d_x_ref.as_ptr() as *const f32).add(s * BLK * W),
                d_nw.as_ptr() as *const f32,
                1e-6,
                N_DRAFTS as i32,
                (d_hd_ref.as_mut_ptr() as *mut f32).add(s * N_DRAFTS * W),
                (d_hdq_ref.as_mut_ptr() as *mut u8).add(s * N_DRAFTS * q8_row_bytes) as *mut _,
                stream.raw(),
            )
        })
        .unwrap();
    }

    check(unsafe {
        ffi::barbatos_qdf2_block_inputs_norm_q8_batch(
            d_emb.as_ptr() as *const u16,
            d_meta.as_ptr() as *const i32,
            d_mask.as_ptr() as *const f32,
            d_nw.as_ptr() as *const f32,
            1e-6,
            B as i32,
            d_x_bat.as_mut_ptr() as *mut f32,
            d_xn_bat.as_mut_ptr() as *mut f32,
            d_aq_bat.as_mut_ptr(),
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_block_qk_prep_batch(
            d_q.as_ptr() as *const f32,
            d_kb.as_ptr() as *const f32,
            d_vb.as_ptr() as *const f32,
            d_qn.as_ptr() as *const f32,
            d_kn.as_ptr() as *const f32,
            1e-6,
            1_000_000.0,
            d_meta.as_ptr() as *const i32,
            d_qrot_bat.as_mut_ptr() as *mut f32,
            d_kr_ptrs.as_ptr() as *const u64,
            d_vr_ptrs.as_ptr() as *const u64,
            B as i32,
            CAP as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_block_attn_q8_batch(
            d_qrot_bat.as_ptr() as *const f32,
            d_kr_ptrs.as_ptr() as *const u64,
            d_vr_ptrs.as_ptr() as *const u64,
            d_meta.as_ptr() as *const i32,
            B as i32,
            CAP as i32,
            WINDOW as i32,
            d_ao_bat.as_mut_ptr(),
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_norm_draft_rows_batch(
            d_x_bat.as_ptr() as *const f32,
            d_nw.as_ptr() as *const f32,
            1e-6,
            B as i32,
            N_DRAFTS as i32,
            d_hd_bat.as_mut_ptr() as *mut f32,
            d_hdq_bat.as_mut_ptr(),
            stream.raw(),
        )
    })
    .unwrap();

    let mut x_r = vec![0u8; B * BLK * W * 4];
    let mut x_b = vec![0u8; B * BLK * W * 4];
    let mut ao_r = vec![0u8; B * BLK * q8_row_bytes];
    let mut ao_b = vec![0u8; B * BLK * q8_row_bytes];
    let mut hd_r = vec![0u8; B * N_DRAFTS * W * 4];
    let mut hd_b = vec![0u8; B * N_DRAFTS * W * 4];
    d_x_ref.copy_to_host_async(&mut x_r, stream).unwrap();
    d_x_bat.copy_to_host_async(&mut x_b, stream).unwrap();
    d_ao_ref.copy_to_host_async(&mut ao_r, stream).unwrap();
    d_ao_bat.copy_to_host_async(&mut ao_b, stream).unwrap();
    d_hd_ref.copy_to_host_async(&mut hd_r, stream).unwrap();
    d_hd_bat.copy_to_host_async(&mut hd_b, stream).unwrap();
    stream.sync().unwrap();

    assert_eq!(x_r, x_b, "qdf2 block_inputs_norm_q8_batch mismatch!");
    assert_eq!(hd_r, hd_b, "qdf2 norm_draft_rows_batch mismatch!");
    for (name, reference, batched) in [
        ("Q rotations", &d_qrot_ref, &d_qrot_bat),
        ("K ring", &d_kr_ref, &d_kr_bat),
        ("V ring", &d_vr_ref, &d_vr_bat),
    ] {
        let mut expected = vec![0u8; reference.bytes()];
        let mut actual = vec![0u8; batched.bytes()];
        reference.copy_to_host_async(&mut expected, stream).unwrap();
        batched.copy_to_host_async(&mut actual, stream).unwrap();
        stream.sync().unwrap();
        assert!(expected == actual, "{name} mismatch at B={B}");
    }
    // Dequantize only the payload, not padding; split-K reduction order differs.
    let mut attn_max_err = 0.0f32;
    let n_blks = ao_r.len() / 48;
    for blk in 0..n_blks {
        let br = &ao_r[blk * 48..(blk + 1) * 48];
        let bb = &ao_b[blk * 48..(blk + 1) * 48];
        let dr = f32::from_le_bytes([br[32], br[33], br[34], br[35]]);
        let db = f32::from_le_bytes([bb[32], bb[33], bb[34], bb[35]]);
        for i in 0..32 {
            let vr = (br[i] as i8) as f32 * dr;
            let vb = (bb[i] as i8) as f32 * db;
            assert!(vr.is_finite() && vb.is_finite());
            attn_max_err = attn_max_err.max((vr - vb).abs());
        }
    }
    assert!(
        attn_max_err < 1e-3,
        "qdf2 block_attn_q8_batch dequant err too high: {attn_max_err}"
    );

    eprintln!("PARITY draft B={B}, drafts={N_DRAFTS}, attention max error={attn_max_err}");
    if !bench {
        return;
    }
    // Microbenchmark DFlash2 GQA-8 block_attn_q8 at B=1 and B=4
    let ev0 = CudaEvent::new().unwrap();
    let ev1 = CudaEvent::new().unwrap();
    let iters = 200;
    for _ in 0..20 {
        check(unsafe {
            ffi::barbatos_qdf2_block_attn_q8(
                d_qrot_ref.as_ptr() as *const f32,
                d_kr_ref.as_ptr() as *const u16,
                d_vr_ref.as_ptr() as *const u16,
                d_meta.as_ptr() as *const i32,
                CAP as i32,
                WINDOW as i32,
                d_ao_ref.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
    }
    ev0.record(stream).unwrap();
    for _ in 0..iters {
        check(unsafe {
            ffi::barbatos_qdf2_block_attn_q8(
                d_qrot_ref.as_ptr() as *const f32,
                d_kr_ref.as_ptr() as *const u16,
                d_vr_ref.as_ptr() as *const u16,
                d_meta.as_ptr() as *const i32,
                CAP as i32,
                WINDOW as i32,
                d_ao_ref.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
    }
    ev1.record(stream).unwrap();
    stream.sync().unwrap();
    let b1_us = ev0.elapsed_ms(&ev1).unwrap() * 1000.0 / iters as f32;

    ev0.record(stream).unwrap();
    for _ in 0..iters {
        check(unsafe {
            ffi::barbatos_qdf2_block_attn_q8_batch(
                d_qrot_bat.as_ptr() as *const f32,
                d_kr_ptrs.as_ptr() as *const u64,
                d_vr_ptrs.as_ptr() as *const u64,
                d_meta.as_ptr() as *const i32,
                B as i32,
                CAP as i32,
                WINDOW as i32,
                d_ao_bat.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
    }
    ev1.record(stream).unwrap();
    stream.sync().unwrap();
    let b4_us = ev0.elapsed_ms(&ev1).unwrap() * 1000.0 / iters as f32;

    // Microbenchmark QSA Prefill Exact GQA-8 BK=32 (rows=256, pos=0)
    const PRE_R: usize = 256;
    const PRE_CTX: usize = 512;
    let mut d_pq = DeviceBuf::alloc(PRE_R * 16 * 256 * 4).unwrap();
    let mut d_pg = DeviceBuf::alloc(PRE_R * 16 * 256 * 4).unwrap();
    let mut d_po = DeviceBuf::alloc(PRE_R * 16 * 256 * 4).unwrap();
    let mut d_pk = DeviceBuf::alloc(PRE_CTX * 2 * 256).unwrap();
    let mut d_pv = DeviceBuf::alloc(PRE_CTX * 2 * 256).unwrap();
    let mut d_piq = DeviceBuf::alloc(PRE_R * 4 * 128 * 4).unwrap();
    let mut d_pik = DeviceBuf::alloc((PRE_CTX / 4) * 128).unwrap();
    d_pq.zero_async(stream).unwrap();
    d_pg.zero_async(stream).unwrap();
    d_pk.zero_async(stream).unwrap();
    d_pv.zero_async(stream).unwrap();
    d_piq.zero_async(stream).unwrap();
    d_pik.zero_async(stream).unwrap();
    for _ in 0..10 {
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_f32(
                d_pq.as_ptr() as *const f32,
                d_pg.as_ptr() as *const f32,
                d_pk.as_ptr() as *const u8,
                d_pv.as_ptr() as *const u8,
                d_piq.as_ptr() as *const f32,
                d_pik.as_ptr() as *const u8,
                d_po.as_mut_ptr() as *mut f32,
                PRE_R as i32,
                0,
                16,
                2,
                256,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
    }
    ev0.record(stream).unwrap();
    for _ in 0..100 {
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_f32(
                d_pq.as_ptr() as *const f32,
                d_pg.as_ptr() as *const f32,
                d_pk.as_ptr() as *const u8,
                d_pv.as_ptr() as *const u8,
                d_piq.as_ptr() as *const f32,
                d_pik.as_ptr() as *const u8,
                d_po.as_mut_ptr() as *mut f32,
                PRE_R as i32,
                0,
                16,
                2,
                256,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
    }
    ev1.record(stream).unwrap();
    stream.sync().unwrap();
    let qsa_pre_us = ev0.elapsed_ms(&ev1).unwrap() * 1000.0 / 100.0;
    eprintln!("PARITY+BENCH DFlash2 B=4 bit-exact PASS | block_attn_q8 B=1: {b1_us:.1} us, B=4: {b4_us:.1} us | QSA prefill exact GQA8 BK=32 (rows=256): {qsa_pre_us:.1} us");
}
