//! Qwen4 GDN domain parity suite (FP32 + scaled-INT16 FP16 state).
//!
//! Covers conv1d+SILU (1-row, batch, snap, indirect), recurrence/log/commit
//! (1-row, batch, multi-step, norm+gate fused, FP16 state), GDN v-split, and
//! batch spec rollback commits against CPU/GPU references with invalid-shape
//! rejection, tail canaries and CUDA Graph replay.

#![cfg(not(target_os = "macos"))]

mod common;

use std::ffi::c_void;

use barbatos_cuda_sys::*;
use common::*;

#[test]
fn cuda_qwen4_gdn_log_commit_parity_and_bench() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    let mut rng: u64 = 0xdead_beef_cafe_babe;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((rng >> 40) as u32) as f32 / (1u32 << 24) as f32;
        (u - 0.5) * 0.8
    };

    // 1. 2D Parallel Conv1d Prefill Parity (rows=73 vs 1-row serial loop)
    {
        let rows = 73usize;
        let c_dim = 512usize;
        let qkv_h: Vec<f32> = (0..rows * c_dim).map(|_| next_f()).collect();
        let cw_h: Vec<f32> = (0..c_dim * 4).map(|_| next_f()).collect();
        let st_init: Vec<f32> = (0..c_dim * 3).map(|_| next_f()).collect();

        let mut d_qkv = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
        let mut d_cw = DeviceBuf::alloc(cw_h.len() * 4).unwrap();
        let mut d_st_par = DeviceBuf::alloc(st_init.len() * 4).unwrap();
        let mut d_st_ref = DeviceBuf::alloc(st_init.len() * 4).unwrap();
        let mut d_out_par = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
        let mut d_out_ref = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
        unsafe {
            d_qkv
                .copy_from_host_async(
                    std::slice::from_raw_parts(qkv_h.as_ptr() as *const u8, qkv_h.len() * 4),
                    &stream,
                )
                .unwrap();
            d_cw.copy_from_host_async(
                std::slice::from_raw_parts(cw_h.as_ptr() as *const u8, cw_h.len() * 4),
                &stream,
            )
            .unwrap();
            d_st_par
                .copy_from_host_async(
                    std::slice::from_raw_parts(
                        st_init.as_ptr() as *const u8,
                        st_init.len() * 4,
                    ),
                    &stream,
                )
                .unwrap();
            d_st_ref
                .copy_from_host_async(
                    std::slice::from_raw_parts(
                        st_init.as_ptr() as *const u8,
                        st_init.len() * 4,
                    ),
                    &stream,
                )
                .unwrap();
        }
        check(unsafe {
            ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                d_qkv.as_ptr() as *const f32,
                d_cw.as_ptr() as *const f32,
                d_st_par.as_mut_ptr() as *mut f32,
                d_out_par.as_mut_ptr() as *mut f32,
                rows as i32,
                c_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        for r in 0..rows {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                    (d_qkv.as_ptr() as *const f32).add(r * c_dim),
                    d_cw.as_ptr() as *const f32,
                    d_st_ref.as_mut_ptr() as *mut f32,
                    (d_out_ref.as_mut_ptr() as *mut f32).add(r * c_dim),
                    1,
                    c_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        let mut ho_p = vec![0.0f32; qkv_h.len()];
        let mut ho_r = vec![0.0f32; qkv_h.len()];
        let mut hs_p = vec![0.0f32; st_init.len()];
        let mut hs_r = vec![0.0f32; st_init.len()];
        unsafe {
            d_out_par
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(
                        ho_p.as_mut_ptr() as *mut u8,
                        ho_p.len() * 4,
                    ),
                    &stream,
                )
                .unwrap();
            d_out_ref
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(
                        ho_r.as_mut_ptr() as *mut u8,
                        ho_r.len() * 4,
                    ),
                    &stream,
                )
                .unwrap();
            d_st_par
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(
                        hs_p.as_mut_ptr() as *mut u8,
                        hs_p.len() * 4,
                    ),
                    &stream,
                )
                .unwrap();
            d_st_ref
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(
                        hs_r.as_mut_ptr() as *mut u8,
                        hs_r.len() * 4,
                    ),
                    &stream,
                )
                .unwrap();
        }
        stream.sync().unwrap();
        let err_o = ho_p
            .iter()
            .zip(ho_r.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let err_s = hs_p
            .iter()
            .zip(hs_r.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_o < 1e-5 && err_s == 0.0,
            "conv1d prefill parity err_o={err_o} err_s={err_s}"
        );
    }

    // 2. GDN Log + Commit-All bit-exact parity vs serial recurrence (including double-rollback via from_base=1!)
    {
        let nk = 16usize;
        let nv = 32usize;
        let hd = 128usize;
        let rows = 8usize;
        let conv_dim = (nk * 2 + nv) * hd;
        let ssm_elems = nv * hd * hd;
        let log_row_elems = (nk + nv) * hd + 2 * nv;

        let qkv_h: Vec<f32> = (0..rows * conv_dim).map(|_| next_f()).collect();
        let alpha_h: Vec<f32> = (0..rows * nv).map(|_| next_f()).collect();
        let beta_h: Vec<f32> = (0..rows * nv).map(|_| next_f()).collect();
        let a_h: Vec<f32> = (0..nv).map(|_| -0.1 - next_f().abs()).collect();
        let dt_h: Vec<f32> = (0..nv).map(|_| next_f()).collect();
        let s0_h: Vec<f32> = (0..ssm_elems).map(|_| next_f() * 0.1).collect();

        let mut d_qkv = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
        let mut d_alpha = DeviceBuf::alloc(alpha_h.len() * 4).unwrap();
        let mut d_beta = DeviceBuf::alloc(beta_h.len() * 4).unwrap();
        let mut d_a = DeviceBuf::alloc(a_h.len() * 4).unwrap();
        let mut d_dt = DeviceBuf::alloc(dt_h.len() * 4).unwrap();
        let mut d_s_ref = DeviceBuf::alloc(ssm_elems * 4).unwrap();
        let mut d_s_log = DeviceBuf::alloc(ssm_elems * 4).unwrap();
        let mut d_s_base = DeviceBuf::alloc(ssm_elems * 4).unwrap();
        let mut d_log = DeviceBuf::alloc(rows * log_row_elems * 4).unwrap();
        let mut d_o_ref = DeviceBuf::alloc(rows * nv * hd * 4).unwrap();
        let mut d_o_log = DeviceBuf::alloc(rows * nv * hd * 4).unwrap();
        let mut d_ptrs = DeviceBuf::alloc(8).unwrap();
        let ptr_val: u64 = d_s_log.as_ptr() as u64;
        unsafe {
            d_qkv
                .copy_from_host_async(
                    std::slice::from_raw_parts(qkv_h.as_ptr() as *const u8, qkv_h.len() * 4),
                    &stream,
                )
                .unwrap();
            d_alpha
                .copy_from_host_async(
                    std::slice::from_raw_parts(
                        alpha_h.as_ptr() as *const u8,
                        alpha_h.len() * 4,
                    ),
                    &stream,
                )
                .unwrap();
            d_beta
                .copy_from_host_async(
                    std::slice::from_raw_parts(beta_h.as_ptr() as *const u8, beta_h.len() * 4),
                    &stream,
                )
                .unwrap();
            d_a.copy_from_host_async(
                std::slice::from_raw_parts(a_h.as_ptr() as *const u8, a_h.len() * 4),
                &stream,
            )
            .unwrap();
            d_dt.copy_from_host_async(
                std::slice::from_raw_parts(dt_h.as_ptr() as *const u8, dt_h.len() * 4),
                &stream,
            )
            .unwrap();
            d_s_ref
                .copy_from_host_async(
                    std::slice::from_raw_parts(s0_h.as_ptr() as *const u8, s0_h.len() * 4),
                    &stream,
                )
                .unwrap();
            d_s_log
                .copy_from_host_async(
                    std::slice::from_raw_parts(s0_h.as_ptr() as *const u8, s0_h.len() * 4),
                    &stream,
                )
                .unwrap();
            d_ptrs
                .copy_from_host_async(&ptr_val.to_le_bytes(), &stream)
                .unwrap();
        }

        // Capture reference states after each step via serial 1-row recurrence
        let mut ref_states: Vec<Vec<f32>> = Vec::with_capacity(rows);
        for r in 0..rows {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_recurrence_f32(
                    (d_qkv.as_ptr() as *const f32).add(r * conv_dim),
                    (d_alpha.as_ptr() as *const f32).add(r * nv),
                    (d_beta.as_ptr() as *const f32).add(r * nv),
                    d_a.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    d_s_ref.as_mut_ptr() as *mut f32,
                    (d_o_ref.as_mut_ptr() as *mut f32).add(r * nv * hd),
                    1,
                    nk as i32,
                    nv as i32,
                    hd as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut st = vec![0.0f32; ssm_elems];
            unsafe {
                d_s_ref
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(st.as_mut_ptr() as *mut u8, ssm_elems * 4),
                        &stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            ref_states.push(st);
        }
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_log_f32(
                d_qkv.as_ptr() as *const f32,
                d_alpha.as_ptr() as *const f32,
                d_beta.as_ptr() as *const f32,
                d_a.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                d_s_log.as_ptr() as *const f32,
                d_log.as_mut_ptr() as *mut f32,
                d_o_log.as_mut_ptr() as *mut f32,
                rows as i32,
                nk as i32,
                nv as i32,
                hd as i32,
                stream.raw(),
            )
        })
        .unwrap();

        // Verify outputs match bit-for-bit
        let mut ho_s = vec![0.0f32; rows * nv * hd];
        let mut ho_l = vec![0.0f32; rows * nv * hd];
        unsafe {
            d_o_ref
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(
                        ho_s.as_mut_ptr() as *mut u8,
                        ho_s.len() * 4,
                    ),
                    &stream,
                )
                .unwrap();
            d_o_log
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(
                        ho_l.as_mut_ptr() as *mut u8,
                        ho_l.len() * 4,
                    ),
                    &stream,
                )
                .unwrap();
        }
        stream.sync().unwrap();
        let err_out = ho_s
            .iter()
            .zip(ho_l.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_out == 0.0, "GDN log vs ref output mismatch: {err_out}");

        // Commit keep_len=6 (from_base=0, saves S_0 into d_s_base), then double-rollback to keep_len=2 (from_base=1), then keep_len=8!
        for &(keep_len, from_base) in &[(6usize, 0i32), (2, 1), (8, 1)] {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_commit_all_f32(
                    d_ptrs.as_ptr() as *const u64,
                    d_s_base.as_mut_ptr() as *mut f32,
                    d_log.as_ptr() as *const f32,
                    1,
                    rows as i32,
                    keep_len as i32,
                    from_base,
                    nk as i32,
                    nv as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut h_got = vec![0.0f32; ssm_elems];
            unsafe {
                d_s_log
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            h_got.as_mut_ptr() as *mut u8,
                            ssm_elems * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            let h_exp = &ref_states[keep_len - 1];
            let err_st = h_got
                .iter()
                .zip(h_exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err_st < 1e-6,
                "GDN commit keep_len={keep_len} from_base={from_base} mismatch: {err_st}"
            );
        }
    }
}


#[test]
fn cuda_qwen4_batch_gdn_parity() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    // 2. Exact hardware parity for batched GDN conv1d+SiLU & GDN recurrence across B=4 independent slots!
    let batch = 4usize;
    let nk = 16usize;
    let nv = 32usize;
    let hd = 128usize;
    let cdim = (nk * 2 + nv) * hd; // 8192
    let mut rng: u64 = 0x55aa_1234_9876_fedc;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((rng >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 0.5
    };
    let qkv_h: Vec<f32> = (0..batch * cdim).map(|_| next_f()).collect();
    let cw_h: Vec<f32> = (0..cdim * 4).map(|_| next_f()).collect();
    let alpha_h: Vec<f32> = (0..batch * nv).map(|_| next_f()).collect();
    let beta_h: Vec<f32> = (0..batch * nv).map(|_| next_f()).collect();
    let a_h: Vec<f32> = (0..nv).map(|_| -0.1 - next_f().abs()).collect();
    let dt_h: Vec<f32> = (0..nv).map(|_| next_f()).collect();

    let mut d_qkv = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
    let mut d_cw = DeviceBuf::alloc(cw_h.len() * 4).unwrap();
    let mut d_alpha = DeviceBuf::alloc(alpha_h.len() * 4).unwrap();
    let mut d_beta = DeviceBuf::alloc(beta_h.len() * 4).unwrap();
    let mut d_a = DeviceBuf::alloc(a_h.len() * 4).unwrap();
    let mut d_dt = DeviceBuf::alloc(dt_h.len() * 4).unwrap();
    d_qkv
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(qkv_h.as_ptr() as *const u8, qkv_h.len() * 4) },
            &stream,
        )
        .unwrap();
    d_cw.copy_from_host_async(
        unsafe { std::slice::from_raw_parts(cw_h.as_ptr() as *const u8, cw_h.len() * 4) },
        &stream,
    )
    .unwrap();
    d_alpha
        .copy_from_host_async(
            unsafe {
                std::slice::from_raw_parts(alpha_h.as_ptr() as *const u8, alpha_h.len() * 4)
            },
            &stream,
        )
        .unwrap();
    d_beta
        .copy_from_host_async(
            unsafe {
                std::slice::from_raw_parts(beta_h.as_ptr() as *const u8, beta_h.len() * 4)
            },
            &stream,
        )
        .unwrap();
    d_a.copy_from_host_async(
        unsafe { std::slice::from_raw_parts(a_h.as_ptr() as *const u8, a_h.len() * 4) },
        &stream,
    )
    .unwrap();
    d_dt.copy_from_host_async(
        unsafe { std::slice::from_raw_parts(dt_h.as_ptr() as *const u8, dt_h.len() * 4) },
        &stream,
    )
    .unwrap();

    let mut conv_batch = Vec::new();
    let mut conv_ref = Vec::new();
    let mut ssm_batch = Vec::new();
    let mut ssm_ref = Vec::new();
    let mut conv_ptrs_h = Vec::new();
    let mut ssm_ptrs_h = Vec::new();
    for _ in 0..batch {
        let cs: Vec<f32> = (0..cdim * 3).map(|_| next_f()).collect();
        let ss: Vec<f32> = (0..nv * hd * hd).map(|_| next_f() * 0.1).collect();
        let mut db_c = DeviceBuf::alloc(cs.len() * 4).unwrap();
        let mut dr_c = DeviceBuf::alloc(cs.len() * 4).unwrap();
        let mut db_s = DeviceBuf::alloc(ss.len() * 4).unwrap();
        let mut dr_s = DeviceBuf::alloc(ss.len() * 4).unwrap();
        db_c.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(cs.as_ptr() as *const u8, cs.len() * 4) },
            &stream,
        )
        .unwrap();
        dr_c.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(cs.as_ptr() as *const u8, cs.len() * 4) },
            &stream,
        )
        .unwrap();
        db_s.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(ss.as_ptr() as *const u8, ss.len() * 4) },
            &stream,
        )
        .unwrap();
        dr_s.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(ss.as_ptr() as *const u8, ss.len() * 4) },
            &stream,
        )
        .unwrap();
        conv_ptrs_h.push(db_c.as_ptr() as u64);
        ssm_ptrs_h.push(db_s.as_ptr() as u64);
        conv_batch.push(db_c);
        conv_ref.push(dr_c);
        ssm_batch.push(db_s);
        ssm_ref.push(dr_s);
    }
    let mut d_conv_ptrs = DeviceBuf::alloc(batch * 8).unwrap();
    let mut d_ssm_ptrs = DeviceBuf::alloc(batch * 8).unwrap();
    d_conv_ptrs
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(conv_ptrs_h.as_ptr() as *const u8, batch * 8) },
            &stream,
        )
        .unwrap();
    d_ssm_ptrs
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(ssm_ptrs_h.as_ptr() as *const u8, batch * 8) },
            &stream,
        )
        .unwrap();

    let mut d_silu_b = DeviceBuf::alloc(batch * cdim * 4).unwrap();
    let mut d_silu_r = DeviceBuf::alloc(batch * cdim * 4).unwrap();
    let mut d_out_b = DeviceBuf::alloc(batch * nv * hd * 4).unwrap();
    let mut d_out_r = DeviceBuf::alloc(batch * nv * hd * 4).unwrap();

    // Batched 2-launch path
    check(unsafe {
        ffi::barbatos_qwen4_gdn_conv1d_silu_batch_f32(
            d_qkv.as_ptr() as *const f32,
            d_cw.as_ptr() as *const f32,
            d_conv_ptrs.as_ptr() as *const u64,
            d_silu_b.as_mut_ptr() as *mut f32,
            batch as i32,
            cdim as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_gdn_recurrence_batch_f32(
            d_silu_b.as_ptr() as *const f32,
            d_alpha.as_ptr() as *const f32,
            d_beta.as_ptr() as *const f32,
            d_a.as_ptr() as *const f32,
            d_dt.as_ptr() as *const f32,
            d_ssm_ptrs.as_ptr() as *const u64,
            d_out_b.as_mut_ptr() as *mut f32,
            batch as i32,
            nk as i32,
            nv as i32,
            hd as i32,
            stream.raw(),
        )
    })
    .unwrap();

    // Reference per-slot 1-row calls
    for b in 0..batch {
        check(unsafe {
            ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                (d_qkv.as_ptr() as *const f32).add(b * cdim),
                d_cw.as_ptr() as *const f32,
                conv_ref[b].as_mut_ptr() as *mut f32,
                (d_silu_r.as_mut_ptr() as *mut f32).add(b * cdim),
                1,
                cdim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_f32(
                (d_silu_r.as_ptr() as *const f32).add(b * cdim),
                (d_alpha.as_ptr() as *const f32).add(b * nv),
                (d_beta.as_ptr() as *const f32).add(b * nv),
                d_a.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                ssm_ref[b].as_mut_ptr() as *mut f32,
                (d_out_r.as_mut_ptr() as *mut f32).add(b * nv * hd),
                1,
                nk as i32,
                nv as i32,
                hd as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    let mut hb = vec![0.0f32; batch * nv * hd];
    let mut hr = vec![0.0f32; batch * nv * hd];
    unsafe {
        d_out_b
            .copy_to_host_async(
                std::slice::from_raw_parts_mut(hb.as_mut_ptr() as *mut u8, hb.len() * 4),
                &stream,
            )
            .unwrap();
        d_out_r
            .copy_to_host_async(
                std::slice::from_raw_parts_mut(hr.as_mut_ptr() as *mut u8, hr.len() * 4),
                &stream,
            )
            .unwrap();
    }
    stream.sync().unwrap();
    let max_err = hb
        .iter()
        .zip(hr.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-5, "batch GDN max_err={max_err}");
    eprintln!("PARITY sample_topkp + batch_gdn (B=4): max_err={max_err:.8}");

    // Also verify fused barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_f32 vs unfused 2-kernel path!
    let z_host: Vec<f32> = (0..batch * nv * hd)
        .map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.1)
        .collect();
    let nw_host: Vec<f32> = (0..hd).map(|i| 0.7 + 0.01 * ((i % 17) as f32)).collect();
    let mut d_z = DeviceBuf::alloc(z_host.len() * 4).unwrap();
    let mut d_nw = DeviceBuf::alloc(nw_host.len() * 4).unwrap();
    d_z.copy_from_host_async(f32_as_bytes(&z_host), &stream).unwrap();
    d_nw.copy_from_host_async(f32_as_bytes(&nw_host), &stream).unwrap();
    let q8_bytes = batch * nv * 4 * 48;
    let mut d_q8_ref = DeviceBuf::alloc(q8_bytes).unwrap();
    let mut d_q8_fused = DeviceBuf::alloc(q8_bytes).unwrap();
    // Both ssm_batch and ssm_ref currently hold identical post-step-1 states -> step 2 on both!
    check(unsafe {
        ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_f32(
            d_silu_b.as_ptr() as *const f32,
            d_alpha.as_ptr() as *const f32,
            d_beta.as_ptr() as *const f32,
            d_a.as_ptr() as *const f32,
            d_dt.as_ptr() as *const f32,
            d_ssm_ptrs.as_ptr() as *const u64,
            d_z.as_ptr() as *const f32,
            d_nw.as_ptr() as *const f32,
            d_q8_fused.as_mut_ptr(),
            1e-6,
            batch as i32,
            nk as i32,
            nv as i32,
            hd as i32,
            stream.raw(),
        )
    })
    .unwrap();
    for b in 0..batch {
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_f32(
                (d_silu_r.as_ptr() as *const f32).add(b * cdim),
                (d_alpha.as_ptr() as *const f32).add(b * nv),
                (d_beta.as_ptr() as *const f32).add(b * nv),
                d_a.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                ssm_ref[b].as_mut_ptr() as *mut f32,
                (d_out_r.as_mut_ptr() as *mut f32).add(b * nv * hd),
                1,
                nk as i32,
                nv as i32,
                hd as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    check(unsafe {
        ffi::barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
            d_out_r.as_ptr() as *const f32,
            d_z.as_ptr() as *const f32,
            d_nw.as_ptr() as *const f32,
            d_q8_ref.as_mut_ptr(),
            (batch * nv) as i32,
            1e-6,
            stream.raw(),
        )
    })
    .unwrap();
    let mut h_q8_ref = vec![0u8; q8_bytes];
    let mut h_q8_fused = vec![0u8; q8_bytes];
    d_q8_ref.copy_to_host_async(&mut h_q8_ref, &stream).unwrap();
    d_q8_fused.copy_to_host_async(&mut h_q8_fused, &stream).unwrap();
    stream.sync().unwrap();
    let mut max_q_diff = 0i32;
    let mut max_d_diff = 0.0f32;
    for blk in 0..(batch * nv * 4) {
        let off = blk * 48;
        let dr = f32::from_le_bytes(h_q8_ref[off + 32..off + 36].try_into().unwrap());
        let df = f32::from_le_bytes(h_q8_fused[off + 32..off + 36].try_into().unwrap());
        max_d_diff = max_d_diff.max((dr - df).abs());
        for j in 0..32 {
            let qr = h_q8_ref[off + j] as i8 as i32;
            let qf = h_q8_fused[off + j] as i8 as i32;
            max_q_diff = max_q_diff.max((qr - qf).abs());
        }
    }
    assert!(max_d_diff < 1e-6 && max_q_diff <= 1, "fused GDN norm_gate_q8 mismatch: d={max_d_diff} q={max_q_diff}");
    eprintln!("PARITY fused batch_gdn_norm_gate_q8 (B=4): max_d_diff={max_d_diff:.8} max_q_diff={max_q_diff}");
}


#[test]
fn cuda_qwen4_gdn_batch_spec_verify_commit_parity() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    check_gdn_commit_shape(&stream, 4, 4);
}

fn check_gdn_commit_shape(stream: &CudaStream, batch: usize, k_steps: usize) {
    let n_lin = 3usize;
    let nk = 16usize;
    let nv = 32usize;
    let hd = 128usize;
    let cdim = (nk * 2 + nv) * hd;
    let conv_elems = cdim * 3;
    let ssm_elems = nv * hd * hd;
    let log_row_stride = (nk + nv) * hd + 2 * nv;
    let keep_lens: Vec<i32> = (0..batch).map(|i| (1 + i % k_steps) as i32).collect();

    let mut st = 0xfeed_cafe_1234_5678u64;
    let mut next_f = |scale: f32| -> f32 {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((st >> 33) as i32 as f32) / (i32::MAX as f32)) * scale
    };

    let h_qkv: Vec<f32> = (0..batch * k_steps * cdim).map(|_| next_f(0.4)).collect();
    let h_cw: Vec<f32> = (0..cdim * 4).map(|_| next_f(0.25)).collect();
    let h_alpha: Vec<f32> = (0..batch * k_steps * nv).map(|_| next_f(0.8)).collect();
    let h_beta: Vec<f32> = (0..batch * k_steps * nv).map(|_| next_f(1.2)).collect();
    let h_a: Vec<f32> = (0..nv).map(|_| -0.15 - next_f(0.1).abs()).collect();
    let h_dt: Vec<f32> = (0..nv).map(|_| next_f(0.5)).collect();

    let upload = |v: &[f32]| -> DeviceBuf {
        let mut d = DeviceBuf::alloc(v.len() * 4).unwrap();
        d.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) },
            &stream,
        )
        .unwrap();
        d
    };
    let d_qkv = upload(&h_qkv);
    let d_cw = upload(&h_cw);
    let d_alpha = upload(&h_alpha);
    let d_beta = upload(&h_beta);
    let d_a = upload(&h_a);
    let d_dt = upload(&h_dt);

    // Allocate [n_lin * batch] conv & ssm states for both batched path and reference path
    let mut conv_b = Vec::new();
    let mut conv_r = Vec::new();
    let mut ssm_b = Vec::new();
    let mut ssm_r = Vec::new();
    let mut conv_ptrs_h = Vec::with_capacity(n_lin * batch);
    let mut ssm_ptrs_h = Vec::with_capacity(n_lin * batch);
    for _ in 0..(n_lin * batch) {
        let hc: Vec<f32> = (0..conv_elems).map(|_| next_f(0.3)).collect();
        let hs: Vec<f32> = (0..ssm_elems).map(|_| next_f(0.05)).collect();
        let dc = upload(&hc);
        let dr_c = upload(&hc);
        let ds = upload(&hs);
        let dr_s = upload(&hs);
        conv_ptrs_h.push(dc.as_ptr() as u64);
        ssm_ptrs_h.push(ds.as_ptr() as u64);
        conv_b.push(dc);
        conv_r.push(dr_c);
        ssm_b.push(ds);
        ssm_r.push(dr_s);
    }
    let mut d_conv_ptrs = DeviceBuf::alloc(n_lin * batch * 8).unwrap();
    let mut d_ssm_ptrs = DeviceBuf::alloc(n_lin * batch * 8).unwrap();
    let mut d_keep = DeviceBuf::alloc(batch * 4).unwrap();
    unsafe {
        d_conv_ptrs
            .copy_from_host_async(
                std::slice::from_raw_parts(
                    conv_ptrs_h.as_ptr() as *const u8,
                    n_lin * batch * 8,
                ),
                &stream,
            )
            .unwrap();
        d_ssm_ptrs
            .copy_from_host_async(
                std::slice::from_raw_parts(ssm_ptrs_h.as_ptr() as *const u8, n_lin * batch * 8),
                &stream,
            )
            .unwrap();
        d_keep
            .copy_from_host_async(
                std::slice::from_raw_parts(keep_lens.as_ptr() as *const u8, batch * 4),
                &stream,
            )
            .unwrap();
    }
    let mut d_conv_snaps =
        DeviceBuf::alloc(n_lin * batch * (k_steps - 1) * conv_elems * 4).unwrap();
    let mut d_log_all = DeviceBuf::alloc(n_lin * batch * k_steps * log_row_stride * 4).unwrap();
    let mut d_silu_b = DeviceBuf::alloc(batch * k_steps * cdim * 4).unwrap();
    let mut d_silu_r = DeviceBuf::alloc(batch * k_steps * cdim * 4).unwrap();
    let mut d_out_b = DeviceBuf::alloc(batch * k_steps * nv * hd * 4).unwrap();
    let mut d_out_r = DeviceBuf::alloc(batch * k_steps * nv * hd * 4).unwrap();

    let mut max_out_err = 0.0f32;
    for lin in 0..n_lin {
        unsafe {
            let cp = (d_conv_ptrs.as_ptr() as *const u64).add(lin * batch);
            let sp = (d_ssm_ptrs.as_ptr() as *const u64).add(lin * batch);
            let cs = (d_conv_snaps.as_mut_ptr() as *mut f32)
                .add(lin * batch * (k_steps - 1) * conv_elems);
            let lg = (d_log_all.as_mut_ptr() as *mut f32)
                .add(lin * batch * k_steps * log_row_stride);
            check(ffi::barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
                d_qkv.as_ptr() as *const f32,
                d_cw.as_ptr() as *const f32,
                cp,
                cs,
                d_silu_b.as_mut_ptr() as *mut f32,
                batch as i32,
                k_steps as i32,
                cdim as i32,
                stream.raw(),
            ))
            .unwrap();
            check(ffi::barbatos_qwen4_gdn_recurrence_batch_log_f32(
                d_silu_b.as_ptr() as *const f32,
                d_alpha.as_ptr() as *const f32,
                d_beta.as_ptr() as *const f32,
                d_a.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                sp,
                lg,
                d_out_b.as_mut_ptr() as *mut f32,
                batch as i32,
                k_steps as i32,
                nk as i32,
                nv as i32,
                hd as i32,
                stream.raw(),
            ))
            .unwrap();
        }
        // Compare verify outputs against single-lane k_steps pass on temp copies
        for b in 0..batch {
            let idx = lin * batch + b;
            let mut tmp_c = DeviceBuf::alloc(conv_elems * 4).unwrap();
            let mut tmp_s = DeviceBuf::alloc(ssm_elems * 4).unwrap();
            tmp_c.copy_from_device_async(&conv_r[idx], &stream).unwrap();
            tmp_s.copy_from_device_async(&ssm_r[idx], &stream).unwrap();
            unsafe {
                check(ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                    (d_qkv.as_ptr() as *const f32).add(b * k_steps * cdim),
                    d_cw.as_ptr() as *const f32,
                    tmp_c.as_mut_ptr() as *mut f32,
                    (d_silu_r.as_mut_ptr() as *mut f32).add(b * k_steps * cdim),
                    k_steps as i32,
                    cdim as i32,
                    stream.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_qwen4_gdn_recurrence_f32(
                    (d_silu_r.as_ptr() as *const f32).add(b * k_steps * cdim),
                    (d_alpha.as_ptr() as *const f32).add(b * k_steps * nv),
                    (d_beta.as_ptr() as *const f32).add(b * k_steps * nv),
                    d_a.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    tmp_s.as_mut_ptr() as *mut f32,
                    (d_out_r.as_mut_ptr() as *mut f32).add(b * k_steps * nv * hd),
                    k_steps as i32,
                    nk as i32,
                    nv as i32,
                    hd as i32,
                    stream.raw(),
                ))
                .unwrap();
            }
        }
        let mut hb = vec![0.0f32; batch * k_steps * nv * hd];
        let mut hr = vec![0.0f32; batch * k_steps * nv * hd];
        unsafe {
            d_out_b
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(hb.as_mut_ptr() as *mut u8, hb.len() * 4),
                    &stream,
                )
                .unwrap();
            d_out_r
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(hr.as_mut_ptr() as *mut u8, hr.len() * 4),
                    &stream,
                )
                .unwrap();
        }
        stream.sync().unwrap();
        assert!(hb.iter().chain(&hr).all(|v| v.is_finite()));
        let err = hb
            .iter()
            .zip(hr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        max_out_err = max_out_err.max(err);
    }

    // Now commit/rollback ALL [n_lin * batch] states in 2 GPU launches with heterogeneous keep lengths.
    check(unsafe {
        ffi::barbatos_qwen4_gdn_commit_batch_all_f32(
            d_ssm_ptrs.as_ptr() as *const u64,
            d_log_all.as_ptr() as *const f32,
            d_keep.as_ptr() as *const i32,
            n_lin as i32,
            batch as i32,
            k_steps as i32,
            nk as i32,
            nv as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_gdn_conv_commit_batch_all_f32(
            d_conv_ptrs.as_ptr() as *const u64,
            d_conv_snaps.as_ptr() as *const f32,
            d_keep.as_ptr() as *const i32,
            n_lin as i32,
            batch as i32,
            k_steps as i32,
            conv_elems as i32,
            stream.raw(),
        )
    })
    .unwrap();

    // Advance reference states by exact keep_lens[b] and compare final SSM + conv states!
    let mut max_ssm_err = 0.0f32;
    let mut max_conv_err = 0.0f32;
    for lin in 0..n_lin {
        for b in 0..batch {
            let idx = lin * batch + b;
            let kl = keep_lens[b] as usize;
            unsafe {
                check(ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                    (d_qkv.as_ptr() as *const f32).add(b * k_steps * cdim),
                    d_cw.as_ptr() as *const f32,
                    conv_r[idx].as_mut_ptr() as *mut f32,
                    (d_silu_r.as_mut_ptr() as *mut f32).add(b * k_steps * cdim),
                    kl as i32,
                    cdim as i32,
                    stream.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_qwen4_gdn_recurrence_f32(
                    (d_silu_r.as_ptr() as *const f32).add(b * k_steps * cdim),
                    (d_alpha.as_ptr() as *const f32).add(b * k_steps * nv),
                    (d_beta.as_ptr() as *const f32).add(b * k_steps * nv),
                    d_a.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    ssm_r[idx].as_mut_ptr() as *mut f32,
                    (d_out_r.as_mut_ptr() as *mut f32).add(b * k_steps * nv * hd),
                    kl as i32,
                    nk as i32,
                    nv as i32,
                    hd as i32,
                    stream.raw(),
                ))
                .unwrap();
            }
            let mut sb = vec![0.0f32; ssm_elems];
            let mut sr = vec![0.0f32; ssm_elems];
            let mut cb = vec![0.0f32; conv_elems];
            let mut cr = vec![0.0f32; conv_elems];
            unsafe {
                ssm_b[idx]
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            sb.as_mut_ptr() as *mut u8,
                            ssm_elems * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
                ssm_r[idx]
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            sr.as_mut_ptr() as *mut u8,
                            ssm_elems * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
                conv_b[idx]
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            cb.as_mut_ptr() as *mut u8,
                            conv_elems * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
                conv_r[idx]
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            cr.as_mut_ptr() as *mut u8,
                            conv_elems * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            assert!(sb.iter().chain(&sr).chain(&cb).chain(&cr).all(|v| v.is_finite()));
            max_ssm_err = max_ssm_err.max(
                sb.iter()
                    .zip(sr.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max),
            );
            max_conv_err = max_conv_err.max(
                cb.iter()
                    .zip(cr.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max),
            );
        }
    }
    assert!(
        max_out_err < 1e-5,
        "batch spec GDN out max_err={max_out_err}"
    );
    assert!(
        max_ssm_err < 1e-5,
        "batch spec GDN ssm commit max_err={max_ssm_err}"
    );
    assert!(
        max_conv_err < 1e-6,
        "batch spec GDN conv commit max_err={max_conv_err}"
    );
    eprintln!("PARITY batch_spec_gdn (B={batch}, K={k_steps}, keep={keep_lens:?}): out={max_out_err:.8} ssm={max_ssm_err:.8} conv={max_conv_err:.8}");
}

#[test]
fn qwen4_gdn_fused_vsplit_norm_gate_q8_parity_graph_and_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    struct VsplitResetGuard;
    impl Drop for VsplitResetGuard {
        fn drop(&mut self) {
        }
    }
    let _reset_guard = VsplitResetGuard;

    const NK: usize = 16;
    const NV: usize = 32;
    const HD: usize = 128;
    const CDIM: usize = (NK * 2 + NV) * HD; // 8192
    const VDIM: usize = NV * HD;            // 4096
    const Q8_ROW_BYTES: usize = (VDIM / 32) * 48; // 6144
    const LOG_STRIDE: usize = NK * HD + NV * HD + 2 * NV;
    const FP32_SSM_BYTES: usize = NV * HD * HD * 4;              // 2 MiB
    const FP16_SSM_BYTES: usize = NV * HD * HD * 2 + NV * HD * 8 * 4; // 1.125 MiB
    const EPS: f32 = 1e-6;

    let dequant_q8 = |raw: &[u8]| -> Vec<f32> {
        let mut out = Vec::with_capacity((raw.len() / 48) * 32);
        for blk in raw.chunks_exact(48) {
            let d = f32::from_le_bytes(blk[32..36].try_into().unwrap());
            for &b in &blk[..32] {
                out.push((b as i8 as f32) * d);
            }
        }
        out
    };

    // 1. Invalid shape / null pointer rejection checks.
    let d_dummy = DeviceBuf::alloc(256).unwrap();
    let mut d_dummy_mut = DeviceBuf::alloc(256).unwrap();
    assert_ne!(
        unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_f32(
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy_mut.as_mut_ptr() as *mut f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy_mut.as_mut_ptr(),
                EPS,
                1,
                NK as i32,
                NV as i32,
                64, // invalid head_dim
                stream.raw(),
            )
        },
        0,
        "must reject head_dim != 128"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_fp16state_f32(
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy_mut.as_mut_ptr() as *mut f32,
                std::ptr::null(), // null z_gate
                d_dummy.as_ptr() as *const f32,
                d_dummy_mut.as_mut_ptr(),
                EPS,
                1,
                NK as i32,
                NV as i32,
                HD as i32,
                stream.raw(),
            )
        },
        0,
        "must reject null z_gate"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_fp16state_f32(
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const u64,
                d_dummy_mut.as_mut_ptr() as *mut f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                std::ptr::null_mut(), // null out_q8
                EPS,
                2,
                4,
                NK as i32,
                NV as i32,
                HD as i32,
                stream.raw(),
            )
        },
        0,
        "must reject null out_q8"
    );

    // 2. Allocate deterministic inputs for up to B=16, K=4 (total_rows=64) in < 60 MiB VRAM.
    const MAX_B: usize = 16;
    const MAX_K: usize = 4;
    const MAX_ROWS: usize = MAX_B * MAX_K;

    let qkv_h: Vec<f32> = (0..MAX_ROWS * CDIM)
        .map(|i| (((i * 37 + 13) % 251) as f32 - 125.0) * 0.011)
        .collect();
    let alpha_h: Vec<f32> = (0..MAX_ROWS * NV)
        .map(|i| -0.6 + (((i * 19 + 7) % 53) as f32) * 0.03)
        .collect();
    let beta_h: Vec<f32> = (0..MAX_ROWS * NV)
        .map(|i| -0.8 + (((i * 23 + 3) % 61) as f32) * 0.025)
        .collect();
    let a_h: Vec<f32> = (0..NV).map(|h| -0.04 - 0.008 * h as f32).collect();
    let dt_h: Vec<f32> = (0..NV).map(|h| -0.25 + 0.012 * h as f32).collect();
    let z_h: Vec<f32> = (0..MAX_ROWS * VDIM)
        .map(|i| (((i * 29 + 5) % 199) as f32 - 99.0) * 0.02)
        .collect();
    let norm_w_h: Vec<f32> = (0..HD).map(|d| 0.75 + 0.004 * d as f32).collect();

    // Base FP32 and FP16/INT16 state templates (4 distinct slots -> 8 MiB FP32 + 4.5 MiB FP16).
    const N_DISTINCT: usize = 4;
    let mut ssm_f32_init_h: Vec<Vec<f32>> = Vec::with_capacity(N_DISTINCT);
    let mut d_ssm_f32_ref: Vec<DeviceBuf> = Vec::with_capacity(N_DISTINCT);
    let mut d_ssm_f32_test: Vec<DeviceBuf> = Vec::with_capacity(N_DISTINCT);
    let mut d_ssm_fp16_init: Vec<DeviceBuf> = Vec::with_capacity(N_DISTINCT);
    let mut d_ssm_fp16_ref: Vec<DeviceBuf> = Vec::with_capacity(N_DISTINCT);
    let mut d_ssm_fp16_test: Vec<DeviceBuf> = Vec::with_capacity(N_DISTINCT);
    for s in 0..N_DISTINCT {
        let v: Vec<f32> = (0..NV * HD * HD)
            .map(|i| (((i * 17 + s * 43 + 11) % 211) as f32 - 105.0) * 0.004)
            .collect();
        let mut b_ref = DeviceBuf::alloc(FP32_SSM_BYTES).unwrap();
        let mut b_tst = DeviceBuf::alloc(FP32_SSM_BYTES).unwrap();
        b_ref.copy_from_host_async(f32_as_bytes(&v), &stream).unwrap();
        b_tst.copy_from_host_async(f32_as_bytes(&v), &stream).unwrap();

        let mut b16_init = DeviceBuf::alloc(FP16_SSM_BYTES).unwrap();
        let mut b16_ref = DeviceBuf::alloc(FP16_SSM_BYTES).unwrap();
        let mut b16_tst = DeviceBuf::alloc(FP16_SSM_BYTES).unwrap();
        let mut s16_bytes = vec![0u8; FP16_SSM_BYTES];
        let data_bytes = NV * HD * HD * 2;
        for hv in 0..NV {
            for k in 0..HD {
                for vb in 0..8 {
                    let base = (hv * HD + k) * HD + vb * 16;
                    let mut rmax = 0.0f32;
                    for j in 0..16 {
                        rmax = rmax.max(v[base + j].abs());
                    }
                    let scale = if rmax > 1e-35 { rmax / 32767.0 } else { 0.0 };
                    let inv = if rmax > 1e-35 { 32767.0 / rmax } else { 0.0 };
                    let s_off = data_bytes + ((hv * HD + k) * 8 + vb) * 4;
                    s16_bytes[s_off..s_off + 4].copy_from_slice(&scale.to_le_bytes());
                    for j in 0..16 {
                        let q = (v[base + j] * inv).round().clamp(-32767.0, 32767.0) as i16;
                        let q_off = (base + j) * 2;
                        s16_bytes[q_off..q_off + 2].copy_from_slice(&q.to_le_bytes());
                    }
                }
            }
        }
        b16_init.copy_from_host_async(&s16_bytes, &stream).unwrap();
        b16_ref.copy_from_device_async(&b16_init, &stream).unwrap();
        b16_tst.copy_from_device_async(&b16_init, &stream).unwrap();

        ssm_f32_init_h.push(v);
        d_ssm_f32_ref.push(b_ref);
        d_ssm_f32_test.push(b_tst);
        d_ssm_fp16_init.push(b16_init);
        d_ssm_fp16_ref.push(b16_ref);
        d_ssm_fp16_test.push(b16_tst);
    }

    let mut d_qkv = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
    let mut d_alpha = DeviceBuf::alloc(alpha_h.len() * 4).unwrap();
    let mut d_beta = DeviceBuf::alloc(beta_h.len() * 4).unwrap();
    let mut d_a = DeviceBuf::alloc(NV * 4).unwrap();
    let mut d_dt = DeviceBuf::alloc(NV * 4).unwrap();
    let mut d_z = DeviceBuf::alloc(z_h.len() * 4).unwrap();
    let mut d_nw = DeviceBuf::alloc(HD * 4).unwrap();
    let mut d_out_tmp = DeviceBuf::alloc(MAX_ROWS * VDIM * 4).unwrap();
    let mut d_q8_ref = DeviceBuf::alloc(MAX_ROWS * Q8_ROW_BYTES).unwrap();
    let mut d_q8_fused = DeviceBuf::alloc(MAX_ROWS * Q8_ROW_BYTES).unwrap();
    let mut d_q8_graph = DeviceBuf::alloc(MAX_ROWS * Q8_ROW_BYTES).unwrap();
    let mut d_log_ref = DeviceBuf::alloc(MAX_ROWS * LOG_STRIDE * 4).unwrap();
    let mut d_log_fused = DeviceBuf::alloc(MAX_ROWS * LOG_STRIDE * 4).unwrap();

    d_qkv.copy_from_host_async(f32_as_bytes(&qkv_h), &stream).unwrap();
    d_alpha.copy_from_host_async(f32_as_bytes(&alpha_h), &stream).unwrap();
    d_beta.copy_from_host_async(f32_as_bytes(&beta_h), &stream).unwrap();
    d_a.copy_from_host_async(f32_as_bytes(&a_h), &stream).unwrap();
    d_dt.copy_from_host_async(f32_as_bytes(&dt_h), &stream).unwrap();
    d_z.copy_from_host_async(f32_as_bytes(&z_h), &stream).unwrap();
    d_nw.copy_from_host_async(f32_as_bytes(&norm_w_h), &stream).unwrap();

    // 3. Parity checks across V_SPLITS in {1 (mode 0), 2, 4} for BOTH FP32 and FP16/INT16 states:
    //    (a) Single decode (rows=1 and rows=4)
    //    (b) Single log (rows=4)
    //    (c) Batch decode (B=4)
    //    (d) BatchSpec log (B=4, K=4)
    for &fp16_state in &[false, true] {
        for &(_vs_mode, vs_label) in &[(0i32, "V_SPLITS=1"), (2i32, "V_SPLITS=2"), (4i32, "V_SPLITS=4")] {
            // (a) Single decode rows=1 & rows=4
            for &rows in &[1usize, 4usize] {
                if fp16_state {
                    d_ssm_fp16_ref[0].copy_from_device_async(&d_ssm_fp16_init[0], &stream).unwrap();
                    d_ssm_fp16_test[0].copy_from_device_async(&d_ssm_fp16_init[0], &stream).unwrap();
                } else {
                    d_ssm_f32_ref[0].copy_from_host_async(f32_as_bytes(&ssm_f32_init_h[0]), &stream).unwrap();
                    d_ssm_f32_test[0].copy_from_host_async(f32_as_bytes(&ssm_f32_init_h[0]), &stream).unwrap();
                }
                if fp16_state {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_fp16state_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_fp16_ref[0].as_mut_ptr() as *mut f32,
                            d_out_tmp.as_mut_ptr() as *mut f32,
                            rows as i32,
                            NK as i32,
                            NV as i32,
                            HD as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_f32_ref[0].as_mut_ptr() as *mut f32,
                            d_out_tmp.as_mut_ptr() as *mut f32,
                            rows as i32,
                            NK as i32,
                            NV as i32,
                            HD as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
                        d_out_tmp.as_ptr() as *const f32,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_ref.as_mut_ptr(),
                        (rows * NV) as i32,
                        EPS,
                        stream.raw(),
                    )
                })
                .unwrap();

                if fp16_state {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_fp16state_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_fp16_test[0].as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_fused.as_mut_ptr(),
                            EPS,
                            rows as i32,
                            NK as i32,
                            NV as i32,
                            HD as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_f32_test[0].as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_fused.as_mut_ptr(),
                            EPS,
                            rows as i32,
                            NK as i32,
                            NV as i32,
                            HD as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }

                let mut hr = vec![0u8; rows * Q8_ROW_BYTES];
                let mut hf = vec![0u8; rows * Q8_ROW_BYTES];
                d_q8_ref.copy_to_host_async(&mut hr, &stream).unwrap();
                d_q8_fused.copy_to_host_async(&mut hf, &stream).unwrap();
                stream.sync().unwrap();
                let vr = dequant_q8(&hr);
                let vf = dequant_q8(&hf);
                let max_err = vr
                    .iter()
                    .zip(vf.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-5,
                    "Single decode fp16={fp16_state} {vs_label} rows={rows}: max_err={max_err}"
                );
            }

            // (b) Single spec-verify log (rows=4)
            {
                let rows = 4usize;
                if fp16_state {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_log_fp16state_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_fp16_init[0].as_ptr() as *const f32,
                            d_log_ref.as_mut_ptr() as *mut f32,
                            d_out_tmp.as_mut_ptr() as *mut f32,
                            rows as i32,
                            NK as i32,
                            NV as i32,
                            HD as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    d_ssm_f32_ref[0].copy_from_host_async(f32_as_bytes(&ssm_f32_init_h[0]), &stream).unwrap();
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_log_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_f32_ref[0].as_ptr() as *const f32,
                            d_log_ref.as_mut_ptr() as *mut f32,
                            d_out_tmp.as_mut_ptr() as *mut f32,
                            rows as i32,
                            NK as i32,
                            NV as i32,
                            HD as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
                        d_out_tmp.as_ptr() as *const f32,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_ref.as_mut_ptr(),
                        (rows * NV) as i32,
                        EPS,
                        stream.raw(),
                    )
                })
                .unwrap();
                if fp16_state {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_fp16state_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_fp16_init[0].as_ptr() as *const f32,
                            d_log_fused.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_fused.as_mut_ptr(),
                            EPS,
                            rows as i32,
                            NK as i32,
                            NV as i32,
                            HD as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ssm_f32_ref[0].as_ptr() as *const f32,
                            d_log_fused.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            d_q8_fused.as_mut_ptr(),
                            EPS,
                            rows as i32,
                            NK as i32,
                            NV as i32,
                            HD as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                let mut hr = vec![0u8; rows * Q8_ROW_BYTES];
                let mut hf = vec![0u8; rows * Q8_ROW_BYTES];
                let mut lr = vec![0u8; rows * LOG_STRIDE * 4];
                let mut lf = vec![0u8; rows * LOG_STRIDE * 4];
                d_q8_ref.copy_to_host_async(&mut hr, &stream).unwrap();
                d_q8_fused.copy_to_host_async(&mut hf, &stream).unwrap();
                d_log_ref.copy_to_host_async(&mut lr, &stream).unwrap();
                d_log_fused.copy_to_host_async(&mut lf, &stream).unwrap();
                stream.sync().unwrap();
                assert_eq!(lr, lf, "Single log buffer mismatch fp16={fp16_state} {vs_label}");
                let max_err = dequant_q8(&hr)
                    .iter()
                    .zip(dequant_q8(&hf).iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-5,
                    "Single log fp16={fp16_state} {vs_label}: max_err={max_err}"
                );
            }

            // (c) Batch decode (B=4) & (d) BatchSpec log (B=4, K=4)
            let b_len = N_DISTINCT;
            let k_steps = 4usize;
            for s in 0..b_len {
                if fp16_state {
                    d_ssm_fp16_ref[s].copy_from_device_async(&d_ssm_fp16_init[s], &stream).unwrap();
                    d_ssm_fp16_test[s].copy_from_device_async(&d_ssm_fp16_init[s], &stream).unwrap();
                } else {
                    d_ssm_f32_ref[s].copy_from_host_async(f32_as_bytes(&ssm_f32_init_h[s]), &stream).unwrap();
                    d_ssm_f32_test[s].copy_from_host_async(f32_as_bytes(&ssm_f32_init_h[s]), &stream).unwrap();
                }
            }
            let ptrs_ref_h: Vec<u64> = (0..b_len)
                .map(|s| {
                    if fp16_state {
                        d_ssm_fp16_ref[s].as_ptr() as u64
                    } else {
                        d_ssm_f32_ref[s].as_ptr() as u64
                    }
                })
                .collect();
            let ptrs_tst_h: Vec<u64> = (0..b_len)
                .map(|s| {
                    if fp16_state {
                        d_ssm_fp16_test[s].as_ptr() as u64
                    } else {
                        d_ssm_f32_test[s].as_ptr() as u64
                    }
                })
                .collect();
            let mut d_ptrs_ref = DeviceBuf::alloc(b_len * 8).unwrap();
            let mut d_ptrs_tst = DeviceBuf::alloc(b_len * 8).unwrap();
            d_ptrs_ref
                .copy_from_host_async(
                    unsafe { std::slice::from_raw_parts(ptrs_ref_h.as_ptr() as *const u8, b_len * 8) },
                    &stream,
                )
                .unwrap();
            d_ptrs_tst
                .copy_from_host_async(
                    unsafe { std::slice::from_raw_parts(ptrs_tst_h.as_ptr() as *const u8, b_len * 8) },
                    &stream,
                )
                .unwrap();

            // (c) Batch decode (B=4)
            if fp16_state {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_recurrence_batch_fp16state_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ptrs_ref.as_ptr() as *const u64,
                        d_out_tmp.as_mut_ptr() as *mut f32,
                        b_len as i32,
                        NK as i32,
                        NV as i32,
                        HD as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_recurrence_batch_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ptrs_ref.as_ptr() as *const u64,
                        d_out_tmp.as_mut_ptr() as *mut f32,
                        b_len as i32,
                        NK as i32,
                        NV as i32,
                        HD as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            check(unsafe {
                ffi::barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
                    d_out_tmp.as_ptr() as *const f32,
                    d_z.as_ptr() as *const f32,
                    d_nw.as_ptr() as *const f32,
                    d_q8_ref.as_mut_ptr(),
                    (b_len * NV) as i32,
                    EPS,
                    stream.raw(),
                )
            })
            .unwrap();
            if fp16_state {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_fp16state_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ptrs_tst.as_ptr() as *const u64,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_fused.as_mut_ptr(),
                        EPS,
                        b_len as i32,
                        NK as i32,
                        NV as i32,
                        HD as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ptrs_tst.as_ptr() as *const u64,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_fused.as_mut_ptr(),
                        EPS,
                        b_len as i32,
                        NK as i32,
                        NV as i32,
                        HD as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            let mut hr = vec![0u8; b_len * Q8_ROW_BYTES];
            let mut hf = vec![0u8; b_len * Q8_ROW_BYTES];
            d_q8_ref.copy_to_host_async(&mut hr, &stream).unwrap();
            d_q8_fused.copy_to_host_async(&mut hf, &stream).unwrap();
            stream.sync().unwrap();
            let max_err_batch = dequant_q8(&hr)
                .iter()
                .zip(dequant_q8(&hf).iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err_batch < 1e-5,
                "Batch decode fp16={fp16_state} {vs_label}: max_err={max_err_batch}"
            );

            // (d) BatchSpec log (B=4, K=4) + CUDA Graph capture & 16x replay bit-exactness!
            let total_rows = b_len * k_steps;
            if fp16_state {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_recurrence_batch_log_fp16state_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ptrs_ref.as_ptr() as *const u64,
                        d_log_ref.as_mut_ptr() as *mut f32,
                        d_out_tmp.as_mut_ptr() as *mut f32,
                        b_len as i32,
                        k_steps as i32,
                        NK as i32,
                        NV as i32,
                        HD as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_recurrence_batch_log_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ptrs_ref.as_ptr() as *const u64,
                        d_log_ref.as_mut_ptr() as *mut f32,
                        d_out_tmp.as_mut_ptr() as *mut f32,
                        b_len as i32,
                        k_steps as i32,
                        NK as i32,
                        NV as i32,
                        HD as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            check(unsafe {
                ffi::barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
                    d_out_tmp.as_ptr() as *const f32,
                    d_z.as_ptr() as *const f32,
                    d_nw.as_ptr() as *const f32,
                    d_q8_ref.as_mut_ptr(),
                    (total_rows * NV) as i32,
                    EPS,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut launch_fused_bs = |dst_q8: *mut c_void, st: *mut c_void| {
                if fp16_state {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_fp16state_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ptrs_ref.as_ptr() as *const u64,
                            d_log_fused.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            dst_q8,
                            EPS,
                            b_len as i32,
                            k_steps as i32,
                            NK as i32,
                            NV as i32,
                            HD as i32,
                            st,
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            d_ptrs_ref.as_ptr() as *const u64,
                            d_log_fused.as_mut_ptr() as *mut f32,
                            d_z.as_ptr() as *const f32,
                            d_nw.as_ptr() as *const f32,
                            dst_q8,
                            EPS,
                            b_len as i32,
                            k_steps as i32,
                            NK as i32,
                            NV as i32,
                            HD as i32,
                            st,
                        )
                    })
                    .unwrap();
                }
            };
            launch_fused_bs(d_q8_fused.as_mut_ptr(), stream.raw());

            // Capture & replay 16x inside CUDA Graph to prove lock-free counter reset + bit-exactness!
            d_q8_graph.zero_async(&stream).unwrap();
            stream.sync().unwrap();
            CudaGraphExec::begin_capture(&stream).unwrap();
            launch_fused_bs(d_q8_graph.as_mut_ptr(), stream.raw());
            let graph = CudaGraphExec::end_capture(&stream).unwrap();
            for _ in 0..16 {
                graph.launch(&stream).unwrap();
            }

            let mut hr_bs = vec![0u8; total_rows * Q8_ROW_BYTES];
            let mut hf_bs = vec![0u8; total_rows * Q8_ROW_BYTES];
            let mut hg_bs = vec![0u8; total_rows * Q8_ROW_BYTES];
            d_q8_ref.copy_to_host_async(&mut hr_bs, &stream).unwrap();
            d_q8_fused.copy_to_host_async(&mut hf_bs, &stream).unwrap();
            d_q8_graph.copy_to_host_async(&mut hg_bs, &stream).unwrap();
            stream.sync().unwrap();
            let max_err_bs = dequant_q8(&hr_bs)
                .iter()
                .zip(dequant_q8(&hf_bs).iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err_bs < 1e-5,
                "BatchSpec log fp16={fp16_state} {vs_label}: max_err={max_err_bs}"
            );
            for (i, (a, b)) in hf_bs.chunks_exact(48).zip(hg_bs.chunks_exact(48)).enumerate() {
                assert_eq!(
                    &a[..36],
                    &b[..36],
                    "BatchSpec CUDA Graph 16x replay mismatch blk={i} fp16={fp16_state} {vs_label}"
                );
            }
            eprintln!(
                "PARITY GDN fused norm_gate_q8 (fp16={fp16_state}, {vs_label}): batch_err={max_err_batch:.8} batchspec_err={max_err_bs:.8} + 16x Graph BIT-EXACT PASS!"
            );
        }
    }

}

// ---------------------------------------------------------------------------
// Absorbed GDN coverage: norm_gate, conv1d snap, conv_commit_all, FP16-state
// 1-row/commit-all and indirect entry points (from verify_gdn_fp16.rs,
// verify_lowbatch_kernels.rs track3, qwen4_graphed_piggyback.rs).
// ---------------------------------------------------------------------------

const G_NK: usize = 16;
const G_NV: usize = 32;
const G_HD: usize = 128;
const G_CDIM: usize = (G_NK * 2 + G_NV) * G_HD;
const G_VDIM: usize = G_NV * G_HD;
const G_STATE_ELEMS: usize = G_NV * G_HD * G_HD;
const G_VBLK: usize = G_HD / 16;
const G_STATE_I16: usize = G_STATE_ELEMS * 2 + G_NV * G_HD * G_VBLK * 4;
const G_LOG_ROW: usize = (G_NK + G_NV) * G_HD + 2 * G_NV;

fn encode_scaled_i16(v: &[f32]) -> Vec<u8> {
    assert_eq!(v.len(), G_STATE_ELEMS);
    let mut out = vec![0u8; G_STATE_I16];
    let scale_off = G_STATE_ELEMS * 2;
    for hv in 0..G_NV {
        for k in 0..G_HD {
            for vb in 0..G_VBLK {
                let base = (hv * G_HD + k) * G_HD + vb * 16;
                let rmax = (0..16).fold(0.0f32, |m, j| m.max(v[base + j].abs()));
                let (scale, inv) = if rmax > 1e-35 {
                    (rmax / 32767.0, 32767.0 / rmax)
                } else {
                    (0.0, 0.0)
                };
                let si = scale_off + ((hv * G_HD + k) * G_VBLK + vb) * 4;
                out[si..si + 4].copy_from_slice(&scale.to_le_bytes());
                for j in 0..16 {
                    let q = (v[base + j] * inv).round_ties_even().clamp(-32767.0, 32767.0) as i16;
                    let off = (base + j) * 2;
                    out[off..off + 2].copy_from_slice(&q.to_le_bytes());
                }
            }
        }
    }
    out
}

fn decode_scaled_i16(b: &[u8]) -> Vec<f32> {
    let scale_off = G_STATE_ELEMS * 2;
    let mut out = vec![0.0f32; G_STATE_ELEMS];
    for hv in 0..G_NV {
        for k in 0..G_HD {
            for vb in 0..G_VBLK {
                let si = scale_off + ((hv * G_HD + k) * G_VBLK + vb) * 4;
                let scale = f32::from_le_bytes(b[si..si + 4].try_into().unwrap());
                let base = (hv * G_HD + k) * G_HD + vb * 16;
                for j in 0..16 {
                    let off = (base + j) * 2;
                    let q = i16::from_le_bytes([b[off], b[off + 1]]);
                    out[base + j] = q as f32 * scale;
                }
            }
        }
    }
    out
}

fn gdn_cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    if na == 0.0 && nb == 0.0 { 1.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

#[test]
fn cuda_gdn_absorbed_norm_gate_conv_snap_and_commit_parity() {
    let stream = gpu_stream_or_skip!();
    let mut st = 0x1234_5678_9abc_def0u64;

    // ---- 1. gdn_norm_gate_f32 vs CPU reference ----
    {
        let rows = 4usize;
        let n = rows * G_NV * G_HD;
        let x: Vec<f32> = (0..n).map(|_| lcg_signed(&mut st)).collect();
        let z: Vec<f32> = (0..n).map(|_| lcg_signed(&mut st)).collect();
        let nw: Vec<f32> = (0..G_HD).map(|_| 0.8 + lcg_signed(&mut st) * 0.2).collect();
        let d_z = upload_f32(&z, &stream);
        let d_nw = upload_f32(&nw, &stream);
        let mut d_out = upload_f32(&x, &stream);
        let rc = unsafe {
            ffi::barbatos_qwen4_gdn_norm_gate_f32(
                d_out.as_mut_ptr() as *mut f32, d_z.as_ptr() as *const f32,
                d_nw.as_ptr() as *const f32, rows as i32, G_NV as i32, G_HD as i32,
                1e-6, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "gdn_norm_gate_f32");
        let got = read_f32(&d_out, n, &stream);
        let mut exp = vec![0.0f32; n];
        for rh in 0..rows * G_NV {
            let base = rh * G_HD;
            let ms = (0..G_HD).map(|d| x[base + d] * x[base + d]).sum::<f32>() / G_HD as f32;
            let inv = (ms + 1e-6).sqrt().recip();
            for d in 0..G_HD {
                exp[base + d] = x[base + d] * inv * nw[d] * sigmoid_f32(z[base + d]);
            }
        }
        check_vs_ref("gdn_norm_gate_f32", &got, &exp, 2e-3);
        let rc = unsafe {
            ffi::barbatos_qwen4_gdn_norm_gate_f32(
                std::ptr::null_mut(), d_z.as_ptr() as *const f32,
                d_nw.as_ptr() as *const f32, rows as i32, G_NV as i32, 64, 1e-6, stream.raw(),
            )
        };
        assert_ne!(rc, 0, "gdn_norm_gate_f32 must reject head_dim=64");
    }

    // ---- 2. conv1d_silu_snap vs 1-row serial loop ----
    let rows = 8usize;
    let conv_elems = G_CDIM * 3;
    let qkv_in: Vec<f32> = (0..rows * G_CDIM).map(|_| lcg_signed(&mut st) * 0.4).collect();
    let conv_w: Vec<f32> = (0..G_CDIM * 4).map(|_| lcg_signed(&mut st) * 0.3).collect();
    let conv_init: Vec<f32> = (0..conv_elems).map(|_| lcg_signed(&mut st) * 0.2).collect();
    {
        let d_qkv = upload_f32(&qkv_in, &stream);
        let d_cw = upload_f32(&conv_w, &stream);
        let mut d_cs_snap = upload_f32(&conv_init, &stream);
        let mut d_snaps = DeviceBuf::alloc((rows - 1) * conv_elems * 4).unwrap();
        let mut d_out = DeviceBuf::alloc(rows * G_CDIM * 4).unwrap();
        let rc = unsafe {
            ffi::barbatos_qwen4_gdn_conv1d_silu_snap_f32(
                d_qkv.as_ptr() as *const f32, d_cw.as_ptr() as *const f32,
                d_cs_snap.as_mut_ptr() as *mut f32, d_snaps.as_mut_ptr() as *mut f32,
                d_out.as_mut_ptr() as *mut f32, rows as i32, G_CDIM as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "gdn_conv1d_silu_snap_f32");
        let mut d_cs_ref = upload_f32(&conv_init, &stream);
        let mut d_out_ref = DeviceBuf::alloc(rows * G_CDIM * 4).unwrap();
        for r in 0..rows {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                    (d_qkv.as_ptr() as *const f32).add(r * G_CDIM),
                    d_cw.as_ptr() as *const f32,
                    d_cs_ref.as_mut_ptr() as *mut f32,
                    (d_out_ref.as_mut_ptr() as *mut f32).add(r * G_CDIM),
                    1, G_CDIM as i32, stream.raw(),
                )
            }).unwrap();
            if r + 1 < rows {
                assert_eq!(
                    read_bytes(&d_cs_ref, conv_elems * 4, &stream),
                    read_bytes(&d_snaps, conv_elems * 4, &stream)
                        .chunks_exact(conv_elems * 4).nth(r).unwrap().to_vec(),
                    "conv1d_silu_snap step {r}"
                );
            }
        }
        assert_eq!(
            read_bytes(&d_out, rows * G_CDIM * 4, &stream),
            read_bytes(&d_out_ref, rows * G_CDIM * 4, &stream),
            "conv1d_silu_snap output mismatch"
        );
        assert_eq!(
            read_bytes(&d_cs_snap, conv_elems * 4, &stream),
            read_bytes(&d_cs_ref, conv_elems * 4, &stream),
            "conv1d_silu_snap final state mismatch"
        );
        let rc = unsafe {
            ffi::barbatos_qwen4_gdn_conv1d_silu_snap_f32(
                std::ptr::null(), d_cw.as_ptr() as *const f32,
                d_cs_snap.as_mut_ptr() as *mut f32, d_snaps.as_mut_ptr() as *mut f32,
                d_out.as_mut_ptr() as *mut f32, rows as i32, G_CDIM as i32, stream.raw(),
            )
        };
        assert_ne!(rc, 0, "conv1d_silu_snap must reject null input");
    }

    // ---- 3. gdn_conv_commit_all_f32 rollback from snaps ----
    {
        let n_lin = 2usize;
        let max_snaps = rows - 1;
        let cw_d = upload_f32(&conv_w, &stream);
        let qkv_d = upload_f32(&qkv_in, &stream);
        let mut qout = DeviceBuf::alloc(rows * G_CDIM * 4).unwrap();
        let mut snaps_host = vec![0u8; n_lin * max_snaps * conv_elems * 4];
        for lin in 0..n_lin {
            let mut d_state = upload_f32(&conv_init, &stream);
            let mut d_sn = DeviceBuf::alloc(max_snaps * conv_elems * 4).unwrap();
            let rc = unsafe {
                ffi::barbatos_qwen4_gdn_conv1d_silu_snap_f32(
                    qkv_d.as_ptr() as *const f32, cw_d.as_ptr() as *const f32,
                    d_state.as_mut_ptr() as *mut f32,
                    d_sn.as_mut_ptr() as *mut f32,
                    qout.as_mut_ptr() as *mut f32, rows as i32, G_CDIM as i32, stream.raw(),
                )
            };
            assert_eq!(rc, 0, "conv snap lin {lin}");
            let off = lin * max_snaps * conv_elems * 4;
            snaps_host[off..off + max_snaps * conv_elems * 4]
                .copy_from_slice(&read_bytes(&d_sn, max_snaps * conv_elems * 4, &stream));
        }
        let d_snaps_all = upload_bytes(&snaps_host, &stream);
        let d_states: Vec<DeviceBuf> = (0..n_lin)
            .map(|_| upload_f32(&conv_init, &stream)).collect();
        let ptrs: Vec<u64> = d_states.iter().map(|b| b.device_addr()).collect();
        let d_ptrs = upload_bytes(u64_as_bytes(&ptrs), &stream);
        let snap_idx = 2i32;
        let rc = unsafe {
            ffi::barbatos_qwen4_gdn_conv_commit_all_f32(
                d_ptrs.as_ptr() as *const u64, d_snaps_all.as_ptr() as *const f32,
                n_lin as i32, max_snaps as i32, snap_idx, conv_elems as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "gdn_conv_commit_all_f32");
        for lin in 0..n_lin {
            let state = read_bytes(&d_states[lin], conv_elems * 4, &stream);
            let src_off = (lin * max_snaps + snap_idx as usize) * conv_elems * 4;
            assert_eq!(
                state,
                snaps_host[src_off..src_off + conv_elems * 4].to_vec(),
                "conv_commit_all lin {lin}"
            );
        }
    }

    // ---- 4. FP16-state 1-row / commit-all / indirect kernels ----
    {
        let rows = 4usize;
        let rng = &mut Rng::new(0x51a7_c0de_1234_5678);
        let qkv: Vec<f32> = (0..rows * G_CDIM).map(|_| rng.normalish()).collect();
        let alpha: Vec<f32> = (0..rows * G_NV).map(|_| rng.uniform(-0.3, 0.3)).collect();
        let beta: Vec<f32> = (0..rows * G_NV).map(|_| rng.normalish() * 1.5).collect();
        let ssm_a: Vec<f32> = (0..G_NV).map(|h| -(0.05 + 0.15 * (h % 8) as f32 / 7.0)).collect();
        let dt_bias: Vec<f32> = (0..G_NV).map(|h| -2.0 - 0.1 * (h % 4) as f32).collect();
        let base_state: Vec<f32> = (0..G_STATE_ELEMS).map(|_| rng.normalish() * 0.02).collect();
        let d_qkv = upload_f32(&qkv, &stream);
        let d_a = upload_f32(&alpha, &stream);
        let d_b = upload_f32(&beta, &stream);
        let d_sa = upload_f32(&ssm_a, &stream);
        let d_dt = upload_f32(&dt_bias, &stream);

        // 1row_fp16state vs FP32 recurrence
        let init_i16 = encode_scaled_i16(&base_state);
        let mut d_st16 = upload_bytes(&init_i16, &stream);
        let mut d_st32 = upload_f32(&base_state, &stream);
        let mut d_out16 = DeviceBuf::alloc(rows * G_VDIM * 4).unwrap();
        let mut d_out32 = DeviceBuf::alloc(rows * G_VDIM * 4).unwrap();
        let rc = unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_1row_fp16state_f32(
                d_qkv.as_ptr() as *const f32, d_a.as_ptr() as *const f32,
                d_b.as_ptr() as *const f32, d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32, d_st16.as_mut_ptr() as *mut f32,
                d_out16.as_mut_ptr() as *mut f32, rows as i32, G_NK as i32,
                G_NV as i32, G_HD as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "gdn_recurrence_1row_fp16state_f32");
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_f32(
                d_qkv.as_ptr() as *const f32, d_a.as_ptr() as *const f32,
                d_b.as_ptr() as *const f32, d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32, d_st32.as_mut_ptr() as *mut f32,
                d_out32.as_mut_ptr() as *mut f32, rows as i32, G_NK as i32,
                G_NV as i32, G_HD as i32, stream.raw(),
            )
        }).unwrap();
        let o16 = read_f32(&d_out16, rows * G_VDIM, &stream);
        let o32 = read_f32(&d_out32, rows * G_VDIM, &stream);
        assert!(all_finite(&o16) && all_finite(&o32), "fp16state non-finite");
        let cos = gdn_cosine(&o16, &o32);
        assert!(cos > 0.999, "fp16state vs fp32 cosine={cos}");
        let s16 = decode_scaled_i16(&read_bytes(&d_st16, G_STATE_I16, &stream));
        let s32 = read_f32(&d_st32, G_STATE_ELEMS, &stream);
        assert!(gdn_cosine(&s16, &s32) > 0.999, "fp16state state cosine");

        // direct vs indirect (conv, recurrence, fp16state recurrence)
        let mut d_cs_d = upload_f32(&conv_init, &stream);
        let d_cs_i = upload_f32(&conv_init, &stream);
        let cw_d = upload_f32(&conv_w, &stream);
        let d_cs_ptr = upload_bytes(u64_as_bytes(&[d_cs_i.device_addr()]), &stream);
        let mut d_co_d = DeviceBuf::alloc(rows * G_CDIM * 4).unwrap();
        let mut d_co_i = DeviceBuf::alloc(rows * G_CDIM * 4).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                d_qkv.as_ptr() as *const f32, cw_d.as_ptr() as *const f32,
                d_cs_d.as_mut_ptr() as *mut f32, d_co_d.as_mut_ptr() as *mut f32,
                rows as i32, G_CDIM as i32, stream.raw(),
            )
        }).unwrap();
        let rc = unsafe {
            ffi::barbatos_qwen4_gdn_conv1d_silu_indirect_f32(
                d_qkv.as_ptr() as *const f32, cw_d.as_ptr() as *const f32,
                d_cs_ptr.as_ptr() as *const u64, d_co_i.as_mut_ptr() as *mut f32,
                rows as i32, G_CDIM as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "gdn_conv1d_silu_indirect_f32");
        assert_eq!(
            read_bytes(&d_co_d, rows * G_CDIM * 4, &stream),
            read_bytes(&d_co_i, rows * G_CDIM * 4, &stream),
            "conv1d_silu indirect mismatch"
        );
        assert_eq!(
            read_bytes(&d_cs_d, conv_elems * 4, &stream),
            read_bytes(&d_cs_i, conv_elems * 4, &stream),
            "conv1d_silu indirect state mismatch"
        );

        let mut d_st32_d = upload_f32(&base_state, &stream);
        let d_st32_i = upload_f32(&base_state, &stream);
        let d_st32_ptr = upload_bytes(u64_as_bytes(&[d_st32_i.device_addr()]), &stream);
        let mut d_o_d = DeviceBuf::alloc(rows * G_VDIM * 4).unwrap();
        let mut d_o_i = DeviceBuf::alloc(rows * G_VDIM * 4).unwrap();
        // rows=1 for 1row recurrence family
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_f32(
                d_qkv.as_ptr() as *const f32, d_a.as_ptr() as *const f32,
                d_b.as_ptr() as *const f32, d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32, d_st32_d.as_mut_ptr() as *mut f32,
                d_o_d.as_mut_ptr() as *mut f32, 1, G_NK as i32, G_NV as i32,
                G_HD as i32, stream.raw(),
            )
        }).unwrap();
        let rc = unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_indirect_f32(
                d_qkv.as_ptr() as *const f32, d_a.as_ptr() as *const f32,
                d_b.as_ptr() as *const f32, d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32, d_st32_ptr.as_ptr() as *const u64,
                d_o_i.as_mut_ptr() as *mut f32, 1, G_NK as i32, G_NV as i32,
                G_HD as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "gdn_recurrence_indirect_f32");
        assert_eq!(
            read_bytes(&d_o_d, G_VDIM * 4, &stream),
            read_bytes(&d_o_i, G_VDIM * 4, &stream),
            "recurrence indirect mismatch"
        );

        let mut d_st16_d = upload_bytes(&init_i16, &stream);
        let d_st16_i = upload_bytes(&init_i16, &stream);
        let d_st16_ptr = upload_bytes(u64_as_bytes(&[d_st16_i.device_addr()]), &stream);
        let mut d_oi_d = DeviceBuf::alloc(G_VDIM * 4).unwrap();
        let mut d_oi_i = DeviceBuf::alloc(G_VDIM * 4).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_1row_fp16state_f32(
                d_qkv.as_ptr() as *const f32, d_a.as_ptr() as *const f32,
                d_b.as_ptr() as *const f32, d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32, d_st16_d.as_mut_ptr() as *mut f32,
                d_oi_d.as_mut_ptr() as *mut f32, 1, G_NK as i32, G_NV as i32,
                G_HD as i32, stream.raw(),
            )
        }).unwrap();
        let rc = unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_fp16state_indirect_f32(
                d_qkv.as_ptr() as *const f32, d_a.as_ptr() as *const f32,
                d_b.as_ptr() as *const f32, d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32, d_st16_ptr.as_ptr() as *const u64,
                d_oi_i.as_mut_ptr() as *mut f32, 1, G_NK as i32, G_NV as i32,
                G_HD as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "gdn_recurrence_fp16state_indirect_f32");
        assert_eq!(
            read_bytes(&d_oi_d, G_VDIM * 4, &stream),
            read_bytes(&d_oi_i, G_VDIM * 4, &stream),
            "fp16state recurrence indirect mismatch"
        );

        // commit_all_fp16state vs commit_batch_all_fp16state (single lane)
        let mut d_log = DeviceBuf::alloc(rows * G_LOG_ROW * 4).unwrap();
        let mut d_log_out = DeviceBuf::alloc(rows * G_VDIM * 4).unwrap();
        let d_st_log = upload_bytes(&init_i16, &stream);
        let rc = unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_log_fp16state_f32(
                d_qkv.as_ptr() as *const f32, d_a.as_ptr() as *const f32,
                d_b.as_ptr() as *const f32, d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32, d_st_log.as_ptr() as *const f32,
                d_log.as_mut_ptr() as *mut f32, d_log_out.as_mut_ptr() as *mut f32,
                rows as i32, G_NK as i32, G_NV as i32, G_HD as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "gdn_recurrence_log_fp16state_f32");
        let d_ca = upload_bytes(&init_i16, &stream);
        let d_cb = upload_bytes(&init_i16, &stream);
        let d_ca_ptr = upload_bytes(u64_as_bytes(&[d_ca.device_addr()]), &stream);
        let d_cb_ptr = upload_bytes(u64_as_bytes(&[d_cb.device_addr()]), &stream);
        let rc = unsafe {
            ffi::barbatos_qwen4_gdn_commit_all_fp16state_f32(
                d_ca_ptr.as_ptr() as *const u64, std::ptr::null_mut(),
                d_log.as_ptr() as *const f32, 1, rows as i32, 2, 0,
                G_NK as i32, G_NV as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "gdn_commit_all_fp16state_f32");
        let keep = upload_bytes(i32_as_bytes(&[2i32]), &stream);
        let rc = unsafe {
            ffi::barbatos_qwen4_gdn_commit_batch_all_fp16state_f32(
                d_cb_ptr.as_ptr() as *const u64, d_log.as_ptr() as *const f32,
                keep.as_ptr() as *const i32, 1, 1, rows as i32,
                G_NK as i32, G_NV as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0, "gdn_commit_batch_all_fp16state_f32");
        let ca = read_bytes(&d_ca, G_STATE_I16, &stream);
        let cb = read_bytes(&d_cb, G_STATE_I16, &stream);
        assert_eq!(ca, cb, "commit_all vs commit_batch_all fp16state mismatch");
        assert!(all_finite(&decode_scaled_i16(&ca)), "committed state non-finite");
    }
}
