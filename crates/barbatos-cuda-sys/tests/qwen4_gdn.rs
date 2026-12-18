mod common;

use std::ffi::c_void;

use barbatos_cuda_sys::*;
#[allow(unused_imports)]
use common::{bytes_as_f32, bytes_as_i32, f32_as_bytes};

#[test]
fn cuda_qwen4_hc_gdn_qsa_ple_and_dual_ops_hardware_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    let _info = init_device(0).expect("CUDA device 0");
    let stream = CudaStream::new().unwrap();

    let f32_bytes = f32_as_bytes;
    let bytes_f32 = bytes_as_f32;

    // 1. Qwen4 HC exact FP32 (compiled WITHOUT --use_fast_math)
    {
        const ROWS: usize = 2;
        const H: usize = 64;
        const HC: usize = 4;
        let x: Vec<f32> = (0..ROWS * H)
            .map(|i| ((i as f32 * 0.13).sin()) * 0.5)
            .collect();
        let w: Vec<f32> = (0..HC * H)
            .map(|i| 1.0 + 0.05 * ((i as f32 * 0.07).cos()))
            .collect();
        let up: Vec<f32> = (0..ROWS * HC * H)
            .map(|i| ((i as f32 * 0.11).cos()) * 0.4)
            .collect();
        let inj: Vec<f32> = vec![0.2, -0.3, 0.5, 0.1, -0.1, 0.4, 0.0, 0.25];
        let branch: Vec<f32> = (0..ROWS * H)
            .map(|i| ((i as f32 * 0.19).sin()) * 0.3)
            .collect();

        let mut d_x = DeviceBuf::alloc(ROWS * H * 4).unwrap();
        let mut d_h = DeviceBuf::alloc(ROWS * HC * H * 4).unwrap();
        let mut d_h0 = DeviceBuf::alloc(ROWS * HC * H * 4).unwrap();
        let mut d_w = DeviceBuf::alloc(HC * H * 4).unwrap();
        let mut d_hn = DeviceBuf::alloc(ROWS * HC * H * 4).unwrap();
        let mut d_up = DeviceBuf::alloc(ROWS * HC * H * 4).unwrap();
        let mut d_mix = DeviceBuf::alloc(ROWS * H * 4).unwrap();
        let mut d_inj = DeviceBuf::alloc(ROWS * HC * 4).unwrap();
        let mut d_br = DeviceBuf::alloc(ROWS * H * 4).unwrap();

        d_x.copy_from_host_async(f32_bytes(&x), &stream).unwrap();
        d_w.copy_from_host_async(f32_bytes(&w), &stream).unwrap();
        d_up.copy_from_host_async(f32_bytes(&up), &stream).unwrap();
        d_inj
            .copy_from_host_async(f32_bytes(&inj), &stream)
            .unwrap();
        d_br.copy_from_host_async(f32_bytes(&branch), &stream)
            .unwrap();

        check(unsafe {
            ffi::barbatos_qwen4_hc_expand_f32(
                d_x.as_ptr() as *const f32,
                d_h.as_mut_ptr() as *mut f32,
                ROWS as i32,
                H as i32,
                HC as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                d_h0.as_mut_ptr(),
                d_h.as_ptr(),
                ROWS * HC * H * 4,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
                d_h.as_ptr() as *const f32,
                d_w.as_ptr() as *const f32,
                d_hn.as_mut_ptr() as *mut f32,
                ROWS as i32,
                H as i32,
                HC as i32,
                1e-6,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_hc_mix_f32(
                d_hn.as_ptr() as *const f32,
                d_up.as_ptr() as *const f32,
                d_mix.as_mut_ptr() as *mut f32,
                ROWS as i32,
                H as i32,
                HC as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_hc_inject_add_f32(
                d_h.as_mut_ptr() as *mut f32,
                d_br.as_ptr() as *const f32,
                d_inj.as_ptr() as *const f32,
                ROWS as i32,
                H as i32,
                HC as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_loop_exit_blend_f32(
                d_h0.as_ptr() as *const f32,
                d_h.as_mut_ptr() as *mut f32,
                (ROWS * HC * H) as i32,
                0.35,
                stream.raw(),
            )
        })
        .unwrap();

        // Adaptive Gen-5 contraction-gated norm-preserving HC loop blend hardware test:
        // Stream 0: clean refinement (cos ~ 0.85, moderate delta) -> boosts/preserves alpha
        // Stream 1: divergent norm blowup (3x norm, anti-aligned) -> clamps rho=0.85 and damps alpha -> 0.08!
        let mut h0_ad = vec![0.0f32; HC * H];
        let mut h1_ad = vec![0.0f32; HC * H];
        for c in 0..H {
            h0_ad[c] = if c % 2 == 0 { 1.0 } else { 0.0 };
            h1_ad[c] = if c % 2 == 0 { 0.9 } else { 0.45 };
            h0_ad[H + c] = 1.0;
            h1_ad[H + c] = -3.0; // divergent + 3x norm blowup!
            h0_ad[2 * H + c] = 1.0;
            h1_ad[2 * H + c] = 1.0;
            h0_ad[3 * H + c] = 1.0;
            h1_ad[3 * H + c] = 1.0;
        }
        let mut d_a0 = DeviceBuf::alloc(HC * H * 4).unwrap();
        let mut d_a1 = DeviceBuf::alloc(HC * H * 4).unwrap();
        let mut d_dr = DeviceBuf::alloc(HC * 4).unwrap();
        d_a0.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(h0_ad.as_ptr() as *const u8, HC * H * 4) },
            &stream,
        )
        .unwrap();
        d_a1.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(h1_ad.as_ptr() as *const u8, HC * H * 4) },
            &stream,
        )
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_loop_adaptive_blend_f32(
                d_a0.as_ptr() as *const f32,
                d_a1.as_mut_ptr() as *mut f32,
                d_dr.as_mut_ptr() as *mut f32,
                1,
                H as i32,
                HC as i32,
                0.35,
                stream.raw(),
            )
        })
        .unwrap();
        let mut out_ad = vec![0.0f32; HC * H];
        let mut out_dr = vec![0.0f32; HC];
        d_a1.copy_to_host_async(
            unsafe { std::slice::from_raw_parts_mut(out_ad.as_mut_ptr() as *mut u8, HC * H * 4) },
            &stream,
        )
        .unwrap();
        d_dr.copy_to_host_async(
            unsafe { std::slice::from_raw_parts_mut(out_dr.as_mut_ptr() as *mut u8, HC * 4) },
            &stream,
        )
        .unwrap();
        stream.sync().unwrap();
        assert!(
            out_dr[0] > 0.3 && out_dr[0] < 0.7,
            "expected moderate angular drift on stream 0, got {}",
            out_dr[0]
        );
        assert!(
            out_dr[1] > 1.9,
            "expected max angular drift (~2.0) on anti-aligned stream 1, got {}",
            out_dr[1]
        );
        // Anti-aligned divergent stream 1 must cleanly fall back to pure Pass 0 (+1.0)!
        assert!(
            (out_ad[H] - 1.0).abs() < 1e-4,
            "anti-aligned stream 1 should fall back to Pass 0 (+1.0), got {}",
            out_ad[H]
        );

        // Sparse QSA deadlock-free test at seq_len = 2400 > budget (2048)!
        {
            const MAX_CTX: usize = 2560;
            const POS: i32 = 2400;
            const NH: usize = 16;
            const NHK: usize = 2;
            const HD: usize = 256;
            let mut d_q = DeviceBuf::alloc(NH * HD * 4).unwrap();
            let mut d_g = DeviceBuf::alloc(NH * HD * 4).unwrap();
            let mut d_kc = DeviceBuf::alloc(MAX_CTX * NHK * HD).unwrap();
            let mut d_vc = DeviceBuf::alloc(MAX_CTX * NHK * HD).unwrap();
            let mut d_iq = DeviceBuf::alloc(4 * 128 * 4).unwrap();
            let mut d_ib = DeviceBuf::alloc((MAX_CTX / 4) * 128).unwrap();
            let mut d_out = DeviceBuf::alloc(NH * HD * 4).unwrap();
            d_q.zero_async(&stream).unwrap();
            d_g.zero_async(&stream).unwrap();
            d_kc.zero_async(&stream).unwrap();
            d_vc.zero_async(&stream).unwrap();
            d_iq.zero_async(&stream).unwrap();
            d_ib.zero_async(&stream).unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_f32(
                    d_q.as_ptr() as *const f32,
                    d_g.as_ptr() as *const f32,
                    d_kc.as_ptr() as *const u8,
                    d_vc.as_ptr() as *const u8,
                    d_iq.as_ptr() as *const f32,
                    d_ib.as_ptr() as *const u8,
                    d_out.as_mut_ptr() as *mut f32,
                    1,
                    POS,
                    NH as i32,
                    NHK as i32,
                    HD as i32,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut out_qsa = vec![0.0f32; NH * HD];
            d_out
                .copy_to_host_async(
                    unsafe {
                        std::slice::from_raw_parts_mut(out_qsa.as_mut_ptr() as *mut u8, NH * HD * 4)
                    },
                    &stream,
                )
                .unwrap();
            stream.sync().unwrap();
            assert!(
                out_qsa.iter().all(|v| v.is_finite()),
                "sparse QSA >2048 produced non-finite output"
            );
        }

        let mut out_mix_b = vec![0u8; ROWS * H * 4];
        let mut out_h_b = vec![0u8; ROWS * HC * H * 4];
        d_mix.copy_to_host_async(&mut out_mix_b, &stream).unwrap();
        d_h.copy_to_host_async(&mut out_h_b, &stream).unwrap();
        stream.sync().unwrap();

        // Exact CPU reference check
        let out_mix = bytes_f32(&out_mix_b);
        let out_h = bytes_f32(&out_h_b);
        for r in 0..ROWS {
            let sq: f32 = (0..H).map(|c| x[r * H + c] * x[r * H + c]).sum();
            let inv_rms = 1.0 / (sq / H as f32 + 1e-6).sqrt();
            for c in 0..H {
                let mut ref_mix = 0.0f32;
                for s in 0..HC {
                    let hn = x[r * H + c] * inv_rms * w[s * H + c];
                    let u = up[(r * HC + s) * H + c];
                    ref_mix += (1.0 / (1.0 + (-u).exp())) * hn;
                    let iw = 2.0 / (1.0 + (-inj[r * HC + s] / 4.0).exp());
                    let h1 = x[r * H + c] + branch[r * H + c] * iw;
                    let ref_blend = 0.65 * x[r * H + c] + 0.35 * h1;
                    assert!((out_h[(r * HC + s) * H + c] - ref_blend).abs() < 1e-5);
                }
                assert!((out_mix[r * H + c] - ref_mix / 4.0).abs() < 1e-5);
            }
        }
    }

    // 2. Qwen4 GDN conv1d + 3-step delta-rule recurrence + gated norm parity
    {
        const ROWS: usize = 3;
        const NK: usize = 16;
        const NV: usize = 32;
        const D: usize = 128;
        const CDIM: usize = (NK * 2 + NV) * D; // 8192
        let qkv_in: Vec<f32> = (0..ROWS * CDIM)
            .map(|i| ((i as f32 * 0.017).sin()) * 0.25)
            .collect();
        let conv_w: Vec<f32> = (0..CDIM * 4)
            .map(|i| ((i as f32 * 0.031).cos()) * 0.2)
            .collect();
        let alpha: Vec<f32> = vec![0.1; ROWS * NV];
        let beta: Vec<f32> = vec![0.2; ROWS * NV];
        let ssm_a: Vec<f32> = vec![-0.5; NV];
        let dt_b: Vec<f32> = vec![0.05; NV];
        let z: Vec<f32> = (0..ROWS * NV * D)
            .map(|i| ((i as f32 * 0.023).sin()) * 0.5)
            .collect();
        let norm_w: Vec<f32> = (0..D)
            .map(|i| 0.8 + 0.1 * (i as f32 * 0.05).cos())
            .collect();

        let mut d_qkv = DeviceBuf::alloc(qkv_in.len() * 4).unwrap();
        let mut d_cw = DeviceBuf::alloc(conv_w.len() * 4).unwrap();
        let mut d_cst = DeviceBuf::alloc(CDIM * 3 * 4).unwrap();
        let mut d_qkv_s = DeviceBuf::alloc(qkv_in.len() * 4).unwrap();
        let mut d_al = DeviceBuf::alloc(alpha.len() * 4).unwrap();
        let mut d_be = DeviceBuf::alloc(beta.len() * 4).unwrap();
        let mut d_a = DeviceBuf::alloc(ssm_a.len() * 4).unwrap();
        let mut d_dt = DeviceBuf::alloc(dt_b.len() * 4).unwrap();
        let mut d_ssm = DeviceBuf::alloc(NV * D * D * 4).unwrap();
        let mut d_out = DeviceBuf::alloc(ROWS * NV * D * 4).unwrap();
        let mut d_z = DeviceBuf::alloc(z.len() * 4).unwrap();
        let mut d_nw = DeviceBuf::alloc(norm_w.len() * 4).unwrap();

        d_qkv
            .copy_from_host_async(f32_bytes(&qkv_in), &stream)
            .unwrap();
        d_cw.copy_from_host_async(f32_bytes(&conv_w), &stream)
            .unwrap();
        d_cst.zero_async(&stream).unwrap();
        d_al.copy_from_host_async(f32_bytes(&alpha), &stream)
            .unwrap();
        d_be.copy_from_host_async(f32_bytes(&beta), &stream)
            .unwrap();
        d_a.copy_from_host_async(f32_bytes(&ssm_a), &stream)
            .unwrap();
        d_dt.copy_from_host_async(f32_bytes(&dt_b), &stream)
            .unwrap();
        d_ssm.zero_async(&stream).unwrap();
        d_z.copy_from_host_async(f32_bytes(&z), &stream).unwrap();
        d_nw.copy_from_host_async(f32_bytes(&norm_w), &stream)
            .unwrap();

        check(unsafe {
            ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                d_qkv.as_ptr() as *const f32,
                d_cw.as_ptr() as *const f32,
                d_cst.as_mut_ptr() as *mut f32,
                d_qkv_s.as_mut_ptr() as *mut f32,
                ROWS as i32,
                CDIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_f32(
                d_qkv_s.as_ptr() as *const f32,
                d_al.as_ptr() as *const f32,
                d_be.as_ptr() as *const f32,
                d_a.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                d_ssm.as_mut_ptr() as *mut f32,
                d_out.as_mut_ptr() as *mut f32,
                ROWS as i32,
                NK as i32,
                NV as i32,
                D as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_norm_gate_f32(
                d_out.as_mut_ptr() as *mut f32,
                d_z.as_ptr() as *const f32,
                d_nw.as_ptr() as *const f32,
                ROWS as i32,
                NV as i32,
                D as i32,
                1e-6,
                stream.raw(),
            )
        })
        .unwrap();

        let mut out_b = vec![0u8; ROWS * NV * D * 4];
        d_out.copy_to_host_async(&mut out_b, &stream).unwrap();
        stream.sync().unwrap();
        let out = bytes_f32(&out_b);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|&v| v.abs() > 1e-4));
    }

    // 3. Dual-Motor Softmax-256 Router + GPU Top-64 Logits + Entropy + Margin + Plato's Key Diversity Gate
    {
        const VOCAB: usize = 248_320;
        const K: usize = 64;
        let mut logits = vec![-5.0f32; VOCAB];
        logits[42] = 6.0;
        logits[12345] = 4.5;
        logits[200000] = 3.0;
        let mut d_log = DeviceBuf::alloc(VOCAB * 4).unwrap();
        let mut d_ids = DeviceBuf::alloc(K * 4).unwrap();
        let mut d_prb = DeviceBuf::alloc(K * 4).unwrap();
        let mut d_ent = DeviceBuf::alloc(4).unwrap();
        let mut d_mar = DeviceBuf::alloc(4).unwrap();
        d_log
            .copy_from_host_async(f32_bytes(&logits), &stream)
            .unwrap();

        check(unsafe {
            ffi::barbatos_topk_logits_f32(
                d_log.as_ptr() as *const f32,
                d_ids.as_mut_ptr() as *mut i32,
                d_prb.as_mut_ptr() as *mut f32,
                d_ent.as_mut_ptr() as *mut f32,
                d_mar.as_mut_ptr() as *mut f32,
                1,
                VOCAB as i32,
                K as i32,
                stream.raw(),
            )
        })
        .unwrap();
        let mut ids_b = vec![0u8; K * 4];
        let mut prb_b = vec![0u8; K * 4];
        let mut ent_b = [0u8; 4];
        let mut mar_b = [0u8; 4];
        d_ids.copy_to_host_async(&mut ids_b, &stream).unwrap();
        d_prb.copy_to_host_async(&mut prb_b, &stream).unwrap();
        d_ent.copy_to_host_async(&mut ent_b, &stream).unwrap();
        d_mar.copy_to_host_async(&mut mar_b, &stream).unwrap();
        stream.sync().unwrap();

        let ids = bytes_as_i32(&ids_b);
        let prb = bytes_f32(&prb_b);
        let ent = f32::from_le_bytes(ent_b);
        let mar = f32::from_le_bytes(mar_b);
        assert_eq!(ids[0], 42);
        assert_eq!(ids[1], 12345);
        assert_eq!(ids[2], 200000);
        assert!(prb[0] > prb[1] && prb[1] > prb[2]);
        assert!((mar - (prb[0] - prb[1])).abs() < 1e-5);
        // Verify exact full-vocab Shannon entropy against FP64 CPU reference (not truncated Top-K!)
        let gmax = 6.0f64;
        let mut z = 0.0f64;
        let mut wsum = 0.0f64;
        for &v in &logits {
            let dx = v as f64 - gmax;
            let e = dx.exp();
            z += e;
            wsum += dx * e;
        }
        let exact_cpu_ent = (z.ln() - wsum / z) as f32;
        assert!(
            (ent - exact_cpu_ent).abs() < 2e-3,
            "GPU full-vocab entropy={ent} vs CPU FP64 exact={exact_cpu_ent}"
        );

        // Softmax-256 MoE router
        let mut rlog = vec![0.0f32; 256];
        for e in 0..8 {
            rlog[248 + e] = 2.0 + e as f32 * 0.5;
        }
        let mut d_rlog = DeviceBuf::alloc(256 * 4).unwrap();
        let mut d_eids = DeviceBuf::alloc(8 * 4).unwrap();
        let mut d_ew = DeviceBuf::alloc(8 * 4).unwrap();
        d_rlog
            .copy_from_host_async(f32_bytes(&rlog), &stream)
            .unwrap();
        check(unsafe {
            ffi::barbatos_moe_route_softmax(
                d_rlog.as_ptr() as *const f32,
                d_eids.as_mut_ptr() as *mut i32,
                d_ew.as_mut_ptr() as *mut f32,
                1,
                256,
                8,
                stream.raw(),
            )
        })
        .unwrap();
        let mut eids_b = vec![0u8; 8 * 4];
        let mut ew_b = vec![0u8; 8 * 4];
        d_eids.copy_to_host_async(&mut eids_b, &stream).unwrap();
        d_ew.copy_to_host_async(&mut ew_b, &stream).unwrap();
        stream.sync().unwrap();
        let eids = bytes_as_i32(&eids_b);
        let ew = bytes_f32(&ew_b);
        assert_eq!(eids[0], 255);
        assert_eq!(eids[7], 248);
        let wsum: f32 = ew.iter().sum();
        assert!(
            (wsum - 1.0).abs() < 1e-5,
            "softmax top-8 weights sum={wsum}"
        );
    }
}

#[test]
fn cuda_qwen4_spec_rollback_and_multi_hc_hardware_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    let _gpu = init_device(0).expect("CUDA device 0 required");
    let stream = CudaStream::new().expect("stream");
    let mut rng = 0x51a7_c0de_1234_9876u64;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
        (bits - 0.5) * 2.0
    };
    let to_bytes = |v: &[f32]| -> &[u8] {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
    };

    // 1. GDN conv1d per-step snapshot parity (rows=8 vs 8x serial rows=1)
    let rows = 8usize;
    let kh = 16usize;
    let vh = 32usize;
    let d = 128usize;
    let conv_dim = (kh * 2 + vh) * d;
    let conv_elems = conv_dim * 3;

    let qkv_in: Vec<f32> = (0..rows * conv_dim).map(|_| next_f() * 0.4).collect();
    let conv_w: Vec<f32> = (0..conv_dim * 4).map(|_| next_f() * 0.3).collect();
    let conv_init: Vec<f32> = (0..conv_elems).map(|_| next_f() * 0.2).collect();

    let mut d_qkv = DeviceBuf::alloc(qkv_in.len() * 4).unwrap();
    let mut d_cw = DeviceBuf::alloc(conv_w.len() * 4).unwrap();
    let mut d_cs_snap = DeviceBuf::alloc(conv_elems * 4).unwrap();
    let mut d_cs_snaps = DeviceBuf::alloc((rows - 1) * conv_elems * 4).unwrap();
    let mut d_qkv_out = DeviceBuf::alloc(qkv_in.len() * 4).unwrap();

    d_qkv
        .copy_from_host_async(to_bytes(&qkv_in), &stream)
        .unwrap();
    d_cw.copy_from_host_async(to_bytes(&conv_w), &stream)
        .unwrap();
    d_cs_snap
        .copy_from_host_async(to_bytes(&conv_init), &stream)
        .unwrap();

    check(unsafe {
        ffi::barbatos_qwen4_gdn_conv1d_silu_snap_f32(
            d_qkv.as_ptr() as *const f32,
            d_cw.as_ptr() as *const f32,
            d_cs_snap.as_mut_ptr() as *mut f32,
            d_cs_snaps.as_mut_ptr() as *mut f32,
            d_qkv_out.as_mut_ptr() as *mut f32,
            rows as i32,
            conv_dim as i32,
            stream.raw(),
        )
    })
    .unwrap();

    let mut d_cs_ref = DeviceBuf::alloc(conv_elems * 4).unwrap();
    let mut d_qkv_1 = DeviceBuf::alloc(conv_dim * 4).unwrap();
    d_cs_ref
        .copy_from_host_async(to_bytes(&conv_init), &stream)
        .unwrap();

    let mut max_conv_err = 0.0f32;
    for r in 0..rows {
        unsafe {
            check(ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                (d_qkv.as_ptr() as *const f32).add(r * conv_dim),
                d_cw.as_ptr() as *const f32,
                d_cs_ref.as_mut_ptr() as *mut f32,
                d_qkv_1.as_mut_ptr() as *mut f32,
                1,
                conv_dim as i32,
                stream.raw(),
            ))
            .unwrap();
        }
        let mut cs_ref = vec![0.0f32; conv_elems];
        let mut cs_got = vec![0.0f32; conv_elems];
        unsafe {
            d_cs_ref
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(cs_ref.as_mut_ptr() as *mut u8, conv_elems * 4),
                    &stream,
                )
                .unwrap();
            if r + 1 < rows {
                check(ffi::barbatos_cuda_memcpy_d2h_async(
                    cs_got.as_mut_ptr() as *mut std::ffi::c_void,
                    (d_cs_snaps.as_ptr() as *const f32).add(r * conv_elems)
                        as *const std::ffi::c_void,
                    conv_elems * 4,
                    stream.raw(),
                ))
                .unwrap();
            } else {
                d_cs_snap
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            cs_got.as_mut_ptr() as *mut u8,
                            conv_elems * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
            }
        }
        stream.sync().unwrap();
        for (a, b) in cs_ref.iter().zip(cs_got.iter()) {
            max_conv_err = max_conv_err.max((a - b).abs());
        }
    }
    eprintln!("GDN Conv Snap Rollback Parity (rows={rows}): max_conv_err={max_conv_err:.7}");
    assert!(
        max_conv_err < 1e-6,
        "GDN conv snap mismatch: {max_conv_err}"
    );

    // 2. Multi-row Split-KV QSA (rows=8) vs scalar QSA reference
    let max_ctx = 512usize;
    let q_m: Vec<f32> = (0..rows * 16 * 256).map(|_| next_f() * 0.5).collect();
    let g_m: Vec<f32> = (0..rows * 16 * 256).map(|_| next_f() * 0.5).collect();
    let k_c: Vec<u8> = (0..max_ctx * 2 * 256)
        .map(|i| ((i * 17 + 5) & 0x3f) as u8)
        .collect();
    let v_c: Vec<u8> = (0..max_ctx * 2 * 256)
        .map(|i| ((i * 31 + 11) & 0x3f) as u8)
        .collect();
    let iq_m: Vec<f32> = (0..rows * 4 * 128).map(|_| next_f() * 0.5).collect();
    let ik_c: Vec<u8> = vec![0x38u8; (max_ctx / 4) * 128];
    let mut d_qm = DeviceBuf::alloc(q_m.len() * 4).unwrap();
    let mut d_gm = DeviceBuf::alloc(g_m.len() * 4).unwrap();
    let mut d_kc = DeviceBuf::alloc(k_c.len()).unwrap();
    let mut d_vc = DeviceBuf::alloc(v_c.len()).unwrap();
    let mut d_iq = DeviceBuf::alloc(iq_m.len() * 4).unwrap();
    let mut d_ik = DeviceBuf::alloc(ik_c.len()).unwrap();
    let mut d_o_sk = DeviceBuf::alloc(q_m.len() * 4).unwrap();
    let mut d_o_rf = DeviceBuf::alloc(q_m.len() * 4).unwrap();
    let mut d_split = DeviceBuf::alloc(rows * 1536 * 1024).unwrap();
    d_qm.copy_from_host_async(to_bytes(&q_m), &stream).unwrap();
    d_gm.copy_from_host_async(to_bytes(&g_m), &stream).unwrap();
    d_kc.copy_from_host_async(&k_c, &stream).unwrap();
    d_vc.copy_from_host_async(&v_c, &stream).unwrap();
    d_iq.copy_from_host_async(to_bytes(&iq_m), &stream).unwrap();
    d_ik.copy_from_host_async(&ik_c, &stream).unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
            d_qm.as_ptr() as *const f32,
            d_gm.as_ptr() as *const f32,
            d_kc.as_ptr() as *const u8,
            d_vc.as_ptr() as *const u8,
            d_iq.as_ptr() as *const f32,
            d_ik.as_ptr() as *const u8,
            d_o_sk.as_mut_ptr() as *mut f32,
            d_split.as_mut_ptr(),
            rows as i32,
            200,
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
            d_qm.as_ptr() as *const f32,
            d_gm.as_ptr() as *const f32,
            d_kc.as_ptr() as *const u8,
            d_vc.as_ptr() as *const u8,
            d_iq.as_ptr() as *const f32,
            d_ik.as_ptr() as *const u8,
            d_o_rf.as_mut_ptr() as *mut f32,
            rows as i32,
            200,
            16,
            2,
            256,
            2048,
            stream.raw(),
        )
    })
    .unwrap();
    let mut osk = vec![0.0f32; q_m.len()];
    let mut orf = vec![0.0f32; q_m.len()];
    unsafe {
        d_o_sk
            .copy_to_host_async(
                std::slice::from_raw_parts_mut(osk.as_mut_ptr() as *mut u8, q_m.len() * 4),
                &stream,
            )
            .unwrap();
        d_o_rf
            .copy_to_host_async(
                std::slice::from_raw_parts_mut(orf.as_mut_ptr() as *mut u8, q_m.len() * 4),
                &stream,
            )
            .unwrap();
    }
    stream.sync().unwrap();
    let max_qsa_e = osk
        .iter()
        .zip(orf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("Multi-Row Split-KV QSA (rows={rows}, pos=200): max_err={max_qsa_e:.7}");
    assert!(
        max_qsa_e < 1e-4,
        "Multi-row Split-KV QSA mismatch: {max_qsa_e}"
    );
}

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
                    std::slice::from_raw_parts(st_init.as_ptr() as *const u8, st_init.len() * 4),
                    &stream,
                )
                .unwrap();
            d_st_ref
                .copy_from_host_async(
                    std::slice::from_raw_parts(st_init.as_ptr() as *const u8, st_init.len() * 4),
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
                    std::slice::from_raw_parts_mut(ho_p.as_mut_ptr() as *mut u8, ho_p.len() * 4),
                    &stream,
                )
                .unwrap();
            d_out_ref
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(ho_r.as_mut_ptr() as *mut u8, ho_r.len() * 4),
                    &stream,
                )
                .unwrap();
            d_st_par
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(hs_p.as_mut_ptr() as *mut u8, hs_p.len() * 4),
                    &stream,
                )
                .unwrap();
            d_st_ref
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(hs_r.as_mut_ptr() as *mut u8, hs_r.len() * 4),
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
                    std::slice::from_raw_parts(alpha_h.as_ptr() as *const u8, alpha_h.len() * 4),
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
                    std::slice::from_raw_parts_mut(ho_s.as_mut_ptr() as *mut u8, ho_s.len() * 4),
                    &stream,
                )
                .unwrap();
            d_o_log
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(ho_l.as_mut_ptr() as *mut u8, ho_l.len() * 4),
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
#[ignore = "heavy GPU microbenchmark (>1.8 GiB VRAM)"]
fn cuda_qwen4_component_profile_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    fn measure<F: FnMut()>(stream: &CudaStream, iters: usize, mut f: F) -> f64 {
        for _ in 0..5 {
            f();
        }
        stream.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            f();
        }
        stream.sync().unwrap();
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    }

    // Shared small buffers (<120 MiB total!)
    let mut d_h = DeviceBuf::alloc(1024 * 8192 * 4).unwrap();
    let mut d_hn = DeviceBuf::alloc(1024 * 8192 * 4).unwrap();
    let mut d_bo = DeviceBuf::alloc(1024 * 4096 * 4).unwrap();
    let mut d_bi = DeviceBuf::alloc(1024 * 2048 * 4).unwrap();
    let mut d_inj = DeviceBuf::alloc(1024 * 4 * 4).unwrap();
    let mut d_z = DeviceBuf::alloc(1024 * 256 * 4).unwrap();
    let mut d_q8 = DeviceBuf::alloc(1024 * 256 * 48).unwrap();
    let mut d_w_norm = DeviceBuf::alloc(8192 * 4).unwrap();
    let mut d_w_hc_down = DeviceBuf::alloc(256 * 8192 + 256 * 256 * 2).unwrap();
    let mut d_w_hc_inj = DeviceBuf::alloc(4 * 8192 * 2).unwrap();
    let mut d_w_hc_up = DeviceBuf::alloc(8192 * 256 + 8192 * 8 * 2).unwrap();
    let mut d_w_qkv = DeviceBuf::alloc(8192 * 2048 + 8192 * 64 * 2).unwrap();
    let mut d_w_gate = DeviceBuf::alloc(4096 * 2048 + 4096 * 64 * 2).unwrap();
    let mut d_w_tiny = DeviceBuf::alloc(512 * 2048 + 512 * 64 * 2).unwrap();
    let mut d_o_qkv = DeviceBuf::alloc(1024 * 8192 * 4).unwrap();
    let mut d_o_gate = DeviceBuf::alloc(1024 * 4096 * 4).unwrap();
    let mut d_o_tiny = DeviceBuf::alloc(1024 * 512 * 4).unwrap();
    for b in [
        &mut d_h,
        &mut d_hn,
        &mut d_bo,
        &mut d_bi,
        &mut d_inj,
        &mut d_z,
        &mut d_q8,
        &mut d_w_norm,
        &mut d_w_hc_down,
        &mut d_w_hc_inj,
        &mut d_w_hc_up,
        &mut d_w_qkv,
        &mut d_w_gate,
        &mut d_w_tiny,
        &mut d_o_qkv,
        &mut d_o_gate,
        &mut d_o_tiny,
    ] {
        b.zero_async(&stream).unwrap();
    }

    eprintln!("=== QWEN4 VERIFY (rows=8) COMPONENT PROFILE (scaled to 72 visits) ===");
    let r8 = 8i32;
    let us_hc_inj = measure(&stream, 200, || {
        check(unsafe {
            ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                d_h.as_ptr() as *mut f32,
                d_bo.as_ptr() as *const f32,
                d_inj.as_ptr() as *const f32,
                d_w_norm.as_ptr() as *const f32,
                d_hn.as_ptr() as *mut f32,
                d_q8.as_ptr() as *mut std::ffi::c_void,
                r8,
                2048,
                4,
                1e-6,
                stream.raw(),
            )
        })
        .unwrap();
    });
    let us_hc_down = measure(&stream, 200, || {
        check(unsafe {
            ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                d_w_hc_down.as_ptr(),
                d_w_hc_inj.as_ptr() as *const u16,
                d_q8.as_ptr(),
                d_hn.as_ptr() as *const f32,
                d_z.as_ptr() as *mut f32,
                d_inj.as_ptr() as *mut f32,
                r8,
                256,
                8192,
                4,
                stream.raw(),
            )
        })
        .unwrap();
    });
    let us_hc_up = measure(&stream, 200, || {
        check(unsafe {
            ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                d_w_hc_up.as_ptr(),
                d_z.as_ptr() as *const f32,
                d_hn.as_ptr() as *const f32,
                d_bi.as_ptr() as *mut f32,
                d_q8.as_ptr() as *mut std::ffi::c_void,
                r8,
                2048,
                256,
                stream.raw(),
            )
        })
        .unwrap();
    });
    eprintln!("  HC (x145): inj_norm={us_hc_inj:5.2}us + down={us_hc_down:5.2}us + up={us_hc_up:5.2}us = {:5.2}us -> x145 = {:5.2}ms",
        us_hc_inj + us_hc_down + us_hc_up, (us_hc_inj + us_hc_down + us_hc_up) * 145.0 / 1000.0);

    let us_gdn_q6 = measure(&stream, 200, || {
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                d_w_qkv.as_ptr(),
                d_o_qkv.as_ptr() as *mut f32,
                8192,
                d_w_gate.as_ptr(),
                d_o_gate.as_ptr() as *mut f32,
                4096,
                d_w_tiny.as_ptr(),
                d_o_tiny.as_ptr() as *mut f32,
                32,
                d_w_tiny.as_ptr(),
                d_o_tiny.as_ptr() as *mut f32,
                32,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                d_q8.as_ptr(),
                r8,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
    });
    let us_qsa_q6 = measure(&stream, 200, || {
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                d_w_qkv.as_ptr(),
                d_o_qkv.as_ptr() as *mut f32,
                8192,
                d_w_tiny.as_ptr(),
                d_o_tiny.as_ptr() as *mut f32,
                512,
                d_w_tiny.as_ptr(),
                d_o_tiny.as_ptr() as *mut f32,
                512,
                d_w_tiny.as_ptr(),
                d_o_tiny.as_ptr() as *mut f32,
                512,
                d_w_tiny.as_ptr(),
                d_o_tiny.as_ptr() as *mut f32,
                128,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                d_q8.as_ptr(),
                r8,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
    });
    eprintln!("  GDN q6_preq (x54): {us_gdn_q6:5.2}us -> x54 = {:5.2}ms | QSA q6_preq (x18): {us_qsa_q6:5.2}us -> x18 = {:5.2}ms",
        us_gdn_q6 * 54.0 / 1000.0, us_qsa_q6 * 18.0 / 1000.0);

    // QSA attention verify rows=8 at pos=512 and pos=40960
    {
        let max_ctx = 41216usize;
        let mut d_kc = DeviceBuf::alloc(max_ctx * 2 * 256).unwrap();
        let mut d_vc = DeviceBuf::alloc(max_ctx * 2 * 256).unwrap();
        let mut d_ik = DeviceBuf::alloc((max_ctx / 4) * 128).unwrap();
        let mut d_iq = DeviceBuf::alloc(8 * 4 * 128 * 4).unwrap();
        let mut d_split = DeviceBuf::alloc(12 * 1024 * 1024).unwrap();
        d_kc.zero_async(&stream).unwrap();
        d_vc.zero_async(&stream).unwrap();
        d_ik.zero_async(&stream).unwrap();
        d_iq.zero_async(&stream).unwrap();
        d_split.zero_async(&stream).unwrap();
        for &pos in &[512i32, 40960i32] {
            let us_qsa = measure(&stream, 50, || {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                        d_o_gate.as_ptr() as *const f32,
                        d_o_gate.as_ptr() as *const f32,
                        d_kc.as_ptr() as *const u8,
                        d_vc.as_ptr() as *const u8,
                        d_iq.as_ptr() as *const f32,
                        d_ik.as_ptr() as *const u8,
                        d_bo.as_ptr() as *mut f32,
                        d_split.as_ptr() as *mut std::ffi::c_void,
                        r8,
                        pos,
                        16,
                        2,
                        256,
                        2048,
                        stream.raw(),
                    )
                })
                .unwrap();
            });
            eprintln!(
                "  QSA attn r=8 pos={pos:5} (x18): {us_qsa:6.2}us -> x18 = {:5.2}ms",
                us_qsa * 18.0 / 1000.0
            );
        }
    }

    // Prefill rows=1024 components
    eprintln!("=== QWEN4 PREFILL (rows=1024) COMPONENT PROFILE (scaled to 72 visits) ===");
    let r1024 = 1024i32;
    let us_p_hc_inj = measure(&stream, 30, || {
        check(unsafe {
            ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                d_h.as_ptr() as *mut f32,
                d_bo.as_ptr() as *const f32,
                d_inj.as_ptr() as *const f32,
                d_w_norm.as_ptr() as *const f32,
                d_hn.as_ptr() as *mut f32,
                d_q8.as_ptr() as *mut std::ffi::c_void,
                r1024,
                2048,
                4,
                1e-6,
                stream.raw(),
            )
        })
        .unwrap();
    });
    let us_p_gdn_q6 = measure(&stream, 30, || {
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                d_w_qkv.as_ptr(),
                d_o_qkv.as_ptr() as *mut f32,
                8192,
                d_w_gate.as_ptr(),
                d_o_gate.as_ptr() as *mut f32,
                4096,
                d_w_tiny.as_ptr(),
                d_o_tiny.as_ptr() as *mut f32,
                32,
                d_w_tiny.as_ptr(),
                d_o_tiny.as_ptr() as *mut f32,
                32,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                d_q8.as_ptr(),
                r1024,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
    });
    let us_p_qsa_q6 = measure(&stream, 30, || {
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                d_w_qkv.as_ptr(),
                d_o_qkv.as_ptr() as *mut f32,
                8192,
                d_w_tiny.as_ptr(),
                d_o_tiny.as_ptr() as *mut f32,
                512,
                d_w_tiny.as_ptr(),
                d_o_tiny.as_ptr() as *mut f32,
                512,
                d_w_tiny.as_ptr(),
                d_o_tiny.as_ptr() as *mut f32,
                512,
                d_w_tiny.as_ptr(),
                d_o_tiny.as_ptr() as *mut f32,
                128,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                d_q8.as_ptr(),
                r1024,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
    });
    let us_p_gdn_rec = {
        let mut d_ssm = DeviceBuf::alloc(32 * 128 * 128 * 4).unwrap();
        let mut d_ab = DeviceBuf::alloc(1024 * 32 * 4).unwrap();
        let mut d_a = DeviceBuf::alloc(32 * 4).unwrap();
        d_ssm.zero_async(&stream).unwrap();
        d_ab.zero_async(&stream).unwrap();
        d_a.zero_async(&stream).unwrap();
        measure(&stream, 30, || {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_recurrence_f32(
                    d_o_qkv.as_ptr() as *const f32,
                    d_ab.as_ptr() as *const f32,
                    d_ab.as_ptr() as *const f32,
                    d_a.as_ptr() as *const f32,
                    d_a.as_ptr() as *const f32,
                    d_ssm.as_ptr() as *mut f32,
                    d_o_gate.as_ptr() as *mut f32,
                    r1024,
                    16,
                    32,
                    128,
                    stream.raw(),
                )
            })
            .unwrap();
        })
    };
    eprintln!("  Prefill r=1024: hc_inj_norm={us_p_hc_inj:6.1}us (x144={:.1}ms) | gdn_q6={us_p_gdn_q6:6.1}us (x54={:.1}ms) | qsa_q6={us_p_qsa_q6:6.1}us (x18={:.1}ms) | gdn_rec={us_p_gdn_rec:6.1}us (x54={:.1}ms)",
        us_p_hc_inj * 144.0 / 1000.0, us_p_gdn_q6 * 54.0 / 1000.0, us_p_qsa_q6 * 18.0 / 1000.0, us_p_gdn_rec * 54.0 / 1000.0);

    // Full 248,320 vocab LM head (rows=7 draft & rows=8 verify) + argmax_rows + qdf2_top16
    {
        let vocab = 248_320usize;
        let mut d_lm = DeviceBuf::alloc(vocab * 2048 + vocab * 64 * 2).unwrap(); // 540 MiB
        let mut d_logits = DeviceBuf::alloc(8 * vocab * 4).unwrap();
        let mut d_arg = DeviceBuf::alloc(8 * 4).unwrap();
        let mut d_top_scr = DeviceBuf::alloc(8 * 256 * 17 * 8).unwrap();
        let mut d_cand = DeviceBuf::alloc(8 * 32 * 4).unwrap();
        let mut d_tlse = DeviceBuf::alloc(8 * 16 * 4).unwrap();
        d_lm.zero_async(&stream).unwrap();
        d_logits.zero_async(&stream).unwrap();
        d_arg.zero_async(&stream).unwrap();
        d_top_scr.zero_async(&stream).unwrap();
        d_cand.zero_async(&stream).unwrap();
        d_tlse.zero_async(&stream).unwrap();
        let us_lm7 = measure(&stream, 20, || {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_lm.as_ptr(),
                    d_q8.as_ptr(),
                    d_logits.as_ptr() as *mut f32,
                    7,
                    vocab as i32,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let us_lm8 = measure(&stream, 20, || {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_lm.as_ptr(),
                    d_q8.as_ptr(),
                    d_logits.as_ptr() as *mut f32,
                    8,
                    vocab as i32,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let us_argmax8 = measure(&stream, 50, || {
            check(unsafe {
                ffi::barbatos_argmax_f32(
                    d_logits.as_ptr() as *const f32,
                    d_arg.as_ptr() as *mut i32,
                    8,
                    vocab as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let us_top16_7 = measure(&stream, 50, || {
            check(unsafe {
                ffi::barbatos_qdf2_top16(
                    d_logits.as_ptr() as *const f32,
                    7,
                    vocab as i32,
                    0.0,
                    d_top_scr.as_ptr() as *mut std::ffi::c_void,
                    d_cand.as_ptr() as *mut i32,
                    d_tlse.as_ptr() as *mut f32,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        eprintln!("  LM_HEAD 248320x2048: r=7={us_lm7:6.1}us + top16={us_top16_7:5.1}us | r=8={us_lm8:6.1}us + argmax={us_argmax8:5.1}us | SUM={:.2}ms",
            (us_lm7 + us_top16_7 + us_lm8 + us_argmax8) / 1000.0);
    }

    // Cold-HBM NVFP4 MoE r=8 (256 unique experts = 452 MiB >> 128 MiB L2, rotating 4 sets of 64 experts!)
    {
        let n_embd = 2048usize;
        let n_ff = 512usize;
        let k = 8usize;
        let n_exp = 256usize;
        let gu_row_bytes = (n_embd / 64) * 36;
        let d_row_bytes = (n_ff / 64) * 36;
        let tail_off = 2 * n_ff * gu_row_bytes + n_embd * d_row_bytes;
        let blob_bytes = (tail_off + 16 + 255) & !255;
        let mut big = DeviceBuf::alloc(n_exp * blob_bytes).unwrap(); // 452 MiB
        big.zero_async(&stream).unwrap();
        let ptrs_h: Vec<u64> = (0..n_exp)
            .map(|e| (big.as_ptr() as u64) + (e * blob_bytes) as u64)
            .collect();
        let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
        ptrs_d
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, n_exp * 8) },
                &stream,
            )
            .unwrap();
        let mut d_ids_sets = Vec::new();
        for s in 0..4i32 {
            let ids_h: Vec<i32> = (0..64i32).map(|i| (s * 64 + i) % 256).collect();
            let mut d_ids = DeviceBuf::alloc(64 * 4).unwrap();
            d_ids
                .copy_from_host_async(
                    unsafe { std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, 64 * 4) },
                    &stream,
                )
                .unwrap();
            d_ids_sets.push(d_ids);
        }
        let wts_h = vec![0.125f32; 64];
        let mut d_wts = DeviceBuf::alloc(64 * 4).unwrap();
        d_wts
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(wts_h.as_ptr() as *const u8, 64 * 4) },
                &stream,
            )
            .unwrap();
        let mut d_gu = DeviceBuf::alloc(8 * k * n_ff * 4).unwrap();
        let mut d_aux = DeviceBuf::alloc(8 * 1024 * 1024).unwrap();
        d_gu.zero_async(&stream).unwrap();
        d_aux.zero_async(&stream).unwrap();
        let mut rot = 0usize;
        let us_moe_cold = measure(&stream, 40, || {
            let ids = &d_ids_sets[rot & 3];
            rot += 1;
            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    d_bi.as_ptr() as *const f32,
                    ids.as_ptr() as *const i32,
                    d_wts.as_ptr() as *const f32,
                    ptrs_d.as_ptr() as *const u64,
                    d_gu.as_ptr() as *mut f32,
                    d_bo.as_ptr() as *mut f32,
                    d_aux.as_ptr() as *mut std::ffi::c_void,
                    8,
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
        });
        eprintln!("  TRUE COLD-HBM NVFP4 MoE r=8 (452MiB ring, 64 experts): {us_moe_cold:6.1}us ({:.0} GB/s) -> x72 = {:5.2}ms",
            (64.0 * blob_bytes as f64) / (us_moe_cold * 1e3), us_moe_cold * 72.0 / 1000.0);
    }

    // True Cold-HBM Q8_0 SoA GEMM r=8 (16x GDN q6 = 430 MiB ring >> 128 MiB L2) & HC (64x = 272 MiB ring)
    {
        let ring = 16usize;
        let qkv_b = 8192 * 2048 + 8192 * 64 * 2;
        let gate_b = 4096 * 2048 + 4096 * 64 * 2;
        let mut d_qkv_ring = DeviceBuf::alloc(ring * qkv_b).unwrap();
        let mut d_gate_ring = DeviceBuf::alloc(ring * gate_b).unwrap();
        d_qkv_ring.zero_async(&stream).unwrap();
        d_gate_ring.zero_async(&stream).unwrap();
        let mut rot = 0usize;
        let us_q6_cold = measure(&stream, 48, || {
            let idx = rot % ring;
            rot += 1;
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    (d_qkv_ring.as_ptr() as *const u8).add(idx * qkv_b) as *const c_void,
                    d_o_qkv.as_ptr() as *mut f32,
                    8192,
                    (d_gate_ring.as_ptr() as *const u8).add(idx * gate_b) as *const c_void,
                    d_o_gate.as_ptr() as *mut f32,
                    4096,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    32,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    d_q8.as_ptr(),
                    r8,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        eprintln!("  TRUE COLD-HBM GDN q6 r=8 (430MiB ring): {us_q6_cold:6.1}us ({:.0} GB/s) -> x54+18qsa = {:5.2}ms",
            ((qkv_b + gate_b) as f64) / (us_q6_cold * 1e3), us_q6_cold * 69.0 / 1000.0);
    }
    {
        let ring = 64usize;
        let down_b = 256 * 8192 + 256 * 256 * 2;
        let up_b = 8192 * 256 + 8192 * 8 * 2;
        let mut d_dr = DeviceBuf::alloc(ring * down_b).unwrap();
        let mut d_ur = DeviceBuf::alloc(ring * up_b).unwrap();
        d_dr.zero_async(&stream).unwrap();
        d_ur.zero_async(&stream).unwrap();
        let mut rot = 0usize;
        let us_hc_d_cold = measure(&stream, 64, || {
            let idx = rot % ring;
            rot += 1;
            check(unsafe {
                ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                    (d_dr.as_ptr() as *const u8).add(idx * down_b) as *const c_void,
                    d_w_hc_inj.as_ptr() as *const u16,
                    d_q8.as_ptr(),
                    d_hn.as_ptr() as *const f32,
                    d_z.as_ptr() as *mut f32,
                    d_inj.as_ptr() as *mut f32,
                    r8,
                    256,
                    8192,
                    4,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        rot = 0;
        let us_hc_u_cold = measure(&stream, 64, || {
            let idx = rot % ring;
            rot += 1;
            check(unsafe {
                ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                    (d_ur.as_ptr() as *const u8).add(idx * up_b) as *const c_void,
                    d_z.as_ptr() as *const f32,
                    d_hn.as_ptr() as *const f32,
                    d_bi.as_ptr() as *mut f32,
                    d_q8.as_ptr() as *mut std::ffi::c_void,
                    r8,
                    2048,
                    256,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        eprintln!("  TRUE COLD-HBM HC r=8 (272MiB ring): down={us_hc_d_cold:5.1}us + up={us_hc_u_cold:5.1}us + inj={us_hc_inj:4.1}us -> x145 = {:5.2}ms",
            (us_hc_d_cold + us_hc_u_cold + us_hc_inj) * 145.0 / 1000.0);
    }
}

#[test]
#[ignore = "heavy GPU microbenchmark (C=18 GDN components)"]
fn cuda_qwen4_c18_component_bench() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    fn meas<F: FnMut()>(stream: &CudaStream, iters: usize, mut f: F) -> f64 {
        for _ in 0..8 {
            f();
        }
        stream.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            f();
        }
        stream.sync().unwrap();
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    }

    let rmax = 24usize;
    let mut d_h = DeviceBuf::alloc(rmax * 8192 * 4).unwrap();
    let mut d_hn = DeviceBuf::alloc(rmax * 8192 * 4).unwrap();
    let mut d_bo = DeviceBuf::alloc(rmax * 4096 * 4).unwrap();
    let mut d_bi = DeviceBuf::alloc(rmax * 2048 * 4).unwrap();
    let mut d_inj = DeviceBuf::alloc(rmax * 4 * 4).unwrap();
    let mut d_z = DeviceBuf::alloc(rmax * 256 * 4).unwrap();
    let mut d_q8 = DeviceBuf::alloc(rmax * 256 * 48).unwrap();
    let mut d_w_norm = DeviceBuf::alloc(8192 * 4).unwrap();
    let mut d_w_hc_inj = DeviceBuf::alloc(4 * 8192 * 2).unwrap();
    let mut d_o_qkv = DeviceBuf::alloc(rmax * 8192 * 4).unwrap();
    let mut d_o_gate = DeviceBuf::alloc(rmax * 4096 * 4).unwrap();
    let mut d_o_tiny = DeviceBuf::alloc(rmax * 512 * 4).unwrap();
    let mut d_sh_h = DeviceBuf::alloc(rmax * 512 * 4).unwrap();
    let mut d_sh_sig = DeviceBuf::alloc(rmax * 4).unwrap();

    // Cold-HBM rings (>180 MiB each so every call misses Blackwell's 96 MiB L2!)
    let n_hc = 96usize;
    let hc_d_b = 256 * 8192 + 256 * 256 * 2;
    let hc_u_b = 8192 * 256 + 8192 * 8 * 2;
    let mut d_hc_d_ring = DeviceBuf::alloc(n_hc * hc_d_b).unwrap();
    let mut d_hc_u_ring = DeviceBuf::alloc(n_hc * hc_u_b).unwrap();

    let n_q6 = 12usize;
    let qkv_b = 8192 * 2048 + 8192 * 64 * 2;
    let gate_b = 4096 * 2048 + 4096 * 64 * 2;
    let tiny_b = 512 * 2048 + 512 * 64 * 2;
    let mut d_qkv_ring = DeviceBuf::alloc(n_q6 * qkv_b).unwrap();
    let mut d_gate_ring = DeviceBuf::alloc(n_q6 * gate_b).unwrap();
    let mut d_tiny_ring = DeviceBuf::alloc(n_q6 * tiny_b).unwrap();

    let n_sh = 48usize;
    let sh_gu_b = 512 * 2048 + 512 * 64 * 2;
    let sh_dn_b = 2048 * 512 + 2048 * 16 * 2;
    let mut d_sh_g_ring = DeviceBuf::alloc(n_sh * sh_gu_b).unwrap();
    let mut d_sh_u_ring = DeviceBuf::alloc(n_sh * sh_gu_b).unwrap();
    let mut d_sh_d_ring = DeviceBuf::alloc(n_sh * sh_dn_b).unwrap();
    let mut d_sh_gi = DeviceBuf::alloc(2048 * 2).unwrap();

    // Cold-HBM ring for MoE router (256x2048 BF16 = 1 MiB x 128 = 128 MiB)
    let n_rt = 128usize;
    let rt_b = 256 * 2048 * 2;
    let mut d_rt_ring = DeviceBuf::alloc(n_rt * rt_b).unwrap();
    let mut d_rt_out = DeviceBuf::alloc(rmax * 256 * 4).unwrap();

    // Cold-HBM GDN recurrence state (30 layers x 18 slots x 32 heads x 128 x 128 fp32 = 2.16 GiB?
    // Use 4 layers x 18 slots = 288 MiB > 3x Blackwell 96 MiB L2!)
    let gdn_layers = 4usize;
    let gdn_s_slot_b = 32 * 128 * 128 * 4;
    let gdn_c_slot_b = 3 * 8192 * 4;
    let mut d_gdn_ssm = DeviceBuf::alloc(gdn_layers * rmax * gdn_s_slot_b).unwrap();
    let mut d_gdn_conv = DeviceBuf::alloc(gdn_layers * rmax * gdn_c_slot_b).unwrap();
    let mut d_gdn_s_ptrs = Vec::with_capacity(gdn_layers);
    let mut d_gdn_c_ptrs = Vec::with_capacity(gdn_layers);
    for li in 0..gdn_layers {
        let mut sp = Vec::with_capacity(rmax);
        let mut cp = Vec::with_capacity(rmax);
        for b in 0..rmax {
            sp.push(d_gdn_ssm.device_addr() + ((li * rmax + b) * gdn_s_slot_b) as u64);
            cp.push(d_gdn_conv.device_addr() + ((li * rmax + b) * gdn_c_slot_b) as u64);
        }
        let mut spd = DeviceBuf::alloc(rmax * 8).unwrap();
        let mut cpd = DeviceBuf::alloc(rmax * 8).unwrap();
        spd.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(sp.as_ptr() as *const u8, rmax * 8) },
            &stream,
        )
        .unwrap();
        cpd.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(cp.as_ptr() as *const u8, rmax * 8) },
            &stream,
        )
        .unwrap();
        d_gdn_s_ptrs.push(spd);
        d_gdn_c_ptrs.push(cpd);
    }
    let mut d_gdn_a_log = DeviceBuf::alloc(32 * 4).unwrap();
    let mut d_gdn_dt_bias = DeviceBuf::alloc(32 * 4).unwrap();
    let mut d_gdn_conv_w = DeviceBuf::alloc(8192 * 4 * 4).unwrap();
    let mut d_gdn_out = DeviceBuf::alloc(rmax * 4096 * 4).unwrap();

    // Cold-HBM LM head (248320 x 2048 Q8_0 SoA = 540 MiB!)
    let lm_b = 248320 * 2048 + 248320 * 64 * 2;
    let mut d_lm_w = DeviceBuf::alloc(lm_b).unwrap();
    let mut d_lm_out = DeviceBuf::alloc(rmax * 248320 * 4).unwrap();

    for b in [
        &mut d_h,
        &mut d_hn,
        &mut d_bo,
        &mut d_bi,
        &mut d_inj,
        &mut d_z,
        &mut d_q8,
        &mut d_w_norm,
        &mut d_w_hc_inj,
        &mut d_o_qkv,
        &mut d_o_gate,
        &mut d_o_tiny,
        &mut d_sh_h,
        &mut d_sh_sig,
        &mut d_hc_d_ring,
        &mut d_hc_u_ring,
        &mut d_qkv_ring,
        &mut d_gate_ring,
        &mut d_tiny_ring,
        &mut d_sh_g_ring,
        &mut d_sh_u_ring,
        &mut d_sh_d_ring,
        &mut d_sh_gi,
        &mut d_rt_ring,
        &mut d_rt_out,
        &mut d_gdn_ssm,
        &mut d_gdn_conv,
        &mut d_gdn_a_log,
        &mut d_gdn_dt_bias,
        &mut d_gdn_conv_w,
        &mut d_gdn_out,
        &mut d_lm_w,
        &mut d_lm_out,
    ] {
        b.zero_async(&stream).unwrap();
    }
    stream.sync().unwrap();

    for &rows in &[16i32, 17i32, 18i32] {
        let us_inj = meas(&stream, 160, || {
            check(unsafe {
                ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                    d_h.as_ptr() as *mut f32,
                    d_bo.as_ptr() as *const f32,
                    d_inj.as_ptr() as *const f32,
                    d_w_norm.as_ptr() as *const f32,
                    d_hn.as_ptr() as *mut f32,
                    d_q8.as_ptr() as *mut std::ffi::c_void,
                    rows,
                    2048,
                    4,
                    1e-6,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let mut idx = 0usize;
        let us_hcd = meas(&stream, 192, || {
            let off = (idx % n_hc) * hc_d_b;
            idx += 1;
            check(unsafe {
                ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                    (d_hc_d_ring.as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                    d_w_hc_inj.as_ptr() as *const u16,
                    d_q8.as_ptr(),
                    d_hn.as_ptr() as *const f32,
                    d_z.as_ptr() as *mut f32,
                    d_inj.as_ptr() as *mut f32,
                    rows,
                    256,
                    8192,
                    4,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let mut idx = 0usize;
        let us_hcu = meas(&stream, 192, || {
            let off = (idx % n_hc) * hc_u_b;
            idx += 1;
            check(unsafe {
                ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                    (d_hc_u_ring.as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                    d_z.as_ptr() as *const f32,
                    d_hn.as_ptr() as *const f32,
                    d_bi.as_ptr() as *mut f32,
                    d_q8.as_ptr() as *mut std::ffi::c_void,
                    rows,
                    2048,
                    256,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let mut idx = 0usize;
        let us_q6 = meas(&stream, 96, || {
            let i = idx % n_q6;
            idx += 1;
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    (d_qkv_ring.as_ptr() as *const u8).add(i * qkv_b) as *const std::ffi::c_void,
                    d_o_qkv.as_ptr() as *mut f32,
                    8192,
                    (d_gate_ring.as_ptr() as *const u8).add(i * gate_b) as *const std::ffi::c_void,
                    d_o_gate.as_ptr() as *mut f32,
                    4096,
                    (d_tiny_ring.as_ptr() as *const u8).add(i * tiny_b) as *const std::ffi::c_void,
                    d_o_tiny.as_ptr() as *mut f32,
                    32,
                    (d_tiny_ring.as_ptr() as *const u8).add(i * tiny_b) as *const std::ffi::c_void,
                    d_o_tiny.as_ptr() as *mut f32,
                    32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    d_q8.as_ptr(),
                    rows,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let mut idx = 0usize;
        let us_ssmo = meas(&stream, 96, || {
            let i = idx % n_q6;
            idx += 1;
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    (d_gate_ring.as_ptr() as *const u8).add(i * gate_b) as *const std::ffi::c_void,
                    d_q8.as_ptr(),
                    d_bi.as_ptr() as *mut f32,
                    rows,
                    2048,
                    4096,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let mut idx = 0usize;
        let us_sh = meas(&stream, 144, || {
            let i = idx % n_sh;
            idx += 1;
            check(unsafe {
                ffi::barbatos_q8_0_soa_shexp_fused_multi_f32(
                    (d_sh_g_ring.as_ptr() as *const u8).add(i * sh_gu_b) as *const std::ffi::c_void,
                    (d_sh_u_ring.as_ptr() as *const u8).add(i * sh_gu_b) as *const std::ffi::c_void,
                    (d_sh_d_ring.as_ptr() as *const u8).add(i * sh_dn_b) as *const std::ffi::c_void,
                    d_sh_gi.as_ptr() as *const u16,
                    d_q8.as_ptr(),
                    d_bi.as_ptr() as *const f32,
                    d_sh_h.as_ptr() as *mut std::ffi::c_void,
                    d_sh_sig.as_ptr() as *mut f32,
                    d_bo.as_ptr() as *mut f32,
                    rows,
                    2048,
                    512,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let mut idx = 0usize;
        let us_rt = meas(&stream, 192, || {
            let i = idx % n_rt;
            idx += 1;
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    (d_rt_ring.as_ptr() as *const u8).add(i * rt_b) as *const u16,
                    d_bi.as_ptr() as *const f32,
                    d_rt_out.as_ptr() as *mut f32,
                    rows,
                    256,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let mut idx = 0usize;
        let us_gdnr = meas(&stream, 40, || {
            let i = idx % gdn_layers;
            idx += 1;
            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv1d_silu_batch_f32(
                    d_o_qkv.as_ptr() as *const f32,
                    d_gdn_conv_w.as_ptr() as *const f32,
                    d_gdn_c_ptrs[i].as_ptr() as *const u64,
                    d_o_qkv.as_ptr() as *mut f32,
                    rows,
                    8192,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_gdn_recurrence_batch_f32(
                    d_o_qkv.as_ptr() as *const f32,
                    d_o_tiny.as_ptr() as *const f32,
                    d_o_tiny.as_ptr() as *const f32,
                    d_gdn_a_log.as_ptr() as *const f32,
                    d_gdn_dt_bias.as_ptr() as *const f32,
                    d_gdn_s_ptrs[i].as_ptr() as *const u64,
                    d_gdn_out.as_ptr() as *mut f32,
                    rows,
                    16,
                    32,
                    128,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let us_lm = meas(&stream, 16, || {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_lm_w.as_ptr(),
                    d_q8.as_ptr(),
                    d_lm_out.as_ptr() as *mut f32,
                    rows,
                    248320,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let hc_ms = (us_inj + us_hcd + us_hcu) * 81.0 / 1000.0;
        let gdn_p_ms = (us_q6 + us_ssmo) * 30.0 / 1000.0;
        let gdn_r_ms = us_gdnr * 30.0 / 1000.0;
        let sh_ms = us_sh * 40.0 / 1000.0;
        let rt_ms = us_rt * 40.0 / 1000.0;
        let lm_ms = us_lm / 1000.0;
        eprintln!(
            "COMP r={rows:2} | HC={hc_ms:4.2}ms (inj={us_inj:4.1} dn={us_hcd:4.1} up={us_hcu:4.1}) | GDN_P={gdn_p_ms:4.2}ms (q6={us_q6:4.1} op={us_ssmo:4.1}) | GDN_R={gdn_r_ms:4.2}ms ({us_gdnr:5.1}us) | SHEXP={sh_ms:4.2}ms | ROUTER={rt_ms:4.2}ms ({us_rt:4.1}us) | LM={lm_ms:4.2}ms"
        );
    }
}

#[test]
fn cuda_qwen4_hc_c18_mma_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const ROWS: usize = 18;
    const H_DIM: usize = 2048;
    const HC_COUNT: usize = 4;
    const HC_DIM: usize = H_DIM * HC_COUNT; // 8192
    const LOWRANK: usize = 256;

    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.8
    };
    let f32_to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
    let to_bytes_f32 = |v: &[f32]| -> &[u8] {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
    };

    // Build synthetic Q8_0 SoA down [256, 8192] & up [8192, 256], plus BF16 inject [4, 8192]
    let build_q8_soa = |out_d: usize, in_d: usize, seed: u64| -> Vec<u8> {
        let nb = in_d / 32;
        let mut buf = vec![0u8; out_d * in_d + out_d * nb * 2];
        let mut st = seed;
        for slot in buf.iter_mut().take(out_d * in_d) {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            *slot = (((st >> 56) as i8) / 3) as u8;
        }
        let d_off = out_d * in_d;
        let scales: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2A00]; // small positive FP16 scales
        for i in 0..(out_d * nb) {
            let sc = scales[i & 3].to_le_bytes();
            buf[d_off + i * 2] = sc[0];
            buf[d_off + i * 2 + 1] = sc[1];
        }
        buf
    };

    let h_down_w = build_q8_soa(LOWRANK, HC_DIM, 0x1111);
    let h_up_w = build_q8_soa(HC_DIM, LOWRANK, 0x2222);
    let h_inj_w: Vec<u16> = (0..HC_COUNT * HC_DIM)
        .map(|_| f32_to_bf16(next_f() * 0.1))
        .collect();
    let h_norm: Vec<f32> = (0..ROWS * HC_DIM).map(|_| next_f()).collect();

    let mut d_down_w = DeviceBuf::alloc(h_down_w.len()).unwrap();
    let mut d_up_w = DeviceBuf::alloc(h_up_w.len()).unwrap();
    let mut d_inj_w = DeviceBuf::alloc(h_inj_w.len() * 2).unwrap();
    let mut d_h_norm = DeviceBuf::alloc(h_norm.len() * 4).unwrap();
    let mut d_h_q8 = DeviceBuf::alloc(ROWS * (HC_DIM / 32) * 48).unwrap();
    d_down_w.copy_from_host_async(&h_down_w, &stream).unwrap();
    d_up_w.copy_from_host_async(&h_up_w, &stream).unwrap();
    d_inj_w
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(h_inj_w.as_ptr() as *const u8, h_inj_w.len() * 2) },
            &stream,
        )
        .unwrap();
    d_h_norm
        .copy_from_host_async(to_bytes_f32(&h_norm), &stream)
        .unwrap();
    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            d_h_norm.as_ptr() as *const f32,
            d_h_q8.as_mut_ptr(),
            ROWS as i32,
            HC_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();

    let mut d_z_bat = DeviceBuf::alloc(ROWS * LOWRANK * 4).unwrap();
    let mut d_inj_bat = DeviceBuf::alloc(ROWS * HC_COUNT * 4).unwrap();
    let mut d_mix_bat = DeviceBuf::alloc(ROWS * H_DIM * 4).unwrap();
    let mut d_q8_bat = DeviceBuf::alloc(ROWS * (H_DIM / 32) * 48).unwrap();

    let mut d_z_ref = DeviceBuf::alloc(ROWS * LOWRANK * 4).unwrap();
    let mut d_inj_ref = DeviceBuf::alloc(ROWS * HC_COUNT * 4).unwrap();
    let mut d_mix_ref = DeviceBuf::alloc(ROWS * H_DIM * 4).unwrap();
    let mut d_q8_ref = DeviceBuf::alloc(ROWS * (H_DIM / 32) * 48).unwrap();

    // Batched rows=18 (hits MMA HC_down + MMA HC_up including partial tail tile nr=2!)
    check(unsafe {
        ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
            d_down_w.as_ptr(),
            d_inj_w.as_ptr() as *const u16,
            d_h_q8.as_ptr(),
            d_h_norm.as_ptr() as *const f32,
            d_z_bat.as_mut_ptr() as *mut f32,
            d_inj_bat.as_mut_ptr() as *mut f32,
            ROWS as i32,
            LOWRANK as i32,
            HC_DIM as i32,
            HC_COUNT as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
            d_up_w.as_ptr(),
            d_z_bat.as_ptr() as *const f32,
            d_h_norm.as_ptr() as *const f32,
            d_mix_bat.as_mut_ptr() as *mut f32,
            d_q8_bat.as_mut_ptr(),
            ROWS as i32,
            H_DIM as i32,
            LOWRANK as i32,
            stream.raw(),
        )
    })
    .unwrap();

    // Serial rows=1 reference for every row 0..17
    for r in 0..ROWS {
        unsafe {
            check(ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                d_down_w.as_ptr(),
                d_inj_w.as_ptr() as *const u16,
                (d_h_q8.as_ptr() as *const u8).add(r * (HC_DIM / 32) * 48)
                    as *const std::ffi::c_void,
                (d_h_norm.as_ptr() as *const f32).add(r * HC_DIM),
                (d_z_ref.as_mut_ptr() as *mut f32).add(r * LOWRANK),
                (d_inj_ref.as_mut_ptr() as *mut f32).add(r * HC_COUNT),
                1,
                LOWRANK as i32,
                HC_DIM as i32,
                HC_COUNT as i32,
                stream.raw(),
            ))
            .unwrap();
            check(ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                d_up_w.as_ptr(),
                (d_z_ref.as_ptr() as *const f32).add(r * LOWRANK),
                (d_h_norm.as_ptr() as *const f32).add(r * HC_DIM),
                (d_mix_ref.as_mut_ptr() as *mut f32).add(r * H_DIM),
                (d_q8_ref.as_mut_ptr() as *mut u8).add(r * (H_DIM / 32) * 48)
                    as *mut std::ffi::c_void,
                1,
                H_DIM as i32,
                LOWRANK as i32,
                stream.raw(),
            ))
            .unwrap();
        }
    }

    let read_f32 = |buf: &DeviceBuf, n: usize| -> Vec<f32> {
        let mut h = vec![0.0f32; n];
        buf.copy_to_host_async(
            unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr() as *mut u8, n * 4) },
            &stream,
        )
        .unwrap();
        stream.sync().unwrap();
        h
    };
    let z_b = read_f32(&d_z_bat, ROWS * LOWRANK);
    let z_r = read_f32(&d_z_ref, ROWS * LOWRANK);
    let i_b = read_f32(&d_inj_bat, ROWS * HC_COUNT);
    let i_r = read_f32(&d_inj_ref, ROWS * HC_COUNT);
    let m_b = read_f32(&d_mix_bat, ROWS * H_DIM);
    let m_r = read_f32(&d_mix_ref, ROWS * H_DIM);

    let max_z = z_b
        .iter()
        .zip(&z_r)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_i = i_b
        .iter()
        .zip(&i_r)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_m = m_b
        .iter()
        .zip(&m_r)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "PARITY HC C18 MMA (rows=18): max_z={max_z:.7} max_inj={max_i:.7} max_mix={max_m:.7}"
    );
    assert!(max_z < 1e-4, "HC down C18 MMA parity failed: max_z={max_z}");
    assert!(
        max_i < 1e-4,
        "HC inject C18 MMA parity failed: max_inj={max_i}"
    );
    assert!(max_m < 1e-4, "HC up C18 MMA parity failed: max_mix={max_m}");
}

#[test]
fn cuda_sample_topkp_and_batch_gdn_parity() {
    if device_count().unwrap_or(0) == 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    // 1. Hardware parity for barbatos_sample_topkp_f32 (greedy, top_k=5, top_p=0.5, mixed per-row)
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct TopKpParams {
        inv_temp: f32,
        min_p: f32,
        top_p: f32,
        top_k: i32,
        seed: u64,
        per_row: u32,
        pad: u32,
    }
    let vocab = 65_536usize;
    let rows = 4usize;
    let mut logits_h = vec![-20.0f32; rows * vocab];
    for r in 0..rows {
        // Put 10 known high logits per row
        for j in 0..10 {
            logits_h[r * vocab + 1000 + r * 100 + j] = 10.0 - j as f32 * 0.5;
        }
    }
    let mut d_logits = DeviceBuf::alloc(logits_h.len() * 4).unwrap();
    d_logits
        .copy_from_host_async(
            unsafe {
                std::slice::from_raw_parts(logits_h.as_ptr() as *const u8, logits_h.len() * 4)
            },
            &stream,
        )
        .unwrap();
    let mut d_out = DeviceBuf::alloc(rows * 4).unwrap();
    let params_h = [
        TopKpParams {
            inv_temp: 0.0,
            min_p: 0.05,
            top_p: 0.95,
            top_k: 20,
            seed: 1,
            per_row: 1,
            pad: 0,
        }, // row 0: greedy -> 1000
        TopKpParams {
            inv_temp: 1.0 / 0.6,
            min_p: 0.05,
            top_p: 0.95,
            top_k: 3,
            seed: 42,
            per_row: 1,
            pad: 0,
        }, // row 1: top_k=3 -> in 1100..1103
        TopKpParams {
            inv_temp: 1.0 / 0.7,
            min_p: 0.05,
            top_p: 0.10,
            top_k: 20,
            seed: 99,
            per_row: 1,
            pad: 0,
        }, // row 2: top_p=0.10 -> top1 = 1200
        TopKpParams {
            inv_temp: 1.0 / 0.8,
            min_p: 0.05,
            top_p: 0.95,
            top_k: 20,
            seed: 123,
            per_row: 1,
            pad: 0,
        }, // row 3: in 1300..1310
    ];
    let mut d_params = DeviceBuf::alloc(std::mem::size_of_val(&params_h)).unwrap();
    d_params
        .copy_from_host_async(
            unsafe {
                std::slice::from_raw_parts(
                    params_h.as_ptr() as *const u8,
                    std::mem::size_of_val(&params_h),
                )
            },
            &stream,
        )
        .unwrap();
    check(unsafe {
        ffi::barbatos_sample_topkp_f32(
            d_logits.as_ptr() as *const f32,
            d_out.as_mut_ptr() as *mut i32,
            rows as i32,
            vocab as i32,
            d_params.as_ptr(),
            stream.raw(),
        )
    })
    .unwrap();
    let mut out_ids = [0i32; 4];
    unsafe {
        d_out
            .copy_to_host_async(
                std::slice::from_raw_parts_mut(out_ids.as_mut_ptr() as *mut u8, 16),
                &stream,
            )
            .unwrap();
    }
    stream.sync().unwrap();
    assert_eq!(out_ids[0], 1000, "greedy row 0");
    assert!(
        (1100..1103).contains(&out_ids[1]),
        "top_k=3 row 1 got {}",
        out_ids[1]
    );
    assert_eq!(out_ids[2], 1200, "top_p=0.10 row 2 got {}", out_ids[2]);
    assert!(
        (1300..1310).contains(&out_ids[3]),
        "sampled row 3 got {}",
        out_ids[3]
    );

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
            unsafe { std::slice::from_raw_parts(alpha_h.as_ptr() as *const u8, alpha_h.len() * 4) },
            &stream,
        )
        .unwrap();
    d_beta
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(beta_h.as_ptr() as *const u8, beta_h.len() * 4) },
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
    d_z.copy_from_host_async(f32_as_bytes(&z_host), &stream)
        .unwrap();
    d_nw.copy_from_host_async(f32_as_bytes(&nw_host), &stream)
        .unwrap();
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
    for (b, ssm_slot) in ssm_ref.iter_mut().enumerate().take(batch) {
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_f32(
                (d_silu_r.as_ptr() as *const f32).add(b * cdim),
                (d_alpha.as_ptr() as *const f32).add(b * nv),
                (d_beta.as_ptr() as *const f32).add(b * nv),
                d_a.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                ssm_slot.as_mut_ptr() as *mut f32,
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
    d_q8_fused
        .copy_to_host_async(&mut h_q8_fused, &stream)
        .unwrap();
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
    assert!(
        max_d_diff < 1e-6 && max_q_diff <= 1,
        "fused GDN norm_gate_q8 mismatch: d={max_d_diff} q={max_q_diff}"
    );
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

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires CUDA, no model or server"]
fn wide_spec_gdn_commit() {
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    for (batch, steps) in [
        (6, 4),
        (7, 3),
        (8, 3),
        (9, 2),
        (10, 2),
        (11, 2),
        (12, 2),
        (13, 2),
        (14, 2),
        (15, 2),
        (16, 2),
    ] {
        check_gdn_commit_shape(&stream, batch, steps);
    }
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
            stream,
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
                std::slice::from_raw_parts(conv_ptrs_h.as_ptr() as *const u8, n_lin * batch * 8),
                stream,
            )
            .unwrap();
        d_ssm_ptrs
            .copy_from_host_async(
                std::slice::from_raw_parts(ssm_ptrs_h.as_ptr() as *const u8, n_lin * batch * 8),
                stream,
            )
            .unwrap();
        d_keep
            .copy_from_host_async(
                std::slice::from_raw_parts(keep_lens.as_ptr() as *const u8, batch * 4),
                stream,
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
            let lg =
                (d_log_all.as_mut_ptr() as *mut f32).add(lin * batch * k_steps * log_row_stride);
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
            tmp_c.copy_from_device_async(&conv_r[idx], stream).unwrap();
            tmp_s.copy_from_device_async(&ssm_r[idx], stream).unwrap();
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
                    stream,
                )
                .unwrap();
            d_out_r
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(hr.as_mut_ptr() as *mut u8, hr.len() * 4),
                    stream,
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
        for (b, &kl_i32) in keep_lens.iter().enumerate().take(batch) {
            let idx = lin * batch + b;
            let kl = kl_i32 as usize;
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
                        std::slice::from_raw_parts_mut(sb.as_mut_ptr() as *mut u8, ssm_elems * 4),
                        stream,
                    )
                    .unwrap();
                ssm_r[idx]
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(sr.as_mut_ptr() as *mut u8, ssm_elems * 4),
                        stream,
                    )
                    .unwrap();
                conv_b[idx]
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(cb.as_mut_ptr() as *mut u8, conv_elems * 4),
                        stream,
                    )
                    .unwrap();
                conv_r[idx]
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(cr.as_mut_ptr() as *mut u8, conv_elems * 4),
                        stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            assert!(sb
                .iter()
                .chain(&sr)
                .chain(&cb)
                .chain(&cr)
                .all(|v| v.is_finite()));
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
            unsafe { ffi::barbatos_qwen4_gdn_set_vsplit_override(-1) };
        }
    }
    let _reset_guard = VsplitResetGuard;

    const NK: usize = 16;
    const NV: usize = 32;
    const HD: usize = 128;
    const CDIM: usize = (NK * 2 + NV) * HD; // 8192
    const VDIM: usize = NV * HD; // 4096
    const Q8_ROW_BYTES: usize = (VDIM / 32) * 48; // 6144
    const LOG_STRIDE: usize = NK * HD + NV * HD + 2 * NV;
    const FP32_SSM_BYTES: usize = NV * HD * HD * 4; // 2 MiB
    const FP16_SSM_BYTES: usize = NV * HD * HD * 2 + NV * HD * 8 * 4; // 1.125 MiB
    const EPS: f32 = 1e-6;

    let dequant_q8 = |raw: &[u8]| -> Vec<f32> {
        let mut out = Vec::with_capacity((raw.len() / 48) * 32);
        for blk in raw.as_chunks::<48>().0 {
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
        b_ref
            .copy_from_host_async(f32_as_bytes(&v), &stream)
            .unwrap();
        b_tst
            .copy_from_host_async(f32_as_bytes(&v), &stream)
            .unwrap();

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

    d_qkv
        .copy_from_host_async(f32_as_bytes(&qkv_h), &stream)
        .unwrap();
    d_alpha
        .copy_from_host_async(f32_as_bytes(&alpha_h), &stream)
        .unwrap();
    d_beta
        .copy_from_host_async(f32_as_bytes(&beta_h), &stream)
        .unwrap();
    d_a.copy_from_host_async(f32_as_bytes(&a_h), &stream)
        .unwrap();
    d_dt.copy_from_host_async(f32_as_bytes(&dt_h), &stream)
        .unwrap();
    d_z.copy_from_host_async(f32_as_bytes(&z_h), &stream)
        .unwrap();
    d_nw.copy_from_host_async(f32_as_bytes(&norm_w_h), &stream)
        .unwrap();

    // 3. Parity checks across V_SPLITS in {1 (mode 0), 2, 4} for BOTH FP32 and FP16/INT16 states:
    //    (a) Single decode (rows=1 and rows=4)
    //    (b) Single log (rows=4)
    //    (c) Batch decode (B=4)
    //    (d) BatchSpec log (B=4, K=4)
    for &fp16_state in &[false, true] {
        for &(vs_mode, vs_label) in &[
            (0i32, "V_SPLITS=1"),
            (2i32, "V_SPLITS=2"),
            (4i32, "V_SPLITS=4"),
        ] {
            // (a) Single decode rows=1 & rows=4
            for &rows in &[1usize, 4usize] {
                if fp16_state {
                    d_ssm_fp16_ref[0]
                        .copy_from_device_async(&d_ssm_fp16_init[0], &stream)
                        .unwrap();
                    d_ssm_fp16_test[0]
                        .copy_from_device_async(&d_ssm_fp16_init[0], &stream)
                        .unwrap();
                } else {
                    d_ssm_f32_ref[0]
                        .copy_from_host_async(f32_as_bytes(&ssm_f32_init_h[0]), &stream)
                        .unwrap();
                    d_ssm_f32_test[0]
                        .copy_from_host_async(f32_as_bytes(&ssm_f32_init_h[0]), &stream)
                        .unwrap();
                }
                unsafe { ffi::barbatos_qwen4_gdn_set_vsplit_override(vs_mode) };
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
                unsafe { ffi::barbatos_qwen4_gdn_set_vsplit_override(vs_mode) };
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
                    d_ssm_f32_ref[0]
                        .copy_from_host_async(f32_as_bytes(&ssm_f32_init_h[0]), &stream)
                        .unwrap();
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
                assert_eq!(
                    lr, lf,
                    "Single log buffer mismatch fp16={fp16_state} {vs_label}"
                );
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
                    d_ssm_fp16_ref[s]
                        .copy_from_device_async(&d_ssm_fp16_init[s], &stream)
                        .unwrap();
                    d_ssm_fp16_test[s]
                        .copy_from_device_async(&d_ssm_fp16_init[s], &stream)
                        .unwrap();
                } else {
                    d_ssm_f32_ref[s]
                        .copy_from_host_async(f32_as_bytes(&ssm_f32_init_h[s]), &stream)
                        .unwrap();
                    d_ssm_f32_test[s]
                        .copy_from_host_async(f32_as_bytes(&ssm_f32_init_h[s]), &stream)
                        .unwrap();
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
                    unsafe {
                        std::slice::from_raw_parts(ptrs_ref_h.as_ptr() as *const u8, b_len * 8)
                    },
                    &stream,
                )
                .unwrap();
            d_ptrs_tst
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(ptrs_tst_h.as_ptr() as *const u8, b_len * 8)
                    },
                    &stream,
                )
                .unwrap();

            // (c) Batch decode (B=4)
            unsafe { ffi::barbatos_qwen4_gdn_set_vsplit_override(vs_mode) };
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
            for (i, (a, b)) in hf_bs
                .as_chunks::<48>()
                .0
                .iter()
                .zip(hg_bs.as_chunks::<48>().0.iter())
                .enumerate()
            {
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

    // 4. Blackwell SM 12.0 microbenchmark: unfused (V_SPLITS=auto + norm_gate_q8) vs fused (V_SPLITS=1/2/4)
    //    for INT16/fp16state (production default) across Single(K=1,K=4), Batch(B=1,2,4,8), BatchSpec(B=2,4,8,16, K=4).
    let time_graph_us = |iters: usize, f: &mut dyn FnMut(*mut c_void)| -> f64 {
        stream.sync().unwrap();
        CudaGraphExec::begin_capture(&stream).unwrap();
        f(stream.raw());
        let g = CudaGraphExec::end_capture(&stream).unwrap();
        for _ in 0..20 {
            g.launch(&stream).unwrap();
        }
        stream.sync().unwrap();
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                g.launch(&stream).unwrap();
            }
            stream.sync().unwrap();
            let us = (t0.elapsed().as_secs_f64() * 1e6) / (iters as f64);
            if us < best {
                best = us;
            }
        }
        best
    };

    const BENCH_ITERS: usize = 400;
    // Build pointer table for up to B=16 cycling the 4 distinct 1.125 MiB FP16 states
    let ptrs16_h: Vec<u64> = (0..MAX_B)
        .map(|b| d_ssm_fp16_init[b % N_DISTINCT].as_ptr() as u64)
        .collect();
    let mut d_ptrs16 = DeviceBuf::alloc(MAX_B * 8).unwrap();
    d_ptrs16
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(ptrs16_h.as_ptr() as *const u8, MAX_B * 8) },
            &stream,
        )
        .unwrap();

    eprintln!("--- Blackwell GDN FP16-state Fused norm_gate_q8 Microbenchmark (per layer, us) ---");
    for &rows in &[1i32, 4i32] {
        unsafe { ffi::barbatos_qwen4_gdn_set_vsplit_override(1) }; // auto
        let unfused_us = time_graph_us(BENCH_ITERS, &mut |st| {
            if rows == 1 {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_recurrence_fp16state_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ssm_fp16_test[0].as_mut_ptr() as *mut f32,
                        d_out_tmp.as_mut_ptr() as *mut f32,
                        rows,
                        NK as i32,
                        NV as i32,
                        HD as i32,
                        st,
                    )
                })
                .unwrap();
            } else {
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
                        rows,
                        NK as i32,
                        NV as i32,
                        HD as i32,
                        st,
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
                    rows * NV as i32,
                    EPS,
                    st,
                )
            })
            .unwrap();
        });
        let mut fused_times = [0.0f64; 3];
        for (idx, &m) in [0i32, 2, 4].iter().enumerate() {
            unsafe { ffi::barbatos_qwen4_gdn_set_vsplit_override(m) };
            fused_times[idx] = time_graph_us(BENCH_ITERS, &mut |st| {
                if rows == 1 {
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
                            rows,
                            NK as i32,
                            NV as i32,
                            HD as i32,
                            st,
                        )
                    })
                    .unwrap();
                } else {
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
                            rows,
                            NK as i32,
                            NV as i32,
                            HD as i32,
                            st,
                        )
                    })
                    .unwrap();
                }
            });
        }
        eprintln!(
            "  Single rows={rows}: unfused(auto)={unfused_us:.2}us | fused_vs1={:.2}us | fused_vs2={:.2}us | fused_vs4={:.2}us",
            fused_times[0], fused_times[1], fused_times[2]
        );
    }

    for &b in &[1i32, 2, 4, 8, 16] {
        // BatchSpec K=4
        unsafe { ffi::barbatos_qwen4_gdn_set_vsplit_override(1) };
        let unfused_us = time_graph_us(BENCH_ITERS, &mut |st| {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_recurrence_batch_log_fp16state_f32(
                    d_qkv.as_ptr() as *const f32,
                    d_alpha.as_ptr() as *const f32,
                    d_beta.as_ptr() as *const f32,
                    d_a.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    d_ptrs16.as_ptr() as *const u64,
                    d_log_ref.as_mut_ptr() as *mut f32,
                    d_out_tmp.as_mut_ptr() as *mut f32,
                    b,
                    4,
                    NK as i32,
                    NV as i32,
                    HD as i32,
                    st,
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
                    d_out_tmp.as_ptr() as *const f32,
                    d_z.as_ptr() as *const f32,
                    d_nw.as_ptr() as *const f32,
                    d_q8_ref.as_mut_ptr(),
                    b * 4 * NV as i32,
                    EPS,
                    st,
                )
            })
            .unwrap();
        });
        let mut fused_times = [0.0f64; 3];
        for (idx, &m) in [0i32, 2, 4].iter().enumerate() {
            unsafe { ffi::barbatos_qwen4_gdn_set_vsplit_override(m) };
            fused_times[idx] = time_graph_us(BENCH_ITERS, &mut |st| {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_fp16state_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ptrs16.as_ptr() as *const u64,
                        d_log_fused.as_mut_ptr() as *mut f32,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_fused.as_mut_ptr(),
                        EPS,
                        b,
                        4,
                        NK as i32,
                        NV as i32,
                        HD as i32,
                        st,
                    )
                })
                .unwrap();
            });
        }
        eprintln!(
            "  BatchSpec B={b:2} K=4: unfused(auto)={unfused_us:.2}us | fused_vs1={:.2}us | fused_vs2={:.2}us | fused_vs4={:.2}us",
            fused_times[0], fused_times[1], fused_times[2]
        );
    }

    for &b in &[1i32, 2, 4, 8] {
        // Batch decode K=1
        let ptrs_b_h: Vec<u64> = (0..b as usize)
            .map(|i| d_ssm_fp16_test[i % N_DISTINCT].as_ptr() as u64)
            .collect();
        let mut d_ptrs_b = DeviceBuf::alloc(b as usize * 8).unwrap();
        d_ptrs_b
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(ptrs_b_h.as_ptr() as *const u8, b as usize * 8)
                },
                &stream,
            )
            .unwrap();
        unsafe { ffi::barbatos_qwen4_gdn_set_vsplit_override(1) };
        let unfused_us = time_graph_us(BENCH_ITERS, &mut |st| {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_recurrence_batch_fp16state_f32(
                    d_qkv.as_ptr() as *const f32,
                    d_alpha.as_ptr() as *const f32,
                    d_beta.as_ptr() as *const f32,
                    d_a.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    d_ptrs_b.as_ptr() as *const u64,
                    d_out_tmp.as_mut_ptr() as *mut f32,
                    b,
                    NK as i32,
                    NV as i32,
                    HD as i32,
                    st,
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
                    d_out_tmp.as_ptr() as *const f32,
                    d_z.as_ptr() as *const f32,
                    d_nw.as_ptr() as *const f32,
                    d_q8_ref.as_mut_ptr(),
                    b * NV as i32,
                    EPS,
                    st,
                )
            })
            .unwrap();
        });
        let mut fused_times = [0.0f64; 3];
        for (idx, &m) in [0i32, 2, 4].iter().enumerate() {
            unsafe { ffi::barbatos_qwen4_gdn_set_vsplit_override(m) };
            fused_times[idx] = time_graph_us(BENCH_ITERS, &mut |st| {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_fp16state_f32(
                        d_qkv.as_ptr() as *const f32,
                        d_alpha.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        d_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_ptrs_b.as_ptr() as *const u64,
                        d_z.as_ptr() as *const f32,
                        d_nw.as_ptr() as *const f32,
                        d_q8_fused.as_mut_ptr(),
                        EPS,
                        b,
                        NK as i32,
                        NV as i32,
                        HD as i32,
                        st,
                    )
                })
                .unwrap();
            });
        }
        eprintln!(
            "  Batch     B={b:2} K=1: unfused(auto)={unfused_us:.2}us | fused_vs1={:.2}us | fused_vs2={:.2}us | fused_vs4={:.2}us",
            fused_times[0], fused_times[1], fused_times[2]
        );
    }
}
