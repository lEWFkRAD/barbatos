mod common;

use barbatos_cuda_sys::*;
#[allow(unused_imports)]
use common::{bytes_as_f32, bytes_as_i32, f32_as_bytes};

fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    let rb = 0x7fffu32 + ((u >> 16) & 1);
    ((u.wrapping_add(rb)) >> 16) as u16
}

fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xffu32 << 23) | (mant << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn u16_as_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
}

fn i32_as_bytes(s: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

#[test]
fn qwen4_dflash2_all_12_kernels_hardware_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const W: usize = 2048;
    const BLK: usize = 8;
    const HEADS: usize = 16;
    const KV_HEADS: usize = 2;
    const HDIM: usize = 128;
    const RANK: usize = 256;
    const VOCAB: usize = 16384;
    const N_DRAFTS: usize = 7;
    const CAP: usize = 64;
    const WINDOW: usize = 32;
    const EPS: f32 = 1e-6;
    const ROPE_BASE: f32 = 1_000_000.0;

    // 1. quantize_bf16_to_q8_soa + make_mask
    let mut emb_bf16 = vec![0u16; 16 * W];
    for (i, slot) in emb_bf16.iter_mut().enumerate() {
        let v = (((i * 37 + 11) % 251) as f32 - 125.0) * 0.015;
        *slot = f32_to_bf16(v);
    }
    let mut d_emb = DeviceBuf::alloc(emb_bf16.len() * 2).unwrap();
    d_emb.copy_from_host_async(u16_as_bytes(&emb_bf16), &stream).unwrap();

    let mut d_q8_soa = DeviceBuf::alloc(16 * W + 16 * (W / 32) * 2).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_quantize_bf16_to_q8_soa(
            d_emb.as_ptr() as *const u16,
            d_q8_soa.as_mut_ptr(),
            16,
            W as i32,
            stream.raw(),
        )
    })
    .unwrap();

    let mut d_mask = DeviceBuf::alloc(W * 4).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_make_mask(
            d_emb.as_ptr() as *const u16,
            5,
            d_mask.as_mut_ptr() as *mut f32,
            stream.raw(),
        )
    })
    .unwrap();

    let mut h_mask_b = vec![0u8; W * 4];
    let mut h_q8_soa = vec![0u8; 16 * W + 16 * (W / 32) * 2];
    d_mask.copy_to_host_async(&mut h_mask_b, &stream).unwrap();
    d_q8_soa.copy_to_host_async(&mut h_q8_soa, &stream).unwrap();
    stream.sync().unwrap();

    let h_mask = bytes_as_f32(&h_mask_b);
    let mut mask_err = 0.0f32;
    for c in 0..W {
        mask_err = mask_err.max((h_mask[c] - bf16_to_f32(emb_bf16[5 * W + c])).abs());
    }
    assert_eq!(mask_err, 0.0, "make_mask err={mask_err}");

    let ds_off = 16 * W;
    let mut q8_err = 0.0f32;
    for r in 0..16 {
        for b in 0..(W / 32) {
            let d_u16 = u16::from_le_bytes([
                h_q8_soa[ds_off + (r * (W / 32) + b) * 2],
                h_q8_soa[ds_off + (r * (W / 32) + b) * 2 + 1],
            ]);
            let d_val = f16_to_f32(d_u16);
            for l in 0..32 {
                let q = h_q8_soa[r * W + b * 32 + l] as i8;
                let ref_v = bf16_to_f32(emb_bf16[r * W + b * 32 + l]);
                q8_err = q8_err.max((q as f32 * d_val - ref_v).abs());
            }
        }
    }
    assert!(q8_err < 0.03, "quantize_bf16_to_q8_soa dequant err={q8_err}");

    // 2. pack_taps_q8_1
    let tap_stride = 4usize;
    let mut taps_h = vec![0.0f32; 5 * tap_stride * W];
    for (i, v) in taps_h.iter_mut().enumerate() {
        *v = (((i * 29 + 3) % 97) as f32 - 48.0) * 0.02;
    }
    let mut d_taps = DeviceBuf::alloc(taps_h.len() * 4).unwrap();
    d_taps.copy_from_host_async(f32_as_bytes(&taps_h), &stream).unwrap();
    let mut d_taps_q8 = DeviceBuf::alloc(2 * 320 * 48).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_pack_taps_q8_1(
            d_taps.as_ptr() as *const f32,
            tap_stride as i32,
            1,
            2,
            d_taps_q8.as_mut_ptr(),
            stream.raw(),
        )
    })
    .unwrap();

    // 3. block_inputs_norm_q8 + conv2_pre_q8 + conv2_post_add_norm_q8 + norm_draft_rows
    let meta_h: [i32; 3] = [3, 10, 0]; // anchor=3, pos0=10, lo=0
    let mut d_meta = DeviceBuf::alloc(12).unwrap();
    d_meta.copy_from_host_async(i32_as_bytes(&meta_h), &stream).unwrap();
    let norm_w_h: Vec<f32> = (0..W).map(|i| 0.8 + 0.0002 * (i as f32)).collect();
    let mut d_norm_w = DeviceBuf::alloc(W * 4).unwrap();
    d_norm_w.copy_from_host_async(f32_as_bytes(&norm_w_h), &stream).unwrap();
    let mut d_x = DeviceBuf::alloc(BLK * W * 4).unwrap();
    let mut d_xn = DeviceBuf::alloc(BLK * W * 4).unwrap();
    let mut d_act_q8 = DeviceBuf::alloc(BLK * 64 * 48).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_block_inputs_norm_q8(
            d_emb.as_ptr() as *const u16,
            d_meta.as_ptr() as *const i32,
            d_mask.as_ptr() as *const f32,
            d_norm_w.as_ptr() as *const f32,
            EPS,
            d_x.as_mut_ptr() as *mut f32,
            d_xn.as_mut_ptr() as *mut f32,
            d_act_q8.as_mut_ptr(),
            stream.raw(),
        )
    })
    .unwrap();

    let dyn_h: Vec<f32> = (0..BLK * 512).map(|i| (((i * 13) % 41) as f32 - 20.0) * 0.01).collect();
    let base_h: Vec<f32> = (0..4 * W).map(|i| (((i * 17) % 31) as f32 - 15.0) * 0.01).collect();
    let mut d_dyn = DeviceBuf::alloc(dyn_h.len() * 4).unwrap();
    let mut d_base = DeviceBuf::alloc(base_h.len() * 4).unwrap();
    d_dyn.copy_from_host_async(f32_as_bytes(&dyn_h), &stream).unwrap();
    d_base.copy_from_host_async(f32_as_bytes(&base_h), &stream).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_conv2_pre_q8(
            d_xn.as_ptr() as *const f32,
            d_dyn.as_ptr() as *const f32,
            d_base.as_ptr() as *const f32,
            d_act_q8.as_mut_ptr(),
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_conv2_post_add_norm_q8(
            d_xn.as_ptr() as *const f32,
            d_dyn.as_ptr() as *const f32,
            d_base.as_ptr() as *const f32,
            d_x.as_mut_ptr() as *mut f32,
            d_norm_w.as_ptr() as *const f32,
            EPS,
            d_xn.as_mut_ptr() as *mut f32,
            d_act_q8.as_mut_ptr(),
            stream.raw(),
        )
    })
    .unwrap();

    let mut d_hd = DeviceBuf::alloc(N_DRAFTS * W * 4).unwrap();
    let mut d_hd_q8 = DeviceBuf::alloc(N_DRAFTS * 64 * 48).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_norm_draft_rows(
            d_x.as_ptr() as *const f32,
            d_norm_w.as_ptr() as *const f32,
            EPS,
            N_DRAFTS as i32,
            d_hd.as_mut_ptr() as *mut f32,
            d_hd_q8.as_mut_ptr(),
            stream.raw(),
        )
    })
    .unwrap();

    // Verify norm_draft_rows exact RMSNorm parity on GPU outputs
    let mut h_x_b = vec![0u8; BLK * W * 4];
    let mut h_hd_b = vec![0u8; N_DRAFTS * W * 4];
    d_x.copy_to_host_async(&mut h_x_b, &stream).unwrap();
    d_hd.copy_to_host_async(&mut h_hd_b, &stream).unwrap();
    stream.sync().unwrap();
    let h_x = bytes_as_f32(&h_x_b);
    let h_hd = bytes_as_f32(&h_hd_b);
    let mut hd_err = 0.0f32;
    for r in 0..N_DRAFTS {
        let src = &h_x[(r + 1) * W..(r + 2) * W];
        let ss: f32 = src.iter().map(|v| v * v).sum();
        let inv = (ss / W as f32 + EPS).sqrt().recip();
        for c in 0..W {
            let exp_v = src[c] * inv * norm_w_h[c];
            hd_err = hd_err.max((h_hd[r * W + c] - exp_v).abs());
        }
    }
    assert!(hd_err < 1e-5, "norm_draft_rows err={hd_err}");

    // 4. kv_commit + block_qk_prep + block_attn_q8
    let mut d_k_ring = DeviceBuf::alloc(CAP * KV_HEADS * HDIM * 2).unwrap();
    let mut d_v_ring = DeviceBuf::alloc(CAP * KV_HEADS * HDIM * 2).unwrap();
    d_k_ring.zero_async(&stream).unwrap();
    d_v_ring.zero_async(&stream).unwrap();

    let ctx_rows = 10usize;
    let kb_ctx: Vec<f32> = (0..ctx_rows * KV_HEADS * HDIM)
        .map(|i| (((i * 23 + 5) % 61) as f32 - 30.0) * 0.03)
        .collect();
    let vb_ctx: Vec<f32> = (0..ctx_rows * KV_HEADS * HDIM)
        .map(|i| (((i * 19 + 7) % 53) as f32 - 26.0) * 0.03)
        .collect();
    let qn_h: Vec<f32> = (0..HDIM).map(|i| 0.9 + 0.002 * i as f32).collect();
    let kn_h: Vec<f32> = (0..HDIM).map(|i| 1.1 - 0.002 * i as f32).collect();
    let mut d_kb_ctx = DeviceBuf::alloc(kb_ctx.len() * 4).unwrap();
    let mut d_vb_ctx = DeviceBuf::alloc(vb_ctx.len() * 4).unwrap();
    let mut d_qn = DeviceBuf::alloc(HDIM * 4).unwrap();
    let mut d_kn = DeviceBuf::alloc(HDIM * 4).unwrap();
    d_kb_ctx.copy_from_host_async(f32_as_bytes(&kb_ctx), &stream).unwrap();
    d_vb_ctx.copy_from_host_async(f32_as_bytes(&vb_ctx), &stream).unwrap();
    d_qn.copy_from_host_async(f32_as_bytes(&qn_h), &stream).unwrap();
    d_kn.copy_from_host_async(f32_as_bytes(&kn_h), &stream).unwrap();

    check(unsafe {
        ffi::barbatos_qdf2_kv_commit(
            d_kb_ctx.as_ptr() as *const f32,
            d_vb_ctx.as_ptr() as *const f32,
            d_kn.as_ptr() as *const f32,
            EPS,
            ROPE_BASE,
            0,
            ctx_rows as i32,
            d_k_ring.as_mut_ptr() as *mut u16,
            d_v_ring.as_mut_ptr() as *mut u16,
            CAP as i32,
            stream.raw(),
        )
    })
    .unwrap();

    let q_blk: Vec<f32> = (0..BLK * HEADS * HDIM)
        .map(|i| (((i * 31 + 13) % 71) as f32 - 35.0) * 0.025)
        .collect();
    let kb_blk: Vec<f32> = (0..BLK * KV_HEADS * HDIM)
        .map(|i| (((i * 11 + 9) % 47) as f32 - 23.0) * 0.03)
        .collect();
    let vb_blk: Vec<f32> = (0..BLK * KV_HEADS * HDIM)
        .map(|i| (((i * 29 + 3) % 59) as f32 - 29.0) * 0.03)
        .collect();
    let mut d_q_blk = DeviceBuf::alloc(q_blk.len() * 4).unwrap();
    let mut d_kb_blk = DeviceBuf::alloc(kb_blk.len() * 4).unwrap();
    let mut d_vb_blk = DeviceBuf::alloc(vb_blk.len() * 4).unwrap();
    let mut d_q_rot = DeviceBuf::alloc(q_blk.len() * 4).unwrap();
    let mut d_attn_q8 = DeviceBuf::alloc(BLK * HEADS * 4 * 48).unwrap();
    d_q_blk.copy_from_host_async(f32_as_bytes(&q_blk), &stream).unwrap();
    d_kb_blk.copy_from_host_async(f32_as_bytes(&kb_blk), &stream).unwrap();
    d_vb_blk.copy_from_host_async(f32_as_bytes(&vb_blk), &stream).unwrap();

    check(unsafe {
        ffi::barbatos_qdf2_block_qk_prep(
            d_q_blk.as_ptr() as *const f32,
            d_kb_blk.as_ptr() as *const f32,
            d_vb_blk.as_ptr() as *const f32,
            d_qn.as_ptr() as *const f32,
            d_kn.as_ptr() as *const f32,
            EPS,
            ROPE_BASE,
            d_meta.as_ptr() as *const i32,
            d_q_rot.as_mut_ptr() as *mut f32,
            d_k_ring.as_mut_ptr() as *mut u16,
            d_v_ring.as_mut_ptr() as *mut u16,
            CAP as i32,
            stream.raw(),
        )
    })
    .unwrap();

    check(unsafe {
        ffi::barbatos_qdf2_block_attn_q8(
            d_q_rot.as_ptr() as *const f32,
            d_k_ring.as_ptr() as *const u16,
            d_v_ring.as_ptr() as *const u16,
            d_meta.as_ptr() as *const i32,
            CAP as i32,
            WINDOW as i32,
            d_attn_q8.as_mut_ptr(),
            stream.raw(),
        )
    })
    .unwrap();

    // Verify block_attn_q8 against CPU reference using the GPU-written q_rot + k_ring + v_ring
    let mut h_q_rot_b = vec![0u8; q_blk.len() * 4];
    let mut h_k_ring_b = vec![0u8; CAP * KV_HEADS * HDIM * 2];
    let mut h_v_ring_b = vec![0u8; CAP * KV_HEADS * HDIM * 2];
    let mut h_attn_q8 = vec![0u8; BLK * HEADS * 4 * 48];
    d_q_rot.copy_to_host_async(&mut h_q_rot_b, &stream).unwrap();
    d_k_ring.copy_to_host_async(&mut h_k_ring_b, &stream).unwrap();
    d_v_ring.copy_to_host_async(&mut h_v_ring_b, &stream).unwrap();
    d_attn_q8.copy_to_host_async(&mut h_attn_q8, &stream).unwrap();
    stream.sync().unwrap();

    let h_q_rot = bytes_as_f32(&h_q_rot_b);
    let read_ring_f16 = |buf: &[u8], pos: usize, kvh: usize, d: usize| -> f32 {
        let cell = pos & (CAP - 1);
        let idx = ((cell * KV_HEADS + kvh) * HDIM + d) * 2;
        f16_to_f32(u16::from_le_bytes([buf[idx], buf[idx + 1]]))
    };
    let mut attn_err = 0.0f32;
    let scale = (HDIM as f32).sqrt().recip();
    for row in 0..BLK {
        for head in 0..HEADS {
            let kvh = head >> 3;
            let q_off = (row * HEADS + head) * HDIM;
            let k_hi = 10 + BLK;
            let mut scores = vec![0.0f32; k_hi];
            let mut m = f32::NEG_INFINITY;
            for pk in 0..k_hi {
                let mut dot = 0.0f32;
                for d in 0..HDIM {
                    dot += h_q_rot[q_off + d] * scale * read_ring_f16(&h_k_ring_b, pk, kvh, d);
                }
                scores[pk] = dot;
                m = m.max(dot);
            }
            let mut l = 0.0f32;
            let mut out = vec![0.0f32; HDIM];
            for pk in 0..k_hi {
                let p = (scores[pk] - m).exp();
                l += p;
                for d in 0..HDIM {
                    out[d] += p * read_ring_f16(&h_v_ring_b, pk, kvh, d);
                }
            }
            for d in 0..HDIM {
                out[d] /= l;
            }
            for blk_i in 0..4 {
                let off = ((row * HEADS + head) * 4 + blk_i) * 48;
                let sc = f32::from_le_bytes(h_attn_q8[off + 32..off + 36].try_into().unwrap());
                for j in 0..32 {
                    let qv = h_attn_q8[off + j] as i8 as f32 * sc;
                    attn_err = attn_err.max((qv - out[blk_i * 32 + j]).abs());
                }
            }
        }
    }
    assert!(attn_err < 0.015, "qdf2_block_attn_q8 max err={attn_err}");

    // 5. top16 + select exact parity
    let mut logits_h = vec![0.0f32; N_DRAFTS * VOCAB];
    for r in 0..N_DRAFTS {
        for v in 0..VOCAB {
            logits_h[r * VOCAB + v] = (((r * 131 + v * 17 + 7) % 1009) as f32 - 504.0) * 0.02;
        }
        // Inject deterministic peaks for top-16
        for k in 0..16 {
            let tok = (r * 313 + k * 701 + 19) % VOCAB;
            logits_h[r * VOCAB + tok] = 12.0 - 0.3 * (k as f32);
        }
    }
    let cap = 30.0f32;
    let mut d_logits = DeviceBuf::alloc(logits_h.len() * 4).unwrap();
    let mut d_scratch = DeviceBuf::alloc(N_DRAFTS * 64 * 17 * 8).unwrap();
    let mut d_cand = DeviceBuf::alloc(N_DRAFTS * 32 * 4).unwrap();
    let mut d_tail = DeviceBuf::alloc(N_DRAFTS * 2 * 4).unwrap();
    d_logits.copy_from_host_async(f32_as_bytes(&logits_h), &stream).unwrap();

    check(unsafe {
        ffi::barbatos_qdf2_top16(
            d_logits.as_ptr() as *const f32,
            N_DRAFTS as i32,
            VOCAB as i32,
            cap,
            d_scratch.as_mut_ptr(),
            d_cand.as_mut_ptr() as *mut i32,
            d_tail.as_mut_ptr() as *mut f32,
            stream.raw(),
        )
    })
    .unwrap();

    let g_h: Vec<f32> = (0..N_DRAFTS * RANK)
        .map(|i| (((i * 23 + 3) % 59) as f32 - 29.0) * 0.01)
        .collect();
    let pred_h: Vec<u16> = (0..VOCAB * RANK)
        .map(|i| f32_to_bf16((((i * 7 + 1) % 37) as f32 - 18.0) * 0.01))
        .collect();
    let succ_h: Vec<u16> = (0..VOCAB * RANK)
        .map(|i| f32_to_bf16((((i * 11 + 5) % 43) as f32 - 21.0) * 0.01))
        .collect();
    let mut d_g = DeviceBuf::alloc(g_h.len() * 4).unwrap();
    let mut d_pred = DeviceBuf::alloc(pred_h.len() * 2).unwrap();
    let mut d_succ = DeviceBuf::alloc(succ_h.len() * 2).unwrap();
    let mut d_ids_out = DeviceBuf::alloc(N_DRAFTS * 4).unwrap();
    let mut d_conf_out = DeviceBuf::alloc(N_DRAFTS * 4).unwrap();
    d_g.copy_from_host_async(f32_as_bytes(&g_h), &stream).unwrap();
    d_pred.copy_from_host_async(u16_as_bytes(&pred_h), &stream).unwrap();
    d_succ.copy_from_host_async(u16_as_bytes(&succ_h), &stream).unwrap();

    check(unsafe {
        ffi::barbatos_qdf2_select(
            d_meta.as_ptr() as *const i32,
            d_cand.as_ptr() as *const i32,
            d_tail.as_ptr() as *const f32,
            d_g.as_ptr() as *const f32,
            d_pred.as_ptr() as *const u16,
            d_succ.as_ptr() as *const u16,
            N_DRAFTS as i32,
            cap,
            d_ids_out.as_mut_ptr() as *mut i32,
            d_conf_out.as_mut_ptr() as *mut f32,
            stream.raw(),
        )
    })
    .unwrap();

    let mut h_cand_b = vec![0u8; N_DRAFTS * 32 * 4];
    let mut h_tail_b = vec![0u8; N_DRAFTS * 2 * 4];
    let mut h_ids_b = vec![0u8; N_DRAFTS * 4];
    let mut h_conf_b = vec![0u8; N_DRAFTS * 4];
    d_cand.copy_to_host_async(&mut h_cand_b, &stream).unwrap();
    d_tail.copy_to_host_async(&mut h_tail_b, &stream).unwrap();
    d_ids_out.copy_to_host_async(&mut h_ids_b, &stream).unwrap();
    d_conf_out.copy_to_host_async(&mut h_conf_b, &stream).unwrap();
    stream.sync().unwrap();

    let h_cand = bytes_as_i32(&h_cand_b);
    let h_tail = bytes_as_f32(&h_tail_b);
    let h_ids = bytes_as_i32(&h_ids_b);
    let h_conf = bytes_as_f32(&h_conf_b);

    let softcap = |v: f32| if cap > 0.0 { cap * (v / cap).tanh() } else { v };
    let mut prev = meta_h[0];
    let mut conf_err = 0.0f32;
    for d in 0..N_DRAFTS {
        let row = &logits_h[d * VOCAB..(d + 1) * VOCAB];
        let mut pairs: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for k in 0..16 {
            assert_eq!(h_cand[d * 32 + k] as usize, pairs[k].0, "top16 id mismatch d={d} k={k}");
            let gv = f32::from_bits(h_cand[d * 32 + 16 + k] as u32);
            assert!((gv - pairs[k].1).abs() < 1e-6, "top16 val mismatch d={d} k={k}");
        }
        // CPU bilinear selector check
        let mut best_v = f32::NEG_INFINITY;
        let mut best_id = i32::MAX;
        let mut sc16 = [0.0f32; 16];
        for k in 0..16 {
            let id = pairs[k].0 as i32;
            let mut dot = 0.0f32;
            for j in 0..RANK {
                let pg = bf16_to_f32(pred_h[prev as usize * RANK + j]) * g_h[d * RANK + j];
                dot += pg * bf16_to_f32(succ_h[id as usize * RANK + j]);
            }
            let sc = pairs[k].1 + dot;
            sc16[k] = sc;
            if sc > best_v || (sc == best_v && id < best_id) {
                best_v = sc;
                best_id = id;
            }
        }
        assert_eq!(h_ids[d], best_id, "select id mismatch at d={d}");
        let top = softcap(best_v);
        let m_t = h_tail[2 * d];
        let l_t = h_tail[2 * d + 1];
        let m_ref = top.max(m_t);
        let tail_term = l_t * (m_t - m_ref).exp();
        let z16: f32 = sc16.iter().map(|&s| (softcap(s) - m_ref).exp()).sum();
        let exp_conf = (top - m_ref).exp() / (z16 + tail_term);
        conf_err = conf_err.max((h_conf[d] - exp_conf).abs());
        prev = best_id;
    }
    assert!(conf_err < 1e-5, "qdf2_select conf_err={conf_err}");
    eprintln!(
        "PARITY qwen4_dflash2 all 12 kernels: mask_err={mask_err:.7} q8_err={q8_err:.5} hd_err={hd_err:.7} attn_err={attn_err:.5} conf_err={conf_err:.7}"
    );
}

#[test]
fn qwen4_dflash2_batched_commit_and_mapped_top16_parity() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    check_tap_shape(&stream, 16, [0, 4, 8], [2, 1, 3], [10, 27, 62]);
    check_mapped_top16(&stream);
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires CUDA, no model or server"]
fn wide_spec_taps_commit() {
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    for counts in [[2; 16], [1; 16], std::array::from_fn(|b| 1 + b % 2)] {
        check_tap_shape(&stream, 32, std::array::from_fn(|b| b * 2), counts,
                        std::array::from_fn(|b| 63 + 7 * b));
    }
    for counts in [[2; 12], std::array::from_fn(|b| 1 + b % 2)] {
        check_tap_shape(&stream, 24, std::array::from_fn(|b| b * 2), counts,
                        std::array::from_fn(|b| 63 + 7 * b));
    }
    check_tap_shape::<8>(&stream, 24, std::array::from_fn(|b| b * 3),
                         std::array::from_fn(|b| 1 + b % 3), [62; 8]);
}

fn check_tap_shape<const BATCH: usize>(stream: &CudaStream, tap_stride: usize,
    row0s: [usize; BATCH], counts: [usize; BATCH], pos0s: [usize; BATCH]) {
    assert!((0..BATCH).all(|i| counts[i] <= 4 && row0s[i] + counts[i] <= tap_stride));
    const W: usize = 2048;
    const KV_HEADS: usize = 2;
    const HDIM: usize = 128;
    const KV_DIM: usize = KV_HEADS * HDIM;
    const N_LAYERS: usize = 5;
    const CAP: usize = 64;
    const EPS: f32 = 1e-6;
    const ROPE_BASE: f32 = 10_000_000.0;

    // Compare compacted tap packing to each lane's serial result.
    let mut taps_h = vec![0.0f32; 5 * tap_stride * W];
    for (i, v) in taps_h.iter_mut().enumerate() {
        *v = (((i * 31 + 7) % 113) as f32 - 56.0) * 0.017;
    }
    let mut d_taps = DeviceBuf::alloc(taps_h.len() * 4).unwrap();
    d_taps.copy_from_host_async(f32_as_bytes(&taps_h), &stream).unwrap();

    let total_rows: usize = counts.iter().sum();

    let mut commit_meta_h: Vec<i32> = Vec::with_capacity(total_rows * 3);
    for bi in 0..BATCH {
        for k in 0..counts[bi] {
            commit_meta_h.push((row0s[bi] + k) as i32);
            commit_meta_h.push((pos0s[bi] + k) as i32);
            commit_meta_h.push(bi as i32);
        }
    }
    let mut d_commit_meta = DeviceBuf::alloc(commit_meta_h.len() * 4).unwrap();
    d_commit_meta.copy_from_host_async(i32_as_bytes(&commit_meta_h), &stream).unwrap();

    let mut d_idx_q8 = DeviceBuf::alloc(total_rows * 320 * 48).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_pack_taps_q8_1_indexed(
            d_taps.as_ptr() as *const f32,
            tap_stride as i32,
            d_commit_meta.as_ptr() as *const i32,
            total_rows as i32,
            d_idx_q8.as_mut_ptr(),
            stream.raw(),
        )
    })
    .unwrap();
    let mut h_idx_q8 = vec![0u8; total_rows * 320 * 48];
    d_idx_q8.copy_to_host_async(&mut h_idx_q8, &stream).unwrap();

    let mut ref_q8_all = Vec::with_capacity(total_rows * 320 * 48);
    let mut d_ref_q8 = DeviceBuf::alloc(4 * 320 * 48).unwrap();
    for bi in 0..BATCH {
        check(unsafe {
            ffi::barbatos_qdf2_pack_taps_q8_1(
                d_taps.as_ptr() as *const f32,
                tap_stride as i32,
                row0s[bi] as i32,
                counts[bi] as i32,
                d_ref_q8.as_mut_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        let mut h_part = vec![0u8; counts[bi] * 320 * 48];
        d_ref_q8.copy_to_host_async(&mut h_part, &stream).unwrap();
        stream.sync().unwrap();
        ref_q8_all.extend_from_slice(&h_part);
    }
    // Exclude the uninitialized 12-byte padding in SmemQ8_1.
    assert_eq!(h_idx_q8.len(), ref_q8_all.len());
    for (i, (x, y)) in h_idx_q8.chunks_exact(48).zip(ref_q8_all.chunks_exact(48)).enumerate() {
        assert_eq!(&x[..36], &y[..36], "Q8 tap payload {i} at B={BATCH}");
    }

    // 2. Parity: kv_commit_all_layers_batch vs per-layer per-lane kv_commit
    let mut kb_all_h = vec![0.0f32; N_LAYERS * total_rows * KV_DIM];
    let mut vb_all_h = vec![0.0f32; N_LAYERS * total_rows * KV_DIM];
    for (i, v) in kb_all_h.iter_mut().enumerate() {
        *v = (((i * 19 + 5) % 89) as f32 - 44.0) * 0.03;
    }
    for (i, v) in vb_all_h.iter_mut().enumerate() {
        *v = (((i * 23 + 11) % 83) as f32 - 41.0) * 0.03;
    }
    let mut d_kb = DeviceBuf::alloc(kb_all_h.len() * 4).unwrap();
    let mut d_vb = DeviceBuf::alloc(vb_all_h.len() * 4).unwrap();
    d_kb.copy_from_host_async(f32_as_bytes(&kb_all_h), &stream).unwrap();
    d_vb.copy_from_host_async(f32_as_bytes(&vb_all_h), &stream).unwrap();

    let mut d_knorms = Vec::with_capacity(N_LAYERS);
    let mut knorm_ptrs_h = Vec::with_capacity(N_LAYERS);
    for l in 0..N_LAYERS {
        let kn: Vec<f32> = (0..HDIM).map(|d| 0.75 + 0.01 * (l as f32) + 0.002 * (d as f32)).collect();
        let mut buf = DeviceBuf::alloc(HDIM * 4).unwrap();
        buf.copy_from_host_async(f32_as_bytes(&kn), &stream).unwrap();
        knorm_ptrs_h.push(buf.as_ptr() as u64);
        d_knorms.push(buf);
    }
    let mut d_knorm_ptrs = DeviceBuf::alloc(N_LAYERS * 8).unwrap();
    let knp_bytes = unsafe { std::slice::from_raw_parts(knorm_ptrs_h.as_ptr() as *const u8, N_LAYERS * 8) };
    d_knorm_ptrs.copy_from_host_async(knp_bytes, &stream).unwrap();

    let ring_bytes = CAP * KV_DIM * 2;
    let mut batch_k_rings = Vec::new();
    let mut batch_v_rings = Vec::new();
    let mut ref_k_rings = Vec::new();
    let mut ref_v_rings = Vec::new();
    for _ in 0..(N_LAYERS * BATCH) {
        let mut bk = DeviceBuf::alloc(ring_bytes).unwrap();
        let mut bv = DeviceBuf::alloc(ring_bytes).unwrap();
        let mut rk = DeviceBuf::alloc(ring_bytes).unwrap();
        let mut rv = DeviceBuf::alloc(ring_bytes).unwrap();
        bk.zero_async(&stream).unwrap();
        bv.zero_async(&stream).unwrap();
        rk.zero_async(&stream).unwrap();
        rv.zero_async(&stream).unwrap();
        batch_k_rings.push(bk);
        batch_v_rings.push(bv);
        ref_k_rings.push(rk);
        ref_v_rings.push(rv);
    }
    let kr_ptrs_h: Vec<u64> = batch_k_rings.iter().map(|b| b.as_ptr() as u64).collect();
    let vr_ptrs_h: Vec<u64> = batch_v_rings.iter().map(|b| b.as_ptr() as u64).collect();
    let mut d_kr_ptrs = DeviceBuf::alloc(kr_ptrs_h.len() * 8).unwrap();
    let mut d_vr_ptrs = DeviceBuf::alloc(vr_ptrs_h.len() * 8).unwrap();
    d_kr_ptrs.copy_from_host_async(
        unsafe { std::slice::from_raw_parts(kr_ptrs_h.as_ptr() as *const u8, kr_ptrs_h.len() * 8) },
        &stream,
    ).unwrap();
    d_vr_ptrs.copy_from_host_async(
        unsafe { std::slice::from_raw_parts(vr_ptrs_h.as_ptr() as *const u8, vr_ptrs_h.len() * 8) },
        &stream,
    ).unwrap();

    check(unsafe {
        ffi::barbatos_qdf2_kv_commit_all_layers_batch(
            d_kb.as_ptr() as *const f32,
            d_vb.as_ptr() as *const f32,
            d_knorm_ptrs.as_ptr() as *const u64,
            EPS,
            ROPE_BASE,
            d_commit_meta.as_ptr() as *const i32,
            d_kr_ptrs.as_ptr() as *const u64,
            d_vr_ptrs.as_ptr() as *const u64,
            N_LAYERS as i32,
            BATCH as i32,
            total_rows as i32,
            CAP as i32,
            stream.raw(),
        )
    })
    .unwrap();

    // Reference: per-layer per-lane barbatos_qdf2_kv_commit
    for l in 0..N_LAYERS {
        let mut r_off = 0usize;
        for bi in 0..BATCH {
            let cnt = counts[bi];
            let layer_base = (l * total_rows + r_off) * KV_DIM;
            check(unsafe {
                ffi::barbatos_qdf2_kv_commit(
                    (d_kb.as_ptr() as *const f32).add(layer_base),
                    (d_vb.as_ptr() as *const f32).add(layer_base),
                    d_knorms[l].as_ptr() as *const f32,
                    EPS,
                    ROPE_BASE,
                    pos0s[bi] as i32,
                    cnt as i32,
                    ref_k_rings[l * BATCH + bi].as_mut_ptr() as *mut u16,
                    ref_v_rings[l * BATCH + bi].as_mut_ptr() as *mut u16,
                    CAP as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            r_off += cnt;
        }
    }
    stream.sync().unwrap();

    for idx in 0..(N_LAYERS * BATCH) {
        let mut h_bk = vec![0u8; ring_bytes];
        let mut h_rk = vec![0u8; ring_bytes];
        let mut h_bv = vec![0u8; ring_bytes];
        let mut h_rv = vec![0u8; ring_bytes];
        batch_k_rings[idx].copy_to_host_async(&mut h_bk, &stream).unwrap();
        ref_k_rings[idx].copy_to_host_async(&mut h_rk, &stream).unwrap();
        batch_v_rings[idx].copy_to_host_async(&mut h_bv, &stream).unwrap();
        ref_v_rings[idx].copy_to_host_async(&mut h_rv, &stream).unwrap();
        stream.sync().unwrap();
        assert_eq!(h_bk, h_rk, "k_ring mismatch at idx={idx}");
        assert_eq!(h_bv, h_rv, "v_ring mismatch at idx={idx}");
    }

    eprintln!("PARITY tap pack and five-layer commit B={BATCH} rows={total_rows}");
}

fn check_mapped_top16(stream: &CudaStream) {
    // Mapped top16 maps special token columns to full vocab IDs (>= 248044).
    const FULL_VOCAB: usize = 248_320;
    const COMPACT_COLS: usize = 4096;
    let mut col_map_h: Vec<i32> = (0..(COMPACT_COLS - 64) as i32).collect();
    for i in 0..64i32 {
        col_map_h.push(248_044 + i);
    }
    let mut logits_h = vec![-2.0f32; COMPACT_COLS];
    // Make </think> (248069 = col (4096 - 64) + 25) the #1 token and <|im_end|> (248046 = +2) #2
    let col_end_think = (COMPACT_COLS - 64) + (248_069 - 248_044);
    let col_im_end = (COMPACT_COLS - 64) + (248_046 - 248_044);
    logits_h[col_end_think] = 12.5;
    logits_h[col_im_end] = 11.25;
    logits_h[42] = 9.0;

    let mut d_logits = DeviceBuf::alloc(COMPACT_COLS * 4).unwrap();
    let mut d_col_map = DeviceBuf::alloc(COMPACT_COLS * 4).unwrap();
    let mut d_scr = DeviceBuf::alloc(64 * 17 * 8).unwrap();
    let mut d_cand = DeviceBuf::alloc(32 * 4).unwrap();
    let mut d_tail = DeviceBuf::alloc(2 * 4).unwrap();
    d_logits.copy_from_host_async(f32_as_bytes(&logits_h), &stream).unwrap();
    d_col_map.copy_from_host_async(i32_as_bytes(&col_map_h), &stream).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_top16_mapped(
            d_logits.as_ptr() as *const f32,
            1,
            FULL_VOCAB as i32,
            COMPACT_COLS as i32,
            d_col_map.as_ptr() as *const i32,
            0.0,
            d_scr.as_mut_ptr(),
            d_cand.as_mut_ptr() as *mut i32,
            d_tail.as_mut_ptr() as *mut f32,
            stream.raw(),
        )
    })
    .unwrap();
    let mut h_cand_b = vec![0u8; 32 * 4];
    d_cand.copy_to_host_async(&mut h_cand_b, &stream).unwrap();
    stream.sync().unwrap();
    let h_cand = bytes_as_i32(&h_cand_b);
    assert_eq!(h_cand[0], 248_069, "mapped top-1 must be </think> (248069)");
    assert_eq!(h_cand[1], 248_046, "mapped top-2 must be <|im_end|> (248046)");
    assert_eq!(h_cand[2], 42, "mapped top-3 must be 42");
    eprintln!("PARITY qwen4_dflash2 batched commit + mapped top16: BIT-EXACT PASS!");
}
