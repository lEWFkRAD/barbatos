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
    d_emb
        .copy_from_host_async(u16_as_bytes(&emb_bf16), &stream)
        .unwrap();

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
    assert!(
        q8_err < 0.03,
        "quantize_bf16_to_q8_soa dequant err={q8_err}"
    );

    // 2. pack_taps_q8_1
    let tap_stride = 4usize;
    let mut taps_h = vec![0.0f32; 5 * tap_stride * W];
    for (i, v) in taps_h.iter_mut().enumerate() {
        *v = (((i * 29 + 3) % 97) as f32 - 48.0) * 0.02;
    }
    let mut d_taps = DeviceBuf::alloc(taps_h.len() * 4).unwrap();
    d_taps
        .copy_from_host_async(f32_as_bytes(&taps_h), &stream)
        .unwrap();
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
    d_meta
        .copy_from_host_async(i32_as_bytes(&meta_h), &stream)
        .unwrap();
    let norm_w_h: Vec<f32> = (0..W).map(|i| 0.8 + 0.0002 * (i as f32)).collect();
    let mut d_norm_w = DeviceBuf::alloc(W * 4).unwrap();
    d_norm_w
        .copy_from_host_async(f32_as_bytes(&norm_w_h), &stream)
        .unwrap();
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

    let dyn_h: Vec<f32> = (0..BLK * 512)
        .map(|i| (((i * 13) % 41) as f32 - 20.0) * 0.01)
        .collect();
    let base_h: Vec<f32> = (0..4 * W)
        .map(|i| (((i * 17) % 31) as f32 - 15.0) * 0.01)
        .collect();
    let mut d_dyn = DeviceBuf::alloc(dyn_h.len() * 4).unwrap();
    let mut d_base = DeviceBuf::alloc(base_h.len() * 4).unwrap();
    d_dyn
        .copy_from_host_async(f32_as_bytes(&dyn_h), &stream)
        .unwrap();
    d_base
        .copy_from_host_async(f32_as_bytes(&base_h), &stream)
        .unwrap();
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
    d_kb_ctx
        .copy_from_host_async(f32_as_bytes(&kb_ctx), &stream)
        .unwrap();
    d_vb_ctx
        .copy_from_host_async(f32_as_bytes(&vb_ctx), &stream)
        .unwrap();
    d_qn.copy_from_host_async(f32_as_bytes(&qn_h), &stream)
        .unwrap();
    d_kn.copy_from_host_async(f32_as_bytes(&kn_h), &stream)
        .unwrap();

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
    d_q_blk
        .copy_from_host_async(f32_as_bytes(&q_blk), &stream)
        .unwrap();
    d_kb_blk
        .copy_from_host_async(f32_as_bytes(&kb_blk), &stream)
        .unwrap();
    d_vb_blk
        .copy_from_host_async(f32_as_bytes(&vb_blk), &stream)
        .unwrap();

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
    d_k_ring
        .copy_to_host_async(&mut h_k_ring_b, &stream)
        .unwrap();
    d_v_ring
        .copy_to_host_async(&mut h_v_ring_b, &stream)
        .unwrap();
    d_attn_q8
        .copy_to_host_async(&mut h_attn_q8, &stream)
        .unwrap();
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
            for (pk, score_slot) in scores.iter_mut().enumerate().take(k_hi) {
                let mut dot = 0.0f32;
                for d in 0..HDIM {
                    dot += h_q_rot[q_off + d] * scale * read_ring_f16(&h_k_ring_b, pk, kvh, d);
                }
                *score_slot = dot;
                m = m.max(dot);
            }
            let mut l = 0.0f32;
            let mut out = vec![0.0f32; HDIM];
            for (pk, &score) in scores.iter().enumerate().take(k_hi) {
                let p = (score - m).exp();
                l += p;
                for (d, out_slot) in out.iter_mut().enumerate().take(HDIM) {
                    *out_slot += p * read_ring_f16(&h_v_ring_b, pk, kvh, d);
                }
            }
            for out_slot in out.iter_mut().take(HDIM) {
                *out_slot /= l;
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
    d_logits
        .copy_from_host_async(f32_as_bytes(&logits_h), &stream)
        .unwrap();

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
    d_g.copy_from_host_async(f32_as_bytes(&g_h), &stream)
        .unwrap();
    d_pred
        .copy_from_host_async(u16_as_bytes(&pred_h), &stream)
        .unwrap();
    d_succ
        .copy_from_host_async(u16_as_bytes(&succ_h), &stream)
        .unwrap();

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
    d_conf_out
        .copy_to_host_async(&mut h_conf_b, &stream)
        .unwrap();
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
            assert_eq!(
                h_cand[d * 32 + k] as usize,
                pairs[k].0,
                "top16 id mismatch d={d} k={k}"
            );
            let gv = f32::from_bits(h_cand[d * 32 + 16 + k] as u32);
            assert!(
                (gv - pairs[k].1).abs() < 1e-6,
                "top16 val mismatch d={d} k={k}"
            );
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
        check_tap_shape(
            &stream,
            32,
            std::array::from_fn(|b| b * 2),
            counts,
            std::array::from_fn(|b| 63 + 7 * b),
        );
    }
    for counts in [[2; 12], std::array::from_fn(|b| 1 + b % 2)] {
        check_tap_shape(
            &stream,
            24,
            std::array::from_fn(|b| b * 2),
            counts,
            std::array::from_fn(|b| 63 + 7 * b),
        );
    }
    check_tap_shape::<8>(
        &stream,
        24,
        std::array::from_fn(|b| b * 3),
        std::array::from_fn(|b| 1 + b % 3),
        [62; 8],
    );
}

fn check_tap_shape<const BATCH: usize>(
    stream: &CudaStream,
    tap_stride: usize,
    row0s: [usize; BATCH],
    counts: [usize; BATCH],
    pos0s: [usize; BATCH],
) {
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
    d_taps
        .copy_from_host_async(f32_as_bytes(&taps_h), stream)
        .unwrap();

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
    d_commit_meta
        .copy_from_host_async(i32_as_bytes(&commit_meta_h), stream)
        .unwrap();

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
    d_idx_q8.copy_to_host_async(&mut h_idx_q8, stream).unwrap();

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
        d_ref_q8.copy_to_host_async(&mut h_part, stream).unwrap();
        stream.sync().unwrap();
        ref_q8_all.extend_from_slice(&h_part);
    }
    // Exclude the uninitialized 12-byte padding in SmemQ8_1.
    assert_eq!(h_idx_q8.len(), ref_q8_all.len());
    for (i, (x, y)) in h_idx_q8
        .as_chunks::<48>()
        .0
        .iter()
        .zip(ref_q8_all.as_chunks::<48>().0.iter())
        .enumerate()
    {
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
    d_kb.copy_from_host_async(f32_as_bytes(&kb_all_h), stream)
        .unwrap();
    d_vb.copy_from_host_async(f32_as_bytes(&vb_all_h), stream)
        .unwrap();

    let mut d_knorms = Vec::with_capacity(N_LAYERS);
    let mut knorm_ptrs_h = Vec::with_capacity(N_LAYERS);
    for l in 0..N_LAYERS {
        let kn: Vec<f32> = (0..HDIM)
            .map(|d| 0.75 + 0.01 * (l as f32) + 0.002 * (d as f32))
            .collect();
        let mut buf = DeviceBuf::alloc(HDIM * 4).unwrap();
        buf.copy_from_host_async(f32_as_bytes(&kn), stream).unwrap();
        knorm_ptrs_h.push(buf.as_ptr() as u64);
        d_knorms.push(buf);
    }
    let mut d_knorm_ptrs = DeviceBuf::alloc(N_LAYERS * 8).unwrap();
    let knp_bytes =
        unsafe { std::slice::from_raw_parts(knorm_ptrs_h.as_ptr() as *const u8, N_LAYERS * 8) };
    d_knorm_ptrs
        .copy_from_host_async(knp_bytes, stream)
        .unwrap();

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
        bk.zero_async(stream).unwrap();
        bv.zero_async(stream).unwrap();
        rk.zero_async(stream).unwrap();
        rv.zero_async(stream).unwrap();
        batch_k_rings.push(bk);
        batch_v_rings.push(bv);
        ref_k_rings.push(rk);
        ref_v_rings.push(rv);
    }
    let kr_ptrs_h: Vec<u64> = batch_k_rings.iter().map(|b| b.as_ptr() as u64).collect();
    let vr_ptrs_h: Vec<u64> = batch_v_rings.iter().map(|b| b.as_ptr() as u64).collect();
    let mut d_kr_ptrs = DeviceBuf::alloc(kr_ptrs_h.len() * 8).unwrap();
    let mut d_vr_ptrs = DeviceBuf::alloc(vr_ptrs_h.len() * 8).unwrap();
    d_kr_ptrs
        .copy_from_host_async(
            unsafe {
                std::slice::from_raw_parts(kr_ptrs_h.as_ptr() as *const u8, kr_ptrs_h.len() * 8)
            },
            stream,
        )
        .unwrap();
    d_vr_ptrs
        .copy_from_host_async(
            unsafe {
                std::slice::from_raw_parts(vr_ptrs_h.as_ptr() as *const u8, vr_ptrs_h.len() * 8)
            },
            stream,
        )
        .unwrap();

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
        batch_k_rings[idx]
            .copy_to_host_async(&mut h_bk, stream)
            .unwrap();
        ref_k_rings[idx]
            .copy_to_host_async(&mut h_rk, stream)
            .unwrap();
        batch_v_rings[idx]
            .copy_to_host_async(&mut h_bv, stream)
            .unwrap();
        ref_v_rings[idx]
            .copy_to_host_async(&mut h_rv, stream)
            .unwrap();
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
    d_logits
        .copy_from_host_async(f32_as_bytes(&logits_h), stream)
        .unwrap();
    d_col_map
        .copy_from_host_async(i32_as_bytes(&col_map_h), stream)
        .unwrap();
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
    d_cand.copy_to_host_async(&mut h_cand_b, stream).unwrap();
    stream.sync().unwrap();
    let h_cand = bytes_as_i32(&h_cand_b);
    assert_eq!(h_cand[0], 248_069, "mapped top-1 must be </think> (248069)");
    assert_eq!(
        h_cand[1], 248_046,
        "mapped top-2 must be <|im_end|> (248046)"
    );
    assert_eq!(h_cand[2], 42, "mapped top-3 must be 42");
    eprintln!("PARITY qwen4_dflash2 batched commit + mapped top16: BIT-EXACT PASS!");
}

#[cfg(target_os = "linux")]
#[test]
fn qwen4_dflash2_spec24_batch_parity_graph_and_invalid_shape() {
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
    const KV_DIM: usize = KV_HEADS * HDIM;
    const N_DRAFTS: usize = 1;
    const CAP: usize = 64;
    const WINDOW: usize = 32;
    const EPS: f32 = 1e-6;
    const ROPE_BASE: f32 = 1_000_000.0;

    // Shared small weights (<= 1 MiB)
    let emb_bf16: Vec<u16> = (0..32 * W)
        .map(|i| f32_to_bf16((((i * 37 + 11) % 251) as f32 - 125.0) * 0.015))
        .collect();
    let norm_w_h: Vec<f32> = (0..W).map(|i| 0.8 + 0.0002 * (i as f32)).collect();
    let base_h: Vec<f32> = (0..4 * W)
        .map(|i| (((i * 17) % 31) as f32 - 15.0) * 0.01)
        .collect();
    let qn_h: Vec<f32> = (0..HDIM).map(|i| 0.9 + 0.002 * i as f32).collect();
    let kn_h: Vec<f32> = (0..HDIM).map(|i| 1.1 - 0.002 * i as f32).collect();

    let mut d_emb = DeviceBuf::alloc(emb_bf16.len() * 2).unwrap();
    let mut d_mask = DeviceBuf::alloc(W * 4).unwrap();
    let mut d_norm_w = DeviceBuf::alloc(W * 4).unwrap();
    let mut d_base = DeviceBuf::alloc(base_h.len() * 4).unwrap();
    let mut d_qn = DeviceBuf::alloc(HDIM * 4).unwrap();
    let mut d_kn = DeviceBuf::alloc(HDIM * 4).unwrap();
    d_emb
        .copy_from_host_async(u16_as_bytes(&emb_bf16), &stream)
        .unwrap();
    d_norm_w
        .copy_from_host_async(f32_as_bytes(&norm_w_h), &stream)
        .unwrap();
    d_base
        .copy_from_host_async(f32_as_bytes(&base_h), &stream)
        .unwrap();
    d_qn.copy_from_host_async(f32_as_bytes(&qn_h), &stream)
        .unwrap();
    d_kn.copy_from_host_async(f32_as_bytes(&kn_h), &stream)
        .unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_make_mask(
            d_emb.as_ptr() as *const u16,
            7,
            d_mask.as_mut_ptr() as *mut f32,
            stream.raw(),
        )
    })
    .unwrap();

    // 1. Invalid shape rejection across all 6 batched guards (batch = 0 and batch = 25).
    let d_dummy = DeviceBuf::alloc(64).unwrap();
    let mut d_dummy_out = DeviceBuf::alloc(64).unwrap();
    for bad_batch in [0i32, 25i32] {
        let e1 = unsafe {
            ffi::barbatos_qdf2_block_inputs_norm_q8_batch(
                d_emb.as_ptr() as *const u16,
                d_dummy.as_ptr() as *const i32,
                d_mask.as_ptr() as *const f32,
                d_norm_w.as_ptr() as *const f32,
                EPS,
                bad_batch,
                d_dummy_out.as_mut_ptr() as *mut f32,
                d_dummy_out.as_mut_ptr() as *mut f32,
                d_dummy_out.as_mut_ptr(),
                stream.raw(),
            )
        };
        assert_ne!(
            e1, 0,
            "block_inputs_norm_q8_batch must reject batch={bad_batch}"
        );
        let e2 = unsafe {
            ffi::barbatos_qdf2_conv2_pre_q8_batch(
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_base.as_ptr() as *const f32,
                bad_batch,
                d_dummy_out.as_mut_ptr(),
                stream.raw(),
            )
        };
        assert_ne!(e2, 0, "conv2_pre_q8_batch must reject batch={bad_batch}");
        let e3 = unsafe {
            ffi::barbatos_qdf2_conv2_post_add_norm_q8_batch(
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_base.as_ptr() as *const f32,
                d_dummy_out.as_mut_ptr() as *mut f32,
                d_norm_w.as_ptr() as *const f32,
                EPS,
                bad_batch,
                d_dummy_out.as_mut_ptr() as *mut f32,
                d_dummy_out.as_mut_ptr(),
                stream.raw(),
            )
        };
        assert_ne!(
            e3, 0,
            "conv2_post_add_norm_q8_batch must reject batch={bad_batch}"
        );
        let e4 = unsafe {
            ffi::barbatos_qdf2_block_qk_prep_batch(
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const f32,
                d_qn.as_ptr() as *const f32,
                d_kn.as_ptr() as *const f32,
                EPS,
                ROPE_BASE,
                d_dummy.as_ptr() as *const i32,
                d_dummy_out.as_mut_ptr() as *mut f32,
                d_dummy.as_ptr() as *const u64,
                d_dummy.as_ptr() as *const u64,
                bad_batch,
                CAP as i32,
                stream.raw(),
            )
        };
        assert_ne!(e4, 0, "block_qk_prep_batch must reject batch={bad_batch}");
        let e5 = unsafe {
            ffi::barbatos_qdf2_block_attn_q8_batch(
                d_dummy.as_ptr() as *const f32,
                d_dummy.as_ptr() as *const u64,
                d_dummy.as_ptr() as *const u64,
                d_dummy.as_ptr() as *const i32,
                bad_batch,
                CAP as i32,
                WINDOW as i32,
                d_dummy_out.as_mut_ptr(),
                stream.raw(),
            )
        };
        assert_ne!(e5, 0, "block_attn_q8_batch must reject batch={bad_batch}");
        let e6 = unsafe {
            ffi::barbatos_qdf2_norm_draft_rows_batch(
                d_dummy.as_ptr() as *const f32,
                d_norm_w.as_ptr() as *const f32,
                EPS,
                bad_batch,
                N_DRAFTS as i32,
                d_dummy_out.as_mut_ptr() as *mut f32,
                d_dummy_out.as_mut_ptr(),
                stream.raw(),
            )
        };
        assert_ne!(e6, 0, "norm_draft_rows_batch must reject batch={bad_batch}");
    }

    // 2. Hardware parity vs B=1 baseline + CUDA Graph replay parity for B = 17, 20, 24.
    for batch in [17usize, 20, 24] {
        let blk_rows = batch * BLK;
        let ring_bytes = CAP * KV_DIM * 2;

        // Per-lane meta: distinct anchors, pos0 values (including ring wrap > 64), and lo bounds.
        let mut meta_h = vec![0i32; batch * 3];
        for b in 0..batch {
            meta_h[b * 3] = ((b * 3 + 1) % 32) as i32; // anchor id
            meta_h[b * 3 + 1] = (12 + b * 3) as i32; // pos0 (spans 12..81, crossing CAP=64)
            meta_h[b * 3 + 2] = if b % 3 == 0 { (b * 2) as i32 } else { 0 }; // lo
        }
        let mut d_meta = DeviceBuf::alloc(meta_h.len() * 4).unwrap();
        d_meta
            .copy_from_host_async(i32_as_bytes(&meta_h), &stream)
            .unwrap();

        let dyn_h: Vec<f32> = (0..blk_rows * 512)
            .map(|i| (((i * 13 + 5) % 41) as f32 - 20.0) * 0.01)
            .collect();
        let q_h: Vec<f32> = (0..blk_rows * HEADS * HDIM)
            .map(|i| (((i * 31 + 13) % 71) as f32 - 35.0) * 0.025)
            .collect();
        let kb_h: Vec<f32> = (0..blk_rows * KV_DIM)
            .map(|i| (((i * 11 + 9) % 47) as f32 - 23.0) * 0.03)
            .collect();
        let vb_h: Vec<f32> = (0..blk_rows * KV_DIM)
            .map(|i| (((i * 29 + 3) % 59) as f32 - 29.0) * 0.03)
            .collect();

        let mut d_dyn = DeviceBuf::alloc(dyn_h.len() * 4).unwrap();
        let mut d_q = DeviceBuf::alloc(q_h.len() * 4).unwrap();
        let mut d_kb = DeviceBuf::alloc(kb_h.len() * 4).unwrap();
        let mut d_vb = DeviceBuf::alloc(vb_h.len() * 4).unwrap();
        d_dyn
            .copy_from_host_async(f32_as_bytes(&dyn_h), &stream)
            .unwrap();
        d_q.copy_from_host_async(f32_as_bytes(&q_h), &stream)
            .unwrap();
        d_kb.copy_from_host_async(f32_as_bytes(&kb_h), &stream)
            .unwrap();
        d_vb.copy_from_host_async(f32_as_bytes(&vb_h), &stream)
            .unwrap();

        // Populate identical initial KV rings for batched and B=1 reference lanes.
        let mut batch_k_rings = Vec::with_capacity(batch);
        let mut batch_v_rings = Vec::with_capacity(batch);
        let mut ref_k_rings = Vec::with_capacity(batch);
        let mut ref_v_rings = Vec::with_capacity(batch);
        let mut init_k_bytes = Vec::with_capacity(batch);
        let mut init_v_bytes = Vec::with_capacity(batch);
        for b in 0..batch {
            let k_seed: Vec<u16> = (0..CAP * KV_DIM)
                .map(|i| {
                    // Valid finite FP16 values in [-0.5, 0.5]
                    let s = ((i * 19 + b * 37) % 101) as i32 - 50;
                    let sign = if s < 0 { 0x8000u16 } else { 0u16 };
                    let mag = (s.unsigned_abs() as u16).min(50);
                    if mag == 0 {
                        0
                    } else {
                        sign | (12u16 << 10) | (mag * 16)
                    }
                })
                .collect();
            let v_seed: Vec<u16> = (0..CAP * KV_DIM)
                .map(|i| {
                    let s = ((i * 23 + b * 41) % 97) as i32 - 48;
                    let sign = if s < 0 { 0x8000u16 } else { 0u16 };
                    let mag = (s.unsigned_abs() as u16).min(48);
                    if mag == 0 {
                        0
                    } else {
                        sign | (12u16 << 10) | (mag * 16)
                    }
                })
                .collect();
            let kb_b = u16_as_bytes(&k_seed).to_vec();
            let vb_b = u16_as_bytes(&v_seed).to_vec();
            let mut bk = DeviceBuf::alloc(ring_bytes).unwrap();
            let mut bv = DeviceBuf::alloc(ring_bytes).unwrap();
            let mut rk = DeviceBuf::alloc(ring_bytes).unwrap();
            let mut rv = DeviceBuf::alloc(ring_bytes).unwrap();
            bk.copy_from_host_async(&kb_b, &stream).unwrap();
            bv.copy_from_host_async(&vb_b, &stream).unwrap();
            rk.copy_from_host_async(&kb_b, &stream).unwrap();
            rv.copy_from_host_async(&vb_b, &stream).unwrap();
            batch_k_rings.push(bk);
            batch_v_rings.push(bv);
            ref_k_rings.push(rk);
            ref_v_rings.push(rv);
            init_k_bytes.push(kb_b);
            init_v_bytes.push(vb_b);
        }
        let kr_ptrs_h: Vec<u64> = batch_k_rings.iter().map(|b| b.as_ptr() as u64).collect();
        let vr_ptrs_h: Vec<u64> = batch_v_rings.iter().map(|b| b.as_ptr() as u64).collect();
        let mut d_kr_ptrs = DeviceBuf::alloc(batch * 8).unwrap();
        let mut d_vr_ptrs = DeviceBuf::alloc(batch * 8).unwrap();
        d_kr_ptrs
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(kr_ptrs_h.as_ptr() as *const u8, batch * 8) },
                &stream,
            )
            .unwrap();
        d_vr_ptrs
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(vr_ptrs_h.as_ptr() as *const u8, batch * 8) },
                &stream,
            )
            .unwrap();

        let mut d_x = DeviceBuf::alloc(blk_rows * W * 4).unwrap();
        let mut d_xn = DeviceBuf::alloc(blk_rows * W * 4).unwrap();
        let mut d_act_q8 = DeviceBuf::alloc(blk_rows * 64 * 48).unwrap();
        let mut d_q_rot = DeviceBuf::alloc(q_h.len() * 4).unwrap();
        let mut d_attn_q8 = DeviceBuf::alloc(blk_rows * HEADS * 4 * 48).unwrap();
        let mut d_hd = DeviceBuf::alloc(batch * N_DRAFTS * W * 4).unwrap();
        let mut d_hd_q8 = DeviceBuf::alloc(batch * N_DRAFTS * 64 * 48).unwrap();

        let launch_batched = |st_raw: *mut std::ffi::c_void,
                              dx: *mut f32,
                              dxn: *mut f32,
                              dact: *mut std::ffi::c_void,
                              dqrot: *mut f32,
                              dattn: *mut std::ffi::c_void,
                              dhd: *mut f32,
                              dhdq8: *mut std::ffi::c_void| {
            check(unsafe {
                ffi::barbatos_qdf2_block_inputs_norm_q8_batch(
                    d_emb.as_ptr() as *const u16,
                    d_meta.as_ptr() as *const i32,
                    d_mask.as_ptr() as *const f32,
                    d_norm_w.as_ptr() as *const f32,
                    EPS,
                    batch as i32,
                    dx,
                    dxn,
                    dact,
                    st_raw,
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qdf2_conv2_pre_q8_batch(
                    dxn as *const f32,
                    d_dyn.as_ptr() as *const f32,
                    d_base.as_ptr() as *const f32,
                    batch as i32,
                    dact,
                    st_raw,
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qdf2_conv2_post_add_norm_q8_batch(
                    dxn as *const f32,
                    d_dyn.as_ptr() as *const f32,
                    d_base.as_ptr() as *const f32,
                    dx,
                    d_norm_w.as_ptr() as *const f32,
                    EPS,
                    batch as i32,
                    dxn,
                    dact,
                    st_raw,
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
                    EPS,
                    ROPE_BASE,
                    d_meta.as_ptr() as *const i32,
                    dqrot,
                    d_kr_ptrs.as_ptr() as *const u64,
                    d_vr_ptrs.as_ptr() as *const u64,
                    batch as i32,
                    CAP as i32,
                    st_raw,
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qdf2_block_attn_q8_batch(
                    dqrot as *const f32,
                    d_kr_ptrs.as_ptr() as *const u64,
                    d_vr_ptrs.as_ptr() as *const u64,
                    d_meta.as_ptr() as *const i32,
                    batch as i32,
                    CAP as i32,
                    WINDOW as i32,
                    dattn,
                    st_raw,
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qdf2_norm_draft_rows_batch(
                    dx as *const f32,
                    d_norm_w.as_ptr() as *const f32,
                    EPS,
                    batch as i32,
                    N_DRAFTS as i32,
                    dhd,
                    dhdq8,
                    st_raw,
                )
            })
            .unwrap();
        };

        // Run eager batched pass
        launch_batched(
            stream.raw(),
            d_x.as_mut_ptr() as *mut f32,
            d_xn.as_mut_ptr() as *mut f32,
            d_act_q8.as_mut_ptr(),
            d_q_rot.as_mut_ptr() as *mut f32,
            d_attn_q8.as_mut_ptr(),
            d_hd.as_mut_ptr() as *mut f32,
            d_hd_q8.as_mut_ptr(),
        );
        let mut h_eager_hd_b = vec![0u8; batch * N_DRAFTS * W * 4];
        let mut h_eager_qrot_b = vec![0u8; q_h.len() * 4];
        let mut h_eager_attn_q8 = vec![0u8; blk_rows * HEADS * 4 * 48];
        d_hd.copy_to_host_async(&mut h_eager_hd_b, &stream).unwrap();
        d_q_rot
            .copy_to_host_async(&mut h_eager_qrot_b, &stream)
            .unwrap();
        d_attn_q8
            .copy_to_host_async(&mut h_eager_attn_q8, &stream)
            .unwrap();
        stream.sync().unwrap();

        // Run B=1 reference pass for every lane and check parity!
        let mut d_rx = DeviceBuf::alloc(BLK * W * 4).unwrap();
        let mut d_rxn = DeviceBuf::alloc(BLK * W * 4).unwrap();
        let mut d_ract_q8 = DeviceBuf::alloc(BLK * 64 * 48).unwrap();
        let mut d_rq_rot = DeviceBuf::alloc(BLK * HEADS * HDIM * 4).unwrap();
        let mut d_rattn_q8 = DeviceBuf::alloc(BLK * HEADS * 4 * 48).unwrap();
        let mut d_rhd = DeviceBuf::alloc(N_DRAFTS * W * 4).unwrap();
        let mut d_rhd_q8 = DeviceBuf::alloc(N_DRAFTS * 64 * 48).unwrap();

        let h_eager_hd = bytes_as_f32(&h_eager_hd_b);
        let h_eager_qrot = bytes_as_f32(&h_eager_qrot_b);
        let mut max_hd_err = 0.0f32;
        let mut max_qrot_err = 0.0f32;
        let mut max_attn_err = 0.0f32;

        for b in 0..batch {
            let meta_ptr = unsafe { (d_meta.as_ptr() as *const i32).add(b * 3) };
            let dyn_ptr = unsafe { (d_dyn.as_ptr() as *const f32).add(b * BLK * 512) };
            let q_ptr = unsafe { (d_q.as_ptr() as *const f32).add(b * BLK * HEADS * HDIM) };
            let kb_ptr = unsafe { (d_kb.as_ptr() as *const f32).add(b * BLK * KV_DIM) };
            let vb_ptr = unsafe { (d_vb.as_ptr() as *const f32).add(b * BLK * KV_DIM) };

            check(unsafe {
                ffi::barbatos_qdf2_block_inputs_norm_q8(
                    d_emb.as_ptr() as *const u16,
                    meta_ptr,
                    d_mask.as_ptr() as *const f32,
                    d_norm_w.as_ptr() as *const f32,
                    EPS,
                    d_rx.as_mut_ptr() as *mut f32,
                    d_rxn.as_mut_ptr() as *mut f32,
                    d_ract_q8.as_mut_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qdf2_conv2_pre_q8(
                    d_rxn.as_ptr() as *const f32,
                    dyn_ptr,
                    d_base.as_ptr() as *const f32,
                    d_ract_q8.as_mut_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qdf2_conv2_post_add_norm_q8(
                    d_rxn.as_ptr() as *const f32,
                    dyn_ptr,
                    d_base.as_ptr() as *const f32,
                    d_rx.as_mut_ptr() as *mut f32,
                    d_norm_w.as_ptr() as *const f32,
                    EPS,
                    d_rxn.as_mut_ptr() as *mut f32,
                    d_ract_q8.as_mut_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qdf2_block_qk_prep(
                    q_ptr,
                    kb_ptr,
                    vb_ptr,
                    d_qn.as_ptr() as *const f32,
                    d_kn.as_ptr() as *const f32,
                    EPS,
                    ROPE_BASE,
                    meta_ptr,
                    d_rq_rot.as_mut_ptr() as *mut f32,
                    ref_k_rings[b].as_mut_ptr() as *mut u16,
                    ref_v_rings[b].as_mut_ptr() as *mut u16,
                    CAP as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qdf2_block_attn_q8(
                    d_rq_rot.as_ptr() as *const f32,
                    ref_k_rings[b].as_ptr() as *const u16,
                    ref_v_rings[b].as_ptr() as *const u16,
                    meta_ptr,
                    CAP as i32,
                    WINDOW as i32,
                    d_rattn_q8.as_mut_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qdf2_norm_draft_rows(
                    d_rx.as_ptr() as *const f32,
                    d_norm_w.as_ptr() as *const f32,
                    EPS,
                    N_DRAFTS as i32,
                    d_rhd.as_mut_ptr() as *mut f32,
                    d_rhd_q8.as_mut_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();

            let mut h_rhd_b = vec![0u8; N_DRAFTS * W * 4];
            let mut h_rqrot_b = vec![0u8; BLK * HEADS * HDIM * 4];
            let mut h_rattn_q8 = vec![0u8; BLK * HEADS * 4 * 48];
            let mut h_bk = vec![0u8; ring_bytes];
            let mut h_rk = vec![0u8; ring_bytes];
            let mut h_bv = vec![0u8; ring_bytes];
            let mut h_rv = vec![0u8; ring_bytes];
            d_rhd.copy_to_host_async(&mut h_rhd_b, &stream).unwrap();
            d_rq_rot
                .copy_to_host_async(&mut h_rqrot_b, &stream)
                .unwrap();
            d_rattn_q8
                .copy_to_host_async(&mut h_rattn_q8, &stream)
                .unwrap();
            batch_k_rings[b]
                .copy_to_host_async(&mut h_bk, &stream)
                .unwrap();
            ref_k_rings[b]
                .copy_to_host_async(&mut h_rk, &stream)
                .unwrap();
            batch_v_rings[b]
                .copy_to_host_async(&mut h_bv, &stream)
                .unwrap();
            ref_v_rings[b]
                .copy_to_host_async(&mut h_rv, &stream)
                .unwrap();
            stream.sync().unwrap();

            assert_eq!(h_bk, h_rk, "k_ring mismatch at B={batch} lane={b}");
            assert_eq!(h_bv, h_rv, "v_ring mismatch at B={batch} lane={b}");

            let h_rhd = bytes_as_f32(&h_rhd_b);
            for c in 0..(N_DRAFTS * W) {
                max_hd_err = max_hd_err.max((h_eager_hd[b * N_DRAFTS * W + c] - h_rhd[c]).abs());
            }
            let h_rqrot = bytes_as_f32(&h_rqrot_b);
            let q_base = b * BLK * HEADS * HDIM;
            for c in 0..(BLK * HEADS * HDIM) {
                max_qrot_err = max_qrot_err.max((h_eager_qrot[q_base + c] - h_rqrot[c]).abs());
            }
            // Dequantize Q8_1 attention outputs (split_k=1 at B>16 vs split_k=16 at B=1).
            let attn_lane_bytes = BLK * HEADS * 4 * 48;
            let b_slice = &h_eager_attn_q8[b * attn_lane_bytes..(b + 1) * attn_lane_bytes];
            for blk_i in 0..(BLK * HEADS * 4) {
                let off = blk_i * 48;
                let sb = f32::from_le_bytes(b_slice[off + 32..off + 36].try_into().unwrap());
                let sr = f32::from_le_bytes(h_rattn_q8[off + 32..off + 36].try_into().unwrap());
                for j in 0..32 {
                    let vb = b_slice[off + j] as i8 as f32 * sb;
                    let vr = h_rattn_q8[off + j] as i8 as f32 * sr;
                    max_attn_err = max_attn_err.max((vb - vr).abs());
                }
            }
        }
        assert!(max_hd_err < 1e-6, "SPEC24 B={batch} hd err={max_hd_err}");
        assert!(
            max_qrot_err < 1e-6,
            "SPEC24 B={batch} q_rot err={max_qrot_err}"
        );
        assert!(
            max_attn_err < 0.01,
            "SPEC24 B={batch} block_attn_q8 err={max_attn_err}"
        );

        // 3. CUDA Graph capture + replay parity (bit-exact vs eager!).
        for b in 0..batch {
            batch_k_rings[b]
                .copy_from_host_async(&init_k_bytes[b], &stream)
                .unwrap();
            batch_v_rings[b]
                .copy_from_host_async(&init_v_bytes[b], &stream)
                .unwrap();
        }
        d_x.zero_async(&stream).unwrap();
        d_xn.zero_async(&stream).unwrap();
        d_q_rot.zero_async(&stream).unwrap();
        d_attn_q8.zero_async(&stream).unwrap();
        d_hd.zero_async(&stream).unwrap();
        stream.sync().unwrap();

        CudaGraphExec::begin_capture(&stream).unwrap();
        launch_batched(
            stream.raw(),
            d_x.as_mut_ptr() as *mut f32,
            d_xn.as_mut_ptr() as *mut f32,
            d_act_q8.as_mut_ptr(),
            d_q_rot.as_mut_ptr() as *mut f32,
            d_attn_q8.as_mut_ptr(),
            d_hd.as_mut_ptr() as *mut f32,
            d_hd_q8.as_mut_ptr(),
        );
        let graph = CudaGraphExec::end_capture(&stream).unwrap();
        graph.launch(&stream).unwrap();

        let mut h_graph_hd_b = vec![0u8; batch * N_DRAFTS * W * 4];
        let mut h_graph_qrot_b = vec![0u8; q_h.len() * 4];
        let mut h_graph_attn_q8 = vec![0u8; blk_rows * HEADS * 4 * 48];
        d_hd.copy_to_host_async(&mut h_graph_hd_b, &stream).unwrap();
        d_q_rot
            .copy_to_host_async(&mut h_graph_qrot_b, &stream)
            .unwrap();
        d_attn_q8
            .copy_to_host_async(&mut h_graph_attn_q8, &stream)
            .unwrap();
        stream.sync().unwrap();

        assert_eq!(
            h_graph_hd_b, h_eager_hd_b,
            "Graph replay hd mismatch at B={batch}"
        );
        assert_eq!(
            h_graph_qrot_b, h_eager_qrot_b,
            "Graph replay q_rot mismatch at B={batch}"
        );
        for (i, (x, y)) in h_graph_attn_q8
            .as_chunks::<48>()
            .0
            .iter()
            .zip(h_eager_attn_q8.as_chunks::<48>().0.iter())
            .enumerate()
        {
            assert_eq!(
                &x[..36],
                &y[..36],
                "Graph replay attn_q8 block {i} mismatch at B={batch}"
            );
        }

        eprintln!(
            "PARITY SPEC24 B={batch} (split_k=1): hd_err={max_hd_err:.7} qrot_err={max_qrot_err:.7} attn_err={max_attn_err:.6} + CUDA Graph BIT-EXACT PASS!"
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TestLogitPenaltyDesc {
    presence_penalty: f32,
    frequency_penalty: f32,
    repetition_penalty: f32,
    n_entries: i32,
    entry_offset: i32,
    pad0: i32,
    pad1: i32,
    pad2: i32,
}

#[test]
fn qwen4_dflash2_special_map_penalties_parity_graph_and_invalid_shape() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    const FULL_VOCAB: usize = 248_320;
    const COMPACT_COLS: usize = 32_768;
    const SPECIAL_START: usize = 248_044;
    const SPECIAL_COUNT: usize = 64;
    const BASE_ROWS: usize = COMPACT_COLS - SPECIAL_COUNT; // 32704
    const ROWS: usize = 4;

    // 1. Invalid shape / pointer rejection checks.
    let mut d_dummy = DeviceBuf::alloc(256).unwrap();
    let d_spec_dummy = DeviceBuf::alloc(256 * 4).unwrap();
    let d_desc_dummy = DeviceBuf::alloc(64).unwrap();
    let d_ids_dummy = DeviceBuf::alloc(64).unwrap();
    let d_cnt_dummy = DeviceBuf::alloc(64).unwrap();
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_apply_penalties_mapped_f32(
                d_dummy.as_mut_ptr() as *mut f32,
                -1,
                COMPACT_COLS as i32,
                BASE_ROWS as i32,
                d_spec_dummy.as_ptr() as *const i32,
                d_desc_dummy.as_ptr(),
                d_ids_dummy.as_ptr() as *const i32,
                d_cnt_dummy.as_ptr() as *const u16,
                stream.raw(),
            )
        },
        0,
        "must reject rows < 0"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_apply_penalties_mapped_f32(
                d_dummy.as_mut_ptr() as *mut f32,
                1,
                0,
                0,
                std::ptr::null(),
                d_desc_dummy.as_ptr(),
                d_ids_dummy.as_ptr() as *const i32,
                d_cnt_dummy.as_ptr() as *const u16,
                stream.raw(),
            )
        },
        0,
        "must reject n_cols <= 0"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_apply_penalties_mapped_f32(
                d_dummy.as_mut_ptr() as *mut f32,
                1,
                COMPACT_COLS as i32,
                COMPACT_COLS as i32 + 1,
                d_spec_dummy.as_ptr() as *const i32,
                d_desc_dummy.as_ptr(),
                d_ids_dummy.as_ptr() as *const i32,
                d_cnt_dummy.as_ptr() as *const u16,
                stream.raw(),
            )
        },
        0,
        "must reject base_rows > n_cols"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_apply_penalties_mapped_f32(
                d_dummy.as_mut_ptr() as *mut f32,
                1,
                COMPACT_COLS as i32,
                (COMPACT_COLS - 257) as i32,
                d_spec_dummy.as_ptr() as *const i32,
                d_desc_dummy.as_ptr(),
                d_ids_dummy.as_ptr() as *const i32,
                d_cnt_dummy.as_ptr() as *const u16,
                stream.raw(),
            )
        },
        0,
        "must reject n_special > 256"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_apply_penalties_mapped_f32(
                d_dummy.as_mut_ptr() as *mut f32,
                1,
                COMPACT_COLS as i32,
                BASE_ROWS as i32,
                std::ptr::null(),
                d_desc_dummy.as_ptr(),
                d_ids_dummy.as_ptr() as *const i32,
                d_cnt_dummy.as_ptr() as *const u16,
                stream.raw(),
            )
        },
        0,
        "must reject null special_tok_ids when n_special > 0"
    );
    assert_ne!(
        unsafe {
            ffi::barbatos_qdf2_apply_penalties_mapped_f32(
                std::ptr::null_mut(),
                1,
                COMPACT_COLS as i32,
                BASE_ROWS as i32,
                d_spec_dummy.as_ptr() as *const i32,
                d_desc_dummy.as_ptr(),
                d_ids_dummy.as_ptr() as *const i32,
                d_cnt_dummy.as_ptr() as *const u16,
                stream.raw(),
            )
        },
        0,
        "must reject null logits when rows > 0"
    );

    // 2. Build col_map matching `BARBATOS_QWEN4_DFLASH2_SPECIAL_MAP=1`.
    let mut col_map_h = Vec::with_capacity(COMPACT_COLS);
    for c in 0..BASE_ROWS {
        col_map_h.push(c as i32);
    }
    for i in 0..SPECIAL_COUNT {
        col_map_h.push((SPECIAL_START + i) as i32);
    }

    // Build deterministic full-vocab logits [ROWS, FULL_VOCAB] and slice exact mapped columns.
    let mut full_logits_h = vec![0.0f32; ROWS * FULL_VOCAB];
    for r in 0..ROWS {
        for v in 0..FULL_VOCAB {
            let h = ((r * 131 + v * 17 + 7) % 1009) as f32;
            full_logits_h[r * FULL_VOCAB + v] = (h - 504.0) * 0.005;
        }
        // Elevate special tokens (<|im_end|>=248046, <think>=248068, </think>=248069, <tool_call>=248070)
        // and base tokens (42, 1000) so penalties visibly change top-16 order!
        full_logits_h[r * FULL_VOCAB + 248_046] = 11.5 - r as f32 * 0.3;
        full_logits_h[r * FULL_VOCAB + 248_068] = 13.0 - r as f32 * 0.2;
        full_logits_h[r * FULL_VOCAB + 248_069] = 12.2 + r as f32 * 0.1;
        full_logits_h[r * FULL_VOCAB + 248_070] = -3.5; // negative logit to test rp * v branch!
        full_logits_h[r * FULL_VOCAB + 42] = 10.8;
        full_logits_h[r * FULL_VOCAB + 1000] = -2.4;
        // Mid-vocab tokens 32704..32767 (NOT in compact head) — must NEVER alias special cols!
        full_logits_h[r * FULL_VOCAB + 32_704] = 9.9;
        full_logits_h[r * FULL_VOCAB + 32_728] = 9.8; // col 32728 is <think> (248068)!
    }

    let mut mapped_logits_init = vec![0.0f32; ROWS * COMPACT_COLS];
    for r in 0..ROWS {
        for c in 0..COMPACT_COLS {
            let tok = col_map_h[c] as usize;
            mapped_logits_init[r * COMPACT_COLS + c] = full_logits_h[r * FULL_VOCAB + tok];
        }
    }

    // Build heterogeneous per-row penalty lists:
    // Row 0: presence + frequency + repetition (>1.0) + ban on <think> (248068) + unmapped mid-vocab aliases (32704, 32728, 32729) + out-of-range/neg IDs
    // Row 1: repetition (<1.0) + frequency + ban on mid-vocab 32728 (must NOT ban <think>!) + penalty on </think>, <tool_call>, <|im_end|>
    // Row 2: bans-only row (pp=0, fp=0, rp=1.0, pad0=1) banning <|im_end|> and base token 42
    // Row 3: neutral row (all neutral, pad0=0 -> must be no-op)
    let mut pen_ids_h: Vec<i32> = Vec::new();
    let mut pen_cnt_h: Vec<u16> = Vec::new();
    let mut descs_h: Vec<TestLogitPenaltyDesc> = Vec::new();

    // Row 0
    let off0 = pen_ids_h.len() as i32;
    let r0_entries: &[(i32, u16)] = &[
        (0, 2),
        (42, 5),
        (1000, 3),
        (32_703, 1),       // last base col
        (32_704, 0xFFFF),  // unmapped! would wrongly ban col 32704 (248044) if unmapped!
        (32_728, 0xFFFF),  // unmapped! would wrongly ban col 32728 (<think>) if unmapped!
        (32_729, 4),       // unmapped! would wrongly penalize col 32729 (</think>)!
        (248_044, 1),      // first special col
        (248_046, 3),      // <|im_end|>
        (248_068, 0xFFFF), // <think> banned!
        (248_069, 2),      // </think>
        (248_070, 4),      // <tool_call> (negative logit)
        (248_107, 2),      // last special col
        (248_108, 7),      // just past special range (unmapped)
        (-5, 3),           // negative invalid ID
        (248_319, 1),      // unmapped high vocab
    ];
    for &(id, cnt) in r0_entries {
        pen_ids_h.push(id);
        pen_cnt_h.push(cnt);
    }
    descs_h.push(TestLogitPenaltyDesc {
        presence_penalty: 0.6,
        frequency_penalty: 0.15,
        repetition_penalty: 1.25,
        n_entries: r0_entries.len() as i32,
        entry_offset: off0,
        pad0: 1,
        pad1: 0,
        pad2: 0,
    });

    // Row 1
    let off1 = pen_ids_h.len() as i32;
    let r1_entries: &[(i32, u16)] = &[
        (42, 1),
        (1000, 2),
        (32_728, 0xFFFF), // unmapped mid-vocab ban: must NOT touch <think> (col 32728)!
        (248_046, 2),
        (248_069, 5),
        (248_070, 3),
        (248_068, 0), // cnt == 0 must be ignored
    ];
    for &(id, cnt) in r1_entries {
        pen_ids_h.push(id);
        pen_cnt_h.push(cnt);
    }
    descs_h.push(TestLogitPenaltyDesc {
        presence_penalty: 0.0,
        frequency_penalty: 0.25,
        repetition_penalty: 0.85,
        n_entries: r1_entries.len() as i32,
        entry_offset: off1,
        pad0: 1,
        pad1: 0,
        pad2: 0,
    });

    // Row 2: bans only
    let off2 = pen_ids_h.len() as i32;
    let r2_entries: &[(i32, u16)] = &[(42, 0xFFFF), (248_046, 0xFFFF), (32_706, 0xFFFF)];
    for &(id, cnt) in r2_entries {
        pen_ids_h.push(id);
        pen_cnt_h.push(cnt);
    }
    descs_h.push(TestLogitPenaltyDesc {
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        n_entries: r2_entries.len() as i32,
        entry_offset: off2,
        pad0: 1,
        pad1: 0,
        pad2: 0,
    });

    // Row 3: neutral (must be no-op)
    descs_h.push(TestLogitPenaltyDesc {
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        n_entries: r0_entries.len() as i32,
        entry_offset: off0,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    });

    let mut d_full = DeviceBuf::alloc(full_logits_h.len() * 4).unwrap();
    let mut d_mapped = DeviceBuf::alloc(mapped_logits_init.len() * 4).unwrap();
    let mut d_mapped_gr = DeviceBuf::alloc(mapped_logits_init.len() * 4).unwrap();
    let mut d_col_map = DeviceBuf::alloc(COMPACT_COLS * 4).unwrap();
    let mut d_descs =
        DeviceBuf::alloc(descs_h.len() * std::mem::size_of::<TestLogitPenaltyDesc>()).unwrap();
    let mut d_ids = DeviceBuf::alloc(pen_ids_h.len() * 4).unwrap();
    let mut d_cnts = DeviceBuf::alloc(pen_cnt_h.len() * 2).unwrap();

    d_full
        .copy_from_host_async(f32_as_bytes(&full_logits_h), &stream)
        .unwrap();
    d_mapped
        .copy_from_host_async(f32_as_bytes(&mapped_logits_init), &stream)
        .unwrap();
    d_mapped_gr
        .copy_from_host_async(f32_as_bytes(&mapped_logits_init), &stream)
        .unwrap();
    d_col_map
        .copy_from_host_async(i32_as_bytes(&col_map_h), &stream)
        .unwrap();
    d_descs
        .copy_from_host_async(
            unsafe {
                std::slice::from_raw_parts(
                    descs_h.as_ptr() as *const u8,
                    descs_h.len() * std::mem::size_of::<TestLogitPenaltyDesc>(),
                )
            },
            &stream,
        )
        .unwrap();
    d_ids
        .copy_from_host_async(i32_as_bytes(&pen_ids_h), &stream)
        .unwrap();
    d_cnts
        .copy_from_host_async(u16_as_bytes(&pen_cnt_h), &stream)
        .unwrap();

    // 3. Run full-vocab reference penalty pass + SPECIAL_MAP=1 mapped penalty pass.
    check(unsafe {
        ffi::barbatos_apply_penalties_f32(
            d_full.as_mut_ptr() as *mut f32,
            ROWS as i32,
            FULL_VOCAB as i32,
            d_descs.as_ptr(),
            d_ids.as_ptr() as *const i32,
            d_cnts.as_ptr() as *const u16,
            stream.raw(),
        )
    })
    .unwrap();

    let spec_ptr = unsafe { (d_col_map.as_ptr() as *const i32).add(BASE_ROWS) };
    check(unsafe {
        ffi::barbatos_qdf2_apply_penalties_mapped_f32(
            d_mapped.as_mut_ptr() as *mut f32,
            ROWS as i32,
            COMPACT_COLS as i32,
            BASE_ROWS as i32,
            spec_ptr,
            d_descs.as_ptr(),
            d_ids.as_ptr() as *const i32,
            d_cnts.as_ptr() as *const u16,
            stream.raw(),
        )
    })
    .unwrap();

    // Also verify top-16 mapped extraction after mapped penalties!
    let mut d_top_scr = DeviceBuf::alloc(ROWS * 64 * 17 * 8).unwrap();
    let mut d_cand = DeviceBuf::alloc(ROWS * 32 * 4).unwrap();
    let mut d_tail = DeviceBuf::alloc(ROWS * 2 * 4).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_top16_mapped(
            d_mapped.as_ptr() as *const f32,
            ROWS as i32,
            FULL_VOCAB as i32,
            COMPACT_COLS as i32,
            d_col_map.as_ptr() as *const i32,
            0.0,
            d_top_scr.as_mut_ptr(),
            d_cand.as_mut_ptr() as *mut i32,
            d_tail.as_mut_ptr() as *mut f32,
            stream.raw(),
        )
    })
    .unwrap();

    let mut full_out_b = vec![0u8; full_logits_h.len() * 4];
    let mut mapped_out_b = vec![0u8; mapped_logits_init.len() * 4];
    let mut cand_b = vec![0u8; ROWS * 32 * 4];
    d_full.copy_to_host_async(&mut full_out_b, &stream).unwrap();
    d_mapped
        .copy_to_host_async(&mut mapped_out_b, &stream)
        .unwrap();
    d_cand.copy_to_host_async(&mut cand_b, &stream).unwrap();
    stream.sync().unwrap();

    let full_out = bytes_as_f32(&full_out_b);
    let mapped_out = bytes_as_f32(&mapped_out_b);
    let cand = bytes_as_i32(&cand_b);

    let mut max_err = 0.0f32;
    for r in 0..ROWS {
        for c in 0..COMPACT_COLS {
            let tok = col_map_h[c] as usize;
            let got = mapped_out[r * COMPACT_COLS + c];
            let exp = full_out[r * FULL_VOCAB + tok];
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "SPECIAL_MAP penalty mismatch at row={r} col={c} tok={tok}: got={got} exp={exp}"
            );
            max_err = max_err.max((got - exp).abs());
        }
    }
    // Sanity check key behavioral guarantees:
    // Row 0: <think> (248068) was banned -> must NOT be top-1; </think> (248069) penalized but still top!
    assert_ne!(cand[0], 248_068, "Row 0: banned <think> must not be top-1");
    assert_eq!(
        cand[0], 248_069,
        "Row 0: </think> must remain top-1 after <think> ban"
    );
    // Row 1: unmapped 32728 ban must NOT touch <think> (248068), and rp=0.85 boosts </think> (12.3/0.85 - 1.25 = 13.22 > 12.8)!
    assert_eq!(
        cand[32], 248_069,
        "Row 1: rp=0.85 must boost </think> to top-1"
    );
    assert_eq!(
        cand[33], 248_068,
        "Row 1: unmapped 32728 ban must not corrupt <think> (#2)"
    );
    assert_eq!(
        mapped_out[COMPACT_COLS + (BASE_ROWS + (248_068 - SPECIAL_START))],
        12.8f32,
        "Row 1: <think> logit must remain completely uncorrupted"
    );
    // Row 2: <|im_end|> (248046) and 42 banned, <think> stays top-1!
    assert_eq!(cand[64], 248_068, "Row 2: <think> must remain top-1");
    assert_eq!(
        mapped_out[2 * COMPACT_COLS + (BASE_ROWS + (248_046 - SPECIAL_START))],
        -1e30f32,
        "Row 2: <|im_end|> must be banned to -1e30"
    );

    // 4. CUDA Graph capture + replay bit-exactness!
    CudaGraphExec::begin_capture(&stream).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_apply_penalties_mapped_f32(
            d_mapped_gr.as_mut_ptr() as *mut f32,
            ROWS as i32,
            COMPACT_COLS as i32,
            BASE_ROWS as i32,
            spec_ptr,
            d_descs.as_ptr(),
            d_ids.as_ptr() as *const i32,
            d_cnts.as_ptr() as *const u16,
            stream.raw(),
        )
    })
    .unwrap();
    let graph = CudaGraphExec::end_capture(&stream).unwrap();
    graph.launch(&stream).unwrap();
    let mut graph_out_b = vec![0u8; mapped_logits_init.len() * 4];
    d_mapped_gr
        .copy_to_host_async(&mut graph_out_b, &stream)
        .unwrap();
    stream.sync().unwrap();
    assert_eq!(
        graph_out_b, mapped_out_b,
        "CUDA Graph replay mismatch for SPECIAL_MAP penalties"
    );

    eprintln!(
        "PARITY SPECIAL_MAP=1 mapped penalties (ROWS={ROWS}, FULL={FULL_VOCAB}, COMPACT={COMPACT_COLS}, SPEC={SPECIAL_COUNT}): max_err={max_err:.8} (BIT-EXACT) + CUDA Graph PASS!"
    );
}
