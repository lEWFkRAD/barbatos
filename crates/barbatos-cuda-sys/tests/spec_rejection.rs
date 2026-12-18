//! Standalone CUDA kernel parity, CUDA Graph replay parity, and invalid-shape error tests for:
//! - `barbatos_qdf2_select_sampled_batch`
//! - `barbatos_spec_reject_verify_f32`

#![cfg(not(target_os = "macos"))]

use barbatos_cuda_sys::{
    check, device_count, ffi, BarbatosTopKpParams, CudaGraphExec, CudaStream, DeviceBuf,
};

fn f32_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}
fn i32_as_bytes(s: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}
fn u16_as_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
}
fn bytes_to_i32(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    let rb = 0x0000_7fffu32 + ((u >> 16) & 1);
    (u.wrapping_add(rb) >> 16) as u16
}

#[test]
fn spec_reject_and_select_sampled_invalid_shape_errors() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    let stream = CudaStream::new().unwrap();
    // Invalid batch / n_drafts / null pointers for barbatos_qdf2_select_sampled_batch.
    let rc1 = unsafe {
        ffi::barbatos_qdf2_select_sampled_batch(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            7,
            0.0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            stream.raw(),
        )
    };
    assert_ne!(rc1, 0, "expected error on batch=0 / null ptrs");

    // Invalid batch / k_steps / total_rows > 64 / null ptrs for barbatos_spec_reject_verify_f32.
    let rc2 = unsafe {
        ffi::barbatos_spec_reject_verify_f32(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            1,
            1, // k_steps < 2 is invalid
            128,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            stream.raw(),
        )
    };
    assert_ne!(rc2, 0, "expected error on k_steps=1 / null ptrs");

    let dummy = DeviceBuf::alloc(64).unwrap();
    let rc3 = unsafe {
        ffi::barbatos_spec_reject_verify_f32(
            dummy.as_ptr() as *const f32,
            dummy.as_ptr() as *const i32,
            dummy.as_ptr() as *const i32,
            dummy.as_ptr() as *const f32,
            std::ptr::null(),
            dummy.as_ptr(),
            9,
            8, // 9 * 8 = 72 > kSplitMaxRows (64)
            128,
            dummy.as_ptr() as *mut i32,
            dummy.as_ptr() as *mut i32,
            stream.raw(),
        )
    };
    assert_ne!(
        rc3, 0,
        "expected error on total_rows=72 > kSplitMaxRows(64)"
    );
}

#[test]
fn qdf2_select_sampled_greedy_parity_and_graph_replay() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    const BATCH: usize = 2;
    const N_DRAFTS: usize = 4;
    const TOPK: usize = 16;
    const RANK: usize = 256;
    const VOCAB: usize = 128;

    let stream = CudaStream::new().unwrap();
    let meta_h: Vec<i32> = vec![3, 10, 0, 7, 20, 0];
    let mut cand_h = vec![0i32; BATCH * N_DRAFTS * 2 * TOPK];
    for r in 0..BATCH * N_DRAFTS {
        for w in 0..TOPK {
            cand_h[r * 2 * TOPK + w] = ((r * 7 + w) % VOCAB) as i32;
            let logit = 4.0f32 - (w as f32) * 0.25 + ((r % 3) as f32) * 0.1;
            cand_h[r * 2 * TOPK + TOPK + w] = logit.to_bits() as i32;
        }
    }
    let tail_h = vec![0.0f32; BATCH * N_DRAFTS * 2];
    let g_h: Vec<f32> = (0..BATCH * N_DRAFTS * RANK)
        .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.01)
        .collect();
    let pred_h: Vec<u16> = (0..VOCAB * RANK)
        .map(|i| f32_to_bf16((((i * 7 + 1) % 37) as f32 - 18.0) * 0.01))
        .collect();
    let succ_h: Vec<u16> = (0..VOCAB * RANK)
        .map(|i| f32_to_bf16((((i * 11 + 3) % 43) as f32 - 21.0) * 0.01))
        .collect();

    let mut d_meta = DeviceBuf::alloc(meta_h.len() * 4).unwrap();
    let mut d_cand = DeviceBuf::alloc(cand_h.len() * 4).unwrap();
    let mut d_tail = DeviceBuf::alloc(tail_h.len() * 4).unwrap();
    let mut d_g = DeviceBuf::alloc(g_h.len() * 4).unwrap();
    let mut d_pred = DeviceBuf::alloc(pred_h.len() * 2).unwrap();
    let mut d_succ = DeviceBuf::alloc(succ_h.len() * 2).unwrap();
    let mut d_ids_ref = DeviceBuf::alloc(BATCH * N_DRAFTS * 4).unwrap();
    let mut d_conf_ref = DeviceBuf::alloc(BATCH * N_DRAFTS * 4).unwrap();
    let mut d_ids = DeviceBuf::alloc(BATCH * N_DRAFTS * 4).unwrap();
    let mut d_conf = DeviceBuf::alloc(BATCH * N_DRAFTS * 4).unwrap();
    let mut d_qids = DeviceBuf::alloc(BATCH * N_DRAFTS * TOPK * 4).unwrap();
    let mut d_qprobs = DeviceBuf::alloc(BATCH * N_DRAFTS * TOPK * 4).unwrap();
    let mut d_params =
        DeviceBuf::alloc(BATCH * std::mem::size_of::<BarbatosTopKpParams>()).unwrap();

    d_meta
        .copy_from_host_async(i32_as_bytes(&meta_h), &stream)
        .unwrap();
    d_cand
        .copy_from_host_async(i32_as_bytes(&cand_h), &stream)
        .unwrap();
    d_tail
        .copy_from_host_async(f32_as_bytes(&tail_h), &stream)
        .unwrap();
    d_g.copy_from_host_async(f32_as_bytes(&g_h), &stream)
        .unwrap();
    d_pred
        .copy_from_host_async(u16_as_bytes(&pred_h), &stream)
        .unwrap();
    d_succ
        .copy_from_host_async(u16_as_bytes(&succ_h), &stream)
        .unwrap();

    // 1. Greedy parity: inv_temp == 0.0 must match barbatos_qdf2_select_batch bit-identically.
    let greedy_params = [BarbatosTopKpParams {
        inv_temp: 0.0,
        min_p: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: 1,
        per_row: 1,
        pad: 0,
    }; BATCH];
    let gp_bytes = unsafe {
        std::slice::from_raw_parts(
            greedy_params.as_ptr() as *const u8,
            std::mem::size_of_val(&greedy_params),
        )
    };
    d_params.copy_from_host_async(gp_bytes, &stream).unwrap();

    check(unsafe {
        ffi::barbatos_qdf2_select_batch(
            d_meta.as_ptr() as *const i32,
            d_cand.as_ptr() as *const i32,
            d_tail.as_ptr() as *const f32,
            d_g.as_ptr() as *const f32,
            d_pred.as_ptr() as *const u16,
            d_succ.as_ptr() as *const u16,
            BATCH as i32,
            N_DRAFTS as i32,
            0.0,
            d_ids_ref.as_mut_ptr() as *mut i32,
            d_conf_ref.as_mut_ptr() as *mut f32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_select_sampled_batch(
            d_meta.as_ptr() as *const i32,
            d_cand.as_ptr() as *const i32,
            d_tail.as_ptr() as *const f32,
            d_g.as_ptr() as *const f32,
            d_pred.as_ptr() as *const u16,
            d_succ.as_ptr() as *const u16,
            d_params.as_ptr(),
            BATCH as i32,
            N_DRAFTS as i32,
            0.0,
            d_ids.as_mut_ptr() as *mut i32,
            d_conf.as_mut_ptr() as *mut f32,
            d_qids.as_mut_ptr() as *mut i32,
            d_qprobs.as_mut_ptr() as *mut f32,
            stream.raw(),
        )
    })
    .unwrap();

    let mut b_ids_ref = vec![0u8; BATCH * N_DRAFTS * 4];
    let mut b_ids = vec![0u8; BATCH * N_DRAFTS * 4];
    let mut b_conf_ref = vec![0u8; BATCH * N_DRAFTS * 4];
    let mut b_conf = vec![0u8; BATCH * N_DRAFTS * 4];
    d_ids_ref
        .copy_to_host_async(&mut b_ids_ref, &stream)
        .unwrap();
    d_ids.copy_to_host_async(&mut b_ids, &stream).unwrap();
    d_conf_ref
        .copy_to_host_async(&mut b_conf_ref, &stream)
        .unwrap();
    d_conf.copy_to_host_async(&mut b_conf, &stream).unwrap();
    stream.sync().unwrap();
    assert_eq!(bytes_to_i32(&b_ids), bytes_to_i32(&b_ids_ref));
    assert_eq!(bytes_to_f32(&b_conf), bytes_to_f32(&b_conf_ref));

    // 2. Sampled mode (temp=0.7, top_k=20, top_p=0.95) + CUDA Graph capture & replay parity!
    let sampled_params = [
        BarbatosTopKpParams {
            inv_temp: 1.0 / 0.7,
            min_p: 0.0,
            top_p: 0.95,
            top_k: 20,
            seed: 0x1234_5678_9abc_def0,
            per_row: 1,
            pad: 0,
        },
        BarbatosTopKpParams {
            inv_temp: 1.0 / 0.7,
            min_p: 0.05,
            top_p: 0.90,
            top_k: 8,
            seed: 0xfedc_ba98_7654_3210,
            per_row: 1,
            pad: 0,
        },
    ];
    let sp_bytes = unsafe {
        std::slice::from_raw_parts(
            sampled_params.as_ptr() as *const u8,
            std::mem::size_of_val(&sampled_params),
        )
    };
    d_params.copy_from_host_async(sp_bytes, &stream).unwrap();

    // Eager run
    check(unsafe {
        ffi::barbatos_qdf2_select_sampled_batch(
            d_meta.as_ptr() as *const i32,
            d_cand.as_ptr() as *const i32,
            d_tail.as_ptr() as *const f32,
            d_g.as_ptr() as *const f32,
            d_pred.as_ptr() as *const u16,
            d_succ.as_ptr() as *const u16,
            d_params.as_ptr(),
            BATCH as i32,
            N_DRAFTS as i32,
            0.0,
            d_ids_ref.as_mut_ptr() as *mut i32,
            d_conf_ref.as_mut_ptr() as *mut f32,
            d_qids.as_mut_ptr() as *mut i32,
            d_qprobs.as_mut_ptr() as *mut f32,
            stream.raw(),
        )
    })
    .unwrap();
    let mut b_qids_ref = vec![0u8; BATCH * N_DRAFTS * TOPK * 4];
    let mut b_qprobs_ref = vec![0u8; BATCH * N_DRAFTS * TOPK * 4];
    d_ids_ref
        .copy_to_host_async(&mut b_ids_ref, &stream)
        .unwrap();
    d_qids.copy_to_host_async(&mut b_qids_ref, &stream).unwrap();
    d_qprobs
        .copy_to_host_async(&mut b_qprobs_ref, &stream)
        .unwrap();
    stream.sync().unwrap();

    let eager_ids = bytes_to_i32(&b_ids_ref);
    let eager_qids = bytes_to_i32(&b_qids_ref);
    let eager_qprobs = bytes_to_f32(&b_qprobs_ref);
    for r in 0..BATCH * N_DRAFTS {
        let sum: f32 = eager_qprobs[r * TOPK..(r + 1) * TOPK].iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "row {r} q_probs sum={sum} != 1.0");
        assert!(
            eager_qids[r * TOPK..(r + 1) * TOPK].contains(&eager_ids[r]),
            "sampled id {} not in q_ids support",
            eager_ids[r]
        );
    }

    // CUDA Graph capture + replay parity
    CudaGraphExec::begin_capture(&stream).unwrap();
    check(unsafe {
        ffi::barbatos_qdf2_select_sampled_batch(
            d_meta.as_ptr() as *const i32,
            d_cand.as_ptr() as *const i32,
            d_tail.as_ptr() as *const f32,
            d_g.as_ptr() as *const f32,
            d_pred.as_ptr() as *const u16,
            d_succ.as_ptr() as *const u16,
            d_params.as_ptr(),
            BATCH as i32,
            N_DRAFTS as i32,
            0.0,
            d_ids.as_mut_ptr() as *mut i32,
            d_conf.as_mut_ptr() as *mut f32,
            d_qids.as_mut_ptr() as *mut i32,
            d_qprobs.as_mut_ptr() as *mut f32,
            stream.raw(),
        )
    })
    .unwrap();
    let graph = CudaGraphExec::end_capture(&stream).unwrap();
    graph.launch(&stream).unwrap();
    let mut b_qids_g = vec![0u8; BATCH * N_DRAFTS * TOPK * 4];
    let mut b_qprobs_g = vec![0u8; BATCH * N_DRAFTS * TOPK * 4];
    d_ids.copy_to_host_async(&mut b_ids, &stream).unwrap();
    d_qids.copy_to_host_async(&mut b_qids_g, &stream).unwrap();
    d_qprobs
        .copy_to_host_async(&mut b_qprobs_g, &stream)
        .unwrap();
    stream.sync().unwrap();

    assert_eq!(bytes_to_i32(&b_ids), eager_ids);
    assert_eq!(bytes_to_i32(&b_qids_g), eager_qids);
    assert_eq!(bytes_to_f32(&b_qprobs_g), eager_qprobs);
}

#[test]
fn spec_reject_verify_small_and_split_vocab_and_graph_replay() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    let stream = CudaStream::new().unwrap();
    // Test BOTH small-vocab single-CTA (V=64) AND large split-vocab 64-CTA (V=16384)!
    for &vocab in &[64usize, 16_384usize] {
        const BATCH: usize = 2;
        const K_STEPS: usize = 4; // 3 drafts + 1 anchor
        const N_DRAFTS: usize = 3;
        const TOPK: usize = 16;

        let mut logits = vec![-10.0f32; BATCH * K_STEPS * vocab];
        // Lane 0 (greedy): argmax sequence [5, 6, 7, 8]
        for r in 0..K_STEPS {
            logits[r * vocab + (5 + r)] = 10.0;
        }
        // Lane 1 (temp=0.7, top_k=20, top_p=0.95): sharp peaks on [10, 11, 12, 13]
        for r in 0..K_STEPS {
            let base = (K_STEPS + r) * vocab;
            logits[base + (10 + r)] = 8.0;
            logits[base + (20 + r)] = 7.5;
            logits[base + (30 + r)] = 6.8;
        }

        // Lane 0 proposes [5, 6, 99] (valid_drafts=2 -> accepts 5, 6 and emits bonus 7!)
        // Lane 1 proposes [10, 11, 12] with exact-ish q_dist -> high acceptance!
        let draft_ids: Vec<i32> = vec![5, 6, 99, 10, 11, 12];
        let valid_drafts: Vec<i32> = vec![2, 3];
        let mut q_ids = vec![-1i32; BATCH * N_DRAFTS * TOPK];
        let mut q_probs = vec![0.0f32; BATCH * N_DRAFTS * TOPK];
        for i in 0..BATCH * N_DRAFTS {
            q_ids[i * TOPK] = draft_ids[i];
            q_probs[i * TOPK] = 1.0;
        }
        let mut params = Vec::with_capacity(BATCH * K_STEPS);
        for _ in 0..K_STEPS {
            params.push(BarbatosTopKpParams {
                inv_temp: 0.0,
                min_p: 0.0,
                top_p: 1.0,
                top_k: 0,
                seed: 77,
                per_row: 1,
                pad: 0,
            });
        }
        for r in 0..K_STEPS {
            params.push(BarbatosTopKpParams {
                inv_temp: 1.0 / 0.7,
                min_p: 0.0,
                top_p: 0.95,
                top_k: 20,
                seed: 0xabcd_0000 + r as u64,
                per_row: 1,
                pad: 0,
            });
        }

        let mut d_logits = DeviceBuf::alloc(logits.len() * 4).unwrap();
        let mut d_dids = DeviceBuf::alloc(draft_ids.len() * 4).unwrap();
        let mut d_qids = DeviceBuf::alloc(q_ids.len() * 4).unwrap();
        let mut d_qprobs = DeviceBuf::alloc(q_probs.len() * 4).unwrap();
        let mut d_valid = DeviceBuf::alloc(valid_drafts.len() * 4).unwrap();
        let mut d_params =
            DeviceBuf::alloc(params.len() * std::mem::size_of::<BarbatosTopKpParams>()).unwrap();
        let mut d_out_toks = DeviceBuf::alloc(BATCH * K_STEPS * 4).unwrap();
        let mut d_keep = DeviceBuf::alloc(BATCH * 4).unwrap();

        d_logits
            .copy_from_host_async(f32_as_bytes(&logits), &stream)
            .unwrap();
        d_dids
            .copy_from_host_async(i32_as_bytes(&draft_ids), &stream)
            .unwrap();
        d_qids
            .copy_from_host_async(i32_as_bytes(&q_ids), &stream)
            .unwrap();
        d_qprobs
            .copy_from_host_async(f32_as_bytes(&q_probs), &stream)
            .unwrap();
        d_valid
            .copy_from_host_async(i32_as_bytes(&valid_drafts), &stream)
            .unwrap();
        let p_bytes = unsafe {
            std::slice::from_raw_parts(
                params.as_ptr() as *const u8,
                params.len() * std::mem::size_of::<BarbatosTopKpParams>(),
            )
        };
        d_params.copy_from_host_async(p_bytes, &stream).unwrap();

        check(unsafe {
            ffi::barbatos_spec_reject_verify_f32(
                d_logits.as_ptr() as *const f32,
                d_dids.as_ptr() as *const i32,
                d_qids.as_ptr() as *const i32,
                d_qprobs.as_ptr() as *const f32,
                d_valid.as_ptr() as *const i32,
                d_params.as_ptr(),
                BATCH as i32,
                K_STEPS as i32,
                vocab as i32,
                d_out_toks.as_mut_ptr() as *mut i32,
                d_keep.as_mut_ptr() as *mut i32,
                stream.raw(),
            )
        })
        .unwrap();

        let mut b_toks_eager = vec![0u8; BATCH * K_STEPS * 4];
        let mut b_keep_eager = vec![0u8; BATCH * 4];
        d_out_toks
            .copy_to_host_async(&mut b_toks_eager, &stream)
            .unwrap();
        d_keep
            .copy_to_host_async(&mut b_keep_eager, &stream)
            .unwrap();
        stream.sync().unwrap();

        let toks_eager = bytes_to_i32(&b_toks_eager);
        let keep_eager = bytes_to_i32(&b_keep_eager);
        // Lane 0 (greedy, valid_drafts=2): commits 3 (anchor + 5 + 6), emits [5, 6, 7] (bonus 7!)
        assert_eq!(
            keep_eager[0], 3,
            "vocab={vocab} greedy valid_drafts=2 keep_len"
        );
        assert_eq!(&toks_eager[0..3], &[5, 6, 7]);
        assert!((1..=K_STEPS as i32).contains(&keep_eager[1]));

        // Capture & replay inside CUDA Graph -> must be bit-identical to eager!
        CudaGraphExec::begin_capture(&stream).unwrap();
        check(unsafe {
            ffi::barbatos_spec_reject_verify_f32(
                d_logits.as_ptr() as *const f32,
                d_dids.as_ptr() as *const i32,
                d_qids.as_ptr() as *const i32,
                d_qprobs.as_ptr() as *const f32,
                d_valid.as_ptr() as *const i32,
                d_params.as_ptr(),
                BATCH as i32,
                K_STEPS as i32,
                vocab as i32,
                d_out_toks.as_mut_ptr() as *mut i32,
                d_keep.as_mut_ptr() as *mut i32,
                stream.raw(),
            )
        })
        .unwrap();
        let graph = CudaGraphExec::end_capture(&stream).unwrap();
        graph.launch(&stream).unwrap();
        let mut b_toks_graph = vec![0u8; BATCH * K_STEPS * 4];
        let mut b_keep_graph = vec![0u8; BATCH * 4];
        d_out_toks
            .copy_to_host_async(&mut b_toks_graph, &stream)
            .unwrap();
        d_keep
            .copy_to_host_async(&mut b_keep_graph, &stream)
            .unwrap();
        stream.sync().unwrap();

        assert_eq!(bytes_to_i32(&b_keep_graph), keep_eager);
        for (bi, &kl_i32) in keep_eager.iter().enumerate().take(BATCH) {
            let kl = kl_i32 as usize;
            let base = bi * K_STEPS;
            assert_eq!(
                &bytes_to_i32(&b_toks_graph)[base..base + kl],
                &toks_eager[base..base + kl],
                "CUDA Graph replay mismatch on vocab={vocab} lane={bi}"
            );
        }
    }
}
