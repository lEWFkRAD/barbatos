//! Hardware parity & CUDA Graph tests for `barbatos_qwen4_bridge_draft_to_verify`
//! (Zero-Sync GPU Draft -> Verify bridge).
//!
//! Verifies:
//! 1. Bit-exact 16-head PLE n-gram row IDs vs CPU reference (including `eos_id` segment resets
//!    and signed 64-bit `rem_euclid` edge cases).
//! 2. Mixed GPU DFlash2 + CPU prompt-lookup batches across `B = 1..=24`, `n_drafts = 1..=7`.
//! 3. Out-of-range draft token clamping (`< 0` -> `0`, `>= n_vocab` -> `n_vocab - 1`).
//! 4. Exact GPU->GPU top-16 rejection distribution forwarding + one-hot fallback for prompt-lookup lanes.
//! 5. CUDA Graph capture + replay safety and invalid-argument rejection.

use barbatos_cuda_sys::ffi::{
    barbatos_qwen4_bridge_draft_to_verify, BarbatosQwen4DraftBridgeMeta, BarbatosQwen4PleHashConst,
};
#[cfg(target_os = "linux")]
use barbatos_cuda_sys::ffi::{
    barbatos_qwen4_gdn_commit_all_dev_keep_f32,
    barbatos_qwen4_gdn_commit_all_dev_keep_fp16state_f32, barbatos_qwen4_gdn_commit_all_f32,
    barbatos_qwen4_gdn_commit_all_fp16state_f32, barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32,
    barbatos_qwen4_gdn_conv_commit_all_dev_keep_f32, barbatos_qwen4_gdn_conv_commit_batch_all_f32,
    barbatos_qwen4_ple_conv_commit_batch_f32, barbatos_qwen4_ple_dilated_conv_add_batch_snap_f32,
};
use barbatos_cuda_sys::{check, device_count, CudaEvent, CudaGraphExec, CudaStream, DeviceBuf};

const Q_TOPK: usize = 16;

fn cpu_compute_ple_row_ids(
    tokens: &[u32],
    prev_ctx: [u32; 2],
    eos_id: u32,
    pc: &BarbatosQwen4PleHashConst,
) -> Vec<u64> {
    let mut hist = Vec::with_capacity(tokens.len() + 2);
    hist.push(prev_ctx[0]);
    hist.push(prev_ctx[1]);
    hist.extend_from_slice(tokens);

    let total = hist.len();
    let mut seg_start = vec![0usize; total];
    let mut last_eos: isize = -1;
    for i in 0..total {
        seg_start[i] = (last_eos + 1) as usize;
        if hist[i] == eos_id {
            last_eos = i as isize;
        }
    }

    let (m0, m1, m2) = (pc.multipliers[0], pc.multipliers[1], pc.multipliers[2]);
    let mut out = Vec::with_capacity(tokens.len() * 16);
    for i in 2..total {
        let pos_in_seg = i.saturating_sub(seg_start[i]);
        let s0 = hist[i] as i64;
        let s1 = if pos_in_seg >= 1 { hist[i - 1] } else { eos_id } as i64;
        let s2 = if pos_in_seg >= 2 { hist[i - 2] } else { eos_id } as i64;
        let h2 = s0.wrapping_mul(m0) ^ s1.wrapping_mul(m1);
        let h3 = h2 ^ s2.wrapping_mul(m2);
        for head in 0..8 {
            out.push((h2.rem_euclid(pc.vocab_sizes[head]) + pc.offsets[head]) as u64);
        }
        for head in 8..16 {
            out.push((h3.rem_euclid(pc.vocab_sizes[head]) + pc.offsets[head]) as u64);
        }
    }
    out
}

fn sample_ple_const() -> BarbatosQwen4PleHashConst {
    let mut vocab_sizes = [0i64; 16];
    let mut offsets = [0i64; 16];
    let mut acc = 0i64;
    for h in 0..16 {
        let vs = 999983i64 + (h as i64) * 1009;
        vocab_sizes[h] = vs;
        offsets[h] = acc;
        acc += vs;
    }
    // Include huge/negative multipliers to exercise full signed 64-bit wrapping & rem_euclid!
    BarbatosQwen4PleHashConst {
        multipliers: [
            -7046029254386353131i64,
            6364136223846793005i64,
            -3812423987815349877i64,
        ],
        vocab_sizes,
        offsets,
    }
}

fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn as_bytes_mut<T>(s: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

#[test]
fn qwen4_bridge_draft_to_verify_parity_clamping_and_rejection() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    let stream = CudaStream::new().expect("cuda stream");
    let pc = sample_ple_const();
    let n_vocab = 248_320i32;

    for &(batch, n_drafts) in &[
        (1usize, 7usize),
        (2, 7),
        (3, 7),
        (4, 7),
        (5, 5),
        (6, 4),
        (4, 3),
        (8, 2),
        (16, 1),
        (24, 1),
    ] {
        let k_steps = 1 + n_drafts;
        let total_rows = batch * k_steps;
        let total_drafts = batch * n_drafts;

        // Mix GPU lanes (even) and CPU prompt-lookup lanes (every 3rd when batch >= 3)
        let mut meta = Vec::with_capacity(batch);
        let mut lkp_drafts = vec![0i32; total_drafts];
        let mut gpu_count = 0usize;
        for bi in 0..batch {
            let is_lkp = batch >= 3 && (bi % 3 == 1);
            let gpu_lane_idx = if is_lkp {
                -1
            } else {
                let idx = gpu_count as i32;
                gpu_count += 1;
                idx
            };
            let eos_id = 151_645i32;
            // Deliberately inject EOS into prev0/prev1/anchor on several lanes
            let prev0 = if bi % 4 == 0 {
                eos_id
            } else {
                (bi * 997 + 13) as i32 % n_vocab
            };
            let prev1 = if bi % 5 == 2 {
                eos_id
            } else {
                (bi * 4099 + 77) as i32 % n_vocab
            };
            let anchor = if bi % 7 == 3 {
                eos_id
            } else {
                (bi * 12347 + 5) as i32 % n_vocab
            };
            meta.push(BarbatosQwen4DraftBridgeMeta {
                anchor,
                prev0,
                prev1,
                eos_id,
                gpu_lane_idx,
                pad: 0,
            });
            if is_lkp {
                for d in 0..n_drafts {
                    lkp_drafts[bi * n_drafts + d] = ((bi * 31 + d * 131 + 17) as i32) % n_vocab;
                }
            }
        }

        let mut df2_ids = vec![0i32; gpu_count * n_drafts];
        let mut df2_q_ids = vec![-1i32; gpu_count * n_drafts * Q_TOPK];
        let mut df2_q_probs = vec![0.0f32; gpu_count * n_drafts * Q_TOPK];
        for gi in 0..gpu_count {
            for d in 0..n_drafts {
                let idx = gi * n_drafts + d;
                // Test negative, in-range, EOS, and overflow clamping
                df2_ids[idx] = match (gi + d) % 6 {
                    0 => -5,
                    1 => n_vocab + 42,
                    2 => 151_645,
                    _ => ((gi * 7919 + d * 104729 + 99) as i32) % n_vocab,
                };
                for k in 0..Q_TOPK {
                    df2_q_ids[idx * Q_TOPK + k] = ((idx * 19 + k * 7) as i32) % n_vocab;
                    df2_q_probs[idx * Q_TOPK + k] = 1.0 / (Q_TOPK as f32);
                }
            }
        }

        let mut meta_dev = DeviceBuf::alloc(std::mem::size_of_val(meta.as_slice())).unwrap();
        let mut df2_ids_dev = DeviceBuf::alloc((df2_ids.len() * 4).max(4)).unwrap();
        let mut lkp_dev = DeviceBuf::alloc((lkp_drafts.len() * 4).max(4)).unwrap();
        let mut df2_q_ids_dev = DeviceBuf::alloc((df2_q_ids.len() * 4).max(4)).unwrap();
        let mut df2_q_probs_dev = DeviceBuf::alloc((df2_q_probs.len() * 4).max(4)).unwrap();
        let mut tok_ids_dev = DeviceBuf::alloc(total_rows * 4).unwrap();
        let mut ple_ids_dev = DeviceBuf::alloc(total_rows * 16 * 8).unwrap();
        let mut rej_dids_dev = DeviceBuf::alloc(total_drafts * 4).unwrap();
        let mut rej_qids_dev = DeviceBuf::alloc(total_drafts * Q_TOPK * 4).unwrap();
        let mut rej_qprobs_dev = DeviceBuf::alloc(total_drafts * Q_TOPK * 4).unwrap();

        meta_dev
            .copy_from_host_async(as_bytes(&meta), &stream)
            .unwrap();
        if !df2_ids.is_empty() {
            df2_ids_dev
                .copy_from_host_async(as_bytes(&df2_ids), &stream)
                .unwrap();
            df2_q_ids_dev
                .copy_from_host_async(as_bytes(&df2_q_ids), &stream)
                .unwrap();
            df2_q_probs_dev
                .copy_from_host_async(as_bytes(&df2_q_probs), &stream)
                .unwrap();
        }
        lkp_dev
            .copy_from_host_async(as_bytes(&lkp_drafts), &stream)
            .unwrap();

        check(unsafe {
            barbatos_qwen4_bridge_draft_to_verify(
                meta_dev.as_ptr() as *const BarbatosQwen4DraftBridgeMeta,
                df2_ids_dev.as_ptr() as *const i32,
                lkp_dev.as_ptr() as *const i32,
                df2_q_ids_dev.as_ptr() as *const i32,
                df2_q_probs_dev.as_ptr() as *const f32,
                tok_ids_dev.as_mut_ptr() as *mut i32,
                ple_ids_dev.as_mut_ptr() as *mut u64,
                rej_dids_dev.as_mut_ptr() as *mut i32,
                rej_qids_dev.as_mut_ptr() as *mut i32,
                rej_qprobs_dev.as_mut_ptr() as *mut f32,
                &pc,
                batch as i32,
                n_drafts as i32,
                n_vocab,
                1,
                stream.raw(),
            )
        })
        .expect("bridge launch");

        let mut got_toks = vec![0i32; total_rows];
        let mut got_ple = vec![0u64; total_rows * 16];
        let mut got_rdids = vec![0i32; total_drafts];
        let mut got_rqids = vec![0i32; total_drafts * Q_TOPK];
        let mut got_rqprobs = vec![0.0f32; total_drafts * Q_TOPK];

        tok_ids_dev
            .copy_to_host_async(as_bytes_mut(&mut got_toks), &stream)
            .unwrap();
        ple_ids_dev
            .copy_to_host_async(as_bytes_mut(&mut got_ple), &stream)
            .unwrap();
        rej_dids_dev
            .copy_to_host_async(as_bytes_mut(&mut got_rdids), &stream)
            .unwrap();
        rej_qids_dev
            .copy_to_host_async(as_bytes_mut(&mut got_rqids), &stream)
            .unwrap();
        rej_qprobs_dev
            .copy_to_host_async(as_bytes_mut(&mut got_rqprobs), &stream)
            .unwrap();
        stream.sync().unwrap();

        for bi in 0..batch {
            let m = meta[bi];
            let mut expected_block = Vec::with_capacity(k_steps);
            expected_block.push(m.anchor.clamp(0, n_vocab - 1) as u32);
            for d in 0..n_drafts {
                let raw = if m.gpu_lane_idx >= 0 {
                    df2_ids[m.gpu_lane_idx as usize * n_drafts + d]
                } else {
                    lkp_drafts[bi * n_drafts + d]
                };
                let clamped = raw.clamp(0, n_vocab - 1);
                expected_block.push(clamped as u32);
                assert_eq!(got_rdids[bi * n_drafts + d], clamped);
                let dst_q = (bi * n_drafts + d) * Q_TOPK;
                if m.gpu_lane_idx >= 0 {
                    let src_q = (m.gpu_lane_idx as usize * n_drafts + d) * Q_TOPK;
                    assert_eq!(
                        &got_rqids[dst_q..dst_q + Q_TOPK],
                        &df2_q_ids[src_q..src_q + Q_TOPK]
                    );
                    assert_eq!(
                        &got_rqprobs[dst_q..dst_q + Q_TOPK],
                        &df2_q_probs[src_q..src_q + Q_TOPK]
                    );
                } else {
                    assert_eq!(got_rqids[dst_q], clamped);
                    assert_eq!(got_rqprobs[dst_q], 1.0f32);
                    for k in 1..Q_TOPK {
                        assert_eq!(got_rqids[dst_q + k], -1);
                        assert_eq!(got_rqprobs[dst_q + k], 0.0f32);
                    }
                }
            }
            for r in 0..k_steps {
                assert_eq!(
                    got_toks[bi * k_steps + r] as u32,
                    expected_block[r],
                    "tok mismatch B={batch} bi={bi} r={r}"
                );
            }
            let expected_ple = cpu_compute_ple_row_ids(
                &expected_block,
                [m.prev0 as u32, m.prev1 as u32],
                m.eos_id as u32,
                &pc,
            );
            let got_lane_ple = &got_ple[bi * k_steps * 16..(bi + 1) * k_steps * 16];
            assert_eq!(
                got_lane_ple,
                expected_ple.as_slice(),
                "PLE row_id bit-exact mismatch B={batch} n_drafts={n_drafts} bi={bi}"
            );
        }
    }
}

#[test]
fn qwen4_bridge_draft_to_verify_cuda_graph_and_invalid_args() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    let stream = CudaStream::new().expect("cuda stream");
    let pc = sample_ple_const();

    // Invalid args must return non-zero error
    assert_ne!(
        unsafe {
            barbatos_qwen4_bridge_draft_to_verify(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &pc,
                0,
                3,
                248_320,
                0,
                stream.raw(),
            )
        },
        0
    );

    // CUDA Graph capture + replay safety
    let meta = [
        BarbatosQwen4DraftBridgeMeta {
            anchor: 42,
            prev0: 10,
            prev1: 20,
            eos_id: 151_645,
            gpu_lane_idx: 0,
            pad: 0,
        },
        BarbatosQwen4DraftBridgeMeta {
            anchor: 99,
            prev0: 151_645,
            prev1: 30,
            eos_id: 151_645,
            gpu_lane_idx: 1,
            pad: 0,
        },
    ];
    let df2_ids = [100i32, 200, 300, 400, 500, 600];
    let mut meta_dev = DeviceBuf::alloc(std::mem::size_of_val(&meta)).unwrap();
    let mut df2_dev = DeviceBuf::alloc(df2_ids.len() * 4).unwrap();
    let mut tok_dev = DeviceBuf::alloc(2 * 4 * 4).unwrap();
    let mut ple_dev = DeviceBuf::alloc(2 * 4 * 16 * 8).unwrap();
    meta_dev
        .copy_from_host_async(as_bytes(&meta), &stream)
        .unwrap();
    df2_dev
        .copy_from_host_async(as_bytes(&df2_ids), &stream)
        .unwrap();
    stream.sync().unwrap();

    CudaGraphExec::begin_capture(&stream).unwrap();
    check(unsafe {
        barbatos_qwen4_bridge_draft_to_verify(
            meta_dev.as_ptr() as *const BarbatosQwen4DraftBridgeMeta,
            df2_dev.as_ptr() as *const i32,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            tok_dev.as_mut_ptr() as *mut i32,
            ple_dev.as_mut_ptr() as *mut u64,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &pc,
            2,
            3,
            248_320,
            0,
            stream.raw(),
        )
    })
    .unwrap();
    let graph = CudaGraphExec::end_capture(&stream).unwrap();
    graph.launch(&stream).unwrap();
    let mut got_toks = vec![0i32; 8];
    tok_dev
        .copy_to_host_async(as_bytes_mut(&mut got_toks), &stream)
        .unwrap();
    stream.sync().unwrap();
    assert_eq!(got_toks, vec![42, 100, 200, 300, 99, 400, 500, 600]);
}

#[cfg(target_os = "linux")]
#[test]
fn qwen4_gdn_commit_all_dev_keep_parity_graph_and_invalid_args() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    let stream = CudaStream::new().expect("cuda stream");

    // 1. Invalid argument checks
    assert_ne!(
        unsafe {
            barbatos_qwen4_gdn_commit_all_dev_keep_f32(
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                2,
                8,
                2,
                4,
                stream.raw(),
            )
        },
        0
    );
    assert_ne!(
        unsafe {
            barbatos_qwen4_gdn_commit_all_dev_keep_fp16state_f32(
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                2,
                8,
                2,
                4,
                stream.raw(),
            )
        },
        0
    );
    assert_ne!(
        unsafe {
            barbatos_qwen4_gdn_conv_commit_all_dev_keep_f32(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                2,
                4,
                7,
                256,
                stream.raw(),
            )
        },
        0
    );

    // 2. Bit-exact FP32 GDN SSM dev_keep parity vs host keep_len (including ssm_base save!)
    let n_lin = 3usize;
    let max_rows = 8usize;
    let num_k_heads = 2usize;
    let num_v_heads = 4usize;
    let log_row_elems = (num_k_heads + num_v_heads) * 128 + 2 * num_v_heads;
    let ssm_visit_elems = num_v_heads * 128 * 128;

    let mut init_ssm = vec![0.0f32; n_lin * ssm_visit_elems];
    for (i, v) in init_ssm.iter_mut().enumerate() {
        *v = (((i * 37 + 11) % 97) as f32 - 48.0) * 0.01;
    }
    let mut gdn_log = vec![0.0f32; n_lin * max_rows * log_row_elems];
    for lin in 0..n_lin {
        for r in 0..max_rows {
            let base = (lin * max_rows + r) * log_row_elems;
            for hk in 0..num_k_heads {
                for d in 0..128 {
                    gdn_log[base + hk * 128 + d] =
                        (((lin * 13 + r * 7 + hk * 5 + d) % 31) as f32 - 15.0) * 0.005;
                }
            }
            let v_off = num_k_heads * 128;
            for hv in 0..num_v_heads {
                for d in 0..128 {
                    gdn_log[base + v_off + hv * 128 + d] =
                        (((lin * 19 + r * 11 + hv * 3 + d) % 29) as f32 - 14.0) * 0.01;
                }
                gdn_log[base + v_off + num_v_heads * 128 + hv] = 0.92;
                gdn_log[base + v_off + num_v_heads * 128 + num_v_heads + hv] = 0.25;
            }
        }
    }

    let mut log_dev = DeviceBuf::alloc(gdn_log.len() * 4).unwrap();
    log_dev
        .copy_from_host_async(as_bytes(&gdn_log), &stream)
        .unwrap();

    let mut ssm_ref_bufs: Vec<DeviceBuf> = Vec::new();
    let mut ssm_dev_bufs: Vec<DeviceBuf> = Vec::new();
    let mut ptrs_ref = Vec::new();
    let mut ptrs_dev = Vec::new();
    for _lin in 0..n_lin {
        let b_ref = DeviceBuf::alloc(ssm_visit_elems * 4).unwrap();
        let b_dev = DeviceBuf::alloc(ssm_visit_elems * 4).unwrap();
        ptrs_ref.push(b_ref.as_ptr() as u64);
        ptrs_dev.push(b_dev.as_ptr() as u64);
        ssm_ref_bufs.push(b_ref);
        ssm_dev_bufs.push(b_dev);
    }
    let mut ptrs_ref_dev = DeviceBuf::alloc(n_lin * 8).unwrap();
    let mut ptrs_dev_dev = DeviceBuf::alloc(n_lin * 8).unwrap();
    ptrs_ref_dev
        .copy_from_host_async(as_bytes(&ptrs_ref), &stream)
        .unwrap();
    ptrs_dev_dev
        .copy_from_host_async(as_bytes(&ptrs_dev), &stream)
        .unwrap();

    let mut base_ref_dev = DeviceBuf::alloc(n_lin * ssm_visit_elems * 4).unwrap();
    let mut base_dev_dev = DeviceBuf::alloc(n_lin * ssm_visit_elems * 4).unwrap();
    let mut keep_len_dev = DeviceBuf::alloc(4).unwrap();

    // Capture CUDA Graph for dev_keep SSM commit once and replay across keep_len in [1, 4, 8]!
    let init_keep = [1i32];
    keep_len_dev
        .copy_from_host_async(as_bytes(&init_keep), &stream)
        .unwrap();
    stream.sync().unwrap();

    CudaGraphExec::begin_capture(&stream).unwrap();
    check(unsafe {
        barbatos_qwen4_gdn_commit_all_dev_keep_f32(
            ptrs_dev_dev.as_ptr() as *const u64,
            base_dev_dev.as_mut_ptr() as *mut f32,
            log_dev.as_ptr() as *const f32,
            keep_len_dev.as_ptr() as *const i32,
            n_lin as i32,
            max_rows as i32,
            num_k_heads as i32,
            num_v_heads as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let ssm_graph = CudaGraphExec::end_capture(&stream).unwrap();

    for keep in [1i32, 4, 8] {
        for lin in 0..n_lin {
            let slice = &init_ssm[lin * ssm_visit_elems..(lin + 1) * ssm_visit_elems];
            ssm_ref_bufs[lin]
                .copy_from_host_async(as_bytes(slice), &stream)
                .unwrap();
            ssm_dev_bufs[lin]
                .copy_from_host_async(as_bytes(slice), &stream)
                .unwrap();
        }
        keep_len_dev
            .copy_from_host_async(as_bytes(&[keep]), &stream)
            .unwrap();

        check(unsafe {
            barbatos_qwen4_gdn_commit_all_f32(
                ptrs_ref_dev.as_ptr() as *const u64,
                base_ref_dev.as_mut_ptr() as *mut f32,
                log_dev.as_ptr() as *const f32,
                n_lin as i32,
                max_rows as i32,
                keep,
                0,
                num_k_heads as i32,
                num_v_heads as i32,
                stream.raw(),
            )
        })
        .unwrap();
        ssm_graph.launch(&stream).unwrap();

        let mut got_base_ref = vec![0.0f32; n_lin * ssm_visit_elems];
        let mut got_base_dev = vec![0.0f32; n_lin * ssm_visit_elems];
        base_ref_dev
            .copy_to_host_async(as_bytes_mut(&mut got_base_ref), &stream)
            .unwrap();
        base_dev_dev
            .copy_to_host_async(as_bytes_mut(&mut got_base_dev), &stream)
            .unwrap();
        stream.sync().unwrap();
        assert_eq!(
            got_base_ref, got_base_dev,
            "ssm_base mismatch for keep={keep}"
        );

        for lin in 0..n_lin {
            let mut r = vec![0.0f32; ssm_visit_elems];
            let mut d = vec![0.0f32; ssm_visit_elems];
            ssm_ref_bufs[lin]
                .copy_to_host_async(as_bytes_mut(&mut r), &stream)
                .unwrap();
            ssm_dev_bufs[lin]
                .copy_to_host_async(as_bytes_mut(&mut d), &stream)
                .unwrap();
            stream.sync().unwrap();
            assert_eq!(r, d, "SSM state mismatch lin={lin} keep={keep}");
        }
    }

    // 3. Bit-exact FP16-state GDN SSM dev_keep parity vs host keep_len (including ssm_base save!)
    let fp16_visit_bytes = num_v_heads * 128 * 128 * 2 + num_v_heads * 128 * (128 / 16) * 4;
    let init_fp16: Vec<u8> = (0..n_lin * fp16_visit_bytes)
        .map(|i| ((i * 29 + 7) & 0x3f) as u8)
        .collect();
    let mut fp16_ref_bufs = Vec::new();
    let mut fp16_dev_bufs = Vec::new();
    let mut fp16_ptrs_ref = Vec::new();
    let mut fp16_ptrs_dev = Vec::new();
    for lin in 0..n_lin {
        let mut br = DeviceBuf::alloc(fp16_visit_bytes).unwrap();
        let mut bd = DeviceBuf::alloc(fp16_visit_bytes).unwrap();
        let sl = &init_fp16[lin * fp16_visit_bytes..(lin + 1) * fp16_visit_bytes];
        br.copy_from_host_async(sl, &stream).unwrap();
        bd.copy_from_host_async(sl, &stream).unwrap();
        fp16_ptrs_ref.push(br.as_ptr() as u64);
        fp16_ptrs_dev.push(bd.as_ptr() as u64);
        fp16_ref_bufs.push(br);
        fp16_dev_bufs.push(bd);
    }
    let mut fp16_ptrs_ref_dev = DeviceBuf::alloc(n_lin * 8).unwrap();
    let mut fp16_ptrs_dev_dev = DeviceBuf::alloc(n_lin * 8).unwrap();
    fp16_ptrs_ref_dev
        .copy_from_host_async(as_bytes(&fp16_ptrs_ref), &stream)
        .unwrap();
    fp16_ptrs_dev_dev
        .copy_from_host_async(as_bytes(&fp16_ptrs_dev), &stream)
        .unwrap();
    let mut fp16_base_ref = DeviceBuf::alloc(n_lin * fp16_visit_bytes).unwrap();
    let mut fp16_base_dev = DeviceBuf::alloc(n_lin * fp16_visit_bytes).unwrap();
    keep_len_dev
        .copy_from_host_async(as_bytes(&[5i32]), &stream)
        .unwrap();
    check(unsafe {
        barbatos_qwen4_gdn_commit_all_fp16state_f32(
            fp16_ptrs_ref_dev.as_ptr() as *const u64,
            fp16_base_ref.as_mut_ptr() as *mut f32,
            log_dev.as_ptr() as *const f32,
            n_lin as i32,
            max_rows as i32,
            5,
            0,
            num_k_heads as i32,
            num_v_heads as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        barbatos_qwen4_gdn_commit_all_dev_keep_fp16state_f32(
            fp16_ptrs_dev_dev.as_ptr() as *const u64,
            fp16_base_dev.as_mut_ptr() as *mut f32,
            log_dev.as_ptr() as *const f32,
            keep_len_dev.as_ptr() as *const i32,
            n_lin as i32,
            max_rows as i32,
            num_k_heads as i32,
            num_v_heads as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let mut br_h = vec![0u8; n_lin * fp16_visit_bytes];
    let mut bd_h = vec![0u8; n_lin * fp16_visit_bytes];
    fp16_base_ref
        .copy_to_host_async(&mut br_h, &stream)
        .unwrap();
    fp16_base_dev
        .copy_to_host_async(&mut bd_h, &stream)
        .unwrap();
    stream.sync().unwrap();
    assert_eq!(br_h, bd_h, "fp16 ssm_base mismatch");
    for lin in 0..n_lin {
        let mut r = vec![0u8; fp16_visit_bytes];
        let mut d = vec![0u8; fp16_visit_bytes];
        fp16_ref_bufs[lin]
            .copy_to_host_async(&mut r, &stream)
            .unwrap();
        fp16_dev_bufs[lin]
            .copy_to_host_async(&mut d, &stream)
            .unwrap();
        stream.sync().unwrap();
        assert_eq!(r, d, "fp16 SSM mismatch lin={lin}");
    }

    // 4. GDN conv commit dev_keep parity with k_steps=4 and max_snaps=7 (non-full bucket stride!)
    //    plus CUDA Graph capture & replay covering both partial rollback (keep=2) and full accept (keep=4 no-op).
    let conv_elems = 512usize;
    let max_snaps = 7usize;
    let k_steps = 4usize;
    let mut snaps_h = vec![0.0f32; n_lin * max_snaps * conv_elems];
    for lin in 0..n_lin {
        for s in 0..max_snaps {
            for e in 0..conv_elems {
                snaps_h[(lin * max_snaps + s) * conv_elems + e] =
                    (lin * 10000 + s * 1000 + e) as f32;
            }
        }
    }
    let mut snaps_dev = DeviceBuf::alloc(snaps_h.len() * 4).unwrap();
    snaps_dev
        .copy_from_host_async(as_bytes(&snaps_h), &stream)
        .unwrap();
    let mut conv_bufs = Vec::new();
    let mut conv_ptrs = Vec::new();
    for _ in 0..n_lin {
        let b = DeviceBuf::alloc(conv_elems * 4).unwrap();
        conv_ptrs.push(b.as_ptr() as u64);
        conv_bufs.push(b);
    }
    let mut conv_ptrs_dev = DeviceBuf::alloc(n_lin * 8).unwrap();
    conv_ptrs_dev
        .copy_from_host_async(as_bytes(&conv_ptrs), &stream)
        .unwrap();
    stream.sync().unwrap();

    CudaGraphExec::begin_capture(&stream).unwrap();
    check(unsafe {
        barbatos_qwen4_gdn_conv_commit_all_dev_keep_f32(
            conv_ptrs_dev.as_ptr() as *const u64,
            snaps_dev.as_ptr() as *const f32,
            keep_len_dev.as_ptr() as *const i32,
            n_lin as i32,
            k_steps as i32,
            max_snaps as i32,
            conv_elems as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let conv_graph = CudaGraphExec::end_capture(&stream).unwrap();

    // Case A: keep_len = 2 (< k_steps=4) -> must restore snap_idx = 1 from stride max_snaps=7
    let sentinel = vec![-999.0f32; conv_elems];
    for b in &mut conv_bufs {
        b.copy_from_host_async(as_bytes(&sentinel), &stream)
            .unwrap();
    }
    keep_len_dev
        .copy_from_host_async(as_bytes(&[2i32]), &stream)
        .unwrap();
    conv_graph.launch(&stream).unwrap();
    for (lin, conv_buf) in conv_bufs.iter().enumerate().take(n_lin) {
        let mut got = vec![0.0f32; conv_elems];
        conv_buf
            .copy_to_host_async(as_bytes_mut(&mut got), &stream)
            .unwrap();
        stream.sync().unwrap();
        let exp = &snaps_h[(lin * max_snaps + 1) * conv_elems..(lin * max_snaps + 2) * conv_elems];
        assert_eq!(
            got.as_slice(),
            exp,
            "conv dev_keep rollback mismatch lin={lin}"
        );
    }

    // Case B: keep_len = 4 (== k_steps=4) -> must be a pure no-op (leaves sentinel intact!)
    for b in &mut conv_bufs {
        b.copy_from_host_async(as_bytes(&sentinel), &stream)
            .unwrap();
    }
    keep_len_dev
        .copy_from_host_async(as_bytes(&[4i32]), &stream)
        .unwrap();
    conv_graph.launch(&stream).unwrap();
    for (lin, conv_buf) in conv_bufs.iter().enumerate().take(n_lin) {
        let mut got = vec![0.0f32; conv_elems];
        conv_buf
            .copy_to_host_async(as_bytes_mut(&mut got), &stream)
            .unwrap();
        stream.sync().unwrap();
        assert_eq!(
            got, sentinel,
            "conv dev_keep full-accept must not overwrite lin={lin}"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn qwen4_batch_spec_k8_snaps_28_and_side_stream_graph_fork_join() {
    if device_count().unwrap_or(0) <= 0 {
        return;
    }
    let primary = CudaStream::new().expect("primary stream");
    let side = CudaStream::new().expect("side stream");
    let ev_fork = CudaEvent::new_notiming().expect("ev_fork");
    let ev_join = CudaEvent::new_notiming().expect("ev_join");

    // Verify B=4, K=8 (32 rows, 28 GDN conv snaps, PLE stride max_snaps=7) + side_stream fork/join inside ONE CUDA Graph!
    let batch = 4usize;
    let k_steps = 8usize;
    let max_snaps = 7usize;
    let total_rows = batch * k_steps; // 32
    let total_snaps = batch * (k_steps - 1); // 28
    let conv_dim = 256usize;
    let ple_c = 256usize;
    let conv_elems = conv_dim * 3;
    let ple_elems = ple_c * 9;

    let qkv_in_h: Vec<f32> = (0..total_rows * conv_dim)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
        .collect();
    let conv_w_h = vec![0.25f32; conv_dim * 4];
    let mut qkv_in_dev = DeviceBuf::alloc(qkv_in_h.len() * 4).unwrap();
    let mut conv_w_dev = DeviceBuf::alloc(conv_w_h.len() * 4).unwrap();
    let qkv_out_dev = DeviceBuf::alloc(total_rows * conv_dim * 4).unwrap();
    let gdn_snaps_dev = DeviceBuf::alloc(total_snaps * conv_elems * 4).unwrap();
    qkv_in_dev
        .copy_from_host_async(as_bytes(&qkv_in_h), &primary)
        .unwrap();
    conv_w_dev
        .copy_from_host_async(as_bytes(&conv_w_h), &primary)
        .unwrap();

    let mut gdn_conv_bufs = Vec::new();
    let mut gdn_ptrs = Vec::new();
    let mut ple_hist_bufs = Vec::new();
    let mut ple_ptrs = Vec::new();
    let zero_conv = vec![0.0f32; conv_elems];
    let zero_ple = vec![0.0f32; ple_elems];
    for _ in 0..batch {
        let mut gb = DeviceBuf::alloc(conv_elems * 4).unwrap();
        gb.copy_from_host_async(as_bytes(&zero_conv), &primary)
            .unwrap();
        gdn_ptrs.push(gb.as_ptr() as u64);
        gdn_conv_bufs.push(gb);
        let mut pb = DeviceBuf::alloc(ple_elems * 4).unwrap();
        pb.copy_from_host_async(as_bytes(&zero_ple), &primary)
            .unwrap();
        ple_ptrs.push(pb.as_ptr() as u64);
        ple_hist_bufs.push(pb);
    }
    let mut gdn_ptrs_dev = DeviceBuf::alloc(batch * 8).unwrap();
    let mut ple_ptrs_dev = DeviceBuf::alloc(batch * 8).unwrap();
    gdn_ptrs_dev
        .copy_from_host_async(as_bytes(&gdn_ptrs), &primary)
        .unwrap();
    ple_ptrs_dev
        .copy_from_host_async(as_bytes(&ple_ptrs), &primary)
        .unwrap();

    let h_inout_dev = DeviceBuf::alloc(total_rows * ple_c * 4).unwrap();
    let gated_raw_dev = DeviceBuf::alloc(total_rows * ple_c * 4).unwrap();
    let mut gated_norm_dev = DeviceBuf::alloc(total_rows * ple_c * 4).unwrap();
    let mut ple_w_dev = DeviceBuf::alloc(ple_c * 4 * 2).unwrap();
    let ple_snaps_dev = DeviceBuf::alloc(batch * max_snaps * ple_elems * 4).unwrap();
    let gated_norm_h: Vec<f32> = (0..total_rows * ple_c)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
        .collect();
    let ple_w_h = vec![0x3800u16; ple_c * 4]; // FP16 0.5
    gated_norm_dev
        .copy_from_host_async(as_bytes(&gated_norm_h), &primary)
        .unwrap();
    ple_w_dev
        .copy_from_host_async(as_bytes(&ple_w_h), &primary)
        .unwrap();

    // Per-lane keep_lens: [1, 4, 6, 8] -> lane 0..2 roll back to snap 0, 3, 5; lane 3 keeps full step 7!
    let keep_lens = [1i32, 4, 6, 8];
    let mut keep_lens_dev = DeviceBuf::alloc(batch * 4).unwrap();
    keep_lens_dev
        .copy_from_host_async(as_bytes(&keep_lens), &primary)
        .unwrap();
    primary.sync().unwrap();

    // Capture fork/join + B=4 K=8 GDN+PLE snap/commit into ONE CUDA Graph!
    CudaGraphExec::begin_capture(&primary).unwrap();
    check(unsafe {
        barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
            qkv_in_dev.as_ptr() as *const f32,
            conv_w_dev.as_ptr() as *const f32,
            gdn_ptrs_dev.as_ptr() as *const u64,
            gdn_snaps_dev.as_ptr() as *mut f32,
            qkv_out_dev.as_ptr() as *mut f32,
            batch as i32,
            k_steps as i32,
            conv_dim as i32,
            primary.raw(),
        )
    })
    .unwrap();
    // Fork disjoint PLE work onto `side`, run GDN commit on `primary`, then join `side` -> `primary`!
    ev_fork.record(&primary).unwrap();
    side.wait_event(&ev_fork).unwrap();
    check(unsafe {
        barbatos_qwen4_ple_dilated_conv_add_batch_snap_f32(
            h_inout_dev.as_ptr() as *mut f32,
            gated_raw_dev.as_ptr() as *const f32,
            gated_norm_dev.as_ptr() as *const f32,
            ple_w_dev.as_ptr() as *const u16,
            ple_ptrs_dev.as_ptr() as *const u64,
            ple_snaps_dev.as_ptr() as *mut f32,
            batch as i32,
            k_steps as i32,
            max_snaps as i32,
            ple_c as i32,
            side.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        barbatos_qwen4_ple_conv_commit_batch_f32(
            ple_ptrs_dev.as_ptr() as *const u64,
            ple_snaps_dev.as_ptr() as *const f32,
            keep_lens_dev.as_ptr() as *const i32,
            batch as i32,
            k_steps as i32,
            max_snaps as i32,
            ple_elems as i32,
            side.raw(),
        )
    })
    .unwrap();
    ev_join.record(&side).unwrap();
    check(unsafe {
        barbatos_qwen4_gdn_conv_commit_batch_all_f32(
            gdn_ptrs_dev.as_ptr() as *const u64,
            gdn_snaps_dev.as_ptr() as *const f32,
            keep_lens_dev.as_ptr() as *const i32,
            1,
            batch as i32,
            k_steps as i32,
            conv_elems as i32,
            primary.raw(),
        )
    })
    .unwrap();
    primary.wait_event(&ev_join).unwrap();
    let graph = CudaGraphExec::end_capture(&primary).unwrap();

    // Reset state, launch captured graph, verify exact per-lane post-keep_len history!
    for b in 0..batch {
        gdn_conv_bufs[b]
            .copy_from_host_async(as_bytes(&zero_conv), &primary)
            .unwrap();
        ple_hist_bufs[b]
            .copy_from_host_async(as_bytes(&zero_ple), &primary)
            .unwrap();
    }
    graph.launch(&primary).unwrap();
    for b in 0..batch {
        let kl = keep_lens[b] as usize;
        let mut g_got = vec![0.0f32; conv_elems];
        let mut p_got = vec![0.0f32; ple_elems];
        gdn_conv_bufs[b]
            .copy_to_host_async(as_bytes_mut(&mut g_got), &primary)
            .unwrap();
        ple_hist_bufs[b]
            .copy_to_host_async(as_bytes_mut(&mut p_got), &primary)
            .unwrap();
        primary.sync().unwrap();

        // Last channel history element (`s2` in GDN conv, `hbuf[8]` in PLE conv) must equal row `kl - 1`!
        let last_row = b * k_steps + (kl - 1);
        for c in 0..conv_dim {
            assert_eq!(
                g_got[c * 3 + 2],
                qkv_in_h[last_row * conv_dim + c],
                "GDN K=8 snap rollback mismatch lane={b} kl={kl} c={c}"
            );
        }
        for c in 0..ple_c {
            assert_eq!(
                p_got[c * 9 + 8],
                gated_norm_h[last_row * ple_c + c],
                "PLE K=8 snap rollback mismatch lane={b} kl={kl} c={c}"
            );
        }
    }
}
