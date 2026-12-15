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
use barbatos_cuda_sys::{check, device_count, CudaGraphExec, CudaStream, DeviceBuf};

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

    for &(batch, n_drafts) in &[(1usize, 7usize), (4, 3), (8, 2), (16, 1), (24, 1)] {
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
            let prev0 = if bi % 4 == 0 { eos_id } else { (bi * 997 + 13) as i32 % n_vocab };
            let prev1 = if bi % 5 == 2 { eos_id } else { (bi * 4099 + 77) as i32 % n_vocab };
            let anchor = if bi % 7 == 3 { eos_id } else { (bi * 12347 + 5) as i32 % n_vocab };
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

        meta_dev.copy_from_host_async(as_bytes(&meta), &stream).unwrap();
        if !df2_ids.is_empty() {
            df2_ids_dev.copy_from_host_async(as_bytes(&df2_ids), &stream).unwrap();
            df2_q_ids_dev.copy_from_host_async(as_bytes(&df2_q_ids), &stream).unwrap();
            df2_q_probs_dev.copy_from_host_async(as_bytes(&df2_q_probs), &stream).unwrap();
        }
        lkp_dev.copy_from_host_async(as_bytes(&lkp_drafts), &stream).unwrap();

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

        tok_ids_dev.copy_to_host_async(as_bytes_mut(&mut got_toks), &stream).unwrap();
        ple_ids_dev.copy_to_host_async(as_bytes_mut(&mut got_ple), &stream).unwrap();
        rej_dids_dev.copy_to_host_async(as_bytes_mut(&mut got_rdids), &stream).unwrap();
        rej_qids_dev.copy_to_host_async(as_bytes_mut(&mut got_rqids), &stream).unwrap();
        rej_qprobs_dev.copy_to_host_async(as_bytes_mut(&mut got_rqprobs), &stream).unwrap();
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
                    assert_eq!(&got_rqids[dst_q..dst_q + Q_TOPK], &df2_q_ids[src_q..src_q + Q_TOPK]);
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
                    got_toks[bi * k_steps + r] as u32, expected_block[r],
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
    meta_dev.copy_from_host_async(as_bytes(&meta), &stream).unwrap();
    df2_dev.copy_from_host_async(as_bytes(&df2_ids), &stream).unwrap();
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
    tok_dev.copy_to_host_async(as_bytes_mut(&mut got_toks), &stream).unwrap();
    stream.sync().unwrap();
    assert_eq!(got_toks, vec![42, 100, 200, 300, 99, 400, 500, 600]);
}
