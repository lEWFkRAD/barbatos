//! Combined spec/bridge domain suite for `barbatos-cuda-sys`, merging the
//! coverage of `spec_rejection.rs` and `qwen4_draft_verify_bridge.rs` into one
//! file on the shared `common` harness.
//!
//! Coverage:
//! - `barbatos_spec_reject_verify_f32`: greedy parity, small-vocab single-CTA and
//!   split-vocab 64-CTA paths, CUDA Graph replay, invalid-shape rejection.
//! - `barbatos_qdf2_select_sampled_batch`: greedy parity vs `barbatos_qdf2_select_batch`,
//!   sampled-mode support/probability invariants, CUDA Graph replay, batch=0/null rejection.
//! - `barbatos_qdf2_select_batch`: eager vs CUDA Graph replay parity + graceful no-ops.
//! - `barbatos_qwen4_bridge_draft_to_verify`: bit-exact 16-head PLE n-gram row IDs
//!   (incl. `eos_id` segment resets and signed 64-bit `rem_euclid`), mixed GPU DFlash2 +
//!   CPU prompt-lookup batches B=1..=24, out-of-range draft clamping, top-16
//!   rejection-distribution forwarding + one-hot fallback, CUDA Graph capture/replay,
//!   invalid-arg rejection.
//! - `barbatos_qwen4_spec_accept_batch_i32`: compact keep-len parity + graph replay.

#![cfg(not(target_os = "macos"))]

mod common;

use barbatos_cuda_sys::ffi::{
    barbatos_qdf2_select_batch, barbatos_qdf2_select_sampled_batch,
    barbatos_qwen4_bridge_draft_to_verify, barbatos_qwen4_spec_accept_batch_i32,
    barbatos_spec_reject_verify_f32, BarbatosQwen4DraftBridgeMeta, BarbatosQwen4PleHashConst,
};
use barbatos_cuda_sys::{check, BarbatosTopKpParams, CudaGraphExec, CudaStream, DeviceBuf};
use common::*;

const QDF2_BATCH: i32 = 2;
const QDF2_N_DRAFTS: i32 = 4;
const Q_TOPK: usize = 16;

/// Generic host byte view (common only ships typed variants).
fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn topkp(inv_temp: f32, min_p: f32, top_p: f32, top_k: i32, seed: u64) -> BarbatosTopKpParams {
    BarbatosTopKpParams { inv_temp, min_p, top_p, top_k, seed, per_row: 1, pad: 0 }
}

fn upload_topk_params(params: &[BarbatosTopKpParams], stream: &CudaStream) -> DeviceBuf {
    upload_bytes(as_bytes(params), stream)
}

fn bridge_meta(anchor: i32, prev0: i32, prev1: i32, eos_id: i32, gpu_lane_idx: i32) -> BarbatosQwen4DraftBridgeMeta {
    BarbatosQwen4DraftBridgeMeta { anchor, prev0, prev1, eos_id, gpu_lane_idx, pad: 0 }
}

fn spec_reject_launch(
    logits: &DeviceBuf, draft_ids: &DeviceBuf, q_ids: &DeviceBuf, q_probs: &DeviceBuf,
    valid: &DeviceBuf, params: &DeviceBuf, batch: i32, k_steps: i32, vocab: i32,
    out_toks: &mut DeviceBuf, out_keep: &mut DeviceBuf, stream: &CudaStream,
) {
    check(unsafe {
        barbatos_spec_reject_verify_f32(
            logits.as_ptr() as *const f32, draft_ids.as_ptr() as *const i32,
            q_ids.as_ptr() as *const i32, q_probs.as_ptr() as *const f32,
            valid.as_ptr() as *const i32, params.as_ptr(), batch, k_steps, vocab,
            out_toks.as_mut_ptr() as *mut i32, out_keep.as_mut_ptr() as *mut i32,
            stream.raw())
    })
    .unwrap();
}

/// Deterministic DFlash2 select inputs shared by the greedy-parity and
/// graph-replay tests (BATCH=2, N_DRAFTS=4, TOPK=16, RANK=256, VOCAB=128).
struct Qdf2Inputs {
    meta: DeviceBuf, cand: DeviceBuf, tail: DeviceBuf,
    g: DeviceBuf, pred: DeviceBuf, succ: DeviceBuf,
}

fn qdf2_inputs(stream: &CudaStream) -> Qdf2Inputs {
    const RANK: usize = 256;
    const VOCAB: usize = 128;
    let meta_h: Vec<i32> = vec![3, 10, 0, 7, 20, 0];
    let mut cand_h = vec![0i32; QDF2_BATCH as usize * QDF2_N_DRAFTS as usize * 2 * Q_TOPK];
    for r in 0..(QDF2_BATCH * QDF2_N_DRAFTS) as usize {
        for w in 0..Q_TOPK {
            cand_h[r * 2 * Q_TOPK + w] = ((r * 7 + w) % VOCAB) as i32;
            let logit = 4.0f32 - (w as f32) * 0.25 + ((r % 3) as f32) * 0.1;
            cand_h[r * 2 * Q_TOPK + Q_TOPK + w] = logit.to_bits() as i32;
        }
    }
    let tail_h = vec![0.0f32; QDF2_BATCH as usize * QDF2_N_DRAFTS as usize * 2];
    let g_h: Vec<f32> = (0..QDF2_BATCH as usize * QDF2_N_DRAFTS as usize * RANK)
        .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.01)
        .collect();
    let pred_h: Vec<u16> = (0..VOCAB * RANK)
        .map(|i| f32_to_bf16_bits((((i * 7 + 1) % 37) as f32 - 18.0) * 0.01))
        .collect();
    let succ_h: Vec<u16> = (0..VOCAB * RANK)
        .map(|i| f32_to_bf16_bits((((i * 11 + 3) % 43) as f32 - 21.0) * 0.01))
        .collect();
    Qdf2Inputs {
        meta: upload_bytes(i32_as_bytes(&meta_h), stream),
        cand: upload_bytes(i32_as_bytes(&cand_h), stream),
        tail: upload_f32(&tail_h, stream),
        g: upload_f32(&g_h, stream),
        pred: upload_bytes(u16_as_bytes(&pred_h), stream),
        succ: upload_bytes(u16_as_bytes(&succ_h), stream),
    }
}

fn qdf2_select_launch(inp: &Qdf2Inputs, ids: &mut DeviceBuf, conf: &mut DeviceBuf, stream: &CudaStream) {
    check(unsafe {
        barbatos_qdf2_select_batch(
            inp.meta.as_ptr() as *const i32, inp.cand.as_ptr() as *const i32,
            inp.tail.as_ptr() as *const f32, inp.g.as_ptr() as *const f32,
            inp.pred.as_ptr() as *const u16, inp.succ.as_ptr() as *const u16,
            QDF2_BATCH, QDF2_N_DRAFTS, 0.0,
            ids.as_mut_ptr() as *mut i32, conf.as_mut_ptr() as *mut f32, stream.raw())
    })
    .unwrap();
}

fn qdf2_select_sampled_launch(
    inp: &Qdf2Inputs, params: &DeviceBuf, ids: &mut DeviceBuf, conf: &mut DeviceBuf,
    qids: &mut DeviceBuf, qprobs: &mut DeviceBuf, stream: &CudaStream,
) {
    check(unsafe {
        barbatos_qdf2_select_sampled_batch(
            inp.meta.as_ptr() as *const i32, inp.cand.as_ptr() as *const i32,
            inp.tail.as_ptr() as *const f32, inp.g.as_ptr() as *const f32,
            inp.pred.as_ptr() as *const u16, inp.succ.as_ptr() as *const u16,
            params.as_ptr(), QDF2_BATCH, QDF2_N_DRAFTS, 0.0,
            ids.as_mut_ptr() as *mut i32, conf.as_mut_ptr() as *mut f32,
            qids.as_mut_ptr() as *mut i32, qprobs.as_mut_ptr() as *mut f32, stream.raw())
    })
    .unwrap();
}

#[test]
fn spec_reject_verify_parity_split_vocab_and_graph_replay() {
    let stream = gpu_stream_or_skip!();
    // Exercise BOTH the small-vocab single-CTA path (V=64) and the split-vocab
    // 64-CTA path (V=16384).
    for &vocab in &[64usize, 16_384usize] {
        const BATCH: usize = 2;
        const K_STEPS: usize = 4; // 3 drafts + 1 anchor
        const N_DRAFTS: usize = 3;

        let mut logits = vec![-10.0f32; BATCH * K_STEPS * vocab];
        // Lane 0 (greedy): argmax sequence [5, 6, 7, 8].
        for r in 0..K_STEPS { logits[r * vocab + (5 + r)] = 10.0; }
        // Lane 1 (temp=0.7, top_k=20, top_p=0.95): sharp peaks on [10, 11, 12, 13].
        for r in 0..K_STEPS {
            let base = (K_STEPS + r) * vocab;
            logits[base + (10 + r)] = 8.0;
            logits[base + (20 + r)] = 7.5;
            logits[base + (30 + r)] = 6.8;
        }

        // Lane 0 proposes [5, 6, 99] with valid_drafts=2 -> accepts 5, 6 and emits
        // bonus 7! Lane 1 proposes [10, 11, 12] with exact-ish q_dist -> high acceptance.
        let draft_ids: Vec<i32> = vec![5, 6, 99, 10, 11, 12];
        let valid_drafts: Vec<i32> = vec![2, 3];
        let mut q_ids = vec![-1i32; BATCH * N_DRAFTS * Q_TOPK];
        let mut q_probs = vec![0.0f32; BATCH * N_DRAFTS * Q_TOPK];
        for i in 0..BATCH * N_DRAFTS {
            q_ids[i * Q_TOPK] = draft_ids[i];
            q_probs[i * Q_TOPK] = 1.0;
        }
        let mut params: Vec<BarbatosTopKpParams> = (0..K_STEPS).map(|_| topkp(0.0, 0.0, 1.0, 0, 77)).collect();
        params.extend((0..K_STEPS).map(|r| topkp(1.0 / 0.7, 0.0, 0.95, 20, 0xabcd_0000 + r as u64)));

        let d_logits = upload_f32(&logits, &stream);
        let d_dids = upload_bytes(i32_as_bytes(&draft_ids), &stream);
        let d_qids = upload_bytes(i32_as_bytes(&q_ids), &stream);
        let d_qprobs = upload_f32(&q_probs, &stream);
        let d_valid = upload_bytes(i32_as_bytes(&valid_drafts), &stream);
        let d_params = upload_topk_params(&params, &stream);
        let mut d_out_toks = DeviceBuf::alloc(BATCH * K_STEPS * 4).unwrap();
        let mut d_keep = DeviceBuf::alloc(BATCH * 4).unwrap();

        spec_reject_launch(&d_logits, &d_dids, &d_qids, &d_qprobs, &d_valid, &d_params,
            BATCH as i32, K_STEPS as i32, vocab as i32, &mut d_out_toks, &mut d_keep, &stream);

        let toks_eager = read_i32(&d_out_toks, BATCH * K_STEPS, &stream);
        let keep_eager = read_i32(&d_keep, BATCH, &stream);
        // Lane 0 (greedy, valid_drafts=2): commits 3 (anchor + 5 + 6), emits
        // [5, 6, 7] (bonus 7!).
        assert_eq!(keep_eager[0], 3, "vocab={vocab} greedy valid_drafts=2 keep_len");
        assert_eq!(&toks_eager[0..3], &[5, 6, 7]);
        assert!((1..=K_STEPS as i32).contains(&keep_eager[1]));

        // Capture & replay inside CUDA Graph -> must be bit-identical to eager.
        CudaGraphExec::begin_capture(&stream).unwrap();
        spec_reject_launch(&d_logits, &d_dids, &d_qids, &d_qprobs, &d_valid, &d_params,
            BATCH as i32, K_STEPS as i32, vocab as i32, &mut d_out_toks, &mut d_keep, &stream);
        let graph = CudaGraphExec::end_capture(&stream).unwrap();
        graph.launch(&stream).unwrap();
        let toks_graph = read_i32(&d_out_toks, BATCH * K_STEPS, &stream);
        let keep_graph = read_i32(&d_keep, BATCH, &stream);
        assert_eq!(keep_graph, keep_eager);
        for bi in 0..BATCH {
            let kl = keep_eager[bi] as usize;
            let base = bi * K_STEPS;
            assert_eq!(&toks_graph[base..base + kl], &toks_eager[base..base + kl],
                    "CUDA Graph replay mismatch on vocab={vocab} lane={bi}");
        }
    }
}

#[test]
fn spec_reject_and_qdf2_sampled_invalid_shape_errors() {
    let stream = gpu_stream_or_skip!();
    // Invalid batch / n_drafts / null pointers for barbatos_qdf2_select_sampled_batch.
    let rc1 = unsafe {
        barbatos_qdf2_select_sampled_batch(
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            std::ptr::null(), std::ptr::null(), std::ptr::null(), 0, 7, 0.0,
            std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
            stream.raw())
    };
    assert_ne!(rc1, 0, "expected error on batch=0 / null ptrs");

    // Invalid batch / k_steps / null pointers for barbatos_spec_reject_verify_f32.
    let rc2 = unsafe {
        barbatos_spec_reject_verify_f32(
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            std::ptr::null(), std::ptr::null(), 1, 1, 128, // k_steps < 2 is invalid
            std::ptr::null_mut(), std::ptr::null_mut(), stream.raw())
    };
    assert_ne!(rc2, 0, "expected error on k_steps=1 / null ptrs");

    // total_rows = 9 * 8 = 72 > kSplitMaxRows (64) must be rejected.
    let dummy = DeviceBuf::alloc(64).unwrap();
    let rc3 = unsafe {
        barbatos_spec_reject_verify_f32(
            dummy.as_ptr() as *const f32, dummy.as_ptr() as *const i32,
            dummy.as_ptr() as *const i32, dummy.as_ptr() as *const f32,
            std::ptr::null(), dummy.as_ptr(), 9, 8, 128,
            dummy.as_ptr() as *mut i32, dummy.as_ptr() as *mut i32, stream.raw())
    };
    assert_ne!(rc3, 0, "expected error on total_rows=72 > kSplitMaxRows(64)");
}

#[test]
fn qdf2_select_sampled_greedy_parity_and_graph_replay() {
    let stream = gpu_stream_or_skip!();
    let inp = qdf2_inputs(&stream);
    let n_rows = (QDF2_BATCH * QDF2_N_DRAFTS) as usize;
    let mut d_ids_ref = DeviceBuf::alloc(n_rows * 4).unwrap();
    let mut d_conf_ref = DeviceBuf::alloc(n_rows * 4).unwrap();
    let mut d_ids = DeviceBuf::alloc(n_rows * 4).unwrap();
    let mut d_conf = DeviceBuf::alloc(n_rows * 4).unwrap();
    let mut d_qids = DeviceBuf::alloc(n_rows * Q_TOPK * 4).unwrap();
    let mut d_qprobs = DeviceBuf::alloc(n_rows * Q_TOPK * 4).unwrap();

    // 1. Greedy parity: inv_temp == 0.0 must match barbatos_qdf2_select_batch
    // bit-identically.
    let greedy_params = [topkp(0.0, 0.0, 1.0, 0, 1); QDF2_BATCH as usize];
    let d_params = upload_topk_params(&greedy_params, &stream);
    qdf2_select_launch(&inp, &mut d_ids_ref, &mut d_conf_ref, &stream);
    qdf2_select_sampled_launch(&inp, &d_params, &mut d_ids, &mut d_conf, &mut d_qids, &mut d_qprobs, &stream);
    assert_eq!(read_i32(&d_ids, n_rows, &stream), read_i32(&d_ids_ref, n_rows, &stream));
    assert_eq!(read_f32(&d_conf, n_rows, &stream), read_f32(&d_conf_ref, n_rows, &stream));

    // 2. Sampled mode (temp=0.7, top_k=20, top_p=0.95) + CUDA Graph capture & replay parity.
    let sampled_params = [
        topkp(1.0 / 0.7, 0.0, 0.95, 20, 0x1234_5678_9abc_def0),
        topkp(1.0 / 0.7, 0.05, 0.90, 8, 0xfedc_ba98_7654_3210),
    ];
    let d_params = upload_topk_params(&sampled_params, &stream);
    qdf2_select_sampled_launch(&inp, &d_params, &mut d_ids_ref, &mut d_conf_ref, &mut d_qids, &mut d_qprobs, &stream);
    let eager_ids = read_i32(&d_ids_ref, n_rows, &stream);
    let eager_qids = read_i32(&d_qids, n_rows * Q_TOPK, &stream);
    let eager_qprobs = read_f32(&d_qprobs, n_rows * Q_TOPK, &stream);
    for r in 0..n_rows {
        let sum: f32 = eager_qprobs[r * Q_TOPK..(r + 1) * Q_TOPK].iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "row {r} q_probs sum={sum} != 1.0");
        assert!(eager_qids[r * Q_TOPK..(r + 1) * Q_TOPK].contains(&eager_ids[r]),
            "sampled id {} not in q_ids support", eager_ids[r]);
    }

    // CUDA Graph capture + replay parity.
    CudaGraphExec::begin_capture(&stream).unwrap();
    qdf2_select_sampled_launch(&inp, &d_params, &mut d_ids, &mut d_conf, &mut d_qids, &mut d_qprobs, &stream);
    let graph = CudaGraphExec::end_capture(&stream).unwrap();
    graph.launch(&stream).unwrap();
    assert_eq!(read_i32(&d_ids, n_rows, &stream), eager_ids);
    assert_eq!(read_i32(&d_qids, n_rows * Q_TOPK, &stream), eager_qids);
    assert_eq!(read_f32(&d_qprobs, n_rows * Q_TOPK, &stream), eager_qprobs);
}

#[test]
fn qdf2_select_batch_parity_and_invalid() {
    let stream = gpu_stream_or_skip!();
    let inp = qdf2_inputs(&stream);
    let n_rows = (QDF2_BATCH * QDF2_N_DRAFTS) as usize;
    let mut d_ids_a = DeviceBuf::alloc(n_rows * 4).unwrap();
    let mut d_conf_a = DeviceBuf::alloc(n_rows * 4).unwrap();
    let mut d_ids_b = DeviceBuf::alloc(n_rows * 4).unwrap();
    let mut d_conf_b = DeviceBuf::alloc(n_rows * 4).unwrap();
    qdf2_select_launch(&inp, &mut d_ids_a, &mut d_conf_a, &stream);
    CudaGraphExec::begin_capture(&stream).unwrap();
    qdf2_select_launch(&inp, &mut d_ids_b, &mut d_conf_b, &stream);
    let graph = CudaGraphExec::end_capture(&stream).unwrap();
    graph.launch(&stream).unwrap();
    assert_eq!(read_i32(&d_ids_a, n_rows, &stream), read_i32(&d_ids_b, n_rows, &stream));
    assert_eq!(read_f32(&d_conf_a, n_rows, &stream), read_f32(&d_conf_b, n_rows, &stream));

    // batch<=0 / n_drafts<=0 is a graceful no-op (rc 0, no launch, no deref).
    let noop = |batch: i32, n_drafts: i32| unsafe {
        barbatos_qdf2_select_batch(
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            std::ptr::null(), std::ptr::null(), batch, n_drafts, 0.0,
            std::ptr::null_mut(), std::ptr::null_mut(), stream.raw())
    };
    assert_eq!(noop(0, QDF2_N_DRAFTS), 0, "batch=0 must be a graceful no-op");
    assert_eq!(noop(QDF2_BATCH, 0), 0, "n_drafts=0 must be a graceful no-op");
}

/// CPU reference for the 16-head PLE n-gram row IDs: segment starts reset at
/// every `eos_id`, heads 0..8 hash `h2`, heads 8..16 hash `h3`, all
/// mapped through signed 64-bit `rem_euclid` + offsets.
fn cpu_compute_ple_row_ids(
    tokens: &[u32], prev_ctx: [u32; 2], eos_id: u32, pc: &BarbatosQwen4PleHashConst,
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
        if hist[i] == eos_id { last_eos = i as isize; }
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

/// Sampled PLE hash constants: huge/negative multipliers exercise full
/// signed 64-bit wrapping & rem_euclid.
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
    BarbatosQwen4PleHashConst {
        multipliers: [-7046029254386353131i64, 6364136223846793005i64, -3812423987815349877i64],
        vocab_sizes,
        offsets,
    }
}

#[test]
fn qwen4_bridge_draft_to_verify_parity_clamping_and_rejection() {
    let stream = gpu_stream_or_skip!();
    let pc = sample_ple_const();
    let n_vocab = 248_320i32;

    for &(batch, n_drafts) in &[(1usize, 7usize), (4, 3), (8, 2), (16, 1), (24, 1)] {
        let k_steps = 1 + n_drafts;
        let total_rows = batch * k_steps;
        let total_drafts = batch * n_drafts;

        // Mix GPU lanes (even) and CPU prompt-lookup lanes (every 3rd when batch >= 3).
        let mut meta = Vec::with_capacity(batch);
        let mut lkp_drafts = vec![0i32; total_drafts];
        let mut gpu_count = 0usize;
        for bi in 0..batch {
            let is_lkp = batch >= 3 && (bi % 3 == 1);
            let gpu_lane_idx = if is_lkp { -1 } else { let idx = gpu_count as i32; gpu_count += 1; idx };
            let eos_id = 151_645i32;
            // Deliberately inject EOS into prev0/prev1/anchor on several lanes.
            let prev0 = if bi % 4 == 0 { eos_id } else { (bi * 997 + 13) as i32 % n_vocab };
            let prev1 = if bi % 5 == 2 { eos_id } else { (bi * 4099 + 77) as i32 % n_vocab };
            let anchor = if bi % 7 == 3 { eos_id } else { (bi * 12347 + 5) as i32 % n_vocab };
            meta.push(bridge_meta(anchor, prev0, prev1, eos_id, gpu_lane_idx));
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
                // Test negative, in-range, EOS, and overflow clamping.
                df2_ids[idx] = match (gi + d) % 6 {
                    0 => -5, 1 => n_vocab + 42, 2 => 151_645,
                    _ => ((gi * 7919 + d * 104729 + 99) as i32) % n_vocab,
                };
                for k in 0..Q_TOPK {
                    df2_q_ids[idx * Q_TOPK + k] = ((idx * 19 + k * 7) as i32) % n_vocab;
                    df2_q_probs[idx * Q_TOPK + k] = 1.0 / (Q_TOPK as f32);
                }
            }
        }

        let meta_dev = upload_bytes(as_bytes(&meta), &stream);
        let df2_ids_dev = upload_bytes(i32_as_bytes(&df2_ids), &stream);
        let lkp_dev = upload_bytes(i32_as_bytes(&lkp_drafts), &stream);
        let df2_q_ids_dev = upload_bytes(i32_as_bytes(&df2_q_ids), &stream);
        let df2_q_probs_dev = upload_f32(&df2_q_probs, &stream);
        let mut tok_ids_dev = DeviceBuf::alloc(total_rows * 4).unwrap();
        let mut ple_ids_dev = DeviceBuf::alloc(total_rows * 16 * 8).unwrap();
        let mut rej_dids_dev = DeviceBuf::alloc(total_drafts * 4).unwrap();
        let mut rej_qids_dev = DeviceBuf::alloc(total_drafts * Q_TOPK * 4).unwrap();
        let mut rej_qprobs_dev = DeviceBuf::alloc(total_drafts * Q_TOPK * 4).unwrap();

        check(unsafe {
            barbatos_qwen4_bridge_draft_to_verify(
                meta_dev.as_ptr() as *const BarbatosQwen4DraftBridgeMeta,
                df2_ids_dev.as_ptr() as *const i32, lkp_dev.as_ptr() as *const i32,
                df2_q_ids_dev.as_ptr() as *const i32, df2_q_probs_dev.as_ptr() as *const f32,
                tok_ids_dev.as_mut_ptr() as *mut i32, ple_ids_dev.as_mut_ptr() as *mut u64,
                rej_dids_dev.as_mut_ptr() as *mut i32, rej_qids_dev.as_mut_ptr() as *mut i32,
                rej_qprobs_dev.as_mut_ptr() as *mut f32, &pc, batch as i32, n_drafts as i32,
                n_vocab, 1, stream.raw())
        })
        .expect("bridge launch");

        let got_toks = bytes_as_i32(&read_bytes(&tok_ids_dev, total_rows * 4, &stream));
        let got_ple = bytes_as_u64(&read_bytes(&ple_ids_dev, total_rows * 16 * 8, &stream));
        let got_rdids = bytes_as_i32(&read_bytes(&rej_dids_dev, total_drafts * 4, &stream));
        let got_rqids = bytes_as_i32(&read_bytes(&rej_qids_dev, total_drafts * Q_TOPK * 4, &stream));
        let got_rqprobs = bytes_as_f32(&read_bytes(&rej_qprobs_dev, total_drafts * Q_TOPK * 4, &stream));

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
                    assert_eq!(&got_rqprobs[dst_q..dst_q + Q_TOPK], &df2_q_probs[src_q..src_q + Q_TOPK]);
                } else {
                    // Prompt-lookup lanes fall back to a one-hot top-16 distribution.
                    assert_eq!(got_rqids[dst_q], clamped);
                    assert_eq!(got_rqprobs[dst_q], 1.0f32);
                    for k in 1..Q_TOPK {
                        assert_eq!(got_rqids[dst_q + k], -1);
                        assert_eq!(got_rqprobs[dst_q + k], 0.0f32);
                    }
                }
            }
            for r in 0..k_steps {
                assert_eq!(got_toks[bi * k_steps + r] as u32, expected_block[r],
                    "tok mismatch B={batch} bi={bi} r={r}");
            }
            let expected_ple = cpu_compute_ple_row_ids(&expected_block,
                    [m.prev0 as u32, m.prev1 as u32], m.eos_id as u32, &pc);
            assert_eq!(&got_ple[bi * k_steps * 16..(bi + 1) * k_steps * 16], expected_ple.as_slice(),
                "PLE row_id bit-exact mismatch B={batch} n_drafts={n_drafts} bi={bi}");
        }
    }
}

#[test]
fn qwen4_bridge_draft_to_verify_cuda_graph_and_invalid_args() {
    let stream = gpu_stream_or_skip!();
    let pc = sample_ple_const();

    // Invalid args (batch=0 + null ptrs) must return non-zero error.
    assert_ne!(
        unsafe {
            barbatos_qwen4_bridge_draft_to_verify(
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                &pc, 0, 3, 248_320, 0, stream.raw())
        },
        0
    );

    // CUDA Graph capture + replay.
    let meta = [bridge_meta(42, 10, 20, 151_645, 0), bridge_meta(99, 151_645, 30, 151_645, 1)];
    let df2_ids = [100i32, 200, 300, 400, 500, 600];
    let meta_dev = upload_bytes(as_bytes(&meta), &stream);
    let df2_dev = upload_bytes(i32_as_bytes(&df2_ids), &stream);
    let mut tok_dev = DeviceBuf::alloc(2 * 4 * 4).unwrap();
    let mut ple_dev = DeviceBuf::alloc(2 * 4 * 16 * 8).unwrap();

    CudaGraphExec::begin_capture(&stream).unwrap();
    check(unsafe {
        barbatos_qwen4_bridge_draft_to_verify(
            meta_dev.as_ptr() as *const BarbatosQwen4DraftBridgeMeta,
            df2_dev.as_ptr() as *const i32, std::ptr::null(), std::ptr::null(), std::ptr::null(),
            tok_dev.as_mut_ptr() as *mut i32, ple_dev.as_mut_ptr() as *mut u64,
            std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
            &pc, 2, 3, 248_320, 0, stream.raw())
    })
    .unwrap();
    let graph = CudaGraphExec::end_capture(&stream).unwrap();
    graph.launch(&stream).unwrap();
    assert_eq!(read_i32(&tok_dev, 8, &stream), vec![42, 100, 200, 300, 99, 400, 500, 600]);
}

#[test]
fn qwen4_spec_accept_batch_i32_parity_and_graph_replay() {
    let stream = gpu_stream_or_skip!();
    let b_len = 4usize;
    let k_steps = 3usize;
    // Lane 0: drafts 20,30 match argmax -> keep=3; lane 1: 99 != 40 -> keep=1;
    // lane 2: 50==50, 77!=60 -> keep=2; lane 3: 11,12 match -> keep=3.
    let toks: Vec<i32> = vec![10, 20, 30, 10, 99, 88, 10, 50, 77, 10, 11, 12];
    let argmax: Vec<i32> = vec![20, 30, 31, 40, 41, 42, 50, 60, 61, 11, 12, 13];
    let mut d_toks = upload_bytes(i32_as_bytes(&toks), &stream);
    let mut d_argmax = upload_bytes(i32_as_bytes(&argmax), &stream);
    let mut d_keep = DeviceBuf::alloc(b_len * 4).unwrap();
    let accept = |keep: &mut DeviceBuf, batch: i32| {
        check(unsafe {
            barbatos_qwen4_spec_accept_batch_i32(
                d_toks.as_ptr() as *const i32, d_argmax.as_ptr() as *const i32,
                keep.as_mut_ptr() as *mut i32, batch, k_steps as i32, stream.raw())
        })
        .unwrap();
    };
    accept(&mut d_keep, b_len as i32);
    assert_eq!(read_i32(&d_keep, b_len, &stream), vec![3, 1, 2, 3]);

    // Capture into a CUDA Graph, then replay with different staged inputs.
    let toks_b: Vec<i32> = vec![1, 2, 3, 1, 20, 30, 1, 7, 8, 1, 40, 50];
    let argmax_b: Vec<i32> = vec![9, 9, 9, 20, 30, 31, 6, 6, 6, 40, 51, 52];
    CudaGraphExec::begin_capture(&stream).unwrap();
    accept(&mut d_keep, b_len as i32);
    let graph = CudaGraphExec::end_capture(&stream).unwrap();
    d_toks.copy_from_host_async(i32_as_bytes(&toks_b), &stream).unwrap();
    d_argmax.copy_from_host_async(i32_as_bytes(&argmax_b), &stream).unwrap();
    graph.launch(&stream).unwrap();
    assert_eq!(read_i32(&d_keep, b_len, &stream), vec![1, 3, 1, 2]);

    // batch > 32 is rejected.
    assert_ne!(unsafe {
        barbatos_qwen4_spec_accept_batch_i32(
            d_toks.as_ptr() as *const i32, d_argmax.as_ptr() as *const i32,
            d_keep.as_mut_ptr() as *mut i32, 33, k_steps as i32, stream.raw())
    }, 0);
}