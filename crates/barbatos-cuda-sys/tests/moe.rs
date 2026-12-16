//! MoE domain parity suite for `barbatos-cuda-sys`.
//!
//! Covers the router top-k kernels (`barbatos_moe_route_softmax`,
//! `barbatos_moe_route_softmax_zero_1row`, `barbatos_moe_route_sigmoid`) and
//! the expert forward overlay (`barbatos_moe_forward_overlay`,
//! `barbatos_moe_forward_nvfp4_1row_prezeroed`, `barbatos_set_moe_m_tile`)
//! against CPU references and the null-scratch reference path:
//!   - general shapes (512x256 / 2048x512) at grouped rows=8 and prefill
//!     rows=128, skewed routing, softcaps, CUDA graph replay, tail canaries;
//!   - large-batch MMA rows=576 (NVFP4 + Q8_0) and fused-prep grouped rows=45;
//!   - lean small-batch NVFP4 grouped rows=2..31 (absorbed from
//!     verify_lowbatch_kernels.rs track1) with invalid-shape rejection;
//!   - the 1-row pre-zeroed decode flow (route_softmax_zero_1row ->
//!     forward_nvfp4_1row_prezeroed) vs the overlay rows=1 reference.
//!
//! Absorbs verify_batch64_cuda.rs section 6 (make_nvfp4_experts usage) via
//! common::make_nvfp4_experts; blackwell_pass_parity.rs has no MoE-specific
//! coverage. Pure microbenchmarks (cuda_moe_nvfp4_microbench, cold_c12_bench,
//! cold_c18_bench) and duplicated bench loops were dropped.

mod common;

use barbatos_cuda_sys::*;
use common::*;
use std::ffi::c_void;

// ---------------------------------------------------------------------------
// Private helpers (common/mod.rs has no MoE Q8_0 blob builder or router CPU
// references; kept local per the lane rules).
// ---------------------------------------------------------------------------

/// Checked thin wrapper around `ffi::barbatos_moe_forward_overlay` so the
/// parity cases below stay readable.
fn overlay_call(
    stream: &CudaStream,
    x: *const f32,
    ids: *const i32,
    ws: *const f32,
    ptrs: *const u64,
    gu: *mut f32,
    out: *mut f32,
    aux: *mut c_void,
    rows: i32,
    n_embd: i32,
    n_ff: i32,
    k: i32,
    quant_type: i32,
    gate_softcap: f32,
    up_softcap: f32,
) {
    check(unsafe {
        ffi::barbatos_moe_forward_overlay(
            x, ids, ws, ptrs, gu, out, aux, rows, n_embd, n_ff, k, quant_type,
            gate_softcap, up_softcap, stream.raw(),
        )
    })
    .unwrap();
}

/// One Q8_0 expert blob for an (n_embd, n_ff) expert: `2 * n_ff` gate/up
/// rows of `n_embd` plus `n_embd` down rows of `n_ff`, each row stored as
/// AoS 34-byte blocks (FP16 d + 32 x i8) — the layout
/// `warp_dot_q8_0_dp4a` expects.
fn q8_moe_blob(n_embd: usize, n_ff: usize, st: &mut u64) -> Vec<u8> {
    let scales: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2A00];
    let mut h = Vec::new();
    for row in 0..(2 * n_ff + n_embd) {
        let in_dim = if row < 2 * n_ff { n_embd } else { n_ff };
        for b in 0..(in_dim / 32) {
            h.extend_from_slice(&scales[(row + b) & 3].to_le_bytes());
            for _ in 0..32 {
                h.push((((lcg_next(st) >> 24) as i8) / 3) as u8);
            }
        }
    }
    h
}

/// Upload `n_unique` Q8_0 expert blobs and map `n_exp` experts round-robin
/// onto them (mirrors common::make_nvfp4_experts for quant_type = 8).
fn make_q8_experts(
    n_embd: usize, n_ff: usize, n_unique: usize, n_exp: usize,
    st: &mut u64, stream: &CudaStream,
) -> (Vec<DeviceBuf>, DeviceBuf) {
    let mut bufs = Vec::with_capacity(n_unique);
    for u in 0..n_unique {
        let mut blob_st = st.wrapping_mul(6364136223846793005).wrapping_add(u as u64 + 1);
        bufs.push(upload_bytes(&q8_moe_blob(n_embd, n_ff, &mut blob_st), stream));
    }
    let ptrs_h: Vec<u64> = (0..n_exp).map(|e| bufs[e % n_unique].as_ptr() as u64).collect();
    let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
    ptrs_d.copy_from_host_async(u64_as_bytes(&ptrs_h), stream).unwrap();
    stream.sync().unwrap();
    (bufs, ptrs_d)
}

/// Deterministic top-k routing. With `skewed`, experts 0/1/2 are forced
/// hot onto the first rows so per-expert counts span cnt=1..8 (multi-group
/// splits); otherwise experts are uniform-random. Weights are the usual
/// 0.08 + 0.015*j ramp.
fn skewed_routing(
    rows: usize, n_exp: usize, k: usize, skewed: bool, st: &mut u64,
) -> (Vec<i32>, Vec<f32>) {
    let mut ids = Vec::with_capacity(rows * k);
    let mut ws = Vec::with_capacity(rows * k);
    for r in 0..rows {
        let mut used = std::collections::HashSet::new();
        for j in 0..k {
            let mut e = if skewed && j == 0 && r < 8 {
                0
            } else if skewed && j == 1 && r < 5 {
                1
            } else if skewed && j == 2 && r < 3 {
                2
            } else {
                (lcg_next(st) as usize) % n_exp
            };
            while !used.insert(e) {
                e = (e + 1) % n_exp;
            }
            ids.push(e as i32);
            ws.push(0.08 + 0.015 * (j as f32));
        }
    }
    (ids, ws)
}

/// CPU reference for the softmax top-k router: full softmax over the row's
/// logits, then the k largest probabilities renormalised to sum to 1.
fn cpu_softmax_topk(logits: &[f32], k: usize) -> (Vec<i32>, Vec<f32>) {
    let gmax = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - gmax).exp()).collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| exps[b].total_cmp(&exps[a]).then(a.cmp(&b)));
    let sel = &order[..k];
    let wsum: f32 = sel.iter().map(|&i| exps[i]).sum();
    let ids = sel.iter().map(|&i| i as i32).collect();
    let ws = sel.iter().map(|&i| exps[i] / wsum).collect();
    (ids, ws)
}

/// CPU reference for the sigmoid+bias router: scores are sigmoid(logits),
/// selection is by score+bias, emitted weights are the raw sigmoid scores
/// renormalised so they sum to `weight_scale`.
fn cpu_sigmoid_topk(
    logits: &[f32], bias: &[f32], k: usize, weight_scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    let scores: Vec<f32> = logits.iter().map(|&v| sigmoid_f32(v)).collect();
    let biased: Vec<f32> = scores.iter().zip(bias).map(|(&s, &b)| s + b).collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| biased[b].total_cmp(&biased[a]).then(a.cmp(&b)));
    let sel = &order[..k];
    let wsum: f32 = sel.iter().map(|&i| scores[i]).sum();
    let norm = if wsum > 1e-12 { weight_scale / wsum } else { 0.0 };
    let ids = sel.iter().map(|&i| i as i32).collect();
    let ws = sel.iter().map(|&i| scores[i] * norm).collect();
    (ids, ws)
}

/// Round-to-nearest-even i8 clamp in [-127, 127], matching
/// `__float2int_rn` + clamp inside the Q8_1 quantization kernels.
fn rne_i8(v: f32) -> i8 {
    let f = v.floor();
    let diff = v - f;
    let r = if diff < 0.5 {
        f
    } else if diff > 0.5 {
        f + 1.0
    } else if (f as i64) % 2 == 0 {
        f
    } else {
        f + 1.0
    };
    r.clamp(-127.0, 127.0) as i8
}

/// Q8_1 quantization of one activation row: per 32-element block,
/// d = amax/127 and round-to-nearest-even i8 quants — matching
/// quantize_q8_1_f32_kernel / moe_prep_q8_grouped_kernel.
fn q8_quantize_row(x: &[f32]) -> (Vec<f32>, Vec<i8>) {
    let nb = x.len() / 32;
    let mut ds = vec![0.0f32; nb];
    let mut qs = vec![0i8; x.len()];
    for b in 0..nb {
        let blk = &x[b * 32..(b + 1) * 32];
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        ds[b] = d;
        let inv_d = if d > 0.0 { 127.0 / amax } else { 0.0 };
        for (i, &v) in blk.iter().enumerate() {
            qs[b * 32 + i] = rne_i8(v * inv_d);
        }
    }
    (ds, qs)
}

/// Q8_0 expert row dot product: sum over 34-byte blocks of
/// fp16(block scale) * act_d[b] * dot(block i8 quants, act i8 quants).
fn q8_row_dot(blob: &[u8], row_off: usize, act_d: &[f32], act_q: &[i8], n_blocks: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let blk = &blob[row_off + b * 34..row_off + b * 34 + 34];
        let dw = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut dot = 0i32;
        for i in 0..32 {
            dot += (blk[2 + i] as i32) * (act_q[b * 32 + i] as i32);
        }
        acc += dw * act_d[b] * (dot as f32);
    }
    acc
}

/// Build one NVFP4 expert blob from deterministic FP32 weights using the
/// shared codec (encode_nvfp4_block): gate rows, up rows, down rows, tail.
fn nvfp4_moe_blob(n_embd: usize, n_ff: usize, st: &mut u64) -> Vec<u8> {
    let gu_row = (n_embd / 64) * 36;
    let d_row = (n_ff / 64) * 36;
    let tail_off = 2 * n_ff * gu_row + n_embd * d_row;
    let blob_bytes = (tail_off + 16 + 255) & !255;
    let mut h = vec![0u8; blob_bytes];
    let mut blk = 0usize;
    for row in 0..(2 * n_ff + n_embd) {
        let in_dim = if row < 2 * n_ff { n_embd } else { n_ff };
        for _ in 0..(in_dim / 64) {
            let vals: Vec<f32> = (0..64).map(|_| lcg_f32(st, 1.0)).collect();
            let enc = encode_nvfp4_block(&vals);
            h[blk * 36..(blk + 1) * 36].copy_from_slice(&enc);
            blk += 1;
        }
    }
    for (i, t) in [0.15f32, 0.15, 0.15, 0.0].iter().enumerate() {
        h[tail_off + i * 4..tail_off + (i + 1) * 4].copy_from_slice(&t.to_le_bytes());
    }
    h
}

/// CPU NVFP4 row dot product: decode 36-byte blocks (4 UE4M3 sub-block
/// scales + 32 packed E2M1 nibble bytes) against FP32 activations, matching
/// the kernel's nibble ordering (packed byte q: lo -> x[q], hi -> x[q+8]).
fn nvfp4_row_dot(blob: &[u8], row_off: usize, x: &[f32], in_dim: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..(in_dim / 64) {
        let blk = &blob[row_off + b * 36..row_off + (b + 1) * 36];
        for s in 0..4 {
            let scale = ue4m3_byte_to_f32(blk[s]);
            let mut sub = 0.0f32;
            for q in 0..8 {
                let byte = blk[4 + s * 8 + q];
                sub += e2m1_nibble_to_f32(byte & 0x0f) * x[b * 64 + s * 16 + q]
                    + e2m1_nibble_to_f32(byte >> 4) * x[b * 64 + s * 16 + q + 8];
            }
            acc += scale * sub;
        }
    }
    acc
}

/// Full CPU NVFP4 MoE forward (softcap=0): per (row, expert) gate/up dot
/// products, SwiGLU, then down dot products accumulated with router weights.
fn cpu_nvfp4_moe_forward(
    x: &[f32], ids: &[i32], ws: &[f32], blobs: &[&[u8]],
    n_embd: usize, n_ff: usize, k: usize, rows: usize,
) -> Vec<f32> {
    let gu_row = (n_embd / 64) * 36;
    let gu_bytes = n_ff * gu_row;
    let down_off = 2 * gu_bytes;
    let d_row = (n_ff / 64) * 36;
    let tail_off = down_off + n_embd * d_row;
    let mut out = vec![0.0f32; rows * n_embd];
    for r in 0..rows {
        let x_row = &x[r * n_embd..(r + 1) * n_embd];
        for j in 0..k {
            let pair = r * k + j;
            let blob = blobs[ids[pair] as usize];
            let tail = &blob[tail_off..tail_off + 12];
            let g_tail = f32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
            let u_tail = f32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]);
            let d_tail = f32::from_le_bytes([tail[8], tail[9], tail[10], tail[11]]);
            let mut h = vec![0.0f32; n_ff];
            for jj in 0..n_ff {
                let g_raw = nvfp4_row_dot(blob, jj * gu_row, x_row, n_embd);
                let u_raw = nvfp4_row_dot(blob, gu_bytes + jj * gu_row, x_row, n_embd);
                let g_val = g_raw * g_tail;
                let u_val = u_raw * u_tail;
                h[jj] = g_val * sigmoid_f32(g_val) * u_val;
            }
            for c in 0..n_embd {
                let d_val = nvfp4_row_dot(blob, down_off + c * d_row, &h, n_ff) * d_tail;
                out[r * n_embd + c] += ws[pair] * d_val;
            }
        }
    }
    out
}

/// Full CPU Q8_0 MoE forward (softcap=0): quantize x to Q8_1, gate/up dot
/// products in Q8 space, SwiGLU, re-quantize h to Q8_1, down dot products.
fn cpu_q8_moe_forward(
    x: &[f32], ids: &[i32], ws: &[f32], blobs: &[&[u8]],
    n_embd: usize, n_ff: usize, k: usize, rows: usize,
) -> Vec<f32> {
    let nb_x = n_embd / 32;
    let nb_h = n_ff / 32;
    let gu_row = nb_x * 34;
    let gu_bytes = n_ff * gu_row;
    let down_off = 2 * gu_bytes;
    let mut out = vec![0.0f32; rows * n_embd];
    for r in 0..rows {
        let (x_d, x_q) = q8_quantize_row(&x[r * n_embd..(r + 1) * n_embd]);
        for j in 0..k {
            let pair = r * k + j;
            let blob = blobs[ids[pair] as usize];
            let mut h = vec![0.0f32; n_ff];
            for jj in 0..n_ff {
                let g_raw = q8_row_dot(blob, jj * gu_row, &x_d, &x_q, nb_x);
                let u_raw = q8_row_dot(blob, gu_bytes + jj * gu_row, &x_d, &x_q, nb_x);
                h[jj] = g_raw * sigmoid_f32(g_raw) * u_raw;
            }
            let (h_d, h_q) = q8_quantize_row(&h);
            for c in 0..n_embd {
                let d_val = q8_row_dot(blob, down_off + c * (nb_h * 34), &h_d, &h_q, nb_h);
                out[r * n_embd + c] += ws[pair] * d_val;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 1. General-shape NVFP4 overlay parity: grouped rows=8 (c4 fast512 down
//    kernel), prefill rows=128 (large-batch MMA), fast512 shape rows=8,
//    skewed routing + softcap, null-scratch reference path, CUDA graph
//    replay, tail canaries.
// ---------------------------------------------------------------------------
#[test]
fn cuda_moe_forward_overlay_general_shape_parity() {
    let stream = gpu_stream_or_skip!();
    let mut st: u64 = 0x1357_9bdf_2468_ace0;
    for &(n_embd, n_ff, rows, skewed, softcap) in &[
        (512usize, 256usize, 8usize, false, 0.0f32),
        (512, 256, 128, true, 10.0),
        (2048, 512, 8, false, 0.0),
        (2304, 1152, 8, false, 0.0), // Inkling expert shape
    ] {
        let k = 8usize;
        let n_exp = 32usize;
        let (_bufs, ptrs_d) = make_nvfp4_experts(n_embd, n_ff, 8, n_exp, &mut st, &stream);
        let (ids_h, ws_h) = skewed_routing(rows, n_exp, k, skewed, &mut st);
        let x_h: Vec<f32> = (0..rows * n_embd).map(|_| lcg_f32(&mut st, 0.6)).collect();
        let d_x = upload_f32(&x_h, &stream);
        let d_ids = upload_bytes(i32_as_bytes(&ids_h), &stream);
        let d_ws = upload_f32(&ws_h, &stream);
        let mut d_gu = DeviceBuf::alloc(128 * k * n_ff * 4).unwrap();
        let mut d_aux = DeviceBuf::alloc(24 * 1024 * 1024).unwrap();
        // Out buffers carry a 256-byte poison tail: the overlay must fully
        // overwrite [0..rows*n_embd*4) and never touch the canary.
        let out_bytes = rows * n_embd * 4;
        let mut d_out = DeviceBuf::alloc(out_bytes + 256).unwrap();
        let mut d_ref = DeviceBuf::alloc(out_bytes + 256).unwrap();
        poison_one(&mut d_out, &stream);
        poison_one(&mut d_ref, &stream);

        // Reference (scratch_q8_1 == null) vs optimised (Q8 aux) path.
        overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
            d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
            d_gu.as_mut_ptr() as *mut f32, d_ref.as_mut_ptr() as *mut f32,
            std::ptr::null_mut(), rows as i32, n_embd as i32, n_ff as i32, k as i32,
            40, softcap, softcap);
        overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
            d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
            d_gu.as_mut_ptr() as *mut f32, d_out.as_mut_ptr() as *mut f32,
            d_aux.as_mut_ptr(), rows as i32, n_embd as i32, n_ff as i32, k as i32,
            40, softcap, softcap);
        let reference = read_f32(&d_ref, rows * n_embd, &stream);
        let got = read_f32(&d_out, rows * n_embd, &stream);
        check_vs_ref(&format!("overlay {n_embd}x{n_ff} rows={rows}"), &got, &reference, 0.02);
        assert!(all_finite(&got), "overlay {n_embd}x{n_ff} rows={rows} non-finite");
        check_tail(&format!("overlay {n_embd}x{n_ff} rows={rows} opt"), &d_out, out_bytes, &stream);
        check_tail(&format!("overlay {n_embd}x{n_ff} rows={rows} ref"), &d_ref, out_bytes, &stream);
        eprintln!(
            "PARITY overlay {n_embd}x{n_ff} rows={rows} skewed={skewed} softcap={softcap}: max_err={:.5}",
            max_abs_diff(&got, &reference)
        );

        // CUDA graph replay of the optimised launch must match the eager result
        // (atomicAdd down-kernel ordering can differ, so allow 1e-4 absolute).
        if rows == 128 {
            let mut d_graph = DeviceBuf::alloc(out_bytes + 256).unwrap();
            poison_one(&mut d_graph, &stream);
            let guard = StreamCaptureGuard::begin(&stream).unwrap();
            overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                    d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
                    d_gu.as_mut_ptr() as *mut f32, d_graph.as_mut_ptr() as *mut f32,
                    d_aux.as_mut_ptr(), rows as i32, n_embd as i32, n_ff as i32, k as i32,
                    40, softcap, softcap);
            let graph = guard.finish().unwrap();
            graph.launch(&stream).unwrap();
            let replay = read_f32(&d_graph, rows * n_embd, &stream);
            let g_err = max_abs_diff(&replay, &got);
            assert!(
                g_err < 1e-4,
                "overlay {n_embd}x{n_ff} rows={rows} graph replay mismatch: {g_err}"
            );
            check_tail(&format!("overlay {n_embd}x{n_ff} rows={rows} graph"), &d_graph, out_bytes, &stream);
            eprintln!("PASS overlay {n_embd}x{n_ff} rows={rows} graph replay");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Large-batch MMA parity: rows=576 (>512-row bucket, 16 MiB Q8 aux
//    offset, 8-warp MMA) for NVFP4 and Q8_0, plus fused-prep grouped
//    rows=45 (s_ids[512], PDL). Invalid-shape rejection lives here too.
// ---------------------------------------------------------------------------
#[test]
fn cuda_moe_forward_overlay_large_batch_mma_parity() {
    let stream = gpu_stream_or_skip!();
    const ROWS: usize = 576;
    const N_EMBD: usize = 256;
    const N_FF: usize = 128;
    const K: usize = 4;
    const N_EXPERTS: usize = 128;
    let mut st: u64 = 0x0bad_c0de_1234_5678;
    let (_nv, nv_ptrs) = make_nvfp4_experts(N_EMBD, N_FF, 4, N_EXPERTS, &mut st, &stream);
    let (_q8, q8_ptrs) = make_q8_experts(N_EMBD, N_FF, 4, N_EXPERTS, &mut st, &stream);
    let (ids_h, ws_h) = skewed_routing(ROWS, N_EXPERTS, K, true, &mut st);
    let x_h: Vec<f32> = (0..ROWS * N_EMBD).map(|_| lcg_f32(&mut st, 0.5)).collect();
    let d_x = upload_f32(&x_h, &stream);
    let d_ids = upload_bytes(i32_as_bytes(&ids_h), &stream);
    let d_ws = upload_f32(&ws_h, &stream);
    let mut d_gu = DeviceBuf::alloc(ROWS * K * N_FF * 4).unwrap();
    let mut d_aux = DeviceBuf::alloc(24 * 1024 * 1024).unwrap();
    let out_bytes = ROWS * N_EMBD * 4;
    let mut d_out = DeviceBuf::alloc(out_bytes + 256).unwrap();
    let mut d_ref = DeviceBuf::alloc(out_bytes + 256).unwrap();

    for &(name, qt, ptrs) in &[("NVFP4", 40i32, &nv_ptrs), ("Q8_0", 8i32, &q8_ptrs)] {
        for &rows in &[ROWS, 45] {
            let rb = rows * N_EMBD * 4;
            poison_one(&mut d_out, &stream);
            poison_one(&mut d_ref, &stream);
            overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                    d_ws.as_ptr() as *const f32, ptrs.as_ptr() as *const u64,
                    d_gu.as_mut_ptr() as *mut f32, d_ref.as_mut_ptr() as *mut f32,
                    std::ptr::null_mut(), rows as i32, N_EMBD as i32, N_FF as i32, K as i32,
                    qt, 10.0, 10.0);
            overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                    d_ws.as_ptr() as *const f32, ptrs.as_ptr() as *const u64,
                    d_gu.as_mut_ptr() as *mut f32, d_out.as_mut_ptr() as *mut f32,
                    d_aux.as_mut_ptr(), rows as i32, N_EMBD as i32, N_FF as i32, K as i32,
                    qt, 10.0, 10.0);
            let reference = read_f32(&d_ref, rows * N_EMBD, &stream);
            let got = read_f32(&d_out, rows * N_EMBD, &stream);
            check_vs_ref(&format!("{name} rows={rows}"), &got, &reference, 0.05);
            assert!(all_finite(&got), "{name} rows={rows} non-finite");
            check_tail(&format!("{name} rows={rows} opt"), &d_out, rb, &stream);
            check_tail(&format!("{name} rows={rows} ref"), &d_ref, rb, &stream);
            eprintln!(
                "PARITY {name} rows={rows} ({N_EMBD}x{N_FF}): max_err={:.5}",
                max_abs_diff(&got, &reference)
            );
            if rows == 45 && name == "Q8_0" {
                // CUDA graph replay of the Q8_0 grouped launch (NVFP4 graph
                // replay is covered by tests 1 and 3).
                let mut d_graph = DeviceBuf::alloc(rb + 256).unwrap();
                poison_one(&mut d_graph, &stream);
                let guard = StreamCaptureGuard::begin(&stream).unwrap();
                overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                        d_ws.as_ptr() as *const f32, ptrs.as_ptr() as *const u64,
                        d_gu.as_mut_ptr() as *mut f32, d_graph.as_mut_ptr() as *mut f32,
                        d_aux.as_mut_ptr(), rows as i32, N_EMBD as i32, N_FF as i32, K as i32,
                        qt, 10.0, 10.0);
                let graph = guard.finish().unwrap();
                graph.launch(&stream).unwrap();
                let replay = read_f32(&d_graph, rows * N_EMBD, &stream);
                let g_err = max_abs_diff(&replay, &got);
                assert!(g_err < 1e-4, "Q8_0 rows=45 graph replay mismatch: {g_err}");
                check_tail("Q8_0 rows=45 graph", &d_graph, rb, &stream);
            }
        }
    }

    // Invalid-shape rejection (null pointers are fine: validation precedes use).
    let rc_rows0 = unsafe {
        ffi::barbatos_moe_forward_overlay(
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
            0, N_EMBD as i32, N_FF as i32, K as i32, 40, 0.0, 0.0, stream.raw(),
        )
    };
    assert_eq!(rc_rows0, 0, "rows=0 must be a no-op success");
    let rc_bad_embd = unsafe {
        ffi::barbatos_moe_forward_overlay(
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
            4, 63, N_FF as i32, K as i32, 40, 0.0, 0.0, stream.raw(),
        )
    };
    assert_ne!(rc_bad_embd, 0, "unaligned n_embd=63 must return error");
    let rc_bad_k = unsafe {
        ffi::barbatos_moe_forward_overlay(
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
            4, N_EMBD as i32, N_FF as i32, 0, 40, 0.0, 0.0, stream.raw(),
        )
    };
    assert_ne!(rc_bad_k, 0, "k=0 must return error");
    let rc_q8_embd = unsafe {
        ffi::barbatos_moe_forward_overlay(
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
            4, 33, N_FF as i32, K as i32, 8, 0.0, 0.0, stream.raw(),
        )
    };
    assert_ne!(rc_q8_embd, 0, "Q8_0 n_embd=33 must return error");
    let rc_big_null = unsafe {
        ffi::barbatos_moe_forward_overlay(
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
            4, 2560, N_FF as i32, K as i32, 8, 0.0, 0.0, stream.raw(),
        )
    };
    assert_ne!(rc_big_null, 0, "null-scratch n_embd=2560 must return error");
}

// ---------------------------------------------------------------------------
// 3. Lean small-batch NVFP4 grouped MoE (absorbed from
//    verify_lowbatch_kernels.rs track1_lean_nvfp4_moe_parity_graph_and_bench):
//    rows=2..31 with sparse and hot skewed routing, softcaps, CUDA graph
//    replay parity, and a compact bench_graph_us timing pass.
// ---------------------------------------------------------------------------
#[test]
fn cuda_moe_lean_nvfp4_small_batch_parity_graph() {
    let stream = gpu_stream_or_skip!();
    const N_EMBD: usize = 2048;
    const N_FF: usize = 512;
    const K: usize = 8;
    const N_EXP: usize = 256;
    let mut st: u64 = 0x1122_3344_5566_7788;
    let (_bufs, ptrs_d) = make_nvfp4_experts(N_EMBD, N_FF, 16, N_EXP, &mut st, &stream);
    let mut d_gu = DeviceBuf::alloc(32 * K * N_FF * 4).unwrap();
    let mut d_aux = DeviceBuf::alloc(8 * 1024 * 1024).unwrap();

    for &(rows, skewed, softcap) in &[
        (2usize, false, 0.0f32),
        (4, false, 0.0),
        (4, false, 10.0),
        (6, true, 0.0),
        (8, false, 0.0),
        (12, false, 0.0),
        (12, true, 0.0),
        (16, true, 10.0),
        (18, true, 0.0),
        (24, false, 0.0),
        (28, true, 10.0),
        (31, true, 0.0),
    ] {
        let (ids_h, ws_h) = skewed_routing(rows, N_EXP, K, skewed, &mut st);
        let x_h: Vec<f32> = (0..rows * N_EMBD).map(|_| lcg_f32(&mut st, 0.6)).collect();
        let d_x = upload_f32(&x_h, &stream);
        let d_ids = upload_bytes(i32_as_bytes(&ids_h), &stream);
        let d_ws = upload_f32(&ws_h, &stream);
        let out_bytes = rows * N_EMBD * 4;
        let mut d_out = DeviceBuf::alloc(out_bytes + 256).unwrap();
        let mut d_ref = DeviceBuf::alloc(out_bytes + 256).unwrap();
        let mut d_graph = DeviceBuf::alloc(out_bytes + 256).unwrap();
        poison_one(&mut d_out, &stream);
        poison_one(&mut d_ref, &stream);
        poison_one(&mut d_graph, &stream);

        overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32, d_ref.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(), rows as i32, N_EMBD as i32, N_FF as i32, K as i32,
                40, softcap, softcap);
        overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32, d_out.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(), rows as i32, N_EMBD as i32, N_FF as i32, K as i32,
                40, softcap, softcap);
        let reference = read_f32(&d_ref, rows * N_EMBD, &stream);
        let got = read_f32(&d_out, rows * N_EMBD, &stream);
        check_vs_ref(&format!("lean NVFP4 rows={rows} skewed={skewed}"), &got, &reference, 0.015);
        assert!(all_finite(&got), "lean rows={rows} non-finite");
        check_tail(&format!("lean rows={rows} opt"), &d_out, out_bytes, &stream);
        check_tail(&format!("lean rows={rows} ref"), &d_ref, out_bytes, &stream);
        eprintln!(
            "PARITY lean NVFP4 rows={rows:2} skewed={skewed} softcap={softcap}: max_err={:.5}",
            max_abs_diff(&got, &reference)
        );

        // CUDA graph capture + replay parity (rows=4 and rows=12, softcap=0).
        if (rows == 4 && softcap == 0.0) || (rows == 12 && !skewed) {
            let guard = StreamCaptureGuard::begin(&stream).unwrap();
            overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                    d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
                    d_gu.as_mut_ptr() as *mut f32, d_graph.as_mut_ptr() as *mut f32,
                    d_aux.as_mut_ptr(), rows as i32, N_EMBD as i32, N_FF as i32, K as i32,
                    40, softcap, softcap);
            let graph = guard.finish().unwrap();
            graph.launch(&stream).unwrap();
            let replay = read_f32(&d_graph, rows * N_EMBD, &stream);
            let g_err = max_abs_diff(&replay, &got);
            assert!(
                g_err < 1e-4,
                "lean NVFP4 rows={rows} graph replay mismatch: {g_err}"
            );
            check_tail(&format!("lean rows={rows} graph"), &d_graph, out_bytes, &stream);
        }

        // Compact graph-bench timing pass (replaces the dropped microbenchmarks).
        if !skewed && softcap == 0.0 && rows == 8 {
            let us = bench_graph_us(&stream, 10, 15, |s| {
                overlay_call(s, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                        d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
                        d_gu.as_mut_ptr() as *mut f32, d_out.as_mut_ptr() as *mut f32,
                        d_aux.as_mut_ptr(), rows as i32, N_EMBD as i32, N_FF as i32, K as i32,
                        40, 0.0, 0.0);
            });
            eprintln!("BENCH lean NVFP4 rows={rows:2}: {us:6.1} us/layer");
        }
    }
}

// ---------------------------------------------------------------------------
// 3b. Lean small-batch Q8_0 grouped MoE parity: the Q8_0 counterpart of
//    test 3 — rows=8/16/31 through the fused-prep Q8_0 grouped path
//    (moe_prep_q8_grouped + gate_up_swiglu_q8_preq + down_sum_q8_preq),
//    with skewed routing, softcaps, and CUDA graph replay.
// ---------------------------------------------------------------------------
#[test]
fn cuda_moe_lean_q8_small_batch_parity_graph() {
    let stream = gpu_stream_or_skip!();
    const N_EMBD: usize = 512;
    const N_FF: usize = 256;
    const K: usize = 8;
    const N_EXP: usize = 32;
    let mut st: u64 = 0x9988_7766_5544_3322;
    let (_bufs, ptrs_d) = make_q8_experts(N_EMBD, N_FF, 8, N_EXP, &mut st, &stream);
    let mut d_gu = DeviceBuf::alloc(32 * K * N_FF * 4).unwrap();
    let mut d_aux = DeviceBuf::alloc(8 * 1024 * 1024).unwrap();

    for &(rows, skewed, softcap) in &[
        (8usize, false, 0.0f32),
        (16, true, 10.0),
        (31, true, 0.0),
    ] {
        let (ids_h, ws_h) = skewed_routing(rows, N_EXP, K, skewed, &mut st);
        let x_h: Vec<f32> = (0..rows * N_EMBD).map(|_| lcg_f32(&mut st, 0.6)).collect();
        let d_x = upload_f32(&x_h, &stream);
        let d_ids = upload_bytes(i32_as_bytes(&ids_h), &stream);
        let d_ws = upload_f32(&ws_h, &stream);
        let out_bytes = rows * N_EMBD * 4;
        let mut d_out = DeviceBuf::alloc(out_bytes + 256).unwrap();
        let mut d_ref = DeviceBuf::alloc(out_bytes + 256).unwrap();
        let mut d_graph = DeviceBuf::alloc(out_bytes + 256).unwrap();
        poison_one(&mut d_out, &stream);
        poison_one(&mut d_ref, &stream);
        poison_one(&mut d_graph, &stream);

        overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32, d_ref.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(), rows as i32, N_EMBD as i32, N_FF as i32, K as i32,
                8, softcap, softcap);
        overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32, d_out.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(), rows as i32, N_EMBD as i32, N_FF as i32, K as i32,
                8, softcap, softcap);
        let reference = read_f32(&d_ref, rows * N_EMBD, &stream);
        let got = read_f32(&d_out, rows * N_EMBD, &stream);
        check_vs_ref(&format!("lean Q8_0 rows={rows} skewed={skewed}"), &got, &reference, 0.02);
        assert!(all_finite(&got), "lean Q8_0 rows={rows} non-finite");
        check_tail(&format!("lean Q8_0 rows={rows} opt"), &d_out, out_bytes, &stream);
        check_tail(&format!("lean Q8_0 rows={rows} ref"), &d_ref, out_bytes, &stream);
        eprintln!(
            "PARITY lean Q8_0 rows={rows:2} skewed={skewed} softcap={softcap}: max_err={:.5}",
            max_abs_diff(&got, &reference)
        );

        if rows == 16 && softcap == 10.0 {
            let guard = StreamCaptureGuard::begin(&stream).unwrap();
            overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                    d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
                    d_gu.as_mut_ptr() as *mut f32, d_graph.as_mut_ptr() as *mut f32,
                    d_aux.as_mut_ptr(), rows as i32, N_EMBD as i32, N_FF as i32, K as i32,
                    8, softcap, softcap);
            let graph = guard.finish().unwrap();
            graph.launch(&stream).unwrap();
            let replay = read_f32(&d_graph, rows * N_EMBD, &stream);
            let g_err = max_abs_diff(&replay, &got);
            assert!(g_err < 1e-4, "lean Q8_0 rows={rows} graph replay mismatch: {g_err}");
            check_tail(&format!("lean Q8_0 rows={rows} graph"), &d_graph, out_bytes, &stream);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Softmax router parity: multi-row top-k selection vs CPU reference,
//    weight renormalisation, invalid-shape rejection, and the fused
//    1-row zero variant (route + zero out in one launch).
// ---------------------------------------------------------------------------
#[test]
fn cuda_moe_route_softmax_parity() {
    let stream = gpu_stream_or_skip!();
    let mut st: u64 = 0x5eed_c0de_0bad_f00d;
    let n_exp = 256usize;
    let k = 8usize;
    for &rows in &[1usize, 2, 4] {
        let logits_h: Vec<f32> = (0..rows * n_exp).map(|_| lcg_f32(&mut st, 3.0)).collect();
        let d_logits = upload_f32(&logits_h, &stream);
        let mut d_ids = DeviceBuf::alloc(rows * k * 4).unwrap();
        let mut d_ws = DeviceBuf::alloc(rows * k * 4).unwrap();
        check(unsafe {
            ffi::barbatos_moe_route_softmax(
                d_logits.as_ptr() as *const f32,
                d_ids.as_mut_ptr() as *mut i32,
                d_ws.as_mut_ptr() as *mut f32,
                rows as i32, n_exp as i32, k as i32, stream.raw(),
            )
        })
        .unwrap();
        let ids = read_i32(&d_ids, rows * k, &stream);
        let ws = read_f32(&d_ws, rows * k, &stream);
        for r in 0..rows {
            let (ref_ids, ref_ws) = cpu_softmax_topk(&logits_h[r * n_exp..(r + 1) * n_exp], k);
            assert_eq!(&ids[r * k..(r + 1) * k], &ref_ids[..], "softmax router ids row={r}");
            for j in 0..k {
                let g = ws[r * k + j];
                let e = ref_ws[j];
                assert!(g.is_finite() && e.is_finite(), "softmax router row={r} non-finite");
                assert!(
                    (g - e).abs() < 1e-4 * e.abs().max(1.0),
                    "softmax router row={r} weight {j}: got={g} ref={e}"
                );
            }
            let wsum: f32 = ws[r * k..(r + 1) * k].iter().sum();
            assert!((wsum - 1.0).abs() < 1e-5, "softmax router row={r} weights sum={wsum}");
        }
    }

    // Boundary: k=16 is the largest allowed top-k (k <= 16 is valid).
    {
        let k16 = 16usize;
        let logits_h: Vec<f32> = (0..n_exp).map(|_| lcg_f32(&mut st, 3.0)).collect();
        let d_logits = upload_f32(&logits_h, &stream);
        let mut d_ids = DeviceBuf::alloc(k16 * 4).unwrap();
        let mut d_ws = DeviceBuf::alloc(k16 * 4).unwrap();
        check(unsafe {
            ffi::barbatos_moe_route_softmax(
                d_logits.as_ptr() as *const f32,
                d_ids.as_mut_ptr() as *mut i32,
                d_ws.as_mut_ptr() as *mut f32,
                1, n_exp as i32, k16 as i32, stream.raw(),
            )
        })
        .unwrap();
        let ids = read_i32(&d_ids, k16, &stream);
        let ws = read_f32(&d_ws, k16, &stream);
        let (ref_ids, ref_ws) = cpu_softmax_topk(&logits_h, k16);
        assert_eq!(&ids[..], &ref_ids[..], "softmax router k=16 ids");
        for j in 0..k16 {
            assert!(
                (ws[j] - ref_ws[j]).abs() < 1e-4 * ref_ws[j].abs().max(1.0),
                "softmax router k=16 weight {j}: got={} ref={}", ws[j], ref_ws[j]
            );
        }
    }

    // Invalid shapes: rows<=0 is a no-op success; bad n_expert/k are errors.
    let rc_rows0 = unsafe {
        ffi::barbatos_moe_route_softmax(
            std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(),
            0, n_exp as i32, k as i32, stream.raw(),
        )
    };
    assert_eq!(rc_rows0, 0, "rows=0 must be a no-op success");
    for &(ne, kk) in &[(0i32, 8i32), (257, 8), (256, 0), (256, 17), (4, 5)] {
        let rc = unsafe {
            ffi::barbatos_moe_route_softmax(
                std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(),
                1, ne, kk, stream.raw(),
            )
        };
        assert_ne!(rc, 0, "n_expert={ne} k={kk} must return error");
    }

    // Fused 1-row zero variant: same routing as route_softmax rows=1, plus
    // out_zero fully zeroed in the same launch.
    let logits_h: Vec<f32> = (0..n_exp).map(|_| lcg_f32(&mut st, 3.0)).collect();
    let d_logits = upload_f32(&logits_h, &stream);
    let mut d_ids = DeviceBuf::alloc(k * 4).unwrap();
    let mut d_ws = DeviceBuf::alloc(k * 4).unwrap();
    let mut d_zero = DeviceBuf::alloc(2048 * 4).unwrap();
    poison_one(&mut d_zero, &stream);
    check(unsafe {
        ffi::barbatos_moe_route_softmax_zero_1row(
            d_logits.as_ptr() as *const f32,
            d_ids.as_mut_ptr() as *mut i32,
            d_ws.as_mut_ptr() as *mut f32,
            d_zero.as_mut_ptr() as *mut f32,
            2048, n_exp as i32, k as i32, stream.raw(),
        )
    })
    .unwrap();
    let zero = read_f32(&d_zero, 2048, &stream);
    assert!(zero.iter().all(|&v| v == 0.0), "zero_1row must zero all 2048 elems");
    let ids = read_i32(&d_ids, k, &stream);
    let ws = read_f32(&d_ws, k, &stream);
    let (ref_ids, ref_ws) = cpu_softmax_topk(&logits_h, k);
    assert_eq!(&ids[..], &ref_ids[..], "zero_1row ids mismatch");
    for j in 0..k {
        assert!(
            (ws[j] - ref_ws[j]).abs() < 1e-4 * ref_ws[j].abs().max(1.0),
            "zero_1row weight {j}: got={} ref={}", ws[j], ref_ws[j]
        );
    }
    let rc_bad = unsafe {
        ffi::barbatos_moe_route_softmax_zero_1row(
            std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(),
            std::ptr::null_mut(), -1, n_exp as i32, k as i32, stream.raw(),
        )
    };
    assert_ne!(rc_bad, 0, "zero_elems=-1 must return error");
}

// ---------------------------------------------------------------------------
// 5. Sigmoid router parity: bias-shifted top-k selection, weight_scale
//    renormalisation, invalid-shape rejection.
// ---------------------------------------------------------------------------
#[test]
fn cuda_moe_route_sigmoid_parity() {
    let stream = gpu_stream_or_skip!();
    let mut st: u64 = 0xa5a5_0f0f_1234_5678;
    let n_exp = 64usize;
    let k = 4usize;
    let rows = 3usize;
    let logits_h: Vec<f32> = (0..rows * n_exp).map(|_| lcg_f32(&mut st, 2.5)).collect();
    let bias_h: Vec<f32> = (0..n_exp).map(|e| if e < 8 { 0.5 - 0.05 * e as f32 } else { 0.0 }).collect();
    let d_logits = upload_f32(&logits_h, &stream);
    let d_bias = upload_f32(&bias_h, &stream);
    let mut d_ids = DeviceBuf::alloc(rows * k * 4).unwrap();
    let mut d_ws = DeviceBuf::alloc(rows * k * 4).unwrap();
    let weight_scale = 1.5f32;
    check(unsafe {
        ffi::barbatos_moe_route_sigmoid(
            d_logits.as_ptr() as *const f32,
            d_bias.as_ptr() as *const f32,
            d_ids.as_mut_ptr() as *mut i32,
            d_ws.as_mut_ptr() as *mut f32,
            rows as i32, n_exp as i32, k as i32, weight_scale, stream.raw(),
        )
    })
    .unwrap();
    let ids = read_i32(&d_ids, rows * k, &stream);
    let ws = read_f32(&d_ws, rows * k, &stream);
    for r in 0..rows {
        let (ref_ids, ref_ws) = cpu_sigmoid_topk(
            &logits_h[r * n_exp..(r + 1) * n_exp], &bias_h, k, weight_scale);
        assert_eq!(&ids[r * k..(r + 1) * k], &ref_ids[..], "sigmoid router ids row={r}");
        for j in 0..k {
            let g = ws[r * k + j];
            let e = ref_ws[j];
            assert!(g.is_finite() && e.is_finite(), "sigmoid router row={r} non-finite");
            assert!(
                (g - e).abs() < 1e-4 * e.abs().max(1.0),
                "sigmoid router row={r} weight {j}: got={g} ref={e}"
            );
        }
        let wsum: f32 = ws[r * k..(r + 1) * k].iter().sum();
        assert!(
            (wsum - weight_scale).abs() < 1e-4,
            "sigmoid router row={r} weights sum={wsum} != {weight_scale}"
        );
    }

    // Zero bias vector: selection must match the CPU reference with the
    // same (all-zero) bias — exercises the bias==null-equivalent path.
    let zero_bias = vec![0.0f32; n_exp];
    let d_zero_bias = upload_f32(&zero_bias, &stream);
    check(unsafe {
        ffi::barbatos_moe_route_sigmoid(
            d_logits.as_ptr() as *const f32,
            d_zero_bias.as_ptr() as *const f32,
            d_ids.as_mut_ptr() as *mut i32,
            d_ws.as_mut_ptr() as *mut f32,
            rows as i32, n_exp as i32, k as i32, weight_scale, stream.raw(),
        )
    })
    .unwrap();
    let ids_z = read_i32(&d_ids, rows * k, &stream);
    let ws_z = read_f32(&d_ws, rows * k, &stream);
    for r in 0..rows {
        let (ref_ids, ref_ws) = cpu_sigmoid_topk(
            &logits_h[r * n_exp..(r + 1) * n_exp], &zero_bias, k, weight_scale);
        assert_eq!(&ids_z[r * k..(r + 1) * k], &ref_ids[..], "sigmoid zero-bias ids row={r}");
        for j in 0..k {
            let g = ws_z[r * k + j];
            let e = ref_ws[j];
            assert!(
                (g - e).abs() < 1e-4 * e.abs().max(1.0),
                "sigmoid zero-bias row={r} weight {j}: got={g} ref={e}"
            );
        }
    }

    // Invalid shapes.
    let rc_rows0 = unsafe {
        ffi::barbatos_moe_route_sigmoid(
            std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(),
            0, n_exp as i32, k as i32, 1.0, stream.raw(),
        )
    };
    assert_eq!(rc_rows0, 0, "rows=0 must be a no-op success");
    for &(ne, kk) in &[(0i32, 4i32), (257, 4), (64, 0), (64, 17), (4, 5)] {
        let rc = unsafe {
            ffi::barbatos_moe_route_sigmoid(
                std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(),
                1, ne, kk, 1.0, stream.raw(),
            )
        };
        assert_ne!(rc, 0, "n_expert={ne} k={kk} must return error");
    }
}

// ---------------------------------------------------------------------------
// 6. 1-row pre-zeroed NVFP4 decode flow: route_softmax_zero_1row ->
//    forward_nvfp4_1row_prezeroed vs the overlay rows=1 null-scratch
//    reference, plus invalid-shape rejection.
// ---------------------------------------------------------------------------
#[test]
fn cuda_moe_forward_nvfp4_1row_prezeroed_parity() {
    let stream = gpu_stream_or_skip!();
    let mut st: u64 = 0x1e1e_f00d_c0de_1234;
    let (n_embd, n_ff, k) = (2048usize, 512usize, 8usize);
    let (_bufs, ptrs_d) = make_nvfp4_experts(n_embd, n_ff, 4, 32, &mut st, &stream);
    let (ids_h, ws_h) = skewed_routing(1, 32, k, false, &mut st);
    let x_h: Vec<f32> = (0..n_embd).map(|_| lcg_f32(&mut st, 0.6)).collect();
    let d_x = upload_f32(&x_h, &stream);
    let mut d_ids = upload_bytes(i32_as_bytes(&ids_h), &stream);
    let mut d_ws = upload_f32(&ws_h, &stream);
    let mut d_gu = DeviceBuf::alloc(16 * k * n_ff * 4).unwrap();
    // Out buffer doubles as the router's zero target (production passes the
    // same branch_out to route_softmax_zero_1row and the forward), with a
    // 256-byte poison tail to catch overruns.
    let mut d_out = DeviceBuf::alloc(n_embd * 4 + 256).unwrap();
    let mut d_ref = DeviceBuf::alloc(n_embd * 4 + 256).unwrap();
    poison_one(&mut d_out, &stream);
    poison_one(&mut d_ref, &stream);

    // Production decode flow: fused router+zero, then the pre-zeroed forward.
    check(unsafe {
        ffi::barbatos_moe_route_softmax_zero_1row(
            d_x.as_ptr() as *const f32,
            d_ids.as_mut_ptr() as *mut i32,
            d_ws.as_mut_ptr() as *mut f32,
            d_out.as_mut_ptr() as *mut f32,
            n_embd as i32, 32, k as i32, stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        ffi::barbatos_moe_forward_nvfp4_1row_prezeroed(
            d_x.as_ptr() as *const f32,
            d_ids.as_ptr() as *const i32,
            d_ws.as_ptr() as *const f32,
            ptrs_d.as_ptr() as *const u64,
            d_gu.as_mut_ptr() as *mut f32,
            d_out.as_mut_ptr() as *mut f32,
            n_embd as i32, n_ff as i32, k as i32, 0.0, 0.0, stream.raw(),
        )
    })
    .unwrap();
    // Reference: overlay rows=1 with null scratch (memset + zero-SMEM kernels).
    overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
            d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
            d_gu.as_mut_ptr() as *mut f32, d_ref.as_mut_ptr() as *mut f32,
            std::ptr::null_mut(), 1, n_embd as i32, n_ff as i32, k as i32, 40, 0.0, 0.0);
    let got = read_f32(&d_out, n_embd, &stream);
    let reference = read_f32(&d_ref, n_embd, &stream);
    check_vs_ref("1row prezeroed NVFP4", &got, &reference, 0.02);
    assert!(all_finite(&got), "1row prezeroed non-finite");
    check_tail("1row prezeroed opt", &d_out, n_embd * 4, &stream);
    check_tail("1row prezeroed ref", &d_ref, n_embd * 4, &stream);
    eprintln!(
        "PARITY 1row prezeroed NVFP4 ({n_embd}x{n_ff}): max_err={:.5}",
        max_abs_diff(&got, &reference)
    );

    // Overlay rows=1 with non-null scratch: the MMA decode entry point
    // (launch_nvfp4_f16_mma_decode) must agree with the zero-SMEM reference.
    let mut d_aux = DeviceBuf::alloc(1024 * 1024).unwrap();
    let mut d_mma = DeviceBuf::alloc(n_embd * 4 + 256).unwrap();
    poison_one(&mut d_mma, &stream);
    overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
            d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
            d_gu.as_mut_ptr() as *mut f32, d_mma.as_mut_ptr() as *mut f32,
            d_aux.as_mut_ptr(), 1, n_embd as i32, n_ff as i32, k as i32, 40, 0.0, 0.0);
    let mma = read_f32(&d_mma, n_embd, &stream);
    check_vs_ref("1row overlay MMA vs ref", &mma, &reference, 0.02);
    assert!(all_finite(&mma), "1row overlay MMA non-finite");
    check_tail("1row overlay MMA canary", &d_mma, n_embd * 4, &stream);

    // Invalid shapes.
    let rc_bad_embd = unsafe {
        ffi::barbatos_moe_forward_nvfp4_1row_prezeroed(
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            std::ptr::null_mut(), std::ptr::null_mut(),
            63, n_ff as i32, k as i32, 0.0, 0.0, stream.raw(),
        )
    };
    assert_ne!(rc_bad_embd, 0, "unaligned n_embd=63 must return error");
    let rc_bad_k = unsafe {
        ffi::barbatos_moe_forward_nvfp4_1row_prezeroed(
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            std::ptr::null_mut(), std::ptr::null_mut(),
            n_embd as i32, n_ff as i32, 0, 0.0, 0.0, stream.raw(),
        )
    };
    assert_ne!(rc_bad_k, 0, "k=0 must return error");
}

// ---------------------------------------------------------------------------
// 7. M_TILE override: force 32/64/128 on the large-batch NVFP4 MMA path and
//    verify parity against the null-scratch reference under each; 16 and 0
//    fall back to the auto heuristic (still correct). The override is a
//    global atomic — a concurrent large-batch test seeing a forced tile
//    stays correct because every tile value is a valid kernel instantiation.
// ---------------------------------------------------------------------------
#[test]
fn cuda_moe_set_moe_m_tile_parity() {
    let stream = gpu_stream_or_skip!();
    let mut st: u64 = 0x7777_1234_5678_9abc;
    let (n_embd, n_ff, k, rows) = (2048usize, 512usize, 8usize, 128usize);
    let (_bufs, ptrs_d) = make_nvfp4_experts(n_embd, n_ff, 4, 32, &mut st, &stream);
    let (ids_h, ws_h) = skewed_routing(rows, 32, k, true, &mut st);
    let x_h: Vec<f32> = (0..rows * n_embd).map(|_| lcg_f32(&mut st, 0.6)).collect();
    let d_x = upload_f32(&x_h, &stream);
    let d_ids = upload_bytes(i32_as_bytes(&ids_h), &stream);
    let d_ws = upload_f32(&ws_h, &stream);
    let mut d_gu = DeviceBuf::alloc(128 * k * n_ff * 4).unwrap();
    let mut d_aux = DeviceBuf::alloc(24 * 1024 * 1024).unwrap();
    let out_bytes = rows * n_embd * 4;
    let mut d_out = DeviceBuf::alloc(out_bytes + 256).unwrap();
    let mut d_ref = DeviceBuf::alloc(out_bytes + 256).unwrap();

    for &tile in &[32i32, 64, 128, 16, 0] {
        unsafe { ffi::barbatos_set_moe_m_tile(tile) };
        poison_one(&mut d_out, &stream);
        poison_one(&mut d_ref, &stream);
        overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32, d_ref.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(), rows as i32, n_embd as i32, n_ff as i32, k as i32,
                40, 0.0, 0.0);
        overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32, ptrs_d.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32, d_out.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(), rows as i32, n_embd as i32, n_ff as i32, k as i32,
                40, 0.0, 0.0);
        let reference = read_f32(&d_ref, rows * n_embd, &stream);
        let got = read_f32(&d_out, rows * n_embd, &stream);
        check_vs_ref(&format!("m_tile={tile}"), &got, &reference, 0.02);
        assert!(all_finite(&got), "m_tile={tile} non-finite");
        check_tail(&format!("m_tile={tile} opt"), &d_out, out_bytes, &stream);
        eprintln!("PASS m_tile={tile} parity (max_err={:.5})", max_abs_diff(&got, &reference));
    }
    unsafe { ffi::barbatos_set_moe_m_tile(0) }; // restore auto heuristic
}

// ---------------------------------------------------------------------------
// 8. True CPU-reference parity: small shape (128x64, k=2, rows=2) where the
//    full MoE forward is recomputed on the CPU from the encoded expert
//    blobs (NVFP4 via encode_nvfp4_block, Q8_0 via the private blob
//    builder), and both GPU overlay paths are checked against it.
// ---------------------------------------------------------------------------
#[test]
fn cuda_moe_forward_overlay_cpu_reference_parity() {
    let stream = gpu_stream_or_skip!();
    let mut st: u64 = 0xc0de_cafe_1234_5678;
    let (n_embd, n_ff, k, rows) = (128usize, 64usize, 2usize, 2usize);

    // Two distinct expert blobs per quant type, mapped round-robin over 4 ids.
    let nv_host: Vec<Vec<u8>> = (0..2).map(|_| nvfp4_moe_blob(n_embd, n_ff, &mut st)).collect();
    let q8_host: Vec<Vec<u8>> = (0..2)
        .map(|u| {
            let mut blob_st = st.wrapping_mul(6364136223846793005).wrapping_add(u as u64 + 1);
            q8_moe_blob(n_embd, n_ff, &mut blob_st)
        })
        .collect();
    let mut nv_bufs = Vec::new();
    for h in &nv_host {
        nv_bufs.push(upload_bytes(h, &stream));
    }
    let mut q8_bufs = Vec::new();
    for h in &q8_host {
        q8_bufs.push(upload_bytes(h, &stream));
    }
    let nv_ptrs_h: Vec<u64> = (0..4).map(|e| nv_bufs[e % 2].as_ptr() as u64).collect();
    let q8_ptrs_h: Vec<u64> = (0..4).map(|e| q8_bufs[e % 2].as_ptr() as u64).collect();
    let mut d_nv_ptrs = DeviceBuf::alloc(4 * 8).unwrap();
    d_nv_ptrs.copy_from_host_async(u64_as_bytes(&nv_ptrs_h), &stream).unwrap();
    let mut d_q8_ptrs = DeviceBuf::alloc(4 * 8).unwrap();
    d_q8_ptrs.copy_from_host_async(u64_as_bytes(&q8_ptrs_h), &stream).unwrap();
    stream.sync().unwrap();

    let (ids_h, ws_h) = skewed_routing(rows, 4, k, false, &mut st);
    let x_h: Vec<f32> = (0..rows * n_embd).map(|_| lcg_f32(&mut st, 0.6)).collect();
    let d_x = upload_f32(&x_h, &stream);
    let d_ids = upload_bytes(i32_as_bytes(&ids_h), &stream);
    let d_ws = upload_f32(&ws_h, &stream);
    let mut d_gu = DeviceBuf::alloc(32 * k * n_ff * 4).unwrap();
    let mut d_aux = DeviceBuf::alloc(8 * 1024 * 1024).unwrap();
    let out_bytes = rows * n_embd * 4;
    let mut d_out = DeviceBuf::alloc(out_bytes + 256).unwrap();
    let mut d_ref = DeviceBuf::alloc(out_bytes + 256).unwrap();

    // CPU references straight from the encoded blobs.
    let nv_blob_refs: Vec<&[u8]> = nv_host.iter().map(|v| v.as_slice()).collect();
    let q8_blob_refs: Vec<&[u8]> = q8_host.iter().map(|v| v.as_slice()).collect();
    let nv_cpu = cpu_nvfp4_moe_forward(&x_h, &ids_h, &ws_h, &nv_blob_refs, n_embd, n_ff, k, rows);
    let q8_cpu = cpu_q8_moe_forward(&x_h, &ids_h, &ws_h, &q8_blob_refs, n_embd, n_ff, k, rows);

    let cases: [(&str, i32, &DeviceBuf, &Vec<f32>); 2] = [
        ("NVFP4", 40, &d_nv_ptrs, &nv_cpu),
        ("Q8_0", 8, &d_q8_ptrs, &q8_cpu),
    ];
    for &(name, qt, ptrs, cpu_ref) in &cases {
        poison_one(&mut d_out, &stream);
        poison_one(&mut d_ref, &stream);
        // Reference path (null scratch) and grouped fast path (aux).
        overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32, ptrs.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32, d_ref.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(), rows as i32, n_embd as i32, n_ff as i32, k as i32,
                qt, 0.0, 0.0);
        overlay_call(&stream, d_x.as_ptr() as *const f32, d_ids.as_ptr() as *const i32,
                d_ws.as_ptr() as *const f32, ptrs.as_ptr() as *const u64,
                d_gu.as_mut_ptr() as *mut f32, d_out.as_mut_ptr() as *mut f32,
                d_aux.as_mut_ptr(), rows as i32, n_embd as i32, n_ff as i32, k as i32,
                qt, 0.0, 0.0);
        let reference = read_f32(&d_ref, rows * n_embd, &stream);
        let got = read_f32(&d_out, rows * n_embd, &stream);
        check_vs_ref(&format!("{name} GPU ref vs CPU"), &reference, cpu_ref, 0.02);
        check_vs_ref(&format!("{name} GPU opt vs CPU"), &got, cpu_ref, 0.02);
        assert!(all_finite(&got), "{name} non-finite");
        check_tail(&format!("{name} CPU ref canary"), &d_out, out_bytes, &stream);
        eprintln!("PARITY {name} vs CPU: max_err={:.5}", max_abs_diff(&got, cpu_ref));
    }
}