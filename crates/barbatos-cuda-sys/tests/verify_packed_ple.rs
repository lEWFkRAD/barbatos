#![cfg(target_os = "linux")]
mod common;

use barbatos_cuda_sys::ffi::{
    barbatos_qwen4_ple_conv_commit_packed_f32, barbatos_qwen4_ple_dilated_conv_add_packed_snap_f32,
    BarbatosPackedLaneDesc,
};
use barbatos_cuda_sys::*;
use std::ffi::c_void;

const MAX_BATCH: usize = 16;
const C_DIM: usize = 1024;
const MAX_SNAPS: usize = 3;
const HIST_ELEMS: usize = C_DIM * 9;
const MAX_TOTAL_ROWS: usize = 24;
const TAIL_BYTES: usize = 256;
const POISON: u8 = 0xff;
const CUDA_ERROR_INVALID_VALUE: i32 = 1;

#[allow(clippy::too_many_arguments)]
unsafe fn call_packed_conv(
    h_inout: *mut f32,
    gated_raw: *const f32,
    gated_normed: *const f32,
    conv_w_f16: *const u16,
    hist_ptrs: *const u64,
    hist_snaps_all: *mut f32,
    lane_descs: *const BarbatosPackedLaneDesc,
    batch: i32,
    total_rows: i32,
    max_snaps: i32,
    c_dim: i32,
    stream: *mut c_void,
) -> i32 {
    barbatos_qwen4_ple_dilated_conv_add_packed_snap_f32(
        h_inout,
        gated_raw,
        gated_normed,
        conv_w_f16,
        hist_ptrs,
        hist_snaps_all,
        lane_descs,
        batch,
        total_rows,
        max_snaps,
        c_dim,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn call_packed_commit(
    ple_ptrs: *const u64,
    ple_conv_snaps: *const f32,
    keep_lens: *const i32,
    lane_descs: *const BarbatosPackedLaneDesc,
    batch: i32,
    max_snaps: i32,
    ple_step_elems: i32,
    stream: *mut c_void,
) -> i32 {
    barbatos_qwen4_ple_conv_commit_packed_f32(
        ple_ptrs,
        ple_conv_snaps,
        keep_lens,
        lane_descs,
        batch,
        max_snaps,
        ple_step_elems,
        stream,
    )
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

fn lane_desc_as_bytes(s: &[BarbatosPackedLaneDesc]) -> &[u8] {
    assert_eq!(std::mem::size_of::<BarbatosPackedLaneDesc>(), 16);
    unsafe {
        std::slice::from_raw_parts(
            s.as_ptr() as *const u8,
            std::mem::size_of_val(s),
        )
    }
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

fn read_f32(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    buf.copy_to_host_async(&mut bytes, stream).unwrap();
    stream.sync().unwrap();
    common::bytes_as_f32(&bytes)
}

fn read_bytes(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<u8> {
    let mut bytes = vec![0u8; n];
    buf.copy_to_host_async(&mut bytes, stream).unwrap();
    stream.sync().unwrap();
    bytes
}

fn check_tail(label: &str, buf: &DeviceBuf, used_bytes: usize, stream: &CudaStream) {
    let all = read_bytes(buf, buf.bytes(), stream);
    if let Some(pos) = all[used_bytes..].iter().position(|&b| b != POISON) {
        let at = used_bytes + pos;
        panic!(
            "{label}: trailing canary corrupted at byte {at} (0x{:02x})",
            all[at]
        );
    }
}

fn check_close(label: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len(), "{label}: length");
    let mut ref_max = 0.0f32;
    let mut max_err = 0.0f32;
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            g.is_finite() && e.is_finite(),
            "{label}: non-finite at {i}: got={g} exp={e}"
        );
        let ae = e.abs();
        if ae > ref_max {
            ref_max = ae;
        }
        let d = (g - e).abs();
        if d > max_err {
            max_err = d;
        }
    }
    assert!(
        ref_max > 1e-4,
        "{label}: reference is trivially small max_abs={ref_max}"
    );
    let tol = 1e-4 * ref_max.max(1.0);
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err} tol={tol} ref_max={ref_max}"
    );
}

fn check_bits(label: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len(), "{label}: length");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "{label}: bit mismatch at {i}: got={g} exp={e}"
        );
    }
}

struct Inputs {
    h_init: Vec<f32>,
    gated_raw: Vec<f32>,
    gated_normed: Vec<f32>,
    conv_w: Vec<u16>,
    hist_init: Vec<Vec<f32>>,
}

fn next_f(rng: &mut u64, amp: f32) -> f32 {
    *rng = rng
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (((*rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * amp
}

fn build_inputs(batch: usize, total_rows: usize) -> Inputs {
    let mut rng = 0x51ed_0a7c_4e11_0001u64;
    let h_init = (0..total_rows * C_DIM)
        .map(|_| next_f(&mut rng, 2.0))
        .collect();
    let gated_raw = (0..total_rows * C_DIM)
        .map(|_| next_f(&mut rng, 1.0))
        .collect();
    let gated_normed = (0..total_rows * C_DIM)
        .map(|_| next_f(&mut rng, 1.5))
        .collect();
    let conv_w = (0..C_DIM * 4)
        .map(|_| f32_to_f16(next_f(&mut rng, 1.0)))
        .collect();
    let hist_init = (0..batch)
        .map(|_| (0..HIST_ELEMS).map(|_| next_f(&mut rng, 1.0)).collect())
        .collect();
    Inputs {
        h_init,
        gated_raw,
        gated_normed,
        conv_w,
        hist_init,
    }
}

fn make_lanes(depths: &[usize]) -> (Vec<BarbatosPackedLaneDesc>, usize) {
    let mut lanes = Vec::with_capacity(depths.len());
    let mut row = 0usize;
    for &depth in depths {
        let row_len = 1 + depth;
        assert!((1..=4).contains(&row_len), "depth out of range");
        lanes.push(BarbatosPackedLaneDesc {
            row_start: row as i32,
            row_len: row_len as i32,
            snap_base: 0,
            _pad: 0,
        });
        row += row_len;
    }
    (lanes, row)
}

// Mirrors the packed commit contract for the independent serial reference: only strict
// partial acceptance (0 < keep_len < row_len with snap_idx < max_snaps) rolls history back;
// zero-draft lanes (keep_len <= 0, row_len == 1) and full-accept lanes are no-ops and keep
// the history produced by processing the lane's full row_len.
fn reference_hist_tokens(row_len: usize, keep_len: i32, max_snaps: usize) -> usize {
    if keep_len > 0 && (keep_len as usize) < row_len {
        let snap_idx = (keep_len as usize) - 1;
        if snap_idx < max_snaps {
            return keep_len as usize;
        }
    }
    row_len
}

struct CaseBuffers {
    h_inout: DeviceBuf,
    gated_raw: DeviceBuf,
    gated_normed: DeviceBuf,
    conv_w: DeviceBuf,
    hist: Vec<DeviceBuf>,
    hist_ptrs: DeviceBuf,
    hist_snaps: DeviceBuf,
    lane_descs: DeviceBuf,
    keep_lens: DeviceBuf,
}

fn alloc_case(
    inputs: &Inputs,
    batch: usize,
    total_rows: usize,
    stream: &CudaStream,
) -> CaseBuffers {
    let h_inout = DeviceBuf::alloc(total_rows * C_DIM * 4 + TAIL_BYTES).unwrap();
    let mut gated_raw = DeviceBuf::alloc(total_rows * C_DIM * 4).unwrap();
    let mut gated_normed = DeviceBuf::alloc(total_rows * C_DIM * 4).unwrap();
    let mut conv_w = DeviceBuf::alloc(C_DIM * 4 * 2).unwrap();
    let hist: Vec<DeviceBuf> = (0..batch)
        .map(|_| DeviceBuf::alloc(HIST_ELEMS * 4 + TAIL_BYTES).unwrap())
        .collect();
    let mut hist_ptrs = DeviceBuf::alloc(batch * 8).unwrap();
    let hist_snaps = DeviceBuf::alloc(batch * MAX_SNAPS * HIST_ELEMS * 4 + TAIL_BYTES).unwrap();
    let lane_descs = DeviceBuf::alloc(batch * 16).unwrap();
    let keep_lens = DeviceBuf::alloc(batch * 4).unwrap();

    gated_raw
        .copy_from_host_async(common::f32_as_bytes(&inputs.gated_raw), stream)
        .unwrap();
    gated_normed
        .copy_from_host_async(common::f32_as_bytes(&inputs.gated_normed), stream)
        .unwrap();
    conv_w
        .copy_from_host_async(u16_as_bytes(&inputs.conv_w), stream)
        .unwrap();
    let hist_addrs: Vec<u64> = hist.iter().map(|b| b.device_addr()).collect();
    hist_ptrs
        .copy_from_host_async(u64_as_bytes(&hist_addrs), stream)
        .unwrap();
    stream.sync().unwrap();

    CaseBuffers {
        h_inout,
        gated_raw,
        gated_normed,
        conv_w,
        hist,
        hist_ptrs,
        hist_snaps,
        lane_descs,
        keep_lens,
    }
}

fn upload_descs(
    cb: &mut CaseBuffers,
    lanes: &[BarbatosPackedLaneDesc],
    keeps: &[i32],
    stream: &CudaStream,
) {
    cb.lane_descs
        .copy_from_host_async(lane_desc_as_bytes(lanes), stream)
        .unwrap();
    cb.keep_lens
        .copy_from_host_async(i32_as_bytes(keeps), stream)
        .unwrap();
    stream.sync().unwrap();
}

fn reset_case_state(cb: &mut CaseBuffers, inputs: &Inputs, stream: &CudaStream) {
    let max_bytes = [
        cb.h_inout.bytes(),
        cb.hist.iter().map(|b| b.bytes()).max().unwrap_or(0),
        cb.hist_snaps.bytes(),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let poison = vec![POISON; max_bytes];
    let h_len = cb.h_inout.bytes();
    cb.h_inout
        .copy_from_host_async(&poison[..h_len], stream)
        .unwrap();
    for b in cb.hist.iter_mut() {
        let n = b.bytes();
        b.copy_from_host_async(&poison[..n], stream).unwrap();
    }
    let snaps_len = cb.hist_snaps.bytes();
    cb.hist_snaps
        .copy_from_host_async(&poison[..snaps_len], stream)
        .unwrap();
    stream.sync().unwrap();

    cb.h_inout
        .copy_from_host_async(common::f32_as_bytes(&inputs.h_init), stream)
        .unwrap();
    for (bi, b) in cb.hist.iter_mut().enumerate() {
        b.copy_from_host_async(common::f32_as_bytes(&inputs.hist_init[bi]), stream)
            .unwrap();
    }
    stream.sync().unwrap();
}

fn call_packed_kernels(
    cb: &mut CaseBuffers,
    batch: usize,
    total_rows: usize,
    use_snaps: bool,
    stream: &CudaStream,
) {
    let conv_snaps_ptr: *mut f32 = if use_snaps {
        cb.hist_snaps.as_mut_ptr() as *mut f32
    } else {
        std::ptr::null_mut()
    };
    let commit_snaps_ptr: *const f32 = cb.hist_snaps.as_ptr() as *const f32;

    let rc = unsafe {
        call_packed_conv(
            cb.h_inout.as_mut_ptr() as *mut f32,
            cb.gated_raw.as_ptr() as *const f32,
            cb.gated_normed.as_ptr() as *const f32,
            cb.conv_w.as_ptr() as *const u16,
            cb.hist_ptrs.as_ptr() as *const u64,
            conv_snaps_ptr,
            cb.lane_descs.as_ptr() as *const BarbatosPackedLaneDesc,
            batch as i32,
            total_rows as i32,
            MAX_SNAPS as i32,
            C_DIM as i32,
            stream.raw(),
        )
    };
    check(rc).unwrap();
    let rc = unsafe {
        call_packed_commit(
            cb.hist_ptrs.as_ptr() as *const u64,
            commit_snaps_ptr,
            cb.keep_lens.as_ptr() as *const i32,
            cb.lane_descs.as_ptr() as *const BarbatosPackedLaneDesc,
            batch as i32,
            MAX_SNAPS as i32,
            HIST_ELEMS as i32,
            stream.raw(),
        )
    };
    check(rc).unwrap();
}

struct CaseResult {
    h: Vec<f32>,
    hist: Vec<Vec<f32>>,
    snaps: Vec<u8>,
}

fn collect_outputs(
    cb: &CaseBuffers,
    total_rows: usize,
    batch: usize,
    stream: &CudaStream,
) -> CaseResult {
    let h = read_f32(&cb.h_inout, total_rows * C_DIM, stream);
    let hist = (0..batch)
        .map(|bi| read_f32(&cb.hist[bi], HIST_ELEMS, stream))
        .collect();
    let snaps = read_bytes(&cb.hist_snaps, cb.hist_snaps.bytes(), stream);
    CaseResult { h, hist, snaps }
}

#[allow(clippy::too_many_arguments)]
fn verify_outputs(
    label: &str,
    cb: &CaseBuffers,
    got: &CaseResult,
    ref_h: &[f32],
    ref_hist: &[Vec<f32>],
    total_rows: usize,
    batch: usize,
    use_snaps: bool,
    stream: &CudaStream,
) {
    check_close(&format!("{label} h"), &got.h, ref_h);
    check_tail(
        &format!("{label} h"),
        &cb.h_inout,
        total_rows * C_DIM * 4,
        stream,
    );
    for bi in 0..batch {
        check_close(&format!("{label} hist[{bi}]"), &got.hist[bi], &ref_hist[bi]);
        check_tail(
            &format!("{label} hist[{bi}]"),
            &cb.hist[bi],
            HIST_ELEMS * 4,
            stream,
        );
    }
    check_tail(
        &format!("{label} snaps"),
        &cb.hist_snaps,
        batch * MAX_SNAPS * HIST_ELEMS * 4,
        stream,
    );
    if !use_snaps {
        assert!(
            got.snaps.iter().all(|&b| b == POISON),
            "{label}: snapshots buffer modified while hist_snaps_all was null"
        );
    }
}

fn compute_reference(
    inputs: &Inputs,
    lanes: &[BarbatosPackedLaneDesc],
    keeps: &[i32],
    total_rows: usize,
    stream: &CudaStream,
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let batch = lanes.len();
    let mut d_h = DeviceBuf::alloc(total_rows * C_DIM * 4).unwrap();
    let mut d_raw = DeviceBuf::alloc(total_rows * C_DIM * 4).unwrap();
    let mut d_norm = DeviceBuf::alloc(total_rows * C_DIM * 4).unwrap();
    let mut d_cw = DeviceBuf::alloc(C_DIM * 4 * 2).unwrap();
    d_h.copy_from_host_async(common::f32_as_bytes(&inputs.h_init), stream)
        .unwrap();
    d_raw
        .copy_from_host_async(common::f32_as_bytes(&inputs.gated_raw), stream)
        .unwrap();
    d_norm
        .copy_from_host_async(common::f32_as_bytes(&inputs.gated_normed), stream)
        .unwrap();
    d_cw.copy_from_host_async(u16_as_bytes(&inputs.conv_w), stream)
        .unwrap();
    let mut d_hist: Vec<DeviceBuf> = (0..batch)
        .map(|bi| {
            let mut b = DeviceBuf::alloc(HIST_ELEMS * 4).unwrap();
            b.copy_from_host_async(common::f32_as_bytes(&inputs.hist_init[bi]), stream)
                .unwrap();
            b
        })
        .collect();
    stream.sync().unwrap();

    // Full-row serial reference for h_inout (all lane rows, initial histories).
    for bi in 0..batch {
        let row_start = lanes[bi].row_start as usize;
        let row_len = lanes[bi].row_len as usize;
        let rc = unsafe {
            ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
                (d_h.as_mut_ptr() as *mut f32).add(row_start * C_DIM),
                (d_raw.as_ptr() as *const f32).add(row_start * C_DIM),
                (d_norm.as_ptr() as *const f32).add(row_start * C_DIM),
                d_cw.as_ptr() as *const u16,
                d_hist[bi].as_mut_ptr() as *mut f32,
                row_len as i32,
                C_DIM as i32,
                stream.raw(),
            )
        };
        check(rc).unwrap();
    }
    stream.sync().unwrap();
    let ref_h = read_f32(&d_h, total_rows * C_DIM, stream);

    // Post-rollback history reference: reset to initial histories, then re-run each lane
    // serially for only the effective committed token count.
    for (bi, b) in d_hist.iter_mut().enumerate() {
        b.copy_from_host_async(common::f32_as_bytes(&inputs.hist_init[bi]), stream)
            .unwrap();
    }
    let mut d_scratch = DeviceBuf::alloc(total_rows * C_DIM * 4).unwrap();
    d_scratch.zero_async(stream).unwrap();
    stream.sync().unwrap();
    for bi in 0..batch {
        let row_start = lanes[bi].row_start as usize;
        let row_len = lanes[bi].row_len as usize;
        let eff = reference_hist_tokens(row_len, keeps[bi], MAX_SNAPS);
        if eff > 0 {
            let rc = unsafe {
                ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
                    (d_scratch.as_mut_ptr() as *mut f32).add(row_start * C_DIM),
                    (d_raw.as_ptr() as *const f32).add(row_start * C_DIM),
                    (d_norm.as_ptr() as *const f32).add(row_start * C_DIM),
                    d_cw.as_ptr() as *const u16,
                    d_hist[bi].as_mut_ptr() as *mut f32,
                    eff as i32,
                    C_DIM as i32,
                    stream.raw(),
                )
            };
            check(rc).unwrap();
        }
    }
    stream.sync().unwrap();
    let ref_hist = d_hist
        .iter()
        .map(|b| read_f32(b, HIST_ELEMS, stream))
        .collect();
    (ref_h, ref_hist)
}

fn run_case(name: &str, depths: &[usize], keeps: &[i32], stream: &CudaStream) {
    let batch = depths.len();
    assert_eq!(keeps.len(), batch, "{name}: keep_lens length");
    let (lanes, total_rows) = make_lanes(depths);
    let use_snaps = total_rows > batch;
    assert!(
        total_rows <= MAX_TOTAL_ROWS,
        "{name}: total_rows={total_rows} exceeds packed limit"
    );
    let inputs = build_inputs(batch, total_rows);
    let (ref_h, ref_hist) = compute_reference(&inputs, &lanes, keeps, total_rows, stream);
    let mut cb = alloc_case(&inputs, batch, total_rows, stream);

    // Eager execution.
    upload_descs(&mut cb, &lanes, keeps, stream);
    reset_case_state(&mut cb, &inputs, stream);
    call_packed_kernels(&mut cb, batch, total_rows, use_snaps, stream);
    stream.sync().unwrap();
    let eager = collect_outputs(&cb, total_rows, batch, stream);
    verify_outputs(
        &format!("{name} eager"),
        &cb,
        &eager,
        &ref_h,
        &ref_hist,
        total_rows,
        batch,
        use_snaps,
        stream,
    );

    // CUDA Graph capture + replay.
    reset_case_state(&mut cb, &inputs, stream);
    stream.sync().unwrap();
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    call_packed_kernels(&mut cb, batch, total_rows, use_snaps, stream);
    let graph = guard.finish().unwrap();
    reset_case_state(&mut cb, &inputs, stream);
    graph.launch(stream).unwrap();
    stream.sync().unwrap();
    let replay = collect_outputs(&cb, total_rows, batch, stream);
    verify_outputs(
        &format!("{name} replay"),
        &cb,
        &replay,
        &ref_h,
        &ref_hist,
        total_rows,
        batch,
        use_snaps,
        stream,
    );
    check_bits(&format!("{name} h replay vs eager"), &replay.h, &eager.h);
    for bi in 0..batch {
        check_bits(
            &format!("{name} hist[{bi}] replay vs eager"),
            &replay.hist[bi],
            &eager.hist[bi],
        );
    }
    assert_eq!(
        replay.snaps, eager.snaps,
        "{name}: snapshot bytes replay vs eager"
    );
    eprintln!("PASS packed_ple case={name} eager+replay");
}

fn run_swapped_graph(stream: &CudaStream) {
    let batch = MAX_BATCH;
    let depths_a: Vec<usize> = (0..batch).map(|i| i % 2).collect(); // [0, 1] * 8
    let mut depths_b = vec![1usize; 8];
    depths_b.extend_from_slice(&[0usize; 8]); // [1]*8 + [0]*8
    let (lanes_a, total_a) = make_lanes(&depths_a);
    let (lanes_b, total_b) = make_lanes(&depths_b);
    assert_eq!(total_a, 24);
    assert_eq!(total_b, 24);

    let keeps_a: Vec<i32> = depths_a
        .iter()
        .map(|&d| if d == 0 { 0 } else { 1 + (d % 2) as i32 })
        .collect();
    let keeps_b: Vec<i32> = depths_b
        .iter()
        .enumerate()
        .map(|(i, &d)| {
            if d == 0 {
                if i % 2 == 0 {
                    0
                } else {
                    1
                }
            } else if i % 2 == 0 {
                1
            } else {
                2
            }
        })
        .collect();

    let inputs = build_inputs(batch, total_a);
    let (ref_h, ref_hist) = compute_reference(&inputs, &lanes_b, &keeps_b, total_b, stream);
    let mut cb = alloc_case(&inputs, batch, total_a, stream);
    let use_snaps = true;

    // Capture ONE graph using placement A; descriptors are loaded from device memory at run time.
    upload_descs(&mut cb, &lanes_a, &keeps_a, stream);
    reset_case_state(&mut cb, &inputs, stream);
    stream.sync().unwrap();
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    call_packed_kernels(&mut cb, batch, total_a, use_snaps, stream);
    let graph = guard.finish().unwrap();

    // Eager placement B on fresh state.
    reset_case_state(&mut cb, &inputs, stream);
    upload_descs(&mut cb, &lanes_b, &keeps_b, stream);
    call_packed_kernels(&mut cb, batch, total_a, use_snaps, stream);
    stream.sync().unwrap();
    let eager_b = collect_outputs(&cb, total_a, batch, stream);
    verify_outputs(
        "swapped_graph eagerB",
        &cb,
        &eager_b,
        &ref_h,
        &ref_hist,
        total_a,
        batch,
        use_snaps,
        stream,
    );

    // Reset outputs & histories, overwrite the SAME lane descriptor/keep buffers with placement
    // B WITHOUT recapturing, replay the SAME graph, and require bit-exact equality vs eager B.
    reset_case_state(&mut cb, &inputs, stream);
    upload_descs(&mut cb, &lanes_b, &keeps_b, stream);
    graph.launch(stream).unwrap();
    stream.sync().unwrap();
    let replay_b = collect_outputs(&cb, total_a, batch, stream);
    verify_outputs(
        "swapped_graph replayB",
        &cb,
        &replay_b,
        &ref_h,
        &ref_hist,
        total_a,
        batch,
        use_snaps,
        stream,
    );
    check_bits("swapped_graph h replayB vs eagerB", &replay_b.h, &eager_b.h);
    for bi in 0..batch {
        check_bits(
            &format!("swapped_graph hist[{bi}] replayB vs eagerB"),
            &replay_b.hist[bi],
            &eager_b.hist[bi],
        );
    }
    assert_eq!(
        replay_b.snaps, eager_b.snaps,
        "swapped_graph: snapshot bytes replayB vs eagerB"
    );
    eprintln!("PASS packed_ple case=swapped_graph eager+replay");
}

fn check_invalid_args(stream: &CudaStream) {
    let batch = MAX_BATCH;
    let total_rows = batch;
    let c_dim = 64usize;
    let hist_elems = c_dim * 9;
    let mut h = DeviceBuf::alloc(total_rows * c_dim * 4).unwrap();
    let mut raw = DeviceBuf::alloc(total_rows * c_dim * 4).unwrap();
    let mut norm = DeviceBuf::alloc(total_rows * c_dim * 4).unwrap();
    let mut cw = DeviceBuf::alloc(c_dim * 4 * 2).unwrap();
    let hist = DeviceBuf::alloc(batch * hist_elems * 4).unwrap();
    let mut hist_ptrs = DeviceBuf::alloc(batch * 8).unwrap();
    let mut snaps = DeviceBuf::alloc(batch * MAX_SNAPS * hist_elems * 4).unwrap();
    let mut lanes_dev = DeviceBuf::alloc(batch * 16).unwrap();
    let mut keep_dev = DeviceBuf::alloc(batch * 4).unwrap();
    let ptrs: Vec<u64> = (0..batch)
        .map(|bi| hist.device_addr() + (bi * hist_elems * 4) as u64)
        .collect();
    hist_ptrs
        .copy_from_host_async(u64_as_bytes(&ptrs), stream)
        .unwrap();
    let valid_lanes = vec![
        BarbatosPackedLaneDesc {
            row_start: 0,
            row_len: 1,
            snap_base: 0,
            _pad: 0,
        };
        batch
    ];
    lanes_dev
        .copy_from_host_async(lane_desc_as_bytes(&valid_lanes), stream)
        .unwrap();
    let keeps = vec![0i32; batch];
    keep_dev
        .copy_from_host_async(i32_as_bytes(&keeps), stream)
        .unwrap();
    h.zero_async(stream).unwrap();
    raw.zero_async(stream).unwrap();
    norm.zero_async(stream).unwrap();
    cw.zero_async(stream).unwrap();
    snaps.zero_async(stream).unwrap();
    stream.sync().unwrap();

    let h_ptr = h.as_mut_ptr() as *mut f32;
    let raw_ptr = raw.as_ptr() as *const f32;
    let norm_ptr = norm.as_ptr() as *const f32;
    let cw_ptr = cw.as_ptr() as *const u16;
    let hp_ptr = hist_ptrs.as_ptr() as *const u64;
    let snaps_ptr = snaps.as_mut_ptr() as *mut f32;
    let lanes_ptr = lanes_dev.as_ptr() as *const BarbatosPackedLaneDesc;
    let keep_ptr = keep_dev.as_ptr() as *const i32;

    let conv_rc = |b: i32,
                   tr: i32,
                   ms: i32,
                   c: i32,
                   h_in: *mut f32,
                   raw_in: *const f32,
                   norm_in: *const f32,
                   cw_in: *const u16,
                   hp: *const u64,
                   sp: *mut f32,
                   ld: *const BarbatosPackedLaneDesc|
     -> i32 {
        unsafe {
            call_packed_conv(
                h_in,
                raw_in,
                norm_in,
                cw_in,
                hp,
                sp,
                ld,
                b,
                tr,
                ms,
                c,
                stream.raw(),
            )
        }
    };
    let commit_rc = |b: i32,
                     ms: i32,
                     elems: i32,
                     pp: *const u64,
                     sp: *const f32,
                     kp: *const i32,
                     ld: *const BarbatosPackedLaneDesc|
     -> i32 {
        unsafe { call_packed_commit(pp, sp, kp, ld, b, ms, elems, stream.raw()) }
    };

    for &bad in &[0i32, 17, -1] {
        assert_eq!(
            conv_rc(
                bad,
                total_rows as i32,
                MAX_SNAPS as i32,
                c_dim as i32,
                h_ptr,
                raw_ptr,
                norm_ptr,
                cw_ptr,
                hp_ptr,
                snaps_ptr,
                lanes_ptr,
            ),
            CUDA_ERROR_INVALID_VALUE,
            "conv must reject batch={bad}"
        );
        assert_eq!(
            commit_rc(
                bad,
                MAX_SNAPS as i32,
                hist_elems as i32,
                hp_ptr,
                snaps_ptr as *const f32,
                keep_ptr,
                lanes_ptr,
            ),
            CUDA_ERROR_INVALID_VALUE,
            "commit must reject batch={bad}"
        );
    }
    for &bad in &[15i32, 25] {
        assert_eq!(
            conv_rc(
                batch as i32,
                bad,
                MAX_SNAPS as i32,
                c_dim as i32,
                h_ptr,
                raw_ptr,
                norm_ptr,
                cw_ptr,
                hp_ptr,
                snaps_ptr,
                lanes_ptr,
            ),
            CUDA_ERROR_INVALID_VALUE,
            "conv must reject total_rows={bad}"
        );
    }
    for &bad in &[0i32, 4] {
        assert_eq!(
            conv_rc(
                batch as i32,
                total_rows as i32,
                bad,
                c_dim as i32,
                h_ptr,
                raw_ptr,
                norm_ptr,
                cw_ptr,
                hp_ptr,
                snaps_ptr,
                lanes_ptr,
            ),
            CUDA_ERROR_INVALID_VALUE,
            "conv must reject max_snaps={bad}"
        );
        assert_eq!(
            commit_rc(
                batch as i32,
                bad,
                hist_elems as i32,
                hp_ptr,
                snaps_ptr as *const f32,
                keep_ptr,
                lanes_ptr,
            ),
            CUDA_ERROR_INVALID_VALUE,
            "commit must reject max_snaps={bad}"
        );
    }
    for &bad in &[0i32, -3] {
        assert_eq!(
            conv_rc(
                batch as i32,
                total_rows as i32,
                MAX_SNAPS as i32,
                bad,
                h_ptr,
                raw_ptr,
                norm_ptr,
                cw_ptr,
                hp_ptr,
                snaps_ptr,
                lanes_ptr,
            ),
            CUDA_ERROR_INVALID_VALUE,
            "conv must reject C={bad}"
        );
        assert_eq!(
            commit_rc(
                batch as i32,
                MAX_SNAPS as i32,
                bad,
                hp_ptr,
                snaps_ptr as *const f32,
                keep_ptr,
                lanes_ptr,
            ),
            CUDA_ERROR_INVALID_VALUE,
            "commit must reject ple_step_elems={bad}"
        );
    }

    let null = std::ptr::null_mut::<f32>();
    let null_ro = std::ptr::null::<f32>();
    let null_u16 = std::ptr::null::<u16>();
    let null_u64 = std::ptr::null::<u64>();
    let null_i32 = std::ptr::null::<i32>();
    let null_lanes = std::ptr::null::<BarbatosPackedLaneDesc>();

    // Conv null-pointer rejections.
    assert_eq!(
        conv_rc(
            batch as i32,
            total_rows as i32,
            MAX_SNAPS as i32,
            c_dim as i32,
            null,
            raw_ptr,
            norm_ptr,
            cw_ptr,
            hp_ptr,
            snaps_ptr,
            lanes_ptr,
        ),
        CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        conv_rc(
            batch as i32,
            total_rows as i32,
            MAX_SNAPS as i32,
            c_dim as i32,
            h_ptr,
            null_ro,
            norm_ptr,
            cw_ptr,
            hp_ptr,
            snaps_ptr,
            lanes_ptr,
        ),
        CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        conv_rc(
            batch as i32,
            total_rows as i32,
            MAX_SNAPS as i32,
            c_dim as i32,
            h_ptr,
            raw_ptr,
            null_ro,
            cw_ptr,
            hp_ptr,
            snaps_ptr,
            lanes_ptr,
        ),
        CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        conv_rc(
            batch as i32,
            total_rows as i32,
            MAX_SNAPS as i32,
            c_dim as i32,
            h_ptr,
            raw_ptr,
            norm_ptr,
            null_u16,
            hp_ptr,
            snaps_ptr,
            lanes_ptr,
        ),
        CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        conv_rc(
            batch as i32,
            total_rows as i32,
            MAX_SNAPS as i32,
            c_dim as i32,
            h_ptr,
            raw_ptr,
            norm_ptr,
            cw_ptr,
            null_u64,
            snaps_ptr,
            lanes_ptr,
        ),
        CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        conv_rc(
            batch as i32,
            total_rows as i32,
            MAX_SNAPS as i32,
            c_dim as i32,
            h_ptr,
            raw_ptr,
            norm_ptr,
            cw_ptr,
            hp_ptr,
            snaps_ptr,
            null_lanes,
        ),
        CUDA_ERROR_INVALID_VALUE
    );
    // total_rows > batch requires a non-null snapshots buffer.
    assert_eq!(
        conv_rc(
            batch as i32,
            24,
            MAX_SNAPS as i32,
            c_dim as i32,
            h_ptr,
            raw_ptr,
            norm_ptr,
            cw_ptr,
            hp_ptr,
            null,
            lanes_ptr,
        ),
        CUDA_ERROR_INVALID_VALUE
    );

    // Commit null-pointer rejections.
    assert_eq!(
        commit_rc(
            batch as i32,
            MAX_SNAPS as i32,
            hist_elems as i32,
            null_u64,
            snaps_ptr as *const f32,
            keep_ptr,
            lanes_ptr,
        ),
        CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        commit_rc(
            batch as i32,
            MAX_SNAPS as i32,
            hist_elems as i32,
            hp_ptr,
            null_ro,
            keep_ptr,
            lanes_ptr,
        ),
        CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        commit_rc(
            batch as i32,
            MAX_SNAPS as i32,
            hist_elems as i32,
            hp_ptr,
            snaps_ptr as *const f32,
            null_i32,
            lanes_ptr,
        ),
        CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        commit_rc(
            batch as i32,
            MAX_SNAPS as i32,
            hist_elems as i32,
            hp_ptr,
            snaps_ptr as *const f32,
            keep_ptr,
            null_lanes,
        ),
        CUDA_ERROR_INVALID_VALUE
    );
    stream.sync().unwrap();
}

// Defensive malformed-descriptor guard: a bad row_start/row_len must skip the lane without
// writing h_inout or hist and without failing (still signals PDL dependents).
fn check_desc_guard(stream: &CudaStream) {
    let c_dim = 64usize;
    let hist_elems = c_dim * 9;
    let total_rows = 1usize;
    let batch = 1usize;
    let mut h = DeviceBuf::alloc(total_rows * c_dim * 4).unwrap();
    let mut hist = DeviceBuf::alloc(hist_elems * 4).unwrap();
    let mut raw = DeviceBuf::alloc(total_rows * c_dim * 4).unwrap();
    let mut norm = DeviceBuf::alloc(total_rows * c_dim * 4).unwrap();
    let mut cw = DeviceBuf::alloc(c_dim * 4 * 2).unwrap();
    let mut hist_ptrs = DeviceBuf::alloc(8).unwrap();
    let mut lanes_dev = DeviceBuf::alloc(16).unwrap();
    let ptr_bytes = hist.device_addr().to_le_bytes();
    hist_ptrs.copy_from_host_async(&ptr_bytes, stream).unwrap();
    raw.zero_async(stream).unwrap();
    norm.zero_async(stream).unwrap();
    cw.zero_async(stream).unwrap();

    let bad_descs = [
        BarbatosPackedLaneDesc {
            row_start: -1,
            row_len: 1,
            snap_base: 0,
            _pad: 0,
        },
        BarbatosPackedLaneDesc {
            row_start: 0,
            row_len: 0,
            snap_base: 0,
            _pad: 0,
        },
        BarbatosPackedLaneDesc {
            row_start: 0,
            row_len: 5,
            snap_base: 0,
            _pad: 0,
        },
        BarbatosPackedLaneDesc {
            row_start: 1,
            row_len: 1,
            snap_base: 0,
            _pad: 0,
        },
    ];
    for (i, desc) in bad_descs.iter().enumerate() {
        let poison = vec![POISON; h.bytes()];
        h.copy_from_host_async(&poison, stream).unwrap();
        let hist_poison = vec![POISON; hist.bytes()];
        hist.copy_from_host_async(&hist_poison, stream).unwrap();
        lanes_dev
            .copy_from_host_async(lane_desc_as_bytes(&[*desc]), stream)
            .unwrap();
        stream.sync().unwrap();
        let rc = unsafe {
            call_packed_conv(
                h.as_mut_ptr() as *mut f32,
                raw.as_ptr() as *const f32,
                norm.as_ptr() as *const f32,
                cw.as_ptr() as *const u16,
                hist_ptrs.as_ptr() as *const u64,
                std::ptr::null_mut(),
                lanes_dev.as_ptr() as *const BarbatosPackedLaneDesc,
                batch as i32,
                total_rows as i32,
                1,
                c_dim as i32,
                stream.raw(),
            )
        };
        assert_eq!(
            rc, 0,
            "guard desc {i}: valid entry must skip malformed lane"
        );
        stream.sync().unwrap();
        let hb = read_bytes(&h, h.bytes(), stream);
        assert!(
            hb.iter().all(|&b| b == POISON),
            "guard desc {i}: h_inout was written"
        );
        let histb = read_bytes(&hist, hist.bytes(), stream);
        assert!(
            histb.iter().all(|&b| b == POISON),
            "guard desc {i}: hist was written"
        );
    }
}

#[test]
#[ignore = "requires CUDA GPU (wide packed PLE parity test)"]
fn wide_verify_packed_ple_parity() {
    assert!(device_count().unwrap_or(0) > 0, "no CUDA device available");
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    // (a) 16+8 alternating placements: depths [0,1]*8, total_rows=24, mixed keep_lens.
    let depths_a: Vec<usize> = (0..MAX_BATCH).map(|i| i % 2).collect();
    let mut j = 0usize;
    let keeps_a: Vec<i32> = depths_a
        .iter()
        .map(|&d| {
            if d == 0 {
                0
            } else {
                let k = if j.is_multiple_of(2) { 1 } else { 2 };
                j += 1;
                k
            }
        })
        .collect();
    run_case("alt16p8", &depths_a, &keeps_a, &stream);

    // (b) 16+8 front-loaded placement: depths [1]*8 + [0]*8, total_rows=24.
    let mut depths_b = vec![1usize; 8];
    depths_b.extend_from_slice(&[0usize; 8]);
    let keeps_b: Vec<i32> = (0..MAX_BATCH)
        .map(|i| {
            if i < 8 {
                if i % 2 == 0 {
                    1
                } else {
                    2
                }
            } else if i % 2 == 0 {
                0
            } else {
                1
            }
        })
        .collect();
    run_case("front16p8", &depths_b, &keeps_b, &stream);

    // (c) Mixed depths: batch=12, total_rows=24, partial rollback keep=1,2,3 and full keep=4.
    let depths_c = [0usize, 1, 2, 3, 0, 1, 2, 3, 0, 0, 0, 0];
    let keeps_c = [0i32, 1, 2, 3, 1, 2, 3, 4, 0, 1, 0, 1];
    run_case("mixed24", &depths_c, &keeps_c, &stream);

    // (d) All-zero plain: depths [0]*16, total_rows=16, hist_snaps_all = null.
    let depths_d = [0usize; MAX_BATCH];
    let keeps_d = [0i32; MAX_BATCH];
    run_case("plain16", &depths_d, &keeps_d, &stream);

    // Swapped-placement graph invariance proof.
    run_swapped_graph(&stream);

    check_invalid_args(&stream);
    check_desc_guard(&stream);
}
