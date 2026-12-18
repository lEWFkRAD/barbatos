#![cfg(target_os = "linux")]
// Wide end-to-end parity test for the packed-lane GDN speculative pipeline:
//   conv_snap -> recurrence_log -> spec_accept -> ssm_commit -> conv_commit
// Exercises eager execution, CUDA graph capture/replay, a swapped-placement
// graph replay (alt16p8 capture -> front16p8 contents, no recapture), trailing
// canaries, and invalid-argument rejection for all five entry points.
mod common;

use barbatos_cuda_sys::ffi::{
    barbatos_qwen4_gdn_commit_packed_all_f32, barbatos_qwen4_gdn_conv1d_silu_packed_snap_f32,
    barbatos_qwen4_gdn_conv_commit_packed_all_f32, barbatos_qwen4_gdn_recurrence_packed_log_f32,
    barbatos_qwen4_spec_accept_packed_i32, BarbatosPackedLaneDesc,
};
use barbatos_cuda_sys::*;
use std::ffi::c_void;

const NK: usize = 2;
const NV: usize = 4;
const HD: usize = 128;
const CONV_DIM: usize = (NK * 2 + NV) * HD; // 1024
const CONV_ELEMS: usize = CONV_DIM * 3; // 3072
const SSM_ELEMS: usize = NV * HD * HD; // 65536
const N_LIN: usize = 2;
const MAX_BATCH: usize = 16;
const MAX_ROWS: usize = 24;
const MAX_SNAPS: usize = 18;
const LOG_K_ELEMS: usize = NK * HD;
const LOG_V_ELEMS: usize = NV * HD;
const LOG_ROW_STRIDE: usize = LOG_K_ELEMS + LOG_V_ELEMS + 2 * NV;
const TAIL_BYTES: usize = 256;
const POISON: u8 = 0xff;

const QKV_BYTES: usize = N_LIN * MAX_ROWS * CONV_DIM * 4;
const CONV_SNAPS_BYTES: usize = N_LIN * MAX_SNAPS * CONV_ELEMS * 4;
const GDN_LOG_BYTES: usize = N_LIN * MAX_ROWS * LOG_ROW_STRIDE * 4;
const REC_OUT_BYTES: usize = N_LIN * MAX_ROWS * NV * HD * 4;
const KEEP_BYTES: usize = MAX_BATCH * 4;
const SSM_STATE_BYTES: usize = N_LIN * MAX_BATCH * SSM_ELEMS * 4;
const CONV_STATE_BYTES: usize = N_LIN * MAX_BATCH * CONV_ELEMS * 4;

struct Rng {
    s: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { s: seed }
    }
    fn next_u64(&mut self) -> u64 {
        self.s = self
            .s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.s
    }
    fn next_f(&mut self) -> f32 {
        let u = ((self.next_u64() >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        (u - 0.5) * 0.8
    }
}

struct Case {
    name: &'static str,
    batch: usize,
    depths: Vec<usize>,
    accept: Vec<usize>,
    seed: u64,
}

struct Inputs {
    descs: Vec<BarbatosPackedLaneDesc>,
    flat: Vec<i32>,
    sample: Vec<i32>,
    qkv_in: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
}

struct Pipe {
    d_qkv_in: DeviceBuf,
    d_conv_w: DeviceBuf,
    d_alpha: DeviceBuf,
    d_beta: DeviceBuf,
    d_ssm_a: DeviceBuf,
    d_dt: DeviceBuf,
    d_flat: DeviceBuf,
    d_sample: DeviceBuf,
    d_lane: DeviceBuf,
    d_ssm_ptrs: DeviceBuf,
    d_conv_ptrs: DeviceBuf,

    d_qkv_out: DeviceBuf,
    d_conv_snaps: DeviceBuf,
    d_gdn_log: DeviceBuf,
    d_rec_out: DeviceBuf,
    d_keep: DeviceBuf,
    d_ssm_states: DeviceBuf,
    d_conv_states: DeviceBuf,

    d_ref_ssm: DeviceBuf,
    d_ref_conv: DeviceBuf,
    d_ref_conv_out: DeviceBuf,
    d_ref_rec_out: DeviceBuf,

    init_ssm: Vec<f32>,
    init_conv: Vec<f32>,
}

struct Snapshot {
    qkv_out: Vec<f32>,
    conv_snaps: Vec<f32>,
    gdn_log: Vec<f32>,
    rec_out: Vec<f32>,
    keep: Vec<i32>,
    ssm_states: Vec<f32>,
    conv_states: Vec<f32>,
}

fn poison_bytes(buf: &mut DeviceBuf, bytes: usize, stream: &CudaStream) {
    assert!(bytes <= buf.bytes());
    check(unsafe {
        ffi::barbatos_cuda_memset_async(buf.as_mut_ptr(), POISON as i32, bytes, stream.raw())
    })
    .unwrap();
}

fn alloc_tail(logical: usize, stream: &CudaStream) -> DeviceBuf {
    let mut b = DeviceBuf::alloc(logical + TAIL_BYTES).unwrap();
    poison_bytes(&mut b, logical + TAIL_BYTES, stream);
    b
}

impl Pipe {
    fn new(stream: &CudaStream) -> Self {
        let mut rng = Rng::new(0x7061_636b_6564_6764);
        let conv_w: Vec<f32> = (0..CONV_DIM * 4).map(|_| rng.next_f() * 0.4).collect();
        let ssm_a: Vec<f32> = (0..NV).map(|_| -0.15 - rng.next_f().abs() * 0.4).collect();
        let dt: Vec<f32> = (0..NV).map(|_| rng.next_f() * 0.4).collect();
        let init_ssm: Vec<f32> = (0..N_LIN * MAX_BATCH * SSM_ELEMS)
            .map(|_| rng.next_f() * 0.08)
            .collect();
        let init_conv: Vec<f32> = (0..N_LIN * MAX_BATCH * CONV_ELEMS)
            .map(|_| rng.next_f() * 0.15)
            .collect();

        let mut d_conv_w = DeviceBuf::alloc(conv_w.len() * 4).unwrap();
        let mut d_ssm_a = DeviceBuf::alloc(ssm_a.len() * 4).unwrap();
        let mut d_dt = DeviceBuf::alloc(dt.len() * 4).unwrap();
        d_conv_w
            .copy_from_host_async(common::f32_as_bytes(&conv_w), stream)
            .unwrap();
        d_ssm_a
            .copy_from_host_async(common::f32_as_bytes(&ssm_a), stream)
            .unwrap();
        d_dt.copy_from_host_async(common::f32_as_bytes(&dt), stream)
            .unwrap();

        let pipe = Pipe {
            d_qkv_in: DeviceBuf::alloc(QKV_BYTES).unwrap(),
            d_conv_w,
            d_alpha: DeviceBuf::alloc(N_LIN * MAX_ROWS * NV * 4).unwrap(),
            d_beta: DeviceBuf::alloc(N_LIN * MAX_ROWS * NV * 4).unwrap(),
            d_ssm_a,
            d_dt,
            d_flat: DeviceBuf::alloc(MAX_ROWS * 4).unwrap(),
            d_sample: DeviceBuf::alloc(MAX_ROWS * 4).unwrap(),
            d_lane: DeviceBuf::alloc(MAX_BATCH * 16).unwrap(),
            d_ssm_ptrs: DeviceBuf::alloc(N_LIN * MAX_BATCH * 8).unwrap(),
            d_conv_ptrs: DeviceBuf::alloc(N_LIN * MAX_BATCH * 8).unwrap(),

            d_qkv_out: alloc_tail(QKV_BYTES, stream),
            d_conv_snaps: alloc_tail(CONV_SNAPS_BYTES, stream),
            d_gdn_log: alloc_tail(GDN_LOG_BYTES, stream),
            d_rec_out: alloc_tail(REC_OUT_BYTES, stream),
            d_keep: alloc_tail(KEEP_BYTES, stream),
            d_ssm_states: alloc_tail(SSM_STATE_BYTES, stream),
            d_conv_states: alloc_tail(CONV_STATE_BYTES, stream),

            d_ref_ssm: DeviceBuf::alloc(SSM_ELEMS * 4).unwrap(),
            d_ref_conv: DeviceBuf::alloc(CONV_ELEMS * 4).unwrap(),
            d_ref_conv_out: DeviceBuf::alloc(MAX_ROWS * CONV_DIM * 4).unwrap(),
            d_ref_rec_out: DeviceBuf::alloc(MAX_ROWS * NV * HD * 4).unwrap(),

            init_ssm,
            init_conv,
        };
        stream.sync().unwrap();
        pipe
    }

    fn total_device_bytes(&self) -> usize {
        self.d_qkv_in.bytes()
            + self.d_conv_w.bytes()
            + self.d_alpha.bytes()
            + self.d_beta.bytes()
            + self.d_ssm_a.bytes()
            + self.d_dt.bytes()
            + self.d_flat.bytes()
            + self.d_sample.bytes()
            + self.d_lane.bytes()
            + self.d_ssm_ptrs.bytes()
            + self.d_conv_ptrs.bytes()
            + self.d_qkv_out.bytes()
            + self.d_conv_snaps.bytes()
            + self.d_gdn_log.bytes()
            + self.d_rec_out.bytes()
            + self.d_keep.bytes()
            + self.d_ssm_states.bytes()
            + self.d_conv_states.bytes()
            + self.d_ref_ssm.bytes()
            + self.d_ref_conv.bytes()
            + self.d_ref_conv_out.bytes()
            + self.d_ref_rec_out.bytes()
    }
}

fn build_descs(depths: &[usize]) -> (Vec<BarbatosPackedLaneDesc>, usize, usize) {
    let mut descs = Vec::with_capacity(depths.len());
    let mut row = 0usize;
    let mut snap = 0usize;
    for &dep in depths {
        descs.push(BarbatosPackedLaneDesc {
            row_start: row as i32,
            row_len: (1 + dep) as i32,
            snap_base: snap as i32,
            _pad: 0,
        });
        row += 1 + dep;
        snap += dep;
    }
    (descs, row, snap)
}

fn build_inputs(case: &Case) -> (Inputs, usize, usize) {
    assert_eq!(case.depths.len(), case.batch);
    assert_eq!(case.accept.len(), case.batch);
    let (descs, total_rows, total_snaps) = build_descs(&case.depths);
    assert!(total_rows <= MAX_ROWS);
    assert!(total_snaps <= MAX_SNAPS);

    let mut flat = vec![0i32; MAX_ROWS];
    let mut sample = vec![0i32; MAX_ROWS];
    for (b, &dep) in case.depths.iter().enumerate() {
        let rs = descs[b].row_start as usize;
        flat[rs] = 1000 + b as i32;
        for i in 0..dep {
            let draft = 2000 + (b as i32) * 16 + i as i32;
            flat[rs + 1 + i] = draft;
            if i < case.accept[b] {
                sample[rs + i] = draft;
            } else if i == case.accept[b] {
                sample[rs + i] = if b % 2 == 0 { -1 } else { draft + 1 };
            } else {
                sample[rs + i] = draft + 1;
            }
        }
        sample[rs + dep] = 0;
    }

    let mut rng = Rng::new(case.seed ^ 0xa5a5_5a5a_0f0f_f0f0);
    let qkv_in: Vec<f32> = (0..N_LIN * MAX_ROWS * CONV_DIM)
        .map(|_| rng.next_f() * 0.7)
        .collect();
    let alpha: Vec<f32> = (0..N_LIN * MAX_ROWS * NV)
        .map(|_| rng.next_f() * 0.5)
        .collect();
    let beta: Vec<f32> = (0..N_LIN * MAX_ROWS * NV)
        .map(|_| rng.next_f() * 0.5)
        .collect();
    let inputs = Inputs {
        descs,
        flat,
        sample,
        qkv_in,
        alpha,
        beta,
    };
    (inputs, total_rows, total_snaps)
}

fn upload_u64(buf: &mut DeviceBuf, vals: &[u64], stream: &CudaStream) {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    buf.copy_from_host_async(&bytes, stream).unwrap();
}

fn upload_i32(buf: &mut DeviceBuf, vals: &[i32], stream: &CudaStream) {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    buf.copy_from_host_async(&bytes, stream).unwrap();
}

fn upload_descs(buf: &mut DeviceBuf, descs: &[BarbatosPackedLaneDesc], stream: &CudaStream) {
    let mut bytes = Vec::with_capacity(descs.len() * 16);
    for d in descs {
        bytes.extend_from_slice(&d.row_start.to_le_bytes());
        bytes.extend_from_slice(&d.row_len.to_le_bytes());
        bytes.extend_from_slice(&d.snap_base.to_le_bytes());
        bytes.extend_from_slice(&d._pad.to_le_bytes());
    }
    buf.copy_from_host_async(&bytes, stream).unwrap();
}

fn upload_ptr_arrays(pipe: &mut Pipe, batch: usize, stream: &CudaStream) {
    let mut ssm = vec![0u64; N_LIN * MAX_BATCH];
    let mut conv = vec![0u64; N_LIN * MAX_BATCH];
    let ssm_base = pipe.d_ssm_states.device_addr();
    let conv_base = pipe.d_conv_states.device_addr();
    for lin in 0..N_LIN {
        for b in 0..batch {
            let slot = lin * MAX_BATCH + b;
            let idx = lin * batch + b;
            ssm[idx] = ssm_base + (slot * SSM_ELEMS * 4) as u64;
            conv[idx] = conv_base + (slot * CONV_ELEMS * 4) as u64;
        }
    }
    upload_u64(&mut pipe.d_ssm_ptrs, &ssm, stream);
    upload_u64(&mut pipe.d_conv_ptrs, &conv, stream);
    stream.sync().unwrap();
}

fn upload_inputs(pipe: &mut Pipe, inputs: &Inputs, stream: &CudaStream) {
    upload_descs(&mut pipe.d_lane, &inputs.descs, stream);
    upload_i32(&mut pipe.d_flat, &inputs.flat, stream);
    upload_i32(&mut pipe.d_sample, &inputs.sample, stream);
    pipe.d_qkv_in
        .copy_from_host_async(common::f32_as_bytes(&inputs.qkv_in), stream)
        .unwrap();
    pipe.d_alpha
        .copy_from_host_async(common::f32_as_bytes(&inputs.alpha), stream)
        .unwrap();
    pipe.d_beta
        .copy_from_host_async(common::f32_as_bytes(&inputs.beta), stream)
        .unwrap();
    stream.sync().unwrap();
}

fn reset_states(pipe: &mut Pipe, stream: &CudaStream) {
    pipe.d_ssm_states
        .copy_from_host_async(common::f32_as_bytes(&pipe.init_ssm), stream)
        .unwrap();
    pipe.d_conv_states
        .copy_from_host_async(common::f32_as_bytes(&pipe.init_conv), stream)
        .unwrap();
    stream.sync().unwrap();
}

fn poison_outputs(pipe: &mut Pipe, stream: &CudaStream) {
    poison_bytes(&mut pipe.d_qkv_out, QKV_BYTES, stream);
    poison_bytes(&mut pipe.d_conv_snaps, CONV_SNAPS_BYTES, stream);
    poison_bytes(&mut pipe.d_gdn_log, GDN_LOG_BYTES, stream);
    poison_bytes(&mut pipe.d_rec_out, REC_OUT_BYTES, stream);
    poison_bytes(&mut pipe.d_keep, KEEP_BYTES, stream);
    stream.sync().unwrap();
}

fn launch_pipeline(
    pipe: &mut Pipe,
    batch: usize,
    total_rows: usize,
    total_snaps: usize,
    stream: &CudaStream,
) {
    let qkv_in_base = pipe.d_qkv_in.as_ptr() as *const f32;
    let conv_w = pipe.d_conv_w.as_ptr() as *const f32;
    let conv_ptrs_base = pipe.d_conv_ptrs.as_ptr() as *const u64;
    let conv_snaps_base = pipe.d_conv_snaps.as_mut_ptr() as *mut f32;
    let qkv_out_base = pipe.d_qkv_out.as_mut_ptr() as *mut f32;
    let descs = pipe.d_lane.as_ptr() as *const BarbatosPackedLaneDesc;
    let alpha_base = pipe.d_alpha.as_ptr() as *const f32;
    let beta_base = pipe.d_beta.as_ptr() as *const f32;
    let ssm_a = pipe.d_ssm_a.as_ptr() as *const f32;
    let dt = pipe.d_dt.as_ptr() as *const f32;
    let ssm_ptrs_base = pipe.d_ssm_ptrs.as_ptr() as *const u64;
    let log_base = pipe.d_gdn_log.as_mut_ptr() as *mut f32;
    let out_base = pipe.d_rec_out.as_mut_ptr() as *mut f32;
    let flat = pipe.d_flat.as_ptr() as *const i32;
    let sample = pipe.d_sample.as_ptr() as *const i32;
    let keep = pipe.d_keep.as_mut_ptr() as *mut i32;

    for lin in 0..N_LIN {
        let qkv_in = unsafe { qkv_in_base.add(lin * MAX_ROWS * CONV_DIM) };
        let qkv_out = unsafe { qkv_out_base.add(lin * MAX_ROWS * CONV_DIM) };
        let conv_ptrs = unsafe { conv_ptrs_base.add(lin * batch) };
        let snaps = if total_snaps > 0 {
            unsafe { conv_snaps_base.add(lin * total_snaps * CONV_ELEMS) }
        } else {
            std::ptr::null_mut()
        };
        check(unsafe {
            barbatos_qwen4_gdn_conv1d_silu_packed_snap_f32(
                qkv_in,
                conv_w,
                conv_ptrs,
                snaps,
                qkv_out,
                descs,
                batch as i32,
                total_rows as i32,
                total_snaps as i32,
                CONV_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();

        let alpha = unsafe { alpha_base.add(lin * MAX_ROWS * NV) };
        let beta = unsafe { beta_base.add(lin * MAX_ROWS * NV) };
        let ssm_ptrs = unsafe { ssm_ptrs_base.add(lin * batch) };
        let log = unsafe { log_base.add(lin * total_rows * LOG_ROW_STRIDE) };
        let out = unsafe { out_base.add(lin * MAX_ROWS * NV * HD) };
        check(unsafe {
            barbatos_qwen4_gdn_recurrence_packed_log_f32(
                qkv_out as *const f32,
                alpha,
                beta,
                ssm_a,
                dt,
                ssm_ptrs,
                log,
                out,
                descs,
                batch as i32,
                total_rows as i32,
                NK as i32,
                NV as i32,
                HD as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }

    check(unsafe {
        barbatos_qwen4_spec_accept_packed_i32(
            flat,
            sample,
            keep,
            descs,
            batch as i32,
            total_rows as i32,
            stream.raw(),
        )
    })
    .unwrap();
    check(unsafe {
        barbatos_qwen4_gdn_commit_packed_all_f32(
            ssm_ptrs_base,
            log_base as *const f32,
            keep as *const i32,
            descs,
            N_LIN as i32,
            batch as i32,
            total_rows as i32,
            NK as i32,
            NV as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let snaps_all = if total_snaps > 0 {
        conv_snaps_base as *const f32
    } else {
        std::ptr::null()
    };
    check(unsafe {
        barbatos_qwen4_gdn_conv_commit_packed_all_f32(
            conv_ptrs_base,
            snaps_all,
            keep as *const i32,
            descs,
            N_LIN as i32,
            batch as i32,
            total_snaps as i32,
            CONV_ELEMS as i32,
            stream.raw(),
        )
    })
    .unwrap();
}

fn read_checked_bytes(
    buf: &DeviceBuf,
    logical: usize,
    label: &str,
    stream: &CudaStream,
) -> Vec<u8> {
    assert_eq!(
        buf.bytes(),
        logical + TAIL_BYTES,
        "{label}: unexpected device buffer size"
    );
    let mut all = vec![0u8; buf.bytes()];
    buf.copy_to_host_async(&mut all, stream).unwrap();
    stream.sync().unwrap();
    if let Some(pos) = all[logical..].iter().position(|&b| b != POISON) {
        panic!(
            "{label}: trailing canary byte corrupted at offset {}/{} (0x{:02x})",
            logical + pos,
            logical + TAIL_BYTES,
            all[logical + pos]
        );
    }
    all.truncate(logical);
    all
}

fn read_snapshot(pipe: &Pipe, stream: &CudaStream) -> Snapshot {
    let qkv = read_checked_bytes(&pipe.d_qkv_out, QKV_BYTES, "qkv_out", stream);
    let snaps = read_checked_bytes(&pipe.d_conv_snaps, CONV_SNAPS_BYTES, "conv_snaps", stream);
    let log = read_checked_bytes(&pipe.d_gdn_log, GDN_LOG_BYTES, "gdn_log", stream);
    let rec = read_checked_bytes(&pipe.d_rec_out, REC_OUT_BYTES, "rec_out", stream);
    let keep = read_checked_bytes(&pipe.d_keep, KEEP_BYTES, "keep_lens", stream);
    let ssm = read_checked_bytes(&pipe.d_ssm_states, SSM_STATE_BYTES, "ssm_states", stream);
    let conv = read_checked_bytes(&pipe.d_conv_states, CONV_STATE_BYTES, "conv_states", stream);
    Snapshot {
        qkv_out: common::bytes_as_f32(&qkv),
        conv_snaps: common::bytes_as_f32(&snaps),
        gdn_log: common::bytes_as_f32(&log),
        rec_out: common::bytes_as_f32(&rec),
        keep: common::bytes_as_i32(&keep),
        ssm_states: common::bytes_as_f32(&ssm),
        conv_states: common::bytes_as_f32(&conv),
    }
}

fn check_bits(label: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "{label}: bit mismatch at {i}: got={g} exp={e}"
        );
    }
}

fn check_bits_i32(label: &str, got: &[i32], expected: &[i32]) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    assert_eq!(got, expected, "{label}: i32 mismatch");
}

fn check_near(label: &str, got: &[f32], reference: &[f32], rel_tol: f32) {
    assert_eq!(got.len(), reference.len(), "{label}: length mismatch");
    let mut ref_max = 0.0f32;
    let mut max_err = 0.0f32;
    for (i, (&g, &e)) in got.iter().zip(reference).enumerate() {
        assert!(
            g.is_finite() && e.is_finite(),
            "{label}: non-finite at {i}: got={g} ref={e}"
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
    let tol = rel_tol * ref_max.max(1.0);
    assert!(
        max_err < tol,
        "{label}: max_err={max_err} tol={tol} ref_max={ref_max}"
    );
}

fn compare_snapshots(label: &str, got: &Snapshot, expected: &Snapshot) {
    check_bits(
        &format!("{label}: qkv_out"),
        &got.qkv_out,
        &expected.qkv_out,
    );
    check_bits(
        &format!("{label}: conv_snaps"),
        &got.conv_snaps,
        &expected.conv_snaps,
    );
    check_bits(
        &format!("{label}: gdn_log"),
        &got.gdn_log,
        &expected.gdn_log,
    );
    check_bits(
        &format!("{label}: rec_out"),
        &got.rec_out,
        &expected.rec_out,
    );
    check_bits_i32(&format!("{label}: keep_lens"), &got.keep, &expected.keep);
    check_bits(
        &format!("{label}: ssm_states"),
        &got.ssm_states,
        &expected.ssm_states,
    );
    check_bits(
        &format!("{label}: conv_states"),
        &got.conv_states,
        &expected.conv_states,
    );
}

fn read_dev_f32(ptr: *const c_void, n: usize, stream: &CudaStream) -> Vec<f32> {
    let mut v = vec![0f32; n];
    check(unsafe {
        ffi::barbatos_cuda_memcpy_d2h_async(v.as_mut_ptr() as *mut c_void, ptr, n * 4, stream.raw())
    })
    .unwrap();
    stream.sync().unwrap();
    v
}

fn verify_reference(
    pipe: &mut Pipe,
    case: &Case,
    inputs: &Inputs,
    snap: &Snapshot,
    stream: &CudaStream,
) {
    let descs = &inputs.descs;
    let conv_w = pipe.d_conv_w.as_ptr() as *const f32;
    let ssm_a = pipe.d_ssm_a.as_ptr() as *const f32;
    let dt = pipe.d_dt.as_ptr() as *const f32;

    for lin in 0..N_LIN {
        for b in 0..case.batch {
            let d = descs[b];
            let rs = d.row_start as usize;
            let row_len = d.row_len as usize;
            let slot = lin * MAX_BATCH + b;
            let qkv_row_ptr = unsafe {
                (pipe.d_qkv_in.as_ptr() as *const f32)
                    .add(lin * MAX_ROWS * CONV_DIM + rs * CONV_DIM)
            };
            let alpha_row_ptr =
                unsafe { (pipe.d_alpha.as_ptr() as *const f32).add(lin * MAX_ROWS * NV + rs * NV) };
            let beta_row_ptr =
                unsafe { (pipe.d_beta.as_ptr() as *const f32).add(lin * MAX_ROWS * NV + rs * NV) };

            // Fresh per-lane serial reference over the full row_len tokens.
            pipe.d_ref_ssm
                .copy_from_host_async(
                    common::f32_as_bytes(&pipe.init_ssm[slot * SSM_ELEMS..(slot + 1) * SSM_ELEMS]),
                    stream,
                )
                .unwrap();
            pipe.d_ref_conv
                .copy_from_host_async(
                    common::f32_as_bytes(
                        &pipe.init_conv[slot * CONV_ELEMS..(slot + 1) * CONV_ELEMS],
                    ),
                    stream,
                )
                .unwrap();
            let ref_conv_ptr = pipe.d_ref_conv.as_mut_ptr() as *mut f32;
            let ref_conv_out_ptr = pipe.d_ref_conv_out.as_mut_ptr() as *mut f32;
            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                    qkv_row_ptr,
                    conv_w,
                    ref_conv_ptr,
                    ref_conv_out_ptr,
                    row_len as i32,
                    CONV_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            let ref_ssm_ptr = pipe.d_ref_ssm.as_mut_ptr() as *mut f32;
            let ref_rec_out_ptr = pipe.d_ref_rec_out.as_mut_ptr() as *mut f32;
            check(unsafe {
                ffi::barbatos_qwen4_gdn_recurrence_f32(
                    ref_conv_out_ptr as *const f32,
                    alpha_row_ptr,
                    beta_row_ptr,
                    ssm_a,
                    dt,
                    ref_ssm_ptr,
                    ref_rec_out_ptr,
                    row_len as i32,
                    NK as i32,
                    NV as i32,
                    HD as i32,
                    stream.raw(),
                )
            })
            .unwrap();

            let ref_conv_out =
                read_dev_f32(pipe.d_ref_conv_out.as_ptr(), row_len * CONV_DIM, stream);
            let ref_rec_out = read_dev_f32(pipe.d_ref_rec_out.as_ptr(), row_len * NV * HD, stream);
            let ref_conv_state = read_dev_f32(pipe.d_ref_conv.as_ptr(), CONV_ELEMS, stream);
            let ref_ssm_state = read_dev_f32(pipe.d_ref_ssm.as_ptr(), SSM_ELEMS, stream);

            for r in 0..row_len {
                let row = rs + r;
                let qkv_off = lin * MAX_ROWS * CONV_DIM + row * CONV_DIM;
                check_near(
                    &format!("{} lin={lin} b={b} qkv_out r={r}", case.name),
                    &snap.qkv_out[qkv_off..qkv_off + CONV_DIM],
                    &ref_conv_out[r * CONV_DIM..(r + 1) * CONV_DIM],
                    1e-5,
                );
                let rec_off = lin * MAX_ROWS * NV * HD + row * NV * HD;
                check_near(
                    &format!("{} lin={lin} b={b} rec_out r={r}", case.name),
                    &snap.rec_out[rec_off..rec_off + NV * HD],
                    &ref_rec_out[r * NV * HD..(r + 1) * NV * HD],
                    1e-4,
                );
            }

            let exp_keep = (1 + case.accept[b]) as i32;
            assert_eq!(
                snap.keep[b], exp_keep,
                "{} b={b} keep_lens mismatch",
                case.name
            );
            let keep_len = exp_keep as usize;

            let exp_ssm: Vec<f32>;
            let exp_conv: Vec<f32>;
            if keep_len == row_len {
                exp_ssm = ref_ssm_state;
                exp_conv = ref_conv_state;
            } else {
                // Re-run reference for only keep_len tokens on fresh state.
                pipe.d_ref_ssm
                    .copy_from_host_async(
                        common::f32_as_bytes(
                            &pipe.init_ssm[slot * SSM_ELEMS..(slot + 1) * SSM_ELEMS],
                        ),
                        stream,
                    )
                    .unwrap();
                pipe.d_ref_conv
                    .copy_from_host_async(
                        common::f32_as_bytes(
                            &pipe.init_conv[slot * CONV_ELEMS..(slot + 1) * CONV_ELEMS],
                        ),
                        stream,
                    )
                    .unwrap();
                let ref_conv_ptr = pipe.d_ref_conv.as_mut_ptr() as *mut f32;
                let ref_conv_out_ptr = pipe.d_ref_conv_out.as_mut_ptr() as *mut f32;
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                        qkv_row_ptr,
                        conv_w,
                        ref_conv_ptr,
                        ref_conv_out_ptr,
                        keep_len as i32,
                        CONV_DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                let ref_ssm_ptr = pipe.d_ref_ssm.as_mut_ptr() as *mut f32;
                let ref_rec_out_ptr = pipe.d_ref_rec_out.as_mut_ptr() as *mut f32;
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_recurrence_f32(
                        ref_conv_out_ptr as *const f32,
                        alpha_row_ptr,
                        beta_row_ptr,
                        ssm_a,
                        dt,
                        ref_ssm_ptr,
                        ref_rec_out_ptr,
                        keep_len as i32,
                        NK as i32,
                        NV as i32,
                        HD as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                exp_ssm = read_dev_f32(pipe.d_ref_ssm.as_ptr(), SSM_ELEMS, stream);
                exp_conv = read_dev_f32(pipe.d_ref_conv.as_ptr(), CONV_ELEMS, stream);
            }

            let ssm_off = slot * SSM_ELEMS;
            check_near(
                &format!("{} lin={lin} b={b} post-commit ssm_state", case.name),
                &snap.ssm_states[ssm_off..ssm_off + SSM_ELEMS],
                &exp_ssm,
                1e-4,
            );
            let conv_off = slot * CONV_ELEMS;
            check_bits(
                &format!("{} lin={lin} b={b} post-rollback conv_state", case.name),
                &snap.conv_states[conv_off..conv_off + CONV_ELEMS],
                &exp_conv,
            );
        }
    }
}

fn invalid_args_check(pipe: &mut Pipe, stream: &CudaStream) {
    let batch = 16i32;
    let total_rows = 24i32;
    let total_snaps = 8i32;
    let n_lin = N_LIN as i32;
    let conv_dim = CONV_DIM as i32;
    let conv_elems = CONV_ELEMS as i32;
    let nk = NK as i32;
    let nv = NV as i32;
    let hd = HD as i32;

    let qkv_in = pipe.d_qkv_in.as_ptr() as *const f32;
    let conv_w = pipe.d_conv_w.as_ptr() as *const f32;
    let conv_ptrs = pipe.d_conv_ptrs.as_ptr() as *const u64;
    let conv_snaps_mut = pipe.d_conv_snaps.as_mut_ptr() as *mut f32;
    let conv_snaps = conv_snaps_mut as *const f32;
    let qkv_out_mut = pipe.d_qkv_out.as_mut_ptr() as *mut f32;
    let descs = pipe.d_lane.as_ptr() as *const BarbatosPackedLaneDesc;
    let alpha = pipe.d_alpha.as_ptr() as *const f32;
    let beta = pipe.d_beta.as_ptr() as *const f32;
    let ssm_a = pipe.d_ssm_a.as_ptr() as *const f32;
    let dt = pipe.d_dt.as_ptr() as *const f32;
    let ssm_ptrs = pipe.d_ssm_ptrs.as_ptr() as *const u64;
    let log_mut = pipe.d_gdn_log.as_mut_ptr() as *mut f32;
    let log = log_mut as *const f32;
    let out_mut = pipe.d_rec_out.as_mut_ptr() as *mut f32;
    let flat = pipe.d_flat.as_ptr() as *const i32;
    let sample = pipe.d_sample.as_ptr() as *const i32;
    let keep_mut = pipe.d_keep.as_mut_ptr() as *mut i32;
    let keep = keep_mut as *const i32;

    let call1 = |qkv_in: *const f32,
                 conv_w: *const f32,
                 conv_ptrs: *const u64,
                 snaps: *mut f32,
                 qkv_out: *mut f32,
                 descs: *const BarbatosPackedLaneDesc,
                 batch: i32,
                 total_rows: i32,
                 total_snaps: i32,
                 conv_dim: i32|
     -> i32 {
        unsafe {
            barbatos_qwen4_gdn_conv1d_silu_packed_snap_f32(
                qkv_in,
                conv_w,
                conv_ptrs,
                snaps,
                qkv_out,
                descs,
                batch,
                total_rows,
                total_snaps,
                conv_dim,
                stream.raw(),
            )
        }
    };

    for bad_batch in [0i32, -1, 17, 32] {
        assert_ne!(
            call1(
                qkv_in,
                conv_w,
                conv_ptrs,
                conv_snaps_mut,
                qkv_out_mut,
                descs,
                bad_batch,
                total_rows,
                total_snaps,
                conv_dim,
            ),
            0,
            "conv_snap must reject batch={bad_batch}"
        );
    }
    for &(b, r, s) in &[
        (16, 15, 0),
        (16, 25, 9),
        (16, 24, 7),
        (5, 24, 19),
        (16, 24, -1),
    ] {
        assert_ne!(
            call1(
                qkv_in,
                conv_w,
                conv_ptrs,
                conv_snaps_mut,
                qkv_out_mut,
                descs,
                b,
                r,
                s,
                conv_dim,
            ),
            0,
            "conv_snap must reject batch={b} total_rows={r} total_snaps={s}"
        );
    }
    for bad_conv_dim in [0i32, -5] {
        assert_ne!(
            call1(
                qkv_in,
                conv_w,
                conv_ptrs,
                conv_snaps_mut,
                qkv_out_mut,
                descs,
                batch,
                total_rows,
                total_snaps,
                bad_conv_dim,
            ),
            0,
            "conv_snap must reject conv_dim={bad_conv_dim}"
        );
    }
    assert_ne!(
        call1(
            std::ptr::null(),
            conv_w,
            conv_ptrs,
            conv_snaps_mut,
            qkv_out_mut,
            descs,
            batch,
            total_rows,
            total_snaps,
            conv_dim,
        ),
        0,
        "conv_snap must reject null qkv_in"
    );
    assert_ne!(
        call1(
            qkv_in,
            std::ptr::null(),
            conv_ptrs,
            conv_snaps_mut,
            qkv_out_mut,
            descs,
            batch,
            total_rows,
            total_snaps,
            conv_dim,
        ),
        0,
        "conv_snap must reject null conv_w"
    );
    assert_ne!(
        call1(
            qkv_in,
            conv_w,
            std::ptr::null(),
            conv_snaps_mut,
            qkv_out_mut,
            descs,
            batch,
            total_rows,
            total_snaps,
            conv_dim,
        ),
        0,
        "conv_snap must reject null conv_ptrs"
    );
    assert_ne!(
        call1(
            qkv_in,
            conv_w,
            conv_ptrs,
            std::ptr::null_mut(),
            qkv_out_mut,
            descs,
            batch,
            total_rows,
            total_snaps,
            conv_dim,
        ),
        0,
        "conv_snap must reject null conv_snaps_visit when total_snaps>0"
    );
    assert_ne!(
        call1(
            qkv_in,
            conv_w,
            conv_ptrs,
            conv_snaps_mut,
            std::ptr::null_mut(),
            descs,
            batch,
            total_rows,
            total_snaps,
            conv_dim,
        ),
        0,
        "conv_snap must reject null qkv_out"
    );
    assert_ne!(
        call1(
            qkv_in,
            conv_w,
            conv_ptrs,
            conv_snaps_mut,
            qkv_out_mut,
            std::ptr::null(),
            batch,
            total_rows,
            total_snaps,
            conv_dim,
        ),
        0,
        "conv_snap must reject null lane_descs"
    );

    let call2 = |qkv_silu: *const f32,
                 alpha: *const f32,
                 beta_raw: *const f32,
                 ssm_a: *const f32,
                 dt_bias: *const f32,
                 ssm_ptrs: *const u64,
                 gdn_log_visit: *mut f32,
                 out: *mut f32,
                 descs: *const BarbatosPackedLaneDesc,
                 batch: i32,
                 total_rows: i32,
                 nk: i32,
                 nv: i32,
                 hd: i32|
     -> i32 {
        unsafe {
            barbatos_qwen4_gdn_recurrence_packed_log_f32(
                qkv_silu,
                alpha,
                beta_raw,
                ssm_a,
                dt_bias,
                ssm_ptrs,
                gdn_log_visit,
                out,
                descs,
                batch,
                total_rows,
                nk,
                nv,
                hd,
                stream.raw(),
            )
        }
    };
    for bad_batch in [0i32, -1, 17] {
        assert_ne!(
            call2(
                qkv_out_mut as *const f32,
                alpha,
                beta,
                ssm_a,
                dt,
                ssm_ptrs,
                log_mut,
                out_mut,
                descs,
                bad_batch,
                total_rows,
                nk,
                nv,
                hd,
            ),
            0,
            "recurrence must reject batch={bad_batch}"
        );
    }
    for &(r, b) in &[(15, 16), (25, 16)] {
        assert_ne!(
            call2(
                qkv_out_mut as *const f32,
                alpha,
                beta,
                ssm_a,
                dt,
                ssm_ptrs,
                log_mut,
                out_mut,
                descs,
                b,
                r,
                nk,
                nv,
                hd,
            ),
            0,
            "recurrence must reject total_rows={r} batch={b}"
        );
    }
    assert_ne!(
        call2(
            qkv_out_mut as *const f32,
            alpha,
            beta,
            ssm_a,
            dt,
            ssm_ptrs,
            log_mut,
            out_mut,
            descs,
            batch,
            total_rows,
            0,
            nv,
            hd,
        ),
        0,
        "recurrence must reject num_k_heads=0"
    );
    assert_ne!(
        call2(
            qkv_out_mut as *const f32,
            alpha,
            beta,
            ssm_a,
            dt,
            ssm_ptrs,
            log_mut,
            out_mut,
            descs,
            batch,
            total_rows,
            nk,
            0,
            hd,
        ),
        0,
        "recurrence must reject num_v_heads=0"
    );
    for bad_hd in [64i32, 127, 192] {
        assert_ne!(
            call2(
                qkv_out_mut as *const f32,
                alpha,
                beta,
                ssm_a,
                dt,
                ssm_ptrs,
                log_mut,
                out_mut,
                descs,
                batch,
                total_rows,
                nk,
                nv,
                bad_hd,
            ),
            0,
            "recurrence must reject head_dim={bad_hd}"
        );
    }
    assert_ne!(
        call2(
            std::ptr::null(),
            alpha,
            beta,
            ssm_a,
            dt,
            ssm_ptrs,
            log_mut,
            out_mut,
            descs,
            batch,
            total_rows,
            nk,
            nv,
            hd,
        ),
        0,
        "recurrence must reject null qkv_silu"
    );
    assert_ne!(
        call2(
            qkv_out_mut as *const f32,
            std::ptr::null(),
            beta,
            ssm_a,
            dt,
            ssm_ptrs,
            log_mut,
            out_mut,
            descs,
            batch,
            total_rows,
            nk,
            nv,
            hd,
        ),
        0,
        "recurrence must reject null alpha"
    );
    assert_ne!(
        call2(
            qkv_out_mut as *const f32,
            alpha,
            std::ptr::null(),
            ssm_a,
            dt,
            ssm_ptrs,
            log_mut,
            out_mut,
            descs,
            batch,
            total_rows,
            nk,
            nv,
            hd,
        ),
        0,
        "recurrence must reject null beta_raw"
    );
    assert_ne!(
        call2(
            qkv_out_mut as *const f32,
            alpha,
            beta,
            std::ptr::null(),
            dt,
            ssm_ptrs,
            log_mut,
            out_mut,
            descs,
            batch,
            total_rows,
            nk,
            nv,
            hd,
        ),
        0,
        "recurrence must reject null ssm_a"
    );
    assert_ne!(
        call2(
            qkv_out_mut as *const f32,
            alpha,
            beta,
            ssm_a,
            std::ptr::null(),
            ssm_ptrs,
            log_mut,
            out_mut,
            descs,
            batch,
            total_rows,
            nk,
            nv,
            hd,
        ),
        0,
        "recurrence must reject null dt_bias"
    );
    assert_ne!(
        call2(
            qkv_out_mut as *const f32,
            alpha,
            beta,
            ssm_a,
            dt,
            std::ptr::null(),
            log_mut,
            out_mut,
            descs,
            batch,
            total_rows,
            nk,
            nv,
            hd,
        ),
        0,
        "recurrence must reject null ssm_ptrs"
    );
    assert_ne!(
        call2(
            qkv_out_mut as *const f32,
            alpha,
            beta,
            ssm_a,
            dt,
            ssm_ptrs,
            std::ptr::null_mut(),
            out_mut,
            descs,
            batch,
            total_rows,
            nk,
            nv,
            hd,
        ),
        0,
        "recurrence must reject null gdn_log_visit"
    );
    assert_ne!(
        call2(
            qkv_out_mut as *const f32,
            alpha,
            beta,
            ssm_a,
            dt,
            ssm_ptrs,
            log_mut,
            std::ptr::null_mut(),
            descs,
            batch,
            total_rows,
            nk,
            nv,
            hd,
        ),
        0,
        "recurrence must reject null out"
    );
    assert_ne!(
        call2(
            qkv_out_mut as *const f32,
            alpha,
            beta,
            ssm_a,
            dt,
            ssm_ptrs,
            log_mut,
            out_mut,
            std::ptr::null(),
            batch,
            total_rows,
            nk,
            nv,
            hd,
        ),
        0,
        "recurrence must reject null lane_descs"
    );

    let call3 = |flat_tokens: *const i32,
                 sample_out: *const i32,
                 keep_lens: *mut i32,
                 descs: *const BarbatosPackedLaneDesc,
                 batch: i32,
                 total_rows: i32|
     -> i32 {
        unsafe {
            barbatos_qwen4_spec_accept_packed_i32(
                flat_tokens,
                sample_out,
                keep_lens,
                descs,
                batch,
                total_rows,
                stream.raw(),
            )
        }
    };
    for bad_batch in [0i32, -1, 17] {
        assert_ne!(
            call3(flat, sample, keep_mut, descs, bad_batch, total_rows),
            0,
            "spec_accept must reject batch={bad_batch}"
        );
    }
    for &(r, b) in &[(15, 16), (25, 16)] {
        assert_ne!(
            call3(flat, sample, keep_mut, descs, b, r),
            0,
            "spec_accept must reject total_rows={r} batch={b}"
        );
    }
    assert_ne!(
        call3(std::ptr::null(), sample, keep_mut, descs, batch, total_rows),
        0,
        "spec_accept must reject null flat_tokens"
    );
    assert_ne!(
        call3(flat, std::ptr::null(), keep_mut, descs, batch, total_rows),
        0,
        "spec_accept must reject null sample_out"
    );
    assert_ne!(
        call3(flat, sample, std::ptr::null_mut(), descs, batch, total_rows),
        0,
        "spec_accept must reject null keep_lens"
    );
    assert_ne!(
        call3(flat, sample, keep_mut, std::ptr::null(), batch, total_rows),
        0,
        "spec_accept must reject null lane_descs"
    );

    let call4 = |ssm_ptrs_all: *const u64,
                 gdn_log_all: *const f32,
                 keep_lens: *const i32,
                 descs: *const BarbatosPackedLaneDesc,
                 n_lin: i32,
                 batch: i32,
                 total_rows: i32,
                 nk: i32,
                 nv: i32|
     -> i32 {
        unsafe {
            barbatos_qwen4_gdn_commit_packed_all_f32(
                ssm_ptrs_all,
                gdn_log_all,
                keep_lens,
                descs,
                n_lin,
                batch,
                total_rows,
                nk,
                nv,
                stream.raw(),
            )
        }
    };
    for bad_n_lin in [0i32, -1] {
        assert_ne!(
            call4(ssm_ptrs, log, keep, descs, bad_n_lin, batch, total_rows, nk, nv,),
            0,
            "ssm_commit must reject n_lin={bad_n_lin}"
        );
    }
    for bad_batch in [0i32, -1, 17] {
        assert_ne!(
            call4(ssm_ptrs, log, keep, descs, n_lin, bad_batch, total_rows, nk, nv,),
            0,
            "ssm_commit must reject batch={bad_batch}"
        );
    }
    for &(r, b) in &[(15, 16), (25, 16)] {
        assert_ne!(
            call4(ssm_ptrs, log, keep, descs, n_lin, b, r, nk, nv),
            0,
            "ssm_commit must reject total_rows={r} batch={b}"
        );
    }
    assert_ne!(
        call4(ssm_ptrs, log, keep, descs, n_lin, batch, total_rows, 0, nv),
        0,
        "ssm_commit must reject num_k_heads=0"
    );
    assert_ne!(
        call4(ssm_ptrs, log, keep, descs, n_lin, batch, total_rows, nk, 0),
        0,
        "ssm_commit must reject num_v_heads=0"
    );
    assert_ne!(
        call4(
            std::ptr::null(),
            log,
            keep,
            descs,
            n_lin,
            batch,
            total_rows,
            nk,
            nv,
        ),
        0,
        "ssm_commit must reject null ssm_ptrs_all"
    );
    assert_ne!(
        call4(
            ssm_ptrs,
            std::ptr::null(),
            keep,
            descs,
            n_lin,
            batch,
            total_rows,
            nk,
            nv,
        ),
        0,
        "ssm_commit must reject null gdn_log_all"
    );
    assert_ne!(
        call4(
            ssm_ptrs,
            log,
            std::ptr::null(),
            descs,
            n_lin,
            batch,
            total_rows,
            nk,
            nv,
        ),
        0,
        "ssm_commit must reject null keep_lens"
    );
    assert_ne!(
        call4(
            ssm_ptrs,
            log,
            keep,
            std::ptr::null(),
            n_lin,
            batch,
            total_rows,
            nk,
            nv,
        ),
        0,
        "ssm_commit must reject null lane_descs"
    );

    let call5 = |conv_ptrs_all: *const u64,
                 conv_snaps_all: *const f32,
                 keep_lens: *const i32,
                 descs: *const BarbatosPackedLaneDesc,
                 n_lin: i32,
                 batch: i32,
                 total_snaps: i32,
                 conv_elems: i32|
     -> i32 {
        unsafe {
            barbatos_qwen4_gdn_conv_commit_packed_all_f32(
                conv_ptrs_all,
                conv_snaps_all,
                keep_lens,
                descs,
                n_lin,
                batch,
                total_snaps,
                conv_elems,
                stream.raw(),
            )
        }
    };
    for bad_n_lin in [0i32, -1] {
        assert_ne!(
            call5(
                conv_ptrs,
                conv_snaps,
                keep,
                descs,
                bad_n_lin,
                batch,
                total_snaps,
                conv_elems,
            ),
            0,
            "conv_commit must reject n_lin={bad_n_lin}"
        );
    }
    for bad_batch in [0i32, -1, 17] {
        assert_ne!(
            call5(
                conv_ptrs,
                conv_snaps,
                keep,
                descs,
                n_lin,
                bad_batch,
                total_snaps,
                conv_elems,
            ),
            0,
            "conv_commit must reject batch={bad_batch}"
        );
    }
    for bad_snaps in [-2i32, -1, 19, 32] {
        assert_ne!(
            call5(conv_ptrs, conv_snaps, keep, descs, n_lin, batch, bad_snaps, conv_elems,),
            0,
            "conv_commit must reject total_snaps={bad_snaps}"
        );
    }
    for bad_elems in [0i32, -4] {
        assert_ne!(
            call5(
                conv_ptrs,
                conv_snaps,
                keep,
                descs,
                n_lin,
                batch,
                total_snaps,
                bad_elems,
            ),
            0,
            "conv_commit must reject conv_elems={bad_elems}"
        );
    }
    assert_ne!(
        call5(
            std::ptr::null(),
            conv_snaps,
            keep,
            descs,
            n_lin,
            batch,
            total_snaps,
            conv_elems,
        ),
        0,
        "conv_commit must reject null conv_ptrs_all"
    );
    assert_ne!(
        call5(
            conv_ptrs,
            std::ptr::null(),
            keep,
            descs,
            n_lin,
            batch,
            total_snaps,
            conv_elems,
        ),
        0,
        "conv_commit must reject null conv_snaps_all when total_snaps>0"
    );
    assert_ne!(
        call5(
            conv_ptrs,
            conv_snaps,
            std::ptr::null(),
            descs,
            n_lin,
            batch,
            total_snaps,
            conv_elems,
        ),
        0,
        "conv_commit must reject null keep_lens"
    );
    assert_ne!(
        call5(
            conv_ptrs,
            conv_snaps,
            keep,
            std::ptr::null(),
            n_lin,
            batch,
            total_snaps,
            conv_elems,
        ),
        0,
        "conv_commit must reject null lane_descs"
    );
    assert_eq!(
        call5(
            conv_ptrs,
            std::ptr::null(),
            keep,
            descs,
            n_lin,
            batch,
            0,
            conv_elems,
        ),
        0,
        "conv_commit total_snaps=0 with null conv_snaps_all must be an instant no-op"
    );
}

#[test]
#[ignore = "requires CUDA GPU (wide packed GDN parity test)"]
fn wide_verify_packed_gdn_parity() {
    assert!(device_count().unwrap() > 0, "no CUDA device available");
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut pipe = Pipe::new(&stream);
    assert!(
        pipe.total_device_bytes() < 15 * 1024 * 1024,
        "packed GDN test device workspace exceeds 15 MiB: {}",
        pipe.total_device_bytes()
    );

    invalid_args_check(&mut pipe, &stream);

    let alt_depths = vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
    let alt_accept: Vec<usize> = (0..16)
        .map(|b| {
            if alt_depths[b] > 0 && (b == 1 || b == 5 || b == 9 || b == 13) {
                1
            } else {
                0
            }
        })
        .collect();
    let front_depths = vec![1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    let front_accept: Vec<usize> = (0..16)
        .map(|b| if b < 8 && b % 2 == 0 { 1 } else { 0 })
        .collect();
    let mixed_depths = vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 0, 0, 0];
    let mixed_accept = vec![0, 1, 2, 3, 0, 0, 1, 2, 0, 0, 0, 0];

    let cases = vec![
        Case {
            name: "alt16p8",
            batch: 16,
            depths: alt_depths,
            accept: alt_accept,
            seed: 0x1111_2222_3333_4444,
        },
        Case {
            name: "front16p8",
            batch: 16,
            depths: front_depths,
            accept: front_accept,
            seed: 0x5555_6666_7777_8888,
        },
        Case {
            name: "mixed24",
            batch: 12,
            depths: mixed_depths,
            accept: mixed_accept,
            seed: 0x9999_aaaa_bbbb_cccc,
        },
        Case {
            name: "plain16",
            batch: 16,
            depths: vec![0; 16],
            accept: vec![0; 16],
            seed: 0xdddd_eeee_ffff_0000,
        },
    ];

    let mut front_eager: Option<Snapshot> = None;
    let mut front_inputs: Option<Inputs> = None;

    for case in &cases {
        let (inputs, total_rows, total_snaps) = build_inputs(case);
        upload_ptr_arrays(&mut pipe, case.batch, &stream);
        upload_inputs(&mut pipe, &inputs, &stream);

        // Eager run.
        reset_states(&mut pipe, &stream);
        poison_outputs(&mut pipe, &stream);
        launch_pipeline(&mut pipe, case.batch, total_rows, total_snaps, &stream);
        stream.sync().unwrap();
        let eager = read_snapshot(&pipe, &stream);
        verify_reference(&mut pipe, case, &inputs, &eager, &stream);

        // CUDA graph capture + replay of the same placement.
        reset_states(&mut pipe, &stream);
        poison_outputs(&mut pipe, &stream);
        let guard = StreamCaptureGuard::begin(&stream).unwrap();
        launch_pipeline(&mut pipe, case.batch, total_rows, total_snaps, &stream);
        let graph = guard.finish().unwrap();
        reset_states(&mut pipe, &stream);
        poison_outputs(&mut pipe, &stream);
        graph.launch(&stream).unwrap();
        stream.sync().unwrap();
        let replay = read_snapshot(&pipe, &stream);
        compare_snapshots(&format!("{} replay vs eager", case.name), &replay, &eager);

        eprintln!("PASS packed_gdn case={} eager+replay", case.name);

        if case.name == "front16p8" {
            front_eager = Some(eager);
            front_inputs = Some(inputs);
        }
    }

    // CRITICAL GRAPH INVARIANCE TEST: capture pipeline with alt16p8 placement,
    // then overwrite lane_descs / tokens / inputs with front16p8 contents in
    // the SAME buffers and replay the SAME graph without recapturing.
    let alt_case = &cases[0];
    let (alt_inputs, alt_rows, alt_snaps) = build_inputs(alt_case);
    upload_ptr_arrays(&mut pipe, alt_case.batch, &stream);
    reset_states(&mut pipe, &stream);
    upload_inputs(&mut pipe, &alt_inputs, &stream);
    poison_outputs(&mut pipe, &stream);
    let guard = StreamCaptureGuard::begin(&stream).unwrap();
    launch_pipeline(&mut pipe, alt_case.batch, alt_rows, alt_snaps, &stream);
    let alt_graph = guard.finish().unwrap();

    let front_case = cases
        .iter()
        .find(|c| c.name == "front16p8")
        .expect("front16p8 case");
    let f_in = front_inputs.as_ref().expect("front16p8 inputs");
    let f_eager = front_eager.as_ref().expect("front16p8 eager snapshot");
    upload_inputs(&mut pipe, f_in, &stream);
    reset_states(&mut pipe, &stream);
    poison_outputs(&mut pipe, &stream);
    alt_graph.launch(&stream).unwrap();
    stream.sync().unwrap();
    let swapped = read_snapshot(&pipe, &stream);
    compare_snapshots("swapped_graph replay vs front16p8 eager", &swapped, f_eager);
    verify_reference(&mut pipe, front_case, f_in, &swapped, &stream);
    eprintln!("PASS packed_gdn case=swapped_graph eager+replay");
}
