//! standalone for `crates/barbatos-cuda-sys/tests/verify_batch64_cuda.rs` on Linux CUDA.
//! Run with:
//!   cargo test -p barbatos-cuda-sys --test verify_batch64_cuda -- --ignored --nocapture
//!
//! Covers the 64-lane (rows 25..=64, odd & even) entry points:
//!   - barbatos_qwen4_hc_batch64_f32
//!   - barbatos_qwen4_shexp_batch64_f32
//!   - barbatos_qwen4_gemm_preq_batch64_f32
//!   - barbatos_qwen4_gemm_q6_batch64_f32
//!   - barbatos_bf16_gemm_64_f32
//!
//! Each is checked at rows = [33, 48, 63, 64] against a 1-row reference,
//! with bit-exact CUDA graph replay, tail canaries, and rows = 24/65 rejection.
//! It also times native OMMA.SF.16864 MoE vs FP16-dequant MoE at B = 32, 48, 64.
#![cfg(target_os = "linux")]

mod common;

use barbatos_cuda_sys::*;
use std::ffi::c_void;

const MAX_ROWS: usize = 66;
const ROW_CASES: [usize; 4] = [33, 48, 63, 64];
const INVALID_ROWS: [i32; 2] = [24, 65];
const TAIL_BYTES: usize = 256;
const POISON: u8 = 0xff;

extern "C" {
    fn barbatos_moe_prefill_mxf4_f32(
        x_f32: *const f32,
        expert_ids: *const i32,
        expert_weights: *const f32,
        expert_ptrs: *const u64,
        scratch_h_f32: *mut f32,
        out_f32: *mut f32,
        scratch_aux: *mut c_void,
        scratch_bytes: usize,
        rows: i32,
        n_embd: i32,
        n_ff: i32,
        k: i32,
        gate_softcap: f32,
        up_softcap: f32,
        stream: *mut c_void,
    ) -> i32;
}

fn next_u32(st: &mut u64) -> u32 {
    *st = st
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*st >> 32) as u32
}

fn next_f32(st: &mut u64) -> f32 {
    ((next_u32(st) >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.8
}

fn f32_to_bf16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let lsb = (b >> 16) & 1;
    (b.wrapping_add(0x7fff + lsb) >> 16) as u16
}

fn build_q8_soa(out_dim: usize, in_dim: usize, seed: u64) -> Vec<u8> {
    let nb = in_dim / 32;
    let mut st = seed;
    let mut buf = vec![0u8; out_dim * (in_dim + nb * 2)];
    for b in buf[..out_dim * in_dim].iter_mut() {
        *b = ((next_u32(&mut st) >> 24) as i8 / 3) as u8;
    }
    let scales: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2A00];
    let d_off = out_dim * in_dim;
    for i in 0..(out_dim * nb) {
        let sc = scales[i & 3].to_le_bytes();
        buf[d_off + i * 2] = sc[0];
        buf[d_off + i * 2 + 1] = sc[1];
    }
    buf
}

fn build_bf16(out_dim: usize, in_dim: usize, seed: u64) -> Vec<u8> {
    let mut st = seed;
    let mut bytes = Vec::with_capacity(out_dim * in_dim * 2);
    for _ in 0..(out_dim * in_dim) {
        let b = f32_to_bf16_bits(next_f32(&mut st));
        bytes.extend_from_slice(&b.to_le_bytes());
    }
    bytes
}

fn upload(bytes: &[u8], stream: &CudaStream) -> DeviceBuf {
    let mut d = DeviceBuf::alloc(bytes.len()).unwrap();
    d.copy_from_host_async(bytes, stream).unwrap();
    stream.sync().unwrap();
    d
}

fn read_f32(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<f32> {
    let mut b = vec![0u8; n * 4];
    buf.copy_to_host_async(&mut b, stream).unwrap();
    stream.sync().unwrap();
    common::bytes_as_f32(&b)
}

fn read_bytes(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<u8> {
    let mut b = vec![0u8; n];
    buf.copy_to_host_async(&mut b, stream).unwrap();
    stream.sync().unwrap();
    b
}

fn poison_one(buf: &mut DeviceBuf, stream: &CudaStream) {
    let p = vec![POISON; buf.bytes()];
    buf.copy_from_host_async(&p, stream).unwrap();
    stream.sync().unwrap();
}

fn zero_one(buf: &mut DeviceBuf, stream: &CudaStream) {
    buf.zero_async(stream).unwrap();
    stream.sync().unwrap();
}

fn zero_prefix(buf: &mut DeviceBuf, bytes: usize, stream: &CudaStream) {
    let z = vec![0u8; bytes];
    buf.copy_from_host_async(&z, stream).unwrap();
    stream.sync().unwrap();
}

fn check_tail(label: &str, buf: &DeviceBuf, used_bytes: usize, stream: &CudaStream) {
    let all = read_bytes(buf, buf.bytes(), stream);
    if let Some(pos) = all[used_bytes..].iter().position(|&b| b != POISON) {
        let at = used_bytes + pos;
        panic!(
            "{label}: trailing byte corrupted at offset {at} (0x{:02x})",
            all[at]
        );
    }
}

fn check_vs_ref(label: &str, got: &[f32], reference: &[f32], rel_tol: f32) {
    assert_eq!(got.len(), reference.len(), "{label}: length");
    let mut ref_max = 0.0f32;
    let mut max_err = 0.0f32;
    for (i, (&g, &e)) in got.iter().zip(reference).enumerate() {
        assert!(
            g.is_finite() && e.is_finite(),
            "{label}: non-finite at {i}: got={g} ref={e}"
        );
        ref_max = ref_max.max(e.abs());
        max_err = max_err.max((g - e).abs());
    }
    assert!(
        ref_max > 1e-3,
        "{label}: reference is trivially small max_abs={ref_max}"
    );
    let tol = rel_tol * ref_max.max(1.0);
    assert!(
        max_err < tol,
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

fn check_q8_vs_ref(label: &str, got: &[u8], exp: &[u8], blocks: usize) {
    for b in 0..blocks {
        let o = b * 48;
        let gs = f32::from_le_bytes([got[o + 32], got[o + 33], got[o + 34], got[o + 35]]);
        let es = f32::from_le_bytes([exp[o + 32], exp[o + 33], exp[o + 34], exp[o + 35]]);
        assert!(
            gs.is_finite() && es.is_finite(),
            "{label}: non-finite scale"
        );
        assert!(
            (gs - es).abs() <= 1e-6 * es.abs().max(1.0),
            "{label}: scale diff"
        );
        for j in 0..32 {
            let gq = got[o + j] as i8;
            let eq = exp[o + j] as i8;
            assert!(
                (gq as i32 - eq as i32).abs() <= 1,
                "{label}: q diff block {b} lane {j}"
            );
        }
    }
}

fn time_ms<F: FnMut()>(stream: &CudaStream, warmup: usize, reps: usize, mut f: F) -> f32 {
    for _ in 0..warmup {
        f();
    }
    stream.sync().unwrap();
    let start = CudaEvent::new().unwrap();
    let end = CudaEvent::new().unwrap();
    let mut best = f32::MAX;
    for _ in 0..reps {
        start.record(stream).unwrap();
        f();
        end.record(stream).unwrap();
        stream.sync().unwrap(); // sync before elapsed_ms!
        let ms = start.elapsed_ms(&end).unwrap();
        if ms < best {
            best = ms;
        }
    }
    best
}

// ---------------------------------------------------------------------------
// 1. HC batch64
// ---------------------------------------------------------------------------
fn test_hc_batch64(stream: &CudaStream) {
    const H_DIM: usize = 2048;
    const HC_COUNT: usize = 4;
    const HC_DIM: usize = H_DIM * HC_COUNT;
    const LOWRANK: usize = 256;
    const ROW_BYTES: usize = (HC_DIM / 32) * 48;

    let h_down = build_q8_soa(LOWRANK, HC_DIM, 0x1111);
    let h_up = build_q8_soa(HC_DIM, LOWRANK, 0x2222);
    let mut st = 0x3333u64;
    let h_inj: Vec<u16> = (0..HC_COUNT * HC_DIM)
        .map(|_| f32_to_bf16_bits(next_f32(&mut st) * 0.125))
        .collect();
    let inj_bytes =
        unsafe { std::slice::from_raw_parts(h_inj.as_ptr() as *const u8, h_inj.len() * 2) };
    let h_norm: Vec<f32> = (0..MAX_ROWS * HC_DIM).map(|_| next_f32(&mut st)).collect();

    let d_down = upload(&h_down, stream);
    let d_up = upload(&h_up, stream);
    let d_inj = upload(inj_bytes, stream);
    let d_norm = upload(common::f32_as_bytes(&h_norm), stream);

    let mut d_acts = DeviceBuf::alloc(MAX_ROWS * ROW_BYTES).unwrap();
    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            d_norm.as_ptr() as *const f32,
            d_acts.as_mut_ptr(),
            MAX_ROWS as i32,
            HC_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();
    let acts0 = read_bytes(&d_acts, d_acts.bytes(), stream);

    let mut d_z = DeviceBuf::alloc(MAX_ROWS * LOWRANK * 4 + TAIL_BYTES).unwrap();
    let mut d_inj_out = DeviceBuf::alloc(MAX_ROWS * HC_COUNT * 4 + TAIL_BYTES).unwrap();
    let mut d_mixed = DeviceBuf::alloc(MAX_ROWS * H_DIM * 4 + TAIL_BYTES).unwrap();
    let mut d_z_ref = DeviceBuf::alloc(MAX_ROWS * LOWRANK * 4 + TAIL_BYTES).unwrap();
    let mut d_inj_ref = DeviceBuf::alloc(MAX_ROWS * HC_COUNT * 4 + TAIL_BYTES).unwrap();
    let mut d_mixed_ref = DeviceBuf::alloc(MAX_ROWS * H_DIM * 4 + TAIL_BYTES).unwrap();
    let mut d_q8_ref = DeviceBuf::alloc(MAX_ROWS * (H_DIM / 32) * 48).unwrap();

    // rejections
    for &bad in &INVALID_ROWS {
        let rc = unsafe {
            ffi::barbatos_qwen4_hc_batch64_f32(
                d_down.as_ptr(),
                d_up.as_ptr(),
                d_inj.as_ptr() as *const u16,
                d_norm.as_ptr() as *const f32,
                d_acts.as_mut_ptr(),
                d_z.as_mut_ptr() as *mut f32,
                d_inj_out.as_mut_ptr() as *mut f32,
                d_mixed.as_mut_ptr() as *mut f32,
                bad,
                stream.raw(),
            )
        };
        assert_ne!(rc, 0, "hc_batch64 must reject rows={bad}");
    }

    for &rows in &ROW_CASES {
        let label = format!("hc_batch64 rows={rows}");
        // 1-row reference
        for r in 0..rows {
            unsafe {
                check(ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                    d_down.as_ptr(),
                    d_inj.as_ptr() as *const u16,
                    (acts0.as_ptr()).add(r * ROW_BYTES) as *const c_void,
                    (d_norm.as_ptr() as *const f32).add(r * HC_DIM),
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
                    d_up.as_ptr(),
                    (d_z_ref.as_ptr() as *const f32).add(r * LOWRANK),
                    (d_norm.as_ptr() as *const f32).add(r * HC_DIM),
                    (d_mixed_ref.as_mut_ptr() as *mut f32).add(r * H_DIM),
                    (d_q8_ref.as_mut_ptr() as *mut u8).add(r * (H_DIM / 32) * 48) as *mut c_void,
                    1,
                    H_DIM as i32,
                    LOWRANK as i32,
                    stream.raw(),
                ))
                .unwrap();
            }
        }
        stream.sync().unwrap();
        let z_ref = read_f32(&d_z_ref, rows * LOWRANK, stream);
        let inj_ref = read_f32(&d_inj_ref, rows * HC_COUNT, stream);
        let mixed_ref = read_f32(&d_mixed_ref, rows * H_DIM, stream);
        let q8_ref = read_bytes(&d_q8_ref, rows * (H_DIM / 32) * 48, stream);

        poison_one(&mut d_z, stream);
        poison_one(&mut d_inj_out, stream);
        poison_one(&mut d_mixed, stream);
        d_acts.copy_from_host_async(&acts0, stream).unwrap();
        stream.sync().unwrap();

        let down_p = d_down.as_ptr();
        let up_p = d_up.as_ptr();
        let inj_p = d_inj.as_ptr() as *const u16;
        let norm_p = d_norm.as_ptr() as *const f32;
        let acts_p = d_acts.as_mut_ptr();
        let z_p = d_z.as_mut_ptr() as *mut f32;
        let inj_out_p = d_inj_out.as_mut_ptr() as *mut f32;
        let mixed_p = d_mixed.as_mut_ptr() as *mut f32;
        let call = |stream: &CudaStream| unsafe {
            check(ffi::barbatos_qwen4_hc_batch64_f32(
                down_p,
                up_p,
                inj_p,
                norm_p,
                acts_p,
                z_p,
                inj_out_p,
                mixed_p,
                rows as i32,
                stream.raw(),
            ))
            .unwrap();
        };
        call(stream);
        stream.sync().unwrap();

        let z = read_f32(&d_z, rows * LOWRANK, stream);
        let inj = read_f32(&d_inj_out, rows * HC_COUNT, stream);
        let mixed = read_f32(&d_mixed, rows * H_DIM, stream);
        let q8 = read_bytes(&d_acts, rows * (H_DIM / 32) * 48, stream);
        check_vs_ref(&format!("{label} z"), &z, &z_ref, 1e-4);
        check_vs_ref(&format!("{label} inj"), &inj, &inj_ref, 1e-4);
        check_vs_ref(&format!("{label} mixed"), &mixed, &mixed_ref, 1e-4);
        check_q8_vs_ref(&format!("{label} q8"), &q8, &q8_ref, rows * (H_DIM / 32));
        check_tail(&format!("{label} z"), &d_z, rows * LOWRANK * 4, stream);
        check_tail(
            &format!("{label} inj"),
            &d_inj_out,
            rows * HC_COUNT * 4,
            stream,
        );
        check_tail(
            &format!("{label} mixed"),
            &d_mixed,
            rows * H_DIM * 4,
            stream,
        );
        let acts_after = read_bytes(&d_acts, acts0.len(), stream);
        let q8_bound = rows * (H_DIM / 32) * 48;
        assert!(
            acts_after[q8_bound..] == acts0[q8_bound..],
            "{label}: acts tail changed"
        );

        // graph capture + replay
        poison_one(&mut d_z, stream);
        poison_one(&mut d_inj_out, stream);
        poison_one(&mut d_mixed, stream);
        d_acts.copy_from_host_async(&acts0, stream).unwrap();
        stream.sync().unwrap();
        let guard = StreamCaptureGuard::begin(stream).unwrap();
        call(stream);
        let graph = guard.finish().unwrap();
        poison_one(&mut d_z, stream);
        poison_one(&mut d_inj_out, stream);
        poison_one(&mut d_mixed, stream);
        d_acts.copy_from_host_async(&acts0, stream).unwrap();
        stream.sync().unwrap();
        graph.launch(stream).unwrap();
        stream.sync().unwrap();
        let z2 = read_f32(&d_z, rows * LOWRANK, stream);
        let inj2 = read_f32(&d_inj_out, rows * HC_COUNT, stream);
        let mixed2 = read_f32(&d_mixed, rows * H_DIM, stream);
        check_bits(&format!("{label} replay vs eager z"), &z2, &z);
        check_bits(&format!("{label} replay vs eager inj"), &inj2, &inj);
        check_bits(&format!("{label} replay vs eager mixed"), &mixed2, &mixed);
        check_tail(
            &format!("{label} replay z"),
            &d_z,
            rows * LOWRANK * 4,
            stream,
        );
        check_tail(
            &format!("{label} replay mixed"),
            &d_mixed,
            rows * H_DIM * 4,
            stream,
        );
        eprintln!("PASS {label} eager+graph-replay");
    }
}

// ---------------------------------------------------------------------------
// 2. Shared-expert batch64
// ---------------------------------------------------------------------------
fn test_shexp_batch64(stream: &CudaStream) {
    const OUT_DIM: usize = 2048;
    const N_FF: usize = 512;
    const IN_DIM: usize = 2048;
    const X_ROW_BYTES: usize = (IN_DIM / 32) * 48;

    let gate = build_q8_soa(N_FF, IN_DIM, 0x4444);
    let up = build_q8_soa(N_FF, IN_DIM, 0x5555);
    let down = build_q8_soa(OUT_DIM, N_FF, 0x6666);
    let mut st = 0x7777u64;
    let gate_inp: Vec<u16> = (0..IN_DIM)
        .map(|_| f32_to_bf16_bits(next_f32(&mut st) * 0.125))
        .collect();
    let gate_inp_bytes =
        unsafe { std::slice::from_raw_parts(gate_inp.as_ptr() as *const u8, gate_inp.len() * 2) };
    let x: Vec<f32> = (0..MAX_ROWS * IN_DIM).map(|_| next_f32(&mut st)).collect();

    let d_gate = upload(&gate, stream);
    let d_up = upload(&up, stream);
    let d_down = upload(&down, stream);
    let d_ginp = upload(gate_inp_bytes, stream);
    let d_x = upload(common::f32_as_bytes(&x), stream);
    let mut d_xq8 = DeviceBuf::alloc(MAX_ROWS * X_ROW_BYTES).unwrap();
    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            d_x.as_ptr() as *const f32,
            d_xq8.as_mut_ptr(),
            MAX_ROWS as i32,
            IN_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();

    let mut d_hidden = DeviceBuf::alloc(MAX_ROWS * N_FF * 4 + TAIL_BYTES).unwrap();
    let mut d_sig = DeviceBuf::alloc(MAX_ROWS * 4 + TAIL_BYTES).unwrap();
    let mut d_out = DeviceBuf::alloc(MAX_ROWS * OUT_DIM * 4 + TAIL_BYTES).unwrap();
    let mut d_hidden_ref = DeviceBuf::alloc(MAX_ROWS * N_FF * 4 + TAIL_BYTES).unwrap();
    let mut d_sig_ref = DeviceBuf::alloc(MAX_ROWS * 4 + TAIL_BYTES).unwrap();
    let mut d_out_ref = DeviceBuf::alloc(MAX_ROWS * OUT_DIM * 4 + TAIL_BYTES).unwrap();

    for &bad in &INVALID_ROWS {
        let rc = unsafe {
            ffi::barbatos_qwen4_shexp_batch64_f32(
                d_gate.as_ptr(),
                d_up.as_ptr(),
                d_down.as_ptr(),
                d_ginp.as_ptr() as *const u16,
                d_xq8.as_ptr(),
                d_x.as_ptr() as *const f32,
                d_hidden.as_mut_ptr() as *mut f32,
                d_sig.as_mut_ptr() as *mut f32,
                d_out.as_mut_ptr() as *mut f32,
                bad,
                OUT_DIM as i32,
                N_FF as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        };
        assert_ne!(rc, 0, "shexp_batch64 must reject rows={bad}");
    }

    for &rows in &ROW_CASES {
        let label = format!("shexp_batch64 rows={rows}");
        zero_one(&mut d_out_ref, stream);
        for r in 0..rows {
            unsafe {
                check(ffi::barbatos_q8_0_soa_shexp_fused_1row_f32(
                    d_gate.as_ptr(),
                    d_up.as_ptr(),
                    d_down.as_ptr(),
                    d_ginp.as_ptr() as *const u16,
                    (d_x.as_ptr() as *const f32).add(r * IN_DIM),
                    (d_hidden_ref.as_mut_ptr() as *mut f32).add(r * N_FF),
                    (d_sig_ref.as_mut_ptr() as *mut f32).add(r),
                    (d_out_ref.as_mut_ptr() as *mut f32).add(r * OUT_DIM),
                    OUT_DIM as i32,
                    N_FF as i32,
                    IN_DIM as i32,
                    stream.raw(),
                ))
                .unwrap();
            }
        }
        stream.sync().unwrap();
        let hidden_ref = read_f32(&d_hidden_ref, rows * N_FF, stream);
        let sig_ref = read_f32(&d_sig_ref, rows, stream);
        let out_ref = read_f32(&d_out_ref, rows * OUT_DIM, stream);

        poison_one(&mut d_hidden, stream);
        poison_one(&mut d_sig, stream);
        poison_one(&mut d_out, stream);
        zero_prefix(&mut d_out, rows * OUT_DIM * 4, stream);

        let gate_p = d_gate.as_ptr();
        let sup_p = d_up.as_ptr();
        let sdown_p = d_down.as_ptr();
        let ginp_p = d_ginp.as_ptr() as *const u16;
        let xq8_p = d_xq8.as_ptr();
        let sx_p = d_x.as_ptr() as *const f32;
        let hid_p = d_hidden.as_mut_ptr() as *mut f32;
        let sig_p = d_sig.as_mut_ptr() as *mut f32;
        let sout_p = d_out.as_mut_ptr() as *mut f32;
        let call = |stream: &CudaStream| unsafe {
            check(ffi::barbatos_qwen4_shexp_batch64_f32(
                gate_p,
                sup_p,
                sdown_p,
                ginp_p,
                xq8_p,
                sx_p,
                hid_p,
                sig_p,
                sout_p,
                rows as i32,
                OUT_DIM as i32,
                N_FF as i32,
                IN_DIM as i32,
                stream.raw(),
            ))
            .unwrap();
        };
        call(stream);
        stream.sync().unwrap();

        let hidden = read_f32(&d_hidden, rows * N_FF, stream);
        let sig = read_f32(&d_sig, rows, stream);
        let out = read_f32(&d_out, rows * OUT_DIM, stream);
        check_vs_ref(&format!("{label} hidden"), &hidden, &hidden_ref, 2e-3);
        check_vs_ref(&format!("{label} sig"), &sig, &sig_ref, 1e-3);
        check_vs_ref(&format!("{label} out"), &out, &out_ref, 2e-3);
        check_tail(&format!("{label} out"), &d_out, rows * OUT_DIM * 4, stream);

        poison_one(&mut d_hidden, stream);
        poison_one(&mut d_sig, stream);
        poison_one(&mut d_out, stream);
        zero_prefix(&mut d_out, rows * OUT_DIM * 4, stream);
        let guard = StreamCaptureGuard::begin(stream).unwrap();
        call(stream);
        let graph = guard.finish().unwrap();
        poison_one(&mut d_hidden, stream);
        poison_one(&mut d_sig, stream);
        poison_one(&mut d_out, stream);
        zero_prefix(&mut d_out, rows * OUT_DIM * 4, stream);
        graph.launch(stream).unwrap();
        stream.sync().unwrap();
        let out2 = read_f32(&d_out, rows * OUT_DIM, stream);
        check_bits(&format!("{label} replay vs eager out"), &out2, &out);
        check_tail(
            &format!("{label} replay out"),
            &d_out,
            rows * OUT_DIM * 4,
            stream,
        );
        eprintln!("PASS {label} eager+graph-replay");
    }
}

// ---------------------------------------------------------------------------
// 3. Q8_0 preq batch64 (LM-head nosmem<4> and attn_out <1,4>)
// ---------------------------------------------------------------------------
fn test_gemm_preq_batch64(stream: &CudaStream) {
    const IN_DIM: usize = 2048;
    const ROW_BYTES: usize = (IN_DIM / 32) * 48;
    let mut st = 0x8888u64;
    let x: Vec<f32> = (0..MAX_ROWS * IN_DIM).map(|_| next_f32(&mut st)).collect();
    let d_x = upload(common::f32_as_bytes(&x), stream);
    let mut d_q8 = DeviceBuf::alloc(MAX_ROWS * ROW_BYTES).unwrap();
    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            d_x.as_ptr() as *const f32,
            d_q8.as_mut_ptr(),
            MAX_ROWS as i32,
            IN_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();

    for (i, &out_dim) in [4096usize, 2048].iter().enumerate() {
        let w = build_q8_soa(out_dim, IN_DIM, 0x9000 + i as u64);
        let d_w = upload(&w, stream);
        let mut d_out = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL_BYTES).unwrap();
        let mut d_ref = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL_BYTES).unwrap();

        for &bad in &INVALID_ROWS {
            let rc = unsafe {
                ffi::barbatos_qwen4_gemm_preq_batch64_f32(
                    d_w.as_ptr(),
                    d_q8.as_ptr(),
                    d_out.as_mut_ptr() as *mut f32,
                    bad,
                    out_dim as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            };
            assert_ne!(
                rc, 0,
                "preq_batch64 out_dim={out_dim} must reject rows={bad}"
            );
        }

        for &rows in &ROW_CASES {
            let label = format!("preq_batch64 rows={rows} out_dim={out_dim}");
            for r in 0..rows {
                unsafe {
                    check(ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_w.as_ptr(),
                        (d_q8.as_ptr() as *const u8).add(r * ROW_BYTES) as *const c_void,
                        (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim),
                        1,
                        out_dim as i32,
                        IN_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                }
            }
            stream.sync().unwrap();
            let reference = read_f32(&d_ref, rows * out_dim, stream);

            poison_one(&mut d_out, stream);
            let preq_w = d_w.as_ptr();
            let preq_x = d_q8.as_ptr();
            let preq_o = d_out.as_mut_ptr() as *mut f32;
            let call = |stream: &CudaStream| unsafe {
                check(ffi::barbatos_qwen4_gemm_preq_batch64_f32(
                    preq_w,
                    preq_x,
                    preq_o,
                    rows as i32,
                    out_dim as i32,
                    IN_DIM as i32,
                    stream.raw(),
                ))
                .unwrap();
            };
            call(stream);
            stream.sync().unwrap();
            let eager = read_f32(&d_out, rows * out_dim, stream);
            check_vs_ref(&format!("{label} eager"), &eager, &reference, 1e-3);
            check_tail(
                &format!("{label} eager"),
                &d_out,
                rows * out_dim * 4,
                stream,
            );

            poison_one(&mut d_out, stream);
            let guard = StreamCaptureGuard::begin(stream).unwrap();
            call(stream);
            let graph = guard.finish().unwrap();
            poison_one(&mut d_out, stream);
            graph.launch(stream).unwrap();
            stream.sync().unwrap();
            let replay = read_f32(&d_out, rows * out_dim, stream);
            check_vs_ref(&format!("{label} replay"), &replay, &reference, 1e-3);
            check_bits(&format!("{label} replay vs eager"), &replay, &eager);
            check_tail(
                &format!("{label} replay"),
                &d_out,
                rows * out_dim * 4,
                stream,
            );
            eprintln!("PASS {label} eager+graph-replay");
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Six-way Q6 preq batch64
// ---------------------------------------------------------------------------
fn test_gemm_q6_batch64(stream: &CudaStream) {
    const IN_DIM: usize = 2048;
    const ROW_BYTES: usize = (IN_DIM / 32) * 48;
    const DIMS: [usize; 6] = [8192, 512, 512, 512, 128, 0];

    let mut host = Vec::new();
    let mut offsets = [0usize; 6];
    let mut active = Vec::new();
    for (k, &d) in DIMS.iter().enumerate() {
        if d > 0 {
            active.push(k);
            offsets[k] = host.len();
            let w = build_q8_soa(d, IN_DIM, 0xa000 + k as u64);
            host.extend_from_slice(&w);
        }
    }
    let d_w = upload(&host, stream);
    let mut w_ptrs = [std::ptr::null::<c_void>(); 6];
    for &k in &active {
        w_ptrs[k] = unsafe { (d_w.as_ptr() as *const u8).add(offsets[k]) } as *const c_void;
    }

    let mut st = 0xa100u64;
    let x: Vec<f32> = (0..MAX_ROWS * IN_DIM).map(|_| next_f32(&mut st)).collect();
    let d_x = upload(common::f32_as_bytes(&x), stream);
    let mut d_q8 = DeviceBuf::alloc(MAX_ROWS * ROW_BYTES).unwrap();
    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            d_x.as_ptr() as *const f32,
            d_q8.as_mut_ptr(),
            MAX_ROWS as i32,
            IN_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    stream.sync().unwrap();

    let mut d_out = Vec::new();
    let mut d_ref = Vec::new();
    for &k in &active {
        let bytes = MAX_ROWS * DIMS[k] * 4 + TAIL_BYTES;
        d_out.push(DeviceBuf::alloc(bytes).unwrap());
        d_ref.push(DeviceBuf::alloc(bytes).unwrap());
    }
    let mut out_ptrs = [std::ptr::null_mut::<f32>(); 6];
    let mut ref_ptrs = [std::ptr::null_mut::<f32>(); 6];
    for (pos, &k) in active.iter().enumerate() {
        out_ptrs[k] = d_out[pos].as_mut_ptr() as *mut f32;
        ref_ptrs[k] = d_ref[pos].as_mut_ptr() as *mut f32;
    }
    let d_i32: [i32; 6] = DIMS.map(|v| v as i32);
    let null = std::ptr::null::<c_void>();

    for &bad in &INVALID_ROWS {
        let rc = unsafe {
            ffi::barbatos_qwen4_gemm_q6_batch64_f32(
                w_ptrs[0],
                out_ptrs[0],
                d_i32[0],
                w_ptrs[1],
                out_ptrs[1],
                d_i32[1],
                w_ptrs[2],
                out_ptrs[2],
                d_i32[2],
                w_ptrs[3],
                out_ptrs[3],
                d_i32[3],
                w_ptrs[4],
                out_ptrs[4],
                d_i32[4],
                w_ptrs[5],
                out_ptrs[5],
                d_i32[5],
                d_q8.as_ptr(),
                bad,
                IN_DIM as i32,
                stream.raw(),
            )
        };
        assert_ne!(rc, 0, "q6_batch64 must reject rows={bad}");
    }

    for &rows in &ROW_CASES {
        let label = format!("q6_batch64 rows={rows}");
        for &k in &active {
            let d = DIMS[k];
            for r in 0..rows {
                unsafe {
                    check(ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        w_ptrs[k],
                        (d_q8.as_ptr() as *const u8).add(r * ROW_BYTES) as *const c_void,
                        (ref_ptrs[k]).add(r * d),
                        1,
                        d as i32,
                        IN_DIM as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                }
            }
        }
        stream.sync().unwrap();
        let refs: Vec<Vec<f32>> = active
            .iter()
            .enumerate()
            .map(|(pos, &k)| read_f32(&d_ref[pos], rows * DIMS[k], stream))
            .collect();

        for b in d_out.iter_mut() {
            poison_one(b, stream);
        }
        let q6_x = d_q8.as_ptr();
        let call = |stream: &CudaStream| unsafe {
            check(ffi::barbatos_qwen4_gemm_q6_batch64_f32(
                w_ptrs[0],
                out_ptrs[0],
                d_i32[0],
                w_ptrs[1],
                out_ptrs[1],
                d_i32[1],
                w_ptrs[2],
                out_ptrs[2],
                d_i32[2],
                w_ptrs[3],
                out_ptrs[3],
                d_i32[3],
                w_ptrs[4],
                out_ptrs[4],
                d_i32[4],
                w_ptrs[5],
                out_ptrs[5],
                d_i32[5],
                q6_x,
                rows as i32,
                IN_DIM as i32,
                stream.raw(),
            ))
            .unwrap();
        };
        call(stream);
        stream.sync().unwrap();
        let mut eagers = Vec::new();
        for (pos, &k) in active.iter().enumerate() {
            let n = rows * DIMS[k];
            let got = read_f32(&d_out[pos], n, stream);
            check_vs_ref(&format!("{label} eager slot={k}"), &got, &refs[pos], 1e-3);
            check_tail(
                &format!("{label} eager slot={k}"),
                &d_out[pos],
                n * 4,
                stream,
            );
            eagers.push(got);
        }

        for b in d_out.iter_mut() {
            poison_one(b, stream);
        }
        let guard = StreamCaptureGuard::begin(stream).unwrap();
        call(stream);
        let graph = guard.finish().unwrap();
        for b in d_out.iter_mut() {
            poison_one(b, stream);
        }
        graph.launch(stream).unwrap();
        stream.sync().unwrap();
        for (pos, &k) in active.iter().enumerate() {
            let n = rows * DIMS[k];
            let got = read_f32(&d_out[pos], n, stream);
            check_bits(
                &format!("{label} replay vs eager slot={k}"),
                &got,
                &eagers[pos],
            );
            check_tail(
                &format!("{label} replay slot={k}"),
                &d_out[pos],
                n * 4,
                stream,
            );
        }
        eprintln!("PASS {label} eager+graph-replay");
    }
    let _ = null;
}

// ---------------------------------------------------------------------------
// 5. BF16 GEMM 64
// ---------------------------------------------------------------------------
fn test_bf16_gemm_64(stream: &CudaStream) {
    for (i, &(out_dim, in_dim)) in [(256usize, 2048usize), (32, 2048)].iter().enumerate() {
        let w = build_bf16(out_dim, in_dim, 0xb000 + i as u64);
        let mut st = 0xb100u64;
        let x: Vec<f32> = (0..MAX_ROWS * in_dim).map(|_| next_f32(&mut st)).collect();
        let d_w = upload(&w, stream);
        let d_x = upload(common::f32_as_bytes(&x), stream);
        let mut d_out = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL_BYTES).unwrap();
        let mut d_ref = DeviceBuf::alloc(MAX_ROWS * out_dim * 4 + TAIL_BYTES).unwrap();

        for &bad in &INVALID_ROWS {
            let rc = unsafe {
                ffi::barbatos_bf16_gemm_64_f32(
                    d_w.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_out.as_mut_ptr() as *mut f32,
                    bad,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            };
            assert_ne!(
                rc, 0,
                "bf16_gemm_64 {out_dim}x{in_dim} must reject rows={bad}"
            );
        }

        for &rows in &ROW_CASES {
            let label = format!("bf16_gemm_64 rows={rows} {out_dim}x{in_dim}");
            for r in 0..rows {
                unsafe {
                    check(ffi::barbatos_bf16_gemm_f32(
                        d_w.as_ptr() as *const u16,
                        (d_x.as_ptr() as *const f32).add(r * in_dim),
                        (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim),
                        1,
                        out_dim as i32,
                        in_dim as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                }
            }
            stream.sync().unwrap();
            let reference = read_f32(&d_ref, rows * out_dim, stream);

            poison_one(&mut d_out, stream);
            let bf_w = d_w.as_ptr() as *const u16;
            let bf_x = d_x.as_ptr() as *const f32;
            let bf_o = d_out.as_mut_ptr() as *mut f32;
            let call = |stream: &CudaStream| unsafe {
                check(ffi::barbatos_bf16_gemm_64_f32(
                    bf_w,
                    bf_x,
                    bf_o,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
            };
            call(stream);
            stream.sync().unwrap();
            let eager = read_f32(&d_out, rows * out_dim, stream);
            check_vs_ref(&format!("{label} eager"), &eager, &reference, 3e-3);
            check_tail(
                &format!("{label} eager"),
                &d_out,
                rows * out_dim * 4,
                stream,
            );

            poison_one(&mut d_out, stream);
            let guard = StreamCaptureGuard::begin(stream).unwrap();
            call(stream);
            let graph = guard.finish().unwrap();
            poison_one(&mut d_out, stream);
            graph.launch(stream).unwrap();
            stream.sync().unwrap();
            let replay = read_f32(&d_out, rows * out_dim, stream);
            check_vs_ref(&format!("{label} replay"), &replay, &reference, 3e-3);
            check_bits(&format!("{label} replay vs eager"), &replay, &eager);
            check_tail(
                &format!("{label} replay"),
                &d_out,
                rows * out_dim * 4,
                stream,
            );
            eprintln!("PASS {label} eager+graph-replay");
        }
    }
}

// ---------------------------------------------------------------------------
// 6. MoE native OMMA.SF.16864 vs FP16-dequant at rows 32, 48, 64
// ---------------------------------------------------------------------------
fn make_nvfp4_experts(
    n_embd: usize,
    n_ff: usize,
    n_unique: usize,
    n_exp: usize,
    st: &mut u64,
    stream: &CudaStream,
) -> (Vec<DeviceBuf>, DeviceBuf) {
    let gu_row_bytes = (n_embd / 64) * 36;
    let d_row_bytes = (n_ff / 64) * 36;
    let tail_off = 2 * n_ff * gu_row_bytes + n_embd * d_row_bytes;
    let blob_bytes = (tail_off + 16 + 255) & !255;
    let mut bufs = Vec::with_capacity(n_unique);
    for _ in 0..n_unique {
        let mut h = vec![0u8; blob_bytes];
        for b in 0..(tail_off / 36) {
            let off = b * 36;
            for s in 0..4 {
                h[off + s] = (0x30 + (next_u32(st) & 7)) as u8;
            }
            for q in 0..32 {
                h[off + 4 + q] = (next_u32(st) & 0xFF) as u8;
            }
        }
        let tails: [f32; 4] = [0.15, 0.15, 0.15, 0.0];
        for (i, t) in tails.iter().enumerate() {
            h[tail_off + i * 4..tail_off + (i + 1) * 4].copy_from_slice(&t.to_le_bytes());
        }
        let mut d = DeviceBuf::alloc(blob_bytes).unwrap();
        d.copy_from_host_async(&h, stream).unwrap();
        bufs.push(d);
    }
    let ptrs_h: Vec<u64> = (0..n_exp)
        .map(|e| bufs[e % n_unique].as_ptr() as u64)
        .collect();
    let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
    ptrs_d
        .copy_from_host_async(
            unsafe { std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_h.len() * 8) },
            stream,
        )
        .unwrap();
    stream.sync().unwrap();
    (bufs, ptrs_d)
}

fn test_moe_decode_bench(stream: &CudaStream) {
    // Overlay must be on the FP16-dequant path for the baseline timing.
    if let Ok(v) = std::env::var("BARBATOS_QWEN4_MOE_FP4_DECODE") {
        if v == "1" || v.eq_ignore_ascii_case("true") {
            eprintln!(
                "NOTE: BARBATOS_QWEN4_MOE_FP4_DECODE={v}; overlay baseline may route to mxf4"
            );
        }
    }

    const N_EMBD: usize = 2048;
    const N_FF: usize = 512;
    const N_EXPERT: usize = 256;
    const K: usize = 8;
    let mut rng: u64 = 0x1357_9bdf_2468_ace0;
    let (_bufs, ptrs_d) = make_nvfp4_experts(N_EMBD, N_FF, 8, N_EXPERT, &mut rng, stream);

    for &rows in &[32usize, 48, 64] {
        let mut st = rng ^ (rows as u64).wrapping_mul(0x9e37_79b9);
        let x_h: Vec<f32> = (0..rows * N_EMBD)
            .map(|_| next_f32(&mut st) * 1.5)
            .collect();
        let mut ids_h = Vec::with_capacity(rows * K);
        let mut wts_h = Vec::with_capacity(rows * K);
        for r in 0..rows {
            let mut chosen = Vec::with_capacity(K);
            while chosen.len() < K {
                let e =
                    ((r * 3 + chosen.len() * 31 + next_u32(&mut st) as usize) % N_EXPERT) as i32;
                if !chosen.contains(&e) {
                    chosen.push(e);
                }
            }
            for e in chosen {
                ids_h.push(e);
                wts_h.push(1.0f32 / K as f32);
            }
        }
        let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
        let mut d_ids = DeviceBuf::alloc(ids_h.len() * 4).unwrap();
        let mut d_wts = DeviceBuf::alloc(wts_h.len() * 4).unwrap();
        let mut d_out_ref = DeviceBuf::alloc(rows * N_EMBD * 4).unwrap();
        let mut d_out_mxf = DeviceBuf::alloc(rows * N_EMBD * 4).unwrap();
        let mut scratch_gu = DeviceBuf::alloc(rows * K * N_FF * 4).unwrap();
        let mut scratch_aux = DeviceBuf::alloc(36 * 1024 * 1024).unwrap();
        d_x.copy_from_host_async(common::f32_as_bytes(&x_h), stream)
            .unwrap();
        d_ids
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, ids_h.len() * 4) },
                stream,
            )
            .unwrap();
        d_wts
            .copy_from_host_async(common::f32_as_bytes(&wts_h), stream)
            .unwrap();
        scratch_gu.zero_async(stream).unwrap();
        scratch_aux.zero_async(stream).unwrap();
        stream.sync().unwrap();

        let raw_st = stream.raw();
        let x = d_x.as_ptr() as *const f32;
        let ids = d_ids.as_ptr() as *const i32;
        let wts = d_wts.as_ptr() as *const f32;
        let ptrs = ptrs_d.as_ptr() as *const u64;

        let run_ref = |out: &mut DeviceBuf, gu: &mut DeviceBuf, aux: &mut DeviceBuf| {
            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    x,
                    ids,
                    wts,
                    ptrs,
                    gu.as_mut_ptr() as *mut f32,
                    out.as_mut_ptr() as *mut f32,
                    aux.as_mut_ptr(),
                    rows as i32,
                    N_EMBD as i32,
                    N_FF as i32,
                    K as i32,
                    40,
                    0.0,
                    0.0,
                    raw_st,
                )
            })
            .unwrap();
        };
        let run_mxf = |out: &mut DeviceBuf, gu: &mut DeviceBuf, aux: &mut DeviceBuf| {
            check(unsafe {
                barbatos_moe_prefill_mxf4_f32(
                    x,
                    ids,
                    wts,
                    ptrs,
                    gu.as_mut_ptr() as *mut f32,
                    out.as_mut_ptr() as *mut f32,
                    aux.as_mut_ptr(),
                    36 * 1024 * 1024,
                    rows as i32,
                    N_EMBD as i32,
                    N_FF as i32,
                    K as i32,
                    0.0,
                    0.0,
                    raw_st,
                )
            })
            .unwrap();
        };

        // Parity sanity at batched-decode B.
        run_ref(&mut d_out_ref, &mut scratch_gu, &mut scratch_aux);
        run_mxf(&mut d_out_mxf, &mut scratch_gu, &mut scratch_aux);
        stream.sync().unwrap();
        let ref_h = read_f32(&d_out_ref, rows * N_EMBD, stream);
        let mxf_h = read_f32(&d_out_mxf, rows * N_EMBD, stream);
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in ref_h.iter().zip(mxf_h.iter()) {
            assert!(
                a.is_finite() && b.is_finite(),
                "MoE rows={rows}: non-finite"
            );
            dot += a as f64 * b as f64;
            na += a as f64 * a as f64;
            nb += b as f64 * b as f64;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos >= 0.98, "MoE rows={rows}: cos={cos} < 0.98");

        // Timings (events, stream.sync() before elapsed_ms inside time_ms).
        let ref_ms = time_ms(stream, 3, 25, || {
            run_ref(&mut d_out_ref, &mut scratch_gu, &mut scratch_aux)
        });
        let mxf_ms = time_ms(stream, 3, 25, || {
            run_mxf(&mut d_out_mxf, &mut scratch_gu, &mut scratch_aux)
        });
        let flops = (rows * K) as f64 * 6.0 * N_EMBD as f64 * N_FF as f64;
        eprintln!(
            "BENCH MoE rows={rows:2} (B=64 batch): FP16-dequant={ref_ms:.4}ms ({:.1} TFLOPs) | \
             OMMA.SF.16864={mxf_ms:.4}ms ({:.1} TFLOPs) | speedup={:.3}x | cos={cos:.6} | \
             40-layer equiv={:.2}ms vs {:.2}ms",
            flops / (ref_ms as f64 * 1e-3) / 1e12,
            flops / (mxf_ms as f64 * 1e-3) / 1e12,
            ref_ms / mxf_ms,
            ref_ms * 40.0,
            mxf_ms * 40.0,
        );
    }
}

#[test]
#[ignore = "requires CUDA GPU (batch64 parity and microbenchmark)"]
fn wide_verify_batch64_cuda_parity_and_bench() {
    assert!(device_count().unwrap_or(0) > 0, "no CUDA device available");
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    test_hc_batch64(&stream);
    test_shexp_batch64(&stream);
    test_gemm_preq_batch64(&stream);
    test_gemm_q6_batch64(&stream);
    test_bf16_gemm_64(&stream);
    test_moe_decode_bench(&stream);
    eprintln!("PASS all batch64 CUDA parity + bench");
}
