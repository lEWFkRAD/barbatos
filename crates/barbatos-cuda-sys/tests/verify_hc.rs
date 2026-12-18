#![cfg(target_os = "linux")]
mod common;
use barbatos_cuda_sys::*;
use std::ffi::c_void;

const H_DIM: usize = 2048;
const HC_COUNT: usize = 4;
const HC_DIM: usize = H_DIM * HC_COUNT;
const LOWRANK: usize = 256;
// Leave space beyond 32 for canaries and rejection tests.
const MAX_ROWS: usize = 40;
const POISON: u8 = 0xff;

fn reset_outputs(stream: &CudaStream, buffers: &mut [&mut DeviceBuf]) {
    // Stale eager output must not make a graph which omitted a store look correct.
    let poison = vec![POISON; buffers.iter().map(|b| b.bytes()).max().unwrap()];
    for b in buffers {
        b.copy_from_host_async(&poison[..b.bytes()], stream)
            .unwrap();
    }
    stream.sync().unwrap();
}

fn untouched(buf: &DeviceBuf, used: usize, stream: &CudaStream) {
    let bytes = read_bytes(buf, buf.bytes(), stream);
    assert!(
        bytes[used..].iter().all(|&v| v == POISON),
        "write outside active output"
    );
}

fn build_q8_soa(out_d: usize, in_d: usize, seed: u64) -> Vec<u8> {
    let nb = in_d / 32;
    let mut buf = vec![0u8; out_d * in_d + out_d * nb * 2];
    let mut st = seed;
    for slot in buf.iter_mut().take(out_d * in_d) {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
        *slot = (((st >> 56) as i8) / 3) as u8;
    }
    let d_off = out_d * in_d;
    let scales: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2A00];
    for i in 0..(out_d * nb) {
        let sc = scales[i & 3].to_le_bytes();
        buf[d_off + i * 2] = sc[0];
        buf[d_off + i * 2 + 1] = sc[1];
    }
    buf
}

fn read_f32(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<f32> {
    let mut h = vec![0.0f32; n];
    let bytes = unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr() as *mut u8, n * 4) };
    buf.copy_to_host_async(bytes, stream).unwrap();
    stream.sync().unwrap();
    h
}

fn read_bytes(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<u8> {
    let mut h = vec![0u8; n];
    buf.copy_to_host_async(&mut h, stream).unwrap();
    stream.sync().unwrap();
    h
}

fn check_floats(label: &str, got: &[f32], exp: &[f32]) {
    assert_eq!(got.len(), exp.len(), "{label}: length");
    let mut max = 0.0f32;
    for (i, (&g, &e)) in got.iter().zip(exp).enumerate() {
        assert!(
            g.is_finite() && e.is_finite(),
            "{label}: non-finite at {i}: got={g} exp={e}"
        );
        let d = (g - e).abs();
        assert!(d < 1e-4, "{label}: abs diff {d} at {i}: got={g} exp={e}");
        if d > max {
            max = d;
        }
    }
    eprintln!("{label}: max_abs={max:.7}");
}

fn check_q8_vs_ref(label: &str, got: &[u8], exp: &[u8], blocks: usize) {
    assert!(
        got.len() >= blocks * 48 && exp.len() >= blocks * 48,
        "{label}: short q8 buffer"
    );
    let mut max_s = 0.0f32;
    let mut max_q = 0i32;
    let mut max_d = 0.0f32;
    for b in 0..blocks {
        let o = b * 48;
        let gs = f32::from_le_bytes([got[o + 32], got[o + 33], got[o + 34], got[o + 35]]);
        let es = f32::from_le_bytes([exp[o + 32], exp[o + 33], exp[o + 34], exp[o + 35]]);
        assert!(
            gs.is_finite() && es.is_finite(),
            "{label}: non-finite q8 scale block {b}: got={gs} exp={es}"
        );
        let sd = (gs - es).abs();
        assert!(
            sd <= 1e-6 * es.abs().max(1.0),
            "{label}: q8 block {b} scale diff {sd}: got={gs} exp={es}"
        );
        if sd > max_s {
            max_s = sd;
        }
        for j in 0..32 {
            let gq = got[o + j] as i8;
            let eq = exp[o + j] as i8;
            let qd = (gq as i32 - eq as i32).abs();
            assert!(
                qd <= 1,
                "{label}: q8 block {b} lane {j} q diff {qd}: got={gq} exp={eq}"
            );
            if qd > max_q {
                max_q = qd;
            }
            let dd = ((gq as f32) * gs - (eq as f32) * es).abs();
            assert!(
                dd <= es.abs() * 1.05 + 1e-4,
                "{label}: q8 block {b} lane {j} dequant diff {dd}: got={gq} exp={eq}"
            );
            if dd > max_d {
                max_d = dd;
            }
        }
    }
    eprintln!("{label}: max_scale_diff={max_s:.7} max_q_diff={max_q} max_deq_diff={max_d:.7}");
}

fn check_q8_exact(label: &str, got: &[u8], exp: &[u8], blocks: usize) {
    assert!(
        got.len() >= blocks * 48 && exp.len() >= blocks * 48,
        "{label}: short q8 buffer"
    );
    for b in 0..blocks {
        let o = b * 48;
        let gs = f32::from_le_bytes([got[o + 32], got[o + 33], got[o + 34], got[o + 35]]);
        let es = f32::from_le_bytes([exp[o + 32], exp[o + 33], exp[o + 34], exp[o + 35]]);
        assert!(
            gs.is_finite() && es.is_finite(),
            "{label}: non-finite q8 scale block {b}: got={gs} exp={es}"
        );
        for i in 0..36 {
            assert_eq!(
                got[o + i],
                exp[o + i],
                "{label}: q8 block {b} byte {i} got={} exp={}",
                got[o + i],
                exp[o + i]
            );
        }
    }
}

fn check_f32_exact(label: &str, got: &[f32], exp: &[f32]) {
    assert_eq!(got.len(), exp.len(), "{label}: length");
    for (i, (&g, &e)) in got.iter().zip(exp).enumerate() {
        assert!(
            g.is_finite() && e.is_finite(),
            "{label}: non-finite at {i}: got={g} exp={e}"
        );
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "{label}: bit diff at {i}: got={g} exp={e}"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn check_outputs(
    label: &str,
    rows: usize,
    inject: bool,
    mixed: bool,
    stream: &CudaStream,
    q8_src: &DeviceBuf,
    d_z: &DeviceBuf,
    d_inj_out: &DeviceBuf,
    d_mixed: &DeviceBuf,
    d_z_ref: &DeviceBuf,
    d_inj_ref: &DeviceBuf,
    d_mixed_ref: &DeviceBuf,
    d_q8_ref: &DeviceBuf,
) {
    let z = read_f32(d_z, rows * LOWRANK, stream);
    let zr = read_f32(d_z_ref, rows * LOWRANK, stream);
    check_floats(&format!("{label} z"), &z, &zr);
    if inject {
        let i = read_f32(d_inj_out, rows * HC_COUNT, stream);
        let ir = read_f32(d_inj_ref, rows * HC_COUNT, stream);
        check_floats(&format!("{label} inj"), &i, &ir);
    }
    if mixed {
        let m = read_f32(d_mixed, rows * H_DIM, stream);
        let mr = read_f32(d_mixed_ref, rows * H_DIM, stream);
        check_floats(&format!("{label} mixed"), &m, &mr);
    }
    let blocks = rows * (H_DIM / 32);
    let q = read_bytes(q8_src, blocks * 48, stream);
    let qr = read_bytes(d_q8_ref, blocks * 48, stream);
    check_q8_vs_ref(&format!("{label} q8"), &q, &qr, blocks);
}

#[allow(clippy::too_many_arguments)]
fn launch(
    verify: bool,
    rows: usize,
    inject: bool,
    mixed: bool,
    stream: &CudaStream,
    d_down_w: &DeviceBuf,
    d_up_w: &DeviceBuf,
    d_inj_w: &DeviceBuf,
    d_h_norm: &DeviceBuf,
    d_acts: &mut DeviceBuf,
    d_z: &mut DeviceBuf,
    d_inj_out: &mut DeviceBuf,
    d_mixed: &mut DeviceBuf,
    d_q8_legacy: &mut DeviceBuf,
) {
    let inj_ptr = if inject {
        d_inj_w.as_ptr() as *const u16
    } else {
        std::ptr::null()
    };
    let inj_out = if inject {
        d_inj_out.as_mut_ptr() as *mut f32
    } else {
        std::ptr::null_mut()
    };
    let mixed_ptr = if mixed {
        d_mixed.as_mut_ptr() as *mut f32
    } else {
        std::ptr::null_mut()
    };
    if verify {
        check(unsafe {
            ffi::barbatos_qwen4_hc_verify32_f32(
                d_down_w.as_ptr(),
                d_up_w.as_ptr(),
                inj_ptr,
                d_h_norm.as_ptr() as *const f32,
                d_acts.as_mut_ptr(),
                d_z.as_mut_ptr() as *mut f32,
                inj_out,
                mixed_ptr,
                rows as i32,
                stream.raw(),
            )
        })
        .unwrap();
    } else {
        check(unsafe {
            ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                d_down_w.as_ptr(),
                inj_ptr,
                d_acts.as_ptr(),
                d_h_norm.as_ptr() as *const f32,
                d_z.as_mut_ptr() as *mut f32,
                inj_out,
                rows as i32,
                LOWRANK as i32,
                HC_DIM as i32,
                HC_COUNT as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                d_up_w.as_ptr(),
                d_z.as_ptr() as *const f32,
                d_h_norm.as_ptr() as *const f32,
                mixed_ptr,
                d_q8_legacy.as_mut_ptr(),
                rows as i32,
                H_DIM as i32,
                LOWRANK as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_case(
    rows: usize,
    verify: bool,
    inject: bool,
    mixed: bool,
    stream: &CudaStream,
    acts0: &[u8],
    d_down_w: &DeviceBuf,
    d_up_w: &DeviceBuf,
    d_inj_w: &DeviceBuf,
    d_h_norm: &DeviceBuf,
    d_acts: &mut DeviceBuf,
    d_z: &mut DeviceBuf,
    d_inj_out: &mut DeviceBuf,
    d_mixed: &mut DeviceBuf,
    d_q8_legacy: &mut DeviceBuf,
    d_z_ref: &mut DeviceBuf,
    d_inj_ref: &mut DeviceBuf,
    d_mixed_ref: &mut DeviceBuf,
    d_q8_ref: &mut DeviceBuf,
) {
    let in_bytes = rows * (HC_DIM / 32) * 48;
    d_acts
        .copy_from_host_async(&acts0[..in_bytes], stream)
        .unwrap();
    stream.sync().unwrap();
    let inj_ptr = if inject {
        d_inj_w.as_ptr() as *const u16
    } else {
        std::ptr::null()
    };
    for r in 0..rows {
        let ref_inj = if inject {
            unsafe { (d_inj_ref.as_mut_ptr() as *mut f32).add(r * HC_COUNT) }
        } else {
            std::ptr::null_mut()
        };
        unsafe {
            check(ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                d_down_w.as_ptr(),
                inj_ptr,
                (d_acts.as_ptr() as *const u8).add(r * (HC_DIM / 32) * 48) as *const c_void,
                (d_h_norm.as_ptr() as *const f32).add(r * HC_DIM),
                (d_z_ref.as_mut_ptr() as *mut f32).add(r * LOWRANK),
                ref_inj,
                1,
                LOWRANK as i32,
                HC_DIM as i32,
                HC_COUNT as i32,
                stream.raw(),
            ))
            .unwrap();
            check(ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                d_up_w.as_ptr(),
                (d_z_ref.as_ptr() as *const f32).add(r * LOWRANK),
                (d_h_norm.as_ptr() as *const f32).add(r * HC_DIM),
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
    let base = format!("rows={rows} verify={verify} inject={inject} mixed={mixed}");
    let check_bounds =
        |z: &DeviceBuf, inj: &DeviceBuf, mix: &DeviceBuf, acts: &DeviceBuf, legacy: &DeviceBuf| {
            untouched(z, rows * LOWRANK * 4, stream);
            untouched(inj, if inject { rows * HC_COUNT * 4 } else { 0 }, stream);
            untouched(mix, if mixed { rows * H_DIM * 4 } else { 0 }, stream);
            let written = rows * (H_DIM / 32) * 48;
            untouched(legacy, if verify { 0 } else { written }, stream);
            let after = read_bytes(acts, acts0.len(), stream);
            let bound = if verify { written } else { 0 };
            assert!(
                after[bound..] == acts0[bound..],
                "{base} activation tail changed"
            );
        };
    reset_outputs(stream, &mut [d_z, d_inj_out, d_mixed, d_q8_legacy]);
    d_acts.copy_from_host_async(acts0, stream).unwrap();
    stream.sync().unwrap();
    launch(
        verify,
        rows,
        inject,
        mixed,
        stream,
        d_down_w,
        d_up_w,
        d_inj_w,
        d_h_norm,
        d_acts,
        d_z,
        d_inj_out,
        d_mixed,
        d_q8_legacy,
    );
    stream.sync().unwrap();
    check_outputs(
        &format!("{base} eager"),
        rows,
        inject,
        mixed,
        stream,
        if verify { &*d_acts } else { &*d_q8_legacy },
        d_z,
        d_inj_out,
        d_mixed,
        d_z_ref,
        d_inj_ref,
        d_mixed_ref,
        d_q8_ref,
    );

    let blocks = rows * (H_DIM / 32);
    let z_eager = read_f32(d_z, rows * LOWRANK, stream);
    let inj_eager = if inject {
        Some(read_f32(d_inj_out, rows * HC_COUNT, stream))
    } else {
        None
    };
    let mixed_eager = if mixed {
        Some(read_f32(d_mixed, rows * H_DIM, stream))
    } else {
        None
    };
    let q8_eager = read_bytes(
        if verify { &*d_acts } else { &*d_q8_legacy },
        blocks * 48,
        stream,
    );

    check_bounds(d_z, d_inj_out, d_mixed, d_acts, d_q8_legacy);
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    launch(
        verify,
        rows,
        inject,
        mixed,
        stream,
        d_down_w,
        d_up_w,
        d_inj_w,
        d_h_norm,
        d_acts,
        d_z,
        d_inj_out,
        d_mixed,
        d_q8_legacy,
    );
    let graph = guard.finish().unwrap();
    reset_outputs(stream, &mut [d_z, d_inj_out, d_mixed, d_q8_legacy]);
    d_acts.copy_from_host_async(acts0, stream).unwrap();
    stream.sync().unwrap();
    graph.launch(stream).unwrap();
    stream.sync().unwrap();
    check_bounds(d_z, d_inj_out, d_mixed, d_acts, d_q8_legacy);
    check_outputs(
        &format!("{base} replay"),
        rows,
        inject,
        mixed,
        stream,
        if verify { &*d_acts } else { &*d_q8_legacy },
        d_z,
        d_inj_out,
        d_mixed,
        d_z_ref,
        d_inj_ref,
        d_mixed_ref,
        d_q8_ref,
    );
    let z_replay = read_f32(d_z, rows * LOWRANK, stream);
    check_f32_exact(&format!("{base} replay vs eager z"), &z_replay, &z_eager);
    if inject {
        let inj_replay = read_f32(d_inj_out, rows * HC_COUNT, stream);
        check_f32_exact(
            &format!("{base} replay vs eager inj"),
            &inj_replay,
            inj_eager.as_ref().unwrap(),
        );
    }
    if mixed {
        let mixed_replay = read_f32(d_mixed, rows * H_DIM, stream);
        check_f32_exact(
            &format!("{base} replay vs eager mixed"),
            &mixed_replay,
            mixed_eager.as_ref().unwrap(),
        );
    }
    let q8_replay = read_bytes(
        if verify { &*d_acts } else { &*d_q8_legacy },
        blocks * 48,
        stream,
    );
    check_q8_exact(
        &format!("{base} replay vs eager q8"),
        &q8_replay,
        &q8_eager,
        blocks,
    );
    eprintln!("PASS hc {base} eager+replay");
}

#[test]
#[ignore = "requires CUDA GPU (HC wide parity test)"]
fn wide_verify_hc_parity() {
    assert!(device_count().unwrap() > 0, "no CUDA device available");
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.8
    };
    let f32_to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };

    let h_down_w = build_q8_soa(LOWRANK, HC_DIM, 0x1111);
    let h_up_w = build_q8_soa(HC_DIM, LOWRANK, 0x2222);
    let h_inj_w: Vec<u16> = (0..HC_COUNT * HC_DIM)
        .map(|_| f32_to_bf16(next_f() * 0.1))
        .collect();
    let h_norm: Vec<f32> = (0..MAX_ROWS * HC_DIM).map(|_| next_f()).collect();
    let inj_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(h_inj_w.as_ptr() as *const u8, h_inj_w.len() * 2) };

    let (mut d_down_w, mut d_up_w) = (
        DeviceBuf::alloc(h_down_w.len()).unwrap(),
        DeviceBuf::alloc(h_up_w.len()).unwrap(),
    );
    let (mut d_inj_w, mut d_h_norm) = (
        DeviceBuf::alloc(inj_bytes.len()).unwrap(),
        DeviceBuf::alloc(h_norm.len() * 4).unwrap(),
    );
    d_down_w.copy_from_host_async(&h_down_w, &stream).unwrap();
    d_up_w.copy_from_host_async(&h_up_w, &stream).unwrap();
    d_inj_w.copy_from_host_async(inj_bytes, &stream).unwrap();
    d_h_norm
        .copy_from_host_async(common::f32_as_bytes(&h_norm), &stream)
        .unwrap();

    let (mut d_acts, mut d_z) = (
        DeviceBuf::alloc(MAX_ROWS * (HC_DIM / 32) * 48).unwrap(),
        DeviceBuf::alloc(MAX_ROWS * LOWRANK * 4).unwrap(),
    );
    let (mut d_inj_out, mut d_mixed) = (
        DeviceBuf::alloc(MAX_ROWS * HC_COUNT * 4).unwrap(),
        DeviceBuf::alloc(MAX_ROWS * H_DIM * 4).unwrap(),
    );
    let (mut d_q8_legacy, mut d_z_ref) = (
        DeviceBuf::alloc(MAX_ROWS * (H_DIM / 32) * 48).unwrap(),
        DeviceBuf::alloc(MAX_ROWS * LOWRANK * 4).unwrap(),
    );
    let (mut d_inj_ref, mut d_mixed_ref) = (
        DeviceBuf::alloc(MAX_ROWS * HC_COUNT * 4).unwrap(),
        DeviceBuf::alloc(MAX_ROWS * H_DIM * 4).unwrap(),
    );
    let mut d_q8_ref = DeviceBuf::alloc(MAX_ROWS * (H_DIM / 32) * 48).unwrap();

    check(unsafe {
        ffi::barbatos_quantize_q8_1_f32(
            d_h_norm.as_ptr() as *const f32,
            d_acts.as_mut_ptr(),
            MAX_ROWS as i32,
            HC_DIM as i32,
            stream.raw(),
        )
    })
    .unwrap();
    let mut acts0 = vec![0u8; MAX_ROWS * (HC_DIM / 32) * 48];
    d_acts.copy_to_host_async(&mut acts0, &stream).unwrap();
    stream.sync().unwrap();

    for invalid in [0, 24, 25, 27, 29, 31, 33, 34] {
        let rc = unsafe {
            ffi::barbatos_qwen4_hc_verify32_f32(
                d_down_w.as_ptr(),
                d_up_w.as_ptr(),
                std::ptr::null(),
                d_h_norm.as_ptr() as *const f32,
                d_acts.as_mut_ptr(),
                d_z.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                invalid,
                stream.raw(),
            )
        };
        assert_ne!(rc, 0, "verify32 must reject {invalid} rows");
    }

    for &rows in &[26usize, 28, 30, 32] {
        for &inject in &[true, false] {
            for &mixed in &[true, false] {
                run_case(
                    rows,
                    true,
                    inject,
                    mixed,
                    &stream,
                    &acts0,
                    &d_down_w,
                    &d_up_w,
                    &d_inj_w,
                    &d_h_norm,
                    &mut d_acts,
                    &mut d_z,
                    &mut d_inj_out,
                    &mut d_mixed,
                    &mut d_q8_legacy,
                    &mut d_z_ref,
                    &mut d_inj_ref,
                    &mut d_mixed_ref,
                    &mut d_q8_ref,
                );
            }
        }
    }
    for &inject in &[true, false] {
        run_case(
            24,
            false,
            inject,
            true,
            &stream,
            &acts0,
            &d_down_w,
            &d_up_w,
            &d_inj_w,
            &d_h_norm,
            &mut d_acts,
            &mut d_z,
            &mut d_inj_out,
            &mut d_mixed,
            &mut d_q8_legacy,
            &mut d_z_ref,
            &mut d_inj_ref,
            &mut d_mixed_ref,
            &mut d_q8_ref,
        );
    }
}
