#![cfg(target_os = "linux")]
mod common;

use barbatos_cuda_sys::*;
use std::ffi::c_void;

const IN_DIM: usize = 2048;
const MAX_ROWS: usize = 34;
const ROW_CASES: [usize; 5] = [24, 26, 28, 30, 32];
const OUT_DIMS: [usize; 2] = [4096, 4113];
const Q8_ROW_BYTES: usize = (IN_DIM / 32) * 48;
const TAIL_BYTES: usize = 256;
const POISON: u8 = 0xff;

fn build_q8_soa(out_d: usize, in_d: usize, seed: u64) -> Vec<u8> {
    let nb = in_d / 32;
    let mut buf = vec![0u8; out_d * (in_d + nb * 2)];
    let mut st = seed;
    for b in buf[..out_d * in_d].iter_mut() {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *b = (((st >> 56) as i8) / 3) as u8;
    }
    let scales: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2A00];
    let d_off = out_d * in_d;
    for i in 0..(out_d * nb) {
        let sc = scales[i & 3].to_le_bytes();
        buf[d_off + i * 2] = sc[0];
        buf[d_off + i * 2 + 1] = sc[1];
    }
    buf
}

fn read_f32(buf: &DeviceBuf, n: usize, stream: &CudaStream) -> Vec<f32> {
    let mut b = vec![0u8; n * 4];
    buf.copy_to_host_async(&mut b, stream).unwrap();
    stream.sync().unwrap();
    common::bytes_as_f32(&b)
}

fn poison_one(buf: &mut DeviceBuf, stream: &CudaStream) {
    let p = vec![POISON; buf.bytes()];
    buf.copy_from_host_async(&p, stream).unwrap();
    stream.sync().unwrap();
}

fn poison_slice(bufs: &mut [DeviceBuf], stream: &CudaStream) {
    let max = bufs.iter().map(|b| b.bytes()).max().unwrap_or(0);
    let p = vec![POISON; max];
    for b in bufs.iter_mut() {
        let n = b.bytes();
        b.copy_from_host_async(&p[..n], stream).unwrap();
    }
    stream.sync().unwrap();
}

fn check_tail(label: &str, buf: &DeviceBuf, used_bytes: usize, stream: &CudaStream) {
    let mut all = vec![0u8; buf.bytes()];
    buf.copy_to_host_async(&mut all, stream).unwrap();
    stream.sync().unwrap();
    if let Some(pos) = all[used_bytes..].iter().position(|&b| b != POISON) {
        let at = used_bytes + pos;
        panic!(
            "{label}: trailing byte corrupted at offset {at} (0x{:02x})",
            all[at]
        );
    }
}

fn check_vs_ref(label: &str, got: &[f32], reference: &[f32]) {
    assert_eq!(got.len(), reference.len(), "{label}: length");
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
        ref_max > 1e-3,
        "{label}: reference is trivially small max_abs={ref_max}"
    );
    let tol = 1e-3 * ref_max.max(1.0);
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

struct PreqCase {
    out_dim: usize,
    d_w: DeviceBuf,
    d_out: DeviceBuf,
    d_ref: DeviceBuf,
}

fn alloc_preq_case(out_dim: usize, seed: u64, stream: &CudaStream) -> PreqCase {
    let w = build_q8_soa(out_dim, IN_DIM, seed);
    let mut d_w = DeviceBuf::alloc(w.len()).unwrap();
    d_w.copy_from_host_async(&w, stream).unwrap();
    stream.sync().unwrap();
    let bytes = MAX_ROWS * out_dim * 4 + TAIL_BYTES;
    let d_out = DeviceBuf::alloc(bytes).unwrap();
    let d_ref = DeviceBuf::alloc(bytes).unwrap();
    PreqCase {
        out_dim,
        d_w,
        d_out,
        d_ref,
    }
}

fn run_preq_case(
    rows: usize,
    case: &mut PreqCase,
    d_q8: &DeviceBuf,
    use_control: bool,
    stream: &CudaStream,
) {
    let out_dim = case.out_dim;
    for r in 0..rows {
        let x_row = unsafe { (d_q8.as_ptr() as *const u8).add(r * Q8_ROW_BYTES) } as *const c_void;
        let out_row = unsafe { (case.d_ref.as_mut_ptr() as *mut f32).add(r * out_dim) };
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                case.d_w.as_ptr(),
                x_row,
                out_row,
                1,
                out_dim as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
    }
    stream.sync().unwrap();
    let reference = read_f32(&case.d_ref, rows * out_dim, stream);

    let label = format!("preq rows={rows} out_dim={out_dim}");
    poison_one(&mut case.d_out, stream);
    let rc = unsafe {
        if use_control {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                case.d_w.as_ptr(),
                d_q8.as_ptr(),
                case.d_out.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        } else {
            ffi::barbatos_qwen4_gemm_preq_verify32_f32(
                case.d_w.as_ptr(),
                d_q8.as_ptr(),
                case.d_out.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        }
    };
    check(rc).unwrap();
    stream.sync().unwrap();
    let eager = read_f32(&case.d_out, rows * out_dim, stream);
    check_vs_ref(&format!("{label} eager"), &eager, &reference);
    check_tail(
        &format!("{label} eager"),
        &case.d_out,
        rows * out_dim * 4,
        stream,
    );

    stream.sync().unwrap();
    poison_one(&mut case.d_out, stream);
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    let rc = unsafe {
        if use_control {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                case.d_w.as_ptr(),
                d_q8.as_ptr(),
                case.d_out.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        } else {
            ffi::barbatos_qwen4_gemm_preq_verify32_f32(
                case.d_w.as_ptr(),
                d_q8.as_ptr(),
                case.d_out.as_mut_ptr() as *mut f32,
                rows as i32,
                out_dim as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        }
    };
    check(rc).unwrap();
    let graph = guard.finish().unwrap();
    poison_one(&mut case.d_out, stream);
    graph.launch(stream).unwrap();
    stream.sync().unwrap();
    let replay = read_f32(&case.d_out, rows * out_dim, stream);
    check_vs_ref(&format!("{label} replay"), &replay, &reference);
    check_tail(
        &format!("{label} replay"),
        &case.d_out,
        rows * out_dim * 4,
        stream,
    );
    check_bits(&format!("{label} replay vs eager"), &replay, &eager);
}

struct Topo {
    name: &'static str,
    dims: [usize; 6],
    offsets: [usize; 6],
    active: Vec<usize>,
    d_w: DeviceBuf,
    d_out: Vec<DeviceBuf>,
    d_ref: Vec<DeviceBuf>,
}

fn make_topo(name: &'static str, dims: [usize; 6], seed: u64, stream: &CudaStream) -> Topo {
    let mut offsets = [0usize; 6];
    let mut host = Vec::new();
    let mut active = Vec::new();
    for (k, &d) in dims.iter().enumerate() {
        if d > 0 {
            active.push(k);
            offsets[k] = host.len();
            let w = build_q8_soa(d, IN_DIM, seed ^ ((k as u64 + 1) * 0x1111));
            host.extend_from_slice(&w);
        }
    }
    assert!(!host.is_empty(), "{name}: topology has no active slots");
    let mut d_w = DeviceBuf::alloc(host.len()).unwrap();
    d_w.copy_from_host_async(&host, stream).unwrap();
    stream.sync().unwrap();
    let mut d_out = Vec::new();
    let mut d_ref = Vec::new();
    for &k in &active {
        let bytes = MAX_ROWS * dims[k] * 4 + TAIL_BYTES;
        d_out.push(DeviceBuf::alloc(bytes).unwrap());
        d_ref.push(DeviceBuf::alloc(bytes).unwrap());
    }
    Topo {
        name,
        dims,
        offsets,
        active,
        d_w,
        d_out,
        d_ref,
    }
}

fn topo_dims_i32(topo: &Topo) -> [i32; 6] {
    let mut d = [0i32; 6];
    for (k, v) in d.iter_mut().enumerate() {
        *v = topo.dims[k] as i32;
    }
    d
}

fn topo_w_ptrs(topo: &Topo) -> [*const c_void; 6] {
    let mut p = [std::ptr::null::<c_void>(); 6];
    let base = topo.d_w.as_ptr() as *const u8;
    for &k in &topo.active {
        p[k] = unsafe { base.add(topo.offsets[k]) } as *const c_void;
    }
    p
}

fn topo_out_ptrs(topo: &mut Topo) -> [*mut f32; 6] {
    let active = topo.active.clone();
    let mut p = [std::ptr::null_mut::<f32>(); 6];
    for (pos, &k) in active.iter().enumerate() {
        p[k] = topo.d_out[pos].as_mut_ptr() as *mut f32;
    }
    p
}

fn topo_ref_ptrs(topo: &mut Topo) -> [*mut f32; 6] {
    let active = topo.active.clone();
    let mut p = [std::ptr::null_mut::<f32>(); 6];
    for (pos, &k) in active.iter().enumerate() {
        p[k] = topo.d_ref[pos].as_mut_ptr() as *mut f32;
    }
    p
}

#[allow(clippy::too_many_arguments)]
fn call_q6(
    verify: bool,
    w: &[*const c_void; 6],
    out: &[*mut f32; 6],
    d: &[i32; 6],
    x_q8: *const c_void,
    rows: i32,
    in_dim: i32,
    stream: &CudaStream,
) -> i32 {
    unsafe {
        if verify {
            ffi::barbatos_qwen4_gemm_q6_verify32_f32(
                w[0],
                out[0],
                d[0],
                w[1],
                out[1],
                d[1],
                w[2],
                out[2],
                d[2],
                w[3],
                out[3],
                d[3],
                w[4],
                out[4],
                d[4],
                w[5],
                out[5],
                d[5],
                x_q8,
                rows,
                in_dim,
                stream.raw(),
            )
        } else {
            ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                w[0],
                out[0],
                d[0],
                w[1],
                out[1],
                d[1],
                w[2],
                out[2],
                d[2],
                w[3],
                out[3],
                d[3],
                w[4],
                out[4],
                d[4],
                w[5],
                out[5],
                d[5],
                x_q8,
                rows,
                in_dim,
                stream.raw(),
            )
        }
    }
}

fn run_q6_case(
    rows: usize,
    topo: &mut Topo,
    d_q8: &DeviceBuf,
    use_control: bool,
    stream: &CudaStream,
) {
    let active = topo.active.clone();
    let dims = topo.dims;
    let w_ptrs = topo_w_ptrs(topo);
    let ref_ptrs = topo_ref_ptrs(topo);

    for &k in active.iter() {
        let d = dims[k];
        let ref_base = ref_ptrs[k];
        for r in 0..rows {
            let x_row =
                unsafe { (d_q8.as_ptr() as *const u8).add(r * Q8_ROW_BYTES) } as *const c_void;
            let out_row = unsafe { ref_base.add(r * d) };
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    w_ptrs[k],
                    x_row,
                    out_row,
                    1,
                    d as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
    }
    stream.sync().unwrap();

    let mut references: Vec<Vec<f32>> = Vec::new();
    for (pos, &k) in active.iter().enumerate() {
        references.push(read_f32(&topo.d_ref[pos], rows * dims[k], stream));
    }

    let dims_i32 = topo_dims_i32(topo);
    let label_base = format!("q6 {} rows={rows}", topo.name);

    poison_slice(&mut topo.d_out, stream);
    let out_ptrs = topo_out_ptrs(topo);
    let rc = call_q6(
        !use_control,
        &w_ptrs,
        &out_ptrs,
        &dims_i32,
        d_q8.as_ptr(),
        rows as i32,
        IN_DIM as i32,
        stream,
    );
    check(rc).unwrap();
    stream.sync().unwrap();
    let mut eagers: Vec<Vec<f32>> = Vec::new();
    for (pos, &k) in active.iter().enumerate() {
        let n = rows * dims[k];
        let got = read_f32(&topo.d_out[pos], n, stream);
        let slot_label = format!("{label_base} eager slot={k} d={}", dims[k]);
        check_vs_ref(&slot_label, &got, &references[pos]);
        check_tail(&slot_label, &topo.d_out[pos], n * 4, stream);
        eagers.push(got);
    }

    stream.sync().unwrap();
    poison_slice(&mut topo.d_out, stream);
    let guard = StreamCaptureGuard::begin(stream).unwrap();
    let out_ptrs = topo_out_ptrs(topo);
    let rc = call_q6(
        !use_control,
        &w_ptrs,
        &out_ptrs,
        &dims_i32,
        d_q8.as_ptr(),
        rows as i32,
        IN_DIM as i32,
        stream,
    );
    check(rc).unwrap();
    let graph = guard.finish().unwrap();
    poison_slice(&mut topo.d_out, stream);
    graph.launch(stream).unwrap();
    stream.sync().unwrap();
    for (pos, &k) in active.iter().enumerate() {
        let n = rows * dims[k];
        let got = read_f32(&topo.d_out[pos], n, stream);
        let slot_label = format!("{label_base} replay slot={k} d={}", dims[k]);
        check_vs_ref(&slot_label, &got, &references[pos]);
        check_tail(&slot_label, &topo.d_out[pos], n * 4, stream);
        check_bits(&format!("{slot_label} replay vs eager"), &got, &eagers[pos]);
    }
}

#[test]
#[ignore = "requires CUDA GPU (wide GEMM32 parity test)"]
fn wide_verify_gemm32_parity() {
    assert!(device_count().unwrap() > 0, "no CUDA device available");
    init_device(0).unwrap();
    let stream = CudaStream::new().unwrap();

    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_f = || -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.8
    };
    let x: Vec<f32> = (0..MAX_ROWS * IN_DIM).map(|_| next_f()).collect();
    let mut d_x = DeviceBuf::alloc(x.len() * 4).unwrap();
    d_x.copy_from_host_async(common::f32_as_bytes(&x), &stream)
        .unwrap();
    stream.sync().unwrap();
    let mut d_q8 = DeviceBuf::alloc(MAX_ROWS * Q8_ROW_BYTES).unwrap();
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
    drop(d_x);

    let call_preq_verify = |rows: i32,
                            out_dim: i32,
                            in_dim: i32,
                            w: *const c_void,
                            x_q8: *const c_void,
                            out: *mut f32|
     -> i32 {
        unsafe {
            ffi::barbatos_qwen4_gemm_preq_verify32_f32(
                w,
                x_q8,
                out,
                rows,
                out_dim,
                in_dim,
                stream.raw(),
            )
        }
    };

    for (i, &out_dim) in OUT_DIMS.iter().enumerate() {
        let mut case = alloc_preq_case(out_dim, 0x1010_0000u64 + (i as u64) * 0x1000, &stream);
        if out_dim == 4096 {
            let out_dim_i32 = case.out_dim as i32;
            let w = case.d_w.as_ptr();
            let out = case.d_out.as_mut_ptr() as *mut f32;
            let x8 = d_q8.as_ptr();
            for invalid in [0i32, -2, 24, 25, 27, 29, 31, 33, 34] {
                let rc = call_preq_verify(invalid, out_dim_i32, IN_DIM as i32, w, x8, out);
                assert_ne!(rc, 0, "preq verify32 must reject rows={invalid}");
            }
            let rc = call_preq_verify(26, 2048, IN_DIM as i32, w, x8, out);
            assert_ne!(rc, 0, "preq verify32 must reject out_dim=2048");
            let rc = call_preq_verify(26, out_dim_i32, 96, w, x8, out);
            assert_ne!(rc, 0, "preq verify32 must reject in_dim=96");
            let rc = call_preq_verify(26, out_dim_i32, IN_DIM as i32, std::ptr::null(), x8, out);
            assert_ne!(rc, 0, "preq verify32 must reject null w");
            let rc = call_preq_verify(26, out_dim_i32, IN_DIM as i32, w, std::ptr::null(), out);
            assert_ne!(rc, 0, "preq verify32 must reject null x_q8");
            let rc = call_preq_verify(26, out_dim_i32, IN_DIM as i32, w, x8, std::ptr::null_mut());
            assert_ne!(rc, 0, "preq verify32 must reject null out");
            stream.sync().unwrap();
        }
        for rows in ROW_CASES {
            run_preq_case(rows, &mut case, &d_q8, rows == 24, &stream);
        }
        drop(case);
    }

    let call_q6_reject = |rows: i32,
                          in_dim: i32,
                          d: [i32; 6],
                          w: [*const c_void; 6],
                          out: [*mut f32; 6],
                          x_q8: *const c_void|
     -> i32 {
        unsafe {
            ffi::barbatos_qwen4_gemm_q6_verify32_f32(
                w[0],
                out[0],
                d[0],
                w[1],
                out[1],
                d[1],
                w[2],
                out[2],
                d[2],
                w[3],
                out[3],
                d[3],
                w[4],
                out[4],
                d[4],
                w[5],
                out[5],
                d[5],
                x_q8,
                rows,
                in_dim,
                stream.raw(),
            )
        }
    };

    let topologies: [(&str, [usize; 6], u64); 3] = [
        ("gdn", [8192, 4096, 32, 32, 0, 0], 0x2100),
        ("qsa", [8192, 512, 512, 512, 128, 0], 0x2200),
        ("tail", [2048, 1024, 512, 256, 64, 19], 0x2300),
    ];
    for &(name, dims, seed) in &topologies {
        let mut topo = make_topo(name, dims, seed, &stream);
        if name == "tail" {
            let tail_dims_i32 = topo_dims_i32(&topo);
            let tail_w = topo_w_ptrs(&topo);
            let tail_out = topo_out_ptrs(&mut topo);
            let x8 = d_q8.as_ptr();
            for invalid in [0i32, -2, 24, 25, 27, 29, 31, 33, 34] {
                let rc =
                    call_q6_reject(invalid, IN_DIM as i32, tail_dims_i32, tail_w, tail_out, x8);
                assert_ne!(rc, 0, "q6 verify32 must reject rows={invalid}");
            }
            let rc = call_q6_reject(26, 96, tail_dims_i32, tail_w, tail_out, x8);
            assert_ne!(rc, 0, "q6 verify32 must reject in_dim=96");

            let small_d = [1024i32, 0, 0, 0, 0, 0];
            let mut small_w = [std::ptr::null::<c_void>(); 6];
            small_w[0] = tail_w[0];
            let mut small_out = [std::ptr::null_mut::<f32>(); 6];
            small_out[0] = tail_out[0];
            let rc = call_q6_reject(26, IN_DIM as i32, small_d, small_w, small_out, x8);
            assert_ne!(rc, 0, "q6 verify32 must reject total_t < 200");

            let neg_d = [-16i32, 0, 0, 0, 0, 0];
            let rc = call_q6_reject(26, IN_DIM as i32, neg_d, small_w, small_out, x8);
            assert_ne!(rc, 0, "q6 verify32 must reject negative d0");

            let mut null_w = tail_w;
            null_w[0] = std::ptr::null();
            let rc = call_q6_reject(26, IN_DIM as i32, tail_dims_i32, null_w, tail_out, x8);
            assert_ne!(rc, 0, "q6 verify32 must reject d0>0 with null w0");

            let mut null_out = tail_out;
            null_out[0] = std::ptr::null_mut();
            let rc = call_q6_reject(26, IN_DIM as i32, tail_dims_i32, tail_w, null_out, x8);
            assert_ne!(rc, 0, "q6 verify32 must reject d0>0 with null out0");

            let rc = call_q6_reject(
                26,
                IN_DIM as i32,
                tail_dims_i32,
                tail_w,
                tail_out,
                std::ptr::null(),
            );
            assert_ne!(rc, 0, "q6 verify32 must reject null x_q8");
            stream.sync().unwrap();
        }
        for rows in ROW_CASES {
            run_q6_case(rows, &mut topo, &d_q8, rows == 24, &stream);
        }
        drop(topo);
    }

    for rows in ROW_CASES {
        eprintln!("PASS gemm32 rows={rows} eager+replay");
    }
}
