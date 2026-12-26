//! C++ vs. Rust timing for the `barbatos_glimmer_lt_*` quantizers, through the entry points the
//! engine calls, as replayed CUDA graphs. All outputs share one buffer, so the byte check covers
//! the host wrappers too.
//!   cargo run --release -p barbatos-cuda-sys --features rust-kernels --example rk_glimmer_cublaslt_bench
use barbatos_cuda_sys::ffi::glimmer_cublaslt as cpp;
use barbatos_cuda_sys::rk::{self, glimmer_cublaslt as rust};
use barbatos_cuda_sys::{check, init_device, CudaGraphExec, CudaStream, DeviceBuf};
use std::time::Instant;

const DIM: i32 = 6656;
const N_FF: i32 = 19968;
const ROUNDS: usize = 81;
const LAUNCHES: usize = 32;

fn up<T: Copy>(s: &CudaStream, v: &[T]) -> DeviceBuf {
    let n = std::mem::size_of_val(v);
    let mut b = DeviceBuf::alloc(n.max(16)).unwrap();
    // SAFETY: plain numeric data.
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), n) };
    b.copy_from_host_async(bytes, s).unwrap();
    s.sync().unwrap();
    b
}

fn noise(n: usize, scale: f32) -> Vec<f32> {
    let mut z = 0x1234_5678u32;
    (0..n)
        .map(|_| {
            z ^= z << 13;
            z ^= z >> 17;
            z ^= z << 5;
            (z as f32 / u32::MAX as f32 - 0.5) * 2.0 * scale
        })
        .collect()
}
fn noise16(n: usize, scale: f32) -> Vec<u16> {
    noise(n, scale)
        .iter()
        .map(|x| (x.to_bits() >> 16) as u16)
        .collect()
}

fn capture(s: &CudaStream, f: &dyn Fn() -> i32) -> CudaGraphExec {
    CudaGraphExec::begin_capture(s).unwrap();
    for _ in 0..LAUNCHES {
        check(f()).unwrap();
    }
    CudaGraphExec::end_capture(s).unwrap()
}

fn bench(s: &CudaStream, name: &str, out: &DeviceBuf, c: &dyn Fn() -> i32, r: &dyn Fn() -> i32) {
    let graphs = [capture(s, c), capture(s, r)];
    let mut bytes = [vec![0u8; out.bytes()], vec![0u8; out.bytes()]];
    for (g, b) in graphs.iter().zip(&mut bytes) {
        for _ in 0..4 {
            g.launch(s).unwrap();
        }
        out.copy_to_host_async(b, s).unwrap();
        s.sync().unwrap();
    }
    let mut us = [Vec::new(), Vec::new()];
    for round in 0..ROUNDS {
        for k in 0..2 {
            let i = (round + k) & 1;
            let t = Instant::now();
            graphs[i].launch(s).unwrap();
            s.sync().unwrap();
            us[i].push(t.elapsed().as_secs_f64() * 1e6 / LAUNCHES as f64);
        }
    }
    // Sharing the GPU only ever adds time, so a low percentile is the robust estimate.
    let p10 = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 10]
    };
    let (a, b) = (p10(&mut us[0]), p10(&mut us[1]));
    let same = if bytes[0] == bytes[1] {
        "same bytes"
    } else {
        "BYTES DIFFER"
    };
    println!(
        "{name:<34} {a:>9.2} {b:>9.2} {:>+8.1}%  {same}",
        (b / a - 1.0) * 100.0
    );
}

fn main() {
    init_device(0).unwrap();
    rk::preload().unwrap();
    let s = CudaStream::new().unwrap();
    println!(
        "{:<34} {:>9} {:>9} {:>9}",
        "kernel (us per launch, p10)", "C++", "Rust", "delta"
    );
    macro_rules! ab {
        ($name:expr, $out:expr, $f:ident($($a:expr),* $(,)?)) => {
            // SAFETY: every buffer is sized for the shapes passed.
            bench(&s, &$name, &$out, &|| unsafe { cpp::$f($($a),*) }, &|| unsafe { rust::$f($($a),*) })
        };
    }
    let w = up(&s, &noise(DIM as usize, 1.0));
    let zero_w = up(&s, &vec![0f32; DIM as usize]);
    let av = up(&s, &noise(DIM as usize, 0.02));
    let asc = up(&s, &[1.0f32]);
    for rows in [1i32, 8, 64, 512] {
        let r = rows as usize;
        for k in [DIM, N_FF] {
            // codes | scales | gscale pair | x_norm scratch, each 256-byte aligned
            let pad = |n: usize| n.div_ceil(256) * 256;
            let codes = pad(r.div_ceil(128) * 128 * (k as usize / 2));
            let scales = pad(r.div_ceil(128) * 128 * (k as usize / 16).div_ceil(4) * 4);
            let out = up(&s, &vec![0u8; codes + scales + 256 + r * k as usize * 4]);
            let at = |off: usize| (out.as_ptr() as usize + off) as *mut std::ffi::c_void;
            let (c, sc, g, xn) = (
                at(0),
                at(codes),
                at(codes + scales),
                at(codes + scales + 256),
            );
            if k == N_FF {
                let gu = up(&s, &noise16(r * 2 * k as usize, 3.0));
                for (tag, gs) in [("static", 0.0137f32), ("dynamic", 0.0)] {
                    ab!(
                        format!("swiglu_quant_bf16 {tag} rows={rows}"),
                        out,
                        barbatos_glimmer_lt_swiglu_quant_bf16_ex(
                            gu.as_ptr(),
                            gs,
                            c.cast(),
                            sc.cast(),
                            g.cast(),
                            rows,
                            k,
                            s.raw()
                        )
                    );
                }
                continue;
            }
            let x = up(&s, &noise(r * k as usize, 3.0));
            ab!(
                format!("quant_f32 rows={rows}"),
                out,
                barbatos_glimmer_lt_quant_f32(
                    x.as_ptr().cast(),
                    c.cast(),
                    sc.cast(),
                    g.cast(),
                    rows,
                    k,
                    s.raw()
                )
            );
            for (tag, gs) in [("static", 0.0137f32), ("dynamic", 0.0)] {
                ab!(
                    format!("rmsnorm_quant {tag} rows={rows}"),
                    out,
                    barbatos_glimmer_lt_rmsnorm_quant_f32(
                        x.as_ptr().cast(),
                        w.as_ptr().cast(),
                        1e-5,
                        gs,
                        xn.cast(),
                        c.cast(),
                        sc.cast(),
                        g.cast(),
                        rows,
                        k,
                        s.raw()
                    )
                );
            }
            // A zero post-norm weight keeps the residual stable across replays.
            let sub = up(&s, &noise16(r * k as usize, 2.0));
            let res = up(&s, &noise(r * k as usize, 4.0));
            for (tag, gs) in [("static", 0.0137f32), ("dynamic", 0.0)] {
                ab!(
                    format!("post_add_norm_quant {tag} rows={rows}"),
                    out,
                    barbatos_glimmer_lt_post_add_rmsnorm_quant_bf16(
                        sub.as_ptr(),
                        zero_w.as_ptr().cast(),
                        av.as_ptr().cast(),
                        asc.as_ptr().cast(),
                        1,
                        1e-8,
                        res.as_ptr().cast_mut().cast(),
                        w.as_ptr().cast(),
                        1e-5,
                        gs,
                        xn.cast(),
                        c.cast(),
                        sc.cast(),
                        g.cast(),
                        rows,
                        k,
                        s.raw()
                    )
                );
            }
        }
    }
}
