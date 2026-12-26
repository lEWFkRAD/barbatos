//! Graph replay for slot and verify; packed prefill synchronizes on the host.
#[cfg(not(feature = "rust-kernels"))]
fn main() {
    panic!("enable rust-kernels")
}
#[cfg(feature = "rust-kernels")]
#[path = "../tests/rk_glimmer_fa2_parity.rs"]
mod fixture;
#[cfg(feature = "rust-kernels")]
fn main() {
    use barbatos_cuda_sys::{check, CudaGraphExec, CudaStream, DeviceBuf};
    use fixture::{case, setup, Api::*};
    use std::time::Instant;
    const ROUNDS: usize = 31;
    const LAUNCHES: usize = 8;
    fn capture(s: &CudaStream, f: &dyn Fn() -> i32) -> CudaGraphExec {
        CudaGraphExec::begin_capture(s).unwrap();
        for _ in 0..LAUNCHES {
            check(f()).unwrap();
        }
        CudaGraphExec::end_capture(s).unwrap()
    }

    fn bench(
        s: &CudaStream,
        name: &str,
        out: &DeviceBuf,
        c: &dyn Fn() -> i32,
        r: &dyn Fn() -> i32,
    ) {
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

    let s = setup();
    println!("p10 us/launch: C++ Rust delta");
    for swa in [0, 1] {
        for nv in [0, 1] {
            for (api, len, start, splits) in [
                (Slot, 512, 0, 1),
                (Slot, 127, 2558, 1),
                (Split, 1, 8192, 32),
                (Split, 32, 8192, 16),
                (Verify, 5, 2558, 1),
                (Verify, 5, 2558, 16),
                (Verify, 8, 8192, 32),
            ] {
                case(
                    &s,
                    api,
                    len,
                    start,
                    swa,
                    nv,
                    splits,
                    |name, out, _, launch| {
                        check(launch(false)).unwrap();
                        check(launch(true)).unwrap();
                        s.sync().unwrap();
                        bench(&s, name, out, &|| launch(false), &|| launch(true));
                    },
                );
            }
        }
    }
}
