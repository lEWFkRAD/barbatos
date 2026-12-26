//! C++ vs. Rust timing for the DFlash-2 drafter through the entry points the engine calls, as
//! replayed CUDA graphs on a full-size random drafter.
//!   cargo run --release -p barbatos-cuda-sys --features rust-kernels --example rk_glimmer_dflash2_bench
#[path = "../tests/rk_glimmer_dflash2_parity.rs"]
mod parity;

use barbatos_cuda_sys::{check, CudaGraphExec, DeviceBuf};
use parity::{up, Model, MAX_ROWS, SLOTS};
use std::time::Instant;

const ROUNDS: usize = 81;

fn bench(m: &Model, name: &str, f: &dyn Fn(bool) -> i32) {
    let s = &m.s;
    let graphs = [false, true].map(|ported| {
        // Plans and modules must be loaded before a capture.
        check(f(ported)).unwrap();
        s.sync().unwrap();
        CudaGraphExec::begin_capture(s).unwrap();
        check(f(ported)).unwrap();
        CudaGraphExec::end_capture(s).unwrap()
    });
    let state = |g: &CudaGraphExec| {
        g.launch(s).unwrap();
        [&m.workspace, &m.ids, &m.rings].map(|b: &DeviceBuf| {
            let mut v = vec![0u8; b.bytes()];
            b.copy_to_host_async(&mut v, s).unwrap();
            s.sync().unwrap();
            v
        })
    };
    let same = if state(&graphs[0]) == state(&graphs[1]) {
        "same bytes"
    } else {
        "BYTES DIFFER"
    };
    let mut us = [Vec::new(), Vec::new()];
    for round in 0..ROUNDS {
        for k in 0..2 {
            let i = (round + k) & 1;
            let t = Instant::now();
            graphs[i].launch(s).unwrap();
            s.sync().unwrap();
            us[i].push(t.elapsed().as_secs_f64() * 1e6);
        }
    }
    // Sharing the GPU only ever adds time, so a low percentile is the robust estimate.
    let [a, b] = us.map(|mut v| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 10]
    });
    println!(
        "{name:<28} {a:>9.1} {b:>9.1} {:>+7.1}%  {same}",
        (b / a - 1.0) * 100.0
    );
}

fn main() {
    let m = Model::new();
    println!(
        "{:<28} {:>9} {:>9} {:>8}",
        "whole call (us, p10)", "C++", "Rust", "delta"
    );
    for (b, k) in [(1, 15), (2, 15), (4, 15), (8, 15), (1, 4)] {
        bench(&m, &format!("forward b={b} k={k}"), &|r| m.forward(r, b, k));
    }
    let engine = [6656, MAX_ROWS as i32 * 6656];
    for n in [1, 16, 128] {
        bench(&m, &format!("commit_slot n={n}"), &|r| {
            m.commit_slot(r, n, engine, 1, 3000)
        });
    }
    for n in [8i32, 64] {
        let rows = up(&m.s, &(0..n).collect::<Vec<_>>());
        let pairs = up(
            &m.s,
            &(0..n)
                .flat_map(|r| [r % SLOTS as i32, 3000 + r])
                .collect::<Vec<_>>(),
        );
        bench(&m, &format!("commit_indexed n={n}"), &|r| {
            m.commit_indexed(r, n, &rows, &pairs)
        });
    }
}
