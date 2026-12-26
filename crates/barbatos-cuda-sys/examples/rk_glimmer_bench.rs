//! C++ vs. Rust kernel timing at live Glimmer shapes, as replayed CUDA graphs (how the engine
//! runs them). Rounds alternate which version goes first. Also checks that both graphs produce
//! identical bytes.
//!   cargo run --release -p barbatos-cuda-sys --features rust-kernels --example rk_glimmer_bench
use barbatos_cuda_sys::ffi::glimmer as cpp;
use barbatos_cuda_sys::rk::{self, glimmer as rust};
use barbatos_cuda_sys::{check, init_device, CudaGraphExec, CudaStream, DeviceBuf};
use std::time::Instant;

const DIM: i32 = 6656;
const VOCAB: i32 = 202_048;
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
    let av = up(&s, &noise(DIM as usize, 0.02));
    let asc = up(&s, &[1.0f32]);
    for rows in [1i32, 8, 512] {
        let n = (rows * DIM) as usize;
        let x = up(&s, &noise(n, 2.0));
        let b16 = up(&s, &noise16(n, 2.0));
        let out = up(&s, &vec![0f32; n]);
        ab!(
            format!("rmsnorm rows={rows}"),
            out,
            barbatos_glimmer_rmsnorm_f32(
                x.as_ptr().cast(),
                w.as_ptr().cast(),
                out.as_ptr().cast_mut().cast(),
                rows,
                DIM,
                1e-5,
                s.raw()
            )
        );
        // Rank 1 is what the live model uses. A zero post-norm weight would hide the work, so the
        // residual accumulates; both graphs see the same number of replays before the check.
        let zero_w = up(&s, &vec![0f32; DIM as usize]);
        let res = up(&s, &noise(n, 4.0));
        ab!(
            format!("post_ablate_bf16 rows={rows}"),
            res,
            barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32(
                b16.as_ptr().cast(),
                zero_w.as_ptr().cast(),
                av.as_ptr().cast(),
                asc.as_ptr().cast(),
                1,
                res.as_ptr().cast_mut().cast(),
                rows,
                DIM,
                1e-8,
                s.raw()
            )
        );
    }

    let (cap, nkv, nh, hd) = (40_000usize, 2usize, 32usize, 128usize);
    for (nvfp4, entry) in [(1i32, 72usize), (0, 256)] {
        let n = cap * nkv * entry;
        let mut raw: Vec<u8> = noise16(n / 2, 1.0)
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        if nvfp4 == 1 {
            raw.chunks_exact_mut(72)
                .for_each(|h| h[..8].iter_mut().for_each(|b| *b &= 0x3f));
        }
        let (kc, vc) = (up(&s, &raw), up(&s, &raw));
        let (kt, vt) = (up(&s, &[kc.device_addr()]), up(&s, &[vc.device_addr()]));
        for (rows, pos, splits) in [
            (1usize, 2_047i32, 64i32),
            (1, 32_000, 64),
            (8, 32_000, 24),
            (128, 2_047, 0),
        ] {
            let ids = up(&s, &vec![0i32; rows]);
            let posd = up(&s, &vec![pos; rows]);
            let q = up(&s, &noise(rows * nh * hd, 1.0));
            let gate = up(&s, &noise(rows * nh * hd, 1.0));
            let out = up(&s, &vec![0f32; rows * nh * hd]);
            let scratch = up(&s, &vec![0f32; rows * nh * splits.max(1) as usize * 136]);
            ab!(
                format!("attn nvfp4={nvfp4} rows={rows} pos={pos}"),
                out,
                barbatos_glimmer_gqa_attn_gate_splitk_f32(
                    q.as_ptr().cast(),
                    gate.as_ptr().cast(),
                    ids.as_ptr().cast(),
                    posd.as_ptr().cast(),
                    kt.as_ptr().cast(),
                    vt.as_ptr().cast(),
                    out.as_ptr().cast_mut().cast(),
                    rows as i32,
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    0.0884,
                    0,
                    2048,
                    cap as i32,
                    nvfp4,
                    scratch.as_ptr().cast_mut(),
                    splits.max(1),
                    s.raw()
                )
            );
        }
        for rows in [1usize, 8, 512] {
            let ids = up(&s, &vec![0i32; rows]);
            let posd = up(&s, &(0..rows as i32).collect::<Vec<_>>());
            let fused = up(&s, &noise16(rows * 2 * (nh + nkv) * hd, 1.0));
            let q = up(&s, &vec![0f32; rows * nh * hd]);
            let g = up(&s, &vec![0f32; rows * nh * hd]);
            ab!(
                format!("split_qkvg_bf16 nvfp4={nvfp4} rows={rows}"),
                q,
                barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_bf16(
                    fused.as_ptr().cast(),
                    q.as_ptr().cast_mut().cast(),
                    g.as_ptr().cast_mut().cast(),
                    ids.as_ptr().cast(),
                    posd.as_ptr().cast(),
                    kt.as_ptr().cast(),
                    vt.as_ptr().cast(),
                    rows as i32,
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                    1e-5,
                    3.87,
                    5e5,
                    0,
                    cap as i32,
                    nvfp4,
                    s.raw()
                )
            );
        }
    }

    for rows in [1i32, 8, 32] {
        let l = up(&s, &noise16((rows * VOCAB) as usize, 100.0));
        let ids = up(&s, &vec![0i32; rows as usize]);
        // inv_temp 1.0, min_p 0, top_p 0.95, top_k 64, seed 42, shared params
        let p = up(&s, &[1f32.to_bits(), 0, 0.95f32.to_bits(), 64, 42, 0, 0, 0]);
        for (name, pp) in [("greedy", std::ptr::null()), ("top_k=64 top_p", p.as_ptr())] {
            ab!(
                format!("sample_bf16 {name} rows={rows}"),
                ids,
                barbatos_glimmer_softcap_and_sample_bf16(
                    l.as_ptr(),
                    ids.as_ptr().cast_mut().cast(),
                    rows,
                    VOCAB,
                    0.196,
                    20.0,
                    pp,
                    s.raw()
                )
            );
        }
    }
}
