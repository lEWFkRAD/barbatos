//! Samplers must return the same token for the same logits, parameters and seed.
//!
//! These kernels reuse block-shared slots between phases. A missing barrier there lets a slow
//! thread read a slot after it was overwritten, which changes the sampled token. The window is a
//! few instructions wide, so a plain run rarely hits it. Run it under racecheck to prove absence:
//!
//!   cargo test --release -p barbatos-cuda-sys --test sampler_races --no-run
//!   compute-sanitizer --tool racecheck --racecheck-report all --kernel-name kns=sample \
//!       <test binary> --ignored --nocapture --test-threads=1
//!
//! The printed digests make it easy to compare two builds.

use barbatos_cuda_sys::{
    check, ffi, init_device, BarbatosGumbelParams, BarbatosTopKpParams, CudaStream, DeviceBuf,
};

const REPEATS: usize = 6;
const MULT: f32 = 0.196_116_13;
const CAP: f32 = 20.0;

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: only used with padding-free plain data.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn upload<T: Copy>(s: &CudaStream, v: &[T]) -> DeviceBuf {
    let mut b = DeviceBuf::alloc(std::mem::size_of_val(v)).unwrap();
    b.copy_from_host_async(bytes(v), s).unwrap();
    s.sync().unwrap();
    b
}

fn download(s: &CudaStream, b: &DeviceBuf) -> Vec<u8> {
    let mut v = vec![0u8; b.bytes()];
    b.copy_to_host_async(&mut v, s).unwrap();
    s.sync().unwrap();
    v
}

fn normals(n: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut z = seed;
    let mut unit = || {
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = z;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((x ^ (x >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    };
    (0..n)
        .map(|_| {
            let r = (-2.0 * (unit() + 1e-7).ln()).sqrt();
            r * (std::f32::consts::TAU * unit()).cos() * scale
        })
        .collect()
}

/// Asserts that every row overflows the 512-slot candidate window, so the kernel must rescan, and
/// that the rescan itself fits. Past 512 the kept set depends on thread order by design.
fn assert_rescans(rows: &[f32], vocab: usize, k: usize, window: f32, bin: f32) {
    for row in rows.chunks_exact(vocab) {
        let max = row.iter().copied().fold(f32::MIN, f32::max);
        let mut sorted = row.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let first = row.iter().filter(|v| **v >= max - window).count();
        let cut = ((max - sorted[k - 1]) / bin).floor() + 1.0;
        let second = row.iter().filter(|v| **v >= max - cut * bin).count();
        assert!(
            first > 512,
            "test data does not trigger the rescan: {first} candidates"
        );
        assert!(
            second <= 500,
            "test data overflows the rescan: {second} candidates"
        );
    }
}

/// Runs `launch` repeatedly and requires byte-identical output each time.
fn repeatable(s: &CudaStream, name: &str, out_bytes: usize, launch: impl Fn(*mut i32) -> i32) {
    let run = || {
        let mut out = upload(s, &vec![0xffu8; out_bytes]);
        check(launch(out.as_mut_ptr().cast())).unwrap();
        download(s, &out)
    };
    let first = run();
    let digest = first.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ *b as u64).wrapping_mul(0x0100_0000_01b3)
    });
    println!("{name:<44} {digest:016x}");
    for i in 1..REPEATS {
        assert!(run() == first, "{name}: run {i} returned different tokens");
    }
}

fn param_sets() -> [(&'static str, BarbatosTopKpParams); 4] {
    let p = |min_p, top_p, top_k| BarbatosTopKpParams {
        inv_temp: 1.0,
        min_p,
        top_p,
        top_k,
        seed: 0x5eed,
        ..Default::default()
    };
    [
        ("temperature", p(0.0, 1.0, 0)),
        ("min_p", p(0.02, 1.0, 0)),
        ("top_k=64", p(0.0, 1.0, 64)),
        ("top_p=0.95", p(0.0, 0.95, 0)),
    ]
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn glimmer_softcap_and_sample_is_deterministic() {
    init_device(0).unwrap();
    let s = CudaStream::new().unwrap();
    let (rows, vocab) = (8usize, 202_048usize);
    // Truncated to BF16 so both element types see identical logits.
    let host: Vec<f32> = normals(rows * vocab, 18.0, 1)
        .iter()
        .map(|x| f32::from_bits(x.to_bits() & 0xffff_0000))
        .collect();
    let capped: Vec<f32> = host.iter().map(|x| CAP * (x * MULT / CAP).tanh()).collect();
    assert_rescans(&capped, vocab, 64, 8.0, 0.125);
    let f32s = upload(&s, &host);
    let bf16s = upload(
        &s,
        &host
            .iter()
            .map(|x| (x.to_bits() >> 16) as u16)
            .collect::<Vec<_>>(),
    );
    for (name, p) in param_sets() {
        let p = upload(&s, &[p]);
        let (r, v) = (rows as i32, vocab as i32);
        // SAFETY: buffers match the documented shapes.
        repeatable(&s, &format!("glimmer f32 {name}"), rows * 4, |out| unsafe {
            ffi::barbatos_glimmer_softcap_and_sample_f32(
                f32s.as_ptr().cast(),
                out,
                r,
                v,
                MULT,
                CAP,
                p.as_ptr(),
                s.raw(),
            )
        });
        // SAFETY: as above.
        repeatable(
            &s,
            &format!("glimmer bf16 {name}"),
            rows * 4,
            |out| unsafe {
                ffi::barbatos_glimmer_softcap_and_sample_bf16(
                    bf16s.as_ptr(),
                    out,
                    r,
                    v,
                    MULT,
                    CAP,
                    p.as_ptr(),
                    s.raw(),
                )
            },
        );
    }
}

/// A vocabulary under 8192 selects the single-block kernels instead of the split pipeline.
#[test]
#[ignore = "requires a CUDA GPU"]
fn shared_samplers_are_deterministic() {
    init_device(0).unwrap();
    let s = CudaStream::new().unwrap();
    let (rows, vocab) = (16usize, 4096usize);
    let host = normals(rows * vocab, 2.5, 2);
    assert_rescans(&host, vocab, 64, 8.0, 0.125);
    let logits = upload(&s, &host);
    let (r, v) = (rows as i32, vocab as i32);
    let g = upload(
        &s,
        &[BarbatosGumbelParams {
            inv_temp: 1.0,
            per_row: 0,
            seed: 0x5eed,
        }],
    );
    // SAFETY: buffers match the documented shapes.
    repeatable(&s, "gumbel", rows * 4, |out| unsafe {
        ffi::barbatos_sample_gumbel_f32(logits.as_ptr().cast(), out, r, v, g.as_ptr(), s.raw())
    });
    for (name, p) in param_sets() {
        let p = upload(&s, &[p]);
        // SAFETY: as above.
        repeatable(&s, &format!("topkp {name}"), rows * 4, |out| unsafe {
            ffi::barbatos_sample_topkp_f32(logits.as_ptr().cast(), out, r, v, p.as_ptr(), s.raw())
        });
    }
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn topk_logits_is_deterministic() {
    init_device(0).unwrap();
    let s = CudaStream::new().unwrap();
    let (rows, vocab, k) = (8usize, 16_384usize, 64usize);
    let host = normals(rows * vocab, 2.5, 3);
    assert_rescans(&host, vocab, k, 9.5, 0.25);
    let logits = upload(&s, &host);
    let mut probs = upload(&s, &vec![0f32; rows * k]);
    let mut stats = upload(&s, &vec![0f32; rows * 2]);
    let (probs, stats) = (
        probs.as_mut_ptr().cast::<f32>(),
        stats.as_mut_ptr().cast::<f32>(),
    );
    // SAFETY: buffers match the documented shapes; `stats` holds entropy then margin.
    repeatable(&s, "topk_logits ids", rows * k * 4, |out| unsafe {
        ffi::barbatos_topk_logits_f32(
            logits.as_ptr().cast(),
            out,
            probs,
            stats,
            stats.add(rows),
            rows as i32,
            vocab as i32,
            k as i32,
            s.raw(),
        )
    });
}
