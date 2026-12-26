//! Bit-exact parity: Rust Glimmer kernels vs. the CUDA C++ kernels they port.
//!
//! Every case runs C++ twice and Rust once on identical inputs. C++ vs. C++ is the control: it
//! separates a porting error from a kernel that was never deterministic. Needs a GPU, so it is
//! ignored by default:
//!   cargo test --release -p barbatos-cuda-sys --features rust-kernels --test rk_glimmer_parity -- --ignored --nocapture
#![cfg(feature = "rust-kernels")]

use barbatos_cuda_sys::ffi::glimmer as cpp;
use barbatos_cuda_sys::rk::{self, glimmer as rust};
use barbatos_cuda_sys::{check, init_device, CudaStream, DeviceBuf};
use std::ffi::c_void;

const DIM: usize = 6656;
const VOCAB: usize = 202_048;
const NH: usize = 32;
const NKV: usize = 2;
const HD: usize = 128;
const MULT: f32 = 0.196_116_13;
const CAP: f32 = 20.0;

#[derive(Clone, Copy, PartialEq)]
enum Imp {
    Cpp,
    Rust,
}

/// Calls the same-named function from either implementation and checks its return code.
macro_rules! call {
    ($imp:expr, $f:ident ( $($a:expr),* $(,)? )) => {
        // SAFETY: buffers are sized and aligned for the documented contract of `$f`.
        check(unsafe { match $imp {
            Imp::Cpp => cpp::$f($($a),*),
            Imp::Rust => rust::$f($($a),*),
        } }).unwrap_or_else(|e| panic!("{} failed: {e}", stringify!($f)))
    };
}

struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let r = (-2.0 * (self.unit() + 1e-7).ln()).sqrt();
        r * (std::f32::consts::TAU * self.unit()).cos()
    }
    fn normals(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.normal() * scale).collect()
    }
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n)
            .map(|_| ((self.normal() * scale).to_bits() >> 16) as u16)
            .collect()
    }
}

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: only used with padding-free plain data.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

struct Gpu {
    s: CudaStream,
}

impl Gpu {
    fn up<T: Copy>(&self, v: &[T]) -> DeviceBuf {
        let mut b = DeviceBuf::alloc(std::mem::size_of_val(v).max(16)).unwrap();
        b.copy_from_host_async(bytes(v), &self.s).unwrap();
        self.s.sync().unwrap();
        b
    }
    fn zeros(&self, n: usize) -> DeviceBuf {
        self.up(&vec![0u8; n])
    }
    fn down(&self, b: &DeviceBuf) -> Vec<u8> {
        let mut v = vec![0u8; b.bytes()];
        b.copy_to_host_async(&mut v, &self.s).unwrap();
        self.s.sync().unwrap();
        v
    }
    fn raw(&self) -> *mut c_void {
        self.s.raw()
    }
}

#[derive(Default)]
struct Report {
    cases: usize,
    failed: Vec<String>,
}

impl Report {
    /// `run` returns the raw bytes of every output buffer.
    fn case(&mut self, name: &str, elem: Elem, run: impl Fn(Imp) -> Vec<Vec<u8>>) {
        let a = run(Imp::Cpp);
        let control = run(Imp::Cpp);
        let b = run(Imp::Rust);
        assert!(
            a.iter().any(|v| v.iter().any(|&x| x != 0)),
            "{name}: C++ output is all zero"
        );
        self.cases += 1;
        let ctl = if a == control {
            ""
        } else {
            "  [C++ itself is nondeterministic]"
        };
        if a == b {
            println!("  exact  {name}{ctl}");
            return;
        }
        let d: Vec<String> = a.iter().zip(&b).map(|(x, y)| elem.diff(x, y)).collect();
        println!("  DIFF   {name}: {}{ctl}", d.join(" | "));
        self.failed.push(name.to_string());
    }
}

#[derive(Clone, Copy)]
enum Elem {
    F32,
    Bytes,
    I32,
}

impl Elem {
    fn diff(self, a: &[u8], b: &[u8]) -> String {
        match self {
            Elem::F32 => {
                let f = |v: &[u8]| -> Vec<f32> {
                    v.chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect()
                };
                let (a, b) = (f(a), f(b));
                let ord = |x: f32| {
                    let i = x.to_bits() as i32;
                    (if i < 0 { i32::MIN.wrapping_sub(i) } else { i }) as i64
                };
                let n = a
                    .iter()
                    .zip(&b)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                let ulp = a
                    .iter()
                    .zip(&b)
                    .map(|(&x, &y)| (ord(x) - ord(y)).abs())
                    .max()
                    .unwrap_or(0);
                let abs = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0, f32::max);
                format!("{n}/{} differ, max {ulp} ulp, max abs {abs:e}", a.len())
            }
            Elem::Bytes => {
                format!(
                    "{}/{} bytes differ",
                    a.iter().zip(b).filter(|(x, y)| x != y).count(),
                    a.len()
                )
            }
            Elem::I32 => {
                let f = |v: &[u8]| -> Vec<i32> {
                    v.chunks_exact(4)
                        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                        .collect()
                };
                format!("cpp {:?} rust {:?}", f(a), f(b))
            }
        }
    }
}

fn norms(g: &Gpu, r: &mut Report, rng: &mut Rng) {
    let w = g.up(&rng
        .normals(DIM, 0.3)
        .iter()
        .map(|x| 1.0 + x)
        .collect::<Vec<_>>());
    for rows in [1usize, 7, 64] {
        let mut x = rng.normals(rows * DIM, 2.5);
        x[..DIM].iter_mut().step_by(3).for_each(|v| *v = 0.0);
        let x = g.up(&x);
        r.case(&format!("rmsnorm rows={rows}"), Elem::F32, |i| {
            let mut out = g.zeros(rows * DIM * 4);
            call!(
                i,
                barbatos_glimmer_rmsnorm_f32(
                    x.as_ptr().cast(),
                    w.as_ptr().cast(),
                    out.as_mut_ptr().cast(),
                    rows as i32,
                    DIM as i32,
                    1e-5,
                    g.raw()
                )
            );
            vec![g.down(&out)]
        });
    }

    let nb = DIM / 64;
    let tokens = 97usize;
    let mut embd: Vec<u8> = (0..tokens * nb * 36).map(|_| rng.u64() as u8).collect();
    for blk in embd.chunks_exact_mut(36) {
        blk[..4].iter_mut().for_each(|s| *s = (*s & 0x7f).min(0x7e));
    }
    let embd = g.up(&embd);
    for rows in [1usize, 5, 64] {
        let ids = g.up(&(0..rows)
            .map(|_| (rng.u64() % tokens as u64) as i32)
            .collect::<Vec<_>>());
        r.case(&format!("embed_rmsnorm rows={rows}"), Elem::F32, |i| {
            let mut out = g.zeros(rows * DIM * 4);
            call!(
                i,
                barbatos_glimmer_embed_rmsnorm_f32(
                    embd.as_ptr(),
                    0.0137,
                    ids.as_ptr().cast(),
                    out.as_mut_ptr().cast(),
                    rows as i32,
                    DIM as i32,
                    tokens as i32,
                    1e-5,
                    g.raw()
                )
            );
            vec![g.down(&out)]
        });
    }

    for n in [1usize, 7, 8, 100_003] {
        let src = g.up(&(0..n)
            .map(|_| rng.u64() as u16 & 0xbfff)
            .collect::<Vec<_>>());
        r.case(&format!("bf16_to_f32 n={n}"), Elem::F32, |i| {
            let mut out = g.zeros(n * 4);
            call!(
                i,
                barbatos_glimmer_bf16_to_f32(
                    src.as_ptr().cast(),
                    out.as_mut_ptr().cast(),
                    n as i64,
                    g.raw()
                )
            );
            vec![g.down(&out)]
        });
    }

    let av = g.up(&rng.normals(2 * DIM, 1.0 / (DIM as f32).sqrt()));
    let asc = g.up(&[1.0f32, 0.7]);
    for rows in [1usize, 33] {
        let f = g.up(&rng.normals(rows * DIM, 1.7));
        let b = g.up(&rng.bf16s(rows * DIM, 1.7));
        let res = rng.normals(rows * DIM, 4.0);
        for rank in 0..=2 {
            r.case(
                &format!("post_ablate_f32 rows={rows} rank={rank}"),
                Elem::F32,
                |i| {
                    let mut io = g.up(&res);
                    call!(
                        i,
                        barbatos_glimmer_post_ablate_rmsnorm_add_f32(
                            f.as_ptr().cast(),
                            w.as_ptr().cast(),
                            av.as_ptr().cast(),
                            asc.as_ptr().cast(),
                            rank,
                            io.as_mut_ptr().cast(),
                            rows as i32,
                            DIM as i32,
                            1e-8,
                            g.raw()
                        )
                    );
                    vec![g.down(&io)]
                },
            );
            r.case(
                &format!("post_ablate_bf16 rows={rows} rank={rank}"),
                Elem::F32,
                |i| {
                    let mut io = g.up(&res);
                    call!(
                        i,
                        barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32(
                            b.as_ptr().cast(),
                            w.as_ptr().cast(),
                            av.as_ptr().cast(),
                            asc.as_ptr().cast(),
                            rank,
                            io.as_mut_ptr().cast(),
                            rows as i32,
                            DIM as i32,
                            1e-8,
                            g.raw()
                        )
                    );
                    vec![g.down(&io)]
                },
            );
        }
    }
}

fn kv_write(g: &Gpu, r: &mut Report, rng: &mut Rng) {
    let (rows, slots, cap) = (9usize, 3usize, 64usize);
    let slot_ids = g.up(&(0..rows).map(|i| (i % slots) as i32).collect::<Vec<_>>());
    for (nvfp4, hd) in [(0i32, 128usize), (0, 64), (1, 128)] {
        for (swa, theta) in [(0i32, 0.0f32), (0, 500_000.0), (1, 10_000.0)] {
            let pos: Vec<i32> = (0..rows)
                .map(|i| {
                    if swa != 0 {
                        5_000 + 7 * i as i32
                    } else {
                        6 * i as i32
                    }
                })
                .collect();
            let pos = g.up(&pos);
            let q = rng.normals(rows * NH * hd, 1.3);
            let k = rng.normals(rows * NKV * hd, 1.3);
            let v = g.up(&rng.normals(rows * NKV * hd, 0.8));
            let fused = rng.normals(rows * 2 * (NH + NKV) * hd, 1.1);
            let fused_f = g.up(&fused);
            let fused_b = g.up(&fused
                .iter()
                .map(|x| (x.to_bits() >> 16) as u16)
                .collect::<Vec<_>>());
            let entry = if nvfp4 != 0 { 72 } else { hd * 2 };
            let tag = format!("hd={hd} nvfp4={nvfp4} swa={swa} theta={theta}");
            // `f` gets the implementation and the two slot-pointer tables.
            let run = |i: Imp, f: &dyn Fn(Imp, *const u64, *const u64) -> Vec<Vec<u8>>| {
                let kc = g.zeros(slots * cap * NKV * entry);
                let vc = g.zeros(slots * cap * NKV * entry);
                let table = |b: &DeviceBuf| {
                    g.up(&(0..slots)
                        .map(|s| b.device_addr() + (s * cap * NKV * entry) as u64)
                        .collect::<Vec<_>>())
                };
                let (kt, vt) = (table(&kc), table(&vc));
                let mut out = f(i, kt.as_ptr().cast(), vt.as_ptr().cast());
                out.push(g.down(&kc));
                out.push(g.down(&vc));
                out
            };
            r.case(&format!("qk_norm_rope_kv_write {tag}"), Elem::Bytes, |i| {
                run(i, &|i, kt, vt| {
                    let (mut qd, mut kd) = (g.up(&q), g.up(&k));
                    call!(
                        i,
                        barbatos_glimmer_qk_norm_rope_kv_write_f32(
                            qd.as_mut_ptr().cast(),
                            kd.as_mut_ptr().cast(),
                            v.as_ptr().cast(),
                            slot_ids.as_ptr().cast(),
                            pos.as_ptr().cast(),
                            kt,
                            vt,
                            rows as i32,
                            NH as i32,
                            NKV as i32,
                            hd as i32,
                            1e-5,
                            3.87,
                            theta,
                            swa,
                            cap as i32,
                            nvfp4,
                            g.raw()
                        )
                    );
                    vec![g.down(&qd), g.down(&kd)]
                })
            });
            for bf16 in [false, true] {
                let name = if bf16 { "bf16" } else { "f32" };
                r.case(&format!("split_qkvg_{name} {tag}"), Elem::Bytes, |i| {
                    run(i, &|i, kt, vt| {
                        let mut qo = g.zeros(rows * NH * hd * 4);
                        let mut go = g.zeros(rows * NH * hd * 4);
                        let (qp, gp) = (qo.as_mut_ptr().cast(), go.as_mut_ptr().cast());
                        let (sp, pp) = (slot_ids.as_ptr().cast(), pos.as_ptr().cast());
                        if bf16 {
                            call!(
                                i,
                                barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_bf16(
                                    fused_b.as_ptr().cast(),
                                    qp,
                                    gp,
                                    sp,
                                    pp,
                                    kt,
                                    vt,
                                    rows as i32,
                                    NH as i32,
                                    NKV as i32,
                                    hd as i32,
                                    1e-5,
                                    3.87,
                                    theta,
                                    swa,
                                    cap as i32,
                                    nvfp4,
                                    g.raw()
                                )
                            );
                        } else {
                            call!(
                                i,
                                barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_f32(
                                    fused_f.as_ptr().cast(),
                                    qp,
                                    gp,
                                    sp,
                                    pp,
                                    kt,
                                    vt,
                                    rows as i32,
                                    NH as i32,
                                    NKV as i32,
                                    hd as i32,
                                    1e-5,
                                    3.87,
                                    theta,
                                    swa,
                                    cap as i32,
                                    nvfp4,
                                    g.raw()
                                )
                            );
                        }
                        vec![g.down(&qo), g.down(&go)]
                    })
                });
            }
        }
    }
}

fn attention(g: &Gpu, r: &mut Report, rng: &mut Rng) {
    let (slots, cap) = (2usize, 3072usize);
    let window = 2048i32;
    for nvfp4 in [0i32, 1] {
        let vals = |rng: &mut Rng| -> Vec<u8> {
            let n = slots * cap * NKV;
            if nvfp4 == 0 {
                return bytes(&rng.bf16s(n * HD, 1.0)).to_vec();
            }
            let src = rng.normals(n * HD, 1.0);
            let mut out = vec![0u8; n * 72];
            // SAFETY: host helper; both slices are sized for `n` heads.
            check(unsafe {
                cpp::barbatos_glimmer_host_nvfp4_kv_encode_f32(
                    src.as_ptr(),
                    out.as_mut_ptr().cast(),
                    n as i32,
                    HD as i32,
                )
            })
            .unwrap();
            out
        };
        let (kc, vc) = (g.up(&vals(rng)), g.up(&vals(rng)));
        let stride = (kc.bytes() / slots) as u64;
        let kt = g.up(&[kc.device_addr(), kc.device_addr() + stride]);
        let vt = g.up(&[vc.device_addr(), vc.device_addr() + stride]);
        // rows=100 selects the prefill kernel, fewer rows the decode kernels.
        for (rows, splits) in [(1usize, 0i32), (8, 0), (100, 0), (1, 64), (3, 64), (8, 24)] {
            for swa in [0i32, 1] {
                let pos: Vec<i32> = (0..rows)
                    .map(|i| match (i, swa) {
                        (0, _) => 2_500,
                        (1, _) => 0,
                        (_, 0) => (rng.u64() % cap as u64) as i32,
                        _ => (rng.u64() % 20_000) as i32,
                    })
                    .collect();
                let pos = g.up(&pos);
                let ids = g.up(&(0..rows).map(|i| (i % slots) as i32).collect::<Vec<_>>());
                let q = g.up(&rng.normals(rows * NH * HD, 1.0));
                let gate = g.up(&rng.normals(rows * NH * HD, 2.0));
                let tag = format!("nvfp4={nvfp4} rows={rows} swa={swa} splits={splits}");
                r.case(&format!("gqa_attn {tag}"), Elem::F32, |i| {
                    let mut out = g.zeros(rows * NH * HD * 4);
                    let scale = 1.0 / (HD as f32).sqrt();
                    let (qp, gp) = (q.as_ptr().cast(), gate.as_ptr().cast());
                    let (sp, pp) = (ids.as_ptr().cast(), pos.as_ptr().cast());
                    let (kp, vp) = (kt.as_ptr().cast(), vt.as_ptr().cast());
                    if splits == 0 {
                        call!(
                            i,
                            barbatos_glimmer_gqa_attn_gate_f32(
                                qp,
                                gp,
                                sp,
                                pp,
                                kp,
                                vp,
                                out.as_mut_ptr().cast(),
                                rows as i32,
                                NH as i32,
                                NKV as i32,
                                HD as i32,
                                scale,
                                swa,
                                window,
                                cap as i32,
                                nvfp4,
                                g.raw()
                            )
                        );
                    } else {
                        let mut scratch = g.zeros(rows * NH * splits as usize * 136 * 4);
                        call!(
                            i,
                            barbatos_glimmer_gqa_attn_gate_splitk_f32(
                                qp,
                                gp,
                                sp,
                                pp,
                                kp,
                                vp,
                                out.as_mut_ptr().cast(),
                                rows as i32,
                                NH as i32,
                                NKV as i32,
                                HD as i32,
                                scale,
                                swa,
                                window,
                                cap as i32,
                                nvfp4,
                                scratch.as_mut_ptr(),
                                splits,
                                g.raw()
                            )
                        );
                    }
                    vec![g.down(&out)]
                });
            }
        }
    }
}

/// `BarbatosTopKpParams`
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    inv_temp: f32,
    min_p: f32,
    top_p: f32,
    top_k: i32,
    seed: u64,
    per_row: u32,
    pad: u32,
}

fn logits(g: &Gpu, r: &mut Report, rng: &mut Rng) {
    for (rows, vocab) in [(1usize, VOCAB), (3, 1003)] {
        let src = rng.normals(rows * vocab + 1, 30.0);
        for (off, cap) in [(0usize, CAP), (0, 0.0), (1, CAP), (1, 0.0)] {
            r.case(
                &format!("softcap rows={rows} vocab={vocab} offset={off} cap={cap}"),
                Elem::F32,
                |i| {
                    let mut io = g.up(&src);
                    // SAFETY: the buffer holds one extra element for the offset.
                    let p = unsafe { io.as_mut_ptr().cast::<f32>().add(off) };
                    call!(
                        i,
                        barbatos_glimmer_logits_softcap_f32(
                            p,
                            rows as i32,
                            vocab as i32,
                            MULT,
                            cap,
                            g.raw()
                        )
                    );
                    vec![g.down(&io)]
                },
            );
        }
    }

    // vocab 1003 makes later rows unaligned; duplicated maxima exercise the tie break.
    for (rows, vocab) in [(4usize, VOCAB), (5, 1003)] {
        let mut l = rng.normals(rows * vocab, 10.0);
        for row in l.chunks_exact_mut(vocab) {
            for idx in [vocab - 1, vocab / 2, vocab / 3] {
                row[idx] = 99.0;
            }
        }
        let l = g.up(&l);
        r.case(
            &format!("argmax rows={rows} vocab={vocab}"),
            Elem::I32,
            |i| {
                let mut out = g.zeros(rows * 4);
                call!(
                    i,
                    barbatos_glimmer_argmax_f32(
                        l.as_ptr().cast(),
                        out.as_mut_ptr().cast(),
                        rows as i32,
                        vocab as i32,
                        g.raw()
                    )
                );
                vec![g.down(&out)]
            },
        );
    }

    let p = |inv_temp, min_p, top_p, top_k, seed, per_row| Params {
        inv_temp,
        min_p,
        top_p,
        top_k,
        seed,
        per_row,
        pad: 0,
    };
    let rows = 16usize;
    // "peaked" looks like real logits. "flat" overflows the 512-candidate window.
    for (shape, scale) in [("peaked", 18.0f32), ("flat", 1.0)] {
        for vocab in [VOCAB, 1003] {
            let f = rng.normals(rows * vocab, scale);
            let lb = g.up(&f
                .iter()
                .map(|x| (x.to_bits() >> 16) as u16)
                .collect::<Vec<_>>());
            let lf = g.up(&f);
            let sets: Vec<(&str, Option<Vec<Params>>)> = vec![
                ("greedy-null", None),
                ("temp-only", Some(vec![p(1.0, 0.0, 1.0, 0, 11, 0)])),
                ("temp+min_p", Some(vec![p(1.25, 0.05, 1.0, 0, 12, 0)])),
                ("top_k=40", Some(vec![p(1.0, 0.0, 1.0, 40, 13, 0)])),
                ("top_p=0.9", Some(vec![p(1.4, 0.0, 0.9, 0, 14, 0)])),
                (
                    "per-row mix",
                    Some(
                        (0..rows)
                            .map(|i| {
                                p(
                                    0.7 + 0.1 * i as f32,
                                    0.01 * (i % 5) as f32,
                                    0.8 + 0.05 * (i % 5) as f32,
                                    [0, 1, 20, 64][i % 4],
                                    1000 + i as u64,
                                    1,
                                )
                            })
                            .collect(),
                    ),
                ),
            ];
            for (name, params) in &sets {
                let pd = params.as_ref().map(|v| g.up(v));
                let pp = pd.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                for bf16 in [false, true] {
                    let ty = if bf16 { "bf16" } else { "f32" };
                    r.case(
                        &format!("sample_{ty} {shape} vocab={vocab} {name}"),
                        Elem::I32,
                        |i| {
                            let mut out = g.zeros(rows * 4);
                            let o = out.as_mut_ptr().cast();
                            if bf16 {
                                call!(
                                    i,
                                    barbatos_glimmer_softcap_and_sample_bf16(
                                        lb.as_ptr(),
                                        o,
                                        rows as i32,
                                        vocab as i32,
                                        MULT,
                                        CAP,
                                        pp,
                                        g.raw()
                                    )
                                );
                            } else {
                                call!(
                                    i,
                                    barbatos_glimmer_softcap_and_sample_f32(
                                        lf.as_ptr().cast(),
                                        o,
                                        rows as i32,
                                        vocab as i32,
                                        MULT,
                                        CAP,
                                        pp,
                                        g.raw()
                                    )
                                );
                            }
                            vec![g.down(&out)]
                        },
                    );
                }
            }
        }
    }

    let (rows, max) = (4usize, 600usize);
    let f = rng.normals(rows * VOCAB, 40.0);
    let b: Vec<u16> = f.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
    let counts = g.up(&[0i32, 1, 300, 600]);
    // Distinct ids per row, plus one out of range that both versions must skip.
    let mut ids: Vec<i32> = (0..rows * max)
        .map(|i| ((i % max) * 331 + i / max) as i32)
        .collect();
    ids[2 * max + 5] = -1;
    let ids = g.up(&ids);
    let pens = g.up(&(0..rows * max)
        .map(|i| if i % 11 == 0 { 0.0 } else { rng.normal() })
        .collect::<Vec<f32>>());
    for cap in [CAP, 0.0] {
        r.case(&format!("penalties_bf16 cap={cap}"), Elem::Bytes, |i| {
            let mut io = g.up(&b);
            call!(
                i,
                barbatos_glimmer_apply_penalties_bf16(
                    io.as_mut_ptr(),
                    counts.as_ptr().cast(),
                    ids.as_ptr().cast(),
                    pens.as_ptr().cast(),
                    rows as i32,
                    VOCAB as i32,
                    max as i32,
                    MULT,
                    cap,
                    g.raw()
                )
            );
            vec![g.down(&io)]
        });
    }
    r.case("penalties_f32", Elem::F32, |i| {
        let mut io = g.up(&f);
        call!(
            i,
            barbatos_glimmer_apply_penalties_f32(
                io.as_mut_ptr().cast(),
                counts.as_ptr().cast(),
                ids.as_ptr().cast(),
                pens.as_ptr().cast(),
                rows as i32,
                VOCAB as i32,
                max as i32,
                g.raw()
            )
        );
        vec![g.down(&io)]
    });
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn rust_kernels_match_cpp_bit_for_bit() {
    init_device(0).unwrap();
    let n = rk::preload().expect("load the Rust kernel module");
    println!("loaded {n} Rust kernels");
    let g = Gpu {
        s: CudaStream::new().unwrap(),
    };
    let mut r = Report::default();
    let mut rng = Rng(7);
    // RK_PARITY_ONLY=<group> narrows the run, e.g. under compute-sanitizer.
    let only = std::env::var("RK_PARITY_ONLY").ok();
    type Group = fn(&Gpu, &mut Report, &mut Rng);
    let groups: [(&str, Group); 4] = [
        ("norms", norms),
        ("kv_write", kv_write),
        ("attention", attention),
        ("logits", logits),
    ];
    for (name, group) in groups {
        if only.as_deref().is_none_or(|o| o == name) {
            group(&g, &mut r, &mut rng);
        }
    }
    assert!(r.cases > 0, "RK_PARITY_ONLY matched no group");
    println!(
        "{} cases, {} exact, {} differ",
        r.cases,
        r.cases - r.failed.len(),
        r.failed.len()
    );
    assert!(r.failed.is_empty(), "not bit-exact: {:#?}", r.failed);
}
