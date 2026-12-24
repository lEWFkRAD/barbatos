//! Glimmer's kernels on global KV with no memory on either side of it.
//!
//! With paged KV, the addresses before a slot's first token and after its last mapped page have
//! no memory. One access there stops the engine. So every kernel that takes KV addresses runs
//! here, C++ and Rust, on KV that starts or ends exactly at such an edge. The results must match
//! the same KV in ordinary memory, byte for byte.
#![cfg(feature = "rust-kernels")]

use barbatos_cuda_sys::ffi::{self, glimmer as cpp, glimmer_fa2 as cpp_fa2};
use barbatos_cuda_sys::rk::{self, glimmer as rust, glimmer_fa2 as rust_fa2};
use barbatos_cuda_sys::{active_device_id, check, init_device, CudaStream, DeviceBuf, VmmBuf};

const HEADS: i32 = 32;
const HEAD: i32 = 128;
const ROW: usize = (HEADS * HEAD) as usize;
const SPLITS: i32 = 16;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z ^ (z >> 31)
    }
    /// Uniform in -1..1.
    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| (self.next() >> 40) as f32 / (1 << 23) as f32 - 1.0)
            .collect()
    }
    fn bf16s(&mut self, n: usize) -> Vec<u16> {
        self.floats(n)
            .iter()
            .map(|f| (f.to_bits() >> 16) as u16)
            .collect()
    }
    /// KV entries of `tokens` tokens: two heads each.
    fn kv(&mut self, tokens: usize, nvfp4: bool) -> Vec<u8> {
        if !nvfp4 {
            let vals = self.bf16s(tokens * 256);
            return vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        }
        let mut out = Vec::with_capacity(tokens * 144);
        for _ in 0..tokens * 2 {
            out.extend((0..8).map(|_| 0x20 + (self.next() as u8 & 7)));
            out.extend((0..8).flat_map(|_| self.next().to_le_bytes()));
        }
        out
    }
}

fn up<T: Copy>(s: &CudaStream, v: &[T]) -> DeviceBuf {
    let n = std::mem::size_of_val(v);
    let mut b = DeviceBuf::alloc(n).unwrap();
    // SAFETY: plain numeric data.
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), n) };
    b.copy_from_host_async(bytes, s).unwrap();
    s.sync().unwrap();
    b
}

fn read(s: &CudaStream, addr: u64, n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    // SAFETY: the caller owns `n` bytes at `addr`, and `out` outlives the sync.
    check(unsafe {
        ffi::barbatos_cuda_memcpy_d2h_async(out.as_mut_ptr().cast(), addr as _, n, s.raw())
    })
    .unwrap();
    s.sync().unwrap();
    out
}

/// One side of one slot.
enum Mem {
    Plain(DeviceBuf),
    /// Three pages of addresses with memory behind the middle one. The KV starts `lead` bytes in.
    Edge(VmmBuf, usize),
}

impl Mem {
    fn addr(&self) -> u64 {
        match self {
            Self::Plain(b) => b.as_ptr() as u64,
            Self::Edge(b, start) => b.as_ptr() as u64 + *start as u64,
        }
    }

    fn new(s: &CudaStream, data: &[u8], lead: Option<usize>, page: usize) -> Self {
        let Some(lead) = lead else {
            return Self::Plain(up(s, data));
        };
        assert!(lead + data.len() <= page);
        let mut b = VmmBuf::reserve(3 * page).unwrap();
        b.ensure_writable_range(page, 2 * page, false, s).unwrap();
        let m = Self::Edge(b, page + lead);
        // SAFETY: the range is mapped, and `data` outlives the sync.
        check(unsafe {
            ffi::barbatos_cuda_memcpy_h2d_async(
                m.addr() as _,
                data.as_ptr().cast(),
                data.len(),
                s.raw(),
            )
        })
        .unwrap();
        s.sync().unwrap();
        m
    }
}

/// Run every kernel over the rows `start..start + len` of two slots. Returns what each one wrote.
fn run_all(
    s: &CudaStream,
    ported: bool,
    nvfp4: bool,
    tokens: usize,
    (start, len): (usize, usize),
    lead: Option<usize>,
    page: usize,
) -> Vec<(&'static str, Vec<u8>)> {
    macro_rules! call {
        ($cpp:ident | $rust:ident :: $f:ident ( $($a:expr),* $(,)? )) => {
            // SAFETY: all buffers live until the sync in `read`.
            unsafe { check(if ported { $rust::$f($($a),*) } else { $cpp::$f($($a),*) }) }
                .unwrap_or_else(|e| panic!("{} rust={ported}: {e}", stringify!($f)))
        };
    }
    let mut rng = Rng(42);
    let rows = 2 * len;
    let n = rows * ROW;
    let sides: Vec<Mem> = (0..4)
        .map(|_| Mem::new(s, &rng.kv(tokens, nvfp4), lead, page))
        .collect();
    let (kt, vt) = (
        up(s, &[sides[0].addr(), sides[1].addr()]),
        up(s, &[sides[2].addr(), sides[3].addr()]),
    );
    let (kt, vt) = (kt.as_ptr().cast(), vt.as_ptr().cast());
    let ids = up(s, &(0..rows).map(|i| (i / len) as i32).collect::<Vec<_>>());
    let pos = up(
        s,
        &(0..rows)
            .map(|i| (start + i % len) as i32)
            .collect::<Vec<_>>(),
    );
    let (ids, pos) = (ids.as_ptr().cast(), pos.as_ptr().cast());
    let (q, gate) = (up(s, &rng.floats(n)), up(s, &rng.floats(n)));
    let (q, gate) = (q.as_ptr().cast(), gate.as_ptr().cast());
    let (cap, nv, scale) = (tokens as i32, i32::from(nvfp4), 1.0 / 128f32.sqrt());
    let (r, l, st) = (rows as i32, len as i32, start as i32);

    let mut wrote = Vec::new();
    let mut attend = |name, launch: &dyn Fn(*mut f32, *mut std::ffi::c_void), rows: usize| {
        let out = up(s, &vec![f32::NAN; rows * ROW]);
        // SAFETY: size queries take only scalars.
        let size = unsafe {
            cpp::barbatos_glimmer_gqa_splitk_scratch_bytes(r, HEADS, SPLITS).max(
                cpp_fa2::barbatos_glimmer_fa2_splitk_scratch_bytes(r, HEADS, SPLITS),
            )
        };
        let tmp = up(s, &vec![0u8; size]);
        launch(
            out.as_ptr().cast_mut().cast(),
            tmp.as_ptr().cast_mut().cast(),
        );
        let got = read(s, out.as_ptr() as u64, rows * ROW * 4);
        let finite = |b: &[u8; 4]| f32::from_le_bytes(*b).is_finite();
        assert!(
            got.as_chunks::<4>().0.iter().all(finite),
            "{name}: left something out"
        );
        wrote.push((name, got));
    };
    attend(
        "gqa",
        &|out, _| {
            call!(
                cpp | rust::barbatos_glimmer_gqa_attn_gate_f32(
                    q,
                    gate,
                    ids,
                    pos,
                    kt,
                    vt,
                    out,
                    r,
                    HEADS,
                    2,
                    HEAD,
                    scale,
                    0,
                    2048,
                    cap,
                    nv,
                    s.raw()
                )
            )
        },
        rows,
    );
    attend(
        "gqa split",
        &|out, tmp| {
            call!(
                cpp | rust::barbatos_glimmer_gqa_attn_gate_splitk_f32(
                    q,
                    gate,
                    ids,
                    pos,
                    kt,
                    vt,
                    out,
                    r,
                    HEADS,
                    2,
                    HEAD,
                    scale,
                    0,
                    2048,
                    cap,
                    nv,
                    tmp,
                    SPLITS,
                    s.raw()
                )
            )
        },
        rows,
    );
    attend(
        "fa2 packed",
        &|out, _| {
            call!(
                cpp_fa2
                    | rust_fa2::barbatos_glimmer_fa2_prefill_gate_f32(
                        q,
                        gate,
                        ids,
                        pos,
                        kt.cast(),
                        vt.cast(),
                        out,
                        r,
                        HEADS,
                        2,
                        HEAD,
                        scale,
                        0,
                        2048,
                        cap,
                        nv,
                        s.raw()
                    )
            )
        },
        rows,
    );
    attend(
        "fa2 verify",
        &|out, tmp| {
            call!(
                cpp_fa2
                    | rust_fa2::barbatos_glimmer_fa2_verify_splitk_gate_f32(
                        q,
                        gate,
                        ids,
                        pos,
                        kt,
                        vt,
                        out,
                        2,
                        l,
                        HEADS,
                        2,
                        HEAD,
                        scale,
                        0,
                        2048,
                        cap,
                        nv,
                        tmp,
                        SPLITS,
                        s.raw()
                    )
            )
        },
        rows,
    );
    let (k0, v0) = (sides[0].addr() as *const _, sides[2].addr() as *const _);
    attend(
        "fa2 slot",
        &|out, _| {
            call!(
                cpp_fa2
                    | rust_fa2::barbatos_glimmer_fa2_prefill_slot_gate_f32(
                        q,
                        gate,
                        0,
                        st,
                        k0,
                        v0,
                        out,
                        l,
                        HEADS,
                        2,
                        HEAD,
                        scale,
                        0,
                        2048,
                        cap,
                        nv,
                        s.raw()
                    )
            )
        },
        len,
    );
    attend(
        "fa2 slot split",
        &|out, tmp| {
            call!(
                cpp_fa2
                    | rust_fa2::barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32(
                        q,
                        gate,
                        0,
                        st,
                        k0,
                        v0,
                        out,
                        l,
                        HEADS,
                        2,
                        HEAD,
                        scale,
                        0,
                        2048,
                        cap,
                        nv,
                        tmp,
                        SPLITS,
                        s.raw()
                    )
            )
        },
        len,
    );

    // The kernels that write the KV. Each one gets new inputs, so each one changes it.
    let tok = if nvfp4 { 144 } else { 512 };
    let mut last = Vec::new();
    for name in ["write", "split write f32", "split write bf16"] {
        let (a, b) = (up(s, &vec![0f32; n]), up(s, &vec![0f32; n]));
        let (a, b) = (a.as_ptr().cast_mut().cast(), b.as_ptr().cast_mut().cast());
        let (eps, qk, theta) = (1e-5, 1.0, 10_000.0);
        match name {
            "write" => {
                let k = up(s, &rng.floats(rows * 256));
                let v = up(s, &rng.floats(rows * 256));
                call!(
                    cpp | rust::barbatos_glimmer_qk_norm_rope_kv_write_f32(
                        a,
                        k.as_ptr().cast_mut().cast(),
                        v.as_ptr().cast(),
                        ids,
                        pos,
                        kt,
                        vt,
                        r,
                        HEADS,
                        2,
                        HEAD,
                        eps,
                        qk,
                        theta,
                        0,
                        cap,
                        nv,
                        s.raw()
                    )
                );
                s.sync().unwrap();
            }
            "split write f32" => {
                let x = up(s, &rng.floats(rows * 8704));
                call!(
                    cpp | rust::barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_f32(
                        x.as_ptr().cast(),
                        a,
                        b,
                        ids,
                        pos,
                        kt,
                        vt,
                        r,
                        HEADS,
                        2,
                        HEAD,
                        eps,
                        qk,
                        theta,
                        0,
                        cap,
                        nv,
                        s.raw()
                    )
                );
                s.sync().unwrap();
            }
            _ => {
                let x = up(s, &rng.bf16s(rows * 8704));
                call!(
                    cpp | rust::barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_bf16(
                        x.as_ptr().cast(),
                        a,
                        b,
                        ids,
                        pos,
                        kt,
                        vt,
                        r,
                        HEADS,
                        2,
                        HEAD,
                        eps,
                        qk,
                        theta,
                        0,
                        cap,
                        nv,
                        s.raw()
                    )
                );
                s.sync().unwrap();
            }
        }
        let kv: Vec<u8> = sides
            .iter()
            .flat_map(|m| read(s, m.addr(), tokens * tok))
            .collect();
        assert!(kv != last, "{name} wrote nothing");
        last.clone_from(&kv);
        wrote.push((name, kv));
    }
    wrote
}

#[test]
#[ignore = "requires Blackwell GPU"]
fn no_kernel_leaves_the_mapped_kv() {
    init_device(0).unwrap();
    rk::preload().unwrap();
    // SAFETY: the device is initialized; prewarm has no arguments.
    unsafe {
        check(cpp_fa2::barbatos_glimmer_fa2_prewarm()).unwrap();
        check(rust_fa2::barbatos_glimmer_fa2_prewarm()).unwrap();
    }
    let s = CudaStream::new().unwrap();
    let page = VmmBuf::granularity(active_device_id()).unwrap();
    let mut compared = 0;
    for (nvfp4, tok) in [(true, 144), (false, 512)] {
        let tokens = page / tok;
        let slack = page - tokens * tok;
        for ported in [false, true] {
            // The first rows, one row at the very end, and more rows up to the end.
            for rows in [(0, 13), (tokens - 1, 1), (tokens - 9, 9), (tokens - 64, 64)] {
                let plain = run_all(&s, ported, nvfp4, tokens, rows, None, page);
                // Start at the edge, then end at the edge.
                for lead in [0, slack] {
                    let edge = run_all(&s, ported, nvfp4, tokens, rows, Some(lead), page);
                    for ((name, want), (_, got)) in plain.iter().zip(&edge) {
                        let what = format!("{name} rust={ported} nvfp4={nvfp4} {rows:?} +{lead}");
                        assert!(want == got, "{what}: differs from ordinary memory");
                        compared += 1;
                    }
                }
            }
        }
    }
    println!("{compared} kernel runs match");
}
