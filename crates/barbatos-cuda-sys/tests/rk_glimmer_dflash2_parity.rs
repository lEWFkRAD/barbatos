//! DFlash-2 drafter: the Rust port against the real C++ entry points, at full model size.
//!
//! Weights are random but every matrix has its real shape. After each call the whole workspace
//! (all intermediate activations), the draft tokens and the KV rings must match bit for bit. C++
//! runs twice, so C++ nondeterminism is not mistaken for a porting error.
//!
//! `RK_CASE=<text>` runs only the cases whose name contains the text. Racecheck needs this: its memory
//! use grows with every launch, so the full list does not fit in one process.
#![cfg(feature = "rust-kernels")]
#![allow(dead_code)]
use barbatos_cuda_sys::ffi::{glimmer_cublaslt as lt, glimmer_dflash2 as cpp};
use barbatos_cuda_sys::rk::{self, glimmer_dflash2 as rust};
use barbatos_cuda_sys::{check, init_device, CudaStream, DeviceBuf};
use cpp::{GdfDescriptor, GdfLayer, GdfLtMatrix, GdfMatrix, GDF_LAYERS};
use std::ffi::c_void;

const H: usize = 6656;
const I: usize = 19968;
const Q: usize = 4096;
const D: usize = 1024;
const V: usize = 202_048;
const RING_CAP: usize = 4096;
pub const SLOTS: usize = 4;
pub const MAX_BATCH: usize = 8;
pub const MAX_ROWS: usize = 16 * MAX_BATCH;

/// Workspace regions in order, with their F32 count per row.
const REGIONS: [(&str, usize); 12] = [
    ("x", H),
    ("z", H),
    ("a", H),
    ("dyn", 1664),
    ("q", Q),
    ("k", D),
    ("v", D),
    ("att", Q),
    ("gate", I),
    ("up", I),
    ("logits", V),
    ("scratch", 24448),
];

struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in `center +- spread`.
    fn f(&mut self, center: f32, spread: f32) -> f32 {
        center + ((self.u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * spread
    }
    fn f32s(&mut self, n: usize, center: f32, spread: f32) -> Vec<f32> {
        (0..n).map(|_| self.f(center, spread)).collect()
    }
    fn bf16s(&mut self, n: usize, spread: f32) -> Vec<u16> {
        (0..n)
            .map(|_| (self.f(0.0, spread).to_bits() >> 16) as u16)
            .collect()
    }
    /// 36-byte NVFP4 blocks with moderate positive scales.
    fn nvfp4(&mut self, out_dim: usize, in_dim: usize) -> Vec<u8> {
        let mut v = vec![0u8; out_dim * in_dim / 64 * 36];
        for chunk in v.chunks_mut(8) {
            let r = self.u64().to_le_bytes();
            chunk.copy_from_slice(&r[..chunk.len()]);
        }
        for block in v.chunks_mut(36) {
            block[..4].iter_mut().for_each(|s| *s = 0x20 | (*s & 0x1f));
        }
        v
    }
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: only called with plain numeric types.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

pub fn up<T: Copy>(s: &CudaStream, v: &[T]) -> DeviceBuf {
    let bytes = bytes_of(v);
    let mut b = DeviceBuf::alloc(bytes.len().max(16)).unwrap();
    b.copy_from_host_async(bytes, s).unwrap();
    s.sync().unwrap();
    b
}

fn down(s: &CudaStream, b: &DeviceBuf) -> Vec<u8> {
    let mut v = vec![0; b.bytes()];
    b.copy_to_host_async(&mut v, s).unwrap();
    s.sync().unwrap();
    v
}

/// One weight in both layouts.
struct Weight {
    raw: DeviceBuf,
    codes: DeviceBuf,
    scales: DeviceBuf,
}

impl Weight {
    fn new(s: &CudaStream, rng: &mut Rng, out_dim: usize, in_dim: usize) -> Self {
        let raw = up(s, &rng.nvfp4(out_dim, in_dim));
        let (m, n) = (out_dim as i32, in_dim as i32);
        // SAFETY: both outputs have the sizes the C ABI reports for this shape.
        unsafe {
            let codes = DeviceBuf::alloc(lt::barbatos_glimmer_lt_weight_codes_bytes(m, n)).unwrap();
            let scales =
                DeviceBuf::alloc(lt::barbatos_glimmer_lt_weight_scales_bytes(m, n)).unwrap();
            let (c, sc) = (
                codes.as_ptr().cast_mut().cast(),
                scales.as_ptr().cast_mut().cast(),
            );
            check(lt::barbatos_glimmer_lt_convert_weight(
                raw.as_ptr(),
                c,
                sc,
                m,
                n,
                s.raw(),
            ))
            .unwrap();
            s.sync().unwrap();
            Self { raw, codes, scales }
        }
    }
    fn m(&self, scale: f32) -> GdfMatrix {
        GdfMatrix {
            data: self.raw.as_ptr().cast(),
            scale,
        }
    }
    fn lt(&self) -> GdfLtMatrix {
        GdfLtMatrix {
            codes: self.codes.as_ptr().cast(),
            scales: self.scales.as_ptr().cast(),
        }
    }
}

/// A full-size random drafter.
pub struct Model {
    pub s: CudaStream,
    pub desc: GdfDescriptor,
    pub workspace: DeviceBuf,
    pub ids: DeviceBuf,
    pub rings: DeviceBuf,
    pristine_rings: DeviceBuf,
    /// `[5][MAX_ROWS][H]`, the layout the engine captures taps in.
    pub taps: DeviceBuf,
    slot_ids: DeviceBuf,
    _keep: Vec<DeviceBuf>,
    _weights: Vec<Weight>,
}

impl Model {
    pub fn new() -> Self {
        init_device(0).unwrap();
        rk::preload().unwrap();
        let s = CudaStream::new().unwrap();
        let mut rng = Rng(7);
        let mut keep = Vec::new();
        // The large matrices are shared between layers with a different scale in each.
        let shapes = [
            (H, 5 * H),
            (V, H),
            (V, H),
            (Q, H),
            (D, H),
            (D, H),
            (H, Q),
            (I, H),
            (I, H),
            (H, I),
        ];
        let w: Vec<Weight> = shapes
            .iter()
            .map(|&(m, n)| Weight::new(&s, &mut rng, m, n))
            .collect();
        let [fc, embed, head, q, k, v, o, gate, upw, downw] = &w[..] else {
            unreachable!()
        };
        let mut hold = |b: DeviceBuf| {
            let p = b.as_ptr();
            keep.push(b);
            p
        };
        let ring_half = SLOTS * RING_CAP * D;
        let ring_init = rng.bf16s(GDF_LAYERS * 2 * ring_half, 1.0);
        let (rings, pristine_rings) = (up(&s, &ring_init), up(&s, &ring_init));
        let ring = |i: usize| {
            rings
                .as_ptr()
                .cast_mut()
                .cast::<u16>()
                .wrapping_add(i * ring_half)
        };
        let unit = |n: usize| 0.5 / (n as f32).sqrt();
        let layers: [GdfLayer; GDF_LAYERS] = std::array::from_fn(|l| {
            let g = 1.0 + 0.1 * l as f32;
            let mut f = |n: usize, c: f32, sp: f32| hold(up(&s, &rng.f32s(n, c, sp))).cast::<f32>();
            let (input_norm, post_norm) = (f(H, 1.0, 0.3), f(H, 1.0, 0.3));
            let (qn, kn) = (f(128, 1.2, 0.3), f(128, 1.2, 0.3));
            let base = [f(4 * H, 0.3, 0.5), f(4 * H, 0.3, 0.5)];
            let mut p = || hold(up(&s, &rng.bf16s(1664 * H, 0.004))).cast::<u16>();
            GdfLayer {
                q: q.m(unit(H) * g),
                k: k.m(unit(H) * g),
                v: v.m(unit(H) * g),
                o: o.m(unit(Q) * g),
                gate: gate.m(unit(H) * g),
                up: upw.m(unit(H) * g),
                down: downw.m(unit(I) * g),
                q_lt: q.lt(),
                k_lt: k.lt(),
                v_lt: v.lt(),
                o_lt: o.lt(),
                gate_lt: gate.lt(),
                up_lt: upw.lt(),
                down_lt: downw.lt(),
                input_norm,
                post_norm,
                qn,
                kn,
                base,
                projection: [p(), p()],
                keys: ring(2 * l),
                values: ring(2 * l + 1),
            }
        });
        // SAFETY: the context lives as long as the process.
        let lt_ctx = unsafe {
            lt::barbatos_glimmer_lt_create(lt::BARBATOS_GLIMMER_LT_DEFAULT_WORKSPACE_BYTES)
        };
        assert!(!lt_ctx.is_null());
        // SAFETY: scalar argument.
        let ws_bytes = unsafe { cpp::barbatos_glimmer_df2_workspace_bytes(MAX_BATCH as i32) };
        let per_row: usize = REGIONS.iter().map(|r| r.1).sum();
        assert_eq!(ws_bytes, MAX_ROWS * per_row * 4);
        let workspace = DeviceBuf::alloc(ws_bytes).unwrap();
        let ids = up(&s, &[-1i32; MAX_BATCH * 15]);
        let anchors: [i32; MAX_BATCH] = [17, 0, V as i32 - 1, 201_818, 99_999, 5, 123_456, 64];
        // Empty context, below, at and above the 2048 window, ring wrap, and far past it.
        let positions = [3000i32, 0, 2047, 5000, 5, 4095, 2048, 100_001];
        let slot_ids = up(&s, &[2i32, 0, 3, 1, 1, 2, 0, 3]);
        let mut taps = Vec::with_capacity(5 * MAX_ROWS * H);
        for tap in 0..5 {
            taps.extend(rng.f32s(MAX_ROWS * H, 0.0, 0.5 * 4f32.powi(tap)));
        }
        let desc = GdfDescriptor {
            fc: fc.m(unit(5 * H)),
            embedding: embed.m(0.2),
            head: head.m(unit(H) * 3.0),
            fc_lt: fc.lt(),
            head_lt: head.lt(),
            lt_ctx: lt_ctx.cast(),
            lt: 1,
            hidden_norm: hold(up(&s, &rng.f32s(H, 1.0, 0.3))).cast(),
            norm: hold(up(&s, &rng.f32s(H, 1.0, 0.3))).cast(),
            layers,
            selector: hold(up(&s, &rng.bf16s(256 * H, 0.02))).cast(),
            pred: hold(up(&s, &rng.bf16s(V * 256, 1.0))).cast(),
            succ: hold(up(&s, &rng.bf16s(V * 256, 1.0))).cast(),
            anchors: hold(up(&s, &anchors)).cast(),
            positions: hold(up(&s, &positions)).cast(),
            slot_ids: slot_ids.as_ptr().cast(),
            ids: ids.as_ptr().cast_mut().cast(),
            workspace: workspace.as_ptr().cast_mut().cast(),
            fast: 1,
            ring_cap: RING_CAP as i32,
        };
        let taps = up(&s, &taps);
        Self {
            s,
            desc,
            workspace,
            ids,
            rings,
            pristine_rings,
            taps,
            slot_ids,
            _keep: keep,
            _weights: w,
        }
    }

    pub fn d(&self) -> *const c_void {
        (&raw const self.desc).cast()
    }

    pub fn forward(&self, ported: bool, b: i32, k: i32) -> i32 {
        // SAFETY: the descriptor covers MAX_BATCH lanes.
        unsafe {
            if ported {
                rust::barbatos_glimmer_df2_forward(self.d(), b, k, self.s.raw())
            } else {
                cpp::barbatos_glimmer_df2_forward(self.d(), b, k, self.s.raw())
            }
        }
    }

    pub fn commit_slot(
        &self,
        ported: bool,
        n: i32,
        strides: [i32; 2],
        slot: i32,
        pos0: i32,
    ) -> i32 {
        let (t, [a, b]) = (self.taps.as_ptr().cast(), strides);
        // SAFETY: callers keep every strided row inside `taps`.
        unsafe {
            if ported {
                rust::barbatos_glimmer_df2_commit_slot(
                    self.d(),
                    n,
                    t,
                    a,
                    b,
                    slot,
                    pos0,
                    self.s.raw(),
                )
            } else {
                cpp::barbatos_glimmer_df2_commit_slot(
                    self.d(),
                    n,
                    t,
                    a,
                    b,
                    slot,
                    pos0,
                    self.s.raw(),
                )
            }
        }
    }

    pub fn commit_indexed(&self, ported: bool, n: i32, rows: &DeviceBuf, pairs: &DeviceBuf) -> i32 {
        let (t, a, b) = (self.taps.as_ptr().cast(), H as i32, (MAX_ROWS * H) as i32);
        let (r, p) = (rows.as_ptr().cast(), pairs.as_ptr().cast());
        // SAFETY: `rows` indexes `taps`, and `pairs` names valid unique ring cells.
        unsafe {
            if ported {
                rust::barbatos_glimmer_df2_commit_indexed(self.d(), n, t, a, b, r, p, self.s.raw())
            } else {
                cpp::barbatos_glimmer_df2_commit_indexed(self.d(), n, t, a, b, r, p, self.s.raw())
            }
        }
    }

    pub fn clear(&self, ported: bool, slot: i32, lo: i32, hi: i32) -> i32 {
        // SAFETY: `slot` is below SLOTS.
        unsafe {
            if ported {
                rust::barbatos_glimmer_df2_clear_cells(self.d(), slot, lo, hi, self.s.raw())
            } else {
                cpp::barbatos_glimmer_df2_clear_cells(self.d(), slot, lo, hi, self.s.raw())
            }
        }
    }

    /// Runs from a fixed starting state and returns `[workspace, ids, rings]`.
    fn state_after(&mut self, rings: bool, f: impl Fn(&Self) -> i32) -> [Vec<u8>; 3] {
        let s = &self.s;
        // A fixed fill makes missed or stray writes visible.
        self.workspace
            .copy_from_host_async(&vec![0xa5; self.workspace.bytes()], s)
            .unwrap();
        self.ids
            .copy_from_host_async(&vec![0xff; self.ids.bytes()], s)
            .unwrap();
        if rings {
            self.rings
                .copy_from_device_async(&self.pristine_rings, s)
                .unwrap();
        }
        s.sync().unwrap();
        check(f(self)).unwrap();
        let r = if rings {
            down(&self.s, &self.rings)
        } else {
            Vec::new()
        };
        [down(&self.s, &self.workspace), down(&self.s, &self.ids), r]
    }

    fn selected(name: &str) -> bool {
        std::env::var("RK_CASE").map_or(true, |want| name.contains(&want))
    }

    /// C++ twice, Rust once. Returns whether the Rust state is exact.
    fn case(
        &mut self,
        name: &str,
        rows: usize,
        rings: bool,
        f: impl Fn(&Self, bool) -> i32,
    ) -> bool {
        if !Self::selected(name) {
            return true;
        }
        let a = self.state_after(rings, |m| f(m, false));
        let a2 = self.state_after(rings, |m| f(m, false));
        let r = self.state_after(rings, |m| f(m, true));
        assert_live(&a[0], rows);
        let control = describe(&a, &a2, rows);
        let port = describe(&a, &r, rows);
        let note = if control.is_empty() {
            String::new()
        } else {
            format!("  [C++ vs itself:{control}]")
        };
        if port.is_empty() {
            println!("exact  {name}{note}");
        } else {
            println!("DIFF   {name}:{port}{note}");
        }
        port.is_empty()
    }
}

/// Matching bytes prove nothing if the activations blew up or died out, so require finite, non-zero
/// values in every region that a call wrote.
fn assert_live(workspace: &[u8], rows: usize) {
    let mut at = 0;
    for (name, per_row) in &REGIONS[..10] {
        let end = at + rows * per_row * 4;
        let written = || {
            let words = workspace[at..end]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()));
            words.filter(|&w| w != 0xa5a5_a5a5).map(f32::from_bits)
        };
        // These can hold BF16 pairs or token ids, where an F32 view means nothing.
        if !matches!(*name, "up" | "z" | "gate") && written().next().is_some() {
            assert!(
                written().all(f32::is_finite),
                "{name} has non-finite values"
            );
            assert!(
                written().filter(|v| v.abs() > 1e-6).count() * 2 > written().count(),
                "{name} is mostly zero"
            );
        }
        at = end;
    }
}

/// Lists every region that differs, or returns an empty string.
fn describe(a: &[Vec<u8>; 3], b: &[Vec<u8>; 3], rows: usize) -> String {
    let mut out = String::new();
    let mut cmp = |name: &str, x: &[u8], y: &[u8]| {
        let pairs = || {
            x.chunks(4)
                .zip(y.chunks(4))
                .enumerate()
                .filter(|(_, (p, q))| p != q)
        };
        if x != y {
            out += &format!(
                " {name}({} of {}, first {})",
                pairs().count(),
                x.len() / 4,
                pairs().next().unwrap().0
            );
        }
    };
    let mut at = 0;
    for (name, per_row) in REGIONS {
        let end = at + rows * per_row * 4;
        cmp(name, &a[0][at..end], &b[0][at..end]);
        at = end;
    }
    cmp("past-end", &a[0][at..], &b[0][at..]);
    cmp("ids", &a[1], &b[1]);
    cmp("rings", &a[2], &b[2]);
    out
}

#[test]
#[ignore = "requires Blackwell GPU"]
fn dflash2_parity() {
    let mut m = Model::new();
    let slot_ids = m.desc.slot_ids;
    let mut bad = 0;
    let mut distinct = std::collections::BTreeSet::<i32>::new();
    for (lt, fast, shapes) in [
        (
            1,
            1,
            &[
                (1, 15),
                (1, 1),
                (2, 7),
                (3, 5),
                (4, 1),
                (4, 2),
                (4, 15),
                (8, 15),
            ][..],
        ),
        (0, 1, &[(1, 15), (1, 1), (4, 3)][..]),
        (0, 0, &[(1, 15), (2, 1)][..]),
    ] {
        (m.desc.lt, m.desc.fast) = (lt, fast);
        for &(b, k) in shapes {
            for mapped in [true, false] {
                // Without a map, lane `b` uses slot `b`.
                if !mapped && b as usize > SLOTS {
                    continue;
                }
                m.desc.slot_ids = if mapped { slot_ids } else { std::ptr::null() };
                let name = format!("forward b={b} k={k} lt={lt} fast={fast} mapped={mapped}");
                bad +=
                    usize::from(!m.case(&name, 16 * b as usize, false, |m, r| m.forward(r, b, k)));
                if !Model::selected(&name) {
                    continue;
                }
                let ids: Vec<i32> = down(&m.s, &m.ids)
                    .chunks(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let (used, rest) = ids.split_at((b * k) as usize);
                assert!(
                    used.iter().all(|i| (0..V as i32).contains(i)),
                    "bad draft tokens {used:?}"
                );
                distinct.extend(used);
                assert!(rest.iter().all(|&i| i == -1), "wrote past the draft tokens");
            }
        }
    }
    // The rerank only leaves its choice behind, so the choices have to vary to test it.
    println!("{} distinct draft tokens", distinct.len());
    assert!(
        distinct.len() > 50 || std::env::var_os("RK_CASE").is_some(),
        "draft tokens barely vary"
    );
    m.desc.slot_ids = slot_ids;
    let engine = [H as i32, (MAX_ROWS * H) as i32];
    let packed = [5 * H as i32, H as i32];
    for (lt, fast) in [(1, 1), (0, 1), (0, 0)] {
        (m.desc.lt, m.desc.fast) = (lt, fast);
        for (n, strides, slot, pos0) in [
            (1, engine, 0, 0),
            (3, packed, 1, 77),
            (4, engine, 3, 4094),
            (100, packed, 2, 10_000),
            (128, engine, 0, 4000),
        ] {
            if fast == 0 && n > 4 {
                continue;
            }
            let name = format!(
                "commit_slot n={n} strides={strides:?} slot={slot} pos={pos0} lt={lt} fast={fast}"
            );
            bad += usize::from(!m.case(&name, n as usize, true, |m, r| {
                m.commit_slot(r, n, strides, slot, pos0)
            }));
        }
    }
    (m.desc.lt, m.desc.fast) = (1, 1);
    for n in [2i32, 37, 128] {
        let rows = up(
            &m.s,
            &(0..n)
                .map(|r| (r * 53 + 11) % MAX_ROWS as i32)
                .collect::<Vec<_>>(),
        );
        let pairs = up(
            &m.s,
            &(0..n)
                .flat_map(|r| [r % SLOTS as i32, 4090 + r])
                .collect::<Vec<_>>(),
        );
        let name = format!("commit_indexed n={n}");
        bad += usize::from(!m.case(&name, n as usize, true, |m, r| {
            m.commit_indexed(r, n, &rows, &pairs)
        }));
    }
    for (slot, lo, hi) in [
        (0, 0, 4096),
        (3, 100, 101),
        (1, 4000, 4200),
        (2, 9, 9),
        (2, 5, 100_000),
    ] {
        let name = format!("clear_cells slot={slot} {lo}..{hi}");
        bad += usize::from(!m.case(&name, 16, true, |m, r| m.clear(r, slot, lo, hi)));
    }
    for (b, k) in [(0, 1), (33, 1), (1, 0), (1, 16)] {
        assert_eq!(
            (m.forward(false, b, k), m.forward(true, b, k)),
            (1, 1),
            "b={b} k={k} must be rejected"
        );
    }
    assert_eq!(bad, 0, "{bad} cases are not bit-exact");
}
