//! Tensor-core FlashAttention for Muse Glimmer: the Rust port of `cuda/src/glimmer_fa2_prefill.cu`.
//!
//! A block is 8 warps. Each warp owns one query token and the 16 Q heads that share a KV head, which
//! are the 16 rows of one `mma.m16n8k16`. KV tiles of 64 positions are staged in shared memory and
//! double-buffered. Layouts match the C++ file:
//!   K : bf16   [64][136]
//!   Vp: bf16x2 [32][136], word = {V[2p][d], V[2p+1][d]}, so a PV fragment is one 32-bit load.
//!
//! Loops over fragments are expanded with `rep!`. Left to the optimizer they stay partly rolled, the
//! register arrays get indexed dynamically, and everything spills to local memory (5-11x slower).

use crate::common::*;
use core::f32::consts::{LN_2, LOG2_E};
use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_all};
use cuda_device::{DynamicSharedArray, kernel, launch_bounds, ptx_asm, thread};
use cuda_host::cuda_module;

const WARPS: i32 = 8;
const TILE_POS: i32 = 64;
const K_ROW: usize = 272;
const VP_ROW: usize = 544;
const VP_OFF: usize = 64 * K_ROW;
const TILE_BYTES: usize = VP_OFF + 32 * VP_ROW;
const PARTIAL_FLOATS: usize = 136;
const MASKED: f32 = -1e30;
const UNSET: f32 = -1e29;

/// Repeats a block with a literal index, so every array access has a constant subscript.
macro_rules! rep {
    (2, $i:ident, $b:expr) => { rep!(@ $i, $b, 0 1) };
    (4, $i:ident, $b:expr) => { rep!(@ $i, $b, 0 1 2 3) };
    (8, $i:ident, $b:expr) => { rep!(@ $i, $b, 0 1 2 3 4 5 6 7) };
    (16, $i:ident, $b:expr) => { rep!(@ $i, $b, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15) };
    (@ $i:ident, $b:expr, $($n:literal)+) => {{ $({ let $i: usize = $n; $b })+ }};
}

/// Global load: coherent when a producer grid may just have written the data (`COH`), else through
/// the read-only path. Mirrors `barbatos_pdl_coherent` in the C++ kernels.
#[inline(always)]
unsafe fn rd<const COH: bool, T: ReadOnly>(p: *const T) -> T {
    unsafe { if COH { *p } else { ld(p) } }
}

/// `ld.relaxed.gpu`: metadata read ahead of `pdl_wait`, bypassing stale L1 lines.
#[inline(always)]
unsafe fn load_settled(p: *const i32) -> i32 {
    let v: i32;
    unsafe { ptx_asm!("ld.relaxed.gpu.global.b32 %0, [%1];", out("=r") v, in("l") p as u64) };
    v
}

/// `__floats2bfloat162_rn(lo, hi)`
#[inline(always)]
fn pack(lo: f32, hi: f32) -> u32 {
    let v: u32;
    // SAFETY: pure register conversion.
    unsafe {
        ptx_asm!("cvt.rn.bf16x2.f32 %0, %1, %2;", out("=r") v, in("f") hi, in("f") lo, options(register_only));
    }
    v
}

#[inline(always)]
fn mma(a: [u32; 4], b0: u32, b1: u32, c: [f32; 4]) -> [f32; 4] {
    let x: f32;
    let y: f32;
    let z: f32;
    let w: f32;
    // SAFETY: register-only tensor-core multiply-accumulate.
    unsafe {
        ptx_asm!(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};",
            out("=f") x, out("=f") y, out("=f") z, out("=f") w,
            in("r") a[0], in("r") a[1], in("r") a[2], in("r") a[3], in("r") b0, in("r") b1,
            in("f") c[0], in("f") c[1], in("f") c[2], in("f") c[3],
            options(register_only)
        );
    }
    [x, y, z, w]
}

// ================================================================================================
// KV staging
// ================================================================================================

/// The KV range one block works on.
#[derive(Clone, Copy)]
struct Kv {
    k: *const u8,
    v: *const u8,
    kh: i32,
    n_head_kv: i32,
    last: i32,
    cap: i32,
}

impl Kv {
    #[inline(always)]
    unsafe fn offset<const SW: bool>(&self, t: i32, entry: usize) -> usize {
        let idx = if SW { unsafe { rem_pos(t, self.cap) } } else { t };
        (idx as usize * self.n_head_kv as usize + self.kh as usize) * entry
    }
}

const U4_ZERO: U4 = U4 { x: 0, y: 0, z: 0, w: 0 };

#[inline(always)]
unsafe fn load_bf16<const SW: bool, const COH: bool>(tile: *mut u8, kv: &Kv, base: i32, tid: i32) {
    unsafe {
        rep!(4, i, {
            let ci = tid + i as i32 * 256;
            let (pos, c) = (ci >> 4, (ci & 15) as usize);
            let t = base + pos;
            let dst = tile.add(pos as usize * K_ROW + c * 16);
            if t <= kv.last {
                let src = kv.k.add(kv.offset::<SW>(t, 256) + c * 16);
                cp_async_cg_16(dst as *mut u32, src as *const u32);
            } else {
                *(dst as *mut U4) = U4_ZERO;
            }
        });
        rep!(2, i, {
            let ci = tid + i as i32 * 256;
            let (pi, c) = (ci >> 4, (ci & 15) as usize);
            let t0 = base + 2 * pi;
            let mut a = U4_ZERO;
            let mut b = U4_ZERO;
            if t0 <= kv.last {
                a = rd::<COH, U4>(kv.v.add(kv.offset::<SW>(t0, 256) + c * 16) as *const U4);
            }
            if t0 + 1 <= kv.last {
                b = rd::<COH, U4>(kv.v.add(kv.offset::<SW>(t0 + 1, 256) + c * 16) as *const U4);
            }
            let lo = |x: u32, y: u32| (x & 0xffff) | (y << 16);
            let hi = |x: u32, y: u32| (x >> 16) | (y & 0xffff_0000);
            let dst = tile.add(VP_OFF + pi as usize * VP_ROW + c * 32) as *mut U4;
            *dst = U4 { x: lo(a.x, b.x), y: hi(a.x, b.x), z: lo(a.y, b.y), w: hi(a.y, b.y) };
            *dst.add(1) = U4 { x: lo(a.z, b.z), y: hi(a.z, b.z), z: lo(a.w, b.w), w: hi(a.w, b.w) };
        });
    }
}

#[derive(Clone, Copy)]
struct NvSub {
    codes: U2,
    sc: u32,
}

const NV_ZERO: NvSub = NvSub { codes: U2 { x: 0, y: 0 }, sc: 0 };

/// Raw NVFP4 sub-blocks one thread decodes: two of K at one position, one of V at two positions.
#[derive(Clone, Copy)]
struct NvRaw {
    k0: NvSub,
    k1: NvSub,
    v0: NvSub,
    v1: NvSub,
}

#[inline(always)]
unsafe fn nv_load<const COH: bool>(head: *const u8, sb: usize) -> NvSub {
    unsafe {
        NvSub {
            codes: rd::<COH, U2>(head.add(8 + 8 * sb) as *const U2),
            sc: rd::<COH, u8>(head.add(sb)) as u32,
        }
    }
}

#[inline(always)]
unsafe fn nv_prefetch<const SW: bool, const COH: bool>(kv: &Kv, base: i32, tid: i32) -> NvRaw {
    unsafe {
        let mut r = NvRaw { k0: NV_ZERO, k1: NV_ZERO, v0: NV_ZERO, v1: NV_ZERO };
        let t = base + (tid >> 2);
        if t <= kv.last {
            let head = kv.k.add(kv.offset::<SW>(t, 72));
            let sb = 2 * (tid & 3) as usize;
            r.k0 = nv_load::<COH>(head, sb);
            r.k1 = nv_load::<COH>(head, sb + 1);
        }
        let sb = (tid & 7) as usize;
        let t0 = base + 2 * (tid >> 3);
        if t0 <= kv.last {
            r.v0 = nv_load::<COH>(kv.v.add(kv.offset::<SW>(t0, 72)), sb);
        }
        if t0 + 1 <= kv.last {
            r.v1 = nv_load::<COH>(kv.v.add(kv.offset::<SW>(t0 + 1, 72)), sb);
        }
        r
    }
}

/// 16 values as bf16 pairs in dim order. Byte `b` of the codes holds dims `b` and `b + 8`.
#[inline(always)]
fn nv_decode(s: NvSub) -> [u32; 8] {
    let sc = ue4m3_to_f32(s.sc as u8);
    let mut out = [0u32; 8];
    rep!(4, k, {
        let word = if k < 2 { s.codes.x } else { s.codes.y };
        let sh = (k as u32 & 1) * 16;
        let f0 = e2m1x2((word >> sh) & 0xff);
        let f1 = e2m1x2((word >> (sh + 8)) & 0xff);
        out[k] = pack(f0.0 * sc, f1.0 * sc);
        out[k + 4] = pack(f0.1 * sc, f1.1 * sc);
    });
    out
}

#[inline(always)]
unsafe fn nv_store(tile: *mut u8, r: &NvRaw, tid: i32) {
    unsafe {
        let a = nv_decode(r.k0);
        let b = nv_decode(r.k1);
        let k = tile.add((tid >> 2) as usize * K_ROW + (tid & 3) as usize * 64) as *mut U4;
        *k = U4 { x: a[0], y: a[1], z: a[2], w: a[3] };
        *k.add(1) = U4 { x: a[4], y: a[5], z: a[6], w: a[7] };
        *k.add(2) = U4 { x: b[0], y: b[1], z: b[2], w: b[3] };
        *k.add(3) = U4 { x: b[4], y: b[5], z: b[6], w: b[7] };
        let a = nv_decode(r.v0);
        let b = nv_decode(r.v1);
        let v = tile.add(VP_OFF + (tid >> 3) as usize * VP_ROW + (tid & 7) as usize * 64) as *mut U4;
        rep!(4, m, {
            let (w0, z0, w1, z1) = (a[2 * m], b[2 * m], a[2 * m + 1], b[2 * m + 1]);
            *v.add(m) = U4 {
                x: (w0 & 0xffff) | (z0 << 16),
                y: (w0 >> 16) | (z0 & 0xffff_0000),
                z: (w1 & 0xffff) | (z1 << 16),
                w: (w1 >> 16) | (z1 & 0xffff_0000),
            };
        });
    }
}

// ================================================================================================
// Attention over one tile
// ================================================================================================

/// Online-softmax accumulators for MMA rows `g` and `g + 8`.
#[derive(Clone, Copy)]
struct Acc {
    o: [[f32; 4]; 16],
    m: [f32; 2],
    l: [f32; 2],
}

const ACC_ZERO: Acc = Acc { o: [[0.0; 4]; 16], m: [MASKED; 2], l: [0.0; 2] };

#[inline(always)]
fn exp2_or_zero<const MASK: bool>(x: f32, m: f32) -> f32 {
    if !MASK || x > UNSET { (x - m).exp2() } else { 0.0 }
}

#[inline(always)]
unsafe fn tile_update<const SW: bool, const MASK: bool>(
    tile: *const u8,
    q: &[[u32; 4]; 8],
    acc: &mut Acc,
    q_pos: i32,
    base: i32,
    scale_log2: f32,
    window: i32,
    g: usize,
    t4: usize,
) {
    unsafe {
        // S = Q K^T
        let kp = tile.add(g * K_ROW + t4 * 4);
        let mut s = [[0.0f32; 4]; 8];
        rep!(8, kb, {
            rep!(8, nt, {
                let p = kp.add(nt * 8 * K_ROW + kb * 32) as *const u32;
                s[nt] = mma(q[kb], *p, *p.add(4), s[nt]);
            })
        });
        // nvcc rounds these products before they are used, so they must not contract.
        if MASK {
            let lo = q_pos - window + 1;
            rep!(8, nt, {
                let c0 = base + (nt * 8 + 2 * t4) as i32;
                let c1 = c0 + 1;
                let ok0 = c0 <= q_pos && (!SW || c0 >= lo);
                let ok1 = c1 <= q_pos && (!SW || c1 >= lo);
                s[nt][0] = if ok0 { mul_rn(s[nt][0], scale_log2) } else { MASKED };
                s[nt][1] = if ok1 { mul_rn(s[nt][1], scale_log2) } else { MASKED };
                s[nt][2] = if ok0 { mul_rn(s[nt][2], scale_log2) } else { MASKED };
                s[nt][3] = if ok1 { mul_rn(s[nt][3], scale_log2) } else { MASKED };
            });
        } else {
            rep!(8, nt, rep!(4, j, s[nt][j] = mul_rn(s[nt][j], scale_log2)));
        }

        // Online softmax in log2 space
        rep!(2, r, {
            let j = 2 * r;
            let mut mx = fmax(s[0][j], s[0][j + 1]);
            rep!(8, nt, if nt > 0 { mx = fmax(mx, fmax(s[nt][j], s[nt][j + 1])) });
            mx = fmax(mx, shfl_xor(mx, 1));
            mx = fmax(mx, shfl_xor(mx, 2));
            let mn = fmax(acc.m[r], mx);
            let alpha = if acc.m[r] > UNSET { (acc.m[r] - mn).exp2() } else { 0.0 };
            let mut sum = 0.0f32;
            rep!(8, nt, {
                let a = exp2_or_zero::<MASK>(s[nt][j], mn);
                let b = exp2_or_zero::<MASK>(s[nt][j + 1], mn);
                s[nt][j] = a;
                s[nt][j + 1] = b;
                sum += a + b;
            });
            sum += shfl_xor(sum, 1);
            sum += shfl_xor(sum, 2);
            acc.l[r] = acc.l[r].mul_add(alpha, sum);
            acc.m[r] = mn;
            rep!(16, nt, {
                acc.o[nt][j] *= alpha;
                acc.o[nt][j + 1] *= alpha;
            });
        });

        // O += P V
        let vp = tile.add(VP_OFF + t4 * VP_ROW + g * 4);
        rep!(4, ks, {
            let (x, y) = (s[2 * ks], s[2 * ks + 1]);
            let p = [pack(x[0], x[1]), pack(x[2], x[3]), pack(y[0], y[1]), pack(y[2], y[3])];
            rep!(16, nt, {
                let b = vp.add(ks * 8 * VP_ROW + nt * 32);
                acc.o[nt] = mma(p, *(b as *const u32), *(b.add(4 * VP_ROW) as *const u32), acc.o[nt]);
            })
        });
    }
}

/// One lane's query: its token row, head and position.
#[derive(Clone, Copy)]
struct Lane {
    tid: i32,
    g: usize,
    t4: usize,
    /// Flat `(row, head)` index of MMA row `g`. Row `g + 8` is 8 heads later.
    head: usize,
    q_pos: i32,
    active: bool,
}

#[inline(always)]
unsafe fn sweep<const NV: bool, const SW: bool, const COH: bool>(
    q: *const f32,
    kv: &Kv,
    kv_base: i32,
    ntiles: i32,
    ln: &Lane,
    attn_scale: f32,
    window: i32,
) -> Acc {
    unsafe {
        let tiles = DynamicSharedArray::<U4>::get() as *mut u8;
        let mut qf = [[0u32; 4]; 8];
        if ln.active {
            let q0 = q.add(ln.head * 128 + 2 * ln.t4);
            let q1 = q0.add(8 * 128);
            let f = f32::from_bits;
            rep!(8, kb, {
                let a = rd::<COH, U2>(q0.add(kb * 16) as *const U2);
                let b = rd::<COH, U2>(q0.add(kb * 16 + 8) as *const U2);
                let c = rd::<COH, U2>(q1.add(kb * 16) as *const U2);
                let d = rd::<COH, U2>(q1.add(kb * 16 + 8) as *const U2);
                qf[kb] = [pack(f(a.x), f(a.y)), pack(f(c.x), f(c.y)), pack(f(b.x), f(b.y)), pack(f(d.x), f(d.y))];
            });
        }
        let mut acc = ACC_ZERO;
        if ntiles > 0 {
            if NV {
                let raw = nv_prefetch::<SW, COH>(kv, kv_base, ln.tid);
                nv_store(tiles, &raw, ln.tid);
            } else {
                load_bf16::<SW, COH>(tiles, kv, kv_base, ln.tid);
                cp_async_commit_group();
                cp_async_wait_all();
            }
            sync();
        }
        let scale_log2 = attn_scale * LOG2_E;
        let lo = ln.q_pos - window + 1;
        let mut cur = 0usize;
        let mut c = 0;
        while c < ntiles {
            let base = kv_base + c * TILE_POS;
            let next = cur ^ 1;
            let more = c + 1 < ntiles;
            let mut raw = NvRaw { k0: NV_ZERO, k1: NV_ZERO, v0: NV_ZERO, v1: NV_ZERO };
            if more {
                if NV {
                    raw = nv_prefetch::<SW, COH>(kv, base + TILE_POS, ln.tid);
                } else {
                    load_bf16::<SW, COH>(tiles.add(next * TILE_BYTES), kv, base + TILE_POS, ln.tid);
                    cp_async_commit_group();
                }
            }
            if ln.active {
                let tile = tiles.add(cur * TILE_BYTES) as *const u8;
                if base + TILE_POS - 1 <= ln.q_pos && (!SW || base >= lo) {
                    tile_update::<SW, false>(tile, &qf, &mut acc, ln.q_pos, base, scale_log2, window, ln.g, ln.t4);
                } else {
                    tile_update::<SW, true>(tile, &qf, &mut acc, ln.q_pos, base, scale_log2, window, ln.g, ln.t4);
                }
            }
            if more {
                if NV {
                    nv_store(tiles.add(next * TILE_BYTES), &raw, ln.tid);
                } else {
                    cp_async_wait_all();
                }
                sync();
                cur = next;
            }
            c += 1;
        }
        acc
    }
}

// ================================================================================================
// Outputs
// ================================================================================================

#[inline(always)]
unsafe fn put2(p: *mut f32, x: f32, y: f32) {
    unsafe { *(p as *mut U2) = U2 { x: x.to_bits(), y: y.to_bits() } }
}

#[inline(always)]
unsafe fn store_ml(partial: *mut f32, ln: &Lane, n_splits: i32, sp: i32, m: [f32; 2], l: [f32; 2]) {
    if ln.t4 == 0 {
        rep!(2, r, unsafe {
            let p = partial.add(((ln.head + 8 * r) * n_splits as usize + sp as usize) * PARTIAL_FLOATS);
            *p.add(128) = m[r];
            *p.add(129) = l[r];
        });
    }
}

#[inline(always)]
unsafe fn store_split(partial: *mut f32, ln: &Lane, n_splits: i32, sp: i32, acc: &Acc, set: [bool; 2]) {
    unsafe {
        rep!(2, r, {
            let p = partial.add(((ln.head + 8 * r) * n_splits as usize + sp as usize) * PARTIAL_FLOATS + 2 * ln.t4);
            rep!(16, nt, put2(p.add(nt * 8), acc.o[nt][2 * r], acc.o[nt][2 * r + 1]));
        });
        let m = |r: usize| if set[r] { acc.m[r] * LN_2 } else { MASKED };
        store_ml(partial, ln, n_splits, sp, [m(0), m(1)], acc.l);
    }
}

#[inline(always)]
unsafe fn store_gated<const COH: bool>(gate: *const f32, out: *mut f32, ln: &Lane, acc: &Acc) {
    unsafe {
        rep!(2, r, {
            let inv = if acc.l[r] > 0.0 { 1.0 / acc.l[r] } else { 0.0 };
            let off = (ln.head + 8 * r) * 128 + 2 * ln.t4;
            rep!(16, nt, {
                let gv = rd::<COH, U2>(gate.add(off + nt * 8) as *const U2);
                put2(
                    out.add(off + nt * 8),
                    acc.o[nt][2 * r] * inv * sigmoid_strict(f32::from_bits(gv.x)),
                    acc.o[nt][2 * r + 1] * inv * sigmoid_strict(f32::from_bits(gv.y)),
                );
            });
        });
    }
}

/// `(first KV position, last KV position, tile count)` for query rows `q0..q1` at `pos`.
#[inline(always)]
fn kv_range<const SW: bool>(pos: i32, q0: i32, q1: i32, window: i32) -> (i32, i32, i32) {
    let start = if SW { (pos + q0 - window + 1).max(0) } else { 0 };
    let last = pos + q1 - 1;
    (start, last, (last - start + TILE_POS) >> 6)
}

#[inline(always)]
unsafe fn split_range<const SPLIT: bool>(tiles: i32, sp: i32, n_splits: i32) -> (i32, i32) {
    if SPLIT {
        unsafe { (div_pos(sp * tiles, n_splits), div_pos((sp + 1) * tiles, n_splits)) }
    } else {
        (0, tiles)
    }
}

#[inline(always)]
fn lane(row: i32, local: i32, rows: i32, q0: i32, pos: i32, n_head: i32, tid: i32) -> Lane {
    let l = tid & 31;
    let active = local < rows;
    Lane {
        tid,
        g: (l >> 2) as usize,
        t4: (l & 3) as usize,
        head: (row + local) as usize * n_head as usize
            + thread::blockIdx_y() as usize * 16
            + (l >> 2) as usize,
        q_pos: pos + if active { local } else { q0 },
        active,
    }
}

#[inline(always)]
unsafe fn prefill<const NV: bool, const SW: bool, const SPLIT: bool>(
    q: *const f32,
    gate: *const f32,
    k: *const u8,
    v: *const u8,
    out: *mut f32,
    partial: *mut f32,
    q_len: i32,
    n_head: i32,
    n_head_kv: i32,
    attn_scale: f32,
    pos: i32,
    window: i32,
    cap: i32,
    n_splits: i32,
    split_idx: i32,
) {
    unsafe {
        let t = tid();
        let q0 = thread::blockIdx_x() as i32 * WARPS;
        let (start, last, tiles) = kv_range::<SW>(pos, q0, (q0 + WARPS).min(q_len), window);
        let sp = if split_idx >= 0 { split_idx } else { thread::blockIdx_z() as i32 };
        let (ts, te) = split_range::<SPLIT>(tiles, sp, n_splits);
        let ln = lane(0, q0 + (t >> 5), q_len, q0, pos, n_head, t);
        let kv = Kv { k, v, kh: thread::blockIdx_y() as i32, n_head_kv, last, cap };
        let acc = sweep::<NV, SW, false>(q, &kv, start + ts * TILE_POS, te - ts, &ln, attn_scale, window);
        if ln.active {
            if SPLIT {
                store_split(partial, &ln, n_splits, sp, &acc, [acc.m[0] > UNSET, acc.m[1] > UNSET]);
            } else {
                store_gated::<false>(gate, out, &ln, &acc);
            }
        }
    }
}

#[inline(always)]
unsafe fn verify<const NV: bool, const SW: bool, const SPLIT: bool>(
    q: *const f32,
    gate: *const f32,
    slot_ids: *const i32,
    positions: *const i32,
    slot_k_ptrs: *const u64,
    slot_v_ptrs: *const u64,
    out: *mut f32,
    partial: *mut f32,
    run_len: i32,
    q_blocks_per_run: i32,
    n_head: i32,
    n_head_kv: i32,
    attn_scale: f32,
    window: i32,
    cap: i32,
    n_splits: i32,
) {
    unsafe {
        let t = tid();
        let bx = thread::blockIdx_x() as i32;
        let row = div_pos(bx, q_blocks_per_run) * run_len;
        let q0 = rem_pos(bx, q_blocks_per_run) * WARPS;
        let sp = if SPLIT { thread::blockIdx_z() as i32 } else { 0 };
        // Settled before the graph launches, so these may be read ahead of pdl_wait.
        let slot = load_settled(slot_ids.add(row as usize));
        let pos = load_settled(positions.add(row as usize));
        let ln = lane(row, q0 + (t >> 5), run_len, q0, pos, n_head, t);
        if slot < 0 || pos < 0 {
            if ln.active {
                if SPLIT {
                    store_ml(partial, &ln, n_splits, sp, [MASKED; 2], [0.0; 2]);
                } else {
                    rep!(2, r, {
                        let p = out.add((ln.head + 8 * r) * 128 + 2 * ln.t4);
                        rep!(16, nt, put2(p.add(nt * 8), 0.0, 0.0));
                    });
                }
            }
            pdl_launch_dependents();
            return;
        }
        let (start, last, tiles) = kv_range::<SW>(pos, q0, (q0 + WARPS).min(run_len), window);
        let (ts, te) = split_range::<SPLIT>(tiles, sp, n_splits);
        if SPLIT && te <= ts {
            if ln.active {
                store_ml(partial, &ln, n_splits, sp, [MASKED; 2], [0.0; 2]);
            }
            pdl_launch_dependents();
            return;
        }
        pdl_wait();
        let kv = Kv {
            k: ld(slot_k_ptrs.add(slot as usize)) as *const u8,
            v: ld(slot_v_ptrs.add(slot as usize)) as *const u8,
            kh: thread::blockIdx_y() as i32,
            n_head_kv,
            last,
            cap,
        };
        let acc = sweep::<NV, SW, true>(q, &kv, start + ts * TILE_POS, te - ts, &ln, attn_scale, window);
        if ln.active {
            if SPLIT {
                store_split(partial, &ln, n_splits, sp, &acc, [acc.l[0] > 0.0, acc.l[1] > 0.0]);
            } else {
                store_gated::<true>(gate, out, &ln, &acc);
            }
        }
        pdl_launch_dependents();
    }
}

#[cuda_module]
pub mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(128)]
    pub unsafe fn rk_fa2_merge_gate(
        partial: *const f32,
        gate: *const f32,
        out: *mut f32,
        n_head: i32,
        n_splits: i32,
    ) {
        pdl_wait();
        unsafe {
            let head = thread::blockIdx_x() as usize * n_head as usize + thread::blockIdx_y() as usize;
            let d = tid() as usize;
            let p = partial.add(head * n_splits as usize * PARTIAL_FLOATS);
            let mut mx = MASKED;
            let mut s = 0;
            while s < n_splits as usize {
                let b = p.add(s * PARTIAL_FLOATS);
                if *b.add(129) > 0.0 {
                    let m = *b.add(128);
                    if m > mx {
                        mx = m;
                    }
                }
                s += 1;
            }
            let mut acc = 0.0f32;
            let mut total = 0.0f32;
            let mut s = 0;
            while s < n_splits as usize {
                let b = p.add(s * PARTIAL_FLOATS);
                let l = *b.add(129);
                if l > 0.0 {
                    let c = fast_exp(*b.add(128) - mx);
                    total = c.mul_add(l, total);
                    acc = c.mul_add(*b.add(d), acc);
                }
                s += 1;
            }
            let res = if total > 0.0 { acc / total } else { 0.0 };
            let idx = head * 128 + d;
            *out.add(idx) = res * sigmoid_strict(*gate.add(idx));
        }
        pdl_launch_dependents();
    }

    // Name suffix: NVFP4, sliding window, split.
    macro_rules! variants {
        ($($prefill:ident $verify:ident $nv:literal $sw:literal $split:literal;)+) => {$(
            #[kernel]
            #[launch_bounds(256, 1)]
            pub unsafe fn $prefill(
                q: *const f32, gate: *const f32, kptr: *const u8, vptr: *const u8, out: *mut f32,
                partial: *mut f32, q_len: i32, n_head: i32, n_head_kv: i32, attn_scale: f32,
                pos_start: i32, sliding_window: i32, kv_cap: i32, n_splits: i32, split_idx: i32,
            ) {
                // The C++ kernel is launched without PDL. The Rust launcher always allows an early
                // start, so this one has to wait for its producer.
                pdl_wait();
                unsafe {
                    prefill::<$nv, $sw, $split>(
                        q, gate, kptr, vptr, out, partial, q_len, n_head, n_head_kv, attn_scale,
                        pos_start, sliding_window, kv_cap, n_splits, split_idx,
                    )
                }
            }

            #[kernel]
            #[launch_bounds(256, 1)]
            pub unsafe fn $verify(
                q_base: *const f32, gate_base: *const f32, slot_ids: *const i32,
                positions: *const i32, slot_k_ptrs: *const u64, slot_v_ptrs: *const u64,
                out_base: *mut f32, partial: *mut f32, run_len: i32, q_blocks_per_run: i32,
                n_head: i32, n_head_kv: i32, attn_scale: f32, sliding_window: i32, kv_cap: i32,
                n_splits: i32,
            ) {
                unsafe {
                    verify::<$nv, $sw, $split>(
                        q_base, gate_base, slot_ids, positions, slot_k_ptrs, slot_v_ptrs, out_base,
                        partial, run_len, q_blocks_per_run, n_head, n_head_kv, attn_scale,
                        sliding_window, kv_cap, n_splits,
                    )
                }
            }
        )+};
    }
    variants! {
        rk_fa2_prefill_000 rk_fa2_verify_000 false false false;
        rk_fa2_prefill_001 rk_fa2_verify_001 false false true;
        rk_fa2_prefill_010 rk_fa2_verify_010 false true false;
        rk_fa2_prefill_011 rk_fa2_verify_011 false true true;
        rk_fa2_prefill_100 rk_fa2_verify_100 true false false;
        rk_fa2_prefill_101 rk_fa2_verify_101 true false true;
        rk_fa2_prefill_110 rk_fa2_verify_110 true true false;
        rk_fa2_prefill_111 rk_fa2_verify_111 true true true;
    }
}
