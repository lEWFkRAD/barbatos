//! Muse Glimmer 1.5 dense-decoder kernels: the Rust port of `cuda/src/glimmer_ops.cu`.
//!
//! Same grids, block shapes, shared-memory layouts and arithmetic order as the CUDA C++ file, so
//! results can be compared bit for bit. C++ templates become `#[inline(always)]` generic bodies
//! with one concrete `#[kernel]` entry per instantiation.
//!
//! Safety: these kernels take raw pointers because the launch contract (alignment, extents,
//! aliasing) is enforced by the C-ABI host wrappers, exactly as in the C++ version.

use crate::common::*;
use cuda_device::atomic::{AtomicOrdering, BlockAtomicI32};
use cuda_device::{DynamicSharedArray, SharedArray, kernel, launch_bounds, thread};
use cuda_host::cuda_module;

const NVFP4_BLOCK_BYTES: usize = 36;
const KV_SUB_ELEMS: usize = 16;
const KV_SUBS: i32 = 8;
const KV_HEAD_BYTES: usize = 72;
const HEAD_DIM: usize = 128;
const SPLIT_PARTIAL_FLOATS: usize = 136;
const CHUNK: i32 = 16;
/// One of the two staging buffers: 16 positions x 128 dims.
const CHUNK_FLOATS: usize = CHUNK as usize * HEAD_DIM;
const DEC_WARPS: usize = 8;
const HALF_WARPS: usize = 16;
const MERGE_WARPS: usize = 4;

/// Binary-compatible with `BarbatosTopKpParams` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SampleParams {
    inv_temp: f32,
    min_p: f32,
    top_p: f32,
    top_k: i32,
    seed: u64,
    per_row: u32,
    pad: u32,
}

// ================================================================================================
// NVFP4 / BF16 KV helpers
// ================================================================================================

/// Quantizes 16 shared-memory values into one UE4M3 scale byte and 8 packed E2M1 bytes.
#[inline(always)]
unsafe fn kv_quant_sub16(y: *const f32, out_scale: *mut u8, out_code8: *mut u8) {
    unsafe {
        let mut amax = 0.0f32;
        let mut i = 0;
        while i < KV_SUB_ELEMS {
            amax = fmax(amax, (*y.add(i)).abs());
            i += 1;
        }
        let mut sc = amax / 6.0;
        let sc_min = 1.0f32 / 512.0;
        if !(sc > sc_min) {
            sc = sc_min;
        }
        if sc > 448.0 {
            sc = 448.0;
        }
        let code = ue4m3_encode(sc);
        *out_scale = code;
        let inv = 1.0 / ue4m3_to_f32(code);
        let mut j = 0;
        while j < 8 {
            let lo = e2m1_encode(*y.add(j) * inv);
            let hi = e2m1_encode(*y.add(j + 8) * inv);
            *out_code8.add(j) = lo | (hi << 4);
            j += 1;
        }
    }
}

/// Dims `4*lane .. 4*lane+3` of one 72-byte NVFP4 KV head.
#[inline(always)]
unsafe fn kv_nvfp4_load4(head72: *const u8, lane: usize) -> F4 {
    unsafe {
        let sb = lane >> 2;
        let r4 = lane & 3;
        let sc = ue4m3_to_f32(ld(head72.add(sb)));
        let w = ld(head72.add(8 + 8 * sb + 4 * (r4 & 1)) as *const u32);
        let sh = if r4 >= 2 { 4 } else { 0 };
        let n0 = (w >> sh) & 0x0f;
        let n1 = (w >> (sh + 8)) & 0x0f;
        let n2 = (w >> (sh + 16)) & 0x0f;
        let n3 = (w >> (sh + 24)) & 0x0f;
        let a = e2m1x2(n0 | (n1 << 4));
        let b = e2m1x2(n2 | (n3 << 4));
        f4(a.0 * sc, a.1 * sc, b.0 * sc, b.1 * sc)
    }
}

#[inline(always)]
unsafe fn kv_bf16_load4(head: *const u16, lane: usize) -> F4 {
    unsafe { unpack_bf16x4(ld(head.add(4 * lane) as *const U2)) }
}

/// Stores one head held in shared memory into a KV cache entry.
#[inline(always)]
unsafe fn store_kv_head(vals: *const f32, entry: *mut u8, head_dim: i32, kv_nvfp4: i32, t: i32) {
    unsafe {
        let tu = t as usize;
        if kv_nvfp4 == 0 {
            if t < head_dim {
                *(entry as *mut u16).add(tu) = f32_to_bf16(*vals.add(tu));
            }
        } else if t < KV_SUBS {
            kv_quant_sub16(vals.add(KV_SUB_ELEMS * tu), entry.add(tu), entry.add(8 + 8 * tu));
        }
    }
}

// ================================================================================================
// GQA chunk helpers. lane = g*8 + sub: 4 KV positions in parallel, 8 lanes x 16 dims each.
// ================================================================================================

#[derive(Clone, Copy)]
struct Prefetch {
    bf: U4,
    codes: U2,
    sc: u32,
}

const PREFETCH_ZERO: Prefetch =
    Prefetch { bf: U4 { x: 0, y: 0, z: 0, w: 0 }, codes: U2 { x: 0, y: 0 }, sc: 0 };

#[derive(Clone, Copy)]
struct KvSrc {
    k: *const u8,
    v: *const u8,
    is_swa: i32,
    kv_cap: i32,
    n_head_kv: i32,
    kh: i32,
}

/// # Safety
/// `t >= 0`, and `kv_cap > 0` when `is_swa != 0`.
#[inline(always)]
unsafe fn ring_index(t: i32, is_swa: i32, kv_cap: i32) -> usize {
    if is_swa != 0 { unsafe { rem_pos(t, kv_cap) as usize } } else { t as usize }
}

#[inline(always)]
unsafe fn gqa_prefetch_chunk<const NVFP4: bool>(
    src: &KvSrc,
    base: i32,
    npos: i32,
    t: i32,
    pf: &mut Prefetch,
) {
    unsafe {
        if NVFP4 {
            if t < 256 {
                let side = t >> 7;
                let rem = t & 127;
                let p = rem >> 3;
                let sb = (rem & 7) as usize;
                let pc = if p < npos { p } else { npos - 1 };
                let idx = ring_index(base + pc, src.is_swa, src.kv_cap);
                let hp = (if side != 0 { src.v } else { src.k })
                    .add((idx * src.n_head_kv as usize + src.kh as usize) * KV_HEAD_BYTES);
                pf.codes = ld(hp.add(8 + 8 * sb) as *const U2);
                pf.sc = ld(hp.add(sb)) as u32;
            }
        } else {
            let side = t >> 8;
            let u = t & 255;
            let p = u >> 4;
            let u8i = (u & 15) as usize;
            let pc = if p < npos { p } else { npos - 1 };
            let idx = ring_index(base + pc, src.is_swa, src.kv_cap);
            let hp = ((if side != 0 { src.v } else { src.k }) as *const u16)
                .add((idx * src.n_head_kv as usize + src.kh as usize) * HEAD_DIM + u8i * 8);
            pf.bf = ld(hp as *const U4);
        }
    }
}

#[inline(always)]
unsafe fn gqa_store_chunk<const NVFP4: bool>(shk: *mut f32, shv: *mut f32, t: i32, pf: &Prefetch) {
    unsafe {
        if NVFP4 {
            if t < 256 {
                let side = t >> 7;
                let rem = t & 127;
                let p = (rem >> 3) as usize;
                let sb = (rem & 7) as usize;
                let dst = (if side != 0 { shv } else { shk }).add(p * HEAD_DIM + sb * 16);
                let sc = ue4m3_to_f32(pf.sc as u8);
                let words = [pf.codes.x, pf.codes.y];
                let mut q = 0usize;
                while q < 4 {
                    let w = if q < 2 { words[0] } else { words[1] };
                    let sh = ((q & 1) * 16) as u32;
                    let f0 = e2m1x2((w >> sh) & 0xff);
                    let f1 = e2m1x2((w >> (sh + 8)) & 0xff);
                    *(dst.add(4 * q) as *mut F4) = f4(f0.0 * sc, f0.1 * sc, f1.0 * sc, f1.1 * sc);
                    q += 1;
                }
            }
        } else {
            let side = t >> 8;
            let u = t & 255;
            let p = (u >> 4) as usize;
            let u8i = (u & 15) as usize;
            let dst = (if side != 0 { shv } else { shk }).add(p * HEAD_DIM + u8i * 8);
            let v = unpack_bf16x8(pf.bf);
            *(dst as *mut F4) = f4(v[0], v[1], v[2], v[3]);
            *(dst.add(4) as *mut F4) = f4(v[4], v[5], v[6], v[7]);
        }
    }
}

/// Online-softmax state of one quarter-warp lane.
#[derive(Clone, Copy)]
struct Soft {
    m: f32,
    l: f32,
    acc: [F4; 4],
}

const SOFT_ZERO: Soft = Soft { m: NEG_INF, l: 0.0, acc: [F4_ZERO; 4] };

#[inline(always)]
unsafe fn gqa_chunk_update(
    kb: *const f32,
    vb: *const f32,
    qv: &[F4; 4],
    npos: i32,
    g: i32,
    sub: i32,
    s: &mut Soft,
) {
    unsafe {
        let mut score = [0.0f32; 4];
        let mut it = 0usize;
        while it < 4 {
            let p = it as i32 * 4 + g;
            let valid = p < npos;
            let pc = if valid { p } else { npos - 1 };
            let off = pc * HEAD_DIM as i32 + sub * 4;
            let mut d = 0.0f32;
            let mut k = 0usize;
            while k < 4 {
                let kk = *(kb.offset((off + 32 * k as i32) as isize) as *const F4);
                d = qv[k].x.mul_add(kk.x, d);
                d = qv[k].y.mul_add(kk.y, d);
                d = qv[k].z.mul_add(kk.z, d);
                d = qv[k].w.mul_add(kk.w, d);
                k += 1;
            }
            d = quarter_sum(d);
            score[it] = if valid { d } else { NEG_INF };
            it += 1;
        }
        let mc = fmax(fmax(score[0], score[1]), fmax(score[2], score[3]));
        let has = mc > NEG_INF;
        let mc_use = if has { mc } else { 0.0 };
        let m_new = if has { fmax(s.m, mc_use) } else { s.m };
        let alpha = if s.m > NEG_INF { (s.m - m_new).exp() } else { 0.0 };
        let beta = if has { (mc_use - m_new).exp() } else { 0.0 };
        s.l *= alpha;
        let mut k = 0usize;
        while k < 4 {
            s.acc[k].x *= alpha;
            s.acc[k].y *= alpha;
            s.acc[k].z *= alpha;
            s.acc[k].w *= alpha;
            k += 1;
        }
        let mut it = 0usize;
        while it < 4 {
            let p = it as i32 * 4 + g;
            let valid = p < npos;
            let pc = if valid { p } else { npos - 1 };
            let w = if valid { beta * (score[it] - mc_use).exp() } else { 0.0 };
            s.l += w;
            let off = pc * HEAD_DIM as i32 + sub * 4;
            let mut k = 0usize;
            while k < 4 {
                let vv = *(vb.offset((off + 32 * k as i32) as isize) as *const F4);
                s.acc[k].x = w.mul_add(vv.x, s.acc[k].x);
                s.acc[k].y = w.mul_add(vv.y, s.acc[k].y);
                s.acc[k].z = w.mul_add(vv.z, s.acc[k].z);
                s.acc[k].w = w.mul_add(vv.w, s.acc[k].w);
                k += 1;
            }
            it += 1;
        }
        s.m = m_new;
    }
}

#[inline(always)]
fn gqa_merge_step(s: &mut Soft, mask: u32) {
    let mp_raw = shfl_xor(s.m, mask);
    let lp = shfl_xor(s.l, mask);
    let m_self = if s.l > 0.0 { s.m } else { NEG_INF };
    let m_part = if lp > 0.0 { mp_raw } else { NEG_INF };
    let mn = fmax(m_self, m_part);
    let a = if m_self > NEG_INF { (m_self - mn).exp() } else { 0.0 };
    let b = if m_part > NEG_INF { (m_part - mn).exp() } else { 0.0 };
    // nvcc contracts `l * a + lp * b` to fma(l, a, lp * b).
    s.l = s.l.mul_add(a, lp * b);
    s.m = mn;
    let mut k = 0usize;
    while k < 4 {
        let px = shfl_xor(s.acc[k].x, mask);
        let py = shfl_xor(s.acc[k].y, mask);
        let pz = shfl_xor(s.acc[k].z, mask);
        let pw = shfl_xor(s.acc[k].w, mask);
        s.acc[k].x = s.acc[k].x.mul_add(a, px * b);
        s.acc[k].y = s.acc[k].y.mul_add(a, py * b);
        s.acc[k].z = s.acc[k].z.mul_add(a, pz * b);
        s.acc[k].w = s.acc[k].w.mul_add(a, pw * b);
        k += 1;
    }
}

/// Head dim owned by slot `c` of vector `k` under the NVFP4 split-half permutation.
#[inline(always)]
fn nvfp4_dim(sb0: i32, rbase: i32, k: usize, c: i32) -> usize {
    let r = rbase + c;
    (16 * sb0) as usize + 32 * k + (r >> 1) as usize + ((r & 1) << 3) as usize
}

#[inline(always)]
unsafe fn gqa_load_q<const NVFP4: bool>(
    qrow: *const f32,
    scale: f32,
    sub: i32,
    sb0: i32,
    rbase: i32,
) -> [F4; 4] {
    unsafe {
        let mut qv = [F4_ZERO; 4];
        let mut k = 0usize;
        while k < 4 {
            let raw = if NVFP4 {
                f4(
                    ld(qrow.add(nvfp4_dim(sb0, rbase, k, 0))),
                    ld(qrow.add(nvfp4_dim(sb0, rbase, k, 1))),
                    ld(qrow.add(nvfp4_dim(sb0, rbase, k, 2))),
                    ld(qrow.add(nvfp4_dim(sb0, rbase, k, 3))),
                )
            } else {
                ld(qrow.add(sub as usize * 4 + 32 * k) as *const F4)
            };
            qv[k] = f4(raw.x * scale, raw.y * scale, raw.z * scale, raw.w * scale);
            k += 1;
        }
        qv
    }
}

/// Where one lane of a GQA block reads its query and writes its output.
#[derive(Clone, Copy)]
struct LanePos {
    /// Flat `(row, q_head)` index.
    head: usize,
    sub: i32,
    sb0: i32,
    rbase: i32,
}

#[inline(always)]
fn lane_pos(t: i32, n_head: i32, gqa: i32) -> LanePos {
    let sub = t & 7;
    let h = thread::blockIdx_y() as i32 * gqa + (t >> 5);
    LanePos {
        head: thread::blockIdx_x() as usize * n_head as usize + h as usize,
        sub,
        sb0: (sub * 4) >> 4,
        rbase: (sub * 4) & 15,
    }
}

/// The double-buffered K/V sweep shared by the prefill and split-K kernels.
#[inline(always)]
unsafe fn gqa_sweep<const NVFP4: bool>(
    src: &KvSrc,
    lo: i32,
    hi: i32,
    qv: &[F4; 4],
    active: bool,
    shk: *mut f32,
    shv: *mut f32,
    t: i32,
) -> Soft {
    unsafe {
        let lane = t & 31;
        let g = lane >> 3;
        let sub = lane & 7;
        let mut s = SOFT_ZERO;
        let mut pf = PREFETCH_ZERO;
        let range = hi - lo;
        let nchunks = if range > 0 { (range + CHUNK - 1) / CHUNK } else { 0 };
        if range > 0 {
            gqa_prefetch_chunk::<NVFP4>(src, lo, CHUNK.min(range), t, &mut pf);
            gqa_store_chunk::<NVFP4>(shk, shv, t, &pf);
        }
        sync();
        let mut cur = 0usize;
        let mut c = 0;
        while c < nchunks {
            let base = lo + c * CHUNK;
            let npos = CHUNK.min(hi - base);
            let nxt = cur ^ 1;
            let more = c + 1 < nchunks;
            if more {
                let nbase = base + CHUNK;
                gqa_prefetch_chunk::<NVFP4>(src, nbase, CHUNK.min(hi - nbase), t, &mut pf);
            }
            if active {
                gqa_chunk_update(
                    shk.add(cur * CHUNK_FLOATS),
                    shv.add(cur * CHUNK_FLOATS),
                    qv,
                    npos,
                    g,
                    sub,
                    &mut s,
                );
            }
            if more {
                gqa_store_chunk::<NVFP4>(
                    shk.add(nxt * CHUNK_FLOATS),
                    shv.add(nxt * CHUNK_FLOATS),
                    t,
                    &pf,
                );
            }
            sync();
            cur = nxt;
            c += 1;
        }
        if active {
            gqa_merge_step(&mut s, 8);
            gqa_merge_step(&mut s, 16);
        }
        s
    }
}

#[inline(always)]
fn gated4(o: F4, inv_l: f32, gv: F4) -> F4 {
    f4(
        o.x * inv_l * sigmoid_strict(gv.x),
        o.y * inv_l * sigmoid_strict(gv.y),
        o.z * inv_l * sigmoid_strict(gv.z),
        o.w * inv_l * sigmoid_strict(gv.w),
    )
}

#[inline(always)]
fn f4_get(v: &F4, c: i32) -> f32 {
    match c {
        0 => v.x,
        1 => v.y,
        2 => v.z,
        _ => v.w,
    }
}

#[inline(always)]
unsafe fn gqa_prefill_body<const NVFP4: bool>(
    q: *const f32,
    gate: *const f32,
    slot_ids: *const i32,
    positions: *const i32,
    slot_k_ptrs: *const u64,
    slot_v_ptrs: *const u64,
    out: *mut f32,
    n_head: i32,
    n_head_kv: i32,
    attn_scale: f32,
    is_swa: i32,
    sliding_window: i32,
    kv_cap: i32,
    shk: *mut f32,
    shv: *mut f32,
) {
    unsafe {
        let row = thread::blockIdx_x() as usize;
        let kh = thread::blockIdx_y() as i32;
        let t = tid();
        let gqa = div_pos(n_head, n_head_kv);
        let active = (t >> 5) < gqa;
        let pos = ld(positions.add(row));
        let slot = ld(slot_ids.add(row)) as usize;
        let start = if is_swa != 0 { (pos - sliding_window + 1).max(0) } else { 0 };
        let src = KvSrc {
            k: ld(slot_k_ptrs.add(slot)) as *const u8,
            v: ld(slot_v_ptrs.add(slot)) as *const u8,
            is_swa,
            kv_cap,
            n_head_kv,
            kh,
        };
        let qv = if active {
            let p = lane_pos(t, n_head, gqa);
            gqa_load_q::<NVFP4>(q.add(p.head * HEAD_DIM), attn_scale, p.sub, p.sb0, p.rbase)
        } else {
            [F4_ZERO; 4]
        };
        let s = gqa_sweep::<NVFP4>(&src, start, pos + 1, &qv, active, shk, shv, t);
        if (t >> 5) < gqa && t & 24 == 0 {
            let LanePos { head, sub, sb0, rbase } = lane_pos(t, n_head, gqa);
            let head_off = head * HEAD_DIM;
            let inv_l = if s.l > 0.0 { 1.0 / s.l } else { 0.0 };
            pdl_launch_dependents();
            let mut k = 0usize;
            while k < 4 {
                if NVFP4 {
                    let mut c = 0;
                    while c < 4 {
                        let goff = head_off + nvfp4_dim(sb0, rbase, k, c);
                        *out.add(goff) =
                            f4_get(&s.acc[k], c) * inv_l * sigmoid_strict(ld(gate.add(goff)));
                        c += 1;
                    }
                } else {
                    let goff = head_off + sub as usize * 4 + 32 * k;
                    let gv = ld(gate.add(goff) as *const F4);
                    *(out.add(goff) as *mut F4) = gated4(s.acc[k], inv_l, gv);
                }
                k += 1;
            }
        }
    }
}

#[inline(always)]
unsafe fn gqa_split_body<const NVFP4: bool>(
    q: *const f32,
    slot_ids: *const i32,
    positions: *const i32,
    slot_k_ptrs: *const u64,
    slot_v_ptrs: *const u64,
    split_scratch: *mut f32,
    n_head: i32,
    n_head_kv: i32,
    attn_scale: f32,
    is_swa: i32,
    sliding_window: i32,
    kv_cap: i32,
    n_splits: i32,
    shk: *mut f32,
    shv: *mut f32,
) {
    unsafe {
        let row = thread::blockIdx_x() as usize;
        let kh = thread::blockIdx_y() as i32;
        let split = thread::blockIdx_z() as i32;
        let t = tid();
        let gqa = div_pos(n_head, n_head_kv);
        let active = (t >> 5) < gqa;
        let pos = ld(positions.add(row));
        let slot = ld(slot_ids.add(row)) as usize;
        let start = if is_swa != 0 { (pos - sliding_window + 1).max(0) } else { 0 };
        let len = (pos - start + 1).max(0);
        let chunk_len = div_pos(len + n_splits - 1, n_splits);
        let lo = start + split * chunk_len;
        let hi = (pos + 1).min(lo + chunk_len);
        let src = KvSrc {
            k: ld(slot_k_ptrs.add(slot)) as *const u8,
            v: ld(slot_v_ptrs.add(slot)) as *const u8,
            is_swa,
            kv_cap,
            n_head_kv,
            kh,
        };
        let qv = if active {
            let p = lane_pos(t, n_head, gqa);
            gqa_load_q::<NVFP4>(q.add(p.head * HEAD_DIM), attn_scale, p.sub, p.sb0, p.rbase)
        } else {
            [F4_ZERO; 4]
        };
        let s = gqa_sweep::<NVFP4>(&src, lo, hi, &qv, active, shk, shv, t);
        if (t >> 5) < gqa && t & 24 == 0 {
            let LanePos { head, sub, sb0, rbase } = lane_pos(t, n_head, gqa);
            let basep = split_scratch
                .add((head * n_splits as usize + split as usize) * SPLIT_PARTIAL_FLOATS);
            let mut k = 0usize;
            while k < 4 {
                if NVFP4 {
                    let mut c = 0;
                    while c < 4 {
                        *basep.add(nvfp4_dim(sb0, rbase, k, c)) = f4_get(&s.acc[k], c);
                        c += 1;
                    }
                } else {
                    *(basep.add(sub as usize * 4 + 32 * k) as *mut F4) = s.acc[k];
                }
                k += 1;
            }
            if t & 31 == 0 {
                *basep.add(128) = s.m;
                *basep.add(129) = s.l;
            }
        }
        pdl_launch_dependents();
    }
}

/// Merges per-warp online-softmax partials held in shared memory, then gates and stores.
#[inline(always)]
unsafe fn decode_merge_store<const N: usize>(
    sm_acc: *const f32,
    sm_m: *const f32,
    sm_l: *const f32,
    gate: *const f32,
    out: *mut f32,
    goff: usize,
    lane: usize,
) {
    unsafe {
        let mut mg = NEG_INF;
        let mut w = 0;
        while w < N {
            if *sm_l.add(w) > 0.0 {
                mg = fmax(mg, *sm_m.add(w));
            }
            w += 1;
        }
        let mut lg = 0.0f32;
        let mut o = F4_ZERO;
        let mut w = 0;
        while w < N {
            let lw = *sm_l.add(w);
            if lw > 0.0 {
                let coeff = (*sm_m.add(w) - mg).exp();
                lg = lw.mul_add(coeff, lg);
                let a = *(sm_acc.add(w * HEAD_DIM + lane * 4) as *const F4);
                o.x = coeff.mul_add(a.x, o.x);
                o.y = coeff.mul_add(a.y, o.y);
                o.z = coeff.mul_add(a.z, o.z);
                o.w = coeff.mul_add(a.w, o.w);
            }
            w += 1;
        }
        let inv_l = if lg > 0.0 { 1.0 / lg } else { 0.0 };
        let res = gated4(o, inv_l, ld(gate.add(goff) as *const F4));
        pdl_launch_dependents();
        *(out.add(goff) as *mut F4) = res;
    }
}

// ================================================================================================
// Norm bodies
// ================================================================================================

#[inline(always)]
unsafe fn post_ablate_body<const BF16: bool>(
    sublayer_out: *const u8,
    post_norm_w: *const f32,
    ablate_v: *const f32,
    ablate_s: *const f32,
    ablate_rank: i32,
    residual: *mut f32,
    dim: i32,
    post_eps: f32,
    sh: *mut f32,
    red: *mut f32,
) {
    unsafe {
        let row = thread::blockIdx_x() as usize;
        let t = tid();
        let n4 = dim >> 2;
        let sm = sh as *mut F4;
        let row_off = row * dim as usize;
        let mut ss = 0.0f32;
        let mut i = t;
        while i < n4 {
            let iu = i as usize;
            let v = if BF16 {
                unpack_bf16x4(ld(((sublayer_out as *const u16).add(row_off) as *const U2).add(iu)))
            } else {
                ld(((sublayer_out as *const f32).add(row_off) as *const F4).add(iu))
            };
            *sm.add(iu) = v;
            ss = sumsq4(v, ss);
            i += 256;
        }
        let mut r = 0;
        while r < ablate_rank {
            let v4 = ablate_v.add(r as usize * dim as usize) as *const F4;
            let mut d = 0.0f32;
            let mut i = t;
            while i < n4 {
                let a = *sm.add(i as usize);
                let b = ld(v4.add(i as usize));
                d = a.x.mul_add(b.x, a.y.mul_add(b.y, a.z.mul_add(b.z, a.w.mul_add(b.w, d))));
                i += 256;
            }
            let dot = block_sum::<8>(d, red, t);
            let s = ld(ablate_s.add(r as usize)) * dot;
            ss = 0.0;
            let mut i = t;
            while i < n4 {
                let a = *sm.add(i as usize);
                let b = ld(v4.add(i as usize));
                // nvcc contracts `a - s * b` to fma(-s, b, a).
                let y = f4(
                    (-s).mul_add(b.x, a.x),
                    (-s).mul_add(b.y, a.y),
                    (-s).mul_add(b.z, a.z),
                    (-s).mul_add(b.w, a.w),
                );
                *sm.add(i as usize) = y;
                ss = sumsq4(y, ss);
                i += 256;
            }
            r += 1;
        }
        let total = block_sum::<8>(ss, red, t);
        let inv = 1.0 / (total / dim as f32 + post_eps).sqrt();
        let res = residual.add(row_off) as *mut F4;
        let w4 = post_norm_w as *const F4;
        let mut i = t;
        while i < n4 {
            let a = *sm.add(i as usize);
            let wv = ld(w4.add(i as usize));
            let rv = *res.add(i as usize);
            *res.add(i as usize) = f4(
                (a.x * inv).mul_add(wv.x, rv.x),
                (a.y * inv).mul_add(wv.y, rv.y),
                (a.z * inv).mul_add(wv.z, rv.z),
                (a.w * inv).mul_add(wv.w, rv.w),
            );
            i += 256;
        }
        pdl_launch_dependents();
    }
}

/// NEOX half-split rotation of `(v0, v1)` for dim `t`.
#[inline(always)]
fn rope(v0: f32, v1: f32, pos: i32, t: i32, head_dim: i32, theta: f32) -> (f32, f32) {
    let ang = pos as f32 * theta.powf(-2.0 * t as f32 / head_dim as f32);
    let c = ang.cos();
    let s = ang.sin();
    // nvcc contraction: v0*c - v1*s -> fma(v0, c, -(v1*s)); v1*c + v0*s -> fma(v1, c, v0*s).
    (v0.mul_add(c, -(v1 * s)), v1.mul_add(c, v0 * s))
}

#[derive(Clone, Copy)]
struct QkArgs {
    slot_ids: *const i32,
    slot_k_ptrs: *const u64,
    slot_v_ptrs: *const u64,
    n_head_kv: i32,
    head_dim: i32,
    rms_eps: f32,
    rope_theta: f32,
    is_swa: i32,
    kv_cap: i32,
    kv_nvfp4: i32,
}

/// Q head: weightless RMSNorm, scale, RoPE. Writes `head_dim` floats at `y`.
#[inline(always)]
unsafe fn qk_q_head(
    x: f32,
    y: *mut f32,
    a: &QkArgs,
    qk_scale: f32,
    pos: i32,
    t: i32,
    sh: *mut f32,
    red: *mut f32,
) {
    unsafe {
        let tu = t as usize;
        let half = a.head_dim >> 1;
        let ss = block_sum::<4>(mul_rn(x, x), red, t);
        let inv = 1.0 / (ss / a.head_dim as f32 + a.rms_eps).sqrt();
        let val = if t < a.head_dim { x * inv * qk_scale } else { 0.0 };
        if a.rope_theta > 0.0 {
            *sh.add(tu) = val;
            sync();
            if t < half {
                let hu = half as usize;
                let (r0, r1) =
                    rope(*sh.add(tu), *sh.add(tu + hu), pos, t, a.head_dim, a.rope_theta);
                *y.add(tu) = r0;
                *y.add(tu + hu) = r1;
            }
        } else if t < a.head_dim {
            *y.add(tu) = val;
        }
    }
}

/// K head norm + RoPE, left in `sh`.
#[inline(always)]
unsafe fn qk_k_head(xk: f32, a: &QkArgs, pos: i32, t: i32, sh: *mut f32, red: *mut f32) {
    unsafe {
        let tu = t as usize;
        let half = a.head_dim >> 1;
        let ss = block_sum::<4>(mul_rn(xk, xk), red, t);
        let inv = 1.0 / (ss / a.head_dim as f32 + a.rms_eps).sqrt();
        *sh.add(tu) = if t < a.head_dim { xk * inv } else { 0.0 };
        sync();
        if a.rope_theta > 0.0 {
            if t < half {
                let hu = half as usize;
                let (r0, r1) =
                    rope(*sh.add(tu), *sh.add(tu + hu), pos, t, a.head_dim, a.rope_theta);
                *sh.add(tu) = r0;
                *sh.add(tu + hu) = r1;
            }
            sync();
        }
    }
}

/// `(k_entry, v_entry)` cache addresses for this row and KV head.
#[inline(always)]
unsafe fn kv_entries(a: &QkArgs, row: usize, pos: i32, kh: i32) -> (*mut u8, *mut u8) {
    unsafe {
        let slot = *a.slot_ids.add(row) as usize;
        let idx = ring_index(pos, a.is_swa, a.kv_cap);
        let bytes = if a.kv_nvfp4 != 0 { KV_HEAD_BYTES } else { a.head_dim as usize * 2 };
        let off = (idx * a.n_head_kv as usize + kh as usize) * bytes;
        (
            (ld(a.slot_k_ptrs.add(slot)) as *mut u8).add(off),
            (ld(a.slot_v_ptrs.add(slot)) as *mut u8).add(off),
        )
    }
}

#[inline(always)]
unsafe fn qkvg_load<const BF16: bool>(row_base: *const u8, idx: usize) -> f32 {
    unsafe {
        if BF16 {
            bf16_bits(ld((row_base as *const u16).add(idx)) as u32)
        } else {
            ld((row_base as *const f32).add(idx))
        }
    }
}

#[inline(always)]
unsafe fn split_qkvg_body<const BF16: bool>(
    qkvg: *const u8,
    q_out: *mut f32,
    gate_out: *mut f32,
    positions: *const i32,
    n_head: i32,
    qk_scale: f32,
    a: &QkArgs,
    sh: *mut f32,
    red: *mut f32,
) {
    unsafe {
        let row = thread::blockIdx_x() as usize;
        let hi = thread::blockIdx_y() as i32;
        let t = tid();
        let tu = t as usize;
        let pos = ld(positions.add(row));
        let hd = a.head_dim as usize;
        let q_dim = n_head as usize * hd;
        let kv_dim = a.n_head_kv as usize * hd;
        let elem = if BF16 { 2 } else { 4 };
        let row_base = qkvg.add(row * (2 * q_dim + 2 * kv_dim) * elem);
        if hi < n_head {
            let qoff = hi as usize * hd;
            let x = if t < a.head_dim { qkvg_load::<BF16>(row_base, qoff + tu) } else { 0.0 };
            let head = (row * n_head as usize + hi as usize) * hd;
            qk_q_head(x, q_out.add(head), a, qk_scale, pos, t, sh, red);
            if t < a.head_dim {
                *gate_out.add(head + tu) =
                    qkvg_load::<BF16>(row_base, q_dim + 2 * kv_dim + qoff + tu);
            }
            pdl_launch_dependents();
            return;
        }
        let kh = hi - n_head;
        let koff = q_dim + kh as usize * hd;
        let voff = q_dim + kv_dim + kh as usize * hd;
        let xk = if t < a.head_dim { qkvg_load::<BF16>(row_base, koff + tu) } else { 0.0 };
        qk_k_head(xk, a, pos, t, sh, red);
        let (ke, ve) = kv_entries(a, row, pos, kh);
        store_kv_head(sh, ke, a.head_dim, a.kv_nvfp4, t);
        sync();
        if t < a.head_dim {
            *sh.add(tu) = qkvg_load::<BF16>(row_base, voff + tu);
        }
        sync();
        store_kv_head(sh, ve, a.head_dim, a.kv_nvfp4, t);
        pdl_launch_dependents();
    }
}

// ================================================================================================
// Logit bodies
// ================================================================================================

#[inline(always)]
fn softcap<const CAPPED: bool>(x: f32, mult: f32, cap: f32) -> f32 {
    if CAPPED { cap * ((x * mult) / cap).tanh() } else { x * mult }
}

#[inline(always)]
unsafe fn softcap_vec4_body<const CAPPED: bool>(
    v: *mut f32,
    n4: i64,
    n_tail: i32,
    mult: f32,
    cap: f32,
) {
    unsafe {
        let stride = thread::gridDim_x() as i64 * 256;
        let p4 = v as *mut F4;
        let mut i = thread::blockIdx_x() as i64 * 256 + thread::threadIdx_x() as i64;
        while i < n4 {
            let x = *p4.add(i as usize);
            *p4.add(i as usize) = f4(
                softcap::<CAPPED>(x.x, mult, cap),
                softcap::<CAPPED>(x.y, mult, cap),
                softcap::<CAPPED>(x.z, mult, cap),
                softcap::<CAPPED>(x.w, mult, cap),
            );
            i += stride;
        }
        if n_tail > 0 && thread::blockIdx_x() == 0 && thread::threadIdx_x() < n_tail as u32 {
            let p = v.add(n4 as usize * 4 + thread::threadIdx_x() as usize);
            *p = softcap::<CAPPED>(*p, mult, cap);
        }
        pdl_launch_dependents();
    }
}

#[inline(always)]
unsafe fn softcap_scalar_body<const CAPPED: bool>(v: *mut f32, n: i64, mult: f32, cap: f32) {
    unsafe {
        let stride = thread::gridDim_x() as i64 * 256;
        let mut i = thread::blockIdx_x() as i64 * 256 + thread::threadIdx_x() as i64;
        while i < n {
            let p = v.add(i as usize);
            *p = softcap::<CAPPED>(*p, mult, cap);
            i += stride;
        }
        pdl_launch_dependents();
    }
}

#[inline(always)]
fn better(v: f32, i: i32, bv: f32, bi: i32) -> bool {
    v > bv || (v == bv && i < bi)
}

#[inline(always)]
fn warp_argmax(mut best: f32, mut best_i: i32) -> (f32, i32) {
    let mut m = 16u32;
    while m > 0 {
        let ov = shfl_xor(best, m);
        let oi = shfl_xor_i32(best_i, m);
        if better(ov, oi, best, best_i) {
            best = ov;
            best_i = oi;
        }
        m >>= 1;
    }
    (best, best_i)
}

/// Reduces per-warp winners staged in shared memory (smallest index wins ties).
#[inline(always)]
unsafe fn block_argmax_root(sm_v: *const f32, sm_i: *const i32) -> (f32, i32) {
    unsafe {
        let mut bv = *sm_v;
        let mut bi = *sm_i;
        let mut w = 1;
        while w < 8 {
            let v = *sm_v.add(w);
            let i = *sm_i.add(w);
            if better(v, i, bv, bi) {
                bv = v;
                bi = i;
            }
            w += 1;
        }
        (bv, bi)
    }
}

#[inline(always)]
fn softcap_elem(x: f32, mult: f32, cap: f32) -> f32 {
    if cap > 0.0 { cap * ((x * mult) / cap).tanh() } else { x * mult }
}

/// Streams one row through `f(index, softcapped_value)` in index order. Read-only.
///
/// The `cap` test is hoisted by hand. nvcc unswitches the loop on it; cuda-oxide does not, and
/// testing it per logit cost 7 to 17% of sampling time.
#[inline(always)]
unsafe fn sampler_pass<const BF16: bool, F: FnMut(i32, f32)>(
    row: *const u8,
    vocab: i32,
    mult: f32,
    cap: f32,
    t: i32,
    mut f: F,
) {
    unsafe {
        if cap > 0.0 {
            sampler_scan::<BF16, true, F>(row, vocab, mult, cap, t, &mut f);
        } else {
            sampler_scan::<BF16, false, F>(row, vocab, mult, cap, t, &mut f);
        }
    }
}

#[inline(always)]
unsafe fn sampler_scan<const BF16: bool, const CAPPED: bool, F: FnMut(i32, f32)>(
    row: *const u8,
    vocab: i32,
    mult: f32,
    cap: f32,
    t: i32,
    f: &mut F,
) {
    unsafe {
        let aligned = is_aligned16(row);
        if BF16 {
            let r16 = row as *const u16;
            if aligned {
                let n8 = vocab >> 3;
                let mut i = t;
                while i < n8 {
                    let v = unpack_bf16x8(ld((row as *const U4).add(i as usize)));
                    let base = i << 3;
                    f(base, softcap::<CAPPED>(v[0], mult, cap));
                    f(base + 1, softcap::<CAPPED>(v[1], mult, cap));
                    f(base + 2, softcap::<CAPPED>(v[2], mult, cap));
                    f(base + 3, softcap::<CAPPED>(v[3], mult, cap));
                    f(base + 4, softcap::<CAPPED>(v[4], mult, cap));
                    f(base + 5, softcap::<CAPPED>(v[5], mult, cap));
                    f(base + 6, softcap::<CAPPED>(v[6], mult, cap));
                    f(base + 7, softcap::<CAPPED>(v[7], mult, cap));
                    i += 256;
                }
                if t < vocab & 7 {
                    let idx = (n8 << 3) + t;
                    f(idx, softcap::<CAPPED>(bf16_bits(ld(r16.add(idx as usize)) as u32), mult, cap));
                }
            } else {
                let mut i = t;
                while i < vocab {
                    f(i, softcap::<CAPPED>(bf16_bits(ld(r16.add(i as usize)) as u32), mult, cap));
                    i += 256;
                }
            }
        } else {
            let r32 = row as *const f32;
            if aligned {
                let n4 = vocab >> 2;
                let mut i = t;
                while i < n4 {
                    let v = ld((row as *const F4).add(i as usize));
                    let base = i << 2;
                    f(base, softcap::<CAPPED>(v.x, mult, cap));
                    f(base + 1, softcap::<CAPPED>(v.y, mult, cap));
                    f(base + 2, softcap::<CAPPED>(v.z, mult, cap));
                    f(base + 3, softcap::<CAPPED>(v.w, mult, cap));
                    i += 256;
                }
                if t < vocab & 3 {
                    let idx = (n4 << 2) + t;
                    f(idx, softcap::<CAPPED>(ld(r32.add(idx as usize)), mult, cap));
                }
            } else {
                let mut i = t;
                while i < vocab {
                    f(i, softcap::<CAPPED>(ld(r32.add(i as usize)), mult, cap));
                    i += 256;
                }
            }
        }
    }
}

#[inline(always)]
fn splitmix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline(always)]
fn gumbel_from_u64(z: u64) -> f32 {
    let lz = (z.leading_zeros() as i32).min(41);
    let m = ((z >> (41 - lz)) & 0x7f_ffff) as u32;
    // ldexpf(m + 0.5, -(23 + lz)): the result is always normal, so a power-of-two
    // multiply is exact.
    let v = (m as f32 + 0.5) * f32::from_bits(((127 - (23 + lz)) as u32) << 23);
    let e = if v < 0.5 { -(-v).ln_1p() } else { -(1.0 - v).ln() };
    -e.ln()
}

/// Block-shared scratch for the sampler.
#[derive(Clone, Copy)]
struct SamplerSmem {
    v: *mut f32,
    i: *mut i32,
    cv: *mut f32,
    ci: *mut i32,
    hist: *mut i32,
    /// `[0]` = candidate count (i32), `[1]` = refined threshold (f32 bits).
    ctl: *mut i32,
    topk_v: *mut f32,
    topk_i: *mut i32,
}

#[inline(always)]
unsafe fn shared_fetch_add(p: *mut i32, v: i32) -> i32 {
    unsafe { (*(p as *const BlockAtomicI32)).fetch_add(v, AtomicOrdering::Relaxed) }
}

#[inline(always)]
unsafe fn sample_body<const BF16: bool>(
    logits: *const u8,
    out_ids: *mut i32,
    rows: i32,
    n_vocab: i32,
    mult: f32,
    cap: f32,
    params: *const SampleParams,
    sm: &SamplerSmem,
) {
    unsafe {
        let r = thread::blockIdx_x() as i32;
        let t = tid();
        if r >= rows {
            pdl_launch_dependents();
            return;
        }
        let ru = r as usize;
        let row = logits.add(ru * n_vocab as usize * if BF16 { 2 } else { 4 });
        let has_params = !params.is_null();
        let pr = if has_params && (*params).per_row != 0 { params.add(ru) } else { params };
        let inv_temp = if has_params { (*pr).inv_temp } else { 0.0 };
        let top_k = if has_params { (*pr).top_k } else { 0 };
        let greedy = !has_params || inv_temp <= 0.0 || top_k == 1;

        let mut best = NEG_INF;
        let mut best_i = 0i32;
        sampler_pass::<BF16, _>(row, n_vocab, mult, cap, t, |idx, s| {
            if s > best {
                best = s;
                best_i = idx;
            }
        });
        let (best, best_i) = warp_argmax(best, best_i);
        if t & 31 == 0 {
            *sm.v.add((t >> 5) as usize) = best;
            *sm.i.add((t >> 5) as usize) = best_i;
        }
        sync();
        if t == 0 {
            let (fv, fi) = block_argmax_root(sm.v, sm.i);
            *sm.v = fv;
            *sm.i = fi;
        }
        sync();
        let row_max = *sm.v;
        let argmax_id = *sm.i;
        // Second barrier-separated phase reuses sm.v / sm.i, so every thread must have read them.
        if greedy {
            if t == 0 {
                *out_ids.add(ru) = argmax_id;
            }
            pdl_launch_dependents();
            return;
        }

        let min_p = (*pr).min_p;
        let top_p = (*pr).top_p;
        let min_p_thresh = if min_p >= 1.0 {
            row_max
        } else if min_p > 0.0 {
            row_max + fast_ln(min_p) / inv_temp
        } else {
            NEG_INF
        };
        let base_seed = (*pr).seed ^ ((r + 1) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let nucleus = top_p > 0.0 && top_p < 1.0;
        let eff_k = if top_k > 0 {
            top_k.min(64)
        } else if nucleus {
            64
        } else {
            0
        };

        if eff_k == 0 {
            let mut bv = NEG_INF;
            let mut bi = argmax_id;
            sampler_pass::<BF16, _>(row, n_vocab, mult, cap, t, |idx, sc| {
                if sc >= min_p_thresh {
                    let z = splitmix(
                        base_seed.wrapping_add(
                            (idx as i64 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9),
                        ),
                    );
                    let v = (sc - row_max).mul_add(inv_temp, gumbel_from_u64(z));
                    if v > bv {
                        bv = v;
                        bi = idx;
                    }
                }
            });
            let (bv, bi) = warp_argmax(bv, bi);
            sync();
            if t & 31 == 0 {
                *sm.v.add((t >> 5) as usize) = bv;
                *sm.i.add((t >> 5) as usize) = bi;
            }
            sync();
            if t == 0 {
                *out_ids.add(ru) = block_argmax_root(sm.v, sm.i).1;
            }
            pdl_launch_dependents();
            return;
        }

        let cnt = sm.ctl;
        let thresh2 = sm.ctl.add(1) as *mut f32;
        if t == 0 {
            *sm.cv = row_max;
            *sm.ci = argmax_id;
            *cnt = 1;
        }
        if t < 64 {
            *sm.hist.add(t as usize) = if t == 0 { 1 } else { 0 };
        }
        sync();
        let window = fmax(min_p_thresh, row_max - 8.0 / inv_temp);
        sampler_pass::<BF16, _>(row, n_vocab, mult, cap, t, |idx, sc| {
            if idx != argmax_id && sc >= window {
                let slot = shared_fetch_add(cnt, 1);
                if slot < 512 {
                    *sm.cv.add(slot as usize) = sc;
                    *sm.ci.add(slot as usize) = idx;
                }
                let diff = fmax(0.0, (row_max - sc) * inv_temp);
                let bin = 63.min((diff * 8.0) as i32);
                shared_fetch_add(sm.hist.add(bin as usize), 1);
            }
        });
        sync();

        let mut n_cand = *cnt;
        // The C++ kernel writes `cnt` right after this read; keep the read ahead of it.
        sync();
        if n_cand > 512 {
            if t == 0 {
                let mut acc = 0;
                let mut cut = 63;
                let mut b = 0;
                while b < 64 {
                    acc += *sm.hist.add(b as usize);
                    if acc >= eff_k {
                        cut = b;
                        break;
                    }
                    b += 1;
                }
                *thresh2 = fmax(min_p_thresh, row_max - ((cut + 1) as f32 * 0.125) / inv_temp);
                *sm.cv = row_max;
                *sm.ci = argmax_id;
                *cnt = 1;
            }
            sync();
            let th2 = *thresh2;
            sampler_pass::<BF16, _>(row, n_vocab, mult, cap, t, |idx, sc| {
                if idx != argmax_id && sc >= th2 {
                    let slot = shared_fetch_add(cnt, 1);
                    if slot < 512 {
                        *sm.cv.add(slot as usize) = sc;
                        *sm.ci.add(slot as usize) = idx;
                    }
                }
            });
            sync();
            n_cand = (*cnt).min(512);
        }
        if n_cand <= 0 {
            if t == 0 {
                *out_ids.add(ru) = argmax_id;
            }
            pdl_launch_dependents();
            return;
        }

        let k_take = eff_k.min(n_cand);
        // True when candidate `a` beats `b` on a value tie (smaller vocab id; b < 0 is empty).
        let tie = |a: i32, b: i32| b < 0 || *sm.ci.add(a as usize) < *sm.ci.add(b as usize);
        let mut step = 0;
        while step < k_take {
            let mut lv = NEG_INF;
            let mut li = -1i32;
            let mut idx = t;
            while idx < n_cand {
                let v = *sm.cv.add(idx as usize);
                if v > lv || (v == lv && tie(idx, li)) {
                    lv = v;
                    li = idx;
                }
                idx += 256;
            }
            let mut m = 16u32;
            while m > 0 {
                let ov = shfl_xor(lv, m);
                let oi = shfl_xor_i32(li, m);
                if ov > lv || (ov == lv && oi >= 0 && tie(oi, li)) {
                    lv = ov;
                    li = oi;
                }
                m >>= 1;
            }
            if t & 31 == 0 {
                *sm.v.add((t >> 5) as usize) = lv;
                *sm.i.add((t >> 5) as usize) = li;
            }
            sync();
            if t == 0 {
                let mut fv = *sm.v;
                let mut fi = *sm.i;
                let mut w = 1;
                while w < 8 {
                    let wv = *sm.v.add(w);
                    let wi = *sm.i.add(w);
                    if wv > fv || (wv == fv && wi >= 0 && tie(wi, fi)) {
                        fv = wv;
                        fi = wi;
                    }
                    w += 1;
                }
                let su = step as usize;
                if fi >= 0 {
                    *sm.topk_v.add(su) = fv;
                    *sm.topk_i.add(su) = *sm.ci.add(fi as usize);
                    *sm.cv.add(fi as usize) = NEG_INF;
                } else {
                    *sm.topk_v.add(su) = NEG_INF;
                    *sm.topk_i.add(su) = argmax_id;
                }
            }
            sync();
            step += 1;
        }

        if t == 0 {
            // The candidate values are spent, so their buffer holds the probabilities.
            let probs = sm.cv;
            let mut p_sum = 0.0f32;
            let mut j = 0;
            while j < k_take as usize {
                let v = *sm.topk_v.add(j);
                let pj = if v > -1e30 { fast_exp((v - row_max) * inv_temp) } else { 0.0 };
                *probs.add(j) = pj;
                p_sum += pj;
                j += 1;
            }
            if p_sum <= 0.0 {
                *out_ids.add(ru) = argmax_id;
                pdl_launch_dependents();
                return;
            }
            let inv_sum = 1.0 / p_sum;
            let mut n_keep = k_take;
            if nucleus {
                let mut cum = 0.0f32;
                n_keep = 1;
                let mut j = 0;
                while j < k_take {
                    cum = (*probs.add(j as usize)).mul_add(inv_sum, cum);
                    n_keep = j + 1;
                    if cum >= top_p {
                        break;
                    }
                    j += 1;
                }
            }
            let mut keep_sum = 0.0f32;
            let mut j = 0;
            while j < n_keep as usize {
                keep_sum += *probs.add(j);
                j += 1;
            }
            let z = splitmix(base_seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
            let u = ((z >> 41) as u32 as f32 + 0.5) * (1.0 / 8_388_608.0);
            let target = u * keep_sum;
            let mut acc = 0.0f32;
            let mut chosen = *sm.topk_i;
            let mut j = 0;
            while j < n_keep as usize {
                acc += *probs.add(j);
                if acc >= target {
                    chosen = *sm.topk_i.add(j);
                    break;
                }
                j += 1;
            }
            *out_ids.add(ru) = chosen;
        }
        pdl_launch_dependents();
    }
}

#[inline(always)]
unsafe fn penalties_body<const BF16: bool>(
    logits: *mut u8,
    counts: *const i32,
    token_ids: *const i32,
    penalties: *const f32,
    rows: i32,
    n_vocab: i32,
    max_per_row: i32,
    mult: f32,
    cap: f32,
) {
    unsafe {
        let r = thread::blockIdx_x() as i32;
        if r < rows {
            let cnt = ld(counts.add(r as usize)).min(max_per_row);
            let pbase = r as usize * max_per_row as usize;
            let row_off = r as usize * n_vocab as usize;
            let safe_mult = if mult != 0.0 { mult } else { 1.0 };
            let mut i = tid();
            while i < cnt {
                let id = ld(token_ids.add(pbase + i as usize));
                let pen = ld(penalties.add(pbase + i as usize));
                if (id as u32) < n_vocab as u32 && pen != 0.0 {
                    if BF16 {
                        let p = (logits as *mut u16).add(row_off + id as usize);
                        let sc = softcap_elem(bf16_bits(*p as u32), safe_mult, cap) - pen;
                        let new_raw = if cap > 0.0 {
                            let y = (sc / cap).max(-0.9999).min(0.9999);
                            (y.atanh() * cap) / safe_mult
                        } else {
                            sc / safe_mult
                        };
                        *p = f32_to_bf16(new_raw);
                    } else {
                        *(logits as *mut f32).add(row_off + id as usize) -= pen;
                    }
                }
                i += 256;
            }
        }
        pdl_launch_dependents();
    }
}

// ================================================================================================
// Kernel entry points
// ================================================================================================

/// Raw pointer to a block-shared array declared in the enclosing kernel.
macro_rules! shared {
    ($name:ident : [$t:ty; $n:expr]) => {{
        static mut $name: SharedArray<$t, { $n }, 16> = SharedArray::UNINIT;
        // SAFETY: threads derive disjoint raw pointers and synchronize with block barriers.
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut $name) }
    }};
}

#[cuda_module]
pub mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_glimmer_embed_rmsnorm(
        embd: *const u8,
        gscale: f32,
        token_ids: *const i32,
        out: *mut f32,
        n_embd: i32,
        eps: f32,
    ) {
        pdl_wait();
        let sh: *mut f32 = DynamicSharedArray::<f32>::get();
        let red = shared!(RED: [f32; 8]);
        unsafe {
            let row = thread::blockIdx_x() as usize;
            let t = tid();
            let nblocks = n_embd >> 6;
            let tok = ld(token_ids.add(row)) as usize;
            let base = embd.add(tok * nblocks as usize * NVFP4_BLOCK_BYTES);
            let sb = (t & 3) as usize;
            let mut ss = 0.0f32;
            let mut b = t >> 2;
            while b < nblocks {
                let blk = base.add(b as usize * NVFP4_BLOCK_BYTES);
                let sc = gscale * ue4m3_to_f32(ld(blk.add(sb)));
                let w0 = ld(blk.add(4 + 8 * sb) as *const u32);
                let w1 = ld(blk.add(8 + 8 * sb) as *const u32);
                let dst = sh.add(((b as usize) << 6) + (sb << 4));
                let mut vals = [0.0f32; 16];
                let mut j = 0usize;
                while j < 4 {
                    let f0 = e2m1x2((w0 >> (8 * j as u32)) & 0xff);
                    let f1 = e2m1x2((w1 >> (8 * j as u32)) & 0xff);
                    vals[j] = f0.0 * sc;
                    vals[j + 8] = f0.1 * sc;
                    vals[4 + j] = f1.0 * sc;
                    vals[12 + j] = f1.1 * sc;
                    j += 1;
                }
                let mut j = 0usize;
                while j < 4 {
                    let v = f4(vals[4 * j], vals[4 * j + 1], vals[4 * j + 2], vals[4 * j + 3]);
                    *(dst.add(4 * j) as *mut F4) = v;
                    ss = sumsq4(v, ss);
                    j += 1;
                }
                b += 64;
            }
            let total = block_sum::<8>(ss, red, t);
            let inv = 1.0 / (total / n_embd as f32 + eps).sqrt();
            let n4 = n_embd >> 2;
            let o4 = out.add(row * n_embd as usize) as *mut F4;
            let s4 = sh as *const F4;
            let mut i = t;
            while i < n4 {
                let v = *s4.add(i as usize);
                *o4.add(i as usize) = f4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
                i += 256;
            }
        }
        pdl_launch_dependents();
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_glimmer_rmsnorm(
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        dim: i32,
        eps: f32,
    ) {
        pdl_wait();
        let red = shared!(RED: [f32; 8]);
        unsafe {
            let off = thread::blockIdx_x() as usize * dim as usize;
            let t = tid();
            let n4 = dim >> 2;
            let x4 = x.add(off) as *const F4;
            let w4 = w as *const F4;
            let o4 = out.add(off) as *mut F4;
            let mut ss = 0.0f32;
            let mut i = t;
            while i < n4 {
                ss = sumsq4(ld(x4.add(i as usize)), ss);
                i += 256;
            }
            let total = block_sum::<8>(ss, red, t);
            let inv = 1.0 / (total / dim as f32 + eps).sqrt();
            let mut i = t;
            while i < n4 {
                let v = ld(x4.add(i as usize));
                let wv = ld(w4.add(i as usize));
                *o4.add(i as usize) = f4(
                    v.x * inv * wv.x,
                    v.y * inv * wv.y,
                    v.z * inv * wv.z,
                    v.w * inv * wv.w,
                );
                i += 256;
            }
        }
        pdl_launch_dependents();
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_glimmer_bf16_to_f32(in_bf16: *const u16, out_f32: *mut f32, n: i64) {
        pdl_wait();
        unsafe {
            let n8 = n >> 3;
            let stride = thread::gridDim_x() as i64 * 256;
            let mut i = thread::blockIdx_x() as i64 * 256 + thread::threadIdx_x() as i64;
            while i < n8 {
                let v = unpack_bf16x8(ld((in_bf16 as *const U4).add(i as usize)));
                let o = out_f32.add((i << 3) as usize) as *mut F4;
                *o = f4(v[0], v[1], v[2], v[3]);
                *o.add(1) = f4(v[4], v[5], v[6], v[7]);
                i += stride;
            }
            let tail = (n & 7) as u32;
            if thread::blockIdx_x() == 0 && thread::threadIdx_x() < tail {
                let idx = (n8 << 3) as usize + thread::threadIdx_x() as usize;
                *out_f32.add(idx) = bf16_bits(ld(in_bf16.add(idx)) as u32);
            }
        }
        pdl_launch_dependents();
    }

    macro_rules! post_ablate_kernel {
        ($name:ident, $bf16:literal) => {
            #[kernel]
            #[launch_bounds(256)]
            pub unsafe fn $name(
                sublayer_out: *const u8,
                post_norm_w: *const f32,
                ablate_v: *const f32,
                ablate_s: *const f32,
                ablate_rank: i32,
                residual: *mut f32,
                dim: i32,
                post_eps: f32,
            ) {
                pdl_wait();
                let sh: *mut f32 = DynamicSharedArray::<f32>::get();
                let red = shared!(RED: [f32; 8]);
                unsafe {
                    post_ablate_body::<$bf16>(
                        sublayer_out, post_norm_w, ablate_v, ablate_s, ablate_rank, residual, dim,
                        post_eps, sh, red,
                    )
                }
            }
        };
    }
    post_ablate_kernel!(rk_glimmer_post_ablate_rmsnorm_add_f32, false);
    post_ablate_kernel!(rk_glimmer_post_ablate_rmsnorm_add_bf16, true);

    #[kernel]
    #[launch_bounds(128)]
    pub unsafe fn rk_glimmer_qk_norm_rope_kv_write(
        q_inout: *mut f32,
        k_inout: *mut f32,
        v_in: *const f32,
        slot_ids: *const i32,
        positions: *const i32,
        slot_k_ptrs: *const u64,
        slot_v_ptrs: *const u64,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        rms_eps: f32,
        qk_scale_factor: f32,
        rope_theta: f32,
        is_swa: i32,
        kv_cap: i32,
        kv_nvfp4: i32,
    ) {
        pdl_wait();
        let sh = shared!(SH: [f32; 128]);
        let red = shared!(RED: [f32; 4]);
        let a = QkArgs {
            slot_ids, slot_k_ptrs, slot_v_ptrs, n_head_kv, head_dim, rms_eps, rope_theta, is_swa,
            kv_cap, kv_nvfp4,
        };
        unsafe {
            let row = thread::blockIdx_x() as usize;
            let hi = thread::blockIdx_y() as i32;
            let t = tid();
            let tu = t as usize;
            let pos = ld(positions.add(row));
            let hd = head_dim as usize;
            if hi < n_head {
                let y = q_inout.add((row * n_head as usize + hi as usize) * hd);
                let x = if t < head_dim { *y.add(tu) } else { 0.0 };
                qk_q_head(x, y, &a, qk_scale_factor, pos, t, sh, red);
                pdl_launch_dependents();
                return;
            }
            let kh = hi - n_head;
            let kv_off = (row * n_head_kv as usize + kh as usize) * hd;
            let krow = k_inout.add(kv_off);
            let xk = if t < head_dim { *krow.add(tu) } else { 0.0 };
            qk_k_head(xk, &a, pos, t, sh, red);
            if t < head_dim {
                *krow.add(tu) = *sh.add(tu);
            }
            let (ke, ve) = kv_entries(&a, row, pos, kh);
            store_kv_head(sh, ke, head_dim, kv_nvfp4, t);
            sync();
            if t < head_dim {
                *sh.add(tu) = ld(v_in.add(kv_off + tu));
            }
            sync();
            store_kv_head(sh, ve, head_dim, kv_nvfp4, t);
        }
        pdl_launch_dependents();
    }

    macro_rules! split_qkvg_kernel {
        ($name:ident, $bf16:literal) => {
            #[kernel]
            #[launch_bounds(128)]
            pub unsafe fn $name(
                qkvg: *const u8,
                q_out: *mut f32,
                gate_out: *mut f32,
                slot_ids: *const i32,
                positions: *const i32,
                slot_k_ptrs: *const u64,
                slot_v_ptrs: *const u64,
                n_head: i32,
                n_head_kv: i32,
                head_dim: i32,
                rms_eps: f32,
                qk_scale_factor: f32,
                rope_theta: f32,
                is_swa: i32,
                kv_cap: i32,
                kv_nvfp4: i32,
            ) {
                pdl_wait();
                let sh = shared!(SH: [f32; 128]);
                let red = shared!(RED: [f32; 4]);
                let a = QkArgs {
                    slot_ids, slot_k_ptrs, slot_v_ptrs, n_head_kv, head_dim, rms_eps, rope_theta,
                    is_swa, kv_cap, kv_nvfp4,
                };
                unsafe {
                    split_qkvg_body::<$bf16>(
                        qkvg, q_out, gate_out, positions, n_head, qk_scale_factor, &a, sh, red,
                    )
                }
            }
        };
    }
    split_qkvg_kernel!(rk_glimmer_split_qkvg_f32, false);
    split_qkvg_kernel!(rk_glimmer_split_qkvg_bf16, true);

    macro_rules! gqa_prefill_kernel {
        ($name:ident, $nvfp4:literal) => {
            #[kernel]
            #[launch_bounds(512, 2)]
            pub unsafe fn $name(
                q: *const f32,
                gate: *const f32,
                slot_ids: *const i32,
                positions: *const i32,
                slot_k_ptrs: *const u64,
                slot_v_ptrs: *const u64,
                out: *mut f32,
                n_head: i32,
                n_head_kv: i32,
                _head_dim: i32,
                attn_scale: f32,
                is_swa: i32,
                sliding_window: i32,
                kv_cap: i32,
            ) {
                pdl_wait();
                let shk = shared!(SHK: [f32; 2 * CHUNK_FLOATS]);
                let shv = shared!(SHV: [f32; 2 * CHUNK_FLOATS]);
                unsafe {
                    gqa_prefill_body::<$nvfp4>(
                        q, gate, slot_ids, positions, slot_k_ptrs, slot_v_ptrs, out, n_head,
                        n_head_kv, attn_scale, is_swa, sliding_window, kv_cap, shk, shv,
                    )
                }
            }
        };
    }
    gqa_prefill_kernel!(rk_glimmer_gqa_prefill_bf16, false);
    gqa_prefill_kernel!(rk_glimmer_gqa_prefill_nvfp4, true);

    macro_rules! gqa_split_kernel {
        ($name:ident, $nvfp4:literal) => {
            #[kernel]
            #[launch_bounds(512, 2)]
            pub unsafe fn $name(
                q: *const f32,
                slot_ids: *const i32,
                positions: *const i32,
                slot_k_ptrs: *const u64,
                slot_v_ptrs: *const u64,
                split_scratch: *mut f32,
                n_head: i32,
                n_head_kv: i32,
                _head_dim: i32,
                attn_scale: f32,
                is_swa: i32,
                sliding_window: i32,
                kv_cap: i32,
                n_splits: i32,
            ) {
                pdl_wait();
                let shk = shared!(SHK: [f32; 2 * CHUNK_FLOATS]);
                let shv = shared!(SHV: [f32; 2 * CHUNK_FLOATS]);
                unsafe {
                    gqa_split_body::<$nvfp4>(
                        q, slot_ids, positions, slot_k_ptrs, slot_v_ptrs, split_scratch, n_head,
                        n_head_kv, attn_scale, is_swa, sliding_window, kv_cap, n_splits, shk, shv,
                    )
                }
            }
        };
    }
    gqa_split_kernel!(rk_glimmer_gqa_split_bf16, false);
    gqa_split_kernel!(rk_glimmer_gqa_split_nvfp4, true);

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_glimmer_gqa_decode(
        q: *const f32,
        gate: *const f32,
        slot_ids: *const i32,
        positions: *const i32,
        slot_k_ptrs: *const u64,
        slot_v_ptrs: *const u64,
        out: *mut f32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        attn_scale: f32,
        is_swa: i32,
        sliding_window: i32,
        kv_cap: i32,
        kv_nvfp4: i32,
    ) {
        pdl_wait();
        let sm_acc = shared!(SM_ACC: [f32; DEC_WARPS * HEAD_DIM]);
        let sm_m = shared!(SM_M: [f32; DEC_WARPS]);
        let sm_l = shared!(SM_L: [f32; DEC_WARPS]);
        unsafe {
            let row = thread::blockIdx_x() as usize;
            let h = thread::blockIdx_y() as i32;
            let t = tid();
            let w = (t >> 5) as usize;
            let lane = (t & 31) as usize;
            let kh = div_pos(h, div_pos(n_head, n_head_kv)) as usize;
            let pos = ld(positions.add(row));
            let slot = ld(slot_ids.add(row)) as usize;
            let start = if is_swa != 0 { (pos - sliding_window + 1).max(0) } else { 0 };
            let kptr = ld(slot_k_ptrs.add(slot)) as *const u8;
            let vptr = ld(slot_v_ptrs.add(slot)) as *const u8;
            let hd = head_dim as usize;
            let goff = (row * n_head as usize + h as usize) * hd + lane * 4;
            let raw = ld(q.add(goff) as *const F4);
            let qv =
                f4(raw.x * attn_scale, raw.y * attn_scale, raw.z * attn_scale, raw.w * attn_scale);
            let mut m = NEG_INF;
            let mut l = 0.0f32;
            let mut acc = F4_ZERO;
            let mut p = start + w as i32;
            while p <= pos {
                let entry = ring_index(p, is_swa, kv_cap) * n_head_kv as usize + kh;
                let (kv, vv) = if kv_nvfp4 != 0 {
                    (
                        kv_nvfp4_load4(kptr.add(entry * KV_HEAD_BYTES), lane),
                        kv_nvfp4_load4(vptr.add(entry * KV_HEAD_BYTES), lane),
                    )
                } else {
                    (
                        kv_bf16_load4((kptr as *const u16).add(entry * hd), lane),
                        kv_bf16_load4((vptr as *const u16).add(entry * hd), lane),
                    )
                };
                let s = warp_sum(
                    qv.x.mul_add(kv.x, qv.y.mul_add(kv.y, qv.z.mul_add(kv.z, qv.w * kv.w))),
                );
                if s > m {
                    let alpha = if l > 0.0 { (m - s).exp() } else { 0.0 };
                    l = l.mul_add(alpha, 1.0);
                    acc.x = acc.x.mul_add(alpha, vv.x);
                    acc.y = acc.y.mul_add(alpha, vv.y);
                    acc.z = acc.z.mul_add(alpha, vv.z);
                    acc.w = acc.w.mul_add(alpha, vv.w);
                    m = s;
                } else {
                    let e = (s - m).exp();
                    l += e;
                    acc.x = e.mul_add(vv.x, acc.x);
                    acc.y = e.mul_add(vv.y, acc.y);
                    acc.z = e.mul_add(vv.z, acc.z);
                    acc.w = e.mul_add(vv.w, acc.w);
                }
                p += DEC_WARPS as i32;
            }
            if lane == 0 {
                *sm_m.add(w) = m;
                *sm_l.add(w) = l;
            }
            *(sm_acc.add(w * HEAD_DIM + lane * 4) as *mut F4) = acc;
            sync();
            if w == 0 {
                decode_merge_store::<DEC_WARPS>(sm_acc, sm_m, sm_l, gate, out, goff, lane);
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_glimmer_gqa_decode_bf16_vec(
        q: *const f32,
        gate: *const f32,
        slot_ids: *const i32,
        positions: *const i32,
        slot_k_ptrs: *const u64,
        slot_v_ptrs: *const u64,
        out: *mut f32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        attn_scale: f32,
        is_swa: i32,
        sliding_window: i32,
        kv_cap: i32,
    ) {
        pdl_wait();
        let sm_acc = shared!(SM_ACC: [f32; HALF_WARPS * HEAD_DIM]);
        let sm_m = shared!(SM_M: [f32; HALF_WARPS]);
        let sm_l = shared!(SM_L: [f32; HALF_WARPS]);
        unsafe {
            let row = thread::blockIdx_x() as usize;
            let h = thread::blockIdx_y() as i32;
            let t = tid();
            let w = t >> 5;
            let lane = (t & 31) as usize;
            let half = (t & 31) >> 4;
            let hlane = lane & 15;
            let hw = (w * 2 + half) as usize;
            let kh = div_pos(h, div_pos(n_head, n_head_kv)) as usize;
            let pos = ld(positions.add(row));
            let slot = ld(slot_ids.add(row)) as usize;
            let start = if is_swa != 0 { (pos - sliding_window + 1).max(0) } else { 0 };
            let len = (pos - start + 1).max(0);
            let kptr = ld(slot_k_ptrs.add(slot)) as *const u16;
            let vptr = ld(slot_v_ptrs.add(slot)) as *const u16;
            let hd = head_dim as usize;
            let head_off = (row * n_head as usize + h as usize) * hd;
            let q0 = ld(q.add(head_off + hlane * 8) as *const F4);
            let q1 = ld(q.add(head_off + hlane * 8 + 4) as *const F4);
            let q8 = [
                q0.x * attn_scale,
                q0.y * attn_scale,
                q0.z * attn_scale,
                q0.w * attn_scale,
                q1.x * attn_scale,
                q1.y * attn_scale,
                q1.z * attn_scale,
                q1.w * attn_scale,
            ];
            let mut m = NEG_INF;
            let mut l = 0.0f32;
            let mut acc = [0.0f32; 8];
            // Both half-warps run the same step count, so the shuffles stay converged.
            let wbase = 2 * w;
            let count = if len > wbase { (len - 1 - wbase) / HALF_WARPS as i32 + 1 } else { 0 };
            let mut it = 0;
            while it < count {
                let p = start + wbase + half + it * HALF_WARPS as i32;
                let valid = p <= pos;
                let idx = ring_index(if valid { p } else { pos }, is_swa, kv_cap);
                let off = (idx * n_head_kv as usize + kh) * hd + hlane * 8;
                let k8 = unpack_bf16x8(ld(kptr.add(off) as *const U4));
                let v8 = unpack_bf16x8(ld(vptr.add(off) as *const U4));
                let mut d = 0.0f32;
                let mut j = 0;
                while j < 8 {
                    d = q8[j].mul_add(k8[j], d);
                    j += 1;
                }
                let s = warp_sum16(d);
                if valid {
                    if s > m {
                        let alpha = if l > 0.0 { (m - s).exp() } else { 0.0 };
                        l = l.mul_add(alpha, 1.0);
                        let mut j = 0;
                        while j < 8 {
                            acc[j] = acc[j].mul_add(alpha, v8[j]);
                            j += 1;
                        }
                        m = s;
                    } else {
                        let e = (s - m).exp();
                        l += e;
                        let mut j = 0;
                        while j < 8 {
                            acc[j] = e.mul_add(v8[j], acc[j]);
                            j += 1;
                        }
                    }
                }
                it += 1;
            }
            if hlane == 0 {
                *sm_m.add(hw) = m;
                *sm_l.add(hw) = l;
            }
            let dst = sm_acc.add(hw * HEAD_DIM + hlane * 8);
            *(dst as *mut F4) = f4(acc[0], acc[1], acc[2], acc[3]);
            *(dst.add(4) as *mut F4) = f4(acc[4], acc[5], acc[6], acc[7]);
            sync();
            if w == 0 {
                decode_merge_store::<HALF_WARPS>(
                    sm_acc, sm_m, sm_l, gate, out, head_off + lane * 4, lane,
                );
            }
        }
    }

    #[kernel]
    #[launch_bounds(128)]
    pub unsafe fn rk_glimmer_gqa_split_merge(
        gate: *const f32,
        split_scratch: *const f32,
        out: *mut f32,
        rows: i32,
        n_head: i32,
        head_dim: i32,
        n_splits: i32,
    ) {
        pdl_wait();
        unsafe {
            let t = tid();
            let lane = (t & 31) as usize;
            let idx = thread::blockIdx_x() as usize * MERGE_WARPS + (t >> 5) as usize;
            if idx >= rows as usize * n_head as usize {
                return;
            }
            let base0 = split_scratch.add(idx * n_splits as usize * SPLIT_PARTIAL_FLOATS);
            let mut mg = NEG_INF;
            let mut lg = 0.0f32;
            let mut o = F4_ZERO;
            let mut s = 0;
            while s < n_splits as usize {
                let p = base0.add(s * SPLIT_PARTIAL_FLOATS);
                let ms = ld(p.add(128));
                let ls = ld(p.add(129));
                if ls > 0.0 {
                    let a = ld(p.add(lane * 4) as *const F4);
                    if ms > mg {
                        let alpha = if lg > 0.0 { (mg - ms).exp() } else { 0.0 };
                        lg = lg.mul_add(alpha, ls);
                        o.x = o.x.mul_add(alpha, a.x);
                        o.y = o.y.mul_add(alpha, a.y);
                        o.z = o.z.mul_add(alpha, a.z);
                        o.w = o.w.mul_add(alpha, a.w);
                        mg = ms;
                    } else {
                        let wgt = (ms - mg).exp();
                        lg = ls.mul_add(wgt, lg);
                        o.x = wgt.mul_add(a.x, o.x);
                        o.y = wgt.mul_add(a.y, o.y);
                        o.z = wgt.mul_add(a.z, o.z);
                        o.w = wgt.mul_add(a.w, o.w);
                    }
                }
                s += 1;
            }
            let inv_l = if lg > 0.0 { 1.0 / lg } else { 0.0 };
            let goff = idx * head_dim as usize + lane * 4;
            *(out.add(goff) as *mut F4) = gated4(o, inv_l, ld(gate.add(goff) as *const F4));
        }
        pdl_launch_dependents();
    }

    macro_rules! softcap_kernels {
        ($vec4:ident, $scalar:ident, $capped:literal) => {
            #[kernel]
            #[launch_bounds(256)]
            pub unsafe fn $vec4(v: *mut f32, n4: i64, n_tail: i32, mult: f32, cap: f32) {
                pdl_wait();
                unsafe { softcap_vec4_body::<$capped>(v, n4, n_tail, mult, cap) }
            }

            #[kernel]
            #[launch_bounds(256)]
            pub unsafe fn $scalar(v: *mut f32, n: i64, mult: f32, cap: f32) {
                pdl_wait();
                unsafe { softcap_scalar_body::<$capped>(v, n, mult, cap) }
            }
        };
    }
    softcap_kernels!(rk_glimmer_softcap_vec4_capped, rk_glimmer_softcap_scalar_capped, true);
    softcap_kernels!(rk_glimmer_softcap_vec4_linear, rk_glimmer_softcap_scalar_linear, false);

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_glimmer_argmax(logits: *const f32, out_ids: *mut i32, n_vocab: i32) {
        pdl_wait();
        let sm_v = shared!(SM_V: [f32; 8]);
        let sm_i = shared!(SM_I: [i32; 8]);
        unsafe {
            let row = thread::blockIdx_x() as usize;
            let t = tid();
            let p = logits.add(row * n_vocab as usize);
            let mut best = NEG_INF;
            let mut best_i = 0i32;
            if is_aligned16(p) {
                let n4 = n_vocab >> 2;
                let mut i = t;
                while i < n4 {
                    let x = ld((p as *const F4).add(i as usize));
                    let i0 = i << 2;
                    if x.x > best {
                        best = x.x;
                        best_i = i0;
                    }
                    if x.y > best {
                        best = x.y;
                        best_i = i0 + 1;
                    }
                    if x.z > best {
                        best = x.z;
                        best_i = i0 + 2;
                    }
                    if x.w > best {
                        best = x.w;
                        best_i = i0 + 3;
                    }
                    i += 256;
                }
                if t < n_vocab & 3 {
                    let i = (n4 << 2) + t;
                    let x = ld(p.add(i as usize));
                    if x > best {
                        best = x;
                        best_i = i;
                    }
                }
            } else {
                let mut i = t;
                while i < n_vocab {
                    let x = ld(p.add(i as usize));
                    if x > best {
                        best = x;
                        best_i = i;
                    }
                    i += 256;
                }
            }
            let (best, best_i) = warp_argmax(best, best_i);
            if t & 31 == 0 {
                *sm_v.add((t >> 5) as usize) = best;
                *sm_i.add((t >> 5) as usize) = best_i;
            }
            sync();
            if t == 0 {
                *out_ids.add(row) = block_argmax_root(sm_v, sm_i).1;
                pdl_launch_dependents();
            }
        }
    }

    macro_rules! sample_kernel {
        ($name:ident, $bf16:literal) => {
            #[kernel]
            #[launch_bounds(256)]
            pub unsafe fn $name(
                logits: *const u8,
                out_ids: *mut i32,
                rows: i32,
                n_vocab: i32,
                mult: f32,
                cap: f32,
                params: *const SampleParams,
            ) {
                pdl_wait();
                let sm = SamplerSmem {
                    v: shared!(SM_V: [f32; 8]),
                    i: shared!(SM_I: [i32; 8]),
                    cv: shared!(S_CV: [f32; 512]),
                    ci: shared!(S_CI: [i32; 512]),
                    hist: shared!(S_HIST: [i32; 64]),
                    ctl: shared!(S_CTL: [i32; 2]),
                    topk_v: shared!(S_TOPK_V: [f32; 64]),
                    topk_i: shared!(S_TOPK_I: [i32; 64]),
                };
                unsafe {
                    sample_body::<$bf16>(logits, out_ids, rows, n_vocab, mult, cap, params, &sm)
                }
            }
        };
    }
    sample_kernel!(rk_glimmer_sample_f32, false);
    sample_kernel!(rk_glimmer_sample_bf16, true);

    macro_rules! penalties_kernel {
        ($name:ident, $bf16:literal) => {
            #[kernel]
            #[launch_bounds(256)]
            pub unsafe fn $name(
                logits: *mut u8,
                counts: *const i32,
                token_ids: *const i32,
                penalties: *const f32,
                rows: i32,
                n_vocab: i32,
                max_per_row: i32,
                mult: f32,
                cap: f32,
            ) {
                pdl_wait();
                unsafe {
                    penalties_body::<$bf16>(
                        logits, counts, token_ids, penalties, rows, n_vocab, max_per_row, mult,
                        cap,
                    )
                }
            }
        };
    }
    penalties_kernel!(rk_glimmer_penalties_f32, false);
    penalties_kernel!(rk_glimmer_penalties_bf16, true);
}
