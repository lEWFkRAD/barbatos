//! DFlash-2 drafter kernels: the Rust port of `cuda/src/glimmer_dflash2.cu`.
//!
//! Same grids, shared-memory layouts and arithmetic order as the C++ file. All of these are launched
//! serially (`Kernel::serial`), so read-only inputs go through `ld`.

use crate::common::*;
use cuda_device::{SharedArray, kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;

const H: i32 = 6656;
const HU: usize = H as usize;
const Q: usize = 4096;
const D: usize = 1024;
const V: i32 = 202_048;
/// `H / 16`: groups of the dynamic convolution.
const G: usize = 416;
const BLOCK: i32 = 16;
const MASK_ID: i32 = 201_818;
const RANK: usize = 256;
const TOP_K: usize = 16;
const WINDOW: i32 = 2048;
const KV_HEADS: usize = 8;
const ATTN_SPLITS: i32 = 8;
const RMS_EPS: f32 = 1e-5;
const ROPE_THETA: f32 = 500_000.0;
/// `1 / sqrt(128)`
const ATTN_SCALE: f32 = 0.088_388_347_648_318_45;
const TOP16_CHUNKS: usize = 32;
const CHUNK_LEN: i32 = V / TOP16_CHUNKS as i32;

/// Raw pointer to a block-shared array declared in the enclosing kernel.
macro_rules! shared {
    ($name:ident : [$t:ty; $n:expr]) => {{
        static mut $name: SharedArray<$t, { $n }, 16> = SharedArray::UNINIT;
        // SAFETY: threads derive disjoint raw pointers and synchronize with block barriers.
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut $name) }
    }};
}

/// One NVFP4 weight: `(magnitude * block scale) * global scale`.
#[inline(always)]
unsafe fn nvfp4_weight(row: *const u8, col: i32, gscale: f32) -> f32 {
    unsafe {
        let p = row.add((col >> 6) as usize * 36);
        let s = ((col >> 4) & 3) as usize;
        let e = (col & 15) as usize;
        let byte = ld(p.add(4 + s * 8 + (e & 7))) as u32;
        let nib = (byte >> if e >= 8 { 4 } else { 0 }) & 15;
        mul_rn(mul_rn(e2m1x2(nib).0, ue4m3_to_f32(ld(p.add(s)))), gscale)
    }
}

/// Pairwise tree sum over the first `n` threads (a power of two). Returns `red[0]`.
#[inline(always)]
unsafe fn tree_sum(red: *mut f32, t: i32, n: i32) -> f32 {
    unsafe {
        let mut i = n >> 1;
        while i > 0 {
            if t < i {
                *red.add(t as usize) += *red.add((t + i) as usize);
            }
            sync();
            i >>= 1;
        }
        *red
    }
}

#[inline(always)]
fn silu(g: f32) -> f32 {
    g / (1.0 + fast_exp(-g))
}

/// `(cos, sin)` of the NeoX rotation for dim `t` at `pos`.
#[inline(always)]
fn rope_angle(pos: i32, t: i32) -> (f32, f32) {
    let ang = mul_rn(pos as f32, ROPE_THETA.powf(-(t as f32) / 64.0));
    (ang.cos(), ang.sin())
}

/// Warp-wide argmax by `shfl_down`; ties go to the smaller index. Valid in lane 0.
#[inline(always)]
unsafe fn warp_argmax(mut v: f32, mut i: i32) -> (f32, i32) {
    unsafe {
        rep!(@ k, {
            let off = 16u32 >> k;
            let ov = warp::shuffle_down_f32_sync(FULL, v, off);
            let oi = warp::shuffle_down_sync(FULL, i as u32, off) as i32;
            if ov > v || (ov == v && oi < i) {
                v = ov;
                i = oi;
            }
        }, 0 1 2 3 4);
        (v, i)
    }
}

/// Shared scratch for [`block_argmax`].
#[derive(Clone, Copy)]
struct ArgmaxSmem {
    val: *mut f32,
    idx: *mut i32,
    win: *mut i32,
}

/// Block-wide argmax. Thread 0 stores the winner through `out_v` / `out_i`; everyone gets its index.
#[inline(always)]
unsafe fn block_argmax(v: f32, i: i32, t: i32, sm: &ArgmaxSmem, out_v: *mut f32, out_i: *mut i32) -> i32 {
    unsafe {
        let (wid, lane) = ((t >> 5) as usize, (t & 31) as usize);
        let (rv, ri) = warp_argmax(v, i);
        if lane == 0 {
            *sm.val.add(wid) = rv;
            *sm.idx.add(wid) = ri;
        }
        sync();
        if wid == 0 {
            let (bv, bi) = if lane < 8 { (*sm.val.add(lane), *sm.idx.add(lane)) } else { (NEG_INF, V) };
            let (bv, bi) = warp_argmax(bv, bi);
            if lane == 0 {
                *out_v = bv;
                *out_i = bi;
                *sm.win = bi;
            }
        }
        sync();
        *sm.win
    }
}

#[inline(always)]
unsafe fn conv_body<const BF16: bool>(
    z: *const u8,
    dynw: *const f32,
    base: *const f32,
    y: *mut f32,
    post: i32,
    rows: i32,
) {
    unsafe {
        let r = thread::blockIdx_x() as i32;
        if r >= rows {
            return;
        }
        let ru = r as usize;
        let dr = dynw.add(ru * 4 * G + post as usize * 2 * G);
        let br = base.add(post as usize * 2 * HU);
        let yr = y.add(ru * HU);
        let has_prev = r % BLOCK != 0;
        let load = |i: usize| {
            if BF16 {
                bf16_bits(ld((z as *const u16).add(i)) as u32)
            } else {
                ld((z as *const f32).add(i))
            }
        };
        let mut i = tid();
        while i < H {
            let iu = i as usize;
            let g = iu >> 4;
            let mut acc = mul_rn(ld(br.add(iu)) + ld(dr.add(g)), load(ru * HU + iu));
            if has_prev {
                acc = (ld(br.add(HU + iu)) + ld(dr.add(G + g))).mul_add(load((ru - 1) * HU + iu), acc);
            }
            if post != 0 {
                *yr.add(iu) += acc;
            } else {
                *yr.add(iu) = acc;
            }
            i += 256;
        }
    }
}

#[inline(always)]
unsafe fn extract_body<const BF16: bool>(
    logits: *const u8,
    top_vals: *mut f32,
    top_idx: *mut i32,
    sm: &ArgmaxSmem,
) {
    unsafe {
        let chunk = thread::blockIdx_x() as i32;
        let r = thread::blockIdx_y() as usize;
        let t = tid();
        let first = chunk * CHUNK_LEN + t;
        let end = (chunk + 1) * CHUNK_LEN;
        let row = r * V as usize;
        // A slot past the end stays at -inf, which the strict `>` below never selects.
        let mut lv = [NEG_INF; 25];
        rep!(25, j, {
            let i = first + 256 * j as i32;
            if i < end {
                let at = row + i as usize;
                lv[j] = if BF16 {
                    bf16_bits(ld((logits as *const u16).add(at)) as u32)
                } else {
                    ld((logits as *const f32).add(at))
                };
            }
        });
        let out = (r * TOP16_CHUNKS + chunk as usize) * TOP_K;
        let mut c = 0;
        while c < TOP_K {
            let mut a = NEG_INF;
            let mut best = -1i32;
            rep!(25, j, {
                if lv[j] > a {
                    a = lv[j];
                    best = j as i32;
                }
            });
            let ix = if best >= 0 { first + 256 * best } else { V };
            let win = block_argmax(a, ix, t, sm, top_vals.add(out + c), top_idx.add(out + c));
            if best >= 0 && ix == win {
                rep!(25, j, {
                    if j as i32 == best {
                        lv[j] = NEG_INF;
                    }
                });
            }
            c += 1;
        }
    }
}

/// Copies `[n][5][H]` taps selected by `row_of` into contiguous rows.
#[inline(always)]
unsafe fn gather_body(
    taps: *const f32,
    n: i32,
    token_stride: i32,
    tap_stride: i32,
    dst: *mut f32,
    row_of: impl Fn(u32) -> usize,
) {
    unsafe {
        const ROW: u32 = 5 * H as u32;
        let total = n as u32 * ROW;
        let mut idx = thread::blockIdx_x() * 256 + thread::threadIdx_x();
        while idx < total {
            let r = idx / ROW;
            let rem = idx - r * ROW;
            let tap = rem / H as u32;
            let i = rem - tap * H as u32;
            *dst.add(idx as usize) = ld(taps.add(
                row_of(r) * token_stride as usize + tap as usize * tap_stride as usize + i as usize,
            ));
            idx += thread::gridDim_x() * 256;
        }
    }
}

#[cuda_module]
pub mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_df2_embed(w: *const u8, scale: f32, anchors: *const i32, x: *mut f32) {
        unsafe {
            let r = thread::blockIdx_x() as i32;
            let id = if r % BLOCK == 0 { ld(anchors.add((r / BLOCK) as usize)) } else { MASK_ID };
            let row = w.add(id as usize * (HU / 64) * 36);
            let dst = x.add(r as usize * HU);
            let mut i = tid();
            while i < H {
                *dst.add(i as usize) = nvfp4_weight(row, i, scale);
                i += 256;
            }
        }
    }

    /// RMSNorm. With `k > 0`, row `r` reads block row `(r/k)*16 + r%k + 1`: it skips each lane's
    /// anchor row and compacts the draft rows.
    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_df2_norm(x: *const f32, w: *const f32, y: *mut f32, k: i32) {
        let red = shared!(RED: [f32; 256]);
        unsafe {
            let r = thread::blockIdx_x() as i32;
            let t = tid();
            let row = if k > 0 { div_pos(r, k) * BLOCK + rem_pos(r, k) + 1 } else { r };
            let xr = x.add(row as usize * HU);
            let yr = y.add(r as usize * HU);
            let mut v = 0.0f32;
            let mut i = t;
            while i < H {
                let a = ld(xr.add(i as usize));
                v = a.mul_add(a, v);
                i += 256;
            }
            *red.add(t as usize) = v;
            sync();
            let inv = rsqrt(tree_sum(red, t, 256).mul_add(1.0 / H as f32, RMS_EPS));
            let mut i = t;
            while i < H {
                *yr.add(i as usize) = ld(xr.add(i as usize)) * inv * ld(w.add(i as usize));
                i += 256;
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_df2_bf16_linear(w: *const u16, x: *const f32, y: *mut f32, rows: i32, m: i32, n: i32) {
        unsafe {
            let j = thread::blockIdx_x() as i32 * 8 + (tid() >> 5);
            let l = tid() & 31;
            let r = thread::blockIdx_y() as i32;
            if j >= m || r >= rows {
                return;
            }
            let wr = w.add(j as usize * n as usize);
            let xr = x.add(r as usize * n as usize);
            let mut acc = 0.0f32;
            let mut i = l;
            while i < n {
                acc = bf16_bits(ld(wr.add(i as usize)) as u32).mul_add(ld(xr.add(i as usize)), acc);
                i += 32;
            }
            acc = warp_sum(acc);
            if l == 0 {
                *y.add(r as usize * m as usize + j as usize) = acc;
            }
        }
    }

    /// Scalar NVFP4 fallback, used when the dense GEMM is disabled.
    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_df2_nvfp4_linear(
        w: *const u8,
        scale: f32,
        x: *const f32,
        y: *mut f32,
        rows: i32,
        m: i32,
        n: i32,
    ) {
        unsafe {
            let j = thread::blockIdx_x() as i32 * 8 + (tid() >> 5);
            let l = tid() & 31;
            let r = thread::blockIdx_y() as i32;
            if j >= m || r >= rows {
                return;
            }
            let wr = w.add(j as usize * (n as usize / 64) * 36);
            let xr = x.add(r as usize * n as usize);
            let mut acc = 0.0f32;
            let mut i = l;
            while i < n {
                acc = nvfp4_weight(wr, i, scale).mul_add(ld(xr.add(i as usize)), acc);
                i += 32;
            }
            acc = warp_sum(acc);
            if l == 0 {
                *y.add(r as usize * m as usize + j as usize) = acc;
            }
        }
    }

    macro_rules! conv_kernel {
        ($name:ident, $bf16:literal) => {
            /// Two-tap dynamic causal convolution. `post` selects `y += conv` over `y = conv`.
            #[kernel]
            #[launch_bounds(256)]
            pub unsafe fn $name(
                z: *const u8,
                dynw: *const f32,
                base: *const f32,
                y: *mut f32,
                post: i32,
                rows: i32,
            ) {
                unsafe { conv_body::<$bf16>(z, dynw, base, y, post, rows) }
            }
        };
    }
    conv_kernel!(rk_df2_conv_f32, false);
    conv_kernel!(rk_df2_conv_bf16, true);

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_df2_silu_mul(g: *mut f32, u: *const f32) {
        unsafe {
            let i = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize;
            let gv = *g.add(i);
            *g.add(i) = silu(gv) * ld(u.add(i));
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_df2_silu_mul_bf16(g: *const u16, u: *const u16, out: *mut f32, n: i32) {
        unsafe {
            let i = thread::blockIdx_x() as i32 * 256 + tid();
            if i < n {
                let gv = bf16_bits(ld(g.add(i as usize)) as u32);
                *out.add(i as usize) = silu(gv) * bf16_bits(ld(u.add(i as usize)) as u32);
            }
        }
    }

    /// Per-head RMSNorm and RoPE for the block's own Q or K.
    #[kernel]
    #[launch_bounds(64)]
    pub unsafe fn rk_df2_qk_norm_rope(x: *mut f32, norm_w: *const f32, positions: *const i32, heads: i32) {
        let red = shared!(RED: [f32; 64]);
        unsafe {
            let row = thread::blockIdx_y() as i32;
            let t = tid();
            let tu = t as usize;
            let pos = ld(positions.add((row / BLOCK) as usize)) + row % BLOCK;
            let v = x.add((row as usize * heads as usize + thread::blockIdx_x() as usize) * 128);
            let u = *v.add(tu);
            let w = *v.add(tu + 64);
            *red.add(tu) = u.mul_add(u, mul_rn(w, w));
            sync();
            let inv = rsqrt(tree_sum(red, t, 64).mul_add(1.0 / 128.0, RMS_EPS));
            let u = u * mul_rn(inv, ld(norm_w.add(tu)));
            let w = w * mul_rn(inv, ld(norm_w.add(tu + 64)));
            let (cs, sn) = rope_angle(pos, t);
            *v.add(tu) = u.mul_add(cs, -(w * sn));
            *v.add(tu + 64) = w.mul_add(cs, u * sn);
        }
    }

    /// Normalizes and rotates committed K rows, then writes K and V into the BF16 rings.
    #[kernel]
    #[launch_bounds(64)]
    pub unsafe fn rk_df2_commit_kv(
        k: *const f32,
        v: *const f32,
        k_norm: *const f32,
        pairs: *const i32,
        slot_base: i32,
        pos_base: i32,
        keys: *mut u16,
        values: *mut u16,
        cap: i32,
    ) {
        let red = shared!(RED: [f32; 64]);
        unsafe {
            let r = thread::blockIdx_y() as usize;
            let h = thread::blockIdx_x() as usize;
            let t = tid();
            let tu = t as usize;
            let (slot, pos) = if pairs.is_null() {
                (slot_base, pos_base + r as i32)
            } else {
                (ld(pairs.add(2 * r)), ld(pairs.add(2 * r + 1)))
            };
            let kv = (r * KV_HEADS + h) * 128 + tu;
            let u0 = ld(k.add(kv));
            let u1 = ld(k.add(kv + 64));
            *red.add(tu) = u0.mul_add(u0, mul_rn(u1, u1));
            sync();
            let inv = rsqrt(tree_sum(red, t, 64).mul_add(1.0 / 128.0, RMS_EPS));
            let a = u0 * inv * ld(k_norm.add(tu));
            let c = u1 * inv * ld(k_norm.add(tu + 64));
            let (cs, sn) = rope_angle(pos, t);
            let cell = pos & (cap - 1);
            let off = ((slot as usize * cap as usize + cell as usize) * KV_HEADS + h) * 128 + tu;
            *keys.add(off) = f32_to_bf16(a.mul_add(cs, -(c * sn)));
            *keys.add(off + 64) = f32_to_bf16(c.mul_add(cs, a * sn));
            *values.add(off) = f32_to_bf16(ld(v.add(kv)));
            *values.add(off + 64) = f32_to_bf16(ld(v.add(kv + 64)));
        }
    }

    /// Block attention over one eighth of the context. All 16 block rows share the staged KV:
    /// one warp per row, four GQA query heads per warp.
    #[kernel]
    #[launch_bounds(512)]
    pub unsafe fn rk_df2_attn_split(
        q: *const f32,
        k_block: *const f32,
        v_block: *const f32,
        keys: *const u16,
        values: *const u16,
        positions: *const i32,
        slot_ids: *const i32,
        p_acc: *mut f32,
        p_m: *mut f32,
        p_l: *mut f32,
        cap: i32,
    ) {
        let sk = shared!(SK: [u16; 16 * 128]);
        let sv = shared!(SV: [u16; 16 * 128]);
        unsafe {
            let kv_head = thread::blockIdx_x() as usize;
            let split = thread::blockIdx_y() as i32;
            let b = thread::blockIdx_z() as usize;
            let t = tid();
            let row = (t >> 5) as usize;
            let lane = (t & 31) as usize;
            let slot = if slot_ids.is_null() { b } else { ld(slot_ids.add(b)) as usize };
            let p = ld(positions.add(b));
            let lo_row = (p + row as i32 - (WINDOW - 1)).max(0);

            let mut qr = [[0.0f32; 4]; 4];
            let mut acc = [[0.0f32; 4]; 4];
            let mut m = [NEG_INF; 4];
            let mut l = [0.0f32; 4];
            let qrow = q.add((b * BLOCK as usize + row) * Q + kv_head * 4 * 128 + lane);
            rep!(4, qi, rep!(4, j, qr[qi][j] = ld(qrow.add(qi * 128 + j * 32))));

            let lo = (p - (WINDOW - 1)).max(0);
            let end = p + BLOCK;
            let per_split = (end - lo + ATTN_SPLITS - 1) >> 3;
            let s_lo = lo + split * per_split;
            let s_hi = (s_lo + per_split).min(end);

            let mut kk = s_lo;
            while kk < s_hi {
                let n_t = (s_hi - kk).min(16);
                if t < n_t * 16 {
                    let u = t >> 4;
                    let d8 = (t & 15) as usize * 8;
                    let pos = kk + u;
                    let dk = sk.add(u as usize * 128 + d8) as *mut U4;
                    let dv = sv.add(u as usize * 128 + d8) as *mut U4;
                    if pos < p {
                        let cell = (pos & (cap - 1)) as usize;
                        let off = ((slot * cap as usize + cell) * KV_HEADS + kv_head) * 128 + d8;
                        *dk = ld(keys.add(off) as *const U4);
                        *dv = ld(values.add(off) as *const U4);
                    } else {
                        let off = (b * BLOCK as usize + (pos - p) as usize) * D + kv_head * 128 + d8;
                        let bf = |src: *const f32| {
                            let x = ld(src as *const F4);
                            let y = ld(src.add(4) as *const F4);
                            U4 {
                                x: pack_bf16x2(x.x, x.y),
                                y: pack_bf16x2(x.z, x.w),
                                z: pack_bf16x2(y.x, y.y),
                                w: pack_bf16x2(y.z, y.w),
                            }
                        };
                        *dk = bf(k_block.add(off));
                        *dv = bf(v_block.add(off));
                    }
                }
                sync();
                rep!(16, u, {
                    if (u as i32) < n_t && kk + u as i32 >= lo_row {
                        let kp = sk.add(u * 128 + lane);
                        let vp = sv.add(u * 128 + lane);
                        let mut kf = [0.0f32; 4];
                        let mut vf = [0.0f32; 4];
                        rep!(4, j, {
                            kf[j] = bf16_bits(*kp.add(j * 32) as u32);
                            vf[j] = bf16_bits(*vp.add(j * 32) as u32);
                        });
                        rep!(4, qi, {
                            let mut dot = 0.0f32;
                            rep!(4, j, dot = qr[qi][j].mul_add(kf[j], dot));
                            // Rounded before it is compared and subtracted, as in the C++ kernel.
                            let dot = mul_rn(warp_sum(dot), ATTN_SCALE);
                            let next = fmax(m[qi], dot);
                            let alpha = fast_exp(m[qi] - next);
                            let beta = fast_exp(dot - next);
                            l[qi] = l[qi].mul_add(alpha, beta);
                            rep!(4, j, acc[qi][j] = acc[qi][j].mul_add(alpha, mul_rn(beta, vf[j])));
                            m[qi] = next;
                        });
                    }
                });
                sync();
                kk += 16;
            }

            let first = ((b * KV_HEADS + kv_head) * BLOCK as usize + row) * 4;
            rep!(4, qi, {
                let slot = (first + qi) * ATTN_SPLITS as usize + split as usize;
                let ap = p_acc.add(slot * 128 + lane);
                rep!(4, j, *ap.add(j * 32) = acc[qi][j]);
                if lane == 0 {
                    *p_m.add(slot) = m[qi];
                    *p_l.add(slot) = l[qi];
                }
            });
        }
    }

    #[kernel]
    #[launch_bounds(128)]
    pub unsafe fn rk_df2_attn_merge(p_acc: *const f32, p_m: *const f32, p_l: *const f32, out: *mut f32) {
        unsafe {
            let kv_head = thread::blockIdx_x() as usize;
            let row = thread::blockIdx_y() as usize;
            let b = thread::blockIdx_z() as usize;
            let qh = (tid() >> 5) as usize;
            let lane = (tid() & 31) as usize;
            let first = (((b * KV_HEADS + kv_head) * BLOCK as usize + row) * 4 + qh) * ATTN_SPLITS as usize;
            let mut ms = [0.0f32; 8];
            let mut ls = [0.0f32; 8];
            let mut mx = NEG_INF;
            rep!(8, s, {
                ms[s] = ld(p_m.add(first + s));
                ls[s] = ld(p_l.add(first + s));
                if ls[s] > 0.0 && ms[s] > mx {
                    mx = ms[s];
                }
            });
            let mut a = [0.0f32; 4];
            let mut total = 0.0f32;
            rep!(8, s, {
                if ls[s] > 0.0 {
                    let alpha = fast_exp(ms[s] - mx);
                    total = alpha.mul_add(ls[s], total);
                    let ap = p_acc.add((first + s) * 128 + lane);
                    rep!(4, j, a[j] = ld(ap.add(j * 32)).mul_add(alpha, a[j]));
                }
            });
            let inv = if total > 0.0 { 1.0 / total } else { 0.0 };
            let op = out.add((b * BLOCK as usize + row) * Q + (kv_head * 4 + qh) * 128 + lane);
            rep!(4, j, *op.add(j * 32) = a[j] * inv);
        }
    }

    macro_rules! extract_kernel {
        ($name:ident, $bf16:literal) => {
            /// Exact top 16 of one 6314-token chunk of the vocabulary.
            #[kernel]
            #[launch_bounds(256)]
            pub unsafe fn $name(logits: *const u8, top_vals: *mut f32, top_idx: *mut i32) {
                let sm = ArgmaxSmem {
                    val: shared!(W_VAL: [f32; 8]),
                    idx: shared!(W_IDX: [i32; 8]),
                    win: shared!(WIN: [i32; 1]),
                };
                unsafe { extract_body::<$bf16>(logits, top_vals, top_idx, &sm) }
            }
        };
    }
    extract_kernel!(rk_df2_top16_chunks_f32, false);
    extract_kernel!(rk_df2_top16_chunks_bf16, true);

    /// Merges a row's 32 x 16 chunk candidates into its global top 16.
    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_df2_top16_merge(
        top_vals: *const f32,
        top_idx: *const i32,
        final_vals: *mut f32,
        final_idx: *mut i32,
    ) {
        let sm = ArgmaxSmem {
            val: shared!(W_VAL: [f32; 8]),
            idx: shared!(W_IDX: [i32; 8]),
            win: shared!(WIN: [i32; 1]),
        };
        unsafe {
            let r = thread::blockIdx_x() as usize;
            let t = tid();
            let at = r * TOP16_CHUNKS * TOP_K + t as usize;
            let (mut v0, i0) = (ld(top_vals.add(at)), ld(top_idx.add(at)));
            let (mut v1, i1) = (ld(top_vals.add(at + 256)), ld(top_idx.add(at + 256)));
            let mut c = 0;
            while c < TOP_K {
                let second = v1 > v0 || (v1 == v0 && i1 < i0);
                let (a, ix) = if second { (v1, i1) } else { (v0, i0) };
                let out = r * TOP_K + c;
                let win = block_argmax(a, ix, t, &sm, final_vals.add(out), final_idx.add(out));
                if ix == win {
                    if second {
                        v1 = NEG_INF;
                    } else {
                        v0 = NEG_INF;
                    }
                }
                c += 1;
            }
        }
    }

    /// Sequential rank-256 bilinear rerank: each pick conditions the next row of the lane.
    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_df2_rerank(
        final_vals: *const f32,
        final_idx: *const i32,
        g: *const f32,
        pred: *const u16,
        succ: *const u16,
        anchors: *const i32,
        ids: *mut i32,
        k: i32,
    ) {
        let w_sum = shared!(W_SUM: [f32; 8]);
        let c_val = shared!(C_VAL: [f32; TOP_K]);
        let c_idx = shared!(C_IDX: [i32; TOP_K]);
        let prev_sm = shared!(PREV: [i32; 1]);
        unsafe {
            let b = thread::blockIdx_x() as i32;
            let t = tid();
            let tu = t as usize;
            let (wid, lane) = (tu >> 5, tu & 31);
            if t == 0 {
                *prev_sm = ld(anchors.add(b as usize));
            }
            sync();
            let down = |v: f32, off: u32| warp::shuffle_down_f32_sync(FULL, v, off);
            let factor = |table: *const u16, id: i32| {
                if id >= 0 && id < V { bf16_bits(ld(table.add(id as usize * RANK + tu)) as u32) } else { 0.0 }
            };
            let mut r = b * k;
            while r < (b + 1) * k {
                let ru = r as usize;
                if tu < TOP_K {
                    *c_val.add(tu) = ld(final_vals.add(ru * TOP_K + tu));
                    *c_idx.add(tu) = ld(final_idx.add(ru * TOP_K + tu));
                }
                let pg = mul_rn(factor(pred, *prev_sm), ld(g.add(ru * RANK + tu)));
                sync();
                let mut best = NEG_INF;
                let mut id = V;
                let mut c = 0;
                while c < TOP_K {
                    let win = *c_idx.add(c);
                    if win == V {
                        break;
                    }
                    let mut s = mul_rn(pg, factor(succ, win));
                    rep!(@ n, s += down(s, 16u32 >> n), 0 1 2 3 4);
                    if lane == 0 {
                        *w_sum.add(wid) = s;
                    }
                    sync();
                    if wid == 0 {
                        let mut tot = if lane < 8 { *w_sum.add(lane) } else { 0.0 };
                        rep!(@ n, tot += down(tot, 4u32 >> n), 0 1 2);
                        if lane == 0 {
                            let score = *c_val.add(c) + tot;
                            if score > best || (score == best && win < id) {
                                best = score;
                                id = win;
                            }
                        }
                    }
                    sync();
                    c += 1;
                }
                if t == 0 {
                    *prev_sm = id;
                    *ids.add(ru) = id;
                }
                sync();
                r += 1;
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_df2_gather(taps: *const f32, n: i32, token_stride: i32, tap_stride: i32, dst: *mut f32) {
        unsafe { gather_body(taps, n, token_stride, tap_stride, dst, |r| r as usize) }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_df2_gather_indexed(
        taps: *const f32,
        src_rows: *const i32,
        n: i32,
        token_stride: i32,
        tap_stride: i32,
        dst: *mut f32,
    ) {
        unsafe {
            gather_body(taps, n, token_stride, tap_stride, dst, |r| ld(src_rows.add(r as usize)) as usize)
        }
    }

    /// Zeroes ring cells for absolute positions `lo..hi` of one slot.
    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn rk_df2_clear_ring(keys: *mut u16, values: *mut u16, slot: i32, cap: i32, lo: i32, hi: i32) {
        unsafe {
            let span = hi - lo;
            if span <= 0 {
                return;
            }
            let total = span.min(cap) as u32 * D as u32;
            let mut idx = thread::blockIdx_x() * 256 + thread::threadIdx_x();
            while idx < total {
                let c = (idx / D as u32) as i32;
                let cell = if span >= cap { c } else { (lo + c) & (cap - 1) };
                let off = (slot as usize * cap as usize + cell as usize) * D + idx as usize % D;
                *keys.add(off) = 0;
                *values.add(off) = 0;
                idx += thread::gridDim_x() * 256;
            }
        }
    }
}
