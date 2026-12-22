//! Rust port of the non-cuBLASLt device kernels in `cuda/src/glimmer_dflash2.cu`.
//!
//! Only kernels reached when `GdfDescriptor.lt == 0` (or a GEMM falls back to the
//! 36-byte / scalar path) are ported here. The cuBLASLt host routing (`lt_can`,
//! `lt_quant`, `barbatos_glimmer_lt_*`) stays in C++: see `crates/barbatos-cuda-sys/src/rk/glimmer_dflash2.rs`.
//!
//! Grids, block sizes, shared-memory layouts and arithmetic order follow the C++
//! file so results compare bit for bit. Safety: raw pointers, as in the C-ABI host
//! wrappers, which enforce the launch contract.

use crate::common::*;
use cuda_device::{kernel, launch_bounds, thread, warp};
use cuda_host::cuda_module;
use cuda_device::{SharedArray};

pub const H: i32 = 6656;
pub const I_DIM: i32 = 19968;
pub const Q_DIM: i32 = 4096;
pub const D_DIM: i32 = 1024;
pub const V_DIM: i32 = 202048;
pub const G_DIM: i32 = 416;
pub const BLOCK: i32 = 16;
pub const MASK_ID: i32 = 201818;
pub const TOP_K: i32 = 16;
pub const K_WINDOW: i32 = 2048;
pub const ATTN_SPLITS: i32 = 8;
pub const ATTN_SCALE: f32 = 0.08838834764831845;
pub const ROPE_THETA: f32 = 500000.0;
pub const RMS_EPS: f32 = 1e-5;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GdfMatrix {
    pub data: *const u8,
    pub scale: f32,
}

#[inline(always)]
unsafe fn nvfp4_weight_row(row: *const u8, col: i32, gscale: f32) -> f32 {
    unsafe {
        let p = row.add((col >> 6) as usize * 36);
        let s = ((col >> 4) & 3) as usize;
        let e = (col & 15) as usize;
        let byte = *p.add(4 + s * 8 + (e & 7)) as u32;
        let nib = (byte >> if e >= 8 { 4 } else { 0 }) & 15;
        let mag = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][nib as usize & 7];
        let v = mag * ue4m3_to_f32(*p.add(s));
        if nib & 8 != 0 { -v * gscale } else { v * gscale }
    }
}

macro_rules! shared_arr {
    ($name:ident : [$t:ty; $n:expr]) => {{
        static mut $name: SharedArray<$t, { $n }, 16> = SharedArray::UNINIT;
        unsafe { SharedArray::as_raw_mut_ptr(&raw mut $name) }
    }};
}

#[inline(always)]
fn shfl_down_f32(v: f32, d: u32) -> f32 {
    f32::from_bits(warp::shuffle_down_sync(0xffff_ffff, v.to_bits(), d))
}
#[inline(always)]
fn shfl_down_i32(v: i32, d: u32) -> i32 {
    warp::shuffle_down_sync(0xffff_ffff, v as u32, d) as i32
}

#[inline(always)]
fn expf(v: f32) -> f32 { fast_exp(v) }

#[cuda_module]
pub mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_embed_kernel(w_data: *const u8, w_scale: f32, anchors: *const i32, x: *mut f32) {
        unsafe {
            let r = thread::blockIdx_x() as i32;
            let t = tid();
            let lane_t = r % BLOCK;
            let b = r / BLOCK;
            let id = if lane_t == 0 { *anchors.add(b as usize) } else { MASK_ID };
            let row = w_data.add(id as usize * (H as usize / 64) * 36);
            let dst = x.add(r as usize * H as usize);
            let mut i = t;
            while i < H {
                *dst.add(i as usize) = nvfp4_weight_row(row, i, w_scale);
                i += 256;
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_norm_kernel(x: *const f32, w: *const f32, y: *mut f32, k: i32) {
        unsafe {
            let r = thread::blockIdx_x() as i32;
            let t = tid();
            let row = if k != 0 { (r / k) * BLOCK + (r % k) + 1 } else { r };
            let xr = x.add(row as usize * H as usize);
            let yr = y.add(r as usize * H as usize);
            let red = shared_arr!(RED: [f32; 256]);
            let mut v = 0.0f32;
            let mut i = t;
            while i < H {
                let a = *xr.add(i as usize);
                v = a.mul_add(a, v);
                i += 256;
            }
            *red.add(t as usize) = v;
            sync();
            for off in [128, 64, 32, 16, 8, 4, 2, 1] {
                if t < off { *red.add(t as usize) += *red.add((t + off) as usize); }
                sync();
            }
            let inv = 1.0 / (*red * (1.0 / H as f32) + RMS_EPS).sqrt();
            let mut i = t;
            while i < H {
                *yr.add(i as usize) = *xr.add(i as usize) * inv * *w.add(i as usize);
                i += 256;
            }
            let _ = inv;
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_bf16_linear_kernel(w: *const u16, x: *const f32, y: *mut f32, rows: i32, m: i32, n: i32) {
        unsafe {
            let j = thread::blockIdx_x() as i32 * 8 + (tid() >> 5);
            let l = tid() & 31;
            let r = thread::blockIdx_y() as i32;
            if j >= m || r >= rows { return; }
            let wr = w.add(j as usize * n as usize);
            let xr = x.add(r as usize * n as usize);
            let mut acc = 0.0f32;
            let mut i = l;
            while i < n {
                acc = bf16_bits(*wr.add(i as usize) as u32).mul_add(*xr.add(i as usize), acc);
                i += 32;
            }
            acc = warp_sum(acc);
            if l == 0 { *y.add((r as usize * m as usize) + j as usize) = acc; }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_nvfp4_linear_kernel(w_data: *const u8, w_scale: f32, x: *const f32, y: *mut f32, rows: i32, m: i32, n: i32) {
        unsafe {
            let j = thread::blockIdx_x() as i32 * 8 + (tid() >> 5);
            let l = tid() & 31;
            let r = thread::blockIdx_y() as i32;
            if j >= m || r >= rows { return; }
            let wr = w_data.add(j as usize * (n as usize / 64) * 36);
            let xr = x.add(r as usize * n as usize);
            let mut acc = 0.0f32;
            let mut i = l;
            while i < n {
                acc = nvfp4_weight_row(wr, i, w_scale).mul_add(*xr.add(i as usize), acc);
                i += 32;
            }
            acc = warp_sum(acc);
            if l == 0 { *y.add((r as usize * m as usize) + j as usize) = acc; }
        }
    }

    // Conv with Z as F32. post=1 accumulates into y.
    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_conv_kernel(z: *const f32, dyn_: *const f32, base: *const f32, y: *mut f32, post: i32, rows: i32) {
        unsafe {
            let r = thread::blockIdx_x() as i32;
            if r >= rows { return; }
            let dr = dyn_.add(r as usize * (4 * G_DIM) as usize);
            let br = base.add((post * 2 * H) as usize);
            let yr = y.add(r as usize * H as usize);
            let dyn_off = (post * 2 * G_DIM) as usize;
            let has_prev = r % BLOCK != 0;
            let zr = z.add(r as usize * H as usize);
            let zp = if has_prev { zr.sub(H as usize) } else { zr };
            let mut i = tid();
            while i < H {
                let g = (i >> 4) as usize;
                let mut acc = (*br.add(i as usize) + *dr.add(dyn_off + g)) * *zr.add(i as usize);
                if has_prev {
                    acc = (*br.add((H + i) as usize) + *dr.add(dyn_off + G_DIM as usize + g)).mul_add(*zp.add(i as usize), acc);
                }
                if post != 0 { *yr.add(i as usize) += acc; } else { *yr.add(i as usize) = acc; }
                i += 256;
            }
        }
    }

    // Conv with Z as BF16.
    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_conv_kernel_bf16(z: *const u16, dyn_: *const f32, base: *const f32, y: *mut f32, post: i32, rows: i32) {
        unsafe {
            let r = thread::blockIdx_x() as i32;
            if r >= rows { return; }
            let dr = dyn_.add(r as usize * (4 * G_DIM) as usize);
            let br = base.add((post * 2 * H) as usize);
            let yr = y.add(r as usize * H as usize);
            let dyn_off = (post * 2 * G_DIM) as usize;
            let has_prev = r % BLOCK != 0;
            let zr = z.add(r as usize * H as usize);
            let zp = if has_prev { zr.sub(H as usize) } else { zr };
            let mut i = tid();
            while i < H {
                let g = (i >> 4) as usize;
                let mut acc = (*br.add(i as usize) + *dr.add(dyn_off + g)) * bf16_bits(*zr.add(i as usize) as u32);
                if has_prev {
                    acc = (*br.add((H + i) as usize) + *dr.add(dyn_off + G_DIM as usize + g)).mul_add(bf16_bits(*zp.add(i as usize) as u32), acc);
                }
                if post != 0 { *yr.add(i as usize) += acc; } else { *yr.add(i as usize) = acc; }
                i += 256;
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_silu_mul_kernel(g: *mut f32, u: *const f32, n: i64) {
        unsafe {
            let idx = thread::blockIdx_x() as i64 * 256 + tid() as i64;
            if idx < n {
                let gv = *g.add(idx as usize);
                *g.add(idx as usize) = (gv / (1.0 + expf(-gv))) * *u.add(idx as usize);
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_silu_mul_kernel_bf16_to_f32(g_bf16: *const u16, u_bf16: *const u16, out: *mut f32, n: i32) {
        unsafe {
            let i = thread::blockIdx_x() as i32 * 256 + tid();
            if i < n {
                let gv = bf16_bits(*g_bf16.add(i as usize) as u32);
                let uv = bf16_bits(*u_bf16.add(i as usize) as u32);
                *out.add(i as usize) = (gv / (1.0 + expf(-gv))) * uv;
            }
        }
    }

    #[kernel]
    #[launch_bounds(64)]
    pub unsafe fn gdf_qk_norm_rope_kernel(x: *mut f32, norm_w: *const f32, positions: *const i32, heads: i32) {
        unsafe {
            let row = thread::blockIdx_y() as i32;
            let h = thread::blockIdx_x() as i32;
            let t = tid(); // 0..63
            let tr = row % BLOCK;
            let b = row / BLOCK;
            let pos = *positions.add(b as usize) + tr;
            let v = x.add(((row as usize * heads as usize + h as usize) * 128) as usize);
            let mut u = *v.add(t as usize);
            let mut w_ = *v.add((t + 64) as usize);
            let red = shared_arr!(RED: [f32; 64]);
            *red.add(t as usize) = u.mul_add(u, w_.mul_add(w_, 0.0));
            sync();
            for off in [32, 16, 8, 4, 2, 1] {
                if t < off { *red.add(t as usize) += *red.add((t + off) as usize); }
                sync();
            }
            let inv = 1.0 / (*red * (1.0 / 128.0) + RMS_EPS).sqrt();
            u *= inv * *norm_w.add(t as usize);
            w_ *= inv * *norm_w.add((t + 64) as usize);
            let freq = ROPE_THETA.powf(-(t as f32) / 64.0);
            let ang = pos as f32 * freq;
            let sn = ang.sin();
            let cs = ang.cos();
            *v.add(t as usize) = u.mul_add(cs, -(w_ * sn));
            *v.add((t + 64) as usize) = w_.mul_add(cs, u * sn);
        }
    }

    #[kernel]
    #[launch_bounds(64)]
    pub unsafe fn gdf_commit_kv_kernel(k_ptr: *const f32, v_ptr: *const f32, k_norm: *const f32, pairs: *const i32, slot_base: i32, pos_base: i32, keys: *mut u16, values: *mut u16, cap: i32) {
        unsafe {
            let r = thread::blockIdx_y() as i32;
            let h = thread::blockIdx_x() as i32;
            let t = tid();
            let slot = if !pairs.is_null() { *pairs.add((r as usize * 2)) } else { slot_base };
            let pos = if !pairs.is_null() { *pairs.add((r as usize * 2 + 1)) } else { pos_base + r };
            let kv = ((r as usize * 8 + h as usize) * 128) as usize;
            let u0 = *k_ptr.add(kv + t as usize);
            let u1 = *k_ptr.add(kv + t as usize + 64);
            let red = shared_arr!(RED: [f32; 64]);
            *red.add(t as usize) = u0.mul_add(u0, u1.mul_add(u1, 0.0));
            sync();
            for off in [32, 16, 8, 4, 2, 1] {
                if t < off { *red.add(t as usize) += *red.add((t + off) as usize); }
                sync();
            }
            let inv = 1.0 / (*red * (1.0 / 128.0) + RMS_EPS).sqrt();
            let a = u0 * inv * *k_norm.add(t as usize);
            let c = u1 * inv * *k_norm.add((t + 64) as usize);
            let freq = ROPE_THETA.powf(-(t as f32) / 64.0);
            let ang = pos as f32 * freq;
            let sn = ang.sin();
            let cs = ang.cos();
            let cell = pos & (cap - 1);
            let off = (((slot as usize * cap as usize + cell as usize) * 8 + h as usize) * 128) as usize;
            *keys.add(off + t as usize) = f32_to_bf16(a.mul_add(cs, -(c * sn)));
            *keys.add(off + t as usize + 64) = f32_to_bf16(c.mul_add(cs, a * sn));
            *values.add(off + t as usize) = f32_to_bf16(*v_ptr.add(kv + t as usize));
            *values.add(off + t as usize + 64) = f32_to_bf16(*v_ptr.add(kv + t as usize + 64));
        }
    }

    #[kernel]
    #[launch_bounds(512)]
    pub unsafe fn gdf_attn_splitk_bf16_kernel(q: *const f32, k_block: *const f32, v_block: *const f32, keys: *const u16, values: *const u16, positions: *const i32, slot_ids: *const i32, p_acc: *mut f32, p_m: *mut f32, p_l: *mut f32, cap: i32) {
        unsafe {
            let kv_head = thread::blockIdx_x() as i32;
            let split = thread::blockIdx_y() as i32;
            let b = thread::blockIdx_z() as i32;
            let tid_ = tid();
            let warp_ = tid_ >> 5;
            let lane = tid_ & 31;
            let sk = shared_arr!(SK: [u16; 16 * 128]);
            let sv = shared_arr!(SV: [u16; 16 * 128]);
            let slot = if !slot_ids.is_null() { *slot_ids.add(b as usize) } else { b };
            let p = *positions.add(b as usize);
            let grow = b * BLOCK + warp_;
            let mut lo_row = p + warp_ - (K_WINDOW - 1);
            if lo_row < 0 { lo_row = 0; }
            let mut qreg = [[0.0f32; 4]; 4];
            let mut acc = [[0.0f32; 4]; 4];
            let mut mm = [f32::NEG_INFINITY; 4];
            let mut ll = [0.0f32; 4];
            for qi in 0..4 {
                let gh = kv_head * 4 + qi;
                let qp = q.add(((grow as usize * Q_DIM as usize) + gh as usize * 128));
                qreg[qi as usize][0] = *qp.add(lane as usize);
                qreg[qi as usize][1] = *qp.add(lane as usize + 32);
                qreg[qi as usize][2] = *qp.add(lane as usize + 64);
                qreg[qi as usize][3] = *qp.add(lane as usize + 96);
            }
            let lo_union = if p - (K_WINDOW - 1) > 0 { p - (K_WINDOW - 1) } else { 0 };
            let k_end = p + BLOCK;
            let total_k = k_end - lo_union;
            let per_split = (total_k + ATTN_SPLITS - 1) / ATTN_SPLITS;
            let s_lo = lo_union + split * per_split;
            let mut s_hi = s_lo + per_split;
            if s_hi > k_end { s_hi = k_end; }
            let mut kk = s_lo;
            while kk < s_hi {
                let n_t = if s_hi - kk < 16 { s_hi - kk } else { 16 };
                if tid_ < n_t * 16 {
                    let u = (tid_ >> 4) as usize;
                    let d8 = (tid_ & 15) as usize;
                    let pos = kk + u as i32;
                    if pos < p {
                        let cell = pos & (cap - 1);
                        let off = (((slot as usize * cap as usize + cell as usize) * 8 + kv_head as usize) * 128) + (d8 << 3);
                        // uint4 copy: 8 bf16 at a time.
                        let src_k = keys.add(off);
                        let dst_k = sk.add(u * 128 + (d8 << 3));
                        for j in 0..8 { *dst_k.add(j) = *src_k.add(j); }
                        let src_v = values.add(off);
                        let dst_v = sv.add(u * 128 + (d8 << 3));
                        for j in 0..8 { *dst_v.add(j) = *src_v.add(j); }
                    } else {
                        let br = pos - p;
                        let off = ((b as usize * BLOCK as usize + br as usize) * D_DIM as usize) + kv_head as usize * 128 + (d8 << 3);
                        let dk = sk.add(u * 128 + (d8 << 3));
                        let dv = sv.add(u * 128 + (d8 << 3));
                        for j in 0..8 {
                            *dk.add(j) = f32_to_bf16(*k_block.add(off + j));
                            *dv.add(j) = f32_to_bf16(*v_block.add(off + j));
                        }
                    }
                }
                sync();
                let mut u = 0i32;
                while u < 16 {
                    if u >= n_t { break; }
                    let pos = kk + u;
                    if pos < lo_row { u += 1; continue; }
                    let k0 = bf16_bits(*sk.add(u as usize * 128 + lane as usize) as u32);
                    let k1 = bf16_bits(*sk.add(u as usize * 128 + lane as usize + 32) as u32);
                    let k2 = bf16_bits(*sk.add(u as usize * 128 + lane as usize + 64) as u32);
                    let k3 = bf16_bits(*sk.add(u as usize * 128 + lane as usize + 96) as u32);
                    let v0 = bf16_bits(*sv.add(u as usize * 128 + lane as usize) as u32);
                    let v1 = bf16_bits(*sv.add(u as usize * 128 + lane as usize + 32) as u32);
                    let v2 = bf16_bits(*sv.add(u as usize * 128 + lane as usize + 64) as u32);
                    let v3 = bf16_bits(*sv.add(u as usize * 128 + lane as usize + 96) as u32);
                    for qi in 0..4 {
                        let mut dot = 0.0f32;
                        dot = qreg[qi][0].mul_add(k0, dot);
                        dot = qreg[qi][1].mul_add(k1, dot);
                        dot = qreg[qi][2].mul_add(k2, dot);
                        dot = qreg[qi][3].mul_add(k3, dot);
                        dot = warp_sum(dot) * ATTN_SCALE;
                        let next = fmax(mm[qi], dot);
                        let alpha = expf(mm[qi] - next);
                        let beta = expf(dot - next);
                        ll[qi] = ll[qi] * alpha + beta;
                        acc[qi][0] = acc[qi][0].mul_add(alpha, beta * v0);
                        acc[qi][1] = acc[qi][1].mul_add(alpha, beta * v1);
                        acc[qi][2] = acc[qi][2].mul_add(alpha, beta * v2);
                        acc[qi][3] = acc[qi][3].mul_add(alpha, beta * v3);
                        mm[qi] = next;
                    }
                    u += 1;
                }
                sync();
                kk += 16;
            }
            let base_q = (((b as usize * 8 + kv_head as usize) * BLOCK as usize + warp_ as usize) * 4) as usize;
            for qi in 0..4 {
                let slot_idx = (base_q + qi) * ATTN_SPLITS as usize + split as usize;
                let ap = p_acc.add(slot_idx * 128);
                *ap.add(lane as usize) = acc[qi][0];
                *ap.add(lane as usize + 32) = acc[qi][1];
                *ap.add(lane as usize + 64) = acc[qi][2];
                *ap.add(lane as usize + 96) = acc[qi][3];
                if lane == 0 {
                    *p_m.add(slot_idx) = mm[qi];
                    *p_l.add(slot_idx) = ll[qi];
                }
            }
        }
    }

    #[kernel]
    #[launch_bounds(128)]
    pub unsafe fn gdf_attn_splitk_merge_kernel(p_acc: *const f32, p_m: *const f32, p_l: *const f32, out: *mut f32) {
        unsafe {
            let kv_head = thread::blockIdx_x() as i32;
            let row_local = thread::blockIdx_y() as i32;
            let b = thread::blockIdx_z() as i32;
            let t_ = tid();
            let qh = t_ >> 5;
            let lane = t_ & 31;
            let q_idx = ((((b as usize * 8 + kv_head as usize) * BLOCK as usize + row_local as usize) * 4 + qh as usize) * ATTN_SPLITS as usize);
            let mut ms = [0.0f32; ATTN_SPLITS as usize];
            let mut ls = [0.0f32; ATTN_SPLITS as usize];
            let mut m_max = f32::NEG_INFINITY;
            for s in 0..ATTN_SPLITS {
                ms[s as usize] = *p_m.add(q_idx + s as usize);
                ls[s as usize] = *p_l.add(q_idx + s as usize);
                if ls[s as usize] > 0.0 && ms[s as usize] > m_max { m_max = ms[s as usize]; }
            }
            let (mut a0, mut a1, mut a2, mut a3, mut l_tot) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for s in 0..ATTN_SPLITS {
                if ls[s as usize] > 0.0 {
                    let alpha = expf(ms[s as usize] - m_max);
                    l_tot += ls[s as usize] * alpha;
                    let ap = p_acc.add((q_idx + s as usize) * 128);
                    a0 = (*ap.add(lane as usize)).mul_add(alpha, a0);
                    a1 = (*ap.add(lane as usize + 32)).mul_add(alpha, a1);
                    a2 = (*ap.add(lane as usize + 64)).mul_add(alpha, a2);
                    a3 = (*ap.add(lane as usize + 96)).mul_add(alpha, a3);
                }
            }
            let inv_l = if l_tot > 0.0 { 1.0 / l_tot } else { 0.0 };
            let grow = b * BLOCK + row_local;
            let gh = kv_head * 4 + qh;
            let op = out.add(((grow as usize * Q_DIM as usize) + gh as usize * 128));
            *op.add(lane as usize) = a0 * inv_l;
            *op.add(lane as usize + 32) = a1 * inv_l;
            *op.add(lane as usize + 64) = a2 * inv_l;
            *op.add(lane as usize + 96) = a3 * inv_l;
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_extract_top16_chunks_kernel(logits: *const f32, top_vals: *mut f32, top_idx: *mut i32) {
        unsafe {
            let chunk = thread::blockIdx_x() as i32;
            let r = thread::blockIdx_y() as i32;
            let t_ = tid();
            let warp_ = t_ >> 5;
            let lane = t_ & 31;
            let start = chunk * (V_DIM / 32);
            let end = start + V_DIM / 32;
            let mut lv = [f32::NEG_INFINITY; 25];
            let mut li = [V_DIM; 25];
            let mut cnt = 0usize;
            let row = logits.add(r as usize * V_DIM as usize);
            let mut i = start + t_;
            while i < end {
                lv[cnt] = ld(row.add(i as usize));
                li[cnt] = i;
                cnt += 1;
                i += 256;
            }
            let w_val = shared_arr!(WVAL: [f32; 8]);
            let w_idx = shared_arr!(WIDX: [i32; 8]);
            let win_ptr = shared_arr!(WIN: [i32; 1]);
            let out_base = ((r as usize * 32 + chunk as usize) * TOP_K as usize);
            for c in 0..TOP_K {
                let mut a = f32::NEG_INFINITY;
                let mut ix = V_DIM;
                let mut best_j: i32 = -1;
                for j in 0..cnt {
                    if lv[j] > a { a = lv[j]; ix = li[j]; best_j = j as i32; }
                }
                // warp_argmax: shfl_down with tie-break on idx.
                let (mut rv, mut ri) = (a, ix);
                for off in [16u32, 8, 4, 2, 1] {
                    let ov = shfl_down_f32(rv, off);
                    let oi = shfl_down_i32(ri, off);
                    if ov > rv || (ov == rv && oi < ri) { rv = ov; ri = oi; }
                }
                if lane == 0 {
                    *w_val.add(warp_ as usize) = rv;
                    *w_idx.add(warp_ as usize) = ri;
                }
                sync();
                if warp_ == 0 {
                    let (mut bv, mut bi) = if lane < 8 { (*w_val.add(lane as usize), *w_idx.add(lane as usize)) } else { (f32::NEG_INFINITY, V_DIM) };
                    for off in [16u32, 8, 4, 2, 1] {
                        let ov = shfl_down_f32(bv, off);
                        let oi = shfl_down_i32(bi, off);
                        if ov > bv || (ov == bv && oi < bi) { bv = ov; bi = oi; }
                    }
                    if lane == 0 {
                        *top_vals.add(out_base + c as usize) = bv;
                        *top_idx.add(out_base + c as usize) = bi;
                        *win_ptr = bi;
                    }
                }
                sync();
                if best_j >= 0 && ix == *win_ptr { lv[best_j as usize] = f32::NEG_INFINITY; }
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_extract_top16_chunks_kernel_bf16(logits: *const u16, top_vals: *mut f32, top_idx: *mut i32) {
        unsafe {
            let chunk = thread::blockIdx_x() as i32;
            let r = thread::blockIdx_y() as i32;
            let t_ = tid();
            let warp_ = t_ >> 5;
            let lane = t_ & 31;
            let start = chunk * (V_DIM / 32);
            let end = start + V_DIM / 32;
            let mut lv = [f32::NEG_INFINITY; 25];
            let mut li = [V_DIM; 25];
            let mut cnt = 0usize;
            let row = logits.add(r as usize * V_DIM as usize);
            let mut i = start + t_;
            while i < end {
                lv[cnt] = bf16_bits(*row.add(i as usize) as u32);
                li[cnt] = i;
                cnt += 1;
                i += 256;
            }
            let w_val = shared_arr!(WVAL: [f32; 8]);
            let w_idx = shared_arr!(WIDX: [i32; 8]);
            let win_ptr = shared_arr!(WIN: [i32; 1]);
            let out_base = ((r as usize * 32 + chunk as usize) * TOP_K as usize);
            for c in 0..TOP_K {
                let mut a = f32::NEG_INFINITY;
                let mut ix = V_DIM;
                let mut best_j: i32 = -1;
                for j in 0..cnt {
                    if lv[j] > a { a = lv[j]; ix = li[j]; best_j = j as i32; }
                }
                // warp_argmax: shfl_down with tie-break on idx.
                let (mut rv, mut ri) = (a, ix);
                for off in [16u32, 8, 4, 2, 1] {
                    let ov = shfl_down_f32(rv, off);
                    let oi = shfl_down_i32(ri, off);
                    if ov > rv || (ov == rv && oi < ri) { rv = ov; ri = oi; }
                }
                if lane == 0 {
                    *w_val.add(warp_ as usize) = rv;
                    *w_idx.add(warp_ as usize) = ri;
                }
                sync();
                if warp_ == 0 {
                    let (mut bv, mut bi) = if lane < 8 { (*w_val.add(lane as usize), *w_idx.add(lane as usize)) } else { (f32::NEG_INFINITY, V_DIM) };
                    for off in [16u32, 8, 4, 2, 1] {
                        let ov = shfl_down_f32(bv, off);
                        let oi = shfl_down_i32(bi, off);
                        if ov > bv || (ov == bv && oi < bi) { bv = ov; bi = oi; }
                    }
                    if lane == 0 {
                        *top_vals.add(out_base + c as usize) = bv;
                        *top_idx.add(out_base + c as usize) = bi;
                        *win_ptr = bi;
                    }
                }
                sync();
                if best_j >= 0 && ix == *win_ptr { lv[best_j as usize] = f32::NEG_INFINITY; }
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_merge_top16_rows_kernel(top_vals: *const f32, top_idx: *const i32, final_vals: *mut f32, final_idx: *mut i32) {
        unsafe {
            let r = thread::blockIdx_x() as i32;
            let t_ = tid();
            let warp_ = t_ >> 5;
            let lane = t_ & 31;
            let base = r as usize * (32 * TOP_K as usize);
            let mut sv0 = *top_vals.add(base + t_ as usize);
            let mut si0 = *top_idx.add(base + t_ as usize);
            let mut sv1 = *top_vals.add(base + t_ as usize + 256);
            let mut si1 = *top_idx.add(base + t_ as usize + 256);
            let w_val = shared_arr!(WVAL: [f32; 8]);
            let w_idx = shared_arr!(WIDX: [i32; 8]);
            let win_ptr = shared_arr!(WIN: [i32; 1]);
            let out_base = r as usize * TOP_K as usize;
            for c in 0..TOP_K {
                let (mut a, mut ix, mut pick) = (sv0, si0, 0i32);
                if sv1 > a || (sv1 == a && si1 < ix) { a = sv1; ix = si1; pick = 1; }
                let (mut rv, mut ri) = (a, ix);
                for off in [16u32, 8, 4, 2, 1] {
                    let ov = shfl_down_f32(rv, off);
                    let oi = shfl_down_i32(ri, off);
                    if ov > rv || (ov == rv && oi < ri) { rv = ov; ri = oi; }
                }
                if lane == 0 {
                    *w_val.add(warp_ as usize) = rv;
                    *w_idx.add(warp_ as usize) = ri;
                }
                sync();
                if warp_ == 0 {
                    let (mut bv, mut bi) = if lane < 8 { (*w_val.add(lane as usize), *w_idx.add(lane as usize)) } else { (f32::NEG_INFINITY, V_DIM) };
                    for off in [16u32, 8, 4, 2, 1] {
                        let ov = shfl_down_f32(bv, off);
                        let oi = shfl_down_i32(bi, off);
                        if ov > bv || (ov == bv && oi < bi) { bv = ov; bi = oi; }
                    }
                    if lane == 0 {
                        *final_vals.add(out_base + c as usize) = bv;
                        *final_idx.add(out_base + c as usize) = bi;
                        *win_ptr = bi;
                    }
                }
                sync();
                if ix == *win_ptr {
                    if pick == 0 { sv0 = f32::NEG_INFINITY; } else { sv1 = f32::NEG_INFINITY; }
                }
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_rerank_top16_kernel(final_vals: *const f32, final_idx: *const i32, g: *const f32, pred: *const u16, succ: *const u16, anchors: *const i32, ids: *mut i32, k: i32) {
        unsafe {
            let b = thread::blockIdx_x() as i32;
            let t_ = tid();
            let warp_ = t_ >> 5;
            let lane = t_ & 31;
            let w_sum = shared_arr!(WSUM: [f32; 8]);
            let c_val = shared_arr!(CVAL: [f32; TOP_K as usize]);
            let c_idx = shared_arr!(CIDX: [i32; TOP_K as usize]);
            let prev_ptr = shared_arr!(PREV: [i32; 1]);
            if t_ == 0 { *prev_ptr = *anchors.add(b as usize); }
            sync();
            let mut r = b * k;
            while r < (b + 1) * k {
                if t_ < TOP_K {
                    *c_val.add(t_ as usize) = *final_vals.add((r as usize * TOP_K as usize) + t_ as usize);
                    *c_idx.add(t_ as usize) = *final_idx.add((r as usize * TOP_K as usize) + t_ as usize);
                }
                let prev = *prev_ptr;
                let pg = if prev >= 0 && prev < V_DIM {
                    bf16_bits(*pred.add((prev as usize * 256) + t_ as usize) as u32)
                } else { 0.0 } * *g.add((r as usize * 256) + t_ as usize);
                sync();
                let mut best = f32::NEG_INFINITY;
                let mut id = V_DIM;
                for c in 0..TOP_K {
                    let win = *c_idx.add(c as usize);
                    if win == V_DIM { break; }
                    let sv = if win >= 0 && win < V_DIM {
                        bf16_bits(*succ.add((win as usize * 256) + t_ as usize) as u32)
                    } else { 0.0 };
                    let mut s = pg * sv;
                    for off in [16u32, 8, 4, 2, 1] {
                        s += shfl_down_f32(s, off);
                    }
                    if lane == 0 { *w_sum.add(warp_ as usize) = s; }
                    sync();
                    if warp_ == 0 {
                        let mut tot = if lane < 8 { *w_sum.add(lane as usize) } else { 0.0 };
                        for off in [4u32, 2, 1] {
                            tot += shfl_down_f32(tot, off);
                        }
                        if lane == 0 {
                            let score = *c_val.add(c as usize) + tot;
                            if score > best || (score == best && win < id) { best = score; id = win; }
                        }
                    }
                    sync();
                }
                if t_ == 0 {
                    *prev_ptr = id;
                    *ids.add(r as usize) = id;
                }
                sync();
                r += 1;
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_gather_taps_kernel(taps: *const f32, n: i32, token_stride: i32, tap_stride: i32, dst: *mut f32) {
        unsafe {
            let total = n as i64 * 5 * H as i64;
            let mut idx = thread::blockIdx_x() as i64 * 256 + tid() as i64;
            let step = thread::gridDim_x() as i64 * 256;
            while idx < total {
                let row = idx / (5 * H as i64);
                let rem = idx - row * 5 * H as i64;
                let tap = rem / H as i64;
                let i = rem - tap * H as i64;
                *dst.add(idx as usize) = *taps.add((row as usize * token_stride as usize) + (tap as usize * tap_stride as usize) + i as usize);
                idx += step;
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_gather_taps_indexed_kernel(taps: *const f32, src_rows: *const i32, n: i32, token_stride: i32, tap_stride: i32, dst: *mut f32) {
        unsafe {
            let total = n as i64 * 5 * H as i64;
            let mut idx = thread::blockIdx_x() as i64 * 256 + tid() as i64;
            let step = thread::gridDim_x() as i64 * 256;
            while idx < total {
                let r = idx / (5 * H as i64);
                let rem = idx - r * 5 * H as i64;
                let tap = rem / H as i64;
                let i = rem - tap * H as i64;
                let src_row = *src_rows.add(r as usize);
                *dst.add(idx as usize) = *taps.add((src_row as usize * token_stride as usize) + (tap as usize * tap_stride as usize) + i as usize);
                idx += step;
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn gdf_clear_ring_kernel(keys: *mut u16, values: *mut u16, slot: i32, cap: i32, lo: i32, hi: i32) {
        unsafe {
            let span = hi - lo;
            if span <= 0 { return; }
            let n_cells = if span >= cap { cap } else { span };
            let total = n_cells as i64 * D_DIM as i64;
            let mut idx = thread::blockIdx_x() as i64 * 256 + tid() as i64;
            let step = thread::gridDim_x() as i64 * 256;
            while idx < total {
                let c = idx / D_DIM as i64;
                let d = idx - c * D_DIM as i64;
                let cell = if span >= cap { c as i32 } else { ((lo + c as i32) & (cap - 1)) };
                let off = ((slot as usize * cap as usize + cell as usize) * D_DIM as usize) + d as usize;
                *keys.add(off) = 0;
                *values.add(off) = 0;
                idx += step;
            }
        }
    }
}
