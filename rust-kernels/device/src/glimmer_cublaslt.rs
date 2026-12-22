//! Rust port of `cuda/src/glimmer_cublaslt.cu` (strict FP32, no fast-math).
//! Kernel names and argument order/types match the C++ file exactly.
//! Templated C++ kernels become one `#[kernel]` per instantiation:
//! `*_static` = USE_SMEM/STATIC_NEXT, `*_nosmem`/`*_dynamic` = global re-read.
//! `k_lt_nvfp4_gemv` (MAX_M=8, breaks on rows) covers MAX_M 1/2/4/8.

use crate::common::*;
use cuda_device::{DynamicSharedArray, SharedArray, kernel, launch_bounds, ptx_asm, thread, warp};
use cuda_host::cuda_module;

/// Every kernel with a loop here is launched with 256 threads. Reading the block size at run time
/// makes the stride unknown and stops the compiler from unrolling, which cost up to 2x.
const BLOCK: i32 = 256;

/// Repeats a block with a literal index, so register arrays get constant subscripts.
macro_rules! rep {
    (4, $i:ident, $b:expr) => { rep!(@ $i, $b, 0 1 2 3) };
    (8, $i:ident, $b:expr) => { rep!(@ $i, $b, 0 1 2 3 4 5 6 7) };
    (16, $i:ident, $b:expr) => { rep!(@ $i, $b, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15) };
    (@ $i:ident, $b:expr, $($n:literal)+) => {{ $({ let $i: usize = $n; $b })+ }};
}

#[inline(always)]
fn round_up_i32(x: i32, a: i32) -> i32 { ((x + a - 1) / a) * a }

#[inline(always)]
fn scale_offset(mn: i32, kb: i32, sfk_pad: i32) -> usize {
    let num_k_tiles = sfk_pad >> 2;
    let tile_r = mn >> 7;
    let tile_k = kb >> 2;
    let r_in = mn & 127;
    let r_32 = r_in & 31;
    let r_4 = r_in >> 5;
    let k_4 = kb & 3;
    ((tile_r * num_k_tiles + tile_k) as usize * 512 + (r_32 * 16 + r_4 * 4 + k_4) as usize)
}

#[inline(always)]
fn silu(g: f32) -> f32 { g / (1.0 + (-g).exp()) }

#[inline(always)]
fn atomic_max_f32(slot: *mut f32, v: f32) {
    if v > 0.0 {
        unsafe {
            let a = cuda_device::atomic::DeviceAtomicU32::from_ptr(slot as *mut u32);
            a.fetch_max(v.to_bits(), cuda_device::atomic::AtomicOrdering::Relaxed);
        }
    }
}

#[inline(always)]
unsafe fn shfl_down(v: f32, off: u32) -> f32 {
    unsafe { warp::shuffle_down_f32_sync(FULL, v, off) }
}

/// Block-wide amax reduction + single atomicMax (256-thread blocks).
#[inline(always)]
unsafe fn block_reduce_amax(mut m: f32, slot: *mut f32) {
    unsafe {
        let mut off = 16u32;
        while off > 0 { m = fmax(m, shfl_down(m, off)); off >>= 1; }
        static mut SH: SharedArray<f32, { 32 }, 16> = SharedArray::UNINIT;
        let sh: *mut f32 = &raw mut SH as *mut f32;
        let lane = tid() & 31;
        let wid = tid() >> 5;
        if lane == 0 { *sh.add(wid as usize) = m; }
        sync();
        let nwarps = BLOCK >> 5;
        if wid == 0 {
            let mut v = if (lane as i32) < nwarps { *sh.add(lane as usize) } else { 0.0 };
            let mut off = 16u32;
            while off > 0 { v = fmax(v, shfl_down(v, off)); off >>= 1; }
            if lane == 0 { atomic_max_f32(slot, v); }
        }
    }
}

/// Block-wide sum reduction, deterministic ordering (matches lt_block_reduce_sum).
#[inline(always)]
unsafe fn block_reduce_sum(mut v: f32) -> f32 {
    unsafe {
        let mut off = 16u32;
        while off > 0 { v += shfl_down(v, off); off >>= 1; }
        static mut SH: SharedArray<f32, { 32 }, 16> = SharedArray::UNINIT;
        let sh: *mut f32 = &raw mut SH as *mut f32;
        let lane = tid() & 31;
        let wid = tid() >> 5;
        if lane == 0 { *sh.add(wid as usize) = v; }
        sync();
        if wid == 0 {
            let nwarps = BLOCK >> 5;
            let mut total = if (lane as i32) < nwarps { *sh.add(lane as usize) } else { 0.0 };
            let mut off = 16u32;
            while off > 0 { total += shfl_down(total, off); off >>= 1; }
            if lane == 0 { *sh = total; }
        }
        sync();
        *sh
    }
}

#[inline(always)]
fn quant_block_scale(bmax: f32, gscale: f32) -> (u8, f32) {
    if bmax <= 0.0 || gscale <= 0.0 { return (0u8, 0.0f32); }
    let mut sb_f = bmax / (6.0 * gscale);
    let k_min = 1.0f32 / 512.0f32;
    if sb_f < k_min { sb_f = k_min; }
    if sb_f > 448.0 { sb_f = 448.0; }
    let sb = e4m3_encode_hw(sb_f);
    let sb_dec = ue4m3_to_f32(sb);
    let inv = if sb_dec > 0.0 { 1.0 / (sb_dec * gscale) } else { 0.0 };
    (sb, inv)
}

/// Quantize 16 values with an explicit global scale (lt_quant_store16_gscale).
#[inline(always)]
unsafe fn quant_store16_gscale(
    v: &[f32; 16], codes: *mut u8, scales: *mut u8,
    row: i32, kb: i32, k: i32, gscale: f32,
) {
    unsafe {
        let mut bmax = 0.0f32;
        rep!(16, i, bmax = fmax(bmax, v[i].abs()));
        let (sb, inv) = quant_block_scale(bmax, gscale);
        let mut w = [0u32; 2];
        rep!(8, t, {
            let a = fmin(fmax(v[2 * t] * inv, -6.0), 6.0);
            let b = fmin(fmax(v[2 * t + 1] * inv, -6.0), 6.0);
            w[t / 4] |= e2m1x2_encode_hw(a, b) << (8 * (t as u32 & 3));
        });
        let dst = codes.add((row as i64 * (k >> 1) as i64 + ((kb as i64) << 3)) as usize);
        *(dst as *mut U2) = U2 { x: w[0], y: w[1] };
        *scales.add(scale_offset(row, kb, k >> 4)) = sb;
    }
}

#[inline(always)]
unsafe fn quant_store16(
    v: &[f32; 16], codes: *mut u8, scales: *mut u8,
    row: i32, kb: i32, k: i32, amax: f32, gpair: *mut f32, write_gscale: bool,
) {
    let gscale = amax * (1.0f32 / 2688.0f32);
    unsafe { quant_store16_gscale(v, codes, scales, row, kb, k, gscale); }
    if write_gscale && !gpair.is_null() { unsafe { *gpair = gscale; } }
}

#[inline(always)]
unsafe fn unpack_bf16x2(p: u32, out: &mut [f32; 2]) {
    out[0] = f32::from_bits(p << 16);
    out[1] = f32::from_bits(p & 0xffff_0000u32);
}

#[inline(always)]
unsafe fn zero_scale_byte(scales: *mut u8, row: i32, kb: i32, k: i32) {
    unsafe { *scales.add(scale_offset(row, kb, k >> 4)) = 0; }
}

#[inline(always)]
unsafe fn block_sum8(v: f32, red: *mut f32) -> f32 {
    unsafe {
        let mut v = v;
        let mut m = 16u32;
        while m > 0 { v += warp::shuffle_xor_f32_sync(FULL, v, m); m >>= 1; }
        if tid() & 31 == 0 { *red.add((tid() >> 5) as usize) = v; }
        sync();
        let mut total = 0.0f32;
        for i in 0..8 { total += *red.add(i); }
        sync();
        total
    }
}

#[inline(always)]
fn rsqrtf(x: f32) -> f32 {
    let out: f32;
    unsafe {
        ptx_asm!("rsqrt.approx.f32 %0, %1;", out("=f") out, in("f") x, options(register_only));
    }
    out
}

/// FP4x2 byte pair dot over 16 E2M1 values (two bytes each), strict FP32.
#[inline(always)]
fn dot16_e2m1(w0: u32, w1: u32, x0: u32, x1: u32) -> f32 {
    let mut acc = 0.0f32;
    for (w, x) in [(w0, x0), (w0 >> 8, x0 >> 8), (w0 >> 16, x0 >> 16), (w0 >> 24, x0 >> 24),
                   (w1, x1), (w1 >> 8, x1 >> 8), (w1 >> 16, x1 >> 16), (w1 >> 24, x1 >> 24)] {
        let a = e2m1x2(w & 0xff);
        let b = e2m1x2(x & 0xff);
        acc = acc + a.0 * b.0 + a.1 * b.1;
    }
    acc
}

fn rmsnorm_load_and_inv_rms<const USE_SMEM: bool>(
    x: *const f32, row: i32, k: i32, eps: f32, s_x: *mut f32,
) -> f32 {
    unsafe {
        let mut ss = 0.0f32;
        let xr = x.add(row as usize * k as usize);
        let mut j = tid();
        while j < k {
            let v = ld(xr.add(j as usize));
            if USE_SMEM { *s_x.add(j as usize) = v; }
            ss = v.mul_add(v, ss);
            j += BLOCK;
        }
        let total = block_reduce_sum(ss);
        rsqrtf(total * (1.0f32 / k as f32) + eps)
    }
}

fn rmsnorm_quant_loop<const USE_SMEM: bool>(
    x: *const f32, w: *const f32, row: i32, k: i32, eps: f32,
    s_x: *mut f32, codes: *mut u8, scales: *mut u8, gscale: f32,
) {
    let inv_rms = unsafe { rmsnorm_load_and_inv_rms::<USE_SMEM>(x, row, k, eps, s_x) };
    unsafe {
        let xr = x.add(row as usize * k as usize);
        let nkb = k >> 4;
        let mut kb = tid();
        while kb < nkb {
            let mut v = [0.0f32; 16];
            rep!(16, i, {
                let j = ((kb << 4) + i as i32) as usize;
                let xv = if USE_SMEM { *s_x.add(j) } else { ld(xr.add(j)) };
                v[i] = (xv * inv_rms) * ld(w.add(j));
            });
            quant_store16_gscale(&v, codes, scales, row, kb, k, gscale);
            kb += BLOCK;
        }
    }
}

#[cuda_module]
pub mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_reset_pair(g: *mut f32) {
        pdl_wait();
        if thread::blockIdx_x() == 0 && thread::threadIdx_x() == 0 {
            unsafe { *g = 0.0; *g.add(1) = 0.0; }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_alpha(d_alpha: *mut f32, x_gscale_dev: *const f32, w_gscale: f32) {
        pdl_wait();
        if thread::blockIdx_x() == 0 && thread::threadIdx_x() == 0 {
            unsafe { *d_alpha = *x_gscale_dev * w_gscale; }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_amax_f32(x: *const f32, n4: i64, slot: *mut f32) {
        pdl_wait();
        unsafe {
            let mut m = 0.0f32;
            let mut i = thread::blockIdx_x() as i64 * BLOCK as i64 + thread::threadIdx_x() as i64;
            let stride = thread::gridDim_x() as i64 * BLOCK as i64;
            let x4 = x as *const F4;
            while i < n4 {
                let v = ld(x4.add(i as usize));
                m = fmax(m, fmax(fmax(v.x.abs(), v.y.abs()), fmax(v.z.abs(), v.w.abs())));
                i += stride;
            }
            block_reduce_amax(m, slot);
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_quant_f32(
        x: *const f32, codes: *mut u8, scales: *mut u8,
        gpair: *mut f32, rows: i32, k: i32,
    ) {
        pdl_wait();
        unsafe {
            let nkb = k >> 4;
            let rows_pad = round_up_i32(rows, 128);
            let total = rows_pad as i64 * nkb as i64;
            let bi = thread::blockIdx_x() as i64 * BLOCK as i64 + thread::threadIdx_x() as i64;
            if bi >= total { return; }
            let row = (bi / nkb as i64) as i32;
            let kb = (bi % nkb as i64) as i32;
            if row >= rows { zero_scale_byte(scales, row, kb, k); return; }
            let src = x.add(row as usize * k as usize + ((kb as i64) << 4) as usize);
            let a = ld(src as *const F4);
            let b = ld(src.add(4) as *const F4);
            let c = ld(src.add(8) as *const F4);
            let d = ld(src.add(12) as *const F4);
            let v = [a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w];
            let amax = *gpair.add(1);
            quant_store16(&v, codes, scales, row, kb, k, amax, gpair, bi == 0);
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_swiglu_amax_f32(
        gate_up: *const f32, rows: i64, n_ff: i32, slot: *mut f32,
    ) {
        pdl_wait();
        unsafe {
            let cols4 = n_ff >> 2;
            let total4 = rows * cols4 as i64;
            let mut i = thread::blockIdx_x() as i64 * BLOCK as i64 + thread::threadIdx_x() as i64;
            let stride = thread::gridDim_x() as i64 * BLOCK as i64;
            let mut m = 0.0f32;
            while i < total4 {
                let row = i / cols4 as i64;
                let col4 = (i % cols4 as i64) as usize;
                let g = gate_up.add((row * (2 * n_ff) as i64 + (col4 << 2) as i64) as usize);
                let gv = ld(g as *const F4);
                let uv = ld(g.add(n_ff as usize) as *const F4);
                m = fmax(m, (silu(gv.x) * uv.x).abs());
                m = fmax(m, (silu(gv.y) * uv.y).abs());
                m = fmax(m, (silu(gv.z) * uv.z).abs());
                m = fmax(m, (silu(gv.w) * uv.w).abs());
                i += stride;
            }
            block_reduce_amax(m, slot);
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_swiglu_amax_bf16(
        gate_up: *const u16, rows: i64, n_ff: i32, slot: *mut f32,
    ) {
        pdl_wait();
        unsafe {
            let cols4 = n_ff >> 2;
            let total4 = rows * cols4 as i64;
            let mut i = thread::blockIdx_x() as i64 * BLOCK as i64 + thread::threadIdx_x() as i64;
            let stride = thread::gridDim_x() as i64 * BLOCK as i64;
            let mut m = 0.0f32;
            while i < total4 {
                let row = i / cols4 as i64;
                let col4 = (i % cols4 as i64) as usize;
                let gp = gate_up.add((row * (2 * n_ff) as i64 + (col4 << 2) as i64) as usize);
                let gv = ld(gp as *const U2);
                let uv = ld(gp.add(n_ff as usize) as *const U2);
                let mut g2 = [0.0f32; 4];
                let mut u2 = [0.0f32; 4];
                let mut tmp = [0.0f32; 2];
                unpack_bf16x2(gv.x, &mut tmp); g2[0] = tmp[0]; g2[1] = tmp[1];
                unpack_bf16x2(gv.y, &mut tmp); g2[2] = tmp[0]; g2[3] = tmp[1];
                unpack_bf16x2(uv.x, &mut tmp); u2[0] = tmp[0]; u2[1] = tmp[1];
                unpack_bf16x2(uv.y, &mut tmp); u2[2] = tmp[0]; u2[3] = tmp[1];
                for j in 0..4 { m = fmax(m, (silu(g2[j]) * u2[j]).abs()); }
                i += stride;
            }
            block_reduce_amax(m, slot);
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_swiglu_quant_f32(
        gate_up: *const f32, codes: *mut u8, scales: *mut u8,
        gpair: *mut f32, rows: i32, n_ff: i32,
    ) {
        pdl_wait();
        unsafe {
            let nkb = n_ff >> 4;
            let rows_pad = round_up_i32(rows, 128);
            let total = rows_pad as i64 * nkb as i64;
            let bi = thread::blockIdx_x() as i64 * BLOCK as i64 + thread::threadIdx_x() as i64;
            if bi >= total { return; }
            let row = (bi / nkb as i64) as i32;
            let kb = (bi % nkb as i64) as i32;
            if row >= rows { zero_scale_byte(scales, row, kb, n_ff); return; }
            let g = gate_up.add(row as usize * (2 * n_ff) as usize + ((kb as i64) << 4) as usize);
            let u = g.add(n_ff as usize);
            let ga = ld(g as *const F4);
            let gb = ld(g.add(4) as *const F4);
            let gc = ld(g.add(8) as *const F4);
            let gd = ld(g.add(12) as *const F4);
            let ua = ld(u as *const F4);
            let ub = ld(u.add(4) as *const F4);
            let uc = ld(u.add(8) as *const F4);
            let ud = ld(u.add(12) as *const F4);
            let v = [
                silu(ga.x) * ua.x, silu(ga.y) * ua.y, silu(ga.z) * ua.z, silu(ga.w) * ua.w,
                silu(gb.x) * ub.x, silu(gb.y) * ub.y, silu(gb.z) * ub.z, silu(gb.w) * ub.w,
                silu(gc.x) * uc.x, silu(gc.y) * uc.y, silu(gc.z) * uc.z, silu(gc.w) * uc.w,
                silu(gd.x) * ud.x, silu(gd.y) * ud.y, silu(gd.z) * ud.z, silu(gd.w) * ud.w,
            ];
            let amax = *gpair.add(1);
            quant_store16(&v, codes, scales, row, kb, n_ff, amax, gpair, bi == 0);
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_swiglu_quant_bf16(
        gate_up: *const u16, codes: *mut u8, scales: *mut u8,
        gpair: *mut f32, rows: i32, n_ff: i32,
    ) {
        pdl_wait();
        unsafe {
            let nkb = n_ff >> 4;
            let rows_pad = round_up_i32(rows, 128);
            let total = rows_pad as i64 * nkb as i64;
            let bi = thread::blockIdx_x() as i64 * BLOCK as i64 + thread::threadIdx_x() as i64;
            if bi >= total { return; }
            let row = (bi / nkb as i64) as i32;
            let kb = (bi % nkb as i64) as i32;
            if row >= rows { zero_scale_byte(scales, row, kb, n_ff); return; }
            let g = gate_up.add(row as usize * (2 * n_ff) as usize + ((kb as i64) << 4) as usize);
            let u = g.add(n_ff as usize);
            let ga = ld(g as *const U4);
            let gb = ld(g.add(8) as *const U4);
            let ua = ld(u as *const U4);
            let ub = ld(u.add(8) as *const U4);
            let gwords = [ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w];
            let uwords = [ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w];
            let mut v = [0.0f32; 16];
            for i in 0..8 {
                let mut t = [0.0f32; 2];
                unpack_bf16x2(gwords[i], &mut t); let (g0, g1) = (t[0], t[1]);
                unpack_bf16x2(uwords[i], &mut t); let (u0, u1) = (t[0], t[1]);
                v[2 * i] = silu(g0) * u0;
                v[2 * i + 1] = silu(g1) * u1;
            }
            let amax = *gpair.add(1);
            quant_store16(&v, codes, scales, row, kb, n_ff, amax, gpair, bi == 0);
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_swiglu_quant_bf16_static(
        gate_up: *const u16, codes: *mut u8, scales: *mut u8,
        gpair: *mut f32, gscale: f32, rows: i32, n_ff: i32,
    ) {
        pdl_wait();
        unsafe {
            let nkb = n_ff >> 4;
            let rows_pad = round_up_i32(rows, 128);
            let total = rows_pad as i64 * nkb as i64;
            let bi = thread::blockIdx_x() as i64 * BLOCK as i64 + thread::threadIdx_x() as i64;
            if bi >= total { return; }
            let row = (bi / nkb as i64) as i32;
            let kb = (bi % nkb as i64) as i32;
            if row >= rows { zero_scale_byte(scales, row, kb, n_ff); return; }
            let g = gate_up.add(row as usize * (2 * n_ff) as usize + ((kb as i64) << 4) as usize);
            let u = g.add(n_ff as usize);
            let ga = ld(g as *const U4);
            let gb = ld(g.add(8) as *const U4);
            let ua = ld(u as *const U4);
            let ub = ld(u.add(8) as *const U4);
            let gwords = [ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w];
            let uwords = [ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w];
            let mut v = [0.0f32; 16];
            for i in 0..8 {
                let mut t = [0.0f32; 2];
                unpack_bf16x2(gwords[i], &mut t); let (g0, g1) = (t[0], t[1]);
                unpack_bf16x2(uwords[i], &mut t); let (u0, u1) = (t[0], t[1]);
                v[2 * i] = silu(g0) * u0;
                v[2 * i + 1] = silu(g1) * u1;
            }
            quant_store16_gscale(&v, codes, scales, row, kb, n_ff, gscale);
            if bi == 0 { *gpair = gscale; *gpair.add(1) = 0.0; }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_rmsnorm_quant_f32_static(
        x: *const f32, w: *const f32, eps: f32, gscale: f32,
        codes: *mut u8, scales: *mut u8, gpair: *mut f32,
        rows: i32, k: i32,
    ) {
        pdl_wait();
        unsafe {
            let row = thread::blockIdx_x() as i32;
            if row >= thread::gridDim_x() as i32 { return; }
            if row >= rows {
                let mut kb = tid();
                while kb < (k >> 4) { zero_scale_byte(scales, row, kb, k); kb += BLOCK; }
                return;
            }
            let sh: *mut f32 = DynamicSharedArray::<f32>::get();
            rmsnorm_quant_loop::<true>(x, w, row, k, eps, sh, codes, scales, gscale);
            if row == 0 && tid() == 0 { *gpair = gscale; *gpair.add(1) = 0.0; }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_rmsnorm_quant_f32_static_nosmem(
        x: *const f32, w: *const f32, eps: f32, gscale: f32,
        codes: *mut u8, scales: *mut u8, gpair: *mut f32,
        rows: i32, k: i32,
    ) {
        pdl_wait();
        unsafe {
            let row = thread::blockIdx_x() as i32;
            if row >= thread::gridDim_x() as i32 { return; }
            if row >= rows {
                let mut kb = tid();
                while kb < (k >> 4) { zero_scale_byte(scales, row, kb, k); kb += BLOCK; }
                return;
            }
            rmsnorm_quant_loop::<false>(x, w, row, k, eps, std::ptr::null_mut(), codes, scales, gscale);
            if row == 0 && tid() == 0 { *gpair = gscale; *gpair.add(1) = 0.0; }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_rmsnorm_amax_f32(
        x: *const f32, w: *const f32, eps: f32,
        x_norm: *mut f32, amax_slot: *mut f32,
        rows: i32, k: i32,
    ) {
        pdl_wait();
        unsafe {
            let row = thread::blockIdx_x() as i32;
            if row >= rows { return; }
            let sh: *mut f32 = DynamicSharedArray::<f32>::get();
            let inv_rms = rmsnorm_load_and_inv_rms::<true>(x, row, k, eps, sh);
            let xr = x.add(row as usize * k as usize);
            let yr = x_norm.add(row as usize * k as usize);
            let mut local_max = 0.0f32;
            let mut j = tid();
            while j < k {
                let y = (*sh.add(j as usize) * inv_rms) * ld(w.add(j as usize));
                *yr.add(j as usize) = y;
                local_max = fmax(local_max, y.abs());
                j += BLOCK;
            }
            block_reduce_amax(local_max, amax_slot);
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_rmsnorm_amax_f32_nosmem(
        x: *const f32, w: *const f32, eps: f32,
        x_norm: *mut f32, amax_slot: *mut f32,
        rows: i32, k: i32,
    ) {
        pdl_wait();
        unsafe {
            let row = thread::blockIdx_x() as i32;
            if row >= rows { return; }
            let inv_rms = rmsnorm_load_and_inv_rms::<false>(x, row, k, eps, std::ptr::null_mut());
            let xr = x.add(row as usize * k as usize);
            let yr = x_norm.add(row as usize * k as usize);
            let mut local_max = 0.0f32;
            let mut j = tid();
            while j < k {
                let y = (ld(xr.add(j as usize)) * inv_rms) * ld(w.add(j as usize));
                *yr.add(j as usize) = y;
                local_max = fmax(local_max, y.abs());
                j += BLOCK;
            }
            block_reduce_amax(local_max, amax_slot);
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_convert_weight(
        src36: *const u8, codes: *mut u8, scales: *mut u8,
        out_dim: i32, in_dim: i32,
    ) {
        pdl_wait();
        unsafe {
            let nblk_row = in_dim >> 6;
            let nblk = out_dim as i64 * nblk_row as i64;
            let bi = thread::blockIdx_x() as i64 * BLOCK as i64 + thread::threadIdx_x() as i64;
            if bi >= nblk { return; }
            let row = (bi / nblk_row as i64) as i32;
            let blk = (bi % nblk_row as i64) as i32;
            let p = src36.add(bi as usize * 36);
            let mut out8 = [0u8; 32];
            for sb in 0..4usize {
                let q = p.add(4 + 8 * sb);
                for t in 0..4usize { out8[8 * sb + t] = (*q.add(2 * t) & 0xf) | ((*q.add(2 * t + 1) & 0xf) << 4); }
                for t in 0..4usize { out8[8 * sb + 4 + t] = ((*q.add(2 * t) >> 4) as u8) | (((*q.add(2 * t + 1) >> 4) as u8) << 4); }
            }
            let dst = codes.add((row as i64 * (in_dim >> 1) as i64 + ((blk as i64) << 5)) as usize);
            let u32_of = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            *(dst as *mut U4) = U4 { x: u32_of(&out8[0..4]), y: u32_of(&out8[4..8]), z: u32_of(&out8[8..12]), w: u32_of(&out8[12..16]) };
            *(dst.add(16) as *mut U4) = U4 { x: u32_of(&out8[16..20]), y: u32_of(&out8[20..24]), z: u32_of(&out8[24..28]), w: u32_of(&out8[28..32]) };
            let kb0 = blk << 2;
            let soff = scale_offset(row, kb0, in_dim >> 4);
            *(scales.add(soff) as *mut u32) = u32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)]);
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_copy_bytes(src: *const u8, dst: *mut u8, nbytes: i64) {
        pdl_wait();
        unsafe {
            let n16 = nbytes >> 4;
            let i = thread::blockIdx_x() as i64 * BLOCK as i64 + thread::threadIdx_x() as i64;
            if i < n16 { *((dst as *mut U4).add(i as usize)) = ld((src as *const U4).add(i as usize)); }
            else if i == n16 { for j in (n16 << 4)..nbytes { *dst.add(j as usize) = *src.add(j as usize); } }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_bf16_to_f32(src: *const u16, dst: *mut f32, n: i64) {
        pdl_wait();
        unsafe {
            let n4 = n >> 2;
            let i = thread::blockIdx_x() as i64 * BLOCK as i64 + thread::threadIdx_x() as i64;
            if i < n4 {
                let v = ld((src as *const U2).add(i as usize));
                *((dst as *mut F4).add(i as usize)) = f4(
                    f32::from_bits((v.x & 0xffff) << 16),
                    f32::from_bits(v.x & 0xffff_0000u32),
                    f32::from_bits((v.y & 0xffff) << 16),
                    f32::from_bits(v.y & 0xffff_0000u32),
                );
            } else if i == n4 {
                for j in (n4 << 2)..n { *dst.add(j as usize) = f32::from_bits((*src.add(j as usize) as u32) << 16); }
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_f32_to_bf16(src: *const f32, dst: *mut u16, n: i64) {
        pdl_wait();
        unsafe {
            let n4 = n >> 2;
            let i = thread::blockIdx_x() as i64 * BLOCK as i64 + thread::threadIdx_x() as i64;
            if i < n4 {
                let v = ld((src as *const F4).add(i as usize));
                let o = U2 {
                    x: f32_to_bf16(v.x) as u32 | ((f32_to_bf16(v.y) as u32) << 16),
                    y: f32_to_bf16(v.z) as u32 | ((f32_to_bf16(v.w) as u32) << 16),
                };
                *((dst as *mut U2).add(i as usize)) = o;
            } else if i == n4 {
                for j in (n4 << 2)..n { *dst.add(j as usize) = f32_to_bf16(*src.add(j as usize)); }
            }
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    pub unsafe fn k_lt_pad_x_codes(src: *const u8, dst: *mut u8, src_bytes: i64, total_bytes: i64) {
        pdl_wait();
        unsafe {
            let n16 = total_bytes >> 4;
            let i = thread::blockIdx_x() as i64 * BLOCK as i64 + thread::threadIdx_x() as i64;
            if i < n16 {
                let v = if (i << 4) < src_bytes { ld((src as *const U4).add(i as usize)) } else { U4 { x: 0, y: 0, z: 0, w: 0 } };
                *((dst as *mut U4).add(i as usize)) = v;
            } else if i == n16 {
                for j in (n16 << 4)..total_bytes { *dst.add(j as usize) = if j < src_bytes { *src.add(j as usize) } else { 0 }; }
            }
        }
    }

    // ---- post_add_rmsnorm_quant_bf16: one block per row, dynamic SMEM, strict FP32 ----

    macro_rules! post_add_kernel {
        ($name:ident, $static_next:literal) => {
            #[kernel]
            #[launch_bounds(256)]
            pub unsafe fn $name(
                sublayer_bf16: *const u16,
                post_norm_w: *const f32,
                ablate_v: *const f32,
                ablate_s: *const f32,
                ablate_rank: i32,
                post_eps: f32,
                residual: *mut f32,
                next_norm_w: *const f32,
                next_eps: f32,
                gscale: f32,
                x_norm: *mut f32,
                codes: *mut u8,
                scales: *mut u8,
                gpair: *mut f32,
                rows: i32,
                k: i32,
            ) {
                pdl_wait();
                unsafe {
                    let row = thread::blockIdx_x() as i32;
                    let t = tid();
                    let nkb = k >> 4;
                    if row >= rows {
                        if $static_next {
                            let mut kb = t;
                            while kb < nkb { zero_scale_byte(scales, row, kb, k); kb += 256; }
                        }
                        return;
                    }
                    let src = sublayer_bf16.add(row as usize * k as usize);
                    let sh: *mut f32 = DynamicSharedArray::<f32>::get();
                    let sm = sh as *mut F4;
                    let mut ss = 0.0f32;
                    let n4 = k >> 2;
                    let mut i = t;
                    while i < n4 {
                        let raw = ld((src as *const U2).add(i as usize));
                        let v = f4(
                            f32::from_bits((raw.x & 0xffff) << 16),
                            f32::from_bits(raw.x & 0xffff_0000u32),
                            f32::from_bits((raw.y & 0xffff) << 16),
                            f32::from_bits(raw.y & 0xffff_0000u32),
                        );
                        *sm.add(i as usize) = v;
                        ss = v.x.mul_add(v.x, ss);
                        ss = v.y.mul_add(v.y, ss);
                        ss = v.z.mul_add(v.z, ss);
                        ss = v.w.mul_add(v.w, ss);
                        i += 256;
                    }
                    static mut RED: SharedArray<f32, { 8 }, 16> = SharedArray::UNINIT;
                    let red: *mut f32 = &raw mut RED as *mut f32;
                    for r in 0..ablate_rank {
                        let v4 = ablate_v.add(r as usize * k as usize) as *const F4;
                        let mut d = 0.0f32;
                        let mut i = t;
                        while i < n4 {
                            let a = *sm.add(i as usize);
                            let b = ld(v4.add(i as usize));
                            d = a.x.mul_add(b.x, a.y.mul_add(b.y, a.z.mul_add(b.z, a.w.mul_add(b.w, d))));
                            i += 256;
                        }
                        let dot = block_sum8(d, red);
                        let s = ld(ablate_s.add(r as usize)) * dot;
                        ss = 0.0f32;
                        let mut i = t;
                        while i < n4 {
                            let a = *sm.add(i as usize);
                            let b = ld(v4.add(i as usize));
                            let y = f4(a.x - s * b.x, a.y - s * b.y, a.z - s * b.z, a.w - s * b.w);
                            *sm.add(i as usize) = y;
                            ss = y.x.mul_add(y.x, ss);
                            ss = y.y.mul_add(y.y, ss);
                            ss = y.z.mul_add(y.z, ss);
                            ss = y.w.mul_add(y.w, ss);
                            i += 256;
                        }
                    }
                    let total = block_sum8(ss, red);
                    let inv = 1.0f32 / (total / k as f32 + post_eps).sqrt();
                    let res = residual.add(row as usize * k as usize);
                    let w4 = post_norm_w as *const F4;
                    let mut i = t;
                    while i < n4 {
                        let a = *sm.add(i as usize);
                        let wv = ld(w4.add(i as usize));
                        let mut rv = *(res.add((i as usize) << 2) as *const F4);
                        rv.x += a.x * inv * wv.x;
                        rv.y += a.y * inv * wv.y;
                        rv.z += a.z * inv * wv.z;
                        rv.w += a.w * inv * wv.w;
                        *(res.add((i as usize) << 2) as *mut F4) = rv;
                        *sm.add(i as usize) = rv;
                        i += 256;
                    }
                    sync();
                    let mut ss2 = 0.0f32;
                    let mut j = t;
                    while j < k { let v = *sh.add(j as usize); ss2 = v.mul_add(v, ss2); j += 256; }
                    let ss2 = block_reduce_sum(ss2);
                    let inv_next = rsqrtf(ss2 * (1.0f32 / k as f32) + next_eps);
                    if $static_next {
                        let mut kb = t;
                        while kb < nkb {
                            let mut v = [0.0f32; 16];
                            rep!(16, i, { let j = ((kb << 4) + i as i32) as usize; v[i] = (*sh.add(j) * inv_next) * ld(next_norm_w.add(j)); });
                            quant_store16_gscale(&v, codes, scales, row, kb, k, gscale);
                            kb += 256;
                        }
                        if row == 0 && t == 0 { *gpair = gscale; *gpair.add(1) = 0.0; }
                    } else {
                        let yr = x_norm.add(row as usize * k as usize);
                        let mut local_max = 0.0f32;
                        let mut j = t;
                        while j < k {
                            let y = (*sh.add(j as usize) * inv_next) * ld(next_norm_w.add(j as usize));
                            *yr.add(j as usize) = y;
                            local_max = fmax(local_max, y.abs());
                            j += 256;
                        }
                        block_reduce_amax(local_max, gpair.add(1));
                    }
                }
                pdl_launch_dependents();
            }
        };
    }
    post_add_kernel!(k_lt_post_add_rmsnorm_quant_bf16_static, true);
    post_add_kernel!(k_lt_post_add_rmsnorm_quant_bf16_dynamic, false);

    macro_rules! gemv_kernel {
        ($name:ident, $out_bf16:literal) => {
            #[kernel]
            #[launch_bounds(128)]
            pub unsafe fn $name(
                w_codes: *const u8,
                w_scales: *const u8,
                w_gscale: f32,
                x_codes: *const u8,
                x_scales: *const u8,
                x_gscale_dev: *const f32,
                out_ptr: *mut u8,
                rows: i32,
                out_dim: i32,
                in_dim: i32,
            ) {
                pdl_wait();
                unsafe {
                    let warp_id = (tid() >> 5) as i32;
                    let lane = (tid() & 31) as i32;
                    let n = thread::blockIdx_x() as i32 * 4 + warp_id;
                    if n < out_dim {
                        let k_bytes = in_dim >> 1;
                        let num_k_tiles = in_dim >> 6;
                        let w_row = w_codes.add(n as usize * k_bytes as usize);
                        let w_tile_r = n >> 7;
                        let w_r_in = n & 127;
                        let w_r_off = (w_r_in & 31) * 16 + (w_r_in >> 5) * 4;
                        let w_sc_row_base = w_tile_r as usize * num_k_tiles as usize * 512 + w_r_off as usize;
                        let mut acc = [0.0f32; 8];
                        let mut tk = lane;
                        while tk < num_k_tiles {
                            let code_off = (tk as usize) << 5;
                            let w0 = ld(w_row.add(code_off) as *const U4);
                            let w1 = ld(w_row.add(code_off + 16) as *const U4);
                            let w_sc4 = ld(w_scales.add(w_sc_row_base + tk as usize * 512) as *const u32);
                            let ws0 = ue4m3_to_f32((w_sc4 & 0xff) as u8);
                            let ws1 = ue4m3_to_f32(((w_sc4 >> 8) & 0xff) as u8);
                            let ws2 = ue4m3_to_f32(((w_sc4 >> 16) & 0xff) as u8);
                            let ws3 = ue4m3_to_f32(((w_sc4 >> 24) & 0xff) as u8);
                            let x_tk_base = tk as usize * 512;
                            for m in 0..8usize {
                                if m as i32 >= rows { break; }
                                let x_row = x_codes.add(m * k_bytes as usize + code_off);
                                let x0 = ld(x_row as *const U4);
                                let x1 = ld(x_row.add(16) as *const U4);
                                let x_r_off = (m & 31) * 16 + (m >> 5) * 4;
                                let x_sc4 = ld(x_scales.add(x_tk_base + x_r_off) as *const u32);
                                let xs0 = ue4m3_to_f32((x_sc4 & 0xff) as u8);
                                let xs1 = ue4m3_to_f32(((x_sc4 >> 8) & 0xff) as u8);
                                let xs2 = ue4m3_to_f32(((x_sc4 >> 16) & 0xff) as u8);
                                let xs3 = ue4m3_to_f32(((x_sc4 >> 24) & 0xff) as u8);
                                let mut sum = 0.0f32;
                                sum = dot16_e2m1(w0.x, w0.y, x0.x, x0.y).mul_add(ws0 * xs0, sum);
                                sum = dot16_e2m1(w0.z, w0.w, x0.z, x0.w).mul_add(ws1 * xs1, sum);
                                sum = dot16_e2m1(w1.x, w1.y, x1.x, x1.y).mul_add(ws2 * xs2, sum);
                                sum = dot16_e2m1(w1.z, w1.w, x1.z, x1.w).mul_add(ws3 * xs3, sum);
                                acc[m] += sum;
                            }
                            tk += 32;
                        }
                        let alpha = *x_gscale_dev * w_gscale;
                        for m in 0..8usize {
                            if m as i32 >= rows { break; }
                            let mut v = acc[m];
                            let mut off = 16u32;
                            while off > 0 { v += shfl_down(v, off); off >>= 1; }
                            if lane == 0 {
                                let val = v * alpha;
                                let dst_idx = m * out_dim as usize + n as usize;
                                if $out_bf16 {
                                    *(out_ptr.add(dst_idx << 1) as *mut u16) = f32_to_bf16(val);
                                } else {
                                    *(out_ptr.add(dst_idx << 2) as *mut f32) = val;
                                }
                            }
                        }
                    }
                }
                pdl_launch_dependents();
            }
        };
    }
    gemv_kernel!(k_lt_nvfp4_gemv, false);
    gemv_kernel!(k_lt_nvfp4_gemv_bf16, true);
}
