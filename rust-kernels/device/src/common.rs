//! Device primitives shared by every ported kernel.
//!
//! Each helper mirrors the CUDA C++ helper it replaces operation for operation. FMA is always
//! spelled `mul_add` where the C++ says `fmaf`, so parity does not depend on contraction.

use cuda_device::{convert, grid, ptx_asm, thread, warp};

pub const FULL: u32 = 0xffff_ffff;
pub const NEG_INF: f32 = f32::NEG_INFINITY;

/// 16-byte aligned `float4`, so loads and stores lower to one 128-bit access.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct F4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct U4 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub w: u32,
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct U2 {
    pub x: u32,
    pub y: u32,
}

pub const F4_ZERO: F4 = F4 { x: 0.0, y: 0.0, z: 0.0, w: 0.0 };

#[inline(always)]
pub fn f4(x: f32, y: f32, z: f32, w: f32) -> F4 {
    F4 { x, y, z, w }
}

/// `fmaf(v, v, ss)` over the four lanes, in x, y, z, w order.
#[inline(always)]
pub fn sumsq4(v: F4, ss: f32) -> f32 {
    let ss = v.x.mul_add(v.x, ss);
    let ss = v.y.mul_add(v.y, ss);
    let ss = v.z.mul_add(v.z, ss);
    v.w.mul_add(v.w, ss)
}

#[inline(always)]
pub fn tid() -> i32 {
    thread::threadIdx_x() as i32
}

#[inline(always)]
pub fn sync() {
    thread::sync_threads();
}

#[inline(always)]
pub fn is_aligned16<T>(p: *const T) -> bool {
    (p as usize) & 15 == 0
}

/// Repeats a block with a literal index, so every array access has a constant subscript. Left to
/// the optimizer, larger loops stay partly rolled and register arrays move to local memory.
macro_rules! rep {
    (2, $i:ident, $b:expr) => { rep!(@ $i, $b, 0 1) };
    (4, $i:ident, $b:expr) => { rep!(@ $i, $b, 0 1 2 3) };
    (8, $i:ident, $b:expr) => { rep!(@ $i, $b, 0 1 2 3 4 5 6 7) };
    (16, $i:ident, $b:expr) => { rep!(@ $i, $b, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15) };
    (25, $i:ident, $b:expr) => {
        rep!(@ $i, $b, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24)
    };
    (@ $i:ident, $b:expr, $($n:literal)+) => {{ $({ let $i: usize = $n; $b })+ }};
}
pub(crate) use rep;

// ---- Read-only loads -----------------------------------------------------------------------

/// Types with a non-coherent (`ld.global.nc`) load.
pub trait ReadOnly: Copy {
    /// # Safety
    /// `p` must be a valid, naturally aligned global address that nothing writes while this
    /// kernel runs.
    unsafe fn ld(p: *const Self) -> Self;
}

/// Loads read-only global memory through the texture-path cache.
///
/// nvcc infers this for `const T* __restrict__`; cuda-oxide emits plain coherent loads, which
/// cost up to 60% on attention. The asm keeps its default side-effect ordering so LLVM cannot
/// move a load above `pdl_wait` or a barrier.
///
/// # Safety
/// See [`ReadOnly::ld`].
#[inline(always)]
pub unsafe fn ld<T: ReadOnly>(p: *const T) -> T {
    unsafe { T::ld(p) }
}

macro_rules! read_only_scalar {
    ($($t:ty, $reg:literal, $asm:literal;)+) => {$(
        impl ReadOnly for $t {
            #[inline(always)]
            unsafe fn ld(p: *const Self) -> Self {
                let v: $t;
                unsafe { ptx_asm!($asm, out($reg) v, in("l") p as u64) };
                v
            }
        }
    )+};
}
read_only_scalar! {
    f32, "=f", "ld.global.nc.f32 %0, [%1];";
    u32, "=r", "ld.global.nc.u32 %0, [%1];";
    i32, "=r", "ld.global.nc.s32 %0, [%1];";
    u64, "=l", "ld.global.nc.u64 %0, [%1];";
    u16, "=h", "ld.global.nc.u16 %0, [%1];";
}

impl ReadOnly for u8 {
    #[inline(always)]
    unsafe fn ld(p: *const Self) -> Self {
        let v: u16;
        unsafe { ptx_asm!("ld.global.nc.u8 %0, [%1];", out("=h") v, in("l") p as u64) };
        v as u8
    }
}

impl ReadOnly for U2 {
    #[inline(always)]
    unsafe fn ld(p: *const Self) -> Self {
        let x: u32;
        let y: u32;
        unsafe {
            ptx_asm!("ld.global.nc.v2.u32 {%0, %1}, [%2];", out("=r") x, out("=r") y, in("l") p as u64)
        };
        U2 { x, y }
    }
}

macro_rules! read_only_quad {
    ($t:ident, $e:ty, $reg:literal, $asm:literal) => {
        impl ReadOnly for $t {
            #[inline(always)]
            unsafe fn ld(p: *const Self) -> Self {
                let x: $e;
                let y: $e;
                let z: $e;
                let w: $e;
                unsafe {
                    ptx_asm!($asm, out($reg) x, out($reg) y, out($reg) z, out($reg) w, in("l") p as u64)
                };
                $t { x, y, z, w }
            }
        }
    };
}
read_only_quad!(F4, f32, "=f", "ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];");
read_only_quad!(U4, u32, "=r", "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];");

// ---- Programmatic dependent launch ---------------------------------------------------------

/// Waits for the producer grid. Must precede every read of producer-written memory.
#[inline(always)]
pub fn pdl_wait() {
    // SAFETY: every kernel calls this once, before touching dependent memory.
    unsafe { grid::dependency::wait() }
}

/// Lets a dependent grid start on free SMs. It still waits before reading our output.
#[inline(always)]
pub fn pdl_launch_dependents() {
    // SAFETY: dependents synchronize through their own `pdl_wait`.
    unsafe { grid::dependency::trigger_dependents() }
}

// ---- Reductions ----------------------------------------------------------------------------

#[inline(always)]
pub fn shfl_xor(v: f32, m: u32) -> f32 {
    warp::shuffle_xor_f32_sync(FULL, v, m)
}

#[inline(always)]
pub fn shfl_xor_i32(v: i32, m: u32) -> i32 {
    warp::shuffle_xor_sync(FULL, v as u32, m) as i32
}

#[inline(always)]
pub fn warp_sum(mut v: f32) -> f32 {
    v += shfl_xor(v, 16);
    v += shfl_xor(v, 8);
    v += shfl_xor(v, 4);
    v += shfl_xor(v, 2);
    v += shfl_xor(v, 1);
    v
}

/// Lanes 0..15 and 16..31 reduce independently. An xor below 16 never leaves its half.
#[inline(always)]
pub fn warp_sum16(mut v: f32) -> f32 {
    v += shfl_xor(v, 8);
    v += shfl_xor(v, 4);
    v += shfl_xor(v, 2);
    v += shfl_xor(v, 1);
    v
}

/// Reduces inside each 8-lane quarter of the warp.
#[inline(always)]
pub fn quarter_sum(mut v: f32) -> f32 {
    v += shfl_xor(v, 4);
    v += shfl_xor(v, 2);
    v += shfl_xor(v, 1);
    v
}

/// Block sum over `NWARPS` full warps, staged through `red`.
///
/// # Safety
/// `red` must point to `NWARPS` block-shared floats, and all block threads must call this.
#[inline(always)]
pub unsafe fn block_sum<const NWARPS: usize>(v: f32, red: *mut f32, tid: i32) -> f32 {
    let v = warp_sum(v);
    unsafe {
        if tid & 31 == 0 {
            *red.add((tid >> 5) as usize) = v;
        }
        sync();
        let mut total = 0.0f32;
        let mut i = 0;
        while i < NWARPS {
            total += *red.add(i);
            i += 1;
        }
        sync();
        total
    }
}

/// A product that is always rounded on its own.
///
/// cuda-oxide contracts `a * b + c` more eagerly than nvcc (it fuses across a shuffle that also
/// reads the product). Use this where the C++ kernel rounds the product first; an explicit `.rn`
/// multiply is never contracted.
#[inline(always)]
pub fn mul_rn(a: f32, b: f32) -> f32 {
    let out: f32;
    // SAFETY: pure register math.
    unsafe {
        ptx_asm!("mul.rn.f32 %0, %1, %2;", out("=f") out, in("f") a, in("f") b, options(register_only));
    }
    out
}

/// `fmaxf` as one instruction. `f32::max` lowers to a compare and a select.
#[inline(always)]
pub fn fmax(a: f32, b: f32) -> f32 {
    let out: f32;
    // SAFETY: pure register math.
    unsafe {
        ptx_asm!("max.f32 %0, %1, %2;", out("=f") out, in("f") a, in("f") b, options(register_only));
    }
    out
}

/// `a / b` for `a >= 0`, `b > 0`.
///
/// Plain `/` and `%` carry zero and overflow checks. Besides the extra instructions, those
/// branches keep loop state out of uniform registers and made the attention kernels spill.
///
/// The division stays signed and [`rem_pos`] unsigned on purpose. The values are identical, but
/// ptxas spills less this way: 11 stores instead of 16 in NVFP4 attention, 3 instead of 12 in BF16.
///
/// # Safety
/// `b` must be positive and `a` non-negative. The host wrappers validate every divisor.
#[inline(always)]
pub unsafe fn div_pos(a: i32, b: i32) -> i32 {
    unsafe { core::hint::assert_unchecked(b > 0 && a >= 0) };
    a / b
}

/// `a % b` for `a >= 0`, `b > 0`.
///
/// # Safety
/// As [`div_pos`].
#[inline(always)]
pub unsafe fn rem_pos(a: i32, b: i32) -> i32 {
    unsafe { core::hint::assert_unchecked(b > 0 && a >= 0) };
    (a as u32 % b as u32) as i32
}

// ---- Number formats ------------------------------------------------------------------------

#[inline(always)]
pub fn sigmoid_strict(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn bf16_bits(u: u32) -> f32 {
    f32::from_bits(u << 16)
}

/// `__float2bfloat16`: hardware round-to-nearest-even.
#[inline(always)]
pub fn f32_to_bf16(x: f32) -> u16 {
    let out: u16;
    // SAFETY: pure register conversion.
    unsafe {
        ptx_asm!("cvt.rn.bf16.f32 %0, %1;", out("=h") out, in("f") x, options(register_only));
    }
    out
}

/// `__floats2bfloat162_rn(lo, hi)`
#[inline(always)]
pub fn pack_bf16x2(lo: f32, hi: f32) -> u32 {
    let v: u32;
    // SAFETY: pure register conversion.
    unsafe {
        ptx_asm!("cvt.rn.bf16x2.f32 %0, %1, %2;", out("=r") v, in("f") hi, in("f") lo, options(register_only));
    }
    v
}

/// Positive E4M3 decode for codes 0..=126.
#[inline(always)]
pub fn ue4m3_to_f32(code: u8) -> f32 {
    let e = ((code >> 3) & 15) as u32;
    let m = (code & 7) as u32;
    if e == 0 {
        m as f32 * 0.001953125
    } else {
        f32::from_bits(((e + 120) << 23) | (m << 20))
    }
}

/// Positive E4M3 encode: nearest-even, clamped to [0, 448].
#[inline(always)]
pub fn ue4m3_encode(v: f32) -> u8 {
    if !(v > 0.0) {
        return 0;
    }
    if v >= 448.0 {
        return 0x7e;
    }
    if v < 0.015625 {
        let m = (v * 512.0).round_ties_even() as i32;
        return m.clamp(0, 7) as u8;
    }
    // frexpf for a normal v: v = fr * 2^e with fr in [0.5, 1).
    let bits = v.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 126;
    let fr = f32::from_bits((bits & 0x007f_ffff) | (126 << 23));
    let mut m = ((2.0 * fr - 1.0) * 8.0).round_ties_even() as i32;
    let mut ec = e + 6;
    if m == 8 {
        m = 0;
        ec += 1;
    }
    if ec > 15 {
        return 0x7e;
    }
    if ec < 1 {
        return 0;
    }
    ((ec << 3) | m) as u8
}

/// E2M1 nearest-magnitude encode, ties away from zero. Bit 3 is the sign.
#[inline(always)]
pub fn e2m1_encode(x: f32) -> u8 {
    let a = x.abs();
    let mag: u8 = if a >= 5.0 {
        7
    } else if a >= 3.5 {
        6
    } else if a >= 2.5 {
        5
    } else if a >= 1.75 {
        4
    } else if a >= 1.25 {
        3
    } else if a >= 0.75 {
        2
    } else if a >= 0.25 {
        1
    } else {
        0
    };
    mag | if x < 0.0 { 8 } else { 0 }
}

/// Two E2M1 nibbles to `(low, high)` through the SM 12.0 hardware converter.
#[inline(always)]
pub fn e2m1x2(byte: u32) -> (f32, f32) {
    let half2: u32;
    let raw = (byte & 0xff) as u16;
    // SAFETY: pure register conversion. Same sequence nvcc emits for
    // `__nv_cvt_fp4x2_to_halfraw2`.
    unsafe {
        ptx_asm!(
            "{ .reg .b8 __$temp1, __$tempz; mov.b16 {__$temp1, __$tempz}, %1; cvt.rn.f16x2.e2m1x2 %0, __$temp1; }",
            out("=r") half2,
            in("h") raw,
            options(register_only),
        );
    }
    convert::cvt_f32x2_f16x2(half2)
}

/// Unpacks eight BF16 values in memory order.
#[inline(always)]
pub fn unpack_bf16x8(r: U4) -> [f32; 8] {
    [
        bf16_bits(r.x & 0xffff),
        bf16_bits(r.x >> 16),
        bf16_bits(r.y & 0xffff),
        bf16_bits(r.y >> 16),
        bf16_bits(r.z & 0xffff),
        bf16_bits(r.z >> 16),
        bf16_bits(r.w & 0xffff),
        bf16_bits(r.w >> 16),
    ]
}

#[inline(always)]
pub fn unpack_bf16x4(r: U2) -> F4 {
    f4(
        bf16_bits(r.x & 0xffff),
        bf16_bits(r.x >> 16),
        bf16_bits(r.y & 0xffff),
        bf16_bits(r.y >> 16),
    )
}

// ---- Fast-math intrinsics used by the sampler ------------------------------------------------

/// `__expf`. nvcc emits the form without `.ftz`, so tiny results stay denormal.
#[inline(always)]
pub fn fast_exp(x: f32) -> f32 {
    let out: f32;
    let t = mul_rn(x, f32::from_bits(0x3fb8_aa3b));
    // SAFETY: pure register math.
    unsafe {
        ptx_asm!("ex2.approx.f32 %0, %1;", out("=f") out, in("f") t, options(register_only));
    }
    out
}

/// `rsqrtf`
#[inline(always)]
pub fn rsqrt(x: f32) -> f32 {
    let out: f32;
    // SAFETY: pure register math.
    unsafe {
        ptx_asm!("rsqrt.approx.f32 %0, %1;", out("=f") out, in("f") x, options(register_only));
    }
    out
}

/// `__logf`
#[inline(always)]
pub fn fast_ln(x: f32) -> f32 {
    let out: f32;
    // SAFETY: pure register math.
    unsafe {
        ptx_asm!("lg2.approx.f32 %0, %1;", out("=f") out, in("f") x, options(register_only));
    }
    out * f32::from_bits(0x3f31_7218)
}

// ---- Hardware encoders (SM 12.0) -------------------------------------------------------------

/// `fminf` as one instruction.
#[inline(always)]
pub fn fmin(a: f32, b: f32) -> f32 {
    let out: f32;
    // SAFETY: pure register math.
    unsafe {
        ptx_asm!("min.f32 %0, %1, %2;", out("=f") out, in("f") a, in("f") b, options(register_only));
    }
    out
}

/// `__nv_cvt_float2_to_fp4x2(.., cudaRoundNearest)`: two E2M1 codes, `lo` in the low nibble.
/// Rounds ties to even. [`e2m1_encode`] rounds them away from zero, so the two are not
/// interchangeable: match whichever the C++ kernel uses.
#[inline(always)]
pub fn e2m1x2_encode_hw(lo: f32, hi: f32) -> u32 {
    let out: u16;
    // SAFETY: pure register conversion.
    unsafe {
        ptx_asm!(
            "{ .reg .b8 __$temp1; cvt.rn.satfinite.e2m1x2.f32 __$temp1, %1, %2; mov.b16 %0, {__$temp1, 0}; }",
            out("=h") out, in("f") hi, in("f") lo, options(register_only)
        );
    }
    out as u32 & 0xff
}

/// `__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3)`
#[inline(always)]
pub fn e4m3_encode_hw(v: f32) -> u8 {
    let out: u16;
    // SAFETY: pure register conversion.
    unsafe {
        ptx_asm!("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;", out("=h") out, in("f") 0.0f32, in("f") v, options(register_only));
    }
    out as u8
}
