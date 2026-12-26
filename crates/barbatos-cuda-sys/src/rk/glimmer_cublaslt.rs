//! Host wrappers for the Rust Glimmer cublasLt kernels.
//!
//! Signatures, validation, grid sizing and launch order follow `cuda/src/glimmer_cublaslt.cu`
//! exactly. See [`crate::ffi::glimmer_cublaslt`] for each function's contract.
//!
//! Pure entries (only `k_lt_*` launches / host arithmetic): `convert_weight`, `quant_f32`,
//! `swiglu_quant_f32`, `swiglu_quant_bf16`, `rmsnorm_quant_f32`, `swiglu_quant_bf16_ex`,
//! `post_add_rmsnorm_quant_bf16`, plus the three host-only size/layout helpers.
//! Mixed entries stay the C++ ones: `create`/`destroy`/`prewarm`/`bf16_prewarm`/`bf16_gemm_f32`
//! and the `gemm_*` family (they own a `BarbatosGlimmerLtCtx` and call `cublasLtMatmul`
//! directly; a few `k_lt_*` launches inside them are a seam, not a wrapper).
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use super::{launch, Kernel};
use crate::ffi::glimmer_cublaslt::{
    BARBATOS_GLIMMER_LT_ERR_ARG as ERR_ARG, BARBATOS_GLIMMER_LT_ERR_CUDA as ERR_CUDA,
    BARBATOS_GLIMMER_LT_MAX_DIM as MAX_DIM, BARBATOS_GLIMMER_LT_OK as OK,
};
use std::ffi::c_void;

macro_rules! kernels {
    ($($id:ident = $name:literal;)+) => {
        $(static $id: Kernel = Kernel::serial($name);)+
        pub(super) static ALL: &[&Kernel] = &[$(&$id),+];
    };
}

kernels! {
    RESET_PAIR = "k_lt_reset_pair";
    CONVERT_WEIGHT = "k_lt_convert_weight";
    AMAX_F32 = "k_lt_amax_f32";
    QUANT_F32 = "k_lt_quant_f32";
    SWIGLU_AMAX_F32 = "k_lt_swiglu_amax_f32";
    SWIGLU_AMAX_BF16 = "k_lt_swiglu_amax_bf16";
    SWIGLU_QUANT_F32 = "k_lt_swiglu_quant_f32";
    SWIGLU_QUANT_BF16 = "k_lt_swiglu_quant_bf16";
    SWIGLU_QUANT_BF16_STATIC = "k_lt_swiglu_quant_bf16_static";
    RMSNORM_QUANT_STATIC_TRUE = "k_lt_rmsnorm_quant_f32_static";
    RMSNORM_QUANT_STATIC_FALSE = "k_lt_rmsnorm_quant_f32_static_nosmem";
    RMSNORM_AMAX_TRUE = "k_lt_rmsnorm_amax_f32";
    RMSNORM_AMAX_FALSE = "k_lt_rmsnorm_amax_f32_nosmem";
    POST_ADD_TRUE = "k_lt_post_add_rmsnorm_quant_bf16_static";
    POST_ADD_FALSE = "k_lt_post_add_rmsnorm_quant_bf16_dynamic";
}

// Templated C++ kernels (`<true>`/`<false>`) get `_true`/`_false` device symbols so each
// instantiation resolves separately; every other kernel keeps its exact C++ name.

extern "C" {
    fn cudaMemsetAsync(dst: *mut c_void, value: i32, bytes: usize, stream: *mut c_void) -> i32;
}

fn round_up_i32(x: i32, a: i32) -> i32 {
    ((x + a - 1) / a) * a
}
fn align256(x: usize) -> usize {
    (x + 255) & !255
}
/// Blocks for `items` work items. These kernels handle one item per thread and do not loop, so the
/// grid must never be capped: the LM head alone needs about 82,000 blocks.
fn grid_for(items: i64) -> u32 {
    ((items + 255) / 256).max(1) as u32
}

/// Blocks for the amax pass, clamped to `[1, 2048]` as in the C++ entry points.
fn amax_grid(items: i64) -> u32 {
    ((items + 255) / 256).clamp(1, 2048) as u32
}
fn check(rc: i32) -> i32 {
    if rc == 0 {
        OK
    } else {
        ERR_CUDA
    }
}

// ---- host-only size/layout helpers ------------------------------------------------------------

/// `out_dim * (in_dim / 2)`, or 0 when either is non-positive or `in_dim % 64 != 0`.
pub fn barbatos_glimmer_lt_weight_codes_bytes(out_dim: i32, in_dim: i32) -> usize {
    if out_dim <= 0 || in_dim <= 0 || (in_dim & 63) != 0 {
        return 0;
    }
    out_dim as usize * (in_dim as usize >> 1)
}

/// `round_up(out_dim, 128) * round_up(in_dim / 16, 4)`, or 0 when either is non-positive.
pub fn barbatos_glimmer_lt_weight_scales_bytes(out_dim: i32, in_dim: i32) -> usize {
    if out_dim <= 0 || in_dim <= 0 {
        return 0;
    }
    round_up_i32(out_dim, 128) as usize * round_up_i32(in_dim >> 4, 4) as usize
}

pub fn barbatos_glimmer_lt_act_scratch_bytes(max_rows: i32, max_k: i32) -> usize {
    if max_rows <= 0 || max_k <= 0 {
        return 0;
    }
    let codes_bytes = max_rows as usize * (max_k as usize >> 1);
    let scales_bytes = round_up_i32(max_rows, 128) as usize * round_up_i32(max_k >> 4, 4) as usize;
    let off_scales = align256(codes_bytes);
    let off_gscale = align256(off_scales + scales_bytes);
    let off_alpha = align256(off_gscale + 8);
    let off_bf16 = align256(off_alpha + 4);
    align256(off_bf16 + max_rows as usize * max_k as usize * 2)
}

pub unsafe fn barbatos_glimmer_lt_scratch_layout(
    max_rows: i32,
    max_k: i32,
    codes_off: *mut usize,
    scales_off: *mut usize,
    gscale_off: *mut usize,
    alpha_off: *mut usize,
    bf16_off: *mut usize,
) {
    let mut co = 0usize;
    let mut so = 0usize;
    let mut go = 0usize;
    let mut ao = 0usize;
    let mut bo = 0usize;
    if max_rows > 0 && max_k > 0 {
        let codes_bytes = max_rows as usize * (max_k as usize >> 1);
        let scales_bytes =
            round_up_i32(max_rows, 128) as usize * round_up_i32(max_k >> 4, 4) as usize;
        co = 0;
        so = align256(codes_bytes);
        go = align256(so + scales_bytes);
        ao = align256(go + 8);
        bo = align256(ao + 4);
    }
    if !codes_off.is_null() {
        unsafe {
            *codes_off = co;
        }
    }
    if !scales_off.is_null() {
        unsafe {
            *scales_off = so;
        }
    }
    if !gscale_off.is_null() {
        unsafe {
            *gscale_off = go;
        }
    }
    if !alpha_off.is_null() {
        unsafe {
            *alpha_off = ao;
        }
    }
    if !bf16_off.is_null() {
        unsafe {
            *bf16_off = bo;
        }
    }
}

// ---- weight conversion -----------------------------------------------------------------------

pub unsafe fn barbatos_glimmer_lt_convert_weight(
    w_36b_nvfp4: *const c_void,
    dst_codes: *mut u8,
    dst_swizzled_scales: *mut u8,
    out_dim: i32,
    in_dim: i32,
    stream: *mut c_void,
) -> i32 {
    if w_36b_nvfp4.is_null() || dst_codes.is_null() || dst_swizzled_scales.is_null() {
        return ERR_ARG;
    }
    if out_dim <= 0 || in_dim <= 0 || (in_dim & 63) != 0 {
        return ERR_ARG;
    }
    // The kernel writes only real rows, so clear the padding first.
    unsafe {
        let bytes = barbatos_glimmer_lt_weight_scales_bytes(out_dim, in_dim);
        if cudaMemsetAsync(dst_swizzled_scales.cast(), 0, bytes, stream) != 0 {
            return ERR_CUDA;
        }
        check(launch!(
            CONVERT_WEIGHT,
            [grid_for((out_dim as i64) * ((in_dim >> 6) as i64)), 1, 1],
            256,
            0,
            stream,
            w_36b_nvfp4,
            dst_codes,
            dst_swizzled_scales,
            out_dim,
            in_dim
        ))
    }
}

// ---- activation quantization -----------------------------------------------------------------

pub unsafe fn barbatos_glimmer_lt_quant_f32(
    x_f32: *const f32,
    dst_codes: *mut u8,
    dst_swizzled_scales: *mut u8,
    dst_a_gscale_dev: *mut f32,
    rows: i32,
    k: i32,
    stream: *mut c_void,
) -> i32 {
    if x_f32.is_null()
        || dst_codes.is_null()
        || dst_swizzled_scales.is_null()
        || dst_a_gscale_dev.is_null()
    {
        return ERR_ARG;
    }
    if rows < 0 || k <= 0 || (k & 63) != 0 {
        return ERR_ARG;
    }
    if rows == 0 {
        return OK;
    }
    unsafe {
        let mut rc = launch!(RESET_PAIR, [1, 1, 1], 1, 0, stream, dst_a_gscale_dev);
        if rc != 0 {
            return check(rc);
        }
        let slot = dst_a_gscale_dev.add(1);
        let n4 = (rows as i64) * ((k >> 2) as i64);
        rc = launch!(
            AMAX_F32,
            [amax_grid(n4), 1, 1],
            256,
            0,
            stream,
            x_f32,
            n4,
            slot
        );
        if rc != 0 {
            return check(rc);
        }
        let total = round_up_i32(rows, 128) as i64 * ((k >> 4) as i64);
        check(launch!(
            QUANT_F32,
            [grid_for(total), 1, 1],
            256,
            0,
            stream,
            x_f32,
            dst_codes,
            dst_swizzled_scales,
            dst_a_gscale_dev,
            rows,
            k
        ))
    }
}

pub unsafe fn barbatos_glimmer_lt_swiglu_quant_f32(
    gate_up_f32: *const f32,
    dst_codes: *mut u8,
    dst_swizzled_scales: *mut u8,
    dst_gscale_dev: *mut f32,
    rows: i32,
    n_ff: i32,
    stream: *mut c_void,
) -> i32 {
    if gate_up_f32.is_null()
        || dst_codes.is_null()
        || dst_swizzled_scales.is_null()
        || dst_gscale_dev.is_null()
    {
        return ERR_ARG;
    }
    if rows < 0 || n_ff <= 0 || (n_ff & 63) != 0 {
        return ERR_ARG;
    }
    if rows == 0 {
        return OK;
    }
    unsafe {
        let mut rc = launch!(RESET_PAIR, [1, 1, 1], 1, 0, stream, dst_gscale_dev);
        if rc != 0 {
            return check(rc);
        }
        let slot = dst_gscale_dev.add(1);
        let total4 = (rows as i64) * ((n_ff >> 2) as i64);
        rc = launch!(
            SWIGLU_AMAX_F32,
            [amax_grid(total4), 1, 1],
            256,
            0,
            stream,
            gate_up_f32,
            rows as i64,
            n_ff,
            slot
        );
        if rc != 0 {
            return check(rc);
        }
        let total = round_up_i32(rows, 128) as i64 * ((n_ff >> 4) as i64);
        check(launch!(
            SWIGLU_QUANT_F32,
            [grid_for(total), 1, 1],
            256,
            0,
            stream,
            gate_up_f32,
            dst_codes,
            dst_swizzled_scales,
            dst_gscale_dev,
            rows,
            n_ff
        ))
    }
}

pub unsafe fn barbatos_glimmer_lt_swiglu_quant_bf16(
    gate_up_bf16: *const c_void,
    dst_codes: *mut u8,
    dst_swizzled_scales: *mut u8,
    dst_gscale_dev: *mut f32,
    rows: i32,
    n_ff: i32,
    stream: *mut c_void,
) -> i32 {
    if gate_up_bf16.is_null()
        || dst_codes.is_null()
        || dst_swizzled_scales.is_null()
        || dst_gscale_dev.is_null()
    {
        return ERR_ARG;
    }
    if rows < 0 || n_ff <= 0 || (n_ff & 63) != 0 {
        return ERR_ARG;
    }
    if rows == 0 {
        return OK;
    }
    unsafe {
        let mut rc = launch!(RESET_PAIR, [1, 1, 1], 1, 0, stream, dst_gscale_dev);
        if rc != 0 {
            return check(rc);
        }
        let slot = dst_gscale_dev.add(1);
        let gu = gate_up_bf16.cast::<u16>();
        let total4 = (rows as i64) * ((n_ff >> 2) as i64);
        rc = launch!(
            SWIGLU_AMAX_BF16,
            [amax_grid(total4), 1, 1],
            256,
            0,
            stream,
            gu,
            rows as i64,
            n_ff,
            slot
        );
        if rc != 0 {
            return check(rc);
        }
        let total = round_up_i32(rows, 128) as i64 * ((n_ff >> 4) as i64);
        check(launch!(
            SWIGLU_QUANT_BF16,
            [grid_for(total), 1, 1],
            256,
            0,
            stream,
            gu,
            dst_codes,
            dst_swizzled_scales,
            dst_gscale_dev,
            rows,
            n_ff
        ))
    }
}

pub unsafe fn barbatos_glimmer_lt_rmsnorm_quant_f32(
    x_f32: *const f32,
    norm_w_f32: *const f32,
    eps: f32,
    static_a_gscale: f32,
    x_norm_scratch_opt: *mut f32,
    dst_codes: *mut u8,
    dst_swizzled_scales: *mut u8,
    dst_a_gscale_dev: *mut f32,
    rows: i32,
    k: i32,
    stream: *mut c_void,
) -> i32 {
    if x_f32.is_null()
        || norm_w_f32.is_null()
        || dst_codes.is_null()
        || dst_swizzled_scales.is_null()
        || dst_a_gscale_dev.is_null()
    {
        return ERR_ARG;
    }
    if rows < 0 || k <= 0 || (k & 63) != 0 {
        return ERR_ARG;
    }
    if k > MAX_DIM || rows > MAX_DIM {
        return ERR_ARG;
    }
    if rows == 0 {
        return OK;
    }
    let use_smem = (k as i64) * 4 <= 48 * 1024;
    let smem: usize = if use_smem { k as usize * 4 } else { 0 };
    let rows_pad = round_up_i32(rows, 128);
    unsafe {
        if static_a_gscale > 0.0 {
            if use_smem {
                return check(launch!(
                    RMSNORM_QUANT_STATIC_TRUE,
                    [rows_pad as u32, 1, 1],
                    256,
                    smem,
                    stream,
                    x_f32,
                    norm_w_f32,
                    eps,
                    static_a_gscale,
                    dst_codes,
                    dst_swizzled_scales,
                    dst_a_gscale_dev,
                    rows,
                    k
                ));
            }
            return check(launch!(
                RMSNORM_QUANT_STATIC_FALSE,
                [rows_pad as u32, 1, 1],
                256,
                smem,
                stream,
                x_f32,
                norm_w_f32,
                eps,
                static_a_gscale,
                dst_codes,
                dst_swizzled_scales,
                dst_a_gscale_dev,
                rows,
                k
            ));
        }
        if x_norm_scratch_opt.is_null() {
            return ERR_ARG;
        }
        let mut rc = launch!(RESET_PAIR, [1, 1, 1], 1, 0, stream, dst_a_gscale_dev);
        if rc != 0 {
            return check(rc);
        }
        let slot = dst_a_gscale_dev.add(1);
        rc = if use_smem {
            launch!(
                RMSNORM_AMAX_TRUE,
                [rows as u32, 1, 1],
                256,
                smem,
                stream,
                x_f32,
                norm_w_f32,
                eps,
                x_norm_scratch_opt,
                slot,
                rows,
                k
            )
        } else {
            launch!(
                RMSNORM_AMAX_FALSE,
                [rows as u32, 1, 1],
                256,
                smem,
                stream,
                x_f32,
                norm_w_f32,
                eps,
                x_norm_scratch_opt,
                slot,
                rows,
                k
            )
        };
        if rc != 0 {
            return check(rc);
        }
        let total = rows_pad as i64 * ((k >> 4) as i64);
        check(launch!(
            QUANT_F32,
            [grid_for(total), 1, 1],
            256,
            0,
            stream,
            x_norm_scratch_opt,
            dst_codes,
            dst_swizzled_scales,
            dst_a_gscale_dev,
            rows,
            k
        ))
    }
}

pub unsafe fn barbatos_glimmer_lt_swiglu_quant_bf16_ex(
    gate_up_bf16: *const c_void,
    static_a_gscale: f32,
    dst_codes: *mut u8,
    dst_swizzled_scales: *mut u8,
    dst_gscale_dev: *mut f32,
    rows: i32,
    n_ff: i32,
    stream: *mut c_void,
) -> i32 {
    if gate_up_bf16.is_null()
        || dst_codes.is_null()
        || dst_swizzled_scales.is_null()
        || dst_gscale_dev.is_null()
    {
        return ERR_ARG;
    }
    if rows < 0 || n_ff <= 0 || (n_ff & 63) != 0 {
        return ERR_ARG;
    }
    if rows == 0 {
        return OK;
    }
    if static_a_gscale <= 0.0 || static_a_gscale.is_nan() {
        return unsafe {
            barbatos_glimmer_lt_swiglu_quant_bf16(
                gate_up_bf16,
                dst_codes,
                dst_swizzled_scales,
                dst_gscale_dev,
                rows,
                n_ff,
                stream,
            )
        };
    }
    unsafe {
        let total = round_up_i32(rows, 128) as i64 * ((n_ff >> 4) as i64);
        check(launch!(
            SWIGLU_QUANT_BF16_STATIC,
            [grid_for(total), 1, 1],
            256,
            0,
            stream,
            gate_up_bf16.cast::<u16>(),
            dst_codes,
            dst_swizzled_scales,
            dst_gscale_dev,
            static_a_gscale,
            rows,
            n_ff
        ))
    }
}

pub unsafe fn barbatos_glimmer_lt_post_add_rmsnorm_quant_bf16(
    sublayer_bf16: *const c_void,
    post_norm_w_f32: *const f32,
    ablate_v_f32: *const f32,
    ablate_s_f32: *const f32,
    ablate_rank: i32,
    post_eps: f32,
    residual_inout_f32: *mut f32,
    next_norm_w_f32: *const f32,
    next_eps: f32,
    static_next_gscale: f32,
    x_norm_scratch_opt: *mut f32,
    dst_codes: *mut u8,
    dst_swizzled_scales: *mut u8,
    dst_a_gscale_dev: *mut f32,
    rows: i32,
    k: i32,
    stream: *mut c_void,
) -> i32 {
    if sublayer_bf16.is_null()
        || post_norm_w_f32.is_null()
        || residual_inout_f32.is_null()
        || next_norm_w_f32.is_null()
        || dst_codes.is_null()
        || dst_swizzled_scales.is_null()
        || dst_a_gscale_dev.is_null()
    {
        return ERR_ARG;
    }
    if rows < 0 || k <= 0 || (k & 63) != 0 {
        return ERR_ARG;
    }
    if k > 12288 || rows > MAX_DIM {
        return ERR_ARG;
    }
    if !(0..=2).contains(&ablate_rank) {
        return ERR_ARG;
    }
    if !sublayer_bf16.addr().is_multiple_of(8)
        || !post_norm_w_f32.addr().is_multiple_of(16)
        || !next_norm_w_f32.addr().is_multiple_of(16)
        || !residual_inout_f32.addr().is_multiple_of(16)
    {
        return ERR_ARG;
    }
    let rank = if ablate_rank > 0 && !ablate_v_f32.is_null() && !ablate_s_f32.is_null() {
        ablate_rank
    } else {
        0
    };
    if rank > 0 && !ablate_v_f32.addr().is_multiple_of(16) {
        return ERR_ARG;
    }
    if rows == 0 {
        return OK;
    }
    let use_static = static_next_gscale > 0.0;
    if !use_static && x_norm_scratch_opt.is_null() {
        return ERR_ARG;
    }
    let rows_pad = round_up_i32(rows, 128);
    let smem = k as usize * 4;
    let sub = sublayer_bf16.cast::<u16>();
    unsafe {
        if use_static {
            return check(launch!(
                POST_ADD_TRUE,
                [rows_pad as u32, 1, 1],
                256,
                smem,
                stream,
                sub,
                post_norm_w_f32,
                ablate_v_f32,
                ablate_s_f32,
                rank,
                post_eps,
                residual_inout_f32,
                next_norm_w_f32,
                next_eps,
                static_next_gscale,
                core::ptr::null_mut::<f32>(),
                dst_codes,
                dst_swizzled_scales,
                dst_a_gscale_dev,
                rows,
                k
            ));
        }
        let mut rc = launch!(RESET_PAIR, [1, 1, 1], 1, 0, stream, dst_a_gscale_dev);
        if rc != 0 {
            return check(rc);
        }
        rc = launch!(
            POST_ADD_FALSE,
            [rows_pad as u32, 1, 1],
            256,
            smem,
            stream,
            sub,
            post_norm_w_f32,
            ablate_v_f32,
            ablate_s_f32,
            rank,
            post_eps,
            residual_inout_f32,
            next_norm_w_f32,
            next_eps,
            0.0f32,
            x_norm_scratch_opt,
            dst_codes,
            dst_swizzled_scales,
            dst_a_gscale_dev,
            rows,
            k
        );
        if rc != 0 {
            return check(rc);
        }
        let total = rows_pad as i64 * ((k >> 4) as i64);
        check(launch!(
            QUANT_F32,
            [grid_for(total), 1, 1],
            256,
            0,
            stream,
            x_norm_scratch_opt,
            dst_codes,
            dst_swizzled_scales,
            dst_a_gscale_dev,
            rows,
            k
        ))
    }
}
