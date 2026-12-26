//! Host side of the Rust DFlash-2 drafter.
//!
//! Validation, workspace layout, grids and launch order follow `cuda/src/glimmer_dflash2.cu`. The
//! matrix products stay the C++ entry points (cuBLASLt and the dense NVFP4 GEMM); activation
//! quantizing and every drafter kernel run in Rust.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use super::glimmer_cublaslt::barbatos_glimmer_lt_quant_f32;
use super::{launch, Kernel};
use crate::ffi::dense::barbatos_qwen4_nvfp4_dense_gemm_f32;
use crate::ffi::glimmer_cublaslt::{
    barbatos_glimmer_lt_bf16_gemm_f32, barbatos_glimmer_lt_gemm_prequant_bf16,
    barbatos_glimmer_lt_gemm_prequant_f32,
};
use crate::ffi::glimmer_dflash2::{GdfDescriptor, GdfLtMatrix, GdfMatrix};
use std::ffi::c_void;

macro_rules! kernels {
    ($($id:ident = $name:literal;)+) => {
        $(static $id: Kernel = Kernel::serial($name);)+
        pub(super) static ALL: &[&Kernel] = &[$(&$id),+];
    };
}

kernels! {
    EMBED = "rk_df2_embed";
    NORM = "rk_df2_norm";
    BF16_LINEAR = "rk_df2_bf16_linear";
    NVFP4_LINEAR = "rk_df2_nvfp4_linear";
    CONV_F32 = "rk_df2_conv_f32";
    CONV_BF16 = "rk_df2_conv_bf16";
    SILU_MUL = "rk_df2_silu_mul";
    SILU_MUL_BF16 = "rk_df2_silu_mul_bf16";
    QK_NORM_ROPE = "rk_df2_qk_norm_rope";
    COMMIT_KV = "rk_df2_commit_kv";
    ATTN_SPLIT = "rk_df2_attn_split";
    ATTN_MERGE = "rk_df2_attn_merge";
    TOP16_CHUNKS_F32 = "rk_df2_top16_chunks_f32";
    TOP16_CHUNKS_BF16 = "rk_df2_top16_chunks_bf16";
    TOP16_MERGE = "rk_df2_top16_merge";
    RERANK = "rk_df2_rerank";
    GATHER = "rk_df2_gather";
    GATHER_INDEXED = "rk_df2_gather_indexed";
    CLEAR_RING = "rk_df2_clear_ring";
}

extern "C" {
    fn cudaMemsetAsync(dst: *mut c_void, value: i32, bytes: usize, stream: *mut c_void) -> i32;
}

const H: i32 = 6656;
const I: i32 = 19968;
const Q: i32 = 4096;
const D: i32 = 1024;
const V: i32 = 202_048;
const G: i32 = 416;
const BLOCK: i32 = 16;
const RANK: i32 = 256;
const TOP_K: usize = 16;
const RING_CAP: i32 = 4096;
const KV_HEADS: i32 = 8;
const ATTN_SPLITS: i32 = 8;
const TOP16_CHUNKS: usize = 32;
const SCRATCH_FLOATS_PER_ROW: usize = 24448;

/// Returns early on a non-zero code.
macro_rules! ok {
    ($e:expr) => {
        match $e {
            0 => {}
            rc => return rc,
        }
    };
}

/// Work buffers for `n` rows, all F32 and row-major.
struct Work {
    x: *mut f32,
    z: *mut f32,
    a: *mut f32,
    dynw: *mut f32,
    q: *mut f32,
    k: *mut f32,
    v: *mut f32,
    att: *mut f32,
    gate: *mut f32,
    up: *mut f32,
    logits: *mut f32,
    scratch: *mut f32,
}

impl Work {
    fn new(base: *mut f32, n: i32) -> Self {
        let mut at = base;
        let mut take = |per_row: i32| {
            let p = at;
            at = at.wrapping_add(n as usize * per_row as usize);
            p
        };
        Self {
            x: take(H),
            z: take(H),
            a: take(H),
            dynw: take(4 * G),
            q: take(Q),
            k: take(D),
            v: take(D),
            att: take(Q),
            gate: take(I),
            up: take(I),
            logits: take(V),
            scratch: take(0),
        }
    }
}

/// One quantized activation in the workspace scratch.
struct LtLayout {
    codes: *mut u8,
    scales: *mut u8,
    /// `[0]` is the global scale, `[1]` the amax slot.
    gscale: *mut f32,
    /// One slot per GEMM that shares this activation.
    alpha: *mut f32,
}

/// Byte offsets of `(scales, gscale, alpha, end)`.
fn lt_offsets(rows: i32, in_dim: i32) -> [usize; 4] {
    let align = |x: usize| x.next_multiple_of(256);
    let codes = rows as usize * (in_dim / 2) as usize;
    let scales =
        (rows as usize).next_multiple_of(128) * ((in_dim / 16) as usize).next_multiple_of(4);
    let so = align(codes);
    let go = align(so + scales);
    let ao = align(go + 8);
    [so, go, ao, align(ao + 16)]
}

fn lt_can(d: &GdfDescriptor, rows: i32, in_dim: i32, w: &GdfLtMatrix) -> bool {
    d.lt != 0
        && !d.lt_ctx.is_null()
        && rows >= 4
        && !w.codes.is_null()
        && !w.scales.is_null()
        && lt_offsets(rows, in_dim)[3] <= rows as usize * SCRATCH_FLOATS_PER_ROW * 4
}

/// Quantizes `x [rows, in_dim]` into the workspace scratch.
unsafe fn lt_quant(
    t: &Work,
    x: *const f32,
    rows: i32,
    in_dim: i32,
    st: *mut c_void,
) -> Result<LtLayout, i32> {
    let base = t.scratch.cast::<u8>();
    let [so, go, ao, _] = lt_offsets(rows, in_dim);
    let l = LtLayout {
        codes: base,
        scales: base.wrapping_add(so),
        gscale: base.wrapping_add(go).cast(),
        alpha: base.wrapping_add(ao).cast(),
    };
    match unsafe { barbatos_glimmer_lt_quant_f32(x, l.codes, l.scales, l.gscale, rows, in_dim, st) }
    {
        0 => Ok(l),
        rc => Err(rc),
    }
}

/// A weight in both of its layouts.
type Weight<'a> = (GdfMatrix, &'a GdfLtMatrix);

unsafe fn lt_gemm(
    d: &GdfDescriptor,
    (w, wl): Weight,
    l: &LtLayout,
    y: *mut f32,
    rows: i32,
    out_dim: i32,
    in_dim: i32,
    alpha_slot: usize,
    st: *mut c_void,
) -> i32 {
    unsafe {
        barbatos_glimmer_lt_gemm_prequant_f32(
            d.lt_ctx.cast(),
            wl.codes,
            wl.scales,
            w.scale,
            l.codes,
            l.scales,
            l.gscale,
            y,
            l.alpha.wrapping_add(alpha_slot),
            rows,
            out_dim,
            in_dim,
            st,
        )
    }
}

unsafe fn lt_gemm_bf16(
    d: &GdfDescriptor,
    (w, wl): Weight,
    l: &LtLayout,
    y: *mut c_void,
    rows: i32,
    out_dim: i32,
    in_dim: i32,
    alpha_slot: usize,
    st: *mut c_void,
) -> i32 {
    unsafe {
        barbatos_glimmer_lt_gemm_prequant_bf16(
            d.lt_ctx.cast(),
            wl.codes,
            wl.scales,
            w.scale,
            l.codes,
            l.scales,
            l.gscale,
            y,
            l.alpha.wrapping_add(alpha_slot),
            rows,
            out_dim,
            in_dim,
            st,
        )
    }
}

unsafe fn gemm_dense(
    d: &GdfDescriptor,
    w: GdfMatrix,
    x: *const f32,
    y: *mut f32,
    rows: i32,
    out_dim: i32,
    in_dim: i32,
    t: &Work,
    st: *mut c_void,
) -> i32 {
    if w.data.is_null() {
        return 1;
    }
    unsafe {
        if d.fast != 0 {
            return barbatos_qwen4_nvfp4_dense_gemm_f32(
                w.data.cast(),
                w.scale,
                x,
                y,
                rows,
                out_dim,
                in_dim,
                t.scratch.cast(),
                st,
            );
        }
        let grid = [(out_dim as u32).div_ceil(8), rows as u32, 1];
        launch!(
            NVFP4_LINEAR,
            grid,
            256,
            0,
            st,
            w.data,
            w.scale,
            x,
            y,
            rows,
            out_dim,
            in_dim
        )
    }
}

/// Projects one activation through several weights, quantizing it once when all of them can use
/// cuBLASLt.
unsafe fn gemm_shared(
    d: &GdfDescriptor,
    outs: &[(Weight, *mut f32, i32)],
    x: *const f32,
    rows: i32,
    in_dim: i32,
    t: &Work,
    st: *mut c_void,
) -> i32 {
    unsafe {
        if outs
            .iter()
            .all(|((_, wl), _, _)| lt_can(d, rows, in_dim, wl))
        {
            let l = match lt_quant(t, x, rows, in_dim, st) {
                Ok(l) => l,
                Err(rc) => return rc,
            };
            for (slot, &(w, y, out_dim)) in outs.iter().enumerate() {
                ok!(lt_gemm(d, w, &l, y, rows, out_dim, in_dim, slot, st));
            }
            return 0;
        }
        for &((w, wl), y, out_dim) in outs {
            if w.data.is_null() {
                return 1;
            }
            if lt_can(d, rows, in_dim, wl) {
                let l = match lt_quant(t, x, rows, in_dim, st) {
                    Ok(l) => l,
                    Err(rc) => return rc,
                };
                ok!(lt_gemm(d, (w, wl), &l, y, rows, out_dim, in_dim, 0, st));
            } else {
                ok!(gemm_dense(d, w, x, y, rows, out_dim, in_dim, t, st));
            }
        }
        0
    }
}

/// One projection that writes BF16 through cuBLASLt, or F32 without it. Returns whether it is BF16.
unsafe fn gemm_any_bf16(
    d: &GdfDescriptor,
    (w, wl): Weight,
    x: *const f32,
    y: *mut f32,
    rows: i32,
    out_dim: i32,
    in_dim: i32,
    t: &Work,
    st: *mut c_void,
) -> Result<bool, i32> {
    if w.data.is_null() {
        return Err(1);
    }
    let bf16 = lt_can(d, rows, in_dim, wl);
    let rc = unsafe {
        if bf16 {
            let l = lt_quant(t, x, rows, in_dim, st)?;
            lt_gemm_bf16(d, (w, wl), &l, y.cast(), rows, out_dim, in_dim, 0, st)
        } else {
            gemm_dense(d, w, x, y, rows, out_dim, in_dim, t, st)
        }
    };
    if rc == 0 {
        Ok(bf16)
    } else {
        Err(rc)
    }
}

unsafe fn bf16_linear_any(
    d: &GdfDescriptor,
    w: *const u16,
    x: *const f32,
    y: *mut f32,
    rows: i32,
    out_dim: i32,
    in_dim: i32,
    t: &Work,
    st: *mut c_void,
) -> i32 {
    unsafe {
        if d.lt != 0 && !d.lt_ctx.is_null() {
            return barbatos_glimmer_lt_bf16_gemm_f32(
                d.lt_ctx.cast(),
                w,
                x,
                t.scratch.cast(),
                y,
                rows,
                out_dim,
                in_dim,
                st,
            );
        }
        let grid = [(out_dim as u32).div_ceil(8), rows as u32, 1];
        launch!(
            BF16_LINEAR,
            grid,
            256,
            0,
            st,
            w,
            x,
            y,
            rows,
            out_dim,
            in_dim
        )
    }
}

unsafe fn commit_impl(
    d: &GdfDescriptor,
    n: i32,
    taps: *const f32,
    token_stride: i32,
    tap_stride: i32,
    src_rows: *const i32,
    pairs: *const i32,
    slot: i32,
    pos0: i32,
    st: *mut c_void,
) -> i32 {
    let t = Work::new(d.workspace, n);
    let gather_grid = [(n as u32 * 5 * H as u32).div_ceil(256), 1, 1];
    let mut src = taps;
    unsafe {
        if !src_rows.is_null() {
            ok!(launch!(
                GATHER_INDEXED,
                gather_grid,
                256,
                0,
                st,
                taps,
                src_rows,
                n,
                token_stride,
                tap_stride,
                t.logits
            ));
            src = t.logits;
        } else if token_stride != 5 * H || tap_stride != H {
            ok!(launch!(
                GATHER,
                gather_grid,
                256,
                0,
                st,
                taps,
                n,
                token_stride,
                tap_stride,
                t.logits
            ));
            src = t.logits;
        }
        // The five taps have very different scales, so `fc` stays on the W4A16 kernel.
        ok!(gemm_dense(d, d.fc, src, t.x, n, H, 5 * H, &t, st));
        ok!(launch!(
            NORM,
            [n as u32, 1, 1],
            256,
            0,
            st,
            t.x.cast_const(),
            d.hidden_norm,
            t.z,
            0i32
        ));
        for l in &d.layers {
            let outs = [((l.k, &l.k_lt), t.k, D), ((l.v, &l.v_lt), t.v, D)];
            ok!(gemm_shared(d, &outs, t.z, n, H, &t, st));
            ok!(launch!(
                COMMIT_KV,
                [KV_HEADS as u32, n as u32, 1],
                64,
                0,
                st,
                t.k.cast_const(),
                t.v.cast_const(),
                l.kn,
                pairs,
                slot,
                pos0,
                l.keys,
                l.values,
                d.ring_cap,
            ));
        }
        0
    }
}

fn commit_ready(
    d: &GdfDescriptor,
    n: i32,
    taps: *const f32,
    token_stride: i32,
    tap_stride: i32,
) -> bool {
    !taps.is_null()
        && !d.workspace.is_null()
        && !d.fc.data.is_null()
        && !d.hidden_norm.is_null()
        && (1..=512).contains(&n)
        && token_stride >= H
        && tap_stride >= H
        && d.ring_cap == RING_CAP
}

pub unsafe fn barbatos_glimmer_df2_commit_slot(
    d: *const c_void,
    n: i32,
    taps: *const f32,
    token_stride: i32,
    tap_stride: i32,
    slot: i32,
    pos0: i32,
    stream: *mut c_void,
) -> i32 {
    unsafe {
        let Some(d) = d.cast::<GdfDescriptor>().as_ref() else {
            return 1;
        };
        if !commit_ready(d, n, taps, token_stride, tap_stride) || slot < 0 || pos0 < 0 {
            return 1;
        }
        let none = std::ptr::null();
        commit_impl(
            d,
            n,
            taps,
            token_stride,
            tap_stride,
            none,
            none,
            slot,
            pos0,
            stream,
        )
    }
}

pub unsafe fn barbatos_glimmer_df2_commit_indexed(
    d: *const c_void,
    n: i32,
    taps: *const f32,
    token_stride: i32,
    tap_stride: i32,
    src_rows: *const i32,
    pairs: *const i32,
    stream: *mut c_void,
) -> i32 {
    unsafe {
        let Some(d) = d.cast::<GdfDescriptor>().as_ref() else {
            return 1;
        };
        if !commit_ready(d, n, taps, token_stride, tap_stride)
            || src_rows.is_null()
            || pairs.is_null()
        {
            return 1;
        }
        commit_impl(
            d,
            n,
            taps,
            token_stride,
            tap_stride,
            src_rows,
            pairs,
            0,
            0,
            stream,
        )
    }
}

/// Attention half of a layer: writes the projected output to `t.z`. Returns whether it is BF16.
unsafe fn attention(
    d: &GdfDescriptor,
    l: usize,
    b: i32,
    t: &Work,
    st: *mut c_void,
) -> Result<bool, i32> {
    let layer = &d.layers[l];
    let rows = BLOCK * b;
    let run = |rc: i32| if rc == 0 { Ok(()) } else { Err(rc) };
    unsafe {
        let outs = [
            ((layer.q, &layer.q_lt), t.q, Q),
            ((layer.k, &layer.k_lt), t.k, D),
            ((layer.v, &layer.v_lt), t.v, D),
        ];
        run(gemm_shared(d, &outs, t.a, rows, H, t, st))?;
        run(launch!(
            QK_NORM_ROPE,
            [32, rows as u32, 1],
            64,
            0,
            st,
            t.q,
            layer.qn,
            d.positions,
            32i32
        ))?;
        run(launch!(
            QK_NORM_ROPE,
            [KV_HEADS as u32, rows as u32, 1],
            64,
            0,
            st,
            t.k,
            layer.kn,
            d.positions,
            KV_HEADS
        ))?;
        let n_splits = (b * KV_HEADS * BLOCK * 4 * ATTN_SPLITS) as usize;
        let p_acc = t.logits;
        let p_m = p_acc.wrapping_add(n_splits * 128);
        let p_l = p_m.wrapping_add(n_splits);
        run(launch!(
            ATTN_SPLIT,
            [KV_HEADS as u32, ATTN_SPLITS as u32, b as u32],
            512,
            0,
            st,
            t.q.cast_const(),
            t.k.cast_const(),
            t.v.cast_const(),
            layer.keys.cast_const(),
            layer.values.cast_const(),
            d.positions,
            d.slot_ids,
            p_acc,
            p_m,
            p_l,
            d.ring_cap,
        ))?;
        run(launch!(
            ATTN_MERGE,
            [KV_HEADS as u32, BLOCK as u32, b as u32],
            128,
            0,
            st,
            p_acc.cast_const(),
            p_m.cast_const(),
            p_l.cast_const(),
            t.att,
        ))?;
        gemm_any_bf16(d, (layer.o, &layer.o_lt), t.att, t.z, rows, H, Q, t, st)
    }
}

/// MLP half of a layer, with the same output contract as [`attention`].
unsafe fn mlp(d: &GdfDescriptor, l: usize, b: i32, t: &Work, st: *mut c_void) -> Result<bool, i32> {
    let layer = &d.layers[l];
    let rows = BLOCK * b;
    let run = |rc: i32| if rc == 0 { Ok(()) } else { Err(rc) };
    let (gate, up) = ((layer.gate, &layer.gate_lt), (layer.up, &layer.up_lt));
    let n = rows * I;
    unsafe {
        if lt_can(d, rows, H, gate.1) && lt_can(d, rows, H, up.1) {
            // Both BF16 outputs fit side by side in `t.up`.
            let gate_bf16 = t.up.cast::<u16>();
            let up_bf16 = gate_bf16.wrapping_add(n as usize);
            let q = lt_quant(t, t.a, rows, H, st)?;
            run(lt_gemm_bf16(
                d,
                gate,
                &q,
                gate_bf16.cast(),
                rows,
                I,
                H,
                0,
                st,
            ))?;
            run(lt_gemm_bf16(d, up, &q, up_bf16.cast(), rows, I, H, 1, st))?;
            run(launch!(
                SILU_MUL_BF16,
                [(n as u32).div_ceil(256), 1, 1],
                256,
                0,
                st,
                gate_bf16.cast_const(),
                up_bf16.cast_const(),
                t.gate,
                n,
            ))?;
        } else {
            run(gemm_shared(
                d,
                &[(gate, t.gate, I), (up, t.up, I)],
                t.a,
                rows,
                H,
                t,
                st,
            ))?;
            run(launch!(
                SILU_MUL,
                [n as u32 / 256, 1, 1],
                256,
                0,
                st,
                t.gate,
                t.up.cast_const()
            ))?;
        }
        gemm_any_bf16(
            d,
            (layer.down, &layer.down_lt),
            t.gate,
            t.z,
            rows,
            H,
            I,
            t,
            st,
        )
    }
}

pub unsafe fn barbatos_glimmer_df2_forward(
    d: *const c_void,
    b: i32,
    k: i32,
    stream: *mut c_void,
) -> i32 {
    let st = stream;
    unsafe {
        let Some(d) = d.cast::<GdfDescriptor>().as_ref() else {
            return 1;
        };
        if d.workspace.is_null()
            || d.anchors.is_null()
            || d.positions.is_null()
            || d.ids.is_null()
            || d.embedding.data.is_null()
            || d.head.data.is_null()
            || d.hidden_norm.is_null()
            || d.norm.is_null()
            || d.selector.is_null()
            || d.pred.is_null()
            || d.succ.is_null()
            || !(1..=32).contains(&b)
            || !(1..=15).contains(&k)
            || d.ring_cap != RING_CAP
        {
            return 1;
        }
        let rows = BLOCK * b;
        let out_rows = b * k;
        let t = Work::new(d.workspace, rows);
        let row_grid = [rows as u32, 1, 1];

        ok!(launch!(
            EMBED,
            row_grid,
            256,
            0,
            st,
            d.embedding.data,
            d.embedding.scale,
            d.anchors,
            t.x
        ));
        for (l, layer) in d.layers.iter().enumerate() {
            for side in 0..2 {
                let norm_w = if side == 0 {
                    layer.input_norm
                } else {
                    layer.post_norm
                };
                ok!(launch!(
                    NORM,
                    row_grid,
                    256,
                    0,
                    st,
                    t.x.cast_const(),
                    norm_w,
                    t.z,
                    0i32
                ));
                ok!(bf16_linear_any(
                    d,
                    layer.projection[side],
                    t.z,
                    t.dynw,
                    rows,
                    4 * G,
                    H,
                    &t,
                    st
                ));
                let (z, dynw, base) = (t.z.cast_const(), t.dynw.cast_const(), layer.base[side]);
                ok!(launch!(
                    CONV_F32, row_grid, 256, 0, st, z, dynw, base, t.a, 0i32, rows
                ));
                let sublayer = if side == 0 {
                    attention(d, l, b, &t, st)
                } else {
                    mlp(d, l, b, &t, st)
                };
                ok!(match sublayer {
                    Ok(true) =>
                        launch!(CONV_BF16, row_grid, 256, 0, st, z, dynw, base, t.x, 1i32, rows),
                    Ok(false) =>
                        launch!(CONV_F32, row_grid, 256, 0, st, z, dynw, base, t.x, 1i32, rows),
                    Err(rc) => rc,
                });
            }
        }

        let out_grid = [out_rows as u32, 1, 1];
        ok!(launch!(
            NORM,
            out_grid,
            256,
            0,
            st,
            t.x.cast_const(),
            d.norm,
            t.z,
            k
        ));
        // Four lanes share the prewarmed 64-row head plan.
        let head_rows = if b == 4 && (5..64).contains(&out_rows) {
            64
        } else {
            out_rows
        };
        let head = (d.head, &d.head_lt);
        let logits_bf16 = lt_can(d, head_rows, H, head.1);
        if logits_bf16 {
            if head_rows > out_rows {
                let pad = t.z.wrapping_add(out_rows as usize * H as usize);
                ok!(cudaMemsetAsync(
                    pad.cast(),
                    0,
                    (head_rows - out_rows) as usize * H as usize * 4,
                    st
                ));
            }
            let q = match lt_quant(&t, t.z, head_rows, H, st) {
                Ok(q) => q,
                Err(rc) => return rc,
            };
            ok!(lt_gemm_bf16(
                d,
                head,
                &q,
                t.logits.cast(),
                head_rows,
                V,
                H,
                0,
                st
            ));
        } else {
            ok!(gemm_shared(
                d,
                &[(head, t.logits, V)],
                t.z,
                out_rows,
                H,
                &t,
                st
            ));
        }
        ok!(bf16_linear_any(
            d, d.selector, t.z, t.a, out_rows, RANK, H, &t, st
        ));

        let n_cand = out_rows as usize * TOP16_CHUNKS * TOP_K;
        let top_vals = t.gate;
        let top_idx = t.gate.wrapping_add(n_cand).cast::<i32>();
        let final_vals = t.gate.wrapping_add(2 * n_cand);
        let final_idx = final_vals
            .wrapping_add(out_rows as usize * TOP_K)
            .cast::<i32>();
        let chunk_grid = [TOP16_CHUNKS as u32, out_rows as u32, 1];
        let logits = t.logits.cast_const();
        ok!(if logits_bf16 {
            launch!(
                TOP16_CHUNKS_BF16,
                chunk_grid,
                256,
                0,
                st,
                logits,
                top_vals,
                top_idx
            )
        } else {
            launch!(
                TOP16_CHUNKS_F32,
                chunk_grid,
                256,
                0,
                st,
                logits,
                top_vals,
                top_idx
            )
        });
        ok!(launch!(
            TOP16_MERGE,
            out_grid,
            256,
            0,
            st,
            top_vals.cast_const(),
            top_idx.cast_const(),
            final_vals,
            final_idx,
        ));
        launch!(
            RERANK,
            [b as u32, 1, 1],
            256,
            0,
            st,
            final_vals.cast_const(),
            final_idx.cast_const(),
            t.a.cast_const(),
            d.pred,
            d.succ,
            d.anchors,
            d.ids,
            k,
        )
    }
}

pub unsafe fn barbatos_glimmer_df2_clear_cells(
    d: *const c_void,
    slot: i32,
    lo_pos: i32,
    hi_pos: i32,
    stream: *mut c_void,
) -> i32 {
    unsafe {
        let Some(d) = d.cast::<GdfDescriptor>().as_ref() else {
            return 0;
        };
        if slot < 0 || d.workspace.is_null() || d.ring_cap != RING_CAP || hi_pos <= lo_pos {
            return 0;
        }
        let cells = (hi_pos as i64 - lo_pos as i64).min(d.ring_cap as i64) as u32;
        let grid = [(cells * D as u32).div_ceil(256), 1, 1];
        for l in d
            .layers
            .iter()
            .filter(|l| !l.keys.is_null() && !l.values.is_null())
        {
            ok!(launch!(
                CLEAR_RING, grid, 256, 0, stream, l.keys, l.values, slot, d.ring_cap, lo_pos,
                hi_pos
            ));
        }
        0
    }
}
