//! Host wrappers for the Rust Glimmer kernels. Validation, grid sizing and dispatch follow
//! `cuda/src/glimmer_ops.cu` exactly. See [`crate::ffi::glimmer`] for each function's contract.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use super::{launch, Kernel};
use crate::ffi::glimmer::{
    BARBATOS_GLIMMER_ERR_ARG as ERR_ARG, BARBATOS_GLIMMER_GQA_SPLIT_PARTIAL_FLOATS,
    BARBATOS_GLIMMER_OK as OK,
};
use std::ffi::c_void;

const HEAD_DIM: i32 = 128;
const MAX_ROW_SMEM_ELEMS: i32 = 12032;
const ATTN_WARPS: i32 = 16;
const DECODE_ROW_THRESHOLD: i32 = 8;
const MERGE_WARPS: usize = 4;
/// Two blocks per SM on the 188-SM RTX PRO 6000.
const SPLIT_TARGET_CTAS: i64 = 376;
const SPLIT_HARD_CAP: i64 = 1024;
const _: () = assert!(BARBATOS_GLIMMER_GQA_SPLIT_PARTIAL_FLOATS == 136);

macro_rules! kernels {
    ($($id:ident = $name:literal;)+) => {
        $(static $id: Kernel = Kernel::new($name);)+
        pub(super) static ALL: &[&Kernel] = &[$(&$id),+];
    };
}
kernels! {
    EMBED = "rk_glimmer_embed_rmsnorm";
    RMSNORM = "rk_glimmer_rmsnorm";
    BF16_TO_F32 = "rk_glimmer_bf16_to_f32";
    POST_F32 = "rk_glimmer_post_ablate_rmsnorm_add_f32";
    POST_BF16 = "rk_glimmer_post_ablate_rmsnorm_add_bf16";
    QK_WRITE = "rk_glimmer_qk_norm_rope_kv_write";
    SPLIT_QKVG_F32 = "rk_glimmer_split_qkvg_f32";
    SPLIT_QKVG_BF16 = "rk_glimmer_split_qkvg_bf16";
    PREFILL_BF16 = "rk_glimmer_gqa_prefill_bf16";
    PREFILL_NVFP4 = "rk_glimmer_gqa_prefill_nvfp4";
    DECODE = "rk_glimmer_gqa_decode";
    DECODE_BF16_VEC = "rk_glimmer_gqa_decode_bf16_vec";
    SPLIT_BF16 = "rk_glimmer_gqa_split_bf16";
    SPLIT_NVFP4 = "rk_glimmer_gqa_split_nvfp4";
    SPLIT_MERGE = "rk_glimmer_gqa_split_merge";
    SOFTCAP_VEC4_CAPPED = "rk_glimmer_softcap_vec4_capped";
    SOFTCAP_VEC4_LINEAR = "rk_glimmer_softcap_vec4_linear";
    SOFTCAP_SCALAR_CAPPED = "rk_glimmer_softcap_scalar_capped";
    SOFTCAP_SCALAR_LINEAR = "rk_glimmer_softcap_scalar_linear";
    ARGMAX = "rk_glimmer_argmax";
    SAMPLE_F32 = "rk_glimmer_sample_f32";
    SAMPLE_BF16 = "rk_glimmer_sample_bf16";
    PENALTIES_F32 = "rk_glimmer_penalties_f32";
    PENALTIES_BF16 = "rk_glimmer_penalties_bf16";
}

fn aligned<T>(p: *const T, n: usize) -> bool {
    p.addr().is_multiple_of(n)
}

macro_rules! ensure {
    ($cond:expr) => {
        if !$cond {
            return ERR_ARG;
        }
    };
}
macro_rules! non_null {
    ($($p:expr),+) => { ensure!($(!$p.is_null())&&+) };
}

pub unsafe fn barbatos_glimmer_embed_rmsnorm_f32(
    embd_nvfp4: *const c_void,
    embd_gscale: f32,
    token_ids: *const i32,
    out_f32: *mut f32,
    rows: i32,
    n_embd: i32,
    n_vocab: i32,
    eps: f32,
    stream: *mut c_void,
) -> i32 {
    non_null!(embd_nvfp4, token_ids, out_f32);
    ensure!(rows >= 0 && n_vocab > 0);
    ensure!(n_embd > 0 && n_embd % 64 == 0 && n_embd <= MAX_ROW_SMEM_ELEMS);
    ensure!(aligned(out_f32, 16));
    if rows == 0 {
        return OK;
    }
    unsafe {
        launch!(
            EMBED,
            [rows as u32, 1, 1],
            256,
            n_embd as usize * 4,
            stream,
            embd_nvfp4,
            embd_gscale,
            token_ids,
            out_f32,
            n_embd,
            eps
        )
    }
}

pub unsafe fn barbatos_glimmer_rmsnorm_f32(
    x: *const f32,
    weight_f32: *const f32,
    out: *mut f32,
    rows: i32,
    dim: i32,
    eps: f32,
    stream: *mut c_void,
) -> i32 {
    non_null!(x, weight_f32, out);
    ensure!(rows >= 0 && dim > 0 && dim % 4 == 0);
    ensure!(aligned(x, 16) && aligned(weight_f32, 16) && aligned(out, 16));
    if rows == 0 {
        return OK;
    }
    unsafe {
        launch!(
            RMSNORM,
            [rows as u32, 1, 1],
            256,
            0,
            stream,
            x,
            weight_f32,
            out,
            dim,
            eps
        )
    }
}

/// Blocks needed for `items` work items at 256 threads per block, clamped to `[1, 65535]`.
fn grid_for(items: i64) -> u32 {
    ((items + 255) / 256).clamp(1, 65535) as u32
}

pub unsafe fn barbatos_glimmer_bf16_to_f32(
    in_bf16: *const u16,
    out_f32: *mut f32,
    n: i64,
    stream: *mut c_void,
) -> i32 {
    ensure!(n >= 0);
    non_null!(in_bf16, out_f32);
    ensure!(aligned(in_bf16, 16) && aligned(out_f32, 16));
    if n == 0 {
        return OK;
    }
    unsafe {
        launch!(
            BF16_TO_F32,
            [grid_for(n >> 3), 1, 1],
            256,
            0,
            stream,
            in_bf16,
            out_f32,
            n
        )
    }
}

unsafe fn post_ablate(
    kernel: &'static Kernel,
    src: *const c_void,
    src_align: usize,
    post_norm_w: *const f32,
    ablate_v: *const f32,
    ablate_s: *const f32,
    ablate_rank: i32,
    residual: *mut f32,
    rows: i32,
    dim: i32,
    post_eps: f32,
    stream: *mut c_void,
) -> i32 {
    non_null!(src, post_norm_w, residual);
    ensure!(rows >= 0 && dim > 0 && dim % 4 == 0 && dim <= MAX_ROW_SMEM_ELEMS);
    ensure!((0..=2).contains(&ablate_rank));
    ensure!(aligned(src, src_align) && aligned(post_norm_w, 16) && aligned(residual, 16));
    let rank = if !ablate_v.is_null() && !ablate_s.is_null() {
        ablate_rank
    } else {
        0
    };
    ensure!(rank == 0 || aligned(ablate_v, 16));
    if rows == 0 {
        return OK;
    }
    unsafe {
        launch!(
            kernel,
            [rows as u32, 1, 1],
            256,
            dim as usize * 4,
            stream,
            src,
            post_norm_w,
            ablate_v,
            ablate_s,
            rank,
            residual,
            dim,
            post_eps
        )
    }
}

pub unsafe fn barbatos_glimmer_post_ablate_rmsnorm_add_f32(
    sublayer_out: *const f32,
    post_norm_w: *const f32,
    ablate_v: *const f32,
    ablate_s: *const f32,
    ablate_rank: i32,
    residual_inout: *mut f32,
    rows: i32,
    dim: i32,
    post_eps: f32,
    stream: *mut c_void,
) -> i32 {
    unsafe {
        post_ablate(
            &POST_F32,
            sublayer_out.cast(),
            16,
            post_norm_w,
            ablate_v,
            ablate_s,
            ablate_rank,
            residual_inout,
            rows,
            dim,
            post_eps,
            stream,
        )
    }
}

pub unsafe fn barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32(
    sublayer_out_bf16: *const u16,
    post_norm_w: *const f32,
    ablate_v: *const f32,
    ablate_s: *const f32,
    ablate_rank: i32,
    residual_inout: *mut f32,
    rows: i32,
    dim: i32,
    post_eps: f32,
    stream: *mut c_void,
) -> i32 {
    unsafe {
        post_ablate(
            &POST_BF16,
            sublayer_out_bf16.cast(),
            8,
            post_norm_w,
            ablate_v,
            ablate_s,
            ablate_rank,
            residual_inout,
            rows,
            dim,
            post_eps,
            stream,
        )
    }
}

fn qk_args_ok(
    rows: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    is_swa: i32,
    kv_cap: i32,
    kv_nvfp4: i32,
) -> bool {
    rows >= 0
        && n_head > 0
        && n_head_kv > 0
        && (1..=HEAD_DIM).contains(&head_dim)
        && head_dim % 2 == 0
        && (kv_nvfp4 == 0 || head_dim == HEAD_DIM)
        && (is_swa == 0 || kv_cap > 0)
}

pub unsafe fn barbatos_glimmer_qk_norm_rope_kv_write_f32(
    q_inout: *mut f32,
    k_inout: *mut f32,
    v_in: *const f32,
    slot_ids: *const i32,
    positions: *const i32,
    slot_k_ptrs: *const u64,
    slot_v_ptrs: *const u64,
    rows: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    rms_eps: f32,
    qk_scale_factor: f32,
    rope_theta: f32,
    is_swa: i32,
    kv_cap: i32,
    kv_nvfp4: i32,
    stream: *mut c_void,
) -> i32 {
    non_null!(
        q_inout,
        k_inout,
        v_in,
        slot_ids,
        positions,
        slot_k_ptrs,
        slot_v_ptrs
    );
    ensure!(qk_args_ok(
        rows, n_head, n_head_kv, head_dim, is_swa, kv_cap, kv_nvfp4
    ));
    if rows == 0 {
        return OK;
    }
    unsafe {
        launch!(
            QK_WRITE,
            [rows as u32, (n_head + n_head_kv) as u32, 1],
            128,
            0,
            stream,
            q_inout,
            k_inout,
            v_in,
            slot_ids,
            positions,
            slot_k_ptrs,
            slot_v_ptrs,
            n_head,
            n_head_kv,
            head_dim,
            rms_eps,
            qk_scale_factor,
            rope_theta,
            is_swa,
            kv_cap,
            kv_nvfp4
        )
    }
}

unsafe fn split_qkvg(
    kernel: &'static Kernel,
    qkvg: *const c_void,
    q_out: *mut f32,
    gate_out: *mut f32,
    slot_ids: *const i32,
    positions: *const i32,
    slot_k_ptrs: *const u64,
    slot_v_ptrs: *const u64,
    rows: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    rms_eps: f32,
    qk_scale_factor: f32,
    rope_theta: f32,
    is_swa: i32,
    kv_cap: i32,
    kv_nvfp4: i32,
    stream: *mut c_void,
) -> i32 {
    non_null!(
        qkvg,
        q_out,
        gate_out,
        slot_ids,
        positions,
        slot_k_ptrs,
        slot_v_ptrs
    );
    ensure!(qk_args_ok(
        rows, n_head, n_head_kv, head_dim, is_swa, kv_cap, kv_nvfp4
    ));
    if rows == 0 {
        return OK;
    }
    unsafe {
        launch!(
            kernel,
            [rows as u32, (n_head + n_head_kv) as u32, 1],
            128,
            0,
            stream,
            qkvg,
            q_out,
            gate_out,
            slot_ids,
            positions,
            slot_k_ptrs,
            slot_v_ptrs,
            n_head,
            n_head_kv,
            head_dim,
            rms_eps,
            qk_scale_factor,
            rope_theta,
            is_swa,
            kv_cap,
            kv_nvfp4
        )
    }
}

pub unsafe fn barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_f32(
    qkvg_f32: *const f32,
    q_out: *mut f32,
    gate_out: *mut f32,
    slot_ids: *const i32,
    positions: *const i32,
    slot_k_ptrs: *const u64,
    slot_v_ptrs: *const u64,
    rows: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    rms_eps: f32,
    qk_scale_factor: f32,
    rope_theta: f32,
    is_swa: i32,
    kv_cap: i32,
    kv_nvfp4: i32,
    stream: *mut c_void,
) -> i32 {
    unsafe {
        split_qkvg(
            &SPLIT_QKVG_F32,
            qkvg_f32.cast(),
            q_out,
            gate_out,
            slot_ids,
            positions,
            slot_k_ptrs,
            slot_v_ptrs,
            rows,
            n_head,
            n_head_kv,
            head_dim,
            rms_eps,
            qk_scale_factor,
            rope_theta,
            is_swa,
            kv_cap,
            kv_nvfp4,
            stream,
        )
    }
}

pub unsafe fn barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_bf16(
    qkvg_bf16: *const u16,
    q_out: *mut f32,
    gate_out: *mut f32,
    slot_ids: *const i32,
    positions: *const i32,
    slot_k_ptrs: *const u64,
    slot_v_ptrs: *const u64,
    rows: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    rms_eps: f32,
    qk_scale_factor: f32,
    rope_theta: f32,
    is_swa: i32,
    kv_cap: i32,
    kv_nvfp4: i32,
    stream: *mut c_void,
) -> i32 {
    unsafe {
        split_qkvg(
            &SPLIT_QKVG_BF16,
            qkvg_bf16.cast(),
            q_out,
            gate_out,
            slot_ids,
            positions,
            slot_k_ptrs,
            slot_v_ptrs,
            rows,
            n_head,
            n_head_kv,
            head_dim,
            rms_eps,
            qk_scale_factor,
            rope_theta,
            is_swa,
            kv_cap,
            kv_nvfp4,
            stream,
        )
    }
}

/// Arguments common to every GQA attention path.
#[derive(Clone, Copy)]
struct Gqa {
    q: *const f32,
    gate: *const f32,
    slot_ids: *const i32,
    positions: *const i32,
    slot_k_ptrs: *const u64,
    slot_v_ptrs: *const u64,
    out: *mut f32,
    rows: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    attn_scale: f32,
    is_swa: i32,
    sliding_window: i32,
    kv_cap: i32,
    kv_nvfp4: i32,
    stream: *mut c_void,
}

impl Gqa {
    fn valid(&self) -> bool {
        !(self.q.is_null()
            || self.gate.is_null()
            || self.slot_ids.is_null()
            || self.positions.is_null()
            || self.slot_k_ptrs.is_null()
            || self.slot_v_ptrs.is_null()
            || self.out.is_null())
            && self.rows >= 0
            && self.n_head > 0
            && self.n_head_kv > 0
            && self.n_head % self.n_head_kv == 0
            && self.head_dim == HEAD_DIM
            && (self.is_swa == 0 || (self.sliding_window > 0 && self.kv_cap > 0))
            && aligned(self.q, 16)
            && aligned(self.gate, 16)
            && aligned(self.out, 16)
    }

    /// Uses the per-(row, head) decode kernel when the prefill grid would underfill 188 SMs.
    unsafe fn launch_standard(&self) -> i32 {
        let g = *self;
        let use_decode = g.rows <= DECODE_ROW_THRESHOLD
            || g.n_head / g.n_head_kv > ATTN_WARPS
            || (g.rows as i64 * g.n_head_kv as i64) < 188;
        let decode_grid = [g.rows as u32, g.n_head as u32, 1];
        let prefill_grid = [g.rows as u32, g.n_head_kv as u32, 1];
        unsafe {
            if use_decode && g.kv_nvfp4 != 0 {
                return launch!(
                    DECODE,
                    decode_grid,
                    256,
                    0,
                    g.stream,
                    g.q,
                    g.gate,
                    g.slot_ids,
                    g.positions,
                    g.slot_k_ptrs,
                    g.slot_v_ptrs,
                    g.out,
                    g.n_head,
                    g.n_head_kv,
                    g.head_dim,
                    g.attn_scale,
                    g.is_swa,
                    g.sliding_window,
                    g.kv_cap,
                    g.kv_nvfp4
                );
            }
            let (kernel, grid, block) = if use_decode {
                (&DECODE_BF16_VEC, decode_grid, 256)
            } else if g.kv_nvfp4 != 0 {
                (&PREFILL_NVFP4, prefill_grid, 512)
            } else {
                (&PREFILL_BF16, prefill_grid, 512)
            };
            launch!(
                kernel,
                grid,
                block,
                0,
                g.stream,
                g.q,
                g.gate,
                g.slot_ids,
                g.positions,
                g.slot_k_ptrs,
                g.slot_v_ptrs,
                g.out,
                g.n_head,
                g.n_head_kv,
                g.head_dim,
                g.attn_scale,
                g.is_swa,
                g.sliding_window,
                g.kv_cap
            )
        }
    }
}

pub unsafe fn barbatos_glimmer_gqa_attn_gate_f32(
    q: *const f32,
    gate: *const f32,
    slot_ids: *const i32,
    positions: *const i32,
    slot_k_ptrs: *const u64,
    slot_v_ptrs: *const u64,
    out: *mut f32,
    rows: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    attn_scale: f32,
    is_swa: i32,
    sliding_window: i32,
    kv_cap: i32,
    kv_nvfp4: i32,
    stream: *mut c_void,
) -> i32 {
    let g = Gqa {
        q,
        gate,
        slot_ids,
        positions,
        slot_k_ptrs,
        slot_v_ptrs,
        out,
        rows,
        n_head,
        n_head_kv,
        head_dim,
        attn_scale,
        is_swa,
        sliding_window,
        kv_cap,
        kv_nvfp4,
        stream,
    };
    ensure!(g.valid());
    if rows == 0 {
        return OK;
    }
    unsafe { g.launch_standard() }
}

fn split_count(rows: i32, n_head_kv: i32, max_splits: i32) -> i32 {
    let base = rows as i64 * n_head_kv as i64;
    if base <= 0 || max_splits <= 0 {
        return 1;
    }
    ((SPLIT_TARGET_CTAS + base - 1) / base)
        .max(1)
        .min(max_splits as i64)
        .min(SPLIT_HARD_CAP) as i32
}

pub unsafe fn barbatos_glimmer_gqa_attn_gate_splitk_f32(
    q: *const f32,
    gate: *const f32,
    slot_ids: *const i32,
    positions: *const i32,
    slot_k_ptrs: *const u64,
    slot_v_ptrs: *const u64,
    out: *mut f32,
    rows: i32,
    n_head: i32,
    n_head_kv: i32,
    head_dim: i32,
    attn_scale: f32,
    is_swa: i32,
    sliding_window: i32,
    kv_cap: i32,
    kv_nvfp4: i32,
    split_scratch: *mut c_void,
    max_splits: i32,
    stream: *mut c_void,
) -> i32 {
    let g = Gqa {
        q,
        gate,
        slot_ids,
        positions,
        slot_k_ptrs,
        slot_v_ptrs,
        out,
        rows,
        n_head,
        n_head_kv,
        head_dim,
        attn_scale,
        is_swa,
        sliding_window,
        kv_cap,
        kv_nvfp4,
        stream,
    };
    ensure!(g.valid() && max_splits > 0);
    if rows == 0 {
        return OK;
    }
    let n_splits = split_count(rows, n_head_kv, max_splits);
    if n_splits <= 1 || n_head / n_head_kv > ATTN_WARPS {
        return unsafe { g.launch_standard() };
    }
    ensure!(!split_scratch.is_null() && aligned(split_scratch, 16));
    let kernel = if kv_nvfp4 != 0 {
        &SPLIT_NVFP4
    } else {
        &SPLIT_BF16
    };
    unsafe {
        let rc = launch!(
            kernel,
            [rows as u32, n_head_kv as u32, n_splits as u32],
            512,
            0,
            stream,
            q,
            slot_ids,
            positions,
            slot_k_ptrs,
            slot_v_ptrs,
            split_scratch,
            n_head,
            n_head_kv,
            head_dim,
            attn_scale,
            is_swa,
            sliding_window,
            kv_cap,
            n_splits
        );
        if rc != 0 {
            return rc;
        }
        let blocks = (rows as usize * n_head as usize).div_ceil(MERGE_WARPS) as u32;
        launch!(
            SPLIT_MERGE,
            [blocks, 1, 1],
            128,
            0,
            stream,
            gate,
            split_scratch,
            out,
            rows,
            n_head,
            head_dim,
            n_splits
        )
    }
}

pub unsafe fn barbatos_glimmer_logits_softcap_f32(
    logits_inout: *mut f32,
    rows: i32,
    n_vocab: i32,
    output_multiplier: f32,
    softcap: f32,
    stream: *mut c_void,
) -> i32 {
    non_null!(logits_inout);
    ensure!(rows >= 0 && n_vocab > 0);
    if rows == 0 {
        return OK;
    }
    let n = rows as i64 * n_vocab as i64;
    let grid = [((n + 1023) / 1024).clamp(1, 65535) as u32, 1, 1];
    let capped = softcap > 0.0;
    unsafe {
        if aligned(logits_inout, 16) {
            let kernel = if capped {
                &SOFTCAP_VEC4_CAPPED
            } else {
                &SOFTCAP_VEC4_LINEAR
            };
            launch!(
                kernel,
                grid,
                256,
                0,
                stream,
                logits_inout,
                n >> 2,
                (n & 3) as i32,
                output_multiplier,
                softcap
            )
        } else {
            let kernel = if capped {
                &SOFTCAP_SCALAR_CAPPED
            } else {
                &SOFTCAP_SCALAR_LINEAR
            };
            launch!(
                kernel,
                grid,
                256,
                0,
                stream,
                logits_inout,
                n,
                output_multiplier,
                softcap
            )
        }
    }
}

pub unsafe fn barbatos_glimmer_argmax_f32(
    logits: *const f32,
    out_ids: *mut i32,
    rows: i32,
    n_vocab: i32,
    stream: *mut c_void,
) -> i32 {
    non_null!(logits, out_ids);
    ensure!(rows >= 0 && n_vocab > 0);
    if rows == 0 {
        return OK;
    }
    unsafe {
        launch!(
            ARGMAX,
            [rows as u32, 1, 1],
            256,
            0,
            stream,
            logits,
            out_ids,
            n_vocab
        )
    }
}

unsafe fn sample(
    kernel: &'static Kernel,
    logits: *const c_void,
    out_ids: *mut i32,
    rows: i32,
    n_vocab: i32,
    mult: f32,
    softcap: f32,
    params: *const c_void,
    stream: *mut c_void,
) -> i32 {
    non_null!(logits, out_ids);
    ensure!(rows >= 0 && n_vocab > 0 && aligned(params, 16));
    if rows == 0 {
        return OK;
    }
    unsafe {
        launch!(
            kernel,
            [rows as u32, 1, 1],
            256,
            0,
            stream,
            logits,
            out_ids,
            rows,
            n_vocab,
            mult,
            softcap,
            params
        )
    }
}

pub unsafe fn barbatos_glimmer_softcap_and_sample_f32(
    logits: *const f32,
    out_ids: *mut i32,
    rows: i32,
    n_vocab: i32,
    output_multiplier: f32,
    softcap: f32,
    sample_params_dev: *const c_void,
    stream: *mut c_void,
) -> i32 {
    unsafe {
        sample(
            &SAMPLE_F32,
            logits.cast(),
            out_ids,
            rows,
            n_vocab,
            output_multiplier,
            softcap,
            sample_params_dev,
            stream,
        )
    }
}

pub unsafe fn barbatos_glimmer_softcap_and_sample_bf16(
    logits_bf16: *const c_void,
    out_ids: *mut i32,
    rows: i32,
    n_vocab: i32,
    output_multiplier: f32,
    softcap: f32,
    sample_params_dev: *const c_void,
    stream: *mut c_void,
) -> i32 {
    unsafe {
        sample(
            &SAMPLE_BF16,
            logits_bf16,
            out_ids,
            rows,
            n_vocab,
            output_multiplier,
            softcap,
            sample_params_dev,
            stream,
        )
    }
}

unsafe fn penalties_launch(
    kernel: &'static Kernel,
    logits: *mut c_void,
    counts: *const i32,
    token_ids: *const i32,
    penalties: *const f32,
    rows: i32,
    n_vocab: i32,
    max_per_row: i32,
    mult: f32,
    softcap: f32,
    stream: *mut c_void,
) -> i32 {
    non_null!(logits, counts, token_ids, penalties);
    ensure!(rows >= 0 && n_vocab > 0 && max_per_row > 0);
    if rows == 0 {
        return OK;
    }
    unsafe {
        launch!(
            kernel,
            [rows as u32, 1, 1],
            256,
            0,
            stream,
            logits,
            counts,
            token_ids,
            penalties,
            rows,
            n_vocab,
            max_per_row,
            mult,
            softcap
        )
    }
}

pub unsafe fn barbatos_glimmer_apply_penalties_bf16(
    logits_bf16: *mut c_void,
    counts: *const i32,
    token_ids: *const i32,
    penalties: *const f32,
    rows: i32,
    n_vocab: i32,
    max_per_row: i32,
    output_multiplier: f32,
    softcap: f32,
    stream: *mut c_void,
) -> i32 {
    unsafe {
        penalties_launch(
            &PENALTIES_BF16,
            logits_bf16,
            counts,
            token_ids,
            penalties,
            rows,
            n_vocab,
            max_per_row,
            output_multiplier,
            softcap,
            stream,
        )
    }
}

pub unsafe fn barbatos_glimmer_apply_penalties_f32(
    logits_f32: *mut f32,
    counts: *const i32,
    token_ids: *const i32,
    penalties: *const f32,
    rows: i32,
    n_vocab: i32,
    max_per_row: i32,
    stream: *mut c_void,
) -> i32 {
    unsafe {
        penalties_launch(
            &PENALTIES_F32,
            logits_f32.cast(),
            counts,
            token_ids,
            penalties,
            rows,
            n_vocab,
            max_per_row,
            1.0,
            0.0,
            stream,
        )
    }
}
