//! Host wrappers for the Rust Glimmer DFlash-2 kernels (`gdf_*` in the
//! embedded cubin), mirroring the `__global__` kernels of
//! `cuda/src/glimmer_dflash2.cu` one-for-one, in launch order.
//!
//! Only the device kernels are ported here. The `barbatos_glimmer_df2_*` entry
//! points (`workspace_bytes`, `commit*`, `forward`, `clear_cells`) keep calling
//! cuBLASLt through the C++ implementation (see [`crate::rk::switch`]); these
//! wrappers expose the individual kernels to a future Rust driver loop.
//!
//! A `GdfMatrix { const uint8_t *data; float scale; }` is flattened in field
//! order into `data` then `scale`; every other argument is unchanged from the
//! C++ kernel signature. Sizing parameters that a kernel itself does not
//! take but that size its launch (e.g. `rows` for `embed_kernel`) are taken
//! extra, before `stream`, and the grid/block follow the C++ call sites.
//! Wrappers return `0` on success, `-1` on invalid arguments, or the CUDA
//! driver error from the launch.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use super::{launch, Kernel};
use std::ffi::c_void;

const H: i32 = 6656;
const D: i32 = 1024;
const K_BLOCK: i32 = 16;
const K_LAYERS: i32 = 5;
const K_KV_HEADS: i32 = 8;
const K_ATTN_SPLITS: i32 = 8;
const K_TOP16_CHUNKS: i32 = 32;

macro_rules! kernels {
    ($($id:ident = $name:literal;)+) => {
        $(static $id: Kernel = Kernel::new($name);)+
        pub(super) static ALL: &[&Kernel] = &[$(&$id),+];
    };
}
kernels! {
    EMBED = "gdf_embed_kernel";
    NORM = "gdf_norm_kernel";
    BF16_LINEAR = "gdf_bf16_linear_kernel";
    NVFP4_LINEAR = "gdf_nvfp4_linear_kernel";
    CONV_F32 = "gdf_conv_kernel";
    CONV_BF16 = "gdf_conv_kernel_bf16";
    SILU_MUL = "gdf_silu_mul_kernel";
    SILU_MUL_BF16_F32 = "gdf_silu_mul_kernel_bf16_to_f32";
    QK_NORM_ROPE = "gdf_qk_norm_rope_kernel";
    COMMIT_KV = "gdf_commit_kv_kernel";
    ATTN_SPLITK = "gdf_attn_splitk_bf16_kernel";
    ATTN_MERGE = "gdf_attn_splitk_merge_kernel";
    EXTRACT_F32 = "gdf_extract_top16_chunks_kernel";
    EXTRACT_BF16 = "gdf_extract_top16_chunks_kernel_bf16";
    MERGE_TOP16 = "gdf_merge_top16_rows_kernel";
    RERANK_TOP16 = "gdf_rerank_top16_kernel";
    GATHER_TAPS = "gdf_gather_taps_kernel";
    GATHER_TAPS_INDEXED = "gdf_gather_taps_indexed_kernel";
    CLEAR_RING = "gdf_clear_ring_kernel";
}

fn grid_for(items: i64) -> u32 {
    ((items + 255) / 256).clamp(1, 65535) as u32
}

/// `embed_kernel<<<rows, 256>>>`: NVFP4 embedding gather for one row per CTA.
pub unsafe fn gdf_embed_kernel(
    w_data: *const u8, w_scale: f32, anchors: *const i32, x: *mut f32, rows: i32,
    stream: *mut c_void,
) -> i32 {
    if rows < 0 || w_data.is_null() || anchors.is_null() || x.is_null() {
        return -1;
    }
    if rows == 0 {
        return 0;
    }
    unsafe { launch!(EMBED, [rows as u32, 1, 1], 256, 0, stream, w_data, w_scale, anchors, x) }
}

/// `norm_kernel<<<n, 256>>>`: per-row RMSNorm of `[n][H]`; `k == 0` writes all
/// rows, `k > 0` skips to block rows (see the C++ kernel).
pub unsafe fn gdf_norm_kernel(
    x: *const f32, w: *const f32, y: *mut f32, rows: i32, k: i32, stream: *mut c_void,
) -> i32 {
    if rows < 0 || k < 0 || x.is_null() || w.is_null() || y.is_null() {
        return -1;
    }
    if rows == 0 {
        return 0;
    }
    unsafe { launch!(NORM, [rows as u32, 1, 1], 256, 0, stream, x, w, y, k) }
}

/// `bf16_linear_kernel<<<dim3((m + 7) / 8, rows), 256>>>`: BF16 weight GEMM.
pub unsafe fn gdf_bf16_linear_kernel(
    w: *const u16, x: *const f32, y: *mut f32, rows: i32, m: i32, n: i32,
    stream: *mut c_void,
) -> i32 {
    if rows < 0 || m <= 0 || n <= 0 || w.is_null() || x.is_null() || y.is_null() {
        return -1;
    }
    if rows == 0 {
        return 0;
    }
    unsafe {
        launch!(BF16_LINEAR, [(m as u32).div_ceil(8), rows as u32, 1], 256, 0, stream, w, x, y, rows, m, n)
    }
}

/// `nvfp4_linear_kernel<<<dim3((m + 7) / 8, rows), 256>>>`: NVFP4 scalar
/// fallback GEMM. The `GdfMatrix` is flattened in field order.
pub unsafe fn gdf_nvfp4_linear_kernel(
    w_data: *const u8, w_scale: f32, x: *const f32, y: *mut f32, rows: i32, m: i32, n: i32,
    stream: *mut c_void,
) -> i32 {
    if rows < 0 || m <= 0 || n <= 0 || w_data.is_null() || x.is_null() || y.is_null() {
        return -1;
    }
    if rows == 0 {
        return 0;
    }
    unsafe {
        launch!(NVFP4_LINEAR, [(m as u32).div_ceil(8), rows as u32, 1], 256, 0, stream,
            w_data, w_scale, x, y, rows, m, n)
    }
}

unsafe fn conv(
    kernel: &'static Kernel,
    z_ptr: *const c_void, dyn_ptr: *const f32, base: *const f32, y: *mut f32,
    post: i32, rows: i32, stream: *mut c_void,
) -> i32 {
    if rows < 0 || post != 0 && post != 1 || z_ptr.is_null() || dyn_ptr.is_null()
        || base.is_null() || y.is_null()
    {
        return -1;
    }
    if rows == 0 {
        return 0;
    }
    unsafe { launch!(kernel, [rows as u32, 1, 1], 256, 0, stream, z_ptr, dyn_ptr, base, y, post, rows) }
}

/// `conv_kernel<false><<<rows, 256>>>`: F32 dynamic 2-tap group-16 convolution.
pub unsafe fn gdf_conv_kernel(
    z_ptr: *const c_void, dyn_ptr: *const f32, base: *const f32, y: *mut f32,
    post: i32, rows: i32, stream: *mut c_void,
) -> i32 {
    unsafe { conv(&CONV_F32, z_ptr, dyn_ptr, base, y, post, rows, stream) }
}

/// `conv_kernel<true><<<rows, 256>>>`: BF16-input dynamic convolution.
pub unsafe fn gdf_conv_kernel_bf16(
    z_ptr: *const c_void, dyn_ptr: *const f32, base: *const f32, y: *mut f32,
    post: i32, rows: i32, stream: *mut c_void,
) -> i32 {
    unsafe { conv(&CONV_BF16, z_ptr, dyn_ptr, base, y, post, rows, stream) }
}

/// `silu_mul_kernel<<<n / 256, 256>>>` (C++ launches `rows * I / 256`).
/// `n` is the total element count of the gate/up buffers.
pub unsafe fn gdf_silu_mul_kernel(gate: *mut f32, up: *const f32, n: i64, stream: *mut c_void) -> i32 {
    if n < 0 || gate.is_null() || up.is_null() {
        return -1;
    }
    if n == 0 {
        return 0;
    }
    unsafe { launch!(SILU_MUL, [grid_for(n), 1, 1], 256, 0, stream, gate, up, n) }
}

/// `silu_mul_bf16_to_f32_kernel<<<(n + 255) / 256, 256>>>` (C++ passes `n`).
pub unsafe fn gdf_silu_mul_bf16_to_f32_kernel(
    g_bf16: *const u16, u_bf16: *const u16, out_f32: *mut f32, n: i32,
    stream: *mut c_void,
) -> i32 {
    if n < 0 || g_bf16.is_null() || u_bf16.is_null() || out_f32.is_null() {
        return -1;
    }
    if n == 0 {
        return 0;
    }
    unsafe {
        launch!(SILU_MUL_BF16_F32, [grid_for(n as i64), 1, 1], 256, 0, stream,
            g_bf16, u_bf16, out_f32, n)
    }
}

/// `qk_norm_rope_kernel<<<dim3(heads, rows), 64>>>`: per-head RMSNorm + NEOX
/// RoPE. `heads` is the kernel's second argument name kept as `heads`.
pub unsafe fn gdf_qk_norm_rope_kernel(
    x: *mut f32, norm_w: *const f32, positions: *const i32, heads: i32,
    rows: i32, stream: *mut c_void,
) -> i32 {
    if rows < 0 || heads <= 0 || x.is_null() || norm_w.is_null() || positions.is_null() {
        return -1;
    }
    if rows == 0 {
        return 0;
    }
    unsafe {
        launch!(QK_NORM_ROPE, [heads as u32, rows as u32, 1], 64, 0, stream,
            x, norm_w, positions, heads)
    }
}

/// `commit_kv_kernel<<<dim3(kKVHeads, n), 64>>>`: ring write of K/V rows.
pub unsafe fn gdf_commit_kv_kernel(
    k: *const f32, v: *const f32, k_norm: *const f32, pairs: *const i32,
    slot_base: i32, pos_base: i32, keys: *mut u16, values: *mut u16, cap: i32,
    n: i32, stream: *mut c_void,
) -> i32 {
    if n < 0 || cap <= 0 || k.is_null() || v.is_null() || k_norm.is_null()
        || pairs.is_null() || keys.is_null() || values.is_null()
    {
        return -1;
    }
    if n == 0 {
        return 0;
    }
    unsafe {
        launch!(COMMIT_KV, [K_KV_HEADS as u32, n as u32, 1], 64, 0, stream,
            k, v, k_norm, pairs, slot_base, pos_base, keys, values, cap)
    }
}

/// `attn_splitk_bf16_kernel<<<dim3(kKVHeads, kAttnSplits, b), 512>>>`.
pub unsafe fn gdf_attn_splitk_bf16_kernel(
    q: *const f32, k_block: *const f32, v_block: *const f32,
    keys: *const u16, values: *const u16, positions: *const i32,
    slot_ids: *const i32, p_acc: *mut f32, p_m: *mut f32, p_l: *mut f32,
    cap: i32, b: i32, stream: *mut c_void,
) -> i32 {
    if b < 1 || cap <= 0 || q.is_null() || k_block.is_null() || v_block.is_null()
        || keys.is_null() || values.is_null() || positions.is_null()
        || p_acc.is_null() || p_m.is_null() || p_l.is_null()
    {
        // `slot_ids` may be null (C++ falls back to `b`).
        return -1;
    }
    unsafe {
        launch!(ATTN_SPLITK,
            [K_KV_HEADS as u32, K_ATTN_SPLITS as u32, b as u32], 512, 0, stream,
            q, k_block, v_block, keys, values, positions, slot_ids, p_acc, p_m,
            p_l, cap)
    }
}

/// `attn_splitk_merge_kernel<<<dim3(kKVHeads, kBlock, b), 128>>>`.
pub unsafe fn gdf_attn_splitk_merge_kernel(
    p_acc: *const f32, p_m: *const f32, p_l: *const f32, out: *mut f32,
    b: i32, stream: *mut c_void,
) -> i32 {
    if b < 1 || p_acc.is_null() || p_m.is_null() || p_l.is_null() || out.is_null() {
        return -1;
    }
    unsafe {
        launch!(ATTN_MERGE,
            [K_KV_HEADS as u32, K_BLOCK as u32, b as u32], 128, 0, stream,
            p_acc, p_m, p_l, out)
    }
}

/// `extract_top16_chunks_kernel<false><<<dim3(32, out_rows), 256>>>`.
pub unsafe fn gdf_extract_top16_chunks_kernel(
    logits_ptr: *const c_void, top_vals: *mut f32, top_idx: *mut i32,
    out_rows: i32, stream: *mut c_void,
) -> i32 {
    if out_rows < 0 || logits_ptr.is_null() || top_vals.is_null() || top_idx.is_null() {
        return -1;
    }
    if out_rows == 0 {
        return 0;
    }
    unsafe {
        launch!(EXTRACT_F32,
            [K_TOP16_CHUNKS as u32, out_rows as u32, 1], 256, 0, stream,
            logits_ptr, top_vals, top_idx)
    }
}

/// `extract_top16_chunks_kernel<true><<<dim3(32, out_rows), 256>>>`.
pub unsafe fn gdf_extract_top16_chunks_kernel_bf16(
    logits_ptr: *const c_void, top_vals: *mut f32, top_idx: *mut i32,
    out_rows: i32, stream: *mut c_void,
) -> i32 {
    if out_rows < 0 || logits_ptr.is_null() || top_vals.is_null() || top_idx.is_null() {
        return -1;
    }
    if out_rows == 0 {
        return 0;
    }
    unsafe {
        launch!(EXTRACT_BF16,
            [K_TOP16_CHUNKS as u32, out_rows as u32, 1], 256, 0, stream,
            logits_ptr, top_vals, top_idx)
    }
}

/// `merge_top16_rows_kernel<<<out_rows, 256>>>`.
pub unsafe fn gdf_merge_top16_rows_kernel(
    top_vals: *const f32, top_idx: *const i32, final_vals: *mut f32,
    final_idx: *mut i32, out_rows: i32, stream: *mut c_void,
) -> i32 {
    if out_rows < 0 || top_vals.is_null() || top_idx.is_null()
        || final_vals.is_null() || final_idx.is_null()
    {
        return -1;
    }
    if out_rows == 0 {
        return 0;
    }
    unsafe {
        launch!(MERGE_TOP16,
            [out_rows as u32, 1, 1], 256, 0, stream,
            top_vals, top_idx, final_vals, final_idx)
    }
}

/// `rerank_top16_kernel<<<b, 256>>>` (C++ passes the batch as `k` in the call
/// signature; here it is the same `k` argument plus the grid size `b`, which
/// the C++ launch uses as blockIdx.x).
pub unsafe fn gdf_rerank_top16_kernel(
    final_vals: *const f32, final_idx: *const i32, g: *const f32,
    pred: *const u16, succ: *const u16, anchors: *const i32, ids: *mut i32,
    k: i32, b: i32, stream: *mut c_void,
) -> i32 {
    if b < 1 || k < 0 || final_vals.is_null() || final_idx.is_null() || g.is_null()
        || pred.is_null() || succ.is_null() || anchors.is_null() || ids.is_null()
    {
        return -1;
    }
    unsafe {
        launch!(RERANK_TOP16,
            [b as u32, 1, 1], 256, 0, stream,
            final_vals, final_idx, g, pred, succ, anchors, ids, k)
    }
}

unsafe fn gather(
    taps: *const f32, src_rows: *const i32, n: i32,
    token_stride: i32, tap_stride: i32, dst: *mut f32, stream: *mut c_void,
) -> i32 {
    if n < 0 || token_stride < H || tap_stride < H || taps.is_null() || dst.is_null() {
        return -1;
    }
    if n == 0 {
        return 0;
    }
    let blocks = grid_for(n as i64 * K_LAYERS as i64 * H as i64);
    unsafe {
        if src_rows.is_null() {
            launch!(GATHER_TAPS, [blocks, 1, 1], 256, 0, stream,
                taps, n, token_stride, tap_stride, dst)
        } else {
            launch!(GATHER_TAPS_INDEXED, [blocks, 1, 1], 256, 0, stream,
                taps, src_rows, n, token_stride, tap_stride, dst)
        }
    }
}

/// `gather_taps_kernel` (unindexed). Kept separate from the indexed variant so
/// a null `src_rows` is not silently treated as row 0.
pub unsafe fn gdf_gather_taps_kernel(
    taps: *const f32, n: i32, token_stride: i32, tap_stride: i32,
    dst: *mut f32, stream: *mut c_void,
) -> i32 {
    unsafe { gather(taps, std::ptr::null(), n, token_stride, tap_stride, dst, stream) }
}

/// `gather_taps_indexed_kernel`.
pub unsafe fn gdf_gather_taps_indexed_kernel(
    taps: *const f32, src_rows: *const i32, n: i32,
    token_stride: i32, tap_stride: i32, dst: *mut f32, stream: *mut c_void,
) -> i32 {
    if src_rows.is_null() {
        return -1;
    }
    unsafe { gather(taps, src_rows, n, token_stride, tap_stride, dst, stream) }
}

/// `clear_ring_kernel<<<blocks, 256>>>` where blocks cover `n_cells * D`
/// (C++ computes `n_cells` from the span and `cap`).
pub unsafe fn gdf_clear_ring_kernel(
    keys: *mut u16, values: *mut u16, slot: i32, cap: i32,
    lo_pos: i32, hi_pos: i32, stream: *mut c_void,
) -> i32 {
    if slot < 0 || cap <= 0 || keys.is_null() || values.is_null() || hi_pos <= lo_pos {
        return -1;
    }
    let span = hi_pos - lo_pos;
    let n_cells = if span >= cap { cap } else { span.max(0) };
    if n_cells <= 0 {
        return 0;
    }
    unsafe {
        launch!(CLEAR_RING,
            [grid_for(n_cells as i64 * D as i64), 1, 1], 256, 0, stream,
            keys, values, slot, cap, lo_pos, hi_pos)
    }
}
