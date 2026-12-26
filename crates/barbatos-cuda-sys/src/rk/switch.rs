//! Runtime choice between the C++ and Rust versions of each ported entry point.
//!
//! `crate::ffi` re-exports these over the raw C declarations when the `rust-kernels` feature is on,
//! so engine code does not change. The default is C++; set `BARBATOS_RUST_KERNELS=1` for Rust.
//!
//! The choice is read once. CUDA graphs bake in whichever kernel they captured, so switching
//! mid-process would silently mix the two.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use super::{glimmer as rust, glimmer_cublaslt as rust_lt, glimmer_dflash2 as rust_df2};
use crate::ffi::{glimmer as cpp, glimmer_cublaslt as cpp_lt, glimmer_dflash2 as cpp_df2};
use std::ffi::c_void;
use std::sync::OnceLock;

/// Whether ported entry points run the Rust kernels in this process.
pub fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("BARBATOS_RUST_KERNELS")
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "on"))
    })
}

macro_rules! switch {
    ($(fn $f:ident($($a:ident: $t:ty),+ $(,)?);)+) => {$(
        pub unsafe fn $f($($a: $t),+) -> i32 {
            unsafe { if enabled() { rust::$f($($a),+) } else { cpp::$f($($a),+) } }
        }
    )+};
}

switch! {
    fn barbatos_glimmer_embed_rmsnorm_f32(
        embd_nvfp4: *const c_void, embd_gscale: f32, token_ids: *const i32, out_f32: *mut f32,
        rows: i32, n_embd: i32, n_vocab: i32, eps: f32, stream: *mut c_void,
    );
    fn barbatos_glimmer_rmsnorm_f32(
        x: *const f32, weight_f32: *const f32, out: *mut f32, rows: i32, dim: i32, eps: f32,
        stream: *mut c_void,
    );
    fn barbatos_glimmer_bf16_to_f32(
        in_bf16: *const u16, out_f32: *mut f32, n: i64, stream: *mut c_void,
    );
    fn barbatos_glimmer_post_ablate_rmsnorm_add_f32(
        sublayer_out: *const f32, post_norm_w: *const f32, ablate_v: *const f32, ablate_s: *const f32,
        ablate_rank: i32, residual_inout: *mut f32, rows: i32, dim: i32, post_eps: f32,
        stream: *mut c_void,
    );
    fn barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32(
        sublayer_out_bf16: *const u16, post_norm_w: *const f32, ablate_v: *const f32,
        ablate_s: *const f32, ablate_rank: i32, residual_inout: *mut f32, rows: i32, dim: i32,
        post_eps: f32, stream: *mut c_void,
    );
    fn barbatos_glimmer_qk_norm_rope_kv_write_f32(
        q_inout: *mut f32, k_inout: *mut f32, v_in: *const f32, slot_ids: *const i32,
        positions: *const i32, slot_k_ptrs: *const u64, slot_v_ptrs: *const u64, rows: i32,
        n_head: i32, n_head_kv: i32, head_dim: i32, rms_eps: f32, qk_scale_factor: f32,
        rope_theta: f32, is_swa: i32, kv_cap: i32, kv_nvfp4: i32, stream: *mut c_void,
    );
    fn barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_f32(
        qkvg_f32: *const f32, q_out: *mut f32, gate_out: *mut f32, slot_ids: *const i32,
        positions: *const i32, slot_k_ptrs: *const u64, slot_v_ptrs: *const u64, rows: i32,
        n_head: i32, n_head_kv: i32, head_dim: i32, rms_eps: f32, qk_scale_factor: f32,
        rope_theta: f32, is_swa: i32, kv_cap: i32, kv_nvfp4: i32, stream: *mut c_void,
    );
    fn barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_bf16(
        qkvg_bf16: *const u16, q_out: *mut f32, gate_out: *mut f32, slot_ids: *const i32,
        positions: *const i32, slot_k_ptrs: *const u64, slot_v_ptrs: *const u64, rows: i32,
        n_head: i32, n_head_kv: i32, head_dim: i32, rms_eps: f32, qk_scale_factor: f32,
        rope_theta: f32, is_swa: i32, kv_cap: i32, kv_nvfp4: i32, stream: *mut c_void,
    );
    fn barbatos_glimmer_gqa_attn_gate_f32(
        q: *const f32, gate: *const f32, slot_ids: *const i32, positions: *const i32,
        slot_k_ptrs: *const u64, slot_v_ptrs: *const u64, out: *mut f32, rows: i32, n_head: i32,
        n_head_kv: i32, head_dim: i32, attn_scale: f32, is_swa: i32, sliding_window: i32, kv_cap: i32,
        kv_nvfp4: i32, stream: *mut c_void,
    );
    fn barbatos_glimmer_gqa_attn_gate_splitk_f32(
        q: *const f32, gate: *const f32, slot_ids: *const i32, positions: *const i32,
        slot_k_ptrs: *const u64, slot_v_ptrs: *const u64, out: *mut f32, rows: i32, n_head: i32,
        n_head_kv: i32, head_dim: i32, attn_scale: f32, is_swa: i32, sliding_window: i32, kv_cap: i32,
        kv_nvfp4: i32, split_scratch: *mut c_void, max_splits: i32, stream: *mut c_void,
    );
    fn barbatos_glimmer_logits_softcap_f32(
        logits_inout: *mut f32, rows: i32, n_vocab: i32, output_multiplier: f32, softcap: f32,
        stream: *mut c_void,
    );
    fn barbatos_glimmer_argmax_f32(
        logits: *const f32, out_ids: *mut i32, rows: i32, n_vocab: i32, stream: *mut c_void,
    );
    fn barbatos_glimmer_softcap_and_sample_f32(
        logits: *const f32, out_ids: *mut i32, rows: i32, n_vocab: i32, output_multiplier: f32,
        softcap: f32, sample_params_dev: *const c_void, stream: *mut c_void,
    );
    fn barbatos_glimmer_softcap_and_sample_bf16(
        logits_bf16: *const c_void, out_ids: *mut i32, rows: i32, n_vocab: i32, output_multiplier: f32,
        softcap: f32, sample_params_dev: *const c_void, stream: *mut c_void,
    );
    fn barbatos_glimmer_apply_penalties_bf16(
        logits_bf16: *mut c_void, counts: *const i32, token_ids: *const i32, penalties: *const f32,
        rows: i32, n_vocab: i32, max_per_row: i32, output_multiplier: f32, softcap: f32,
        stream: *mut c_void,
    );
    fn barbatos_glimmer_apply_penalties_f32(
        logits_f32: *mut f32, counts: *const i32, token_ids: *const i32, penalties: *const f32,
        rows: i32, n_vocab: i32, max_per_row: i32, stream: *mut c_void,
    );
}

macro_rules! fa2_switch {
    ($(fn $f:ident($($a:ident: $t:ty),* $(,)?) -> $ret:ty;)+) => {$(
        pub unsafe fn $f($($a: $t),*) -> $ret {
            unsafe {
                if enabled() { super::glimmer_fa2::$f($($a),*) }
                else { crate::ffi::glimmer_fa2::$f($($a),*) }
            }
        }
    )+};
}

fa2_switch! {
    fn barbatos_glimmer_fa2_prefill_gate_f32(
        q_f32: *const f32,
        gate_f32: *const f32,
        slot_ids: *const i32,
        positions: *const i32,
        k_ptrs: *const *const c_void,
        v_ptrs: *const *const c_void,
        out_f32: *mut f32,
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
    ) -> i32;

    fn barbatos_glimmer_fa2_prefill_slot_gate_f32(
        q_f32: *const f32,
        gate_f32: *const f32,
        slot_id: i32,
        pos_start: i32,
        k_slot_ptr: *const c_void,
        v_slot_ptr: *const c_void,
        out_f32: *mut f32,
        q_len: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        attn_scale: f32,
        is_swa: i32,
        sliding_window: i32,
        kv_cap: i32,
        kv_nvfp4: i32,
        stream: *mut c_void,
    ) -> i32;

    fn barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32(
        q_f32: *const f32,
        gate_f32: *const f32,
        slot_id: i32,
        pos_start: i32,
        k_slot_ptr: *const c_void,
        v_slot_ptr: *const c_void,
        out_f32: *mut f32,
        q_len: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        attn_scale: f32,
        is_swa: i32,
        sliding_window: i32,
        kv_cap: i32,
        kv_nvfp4: i32,
        partial_scratch: *mut c_void,
        max_splits: i32,
        stream: *mut c_void,
    ) -> i32;

    fn barbatos_glimmer_fa2_prewarm() -> i32;

    fn barbatos_glimmer_fa2_verify_splitk_gate_f32(
        q_f32: *const f32,
        gate_f32: *const f32,
        slot_ids: *const i32,
        positions: *const i32,
        slot_k_ptrs: *const u64,
        slot_v_ptrs: *const u64,
        out_f32: *mut f32,
        n_runs: i32,
        run_len: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        attn_scale: f32,
        is_swa: i32,
        sliding_window: i32,
        kv_cap: i32,
        kv_nvfp4: i32,
        partial_scratch: *mut c_void,
        max_splits: i32,
        stream: *mut c_void,
    ) -> i32;

    fn barbatos_glimmer_fa2_splitk_scratch_bytes(
        q_len: i32,
        n_head: i32,
        max_splits: i32,
    ) -> usize;
}

macro_rules! switch_lt {
    ($($(#[$m:meta])* fn $f:ident($($a:ident: $t:ty),+ $(,)?);)+) => {$(
        pub unsafe fn $f($($a: $t),+) -> i32 {
            unsafe { if enabled() { rust_lt::$f($($a),+) } else { cpp_lt::$f($($a),+) } }
        }
    )+};
}

switch_lt! {
    fn barbatos_glimmer_lt_convert_weight(
        w_36b_nvfp4: *const c_void, dst_codes: *mut u8, dst_swizzled_scales: *mut u8,
        out_dim: i32, in_dim: i32, stream: *mut c_void,
    );
    fn barbatos_glimmer_lt_quant_f32(
        x_f32: *const f32, dst_codes: *mut u8, dst_swizzled_scales: *mut u8,
        dst_a_gscale_dev: *mut f32, rows: i32, k: i32, stream: *mut c_void,
    );
    fn barbatos_glimmer_lt_swiglu_quant_f32(
        gate_up_f32: *const f32, dst_codes: *mut u8, dst_swizzled_scales: *mut u8,
        dst_gscale_dev: *mut f32, rows: i32, n_ff: i32, stream: *mut c_void,
    );
    fn barbatos_glimmer_lt_swiglu_quant_bf16(
        gate_up_bf16: *const c_void, dst_codes: *mut u8, dst_swizzled_scales: *mut u8,
        dst_gscale_dev: *mut f32, rows: i32, n_ff: i32, stream: *mut c_void,
    );
    #[allow(clippy::too_many_arguments)]
    fn barbatos_glimmer_lt_rmsnorm_quant_f32(
        x_f32: *const f32, norm_w_f32: *const f32, eps: f32, static_a_gscale: f32,
        x_norm_scratch_opt: *mut f32, dst_codes: *mut u8, dst_swizzled_scales: *mut u8,
        dst_a_gscale_dev: *mut f32, rows: i32, k: i32, stream: *mut c_void,
    );
    #[allow(clippy::too_many_arguments)]
    fn barbatos_glimmer_lt_swiglu_quant_bf16_ex(
        gate_up_bf16: *const c_void, static_a_gscale: f32, dst_codes: *mut u8,
        dst_swizzled_scales: *mut u8, dst_gscale_dev: *mut f32,
        rows: i32, n_ff: i32, stream: *mut c_void,
    );
    #[allow(clippy::too_many_arguments)]
    fn barbatos_glimmer_lt_post_add_rmsnorm_quant_bf16(
        sublayer_bf16: *const c_void, post_norm_w_f32: *const f32, ablate_v_f32: *const f32,
        ablate_s_f32: *const f32, ablate_rank: i32, post_eps: f32, residual_inout_f32: *mut f32,
        next_norm_w_f32: *const f32, next_eps: f32, static_next_gscale: f32,
        x_norm_scratch_opt: *mut f32, dst_codes: *mut u8, dst_swizzled_scales: *mut u8,
        dst_a_gscale_dev: *mut f32, rows: i32, k: i32, stream: *mut c_void,
    );
}

// Host-only helpers (no launches): Rust arithmetic when enabled, C++ otherwise.
pub fn barbatos_glimmer_lt_weight_codes_bytes(out_dim: i32, in_dim: i32) -> usize {
    if enabled() {
        rust_lt::barbatos_glimmer_lt_weight_codes_bytes(out_dim, in_dim)
    } else {
        unsafe { cpp_lt::barbatos_glimmer_lt_weight_codes_bytes(out_dim, in_dim) }
    }
}
pub fn barbatos_glimmer_lt_weight_scales_bytes(out_dim: i32, in_dim: i32) -> usize {
    if enabled() {
        rust_lt::barbatos_glimmer_lt_weight_scales_bytes(out_dim, in_dim)
    } else {
        unsafe { cpp_lt::barbatos_glimmer_lt_weight_scales_bytes(out_dim, in_dim) }
    }
}
pub fn barbatos_glimmer_lt_act_scratch_bytes(max_rows: i32, max_k: i32) -> usize {
    if enabled() {
        rust_lt::barbatos_glimmer_lt_act_scratch_bytes(max_rows, max_k)
    } else {
        unsafe { cpp_lt::barbatos_glimmer_lt_act_scratch_bytes(max_rows, max_k) }
    }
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
    unsafe {
        if enabled() {
            rust_lt::barbatos_glimmer_lt_scratch_layout(
                max_rows, max_k, codes_off, scales_off, gscale_off, alpha_off, bf16_off,
            )
        } else {
            cpp_lt::barbatos_glimmer_lt_scratch_layout(
                max_rows, max_k, codes_off, scales_off, gscale_off, alpha_off, bf16_off,
            )
        }
    }
}

macro_rules! switch_df2 {
    ($(fn $f:ident($($a:ident: $t:ty),+ $(,)?);)+) => {$(
        pub unsafe fn $f($($a: $t),+) -> i32 {
            unsafe { if enabled() { rust_df2::$f($($a),+) } else { cpp_df2::$f($($a),+) } }
        }
    )+};
}

switch_df2! {
    fn barbatos_glimmer_df2_forward(d: *const c_void, b: i32, k: i32, stream: *mut c_void);
    fn barbatos_glimmer_df2_commit_slot(
        d: *const c_void, n: i32, taps: *const f32, token_stride: i32, tap_stride: i32, slot: i32,
        pos0: i32, stream: *mut c_void,
    );
    fn barbatos_glimmer_df2_commit_indexed(
        d: *const c_void, n: i32, taps: *const f32, token_stride: i32, tap_stride: i32,
        src_rows: *const i32, pairs: *const i32, stream: *mut c_void,
    );
    fn barbatos_glimmer_df2_clear_cells(
        d: *const c_void, slot: i32, lo_pos: i32, hi_pos: i32, stream: *mut c_void,
    );
}
