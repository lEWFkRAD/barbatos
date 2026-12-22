//! Qwen3-Embedding encode-only kernels (MOD-1075): QK-norm+RoPE, head
//! split/merge, transpose, causal softmax, SwiGLU.

use std::ffi::c_void;

extern "C" {
    pub fn barbatos_qwen3_qk_norm_rope_f32(
        x: *mut f32,
        norm_w: *const f32,
        rows: i32,
        heads: i32,
        head_dim: i32,
        eps: f32,
        theta: f64,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_qwen3_split_heads_f32(
        x: *const f32,
        out: *mut f32,
        rows: i32,
        heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_qwen3_merge_heads_f32(
        x: *const f32,
        out: *mut f32,
        rows: i32,
        heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_qwen3_transpose_f32(
        x: *const f32,
        out: *mut f32,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_qwen3_causal_softmax_f32(
        scores: *mut f32,
        heads: i32,
        rows: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_qwen3_swiglu_f32(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;
}
