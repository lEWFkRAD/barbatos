//! Qwen3-VL vision tower kernels (`qwen4_vision.cu`): LayerNorm, bias add,
//! tanh GELU, token permutation, position-embedding interpolation, vision
//! M-RoPE, and full bidirectional SDPA for the Qwen4 pack's ViT + merger.

use std::ffi::c_void;

extern "C" {
    pub fn barbatos_vit_layernorm_f32(
        x: *const f32,
        w_bf16: *const u16,
        b_bf16: *const u16,
        out: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_vit_add_bias_bf16_f32(
        x_inout: *mut f32,
        bias_bf16: *const u16,
        rows: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_vit_gelu_tanh_f32(
        x: *const f32,
        out: *mut f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_vit_permute_rows_f32(
        src: *const f32,
        dst: *mut f32,
        perm: *const i32,
        rows: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_vit_pos_embed_add_bf16(
        x_inout: *mut f32,
        pos_bf16: *const u16,
        pos_x: *const i32,
        pos_y: *const i32,
        rows: i32,
        dim: i32,
        pos_side: i32,
        grid_w: i32,
        grid_h: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_vit_rope_f32(
        qk: *mut f32,
        slice_offset: i32,
        row_stride: i32,
        rows: i32,
        n_heads: i32,
        head_dim: i32,
        pos_x: *const i32,
        pos_y: *const i32,
        theta_base: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_vit_sdpa_f32(
        qkv: *const f32,
        out: *mut f32,
        rows: i32,
        hidden: i32,
        n_heads: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> i32;
}
