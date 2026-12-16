//! DeepSeek-V4.1-Flash native Blackwell NVFP4 dense-layer FFI.
//!
//! Mirrors `cuda/include/barbatos_dsv41_nvfp4_dense.h`. The weight format is the
//! exact 64-value / 36-byte block layout produced by
//! `tools/pack_deepseek41_basalt.py::nvfp4_matrix()` and consumed by
//! `dsv41_dspark.cu`: four positive UE4M3 subblock scales followed by 32 nibble
//! code bytes per block, with one f32 global scale per matrix.

use std::ffi::c_void;

pub const BARBATOS_NVFP4_DENSE_BLOCK_ELEMS: i32 = 64;
pub const BARBATOS_NVFP4_DENSE_BLOCK_BYTES: i32 = 36;
pub const BARBATOS_NVFP4_DENSE_Q8_1_BLOCK_ELEMS: i32 = 32;
pub const BARBATOS_NVFP4_DENSE_Q8_1_BLOCK_BYTES: i32 = 36;
pub const BARBATOS_NVFP4_DENSE_MAX_IN_DIM: i32 = 8192;

pub const DSV41_NVFP4_OK: i32 = 0;
pub const DSV41_NVFP4_ERR_ARG: i32 = 1;

extern "C" {
    pub fn dsv41_nvfp4_gemm_f32(
        w_nvfp4: *const c_void,
        w_gscale: f32,
        x_q8_1_36b: *const c_void,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn dsv41_nvfp4_attn_out_grouped_a_f32(
        attn: *const f32,
        wo_a_nvfp4: *const c_void,
        w_gscale: f32,
        oa: *mut f32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn dsv41_nvfp4_swiglu_f32(
        w_gate_nvfp4: *const c_void,
        g_gscale: f32,
        w_up_nvfp4: *const c_void,
        u_gscale: f32,
        x_q8_1_36b: *const c_void,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        clamp_limit: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn dsv41_quantize_q8_1_36b_f32(
        x_f32: *const f32,
        x_q8_1_36b: *mut c_void,
        rows: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> i32;

    // Host-only reference functions (no GPU required).
    pub fn dsv41_nvfp4_dequant_row_f32(
        packed: *const c_void,
        rows: i32,
        cols: i32,
        row: i32,
        global_scale: f32,
        out_f32: *mut f32,
    ) -> i32;

    pub fn dsv41_nvfp4_host_gemm_f32(
        w_nvfp4: *const c_void,
        w_gscale: f32,
        x_q8_1_36b: *const c_void,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
}
