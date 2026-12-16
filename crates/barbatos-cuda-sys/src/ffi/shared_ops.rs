//! Shared strict-FP32 Qwen4 FFI (multi-slot RMSNorm + fused Q8_1).

use std::ffi::c_void;

extern "C" {
    pub fn barbatos_rmsnorm_multi_f32(
        x_base: *const f32,
        w0: *const f32,
        w1: *const f32,
        w2: *const f32,
        out_base: *mut f32,
        q8_1_out_base: *mut c_void,
        n_slots: i32,
        rows: i32,
        dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
}
