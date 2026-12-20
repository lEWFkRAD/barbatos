//! FFI bindings for `cuda/include/barbatos_glimmer_fa2.h` (Blackwell SM 12.0 Tensor Core FA2 prefill).

use std::ffi::c_void;

extern "C" {
    pub fn barbatos_glimmer_fa2_prefill_gate_f32(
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

    pub fn barbatos_glimmer_fa2_prefill_slot_gate_f32(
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

    pub fn barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32(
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

    pub fn barbatos_glimmer_fa2_prewarm() -> i32;

    pub fn barbatos_glimmer_fa2_verify_splitk_gate_f32(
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

    pub fn barbatos_glimmer_fa2_splitk_scratch_bytes(
        q_len: i32,
        n_head: i32,
        max_splits: i32,
    ) -> usize;
}
