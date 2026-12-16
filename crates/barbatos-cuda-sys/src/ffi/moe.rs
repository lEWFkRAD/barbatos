//! MoE routing and NVFP4/Q8_0/BF16 expert forward overlay FFI.

use std::ffi::c_void;

extern "C" {
    // MoE & Overlay Dispatch
    pub fn barbatos_moe_route_sigmoid(
        logits: *const f32,
        bias: *const f32,
        out_ids: *mut i32,
        out_weights: *mut f32,
        rows: i32,
        n_expert: i32,
        k: i32,
        weight_scale: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_moe_route_softmax(
        logits: *const f32,
        out_ids: *mut i32,
        out_weights: *mut f32,
        rows: i32,
        n_expert: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_moe_route_softmax_zero_1row(
        logits: *const f32,
        out_ids: *mut i32,
        out_weights: *mut f32,
        out_zero: *mut f32,
        zero_elems: i32,
        n_expert: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_moe_forward_nvfp4_1row_prezeroed(
        x_f32: *const f32,
        expert_ids: *const i32,
        expert_weights: *const f32,
        expert_ptrs: *const u64,
        scratch_gu: *mut f32,
        out_f32: *mut f32,
        n_embd: i32,
        n_ff: i32,
        k: i32,
        gate_softcap: f32,
        up_softcap: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_moe_forward_overlay(
        x_f32: *const f32,
        expert_ids: *const i32,
        expert_weights: *const f32,
        expert_ptrs: *const u64,
        scratch_gu: *mut f32,
        out_f32: *mut f32,
        scratch_q8_1: *mut c_void,
        rows: i32,
        n_embd: i32,
        n_ff: i32,
        k: i32,
        quant_type: i32,
        gate_softcap: f32,
        up_softcap: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_set_moe_m_tile(m_tile: i32);
    #[cfg(target_os = "linux")]
    pub fn barbatos_moe_router_top8_prep_nvfp4_f32(
        w_router_bf16: *const u16,
        x_f32: *const f32,
        router_logits_scratch: *mut f32,
        out_ids: *mut i32,
        out_weights: *mut f32,
        out_zero: *mut f32,
        scratch_aux: *mut c_void,
        rows: i32,
        n_embd: i32,
        n_expert: i32,
        k: i32,
        prep_mode: i32,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(target_os = "linux")]
    pub fn barbatos_moe_router_top8_forward_overlay_f32(
        w_router_bf16: *const u16,
        x_f32: *const f32,
        router_logits_scratch: *mut f32,
        out_ids: *mut i32,
        out_weights: *mut f32,
        expert_ptrs: *const u64,
        scratch_gu: *mut f32,
        out_f32: *mut f32,
        scratch_aux: *mut c_void,
        rows: i32,
        n_embd: i32,
        n_ff: i32,
        n_expert: i32,
        k: i32,
        quant_type: i32,
        gate_softcap: f32,
        up_softcap: f32,
        stream: *mut c_void,
    ) -> i32;
}
