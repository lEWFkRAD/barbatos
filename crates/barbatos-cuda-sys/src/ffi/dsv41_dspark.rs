//! DeepSeek-V4.1-Flash DSpark Top-K NVFP4 drafter FFI.
//!
//! Mirrors `cuda/include/barbatos_dsv41_dspark.h`. The NVFP4 expert matrices use the
//! exact 64-value / 36-byte block layout produced by
//! `tools/pack_deepseek41_basalt.py::nvfp4_matrix()` / `write_dspark_nvfp4()`:
//! four positive UE4M3 subblock scales followed by 32 nibble-code bytes per block.
//! All entry points return 0 on success, 1 on invalid arguments, or a positive
//! `cudaError_t` from the last launch.

use std::ffi::c_void;

pub const BARBATOS_DSPARK_N_EMBD: i32 = 5120;
pub const BARBATOS_DSPARK_N_FF: i32 = 2304;
pub const BARBATOS_DSPARK_N_EXPERT_DEFAULT: i32 = 32;
pub const BARBATOS_DSPARK_N_EXPERT_MAX: i32 = 128;
pub const BARBATOS_DSPARK_TOP_K: i32 = 3;
pub const BARBATOS_DSPARK_BLOCK: i32 = 5;
pub const BARBATOS_DSPARK_LATENT: i32 = 512;
pub const BARBATOS_DSPARK_ROPE_DIM: i32 = 64;
pub const BARBATOS_DSPARK_ROPE_PAIRS: i32 = 32;
pub const BARBATOS_DSPARK_WINDOW_SLOTS: i32 = 136;
pub const BARBATOS_DSPARK_HEADS: i32 = 64;
pub const BARBATOS_DSPARK_MARKOV_RANK: i32 = 256;
pub const BARBATOS_DSPARK_SWIGLU_LIMIT: f32 = 10.0;

pub const BARBATOS_DSPARK_NVFP4_BLOCK_ELEMS: i32 = 64;
pub const BARBATOS_DSPARK_NVFP4_BLOCK_BYTES: i32 = 36;

/// 2304 * 80 * 36 == 5120 * 36 * 36.
pub const BARBATOS_DSPARK_ROLE_BYTES: u64 = 6_635_520;
pub const BARBATOS_DSPARK_EXPERT_BLOB_BYTES: u64 = 19_906_576;
pub const BARBATOS_DSPARK_EXPERT_TAIL_OFFSET: u64 = 19_906_560;

pub const BARBATOS_DSPARK_Q8_1_BLOCK_ELEMS: i32 = 32;
pub const BARBATOS_DSPARK_Q8_1_BLOCK_BYTES: i32 = 36;

pub const DSPARK_OK: i32 = 0;
pub const DSPARK_ERR_ARG: i32 = 1;

extern "C" {
    // ---- 1. Top-K NVFP4 routed MoE ----
    pub fn dspark_moe_gate_up_nvfp4_f32(
        gate_w: *const c_void,
        up_w: *const c_void,
        gate_gs: *const f32,
        up_gs: *const f32,
        n_in: i32,
        n_ff: i32,
        x_q8_1: *const c_void,
        ids: *const i32,
        n_tokens: i32,
        k: i32,
        clamp: f32,
        live_rows: *const i32,
        h: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn dspark_moe_down_nvfp4_f32(
        down_w: *const c_void,
        down_gs: *const f32,
        n_ff: i32,
        n_out: i32,
        h_q8_1: *const c_void,
        ids: *const i32,
        n_tokens: i32,
        k: i32,
        live_rows: *const i32,
        d: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 2. Latent RMSNorm + RoPE ----
    pub fn dspark_kv_rope_f16_f32(
        raw: *const f32,
        norm_w: *const f32,
        pos: *const i32,
        n_tokens: i32,
        eps: f32,
        rope_freq: *const f32,
        kv_out: *mut f32,
        ring: *mut u16,
        ring_slots: i32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 3. Block MQA attention ----
    pub fn dspark_mqa_block_f32(
        q: *const f32,
        ring: *const u16,
        ring_slots: i32,
        win_start: *const i32,
        win_n: *const i32,
        blockkv: *const c_void,
        blockkv_f16: i32,
        sel: *const i32,
        n_sel: i32,
        comp_limit: *const i32,
        positions: *const i32,
        sinks: *const f32,
        scale: f32,
        rope_freq: *const f32,
        rope_mscale: f32,
        n_tokens: i32,
        out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 4. Markov head + argmax + confidence ----
    pub fn dspark_markov_select_f32(
        markov_w1: *const u16,
        markov_w2: *const u16,
        logits: *const f32,
        conf_w: *const f32,
        h: *const f32,
        n_tokens: i32,
        n_vocab: i32,
        n_embd: i32,
        anchor_tok: i32,
        out_tokens: *mut i32,
        out_conf: *mut f32,
        key_workspace: *mut u64,
        stream: *mut c_void,
    ) -> i32;

    pub fn dspark_markov_select_workspace_bytes(n_tokens: i32) -> u64;

    // ---- 5. Helper quantize / combine ----
    pub fn dspark_quantize_q8_1_f32(
        x: *const f32,
        out: *mut c_void,
        n_tokens: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn dspark_moe_combine_f32(
        moe_d: *const f32,
        rw: *const f32,
        sh_out: *const f32,
        n_tokens: i32,
        k: i32,
        n_out: i32,
        out: *mut f32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 6. Fused hidden-state tap (Basalt k_hc_mean) ----
    pub fn barbatos_dspark_tap_hc_mean_f32(
        x_4streams: *const f32,
        rows: i32,
        n_embd: i32,
        out_tap: *mut f32,
        out_stride_floats: i32,
        target_slot: i32,
        stream: *mut c_void,
    ) -> i32;

    // ---- Host reference decode (parity tests; no GPU required) ----
    pub fn dspark_nvfp4_decode_matrix_f32(
        packed: *const c_void,
        rows: i32,
        cols: i32,
        global_scale: f32,
        out_f32: *mut f32,
    ) -> i32;
}
