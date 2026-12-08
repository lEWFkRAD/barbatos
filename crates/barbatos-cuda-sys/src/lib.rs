//! Safe RAII Rust wrappers over `barbatos_cuda.h` (CUDA 13.0 / SM 12.0 Blackwell).

use std::ffi::{c_char, c_void, CStr};
use std::ptr::NonNull;
use thiserror::Error;

pub const BARBATOS_PAGE_TOKENS: usize = 16;
pub const BARBATOS_HEAD_DIM: usize = 128;
pub const BARBATOS_KV_HEADS: usize = 8;
pub const BARBATOS_Q_HEADS: usize = 24;
pub const BARBATOS_FULL_VISITS: usize = 8;
pub const BARBATOS_RES_VISITS: usize = 4;
pub const BARBATOS_RES_VEC_BYTES: usize = 36;

/// Bytes per 16-token full-attention page in FP8 (`8 visits * 2 (K,V) * 16 tok * 8 heads * 128`).
pub const BARBATOS_FP8_PAGE_BYTES: usize =
    BARBATOS_FULL_VISITS * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM; // 262,144 B (256 KiB)

/// Bytes per 16-token ResidualQuant INT2 page (`4 non-anchor visits * 2 (K,V) * 16 tok * 8 heads * 36 B`).
pub const BARBATOS_RES2_PAGE_BYTES: usize =
    BARBATOS_RES_VISITS * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_RES_VEC_BYTES; // 36,864 B (36 KiB)

#[derive(Debug, Error)]
pub enum CudaError {
    #[error("CUDA error ({code}): {message}")]
    Runtime { code: i32, message: String },
    #[error("buffer size mismatch: expected {expected} bytes, got {actual}")]
    SizeMismatch { expected: usize, actual: usize },
}

pub type Result<T> = std::result::Result<T, CudaError>;

#[repr(C)]
#[derive(Debug, Clone)]
pub struct RawGpuInfo {
    pub device_id: i32,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub name: [c_char; 128],
}

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub device_id: i32,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub name: String,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarbatosKvEncoding {
    Fp8Exact = 0,
    LoopResidualInt2 = 1,
    LoopAnchorShared = 2,
}

/// 16-byte device parameter struct for [`ffi::barbatos_sample_gumbel_f32`].
/// When `per_row != 0`, `sample_params_dev` points to an array of `rows` structs.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BarbatosGumbelParams {
    pub inv_temp: f32,
    pub per_row: u32,
    pub seed: u64,
}

/// 32-byte device parameter struct for [`ffi::barbatos_sample_topkp_f32`].
/// When `per_row != 0`, `params_dev` points to an array of `rows` structs.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
pub struct BarbatosTopKpParams {
    pub inv_temp: f32,
    pub min_p: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
    pub per_row: u32,
    pub pad: u32,
}

/// 32-byte per-row logit penalty descriptor for [`ffi::barbatos_apply_penalties_f32`].
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
pub struct BarbatosLogitPenaltyDesc {
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub n_entries: i32,
    pub entry_offset: i32,
    pub pad0: i32,
    pub pad1: i32,
    pub pad2: i32,
}

pub mod ffi {
    use super::*;
    extern "C" {
        pub fn barbatos_cuda_device_count() -> i32;
        pub fn barbatos_cuda_init(device_id: i32, out_info: *mut RawGpuInfo) -> i32;
        pub fn barbatos_cuda_mem_info(
            device_id: i32,
            out_free: *mut u64,
            out_total: *mut u64,
        ) -> i32;

        pub fn barbatos_cuda_stream_create(out_stream: *mut *mut c_void) -> i32;
        pub fn barbatos_cuda_stream_destroy(stream: *mut c_void) -> i32;
        pub fn barbatos_cuda_stream_sync(stream: *mut c_void) -> i32;

        pub fn barbatos_cuda_malloc(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
        #[cfg(target_os = "macos")]
        pub fn barbatos_metal_mmap_file_buf(
            fd: i32,
            file_offset: u64,
            bytes: usize,
            out_ptr: *mut *mut c_void,
        ) -> i32;
        #[cfg(target_os = "macos")]
        pub fn barbatos_metal_mmap_expert_slab(
            fd: i32,
            file_offset: u64,
            n_expert: usize,
            blob_bytes: usize,
            out_ptr: *mut *mut c_void,
        ) -> i32;
        pub fn barbatos_cuda_free(ptr: *mut c_void) -> i32;
        pub fn barbatos_cuda_malloc_pinned(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
        pub fn barbatos_cuda_free_pinned(ptr: *mut c_void) -> i32;
        pub fn barbatos_cuda_memset_async(
            ptr: *mut c_void,
            value: i32,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_cuda_memcpy_h2d_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_cuda_memcpy_d2h_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_cuda_memcpy_d2d_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;

        pub fn barbatos_cuda_last_error() -> *const c_char;
        pub fn barbatos_cuda_vec_add_f32(
            a: *const f32,
            b: *const f32,
            out: *mut f32,
            n: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_argmax_f32(
            logits: *const f32,
            out_ids: *mut i32,
            rows: i32,
            vocab: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_sample_gumbel_f32(
            logits: *const f32,
            out_ids: *mut i32,
            rows: i32,
            vocab: i32,
            sample_params_dev: *const c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_sample_topkp_f32(
            logits: *const f32,
            out_ids: *mut i32,
            rows: i32,
            vocab: i32,
            params_dev: *const c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_apply_penalties_f32(
            logits: *mut f32,
            rows: i32,
            vocab: i32,
            descs_dev: *const c_void,
            token_ids_dev: *const i32,
            token_counts_dev: *const u16,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_graph_begin_capture(stream: *mut c_void) -> i32;
        pub fn barbatos_graph_end_capture(stream: *mut c_void, out_exec: *mut *mut c_void) -> i32;
        pub fn barbatos_graph_launch(exec: *mut c_void, stream: *mut c_void) -> i32;
        pub fn barbatos_graph_destroy(exec: *mut c_void) -> i32;
        pub fn barbatos_cuda_event_create(out_event: *mut *mut c_void) -> i32;
        pub fn barbatos_cuda_event_destroy(event: *mut c_void) -> i32;
        pub fn barbatos_cuda_event_record(event: *mut c_void, stream: *mut c_void) -> i32;
        pub fn barbatos_cuda_event_elapsed_ms(
            out_ms: *mut f32,
            start_event: *mut c_void,
            end_event: *mut c_void,
        ) -> i32;
        pub fn barbatos_contrastive_blend_f32(
            dst_logits: *mut f32,
            early_logits: *const f32,
            n: i32,
            alpha: f32,
            stream: *mut c_void,
        ) -> i32;

        // Dense & Embedding
        pub fn barbatos_embed_rmsnorm_bf16(
            embed_bf16: *const u16,
            norm_w: *const f32,
            token_ids: *const i32,
            out_f32: *mut f32,
            rows: i32,
            n_embd: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_rmsnorm_f32(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_q8_0_gemm_f32(
            w_q8_0: *const c_void,
            x_f32: *const f32,
            out_f32: *mut f32,
            rows: i32,
            out_dim: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_quantize_q8_1_f32(
            x_f32: *const f32,
            x_q8_1: *mut c_void,
            rows: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_q8_0_soa_gemm_preq_f32(
            w_q8_soa: *const c_void,
            x_q8_1: *const c_void,
            out_f32: *mut f32,
            rows: i32,
            out_dim: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_q8_0_soa_swiglu_preq_f32(
            w_gate_soa: *const c_void,
            w_up_soa: *const c_void,
            x_q8_1: *const c_void,
            out_f32: *mut f32,
            rows: i32,
            n_ff: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_q8_0_soa_gemm_q6_preq_f32(
            w0: *const c_void,
            out0: *mut f32,
            d0: i32,
            w1: *const c_void,
            out1: *mut f32,
            d1: i32,
            w2: *const c_void,
            out2: *mut f32,
            d2: i32,
            w3: *const c_void,
            out3: *mut f32,
            d3: i32,
            w4: *const c_void,
            out4: *mut f32,
            d4: i32,
            w5: *const c_void,
            out5: *mut f32,
            d5: i32,
            x_q8_1: *const c_void,
            rows: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_q8_0_gemm_preq_f32(
            w_q8_0: *const c_void,
            x_q8_1: *const c_void,
            out_f32: *mut f32,
            rows: i32,
            out_dim: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_q8_0_gemm_q4_preq_f32(
            w0: *const c_void,
            out0: *mut f32,
            d0: i32,
            w1: *const c_void,
            out1: *mut f32,
            d1: i32,
            w2: *const c_void,
            out2: *mut f32,
            d2: i32,
            w3: *const c_void,
            out3: *mut f32,
            d3: i32,
            x_q8_1: *const c_void,
            rows: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_bf16_gemm_f32(
            w_bf16: *const u16,
            x_f32: *const f32,
            out_f32: *mut f32,
            rows: i32,
            out_dim: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_f32_gemm_f32(
            w_f32: *const f32,
            x_f32: *const f32,
            out_f32: *mut f32,
            rows: i32,
            out_dim: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;

        // Inkling 2 ops
        pub fn barbatos_attnres_mix(
            state_ptrs_host: *const *const f32,
            n_states: i32,
            queries: *const f32,
            n_queries: i32,
            rows: i32,
            dim: i32,
            eps: f32,
            out: *mut f32,
            out_stride: i64,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_ctrl_pair_norm(
            dest: *const f32,
            msg: *const f32,
            pair_out: *mut f32,
            rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_ctrl_blend(
            dest: *const f32,
            msg: *const f32,
            gain_out: *const f32,
            forget_out: *const f32,
            out: *mut f32,
            rows: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_ctrl_gain_forget_blend_bf16(
            dest: *const f32,
            msg: *const f32,
            z_f32: *const f32,
            gain_bf16: *const u16,
            forget_bf16: *const u16,
            out: *mut f32,
            rows: i32,
            dim: i32,
            rank: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_ctrl_pair_norm_3x(
            dest_base: *const f32,
            dest_is_distinct: i32,
            msg_base: *const f32,
            pair_out_3x: *mut f32,
            rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_ctrl_down_bf16(
            down0: *const u16,
            down1: *const u16,
            down2: *const u16,
            pair_in: *const f32,
            z_out: *mut f32,
            n_slots: i32,
            rows: i32,
            rank: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_ctrl_gfb_3x_bf16(
            dest_base: *const f32,
            dest_is_distinct: i32,
            msg_base: *const f32,
            z_3x: *const f32,
            g0: *const u16,
            f0: *const u16,
            g1: *const u16,
            f1: *const u16,
            g2: *const u16,
            f2: *const u16,
            out_3x: *mut f32,
            rows: i32,
            dim: i32,
            rank: i32,
            stream: *mut c_void,
        ) -> i32;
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
        pub fn barbatos_attn_prep_and_store(
            yq: *const f32,
            yr: *const f32,
            yk: *const f32,
            yv: *const f32,
            yk_taps: *const f32,
            yv_taps: *const f32,
            k_conv_w: *const f32,
            v_conv_w: *const f32,
            q_clip_w: *const f32,
            r_clip_w: *const f32,
            k_ring: *mut f32,
            v_ring: *mut f32,
            pos: *const i32,
            rows: i32,
            is_full: i32,
            qk_clip: f32,
            rel_clip: f32,
            log_floor: f32,
            log_alpha: f32,
            eps: f32,
            swa_k_fp8: *mut u8,
            swa_v_fp8: *mut u8,
            swa_cap: i32,
            fp8_page_pool: *mut u8,
            page_ids: *const u32,
            full_visit_idx: i32,
            q_out: *mut f32,
            r_out: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_attn_prep_and_store_batch(
            yq: *const f32,
            yr: *const f32,
            yk: *const f32,
            yv: *const f32,
            yk_taps: *const f32,
            yv_taps: *const f32,
            k_conv_w: *const f32,
            v_conv_w: *const f32,
            q_clip_w: *const f32,
            r_clip_w: *const f32,
            k_ring_tbl: *const u64,
            v_ring_tbl: *const u64,
            swa_k_tbl: *const u64,
            swa_v_tbl: *const u64,
            batch_slots: *const i32,
            batch_page_stride: i32,
            pos: *const i32,
            rows: i32,
            is_full: i32,
            qk_clip: f32,
            rel_clip: f32,
            log_floor: f32,
            log_alpha: f32,
            eps: f32,
            swa_cap: i32,
            fp8_page_pool: *mut u8,
            batch_page_ids: *const u32,
            full_visit_idx: i32,
            q_out: *mut f32,
            r_out: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_post_conv_resid(
            x: *const f32,
            taps: *const f32,
            ring: *mut f32,
            resid: *const f32,
            pos: *const i32,
            out: *mut f32,
            rows: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_post_conv_resid_batch(
            x: *const f32,
            taps: *const f32,
            ring_tbl: *const u64,
            batch_slots: *const i32,
            resid: *const f32,
            pos: *const i32,
            out: *mut f32,
            rows: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_attnres_rmsnorm_q8_1row(
            state_ptrs_host: *const *const f32,
            n_states: i32,
            queries: *const f32,
            n_queries: i32,
            w0: *const f32,
            w1: *const f32,
            w2: *const f32,
            q8_1_out_base: *mut c_void,
            rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_loop_pre_ctrl_1row(
            bank0: *const f32,
            bank1: *const f32,
            msg_query: *const f32,
            state_ptrs_host: *const *const f32,
            n_states: i32,
            attn_res_query: *const f32,
            n_in: i32,
            msgs_out: *mut f32,
            mix_out: *mut f32,
            pair_out_3x: *mut f32,
            rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_post_conv_attnres_rmsnorm_1row(
            x: *const f32,
            taps: *const f32,
            ring: *mut f32,
            resid_add: *const f32,
            pos: *const i32,
            resid_out: *mut f32,
            prior_block_ptrs_host: *const *const f32,
            n_prior_blocks: i32,
            res_query: *const f32,
            norm_w: *const f32,
            msg3_for_pair: *const f32,
            pair_out: *mut f32,
            final_out: *mut f32,
            rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_post_conv_attnres_rmsnorm_batch(
            x: *const f32,
            taps: *const f32,
            ring_tbl: *const u64,
            batch_slots: *const i32,
            resid_add: *const f32,
            pos: *const i32,
            resid_out: *mut f32,
            prior_block_ptrs_host: *const *const f32,
            n_prior_blocks: i32,
            res_query: *const f32,
            norm_w: *const f32,
            msg3_for_pair: *const f32,
            pair_out: *mut f32,
            final_out: *mut f32,
            rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_logit_softcap_f32(
            logits: *mut f32,
            n: i32,
            cap: f32,
            stream: *mut c_void,
        ) -> i32;

        // Attention & Cross-Loop ResidualQuant
        pub fn barbatos_swa_attn_f32(
            q: *const f32,
            r: *const f32,
            sink: *const f32,
            gate: *const f32,
            rel_table: *const f32,
            k_ring_fp8: *const u8,
            v_ring_fp8: *const u8,
            pos: *const i32,
            rows: i32,
            swa_cap: i32,
            window: i32,
            out: *mut f32,
            out_q8_1: *mut c_void,
            splitk_scratch: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_swa_attn_batch_f32(
            q: *const f32,
            r: *const f32,
            sink: *const f32,
            gate: *const f32,
            rel_table: *const f32,
            k_ring_tbl: *const u64,
            v_ring_tbl: *const u64,
            batch_slots: *const i32,
            pos: *const i32,
            rows: i32,
            swa_cap: i32,
            window: i32,
            out: *mut f32,
            out_q8_1: *mut c_void,
            splitk_scratch: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_paged_full_attn_f32(
            q: *const f32,
            r: *const f32,
            sink: *const f32,
            gate: *const f32,
            rel_table: *const f32,
            fp8_page_pool: *const u8,
            res2_page_pool: *const u8,
            page_ids: *const u32,
            res2_page_ids: *const u32,
            page_encodings: *const u8,
            pos: *const i32,
            rows: i32,
            full_visit_idx: i32,
            anchor_visit_idx: i32,
            res_slot_idx: i32,
            out: *mut f32,
            out_q8_1: *mut c_void,
            splitk_scratch: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_paged_full_attn_batch_f32(
            q: *const f32,
            r: *const f32,
            sink: *const f32,
            gate: *const f32,
            rel_table: *const f32,
            fp8_page_pool: *const u8,
            res2_page_pool: *const u8,
            batch_page_ids: *const u32,
            batch_res2_page_ids: *const u32,
            batch_page_encodings: *const u8,
            batch_page_stride: i32,
            pos: *const i32,
            rows: i32,
            full_visit_idx: i32,
            anchor_visit_idx: i32,
            res_slot_idx: i32,
            out: *mut f32,
            out_q8_1: *mut c_void,
            splitk_scratch: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_residual_compact_page(
            fp8_page_pool: *const u8,
            src_fp8_page_id: u32,
            res2_page_pool: *mut u8,
            dst_res2_page_id: u32,
            stream: *mut c_void,
        ) -> i32;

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

        // Qwen4-35B-A3B & Dual-Motor kernels
        pub fn barbatos_embed_bf16_f32(
            embed_bf16: *const u16,
            token_ids: *const i32,
            out_f32: *mut f32,
            rows: i32,
            n_embd: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_shared_expert_gate_add_f32(
            out_inout: *mut f32,
            shexp_out: *const f32,
            gate_scalar: *const f32,
            rows: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_silu_mul_f32(
            gate: *const f32,
            up: *const f32,
            out: *mut f32,
            n: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_topk_logits_f32(
            logits: *const f32,
            out_ids: *mut i32,
            out_probs: *mut f32,
            out_entropy: *mut f32,
            out_margin: *mut f32,
            rows: i32,
            vocab: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_platos_key_inject_f32(
            h_inout: *mut f32,
            peer_proj: *const f32,
            gate_logit: *const f32,
            rows: i32,
            dim: i32,
            g_max: f32,
            bias_g: f32,
            lambda_div: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_expand_f32(
            x: *const f32,
            h_out: *mut f32,
            rows: i32,
            h_dim: i32,
            hc_count: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_group_rmsnorm_f32(
            h: *const f32,
            w: *const f32,
            out: *mut f32,
            rows: i32,
            h_dim: i32,
            hc_count: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_silu_div_f32(
            z: *mut f32,
            rows: i32,
            lowrank: i32,
            hc_count: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_mix_f32(
            h_norm: *const f32,
            up_logits: *const f32,
            mixed_out: *mut f32,
            rows: i32,
            h_dim: i32,
            hc_count: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_inject_add_f32(
            h_inout: *mut f32,
            branch_out: *const f32,
            inj_logits: *const f32,
            rows: i32,
            h_dim: i32,
            hc_count: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_loop_exit_blend_f32(
            h_pass0: *const f32,
            h_pass1_inout: *mut f32,
            n_elems: i32,
            alpha: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_loop_adaptive_blend_f32(
            h_pass0: *const f32,
            h_pass1_inout: *mut f32,
            out_drift: *mut f32,
            rows: i32,
            h_dim: i32,
            hc_count: i32,
            alpha_base: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_loop_v4_entry_prep_f32(
            anchor: *const f32,
            s_prev: *const f32,
            norm_a_w1p: *const f32,
            norm_s_w1p: *const f32,
            cat_out: *mut f32,
            s_hat_out: *mut f32,
            rows: i32,
            h_dim: i32,
            hc_count: i32,
            s_hat_rms_match: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_loop_v4_entry_finish_f32(
            anchor: *const f32,
            s_hat: *const f32,
            delta: *const f32,
            gs_tanh: *const f32,
            gm_eff: *const f32,
            h_out: *mut f32,
            rows: i32,
            h_dim: i32,
            hc_count: i32,
            delta_rms_match: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_loop_v4_mixer_finish_f32(
            h_inout: *mut f32,
            delta: *const f32,
            one_plus_dk_eff: *const f32,
            gamma_eff: *const f32,
            rows: i32,
            h_dim: i32,
            hc_count: i32,
            delta_rms_match: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_loop_v4_loop_cd_f32(
            h_inout: *mut f32,
            h_ref: *const f32,
            rows: i32,
            h_dim: i32,
            hc_count: i32,
            per_stream: i32,
            omega: f32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_down_silu_inject_1row_f32(
            down_bf16: *const u16,
            inject_bf16: *const u16,
            h_norm: *const f32,
            z_out: *mut f32,
            inj_out: *mut f32,
            lowrank: i32,
            hc_dim: i32,
            hc_count: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_up_mix_1row_f32(
            up_bf16: *const u16,
            hc_z: *const f32,
            h_norm: *const f32,
            mixed_out: *mut f32,
            h_dim: i32,
            lowrank: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32(
            h: *const f32,
            w: *const f32,
            out_f32: *mut f32,
            out_q8: *mut c_void,
            h_dim: i32,
            hc_count: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_inject_rmsnorm_q8_1row_f32(
            h_inout: *mut f32,
            branch_out: *const f32,
            inj_logits: *const f32,
            next_norm_w: *const f32,
            out_f32: *mut f32,
            out_q8: *mut c_void,
            h_dim: i32,
            hc_count: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
            x_in: *const f32,
            z: *const f32,
            norm_w: *const f32,
            out_q8: *mut c_void,
            num_v_heads: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_conv1d_silu_batch_f32(
            qkv_in: *const f32,
            conv_w: *const f32,
            conv_ptrs: *const u64,
            qkv_out: *mut f32,
            batch: i32,
            conv_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_recurrence_batch_f32(
            qkv_silu: *const f32,
            alpha: *const f32,
            beta_raw: *const f32,
            ssm_a: *const f32,
            dt_bias: *const f32,
            ssm_ptrs: *const u64,
            out: *mut f32,
            batch: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            head_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
            qkv_in: *const f32,
            conv_w: *const f32,
            conv_ptrs: *const u64,
            conv_snaps_visit: *mut f32,
            qkv_out: *mut f32,
            batch: i32,
            k_steps: i32,
            conv_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_recurrence_batch_log_f32(
            qkv_silu: *const f32,
            alpha: *const f32,
            beta_raw: *const f32,
            ssm_a: *const f32,
            dt_bias: *const f32,
            ssm_ptrs: *const u64,
            gdn_log_visit: *mut f32,
            out: *mut f32,
            batch: i32,
            k_steps: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            head_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_commit_batch_all_f32(
            ssm_ptrs_all: *const u64,
            gdn_log_all: *const f32,
            keep_lens: *const i32,
            n_lin: i32,
            batch: i32,
            k_steps: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_conv_commit_batch_all_f32(
            conv_ptrs_all: *const u64,
            conv_snaps_all: *const f32,
            keep_lens: *const i32,
            n_lin: i32,
            batch: i32,
            k_steps: i32,
            conv_elems: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_prep_all_1row_f32(
            q_proj: *const f32,
            k_proj: *const f32,
            v_proj: *const f32,
            q_norm: *const f32,
            k_norm: *const f32,
            idx_q_in: *const f32,
            idx_k_in: *const f32,
            idx_q_norm: *const f32,
            idx_k_norm: *const f32,
            q_out: *mut f32,
            gate_out: *mut f32,
            k_cache: *mut u8,
            v_cache: *mut u8,
            idx_q_out: *mut f32,
            idx_k_raw_cache: *mut f32,
            idx_k_blk_cache: *mut u8,
            pos_start: i32,
            pos_dev: *const i32,
            max_ctx: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            n_rot: i32,
            rope_theta: f32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_f32(
            q: *const f32,
            gate: *const f32,
            k_cache: *const u8,
            v_cache: *const u8,
            idx_q: *const f32,
            idx_k_blk: *const u8,
            out_q8: *mut c_void,
            split_scratch: *mut c_void,
            pos_start: i32,
            pos_dev: *const i32,
            n_head: i32,
            n_head_kv: i32,
            budget: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_prep_all_batch_f32(
            q_proj: *const f32,
            k_proj: *const f32,
            v_proj: *const f32,
            q_norm: *const f32,
            k_norm: *const f32,
            idx_q_in: *const f32,
            idx_k_in: *const f32,
            idx_q_norm: *const f32,
            idx_k_norm: *const f32,
            q_out: *mut f32,
            gate_out: *mut f32,
            idx_q_out: *mut f32,
            slots_dev: *const c_void,
            pos_dev: *const i32,
            b_len: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            n_rot: i32,
            rope_theta: f32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
            q: *const f32,
            gate: *const f32,
            idx_q: *const f32,
            slots_dev: *const c_void,
            out_q8: *mut c_void,
            split_scratch: *mut c_void,
            pos_dev: *const i32,
            b_len: i32,
            n_head: i32,
            n_head_kv: i32,
            budget: i32,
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
        pub fn barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
            down_q8_soa: *const c_void,
            inject_bf16: *const u16,
            h_q8: *const c_void,
            h_norm: *const f32,
            z_out: *mut f32,
            inj_out: *mut f32,
            lowrank: i32,
            hc_dim: i32,
            hc_count: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_up_q8_mix_1row_f32(
            up_q8_soa: *const c_void,
            hc_z: *const f32,
            h_norm: *const f32,
            mixed_out: *mut f32,
            h_dim: i32,
            lowrank: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_up_q8_mix_q8_1row_f32(
            up_q8_soa: *const c_void,
            hc_z: *const f32,
            h_norm: *const f32,
            mixed_out: *mut f32,
            q8_out: *mut c_void,
            h_dim: i32,
            lowrank: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_conv1d_silu_f32(
            qkv_in: *const f32,
            conv_w: *const f32,
            conv_state: *mut f32,
            qkv_out: *mut f32,
            rows: i32,
            conv_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_recurrence_f32(
            qkv_silu: *const f32,
            alpha: *const f32,
            beta_raw: *const f32,
            ssm_a: *const f32,
            dt_bias: *const f32,
            ssm_state: *mut f32,
            out: *mut f32,
            rows: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            head_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_norm_gate_f32(
            x_inout: *mut f32,
            z: *const f32,
            norm_w: *const f32,
            rows: i32,
            num_v_heads: i32,
            head_dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_q_prep_f32(
            q_proj: *const f32,
            q_norm: *const f32,
            q_out: *mut f32,
            gate_out: *mut f32,
            rows: i32,
            pos_start: i32,
            n_head: i32,
            head_dim: i32,
            n_rot: i32,
            rope_theta: f32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_kv_commit_f32(
            k_proj: *const f32,
            v_proj: *const f32,
            k_norm: *const f32,
            k_cache: *mut u8,
            v_cache: *mut u8,
            rows: i32,
            pos_start: i32,
            max_ctx: i32,
            n_head_kv: i32,
            head_dim: i32,
            n_rot: i32,
            rope_theta: f32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_indexer_prep_f32(
            idx_q_in: *const f32,
            idx_k_in: *const f32,
            idx_q_norm: *const f32,
            idx_k_norm: *const f32,
            idx_q_out: *mut f32,
            idx_k_raw_cache: *mut f32,
            idx_k_blk_cache: *mut u8,
            rows: i32,
            pos_start: i32,
            max_ctx: i32,
            n_rot: i32,
            rope_theta: f32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_attn_gate_f32(
            q: *const f32,
            gate: *const f32,
            k_cache: *const u8,
            v_cache: *const u8,
            idx_q: *const f32,
            idx_k_blk: *const u8,
            out: *mut f32,
            rows: i32,
            pos_start: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            budget: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_q_prep_dpos_f32(
            q_proj: *const f32,
            q_norm: *const f32,
            q_out: *mut f32,
            gate_out: *mut f32,
            rows: i32,
            pos_dev: *const i32,
            n_head: i32,
            head_dim: i32,
            n_rot: i32,
            rope_theta: f32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_kv_commit_dpos_f32(
            k_proj: *const f32,
            v_proj: *const f32,
            k_norm: *const f32,
            k_cache: *mut u8,
            v_cache: *mut u8,
            rows: i32,
            pos_dev: *const i32,
            max_ctx: i32,
            n_head_kv: i32,
            head_dim: i32,
            n_rot: i32,
            rope_theta: f32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_indexer_prep_dpos_f32(
            idx_q_in: *const f32,
            idx_k_in: *const f32,
            idx_q_norm: *const f32,
            idx_k_norm: *const f32,
            idx_q_out: *mut f32,
            idx_k_raw_cache: *mut f32,
            idx_k_blk_cache: *mut u8,
            rows: i32,
            pos_dev: *const i32,
            max_ctx: i32,
            n_rot: i32,
            rope_theta: f32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_attn_gate_dpos_f32(
            q: *const f32,
            gate: *const f32,
            k_cache: *const u8,
            v_cache: *const u8,
            idx_q: *const f32,
            idx_k_blk: *const u8,
            out: *mut f32,
            rows: i32,
            pos_dev: *const i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            budget: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_attn_gate_splitk_f32(
            q: *const f32,
            gate: *const f32,
            k_cache: *const u8,
            v_cache: *const u8,
            idx_q: *const f32,
            idx_k_blk: *const u8,
            out: *mut f32,
            split_scratch: *mut c_void,
            rows: i32,
            pos_start: i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            budget: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_attn_gate_splitk_dpos_f32(
            q: *const f32,
            gate: *const f32,
            k_cache: *const u8,
            v_cache: *const u8,
            idx_q: *const f32,
            idx_k_blk: *const u8,
            out: *mut f32,
            split_scratch: *mut c_void,
            rows: i32,
            pos_dev: *const i32,
            n_head: i32,
            n_head_kv: i32,
            head_dim: i32,
            budget: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_f32(
            q: *const f32,
            gate: *const f32,
            k_cache: *const u8,
            v_cache: *const u8,
            idx_q: *const f32,
            idx_k_blk: *const u8,
            out_q8: *mut c_void,
            split_scratch: *mut c_void,
            rows: i32,
            pos_dev: *const i32,
            n_head: i32,
            n_head_kv: i32,
            budget: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_q8_0_soa_shexp_fused_1row_f32(
            w_gate_soa: *const c_void,
            w_up_soa: *const c_void,
            w_down_soa: *const c_void,
            w_gate_inp_bf16: *const u16,
            x_f32: *const f32,
            shexp_h_buf: *mut f32,
            shexp_sig_buf: *mut f32,
            branch_out_inout: *mut f32,
            out_dim: i32,
            n_ff: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_q8_0_soa_shexp_fused_multi_f32(
            w_gate_soa: *const c_void,
            w_up_soa: *const c_void,
            w_down_soa: *const c_void,
            w_gate_inp_bf16: *const u16,
            x_q8_1: *const c_void,
            x_f32: *const f32,
            shexp_h_q8_buf: *mut c_void,
            shexp_sig_buf: *mut f32,
            branch_out_inout: *mut f32,
            rows: i32,
            out_dim: i32,
            n_ff: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_ple_gate_f32(
            key_normed: *const f32,
            query_normed: *const f32,
            value: *const f32,
            gated_out: *mut f32,
            rows: i32,
            h_dim: i32,
            hc_count: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_ple_dilated_conv_add_f32(
            h_inout: *mut f32,
            gated_raw: *const f32,
            gated_normed: *const f32,
            conv_w_f16: *const u16,
            hist: *mut f32,
            rows: i32,
            c_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_ple_dilated_conv_add_snap_f32(
            h_inout: *mut f32,
            gated_raw: *const f32,
            gated_normed: *const f32,
            conv_w_f16: *const u16,
            hist: *mut f32,
            hist_snaps: *mut f32,
            rows: i32,
            c_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_conv1d_silu_snap_f32(
            qkv_in: *const f32,
            conv_w: *const f32,
            conv_state: *mut f32,
            conv_snaps: *mut f32,
            qkv_out: *mut f32,
            rows: i32,
            conv_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_recurrence_snap_f32(
            qkv_silu: *const f32,
            alpha: *const f32,
            beta_raw: *const f32,
            ssm_a: *const f32,
            dt_bias: *const f32,
            ssm_state: *mut f32,
            ssm_snaps: *mut f32,
            out: *mut f32,
            rows: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            head_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_recurrence_log_f32(
            qkv_silu: *const f32,
            alpha: *const f32,
            beta_raw: *const f32,
            ssm_a: *const f32,
            dt_bias: *const f32,
            ssm_state: *const f32,
            gdn_log_visit: *mut f32,
            out: *mut f32,
            rows: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            head_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_commit_all_f32(
            ssm_ptrs: *const u64,
            ssm_base_all: *mut f32,
            gdn_log_all: *const f32,
            n_lin: i32,
            max_rows: i32,
            keep_len: i32,
            from_base: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_gdn_conv_commit_all_f32(
            conv_ptrs: *const u64,
            conv_snaps_all: *const f32,
            n_lin: i32,
            max_snaps: i32,
            snap_idx: i32,
            conv_elems: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_argmax_rows_f32(
            logits: *const f32,
            out_ids: *mut i32,
            rows: i32,
            vocab: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_mean_f32(
            h: *const f32,
            out: *mut f32,
            rows: i32,
            h_dim: i32,
            hc_count: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
            h: *const f32,
            w: *const f32,
            out_f32: *mut f32,
            out_q8: *mut c_void,
            rows: i32,
            h_dim: i32,
            hc_count: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
            h_inout: *mut f32,
            branch_out: *const f32,
            inj_logits: *const f32,
            next_norm_w: *const f32,
            out_f32: *mut f32,
            out_q8: *mut c_void,
            rows: i32,
            h_dim: i32,
            hc_count: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
            down_q8_soa: *const c_void,
            inject_bf16: *const u16,
            h_q8: *const c_void,
            h_norm: *const f32,
            z_out: *mut f32,
            inj_out: *mut f32,
            rows: i32,
            lowrank: i32,
            hc_dim: i32,
            hc_count: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
            up_q8_soa: *const c_void,
            hc_z: *const f32,
            h_norm: *const f32,
            mixed_out: *mut f32,
            q8_out: *mut c_void,
            rows: i32,
            h_dim: i32,
            lowrank: i32,
            stream: *mut c_void,
        ) -> i32;

        // Qwen4-35B-A3B DFlash2 Block-8 Speculative Drafter
        pub fn barbatos_qdf2_quantize_bf16_to_q8_soa(
            src_bf16: *const u16,
            dst_q8_soa: *mut c_void,
            n_rows: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qdf2_make_mask(
            emb_bf16: *const u16,
            mask_id: i32,
            mask_out: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qdf2_pack_taps_q8_1(
            tap: *const f32,
            tap_stride_rows: i32,
            row0: i32,
            rows: i32,
            out_q8_1: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qdf2_kv_commit(
            kb: *const f32,
            vb: *const f32,
            k_norm: *const f32,
            eps: f32,
            rope_base: f32,
            pos0: i32,
            rows: i32,
            k_ring: *mut u16,
            v_ring: *mut u16,
            cap: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qdf2_block_inputs_norm_q8(
            emb_bf16: *const u16,
            meta_dev: *const i32,
            mask_vec: *const f32,
            l0_attn_norm: *const f32,
            df2_eps: f32,
            x_out: *mut f32,
            xn_out: *mut f32,
            act_q8_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qdf2_conv2_pre_q8(
            z: *const f32,
            dyn_buf: *const f32,
            base: *const f32,
            act_q8_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qdf2_conv2_post_add_norm_q8(
            z: *const f32,
            dyn_buf: *const f32,
            base: *const f32,
            x: *mut f32,
            norm_w: *const f32,
            eps: f32,
            xn_out: *mut f32,
            act_q8_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qdf2_block_qk_prep(
            q: *const f32,
            kb: *const f32,
            vb: *const f32,
            q_norm: *const f32,
            k_norm: *const f32,
            eps: f32,
            rope_base: f32,
            meta_dev: *const i32,
            q_rot_out: *mut f32,
            k_ring: *mut u16,
            v_ring: *mut u16,
            cap: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qdf2_block_attn_q8(
            q_rot: *const f32,
            k_ring: *const u16,
            v_ring: *const u16,
            meta_dev: *const i32,
            cap: i32,
            window: i32,
            out_q8: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qdf2_norm_draft_rows(
            x: *const f32,
            norm_w: *const f32,
            eps: f32,
            n_drafts: i32,
            hd_out: *mut f32,
            hd_q8_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qdf2_top16(
            logits: *const f32,
            n_drafts: i32,
            n_vocab: i32,
            cap: f32,
            scratch: *mut c_void,
            cand_out: *mut i32,
            tail_lse_out: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_qdf2_select(
            meta_dev: *const i32,
            cand: *const i32,
            tail_lse: *const f32,
            g: *const f32,
            pred: *const u16,
            succ: *const u16,
            n_drafts: i32,
            cap: f32,
            ids_out: *mut i32,
            conf_out: *mut f32,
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

        // DFlash2 Block-8 Speculative Drafter
        pub fn barbatos_dflash2_make_mask(
            emb_bf16: *const u16,
            mask_id: i32,
            embed_norm: *const f32,
            eps: f32,
            mask_out: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_dflash2_gather_q8_soa_rows(
            src_bf16: *const u16,
            ids: *const i32,
            dst_q8_soa: *mut c_void,
            n_short: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_dflash2_gather_bf16_rows(
            src_bf16: *const u16,
            ids: *const i32,
            dst_bf16: *mut u16,
            n_short: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_dflash2_pack_taps_q8_1(
            tap: *const f32,
            tap_stride_rows: i32,
            row0: i32,
            rows: i32,
            out_q8_1: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_dflash2_kv_commit(
            kb: *const f32,
            vb: *const f32,
            k_norm: *const f32,
            eps: f32,
            rope_base: f32,
            pos_dev: *const i32,
            rows: i32,
            k_ring: *mut u16,
            v_ring: *mut u16,
            cap: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_dflash2_block_inputs_norm_q8(
            emb_bf16: *const u16,
            meta_dev: *const i32,
            embed_norm: *const f32,
            target_eps: f32,
            mask_vec: *const f32,
            l0_attn_norm: *const f32,
            df2_eps: f32,
            batch: i32,
            x_out: *mut f32,
            xn_out: *mut f32,
            act_q8_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_dflash2_conv2_pre_q8(
            z: *const f32,
            dyn_w: *const f32,
            base: *const f32,
            batch: i32,
            act_q8_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_dflash2_conv2_post_add_norm_q8(
            z: *const f32,
            dyn_w: *const f32,
            base: *const f32,
            x: *mut f32,
            norm_w: *const f32,
            eps: f32,
            batch: i32,
            xn_out: *mut f32,
            act_q8_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_dflash2_block_qk_prep(
            q: *const f32,
            kb: *const f32,
            vb: *const f32,
            q_norm: *const f32,
            k_norm: *const f32,
            eps: f32,
            rope_base: f32,
            meta_dev: *const i32,
            batch: i32,
            q_rot_out: *mut f32,
            k_rings_dev: *const u64,
            v_rings_dev: *const u64,
            cap: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_dflash2_block_attn_q8(
            q_rot: *const f32,
            k_rings_dev: *const u64,
            v_rings_dev: *const u64,
            meta_dev: *const i32,
            batch: i32,
            cap: i32,
            window: i32,
            out_q8: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_dflash2_norm_draft_rows(
            x: *const f32,
            norm_w: *const f32,
            eps: f32,
            batch: i32,
            n_drafts: i32,
            hd_out: *mut f32,
            hd_q8_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_dflash2_top16(
            logits: *const f32,
            n_drafts: i32,
            n_vocab: i32,
            n_cols: i32,
            col_map: *const i32,
            cap: f32,
            scratch: *mut c_void,
            cand_out: *mut i32,
            tail_lse_out: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_dflash2_select(
            meta_dev: *const i32,
            cand: *const i32,
            tail_lse: *const f32,
            g: *const f32,
            pred: *const u16,
            succ: *const u16,
            batch: i32,
            n_drafts: i32,
            cap: f32,
            ids_out: *mut i32,
            conf_out: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn barbatos_set_moe_m_tile(m_tile: i32);
        pub fn barbatos_set_qsa_split_k(split_k: i32);
    }
}

/// Set runtime `M_TILE` override for large-batch NVFP4 MoE MMA (`0` = auto heuristic, `32`/`64`/`128` = forced).
pub fn set_moe_m_tile(m_tile: i32) {
    unsafe { ffi::barbatos_set_moe_m_tile(m_tile) };
}

/// Set runtime QSA decode split-K count (clamped to `8`, `16`, or `32`; default `32`).
pub fn set_qsa_split_k(split_k: i32) {
    unsafe { ffi::barbatos_set_qsa_split_k(split_k) };
}

pub fn check(code: i32) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe {
        let ptr = ffi::barbatos_cuda_last_error();
        if ptr.is_null() {
            format!("CUDA error code {code}")
        } else {
            let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
            if s.is_empty() {
                format!("CUDA error code {code}")
            } else {
                s
            }
        }
    };
    Err(CudaError::Runtime { code, message: msg })
}

pub fn device_count() -> Result<i32> {
    let n = unsafe { ffi::barbatos_cuda_device_count() };
    if n < 0 {
        let code = n.checked_neg().unwrap_or(1);
        check(code)?;
        return Err(CudaError::Runtime {
            code,
            message: format!("barbatos_cuda_device_count returned {n}"),
        });
    }
    Ok(n)
}

pub fn init_device(device_id: i32) -> Result<GpuInfo> {
    let mut raw = RawGpuInfo {
        device_id: 0,
        compute_major: 0,
        compute_minor: 0,
        total_vram_bytes: 0,
        free_vram_bytes: 0,
        name: [0; 128],
    };
    check(unsafe { ffi::barbatos_cuda_init(device_id, &mut raw) })?;
    let name_bytes: [u8; 128] = raw.name.map(|c| c as u8);
    let name = match CStr::from_bytes_until_nul(&name_bytes) {
        Ok(cstr) => cstr.to_string_lossy().into_owned(),
        Err(_) => String::from_utf8_lossy(&name_bytes).into_owned(),
    };
    Ok(GpuInfo {
        device_id: raw.device_id,
        compute_major: raw.compute_major,
        compute_minor: raw.compute_minor,
        total_vram_bytes: raw.total_vram_bytes,
        free_vram_bytes: raw.free_vram_bytes,
        name,
    })
}

pub fn mem_info(device_id: i32) -> Result<(u64, u64)> {
    let mut free = 0u64;
    let mut total = 0u64;
    check(unsafe { ffi::barbatos_cuda_mem_info(device_id, &mut free, &mut total) })?;
    Ok((free, total))
}

pub struct CudaStream {
    raw: NonNull<c_void>,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::barbatos_cuda_stream_create(&mut raw) })?;
        Ok(Self {
            raw: NonNull::new(raw).expect("non-null cudaStream_t"),
        })
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw.as_ptr()
    }

    pub fn sync(&self) -> Result<()> {
        check(unsafe { ffi::barbatos_cuda_stream_sync(self.raw.as_ptr()) })
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        let _ = unsafe { ffi::barbatos_cuda_stream_destroy(self.raw.as_ptr()) };
    }
}

pub struct CudaGraphExec {
    raw: NonNull<c_void>,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    pub fn begin_capture(stream: &CudaStream) -> Result<()> {
        check(unsafe { ffi::barbatos_graph_begin_capture(stream.raw()) })
    }

    pub fn end_capture(stream: &CudaStream) -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::barbatos_graph_end_capture(stream.raw(), &mut raw) })?;
        Ok(Self {
            raw: NonNull::new(raw).expect("non-null cudaGraphExec_t"),
        })
    }

    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        check(unsafe { ffi::barbatos_graph_launch(self.raw.as_ptr(), stream.raw()) })
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        let _ = unsafe { ffi::barbatos_graph_destroy(self.raw.as_ptr()) };
    }
}

/// RAII wrapper around `cudaEvent_t` for zero-sync GPU hardware profiling.
pub struct CudaEvent {
    raw: NonNull<c_void>,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn new() -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::barbatos_cuda_event_create(&mut raw) })?;
        Ok(Self {
            raw: NonNull::new(raw).ok_or_else(|| CudaError::Runtime {
                code: -1,
                message: "barbatos_cuda_event_create returned null".into(),
            })?,
        })
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw.as_ptr()
    }

    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        check(unsafe { ffi::barbatos_cuda_event_record(self.raw.as_ptr(), stream.raw()) })
    }

    pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f32> {
        let mut ms = 0.0f32;
        check(unsafe {
            ffi::barbatos_cuda_event_elapsed_ms(&mut ms, self.raw.as_ptr(), end.raw.as_ptr())
        })?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        let _ = unsafe { ffi::barbatos_cuda_event_destroy(self.raw.as_ptr()) };
    }
}

/// RAII guard for CUDA Graph stream capture.
///
/// If dropped without calling [`StreamCaptureGuard::finish`], calls `barbatos_graph_end_capture`
/// (and destroys any resulting executable graph) so panics or early returns never leave the stream
/// permanently poisoned in capture mode.
pub struct StreamCaptureGuard<'a> {
    stream: &'a CudaStream,
    active: bool,
}

impl<'a> StreamCaptureGuard<'a> {
    pub fn begin(stream: &'a CudaStream) -> Result<Self> {
        CudaGraphExec::begin_capture(stream)?;
        Ok(Self {
            stream,
            active: true,
        })
    }

    pub fn finish(mut self) -> Result<CudaGraphExec> {
        self.active = false;
        CudaGraphExec::end_capture(self.stream)
    }
}

impl Drop for StreamCaptureGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let mut raw: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { ffi::barbatos_graph_end_capture(self.stream.raw(), &mut raw) };
            if rc == 0 && !raw.is_null() {
                let _ = unsafe { ffi::barbatos_graph_destroy(raw) };
            }
        }
    }
}

pub struct DeviceBuf {
    ptr: NonNull<c_void>,
    bytes: usize,
}

unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                bytes: 0,
            });
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::barbatos_cuda_malloc(&mut raw, bytes) })?;
        Ok(Self {
            ptr: NonNull::new(raw).ok_or_else(|| CudaError::Runtime {
                code: -1,
                message: "barbatos_cuda_malloc returned null".into(),
            })?,
            bytes,
        })
    }

    /// Zero-copy read-only `mmap` + Metal `newBufferWithBytesNoCopy` on macOS Apple Silicon.
    /// Returns `Ok(None)` on non-macOS targets or when the range is not page-aligned / mappable,
    /// allowing callers to fall back transparently to `DeviceBuf::alloc` + copy.
    #[cfg(target_os = "macos")]
    pub fn map_file_readonly(
        file: &std::fs::File,
        file_offset: u64,
        bytes: usize,
    ) -> Result<Option<Self>> {
        use std::os::unix::io::AsRawFd;
        if bytes == 0 {
            return Ok(None);
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            ffi::barbatos_metal_mmap_file_buf(file.as_raw_fd(), file_offset, bytes, &mut raw)
        };
        if rc != 0 || raw.is_null() {
            return Ok(None);
        }
        Ok(Some(Self {
            ptr: NonNull::new(raw).unwrap(),
            bytes,
        }))
    }

    #[cfg(target_os = "macos")]
    pub fn map_expert_slab_readonly(
        file: &std::fs::File,
        file_offset: u64,
        n_expert: usize,
        blob_bytes: usize,
    ) -> Result<Option<Self>> {
        use std::os::unix::io::AsRawFd;
        let Some(total_bytes) = n_expert.checked_mul(blob_bytes) else {
            return Ok(None);
        };
        if total_bytes == 0 {
            return Ok(None);
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            ffi::barbatos_metal_mmap_expert_slab(
                file.as_raw_fd(),
                file_offset,
                n_expert,
                blob_bytes,
                &mut raw,
            )
        };
        if rc != 0 || raw.is_null() {
            return Ok(None);
        }
        Ok(Some(Self {
            ptr: NonNull::new(raw).unwrap(),
            bytes: total_bytes,
        }))
    }

    #[cfg(not(target_os = "macos"))]
    pub fn map_expert_slab_readonly(
        _file: &std::fs::File,
        _file_offset: u64,
        _n_expert: usize,
        _blob_bytes: usize,
    ) -> Result<Option<Self>> {
        Ok(None)
    }

    #[cfg(not(target_os = "macos"))]
    pub fn map_file_readonly(
        _file: &std::fs::File,
        _file_offset: u64,
        _bytes: usize,
    ) -> Result<Option<Self>> {
        Ok(None)
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.ptr.as_ptr() as *const c_void
    }

    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr.as_ptr()
    }

    pub fn device_addr(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_cuda_memset_async(self.ptr.as_ptr(), 0, self.bytes, stream.raw())
        })
    }

    /// Asynchronously copies `src` into the start of this device buffer on `stream`.
    ///
    /// Note: `src` must remain valid until `stream` completes the transfer (e.g., via `stream.sync()`),
    /// or be backed by pinned memory whose lifetime outlives the asynchronous copy.
    pub fn copy_from_host_async(&mut self, src: &[u8], stream: &CudaStream) -> Result<()> {
        if src.len() > self.bytes {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: src.len(),
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_h2d_async(
                self.ptr.as_ptr(),
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw(),
            )
        })
    }

    /// Asynchronously copies `dst.len()` bytes from the start of this device buffer into `dst` on `stream`.
    ///
    /// Note: `dst` must remain valid and not be read until `stream` completes the transfer.
    pub fn copy_to_host_async(&self, dst: &mut [u8], stream: &CudaStream) -> Result<()> {
        if dst.len() > self.bytes {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: dst.len(),
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2h_async(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr.as_ptr() as *const c_void,
                dst.len(),
                stream.raw(),
            )
        })
    }

    pub fn copy_from_device_async(&mut self, src: &DeviceBuf, stream: &CudaStream) -> Result<()> {
        if src.bytes > self.bytes {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: src.bytes,
            });
        }
        if src.bytes == 0 {
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                self.ptr.as_ptr(),
                src.ptr.as_ptr() as *const c_void,
                src.bytes,
                stream.raw(),
            )
        })
    }

    pub fn copy_range_h2d_async(
        &mut self,
        dst_off: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<()> {
        let end = dst_off
            .checked_add(src.len())
            .ok_or(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: usize::MAX,
            })?;
        if end > self.bytes || dst_off > isize::MAX as usize {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: end,
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_h2d_async(
                (self.ptr.as_ptr() as *mut u8).add(dst_off) as *mut c_void,
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw(),
            )
        })
    }

    pub fn copy_range_d2h_async(
        &self,
        src_off: usize,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<()> {
        let end = src_off
            .checked_add(dst.len())
            .ok_or(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: usize::MAX,
            })?;
        if end > self.bytes || src_off > isize::MAX as usize {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: end,
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2h_async(
                dst.as_mut_ptr() as *mut c_void,
                (self.ptr.as_ptr() as *const u8).add(src_off) as *const c_void,
                dst.len(),
                stream.raw(),
            )
        })
    }

    pub fn copy_within_d2d_async(
        &mut self,
        dst_off: usize,
        src_off: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let dst_end = dst_off.checked_add(bytes).ok_or(CudaError::SizeMismatch {
            expected: self.bytes,
            actual: usize::MAX,
        })?;
        let src_end = src_off.checked_add(bytes).ok_or(CudaError::SizeMismatch {
            expected: self.bytes,
            actual: usize::MAX,
        })?;
        if dst_end > self.bytes
            || src_end > self.bytes
            || dst_off > isize::MAX as usize
            || src_off > isize::MAX as usize
        {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: dst_end.max(src_end),
            });
        }
        if bytes == 0 {
            return Ok(());
        }
        if dst_off < src_end && src_off < dst_end {
            return Err(CudaError::Runtime {
                code: -1,
                message: format!(
                    "copy_within_d2d_async ranges overlap: dst=[{dst_off}..{dst_end}), src=[{src_off}..{src_end})"
                ),
            });
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                (self.ptr.as_ptr() as *mut u8).add(dst_off) as *mut c_void,
                (self.ptr.as_ptr() as *const u8).add(src_off) as *const c_void,
                bytes,
                stream.raw(),
            )
        })
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let _ = unsafe { ffi::barbatos_cuda_free(self.ptr.as_ptr()) };
        }
    }
}

pub struct PinnedBuf {
    ptr: NonNull<u8>,
    bytes: usize,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                bytes: 0,
            });
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::barbatos_cuda_malloc_pinned(&mut raw, bytes) })?;
        Ok(Self {
            ptr: NonNull::new(raw as *mut u8).ok_or_else(|| CudaError::Runtime {
                code: -1,
                message: "barbatos_cuda_malloc_pinned returned null".into(),
            })?,
            bytes,
        })
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.bytes) }
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let _ = unsafe { ffi::barbatos_cuda_free_pinned(self.ptr.as_ptr() as *mut c_void) };
        }
    }
}

pub fn vec_add_f32(
    a: &DeviceBuf,
    b: &DeviceBuf,
    out: &mut DeviceBuf,
    n: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_i32 = i32::try_from(n).map_err(|_| CudaError::Runtime {
        code: -1,
        message: format!("vec_add_f32 element count {n} exceeds i32::MAX"),
    })?;
    let req_bytes = n
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or(CudaError::SizeMismatch {
            expected: usize::MAX,
            actual: a.bytes().min(b.bytes()).min(out.bytes()),
        })?;
    if a.bytes() < req_bytes {
        return Err(CudaError::SizeMismatch {
            expected: req_bytes,
            actual: a.bytes(),
        });
    }
    if b.bytes() < req_bytes {
        return Err(CudaError::SizeMismatch {
            expected: req_bytes,
            actual: b.bytes(),
        });
    }
    if out.bytes() < req_bytes {
        return Err(CudaError::SizeMismatch {
            expected: req_bytes,
            actual: out.bytes(),
        });
    }
    if n == 0 {
        return Ok(());
    }
    check(unsafe {
        ffi::barbatos_cuda_vec_add_f32(
            a.as_ptr() as *const f32,
            b.as_ptr() as *const f32,
            out.as_mut_ptr() as *mut f32,
            n_i32,
            stream.raw(),
        )
    })
}

pub fn residual_compact_page(
    fp8_page_pool: &DeviceBuf,
    src_fp8_page_id: u32,
    res2_page_pool: &mut DeviceBuf,
    dst_res2_page_id: u32,
    stream: &CudaStream,
) -> Result<()> {
    let fp8_req = (src_fp8_page_id as usize)
        .checked_add(1)
        .and_then(|p| p.checked_mul(BARBATOS_FP8_PAGE_BYTES))
        .ok_or(CudaError::SizeMismatch {
            expected: usize::MAX,
            actual: fp8_page_pool.bytes(),
        })?;
    if fp8_page_pool.bytes() < fp8_req {
        return Err(CudaError::SizeMismatch {
            expected: fp8_req,
            actual: fp8_page_pool.bytes(),
        });
    }
    let res2_req = (dst_res2_page_id as usize)
        .checked_add(1)
        .and_then(|p| p.checked_mul(BARBATOS_RES2_PAGE_BYTES))
        .ok_or(CudaError::SizeMismatch {
            expected: usize::MAX,
            actual: res2_page_pool.bytes(),
        })?;
    if res2_page_pool.bytes() < res2_req {
        return Err(CudaError::SizeMismatch {
            expected: res2_req,
            actual: res2_page_pool.bytes(),
        });
    }
    check(unsafe {
        ffi::barbatos_residual_compact_page(
            fp8_page_pool.as_ptr() as *const u8,
            src_fp8_page_id,
            res2_page_pool.as_mut_ptr() as *mut u8,
            dst_res2_page_id,
            stream.raw(),
        )
    })
}

