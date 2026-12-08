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

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_as_bytes(s: &[f32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
    }

    fn bytes_as_f32(s: &[u8]) -> Vec<f32> {
        s.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn bytes_as_i32(s: &[u8]) -> Vec<i32> {
        s.chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn cuda_blackwell_smoke_vec_add() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        let info = init_device(0).expect("init_device(0)");
        assert!(info.compute_major >= 8);
        let stream = CudaStream::new().unwrap();
        let a_host: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
        let b_host: Vec<f32> = (0..1024).map(|i| 100.0 - i as f32 * 0.25).collect();
        let bytes = a_host.len() * 4;
        let mut a_dev = DeviceBuf::alloc(bytes).unwrap();
        let mut b_dev = DeviceBuf::alloc(bytes).unwrap();
        let mut out_dev = DeviceBuf::alloc(bytes).unwrap();
        a_dev
            .copy_from_host_async(f32_as_bytes(&a_host), &stream)
            .unwrap();
        b_dev
            .copy_from_host_async(f32_as_bytes(&b_host), &stream)
            .unwrap();
        vec_add_f32(&a_dev, &b_dev, &mut out_dev, a_host.len(), &stream).unwrap();
        let mut pinned = PinnedBuf::alloc(bytes).unwrap();
        out_dev
            .copy_to_host_async(pinned.as_mut_slice(), &stream)
            .unwrap();
        stream.sync().unwrap();
        let out = bytes_as_f32(pinned.as_slice());
        for i in 0..a_host.len() {
            assert!((out[i] - (a_host[i] + b_host[i])).abs() < 1e-5);
        }
    }

    #[test]
    fn cuda_residual_compact_and_paged_full_attn_parity() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        // Build a synthetic 1-page FP8 pool where Pass 0 (visit 1) is highly correlated with Pass 2 (visit 5)
        // (simulating real cross-loop KV correlation in Inkling 2!).
        let mut fp8_host = vec![0u8; BARBATOS_FP8_PAGE_BYTES];
        let visit_stride = 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
        let kv_stride = BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;

        // Fill visit 5 (L11 pass 2 anchor) and visit 1 (L11 pass 0):
        // Use realistic ~10% cross-loop drift (e.g., 1.0 -> 1.125, -1.0 -> -0.875) across 128 dims.
        // E4M3 codes: 0x38=1.0, 0x39=1.125, 0xB8=-1.0, 0xB6=-0.875, 0x34=0.75, 0x35=0.8125, 0xB4=-0.75, 0xB5=-0.8125
        let anc_pal: [u8; 4] = [0x38, 0xB8, 0x34, 0xB4];
        let p0_pal: [u8; 4] = [0x39, 0xB6, 0x35, 0xB5];
        for kv in 0..2 {
            for t in 0..BARBATOS_PAGE_TOKENS {
                for h in 0..BARBATOS_KV_HEADS {
                    for d in 0..BARBATOS_HEAD_DIM {
                        let off =
                            kv * kv_stride + ((t * BARBATOS_KV_HEADS + h) * BARBATOS_HEAD_DIM + d);
                        let sel = ((t * 7 + h * 13 + d * 3) ^ (d >> 2)) & 3;
                        fp8_host[5 * visit_stride + off] = anc_pal[sel];
                        fp8_host[1 * visit_stride + off] = if (d & 3) == 0 {
                            p0_pal[sel]
                        } else {
                            anc_pal[sel]
                        };
                    }
                }
            }
        }

        let mut fp8_dev = DeviceBuf::alloc(BARBATOS_FP8_PAGE_BYTES).unwrap();
        let mut res2_dev = DeviceBuf::alloc(BARBATOS_RES2_PAGE_BYTES).unwrap();
        fp8_dev.copy_from_host_async(&fp8_host, &stream).unwrap();
        res2_dev.zero_async(&stream).unwrap();

        // Compact page 0 -> res2 page 0 on GPU via Walsh-Hadamard ResidualQuant
        residual_compact_page(&fp8_dev, 0, &mut res2_dev, 0, &stream).unwrap();

        // Run Paged Full Attention on visit 1 in BOTH Fp8Exact and LoopResidualInt2 modes and compare outputs!
        let q_host = vec![0.25f32; BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM];
        let r_host = vec![0.0f32; BARBATOS_Q_HEADS * 16];
        let sink_host = vec![0.0f32; BARBATOS_Q_HEADS];
        let gate_host = vec![1.0f32; BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM];
        let rel_host = vec![0.0f32; 16 * 1024];
        let pos_host = [15i32];
        let page_ids_host = [0u32];
        let res2_ids_host = [0u32];
        let enc_exact = [BarbatosKvEncoding::Fp8Exact as u8];
        let enc_res2 = [BarbatosKvEncoding::LoopResidualInt2 as u8];

        let mut q_dev = DeviceBuf::alloc(q_host.len() * 4).unwrap();
        let mut r_dev = DeviceBuf::alloc(r_host.len() * 4).unwrap();
        let mut sink_dev = DeviceBuf::alloc(sink_host.len() * 4).unwrap();
        let mut gate_dev = DeviceBuf::alloc(gate_host.len() * 4).unwrap();
        let mut rel_dev = DeviceBuf::alloc(rel_host.len() * 4).unwrap();
        let mut pos_dev = DeviceBuf::alloc(4).unwrap();
        let mut pids_dev = DeviceBuf::alloc(4).unwrap();
        let mut rids_dev = DeviceBuf::alloc(4).unwrap();
        let mut enc_dev = DeviceBuf::alloc(1).unwrap();
        let mut out_exact_dev = DeviceBuf::alloc(BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4).unwrap();
        let mut out_res2_dev = DeviceBuf::alloc(BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4).unwrap();

        q_dev
            .copy_from_host_async(f32_as_bytes(&q_host), &stream)
            .unwrap();
        r_dev
            .copy_from_host_async(f32_as_bytes(&r_host), &stream)
            .unwrap();
        sink_dev
            .copy_from_host_async(f32_as_bytes(&sink_host), &stream)
            .unwrap();
        gate_dev
            .copy_from_host_async(f32_as_bytes(&gate_host), &stream)
            .unwrap();
        rel_dev
            .copy_from_host_async(f32_as_bytes(&rel_host), &stream)
            .unwrap();
        pos_dev
            .copy_from_host_async(&pos_host[0].to_le_bytes(), &stream)
            .unwrap();
        pids_dev
            .copy_from_host_async(&page_ids_host[0].to_le_bytes(), &stream)
            .unwrap();
        rids_dev
            .copy_from_host_async(&res2_ids_host[0].to_le_bytes(), &stream)
            .unwrap();

        // Exact FP8 run
        enc_dev.copy_from_host_async(&enc_exact, &stream).unwrap();
        check(unsafe {
            ffi::barbatos_paged_full_attn_f32(
                q_dev.as_ptr() as *const f32,
                r_dev.as_ptr() as *const f32,
                sink_dev.as_ptr() as *const f32,
                gate_dev.as_ptr() as *const f32,
                rel_dev.as_ptr() as *const f32,
                fp8_dev.as_ptr() as *const u8,
                res2_dev.as_ptr() as *const u8,
                pids_dev.as_ptr() as *const u32,
                rids_dev.as_ptr() as *const u32,
                enc_dev.as_ptr() as *const u8,
                pos_dev.as_ptr() as *const i32,
                1,
                1, // full_visit_idx = L11 pass 0
                5, // anchor_visit_idx = L11 pass 2
                0, // res_slot_idx = 0
                out_exact_dev.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                stream.raw(),
            )
        })
        .unwrap();

        // ResidualQuant INT2 run
        enc_dev.copy_from_host_async(&enc_res2, &stream).unwrap();
        check(unsafe {
            ffi::barbatos_paged_full_attn_f32(
                q_dev.as_ptr() as *const f32,
                r_dev.as_ptr() as *const f32,
                sink_dev.as_ptr() as *const f32,
                gate_dev.as_ptr() as *const f32,
                rel_dev.as_ptr() as *const f32,
                fp8_dev.as_ptr() as *const u8,
                res2_dev.as_ptr() as *const u8,
                pids_dev.as_ptr() as *const u32,
                rids_dev.as_ptr() as *const u32,
                enc_dev.as_ptr() as *const u8,
                pos_dev.as_ptr() as *const i32,
                1,
                1,
                5,
                0,
                out_res2_dev.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                stream.raw(),
            )
        })
        .unwrap();

        let mut out_exact_bytes = vec![0u8; BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4];
        let mut out_res2_bytes = vec![0u8; BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4];
        out_exact_dev
            .copy_to_host_async(&mut out_exact_bytes, &stream)
            .unwrap();
        out_res2_dev
            .copy_to_host_async(&mut out_res2_bytes, &stream)
            .unwrap();
        stream.sync().unwrap();

        let ex = bytes_as_f32(&out_exact_bytes);
        let r2 = bytes_as_f32(&out_res2_bytes);
        let mut mae = 0.0f32;
        for i in 0..ex.len() {
            assert!(ex[i].is_finite() && r2[i].is_finite());
            mae += (ex[i] - r2[i]).abs();
        }
        mae /= ex.len() as f32;
        println!("ResidualQuant INT2 vs FP8 exact attention MAE = {mae:.6}");
        assert!(mae < 0.015, "ResidualQuant attention MAE too high: {mae}");
    }

    #[test]
    fn cuda_gqa3_splitk_paged_full_attn_parity() {
        let count = device_count().unwrap_or(0);
        if count <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        const NUM_PAGES: usize = 5;
        const ROWS: usize = 16;
        let mut fp8_host = vec![0u8; NUM_PAGES * BARBATOS_FP8_PAGE_BYTES];
        let visit_stride = 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
        let kv_stride = BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
        let pal: [u8; 8] = [0x38, 0xB8, 0x34, 0xB4, 0x3A, 0xBA, 0x30, 0xB0];
        for pg in 0..NUM_PAGES {
            for kv in 0..2 {
                for t in 0..BARBATOS_PAGE_TOKENS {
                    for h in 0..BARBATOS_KV_HEADS {
                        for d in 0..BARBATOS_HEAD_DIM {
                            let off = pg * BARBATOS_FP8_PAGE_BYTES
                                + kv * kv_stride
                                + ((t * BARBATOS_KV_HEADS + h) * BARBATOS_HEAD_DIM + d);
                            fp8_host[off] = pal[(pg * 5 + kv * 3 + t * 7 + h * 11 + d) & 7];
                        }
                    }
                }
            }
        }
        let _ = visit_stride;

        let mut q_host = vec![0.0f32; ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM];
        let mut r_host = vec![0.0f32; ROWS * BARBATOS_Q_HEADS * 16];
        let mut sink_host = vec![0.0f32; ROWS * BARBATOS_Q_HEADS];
        let mut gate_host = vec![0.0f32; ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM];
        let mut rel_host = vec![0.0f32; 16 * 1024];
        for (i, v) in q_host.iter_mut().enumerate() {
            *v = (((i * 17) % 29) as f32 - 14.0) * 0.05;
        }
        for (i, v) in r_host.iter_mut().enumerate() {
            *v = (((i * 13) % 19) as f32 - 9.0) * 0.04;
        }
        for (i, v) in sink_host.iter_mut().enumerate() {
            *v = (((i * 7) % 11) as f32 - 5.0) * 0.1;
        }
        for (i, v) in gate_host.iter_mut().enumerate() {
            *v = (((i * 23) % 31) as f32 - 15.0) * 0.06;
        }
        for (i, v) in rel_host.iter_mut().enumerate() {
            *v = (((i * 11) % 17) as f32 - 8.0) * 0.03;
        }
        let pos_host: Vec<i32> = (0..ROWS).map(|r| (60 + r as i32).min(79)).collect();
        let page_ids_host: Vec<u32> = (0..NUM_PAGES as u32).collect();
        let enc_host = vec![BarbatosKvEncoding::Fp8Exact as u8; NUM_PAGES];

        let mut fp8_dev = DeviceBuf::alloc(fp8_host.len()).unwrap();
        let mut q_dev = DeviceBuf::alloc(q_host.len() * 4).unwrap();
        let mut r_dev = DeviceBuf::alloc(r_host.len() * 4).unwrap();
        let mut sink_dev = DeviceBuf::alloc(sink_host.len() * 4).unwrap();
        let mut gate_dev = DeviceBuf::alloc(gate_host.len() * 4).unwrap();
        let mut rel_dev = DeviceBuf::alloc(rel_host.len() * 4).unwrap();
        let mut pos_dev = DeviceBuf::alloc(pos_host.len() * 4).unwrap();
        let mut pids_dev = DeviceBuf::alloc(page_ids_host.len() * 4).unwrap();
        let mut enc_dev = DeviceBuf::alloc(enc_host.len()).unwrap();
        let mut splitk_dev = DeviceBuf::alloc(ROWS * BARBATOS_Q_HEADS * 8 * 132 * 4).unwrap();
        let mut out_ref_dev =
            DeviceBuf::alloc(ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4).unwrap();
        let mut out_gqa_sk_dev =
            DeviceBuf::alloc(ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4).unwrap();
        let mut out_gqa_1_dev =
            DeviceBuf::alloc(ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4).unwrap();

        fp8_dev.copy_from_host_async(&fp8_host, &stream).unwrap();
        q_dev
            .copy_from_host_async(f32_as_bytes(&q_host), &stream)
            .unwrap();
        r_dev
            .copy_from_host_async(f32_as_bytes(&r_host), &stream)
            .unwrap();
        sink_dev
            .copy_from_host_async(f32_as_bytes(&sink_host), &stream)
            .unwrap();
        gate_dev
            .copy_from_host_async(f32_as_bytes(&gate_host), &stream)
            .unwrap();
        rel_dev
            .copy_from_host_async(f32_as_bytes(&rel_host), &stream)
            .unwrap();
        let pos_bytes: Vec<u8> = pos_host.iter().flat_map(|x| x.to_le_bytes()).collect();
        let pid_bytes: Vec<u8> = page_ids_host.iter().flat_map(|x| x.to_le_bytes()).collect();
        pos_dev.copy_from_host_async(&pos_bytes, &stream).unwrap();
        pids_dev.copy_from_host_async(&pid_bytes, &stream).unwrap();
        enc_dev.copy_from_host_async(&enc_host, &stream).unwrap();

        // Reference: rows=1 per row using single-head paged_full_attn_f32_kernel
        for row in 0..ROWS {
            check(unsafe {
                ffi::barbatos_paged_full_attn_f32(
                    (q_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                    (r_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS * 16),
                    (sink_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS),
                    (gate_dev.as_ptr() as *const f32)
                        .add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                    rel_dev.as_ptr() as *const f32,
                    fp8_dev.as_ptr() as *const u8,
                    std::ptr::null(),
                    pids_dev.as_ptr() as *const u32,
                    std::ptr::null(),
                    enc_dev.as_ptr() as *const u8,
                    (pos_dev.as_ptr() as *const i32).add(row),
                    1,
                    0,
                    -1,
                    -1,
                    (out_ref_dev.as_mut_ptr() as *mut f32)
                        .add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    stream.raw(),
                )
            })
            .unwrap();
        }

        // GQA-3 SPLIT_K=3 path (rows=16 with splitk_scratch != null)
        check(unsafe {
            ffi::barbatos_paged_full_attn_f32(
                q_dev.as_ptr() as *const f32,
                r_dev.as_ptr() as *const f32,
                sink_dev.as_ptr() as *const f32,
                gate_dev.as_ptr() as *const f32,
                rel_dev.as_ptr() as *const f32,
                fp8_dev.as_ptr() as *const u8,
                std::ptr::null(),
                pids_dev.as_ptr() as *const u32,
                std::ptr::null(),
                enc_dev.as_ptr() as *const u8,
                pos_dev.as_ptr() as *const i32,
                ROWS as i32,
                0,
                -1,
                -1,
                out_gqa_sk_dev.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                splitk_dev.as_mut_ptr() as *mut f32,
                stream.raw(),
            )
        })
        .unwrap();

        // GQA-3 SPLIT_K=1 path (rows=16 with splitk_scratch == null)
        check(unsafe {
            ffi::barbatos_paged_full_attn_f32(
                q_dev.as_ptr() as *const f32,
                r_dev.as_ptr() as *const f32,
                sink_dev.as_ptr() as *const f32,
                gate_dev.as_ptr() as *const f32,
                rel_dev.as_ptr() as *const f32,
                fp8_dev.as_ptr() as *const u8,
                std::ptr::null(),
                pids_dev.as_ptr() as *const u32,
                std::ptr::null(),
                enc_dev.as_ptr() as *const u8,
                pos_dev.as_ptr() as *const i32,
                ROWS as i32,
                0,
                -1,
                -1,
                out_gqa_1_dev.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                stream.raw(),
            )
        })
        .unwrap();

        let nbytes = ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4;
        let mut ref_b = vec![0u8; nbytes];
        let mut sk_b = vec![0u8; nbytes];
        let mut g1_b = vec![0u8; nbytes];
        out_ref_dev.copy_to_host_async(&mut ref_b, &stream).unwrap();
        out_gqa_sk_dev
            .copy_to_host_async(&mut sk_b, &stream)
            .unwrap();
        out_gqa_1_dev
            .copy_to_host_async(&mut g1_b, &stream)
            .unwrap();
        stream.sync().unwrap();

        let rf = bytes_as_f32(&ref_b);
        let sk = bytes_as_f32(&sk_b);
        let g1 = bytes_as_f32(&g1_b);
        let mut max_sk = 0.0f32;
        let mut max_g1 = 0.0f32;
        for i in 0..rf.len() {
            assert!(rf[i].is_finite() && sk[i].is_finite() && g1[i].is_finite());
            max_sk = max_sk.max((rf[i] - sk[i]).abs());
            max_g1 = max_g1.max((rf[i] - g1[i]).abs());
        }
        assert!(max_sk < 1e-4, "GQA-3 SPLIT_K=3 max err too high: {max_sk}");
        assert!(max_g1 < 1e-4, "GQA-3 SPLIT_K=1 max err too high: {max_g1}");

        // Batch GQA-3 SPLIT_K=3 path (rows=6 & rows=16 with per-row page tables)
        let mut bpids_host = Vec::with_capacity(ROWS * NUM_PAGES);
        let mut benc_host = Vec::with_capacity(ROWS * NUM_PAGES);
        for _ in 0..ROWS {
            bpids_host.extend_from_slice(&page_ids_host);
            benc_host.extend_from_slice(&enc_host);
        }
        let mut bpids_dev = DeviceBuf::alloc(bpids_host.len() * 4).unwrap();
        let mut benc_dev = DeviceBuf::alloc(benc_host.len()).unwrap();
        let bpid_bytes: Vec<u8> = bpids_host.iter().flat_map(|x| x.to_le_bytes()).collect();
        bpids_dev
            .copy_from_host_async(&bpid_bytes, &stream)
            .unwrap();
        benc_dev.copy_from_host_async(&benc_host, &stream).unwrap();
        for &brows in &[6usize, ROWS] {
            check(unsafe {
                ffi::barbatos_paged_full_attn_batch_f32(
                    q_dev.as_ptr() as *const f32,
                    r_dev.as_ptr() as *const f32,
                    sink_dev.as_ptr() as *const f32,
                    gate_dev.as_ptr() as *const f32,
                    rel_dev.as_ptr() as *const f32,
                    fp8_dev.as_ptr() as *const u8,
                    std::ptr::null(),
                    bpids_dev.as_ptr() as *const u32,
                    std::ptr::null(),
                    benc_dev.as_ptr() as *const u8,
                    NUM_PAGES as i32,
                    pos_dev.as_ptr() as *const i32,
                    brows as i32,
                    0,
                    -1,
                    -1,
                    out_gqa_sk_dev.as_mut_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    splitk_dev.as_mut_ptr() as *mut f32,
                    stream.raw(),
                )
            })
            .unwrap();
            let bnbytes = brows * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4;
            let mut bsk_b = vec![0u8; bnbytes];
            out_gqa_sk_dev
                .copy_to_host_async(&mut bsk_b, &stream)
                .unwrap();
            stream.sync().unwrap();
            let bsk = bytes_as_f32(&bsk_b);
            let mut max_bsk = 0.0f32;
            for i in 0..bsk.len() {
                assert!(bsk[i].is_finite());
                max_bsk = max_bsk.max((rf[i] - bsk[i]).abs());
            }
            assert!(
                max_bsk < 1e-4,
                "Batch GQA-3 SPLIT_K=3 rows={brows} max err too high: {max_bsk}"
            );
        }
    }

    #[test]
    fn cuda_moe_large_batch_mma_parity() {
        let count = device_count().unwrap_or(0);
        if count <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        const ROWS: usize = 576; // exercises rows > 512 (1024-row bucket, 8-warp MMA, 16 MiB Q8 aux offset)
        const N_EMBD: usize = 256;
        const N_FF: usize = 128;
        const K: usize = 4;
        const N_EXPERTS: usize = 128;

        // Activations, routing (hitting exp_cnt > 64 multi-pass and n_mt = 1..4), and weights
        let mut x_host = vec![0.0f32; ROWS * N_EMBD];
        for (i, v) in x_host.iter_mut().enumerate() {
            *v = (((i * 19 + 7) % 37) as f32 - 18.0) * 0.04;
        }
        let mut ids_host = vec![0i32; ROWS * K];
        let mut ws_host = vec![0.0f32; ROWS * K];
        for r in 0..ROWS {
            for j in 0..K {
                let eid = if j == 0 && r < 145 {
                    0 // 145 tokens -> parallel M_TILE=128 tiles (128 + 17)
                } else if j == 1 && r < 100 {
                    1 // 100 tokens -> n_mt = 7
                } else if j == 2 && r < 72 {
                    2 // 72 tokens -> n_mt = 5
                } else if j == 3 && r < 5 {
                    3 // 5 tokens -> n_mt = 1
                } else {
                    4 + ((r * 7 + j * 13) % (N_EXPERTS - 4))
                };
                ids_host[r * K + j] = eid as i32;
                ws_host[r * K + j] = 0.15 + 0.05 * (j as f32);
            }
        }

        // Build 4 distinct NVFP4 expert blobs (36B per 64-elem block + 16B FP32 tail)
        let nv_gu_row = (N_EMBD / 64) * 36;
        let nv_d_row = (N_FF / 64) * 36;
        let nv_blob_bytes = 2 * N_FF * nv_gu_row + N_EMBD * nv_d_row + 16;
        let mut nv_slab_host = vec![0u8; 4 * nv_blob_bytes];
        let e4m3_scales: [u8; 4] = [0x28, 0x2C, 0x30, 0x34]; // 0.25, 0.375, 0.5, 0.75
        for e in 0..4 {
            let base = e * nv_blob_bytes;
            let body = nv_blob_bytes - 16;
            for blk in 0..(body / 36) {
                let off = base + blk * 36;
                for s in 0..4 {
                    nv_slab_host[off + s] = e4m3_scales[(e + blk + s) & 3];
                }
                for q in 0..32 {
                    let lo = ((e * 3 + blk * 5 + q * 7) & 0x0F) as u8;
                    let hi = ((e * 11 + blk * 3 + q * 13 + 1) & 0x0F) as u8;
                    nv_slab_host[off + 4 + q] = (hi << 4) | lo;
                }
            }
            let tail = [0.25f32, 0.3f32, 0.2f32, 0.0f32];
            for (ti, tv) in tail.iter().enumerate() {
                nv_slab_host[base + body + ti * 4..base + body + (ti + 1) * 4]
                    .copy_from_slice(&tv.to_le_bytes());
            }
        }

        // Build 4 distinct Q8_0 expert blobs (34B per 32-elem block: FP16 d + 32x i8)
        let q8_gu_row = (N_EMBD / 32) * 34;
        let q8_d_row = (N_FF / 32) * 34;
        let q8_blob_bytes = 2 * N_FF * q8_gu_row + N_EMBD * q8_d_row;
        let mut q8_slab_host = vec![0u8; 4 * q8_blob_bytes];
        let fp16_scales: [u16; 4] = [0x2400, 0x2600, 0x2800, 0x2A00]; // small positive scales
        for e in 0..4 {
            let base = e * q8_blob_bytes;
            for blk in 0..(q8_blob_bytes / 34) {
                let off = base + blk * 34;
                let sc = fp16_scales[(e + blk) & 3].to_le_bytes();
                q8_slab_host[off] = sc[0];
                q8_slab_host[off + 1] = sc[1];
                for q in 0..32 {
                    let v = (((e * 17 + blk * 11 + q * 23) % 91) as i32 - 45) as i8;
                    q8_slab_host[off + 2 + q] = v as u8;
                }
            }
        }

        let mut x_dev = DeviceBuf::alloc(x_host.len() * 4).unwrap();
        let mut ids_dev = DeviceBuf::alloc(ids_host.len() * 4).unwrap();
        let mut ws_dev = DeviceBuf::alloc(ws_host.len() * 4).unwrap();
        let mut moe_h_dev = DeviceBuf::alloc(ROWS * K * N_FF * 4).unwrap();
        let mut out_ref_dev = DeviceBuf::alloc(ROWS * N_EMBD * 4).unwrap();
        let mut out_mma_dev = DeviceBuf::alloc(ROWS * N_EMBD * 4).unwrap();
        let mut q8_act_dev = DeviceBuf::alloc(24 * 1024 * 1024).unwrap();
        let mut nv_slab_dev = DeviceBuf::alloc(nv_slab_host.len()).unwrap();
        let mut q8_slab_dev = DeviceBuf::alloc(q8_slab_host.len()).unwrap();
        let mut nv_ptrs_dev = DeviceBuf::alloc(N_EXPERTS * 8).unwrap();
        let mut q8_ptrs_dev = DeviceBuf::alloc(N_EXPERTS * 8).unwrap();

        x_dev
            .copy_from_host_async(f32_as_bytes(&x_host), &stream)
            .unwrap();
        let ids_bytes: Vec<u8> = ids_host.iter().flat_map(|x| x.to_le_bytes()).collect();
        ids_dev.copy_from_host_async(&ids_bytes, &stream).unwrap();
        ws_dev
            .copy_from_host_async(f32_as_bytes(&ws_host), &stream)
            .unwrap();
        nv_slab_dev
            .copy_from_host_async(&nv_slab_host, &stream)
            .unwrap();
        q8_slab_dev
            .copy_from_host_async(&q8_slab_host, &stream)
            .unwrap();

        let nv_ptrs: Vec<u64> = (0..N_EXPERTS)
            .map(|i| nv_slab_dev.device_addr() + ((i & 3) * nv_blob_bytes) as u64)
            .collect();
        let q8_ptrs: Vec<u64> = (0..N_EXPERTS)
            .map(|i| q8_slab_dev.device_addr() + ((i & 3) * q8_blob_bytes) as u64)
            .collect();
        let nv_ptr_b: Vec<u8> = nv_ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
        let q8_ptr_b: Vec<u8> = q8_ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
        nv_ptrs_dev
            .copy_from_host_async(&nv_ptr_b, &stream)
            .unwrap();
        q8_ptrs_dev
            .copy_from_host_async(&q8_ptr_b, &stream)
            .unwrap();

        // 1. NVFP4 (quant_type = 40): reference (scratch_q8_1 == null) vs MMA (scratch_q8_1 != null)
        check(unsafe {
            ffi::barbatos_moe_forward_overlay(
                x_dev.as_ptr() as *const f32,
                ids_dev.as_ptr() as *const i32,
                ws_dev.as_ptr() as *const f32,
                nv_ptrs_dev.as_ptr() as *const u64,
                moe_h_dev.as_mut_ptr() as *mut f32,
                out_ref_dev.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                ROWS as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                40,
                10.0,
                10.0,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_moe_forward_overlay(
                x_dev.as_ptr() as *const f32,
                ids_dev.as_ptr() as *const i32,
                ws_dev.as_ptr() as *const f32,
                nv_ptrs_dev.as_ptr() as *const u64,
                moe_h_dev.as_mut_ptr() as *mut f32,
                out_mma_dev.as_mut_ptr() as *mut f32,
                q8_act_dev.as_mut_ptr(),
                ROWS as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                40,
                10.0,
                10.0,
                stream.raw(),
            )
        })
        .unwrap();

        let nbytes = ROWS * N_EMBD * 4;
        let mut ref_b = vec![0u8; nbytes];
        let mut mma_b = vec![0u8; nbytes];
        out_ref_dev.copy_to_host_async(&mut ref_b, &stream).unwrap();
        out_mma_dev.copy_to_host_async(&mut mma_b, &stream).unwrap();
        stream.sync().unwrap();

        let rf = bytes_as_f32(&ref_b);
        let mm = bytes_as_f32(&mma_b);
        let mut nv_max_err = 0.0f32;
        let mut nv_max_abs = 0.0f32;
        for i in 0..rf.len() {
            assert!(rf[i].is_finite() && mm[i].is_finite());
            nv_max_abs = nv_max_abs.max(rf[i].abs());
            nv_max_err = nv_max_err.max((rf[i] - mm[i]).abs());
        }
        assert!(
            nv_max_abs > 1e-3,
            "NVFP4 reference output unexpectedly near zero: {nv_max_abs}"
        );
        assert!(
            nv_max_err < 0.05 * nv_max_abs.max(1.0),
            "NVFP4 MMA parity err too high: max_err={nv_max_err}, max_abs={nv_max_abs}"
        );

        // 2. Q8_0 (quant_type = 8): reference (scratch_q8_1 == null) vs MMA (scratch_q8_1 != null)
        check(unsafe {
            ffi::barbatos_moe_forward_overlay(
                x_dev.as_ptr() as *const f32,
                ids_dev.as_ptr() as *const i32,
                ws_dev.as_ptr() as *const f32,
                q8_ptrs_dev.as_ptr() as *const u64,
                moe_h_dev.as_mut_ptr() as *mut f32,
                out_ref_dev.as_mut_ptr() as *mut f32,
                std::ptr::null_mut(),
                ROWS as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                8,
                10.0,
                10.0,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_moe_forward_overlay(
                x_dev.as_ptr() as *const f32,
                ids_dev.as_ptr() as *const i32,
                ws_dev.as_ptr() as *const f32,
                q8_ptrs_dev.as_ptr() as *const u64,
                moe_h_dev.as_mut_ptr() as *mut f32,
                out_mma_dev.as_mut_ptr() as *mut f32,
                q8_act_dev.as_mut_ptr(),
                ROWS as i32,
                N_EMBD as i32,
                N_FF as i32,
                K as i32,
                8,
                10.0,
                10.0,
                stream.raw(),
            )
        })
        .unwrap();

        out_ref_dev.copy_to_host_async(&mut ref_b, &stream).unwrap();
        out_mma_dev.copy_to_host_async(&mut mma_b, &stream).unwrap();
        stream.sync().unwrap();

        let rf = bytes_as_f32(&ref_b);
        let mm = bytes_as_f32(&mma_b);
        let mut q8_max_err = 0.0f32;
        let mut q8_max_abs = 0.0f32;
        for i in 0..rf.len() {
            assert!(rf[i].is_finite() && mm[i].is_finite());
            q8_max_abs = q8_max_abs.max(rf[i].abs());
            q8_max_err = q8_max_err.max((rf[i] - mm[i]).abs());
        }
        assert!(
            q8_max_abs > 1e-3,
            "Q8_0 reference output unexpectedly near zero: {q8_max_abs}"
        );
        assert!(
            q8_max_err < 0.05 * q8_max_abs.max(1.0),
            "Q8_0 MMA parity err too high: max_err={q8_max_err}, max_abs={q8_max_abs}"
        );

        // 3. Grouped NVFP4 + Q8_0 (rows = 45 <= 64): exercises fused prep, s_ids[512], and PDL!
        const GRP_ROWS: usize = 45;
        let grp_bytes = GRP_ROWS * N_EMBD * 4;
        for &qt in &[40i32, 8i32] {
            let ptrs = if qt == 40 {
                nv_ptrs_dev.as_ptr()
            } else {
                q8_ptrs_dev.as_ptr()
            };
            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    x_dev.as_ptr() as *const f32,
                    ids_dev.as_ptr() as *const i32,
                    ws_dev.as_ptr() as *const f32,
                    ptrs as *const u64,
                    moe_h_dev.as_mut_ptr() as *mut f32,
                    out_ref_dev.as_mut_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    GRP_ROWS as i32,
                    N_EMBD as i32,
                    N_FF as i32,
                    K as i32,
                    qt,
                    10.0,
                    10.0,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    x_dev.as_ptr() as *const f32,
                    ids_dev.as_ptr() as *const i32,
                    ws_dev.as_ptr() as *const f32,
                    ptrs as *const u64,
                    moe_h_dev.as_mut_ptr() as *mut f32,
                    out_mma_dev.as_mut_ptr() as *mut f32,
                    q8_act_dev.as_mut_ptr(),
                    GRP_ROWS as i32,
                    N_EMBD as i32,
                    N_FF as i32,
                    K as i32,
                    qt,
                    10.0,
                    10.0,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut gref = vec![0u8; grp_bytes];
            let mut gopt = vec![0u8; grp_bytes];
            out_ref_dev.copy_to_host_async(&mut gref, &stream).unwrap();
            out_mma_dev.copy_to_host_async(&mut gopt, &stream).unwrap();
            stream.sync().unwrap();
            let rf = bytes_as_f32(&gref);
            let op = bytes_as_f32(&gopt);
            let mut max_err = 0.0f32;
            let mut max_abs = 0.0f32;
            for i in 0..rf.len() {
                assert!(rf[i].is_finite() && op[i].is_finite());
                max_abs = max_abs.max(rf[i].abs());
                max_err = max_err.max((rf[i] - op[i]).abs());
            }
            assert!(max_abs > 1e-3, "Grouped qt={qt} ref near zero");
            assert!(
                max_err < 0.05 * max_abs.max(1.0),
                "Grouped qt={qt} parity err too high: max_err={max_err}, max_abs={max_abs}"
            );
        }
    }

    #[test]
    fn cuda_q8_0_soa_tile64_mma_parity() {
        if device_count().unwrap_or(0) == 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        const ROWS: usize = 161; // exercises 64x128 MMA (128 full + 33 partial tail rows)
        const IN_DIM: usize = 256; // multiple of 128 -> triggers tile64 MMA
        const N_BLOCKS: usize = IN_DIM / 32;
        const DIMS: [usize; 6] = [137, 128, 96, 24, 64, 64]; // includes non-64 multiples (137, 24)

        let mut rng_f: u64 = 0x51a7_9c33_dead_f00d;
        let mut next_f = || -> f32 {
            rng_f = rng_f
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((rng_f >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (u - 0.5) * 2.0
        };
        let mut rng_i8: u64 = 0x8b1e_4721_cafe_babe;
        let mut next_i8 = || -> i8 {
            rng_i8 = rng_i8
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng_i8 >> 56) as i8).clamp(-120, 120)
        };

        let make_soa = |out_dim: usize, next_i8: &mut dyn FnMut() -> i8| -> Vec<u8> {
            let qs_bytes = out_dim * IN_DIM;
            let ds_bytes = out_dim * N_BLOCKS * 2;
            let mut buf = vec![0u8; qs_bytes + ds_bytes];
            for b in buf[..qs_bytes].iter_mut() {
                *b = next_i8() as u8;
            }
            // Populate f16 scales (0x3800 = 0.5, 0x3400 = 0.25, 0x3c00 = 1.0)
            let scales: [u16; 4] = [0x3400, 0x3800, 0x3a00, 0x3c00];
            for idx in 0..(out_dim * N_BLOCKS) {
                let s = scales[idx & 3].to_le_bytes();
                buf[qs_bytes + idx * 2] = s[0];
                buf[qs_bytes + idx * 2 + 1] = s[1];
            }
            buf
        };

        let x_host: Vec<f32> = (0..ROWS * IN_DIM).map(|_| next_f()).collect();
        let x_bytes =
            unsafe { std::slice::from_raw_parts(x_host.as_ptr() as *const u8, x_host.len() * 4) };
        let mut x_dev = DeviceBuf::alloc(x_bytes.len()).unwrap();
        x_dev.copy_from_host_async(x_bytes, &stream).unwrap();

        let mut x_q8_dev = DeviceBuf::alloc(ROWS * N_BLOCKS * 48).unwrap();
        check(unsafe {
            ffi::barbatos_quantize_q8_1_f32(
                x_dev.as_ptr() as *const f32,
                x_q8_dev.as_mut_ptr(),
                ROWS as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();

        let mut w_devs = Vec::new();
        let mut out_mma_devs = Vec::new();
        let mut out_ref_devs = Vec::new();
        for &d in &DIMS {
            let w_host = make_soa(d, &mut next_i8);
            let mut w_dev = DeviceBuf::alloc(w_host.len()).unwrap();
            w_dev.copy_from_host_async(&w_host, &stream).unwrap();
            w_devs.push(w_dev);
            out_mma_devs.push(DeviceBuf::alloc(ROWS * d * 4).unwrap());
            out_ref_devs.push(DeviceBuf::alloc(ROWS * d * 4).unwrap());
        }

        // 1. Single GEMM tile64 MMA vs row-by-row (rows=1) scalar SoA reference
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                w_devs[0].as_ptr(),
                x_q8_dev.as_ptr(),
                out_mma_devs[0].as_mut_ptr() as *mut f32,
                ROWS as i32,
                DIMS[0] as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
        for r in 0..ROWS {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    w_devs[0].as_ptr(),
                    (x_q8_dev.as_ptr() as *const u8).add(r * N_BLOCKS * 48) as *const c_void,
                    (out_ref_devs[0].as_mut_ptr() as *mut f32).add(r * DIMS[0]),
                    1,
                    DIMS[0] as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        let mut mma_b = vec![0u8; ROWS * DIMS[0] * 4];
        let mut ref_b = vec![0u8; ROWS * DIMS[0] * 4];
        out_mma_devs[0]
            .copy_to_host_async(&mut mma_b, &stream)
            .unwrap();
        out_ref_devs[0]
            .copy_to_host_async(&mut ref_b, &stream)
            .unwrap();
        stream.sync().unwrap();

        let mm = bytes_as_f32(&mma_b);
        let rf = bytes_as_f32(&ref_b);
        let mut max_err = 0.0f32;
        let mut max_abs = 0.0f32;
        for i in 0..rf.len() {
            assert!(rf[i].is_finite() && mm[i].is_finite());
            max_abs = max_abs.max(rf[i].abs());
            max_err = max_err.max((rf[i] - mm[i]).abs());
        }
        assert!(max_abs > 1.0, "single SoA reference near zero: {max_abs}");
        assert!(
            max_err < 1e-3 * max_abs.max(1.0),
            "single SoA tile64 MMA parity err too high: max_err={max_err}, max_abs={max_abs}"
        );

        // 2. Fused 6-way GEMM tile64 MMA vs row-by-row (rows=1) q6 reference
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                w_devs[0].as_ptr(),
                out_mma_devs[0].as_mut_ptr() as *mut f32,
                DIMS[0] as i32,
                w_devs[1].as_ptr(),
                out_mma_devs[1].as_mut_ptr() as *mut f32,
                DIMS[1] as i32,
                w_devs[2].as_ptr(),
                out_mma_devs[2].as_mut_ptr() as *mut f32,
                DIMS[2] as i32,
                w_devs[3].as_ptr(),
                out_mma_devs[3].as_mut_ptr() as *mut f32,
                DIMS[3] as i32,
                w_devs[4].as_ptr(),
                out_mma_devs[4].as_mut_ptr() as *mut f32,
                DIMS[4] as i32,
                w_devs[5].as_ptr(),
                out_mma_devs[5].as_mut_ptr() as *mut f32,
                DIMS[5] as i32,
                x_q8_dev.as_ptr(),
                ROWS as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
        for r in 0..ROWS {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    w_devs[0].as_ptr(),
                    (out_ref_devs[0].as_mut_ptr() as *mut f32).add(r * DIMS[0]),
                    DIMS[0] as i32,
                    w_devs[1].as_ptr(),
                    (out_ref_devs[1].as_mut_ptr() as *mut f32).add(r * DIMS[1]),
                    DIMS[1] as i32,
                    w_devs[2].as_ptr(),
                    (out_ref_devs[2].as_mut_ptr() as *mut f32).add(r * DIMS[2]),
                    DIMS[2] as i32,
                    w_devs[3].as_ptr(),
                    (out_ref_devs[3].as_mut_ptr() as *mut f32).add(r * DIMS[3]),
                    DIMS[3] as i32,
                    w_devs[4].as_ptr(),
                    (out_ref_devs[4].as_mut_ptr() as *mut f32).add(r * DIMS[4]),
                    DIMS[4] as i32,
                    w_devs[5].as_ptr(),
                    (out_ref_devs[5].as_mut_ptr() as *mut f32).add(r * DIMS[5]),
                    DIMS[5] as i32,
                    (x_q8_dev.as_ptr() as *const u8).add(r * N_BLOCKS * 48) as *const c_void,
                    1,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        for k in 0..6 {
            let mut mb = vec![0u8; ROWS * DIMS[k] * 4];
            let mut rb = vec![0u8; ROWS * DIMS[k] * 4];
            out_mma_devs[k]
                .copy_to_host_async(&mut mb, &stream)
                .unwrap();
            out_ref_devs[k]
                .copy_to_host_async(&mut rb, &stream)
                .unwrap();
            stream.sync().unwrap();
            let mm = bytes_as_f32(&mb);
            let rf = bytes_as_f32(&rb);
            let mut ke = 0.0f32;
            let mut ka = 0.0f32;
            for i in 0..rf.len() {
                assert!(rf[i].is_finite() && mm[i].is_finite());
                ka = ka.max(rf[i].abs());
                ke = ke.max((rf[i] - mm[i]).abs());
            }
            assert!(ka > 1.0, "q6[{k}] reference near zero: {ka}");
            assert!(
                ke < 1e-3 * ka.max(1.0),
                "q6[{k}] tile64 MMA parity err too high: max_err={ke}, max_abs={ka}"
            );
        }
    }

    #[test]
    fn cuda_prefill_attn_mma_parity() {
        if device_count().unwrap_or(0) == 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        const ROWS: usize = 73; // > 32 triggers flash_prefill_gqa3_mma_kernel; 73%16 = 9 tests tail > 8
        const POS0: usize = 80;
        const NUM_PAGES: usize = 10; // covers pos 0..159 (pos0 + rows - 1 = 152)
        const SWA_CAP: usize = 256;
        const SWA_WIN: usize = 64;

        let mut rng: u64 = 0x1357_2468_abcd_ef01;
        let mut next_f = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (u - 0.5) * 1.5
        };

        let f32_as_bytes = |s: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
        };

        let q_h: Vec<f32> = (0..ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM)
            .map(|_| next_f())
            .collect();
        let r_h: Vec<f32> = (0..ROWS * BARBATOS_Q_HEADS * 16)
            .map(|_| next_f() * 0.2)
            .collect();
        let sink_h: Vec<f32> = (0..ROWS * BARBATOS_Q_HEADS)
            .map(|_| next_f() * 0.5)
            .collect();
        let gate_h: Vec<f32> = (0..ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM)
            .map(|_| next_f())
            .collect();
        let rel_h: Vec<f32> = (0..1024 * 16).map(|_| next_f() * 0.2).collect();
        let pos_h: Vec<i32> = (0..ROWS).map(|i| (POS0 + i) as i32).collect();
        let pos_bytes: Vec<u8> = pos_h.iter().flat_map(|x| x.to_le_bytes()).collect();

        // Safe finite FP8 E4M3 codes (0x20..0x4f, +/- 0.0625..3.75)
        let mut fp8_rng: u64 = 0x9988_7766_5544_3322;
        let mut next_fp8 = || -> u8 {
            fp8_rng = fp8_rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mag = 0x20u8 + (((fp8_rng >> 56) as u8) % 0x28u8);
            let sign = (((fp8_rng >> 48) & 1) as u8) << 7;
            sign | mag
        };

        let mut q_dev = DeviceBuf::alloc(q_h.len() * 4).unwrap();
        let mut r_dev = DeviceBuf::alloc(r_h.len() * 4).unwrap();
        let mut sink_dev = DeviceBuf::alloc(sink_h.len() * 4).unwrap();
        let mut gate_dev = DeviceBuf::alloc(gate_h.len() * 4).unwrap();
        let mut rel_dev = DeviceBuf::alloc(rel_h.len() * 4).unwrap();
        let mut pos_dev = DeviceBuf::alloc(pos_bytes.len()).unwrap();
        q_dev
            .copy_from_host_async(f32_as_bytes(&q_h), &stream)
            .unwrap();
        r_dev
            .copy_from_host_async(f32_as_bytes(&r_h), &stream)
            .unwrap();
        sink_dev
            .copy_from_host_async(f32_as_bytes(&sink_h), &stream)
            .unwrap();
        gate_dev
            .copy_from_host_async(f32_as_bytes(&gate_h), &stream)
            .unwrap();
        rel_dev
            .copy_from_host_async(f32_as_bytes(&rel_h), &stream)
            .unwrap();
        pos_dev.copy_from_host_async(&pos_bytes, &stream).unwrap();

        let out_bytes = ROWS * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM * 4;
        let q8_bytes = ROWS * (BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM / 32) * 48;
        let mut out_mma_dev = DeviceBuf::alloc(out_bytes).unwrap();
        let mut out_ref_dev = DeviceBuf::alloc(out_bytes).unwrap();
        let mut out_q8_dev = DeviceBuf::alloc(q8_bytes).unwrap();

        // ---- 1. SWA FlashAttention-2 MMA vs rows=1 scalar reference ----
        let swa_bytes = SWA_CAP * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
        let k_ring_h: Vec<u8> = (0..swa_bytes).map(|_| next_fp8()).collect();
        let v_ring_h: Vec<u8> = (0..swa_bytes).map(|_| next_fp8()).collect();
        let mut k_ring_dev = DeviceBuf::alloc(swa_bytes).unwrap();
        let mut v_ring_dev = DeviceBuf::alloc(swa_bytes).unwrap();
        k_ring_dev.copy_from_host_async(&k_ring_h, &stream).unwrap();
        v_ring_dev.copy_from_host_async(&v_ring_h, &stream).unwrap();

        check(unsafe {
            ffi::barbatos_swa_attn_f32(
                q_dev.as_ptr() as *const f32,
                r_dev.as_ptr() as *const f32,
                sink_dev.as_ptr() as *const f32,
                gate_dev.as_ptr() as *const f32,
                rel_dev.as_ptr() as *const f32,
                k_ring_dev.as_ptr() as *const u8,
                v_ring_dev.as_ptr() as *const u8,
                pos_dev.as_ptr() as *const i32,
                ROWS as i32,
                SWA_CAP as i32,
                SWA_WIN as i32,
                out_mma_dev.as_mut_ptr() as *mut f32,
                out_q8_dev.as_mut_ptr(),
                std::ptr::null_mut(),
                stream.raw(),
            )
        })
        .unwrap();

        for row in 0..ROWS {
            check(unsafe {
                ffi::barbatos_swa_attn_f32(
                    (q_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                    (r_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS * 16),
                    (sink_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS),
                    (gate_dev.as_ptr() as *const f32)
                        .add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                    rel_dev.as_ptr() as *const f32,
                    k_ring_dev.as_ptr() as *const u8,
                    v_ring_dev.as_ptr() as *const u8,
                    (pos_dev.as_ptr() as *const i32).add(row),
                    1,
                    SWA_CAP as i32,
                    SWA_WIN as i32,
                    (out_ref_dev.as_mut_ptr() as *mut f32)
                        .add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    stream.raw(),
                )
            })
            .unwrap();
        }
        let mut mma_b = vec![0u8; out_bytes];
        let mut ref_b = vec![0u8; out_bytes];
        out_mma_dev.copy_to_host_async(&mut mma_b, &stream).unwrap();
        out_ref_dev.copy_to_host_async(&mut ref_b, &stream).unwrap();
        stream.sync().unwrap();

        let mm = bytes_as_f32(&mma_b);
        let rf = bytes_as_f32(&ref_b);
        let mut swa_err = 0.0f32;
        let mut swa_abs = 0.0f32;
        for i in 0..rf.len() {
            assert!(rf[i].is_finite() && mm[i].is_finite(), "SWA NaN/Inf at {i}");
            swa_abs = swa_abs.max(rf[i].abs());
            swa_err = swa_err.max((rf[i] - mm[i]).abs());
        }
        assert!(swa_abs > 1e-2, "SWA ref unexpectedly near zero: {swa_abs}");
        assert!(
            swa_err < 5e-3 * swa_abs.max(1.0),
            "SWA FlashAttention MMA parity err too high: max_err={swa_err}, max_abs={swa_abs}"
        );

        // ---- 2. Paged Full FlashAttention-2 MMA (FP8 + Residual INT2) vs rows=1 reference ----
        let fp8_pool_h: Vec<u8> = (0..NUM_PAGES * BARBATOS_FP8_PAGE_BYTES)
            .map(|_| next_fp8())
            .collect();
        let mut fp8_dev = DeviceBuf::alloc(fp8_pool_h.len()).unwrap();
        fp8_dev.copy_from_host_async(&fp8_pool_h, &stream).unwrap();
        let mut res2_dev = DeviceBuf::alloc(NUM_PAGES * BARBATOS_RES2_PAGE_BYTES).unwrap();
        // Compact pages 0..3 into res2 pool to exercise BARBATOS_KV_LOOP_RESIDUAL_INT2 path too!
        for pg in 0..4u32 {
            check(unsafe {
                ffi::barbatos_residual_compact_page(
                    fp8_dev.as_ptr() as *const u8,
                    pg,
                    res2_dev.as_mut_ptr() as *mut u8,
                    pg,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        let pids_h: Vec<u32> = (0..NUM_PAGES as u32).collect();
        let rids_h: Vec<u32> = (0..NUM_PAGES as u32)
            .map(|p| if p < 4 { p } else { 0xFFFFFFFFu32 })
            .collect();
        let enc_h: Vec<u8> = (0..NUM_PAGES)
            .map(|p| if p < 4 { 1u8 } else { 0u8 })
            .collect();
        let pids_b: Vec<u8> = pids_h.iter().flat_map(|x| x.to_le_bytes()).collect();
        let rids_b: Vec<u8> = rids_h.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut pids_dev = DeviceBuf::alloc(pids_b.len()).unwrap();
        let mut rids_dev = DeviceBuf::alloc(rids_b.len()).unwrap();
        let mut enc_dev = DeviceBuf::alloc(enc_h.len()).unwrap();
        pids_dev.copy_from_host_async(&pids_b, &stream).unwrap();
        rids_dev.copy_from_host_async(&rids_b, &stream).unwrap();
        enc_dev.copy_from_host_async(&enc_h, &stream).unwrap();

        check(unsafe {
            ffi::barbatos_paged_full_attn_f32(
                q_dev.as_ptr() as *const f32,
                r_dev.as_ptr() as *const f32,
                sink_dev.as_ptr() as *const f32,
                gate_dev.as_ptr() as *const f32,
                rel_dev.as_ptr() as *const f32,
                fp8_dev.as_ptr() as *const u8,
                res2_dev.as_ptr() as *const u8,
                pids_dev.as_ptr() as *const u32,
                rids_dev.as_ptr() as *const u32,
                enc_dev.as_ptr() as *const u8,
                pos_dev.as_ptr() as *const i32,
                ROWS as i32,
                1, // full_visit_idx = 1 (res_slot = 0, anchor = 5)
                5,
                0,
                out_mma_dev.as_mut_ptr() as *mut f32,
                out_q8_dev.as_mut_ptr(),
                std::ptr::null_mut(),
                stream.raw(),
            )
        })
        .unwrap();

        for row in 0..ROWS {
            check(unsafe {
                ffi::barbatos_paged_full_attn_f32(
                    (q_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                    (r_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS * 16),
                    (sink_dev.as_ptr() as *const f32).add(row * BARBATOS_Q_HEADS),
                    (gate_dev.as_ptr() as *const f32)
                        .add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                    rel_dev.as_ptr() as *const f32,
                    fp8_dev.as_ptr() as *const u8,
                    res2_dev.as_ptr() as *const u8,
                    pids_dev.as_ptr() as *const u32,
                    rids_dev.as_ptr() as *const u32,
                    enc_dev.as_ptr() as *const u8,
                    (pos_dev.as_ptr() as *const i32).add(row),
                    1,
                    1,
                    5,
                    0,
                    (out_ref_dev.as_mut_ptr() as *mut f32)
                        .add(row * BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    stream.raw(),
                )
            })
            .unwrap();
        }
        out_mma_dev.copy_to_host_async(&mut mma_b, &stream).unwrap();
        out_ref_dev.copy_to_host_async(&mut ref_b, &stream).unwrap();
        stream.sync().unwrap();

        let mm = bytes_as_f32(&mma_b);
        let rf = bytes_as_f32(&ref_b);
        let mut full_err = 0.0f32;
        let mut full_abs = 0.0f32;
        for i in 0..rf.len() {
            assert!(
                rf[i].is_finite() && mm[i].is_finite(),
                "Paged Full NaN/Inf at {i}"
            );
            full_abs = full_abs.max(rf[i].abs());
            full_err = full_err.max((rf[i] - mm[i]).abs());
        }
        assert!(
            full_abs > 1e-2,
            "Paged Full ref unexpectedly near zero: {full_abs}"
        );
        assert!(
            full_err < 5e-3 * full_abs.max(1.0),
            "Paged Full FlashAttention MMA parity err too high: max_err={full_err}, max_abs={full_abs}"
        );
    }

    #[test]
    fn cuda_sample_gumbel_parity() {
        if device_count().unwrap_or(0) == 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        const ROWS: usize = 8;
        const VOCAB: usize = 4096;
        let mut logits = vec![-10.0f32; ROWS * VOCAB];
        for r in 0..ROWS {
            logits[r * VOCAB + (r * 317 + 42)] = 12.0; // sharp peak
            logits[r * VOCAB + (r * 317 + 43)] = 11.5; // close runner-up
        }
        let logits_b =
            unsafe { std::slice::from_raw_parts(logits.as_ptr() as *const u8, logits.len() * 4) };
        let mut logits_dev = DeviceBuf::alloc(logits_b.len()).unwrap();
        logits_dev.copy_from_host_async(logits_b, &stream).unwrap();
        let mut out_dev = DeviceBuf::alloc(ROWS * 4).unwrap();
        let mut params_dev = DeviceBuf::alloc(16).unwrap();

        // 1. Greedy mode (inv_temp = 0.0) -> must pick exact peaks
        let mut params_b = [0u8; 16];
        params_dev.copy_from_host_async(&params_b, &stream).unwrap();
        check(unsafe {
            ffi::barbatos_sample_gumbel_f32(
                logits_dev.as_ptr() as *const f32,
                out_dev.as_mut_ptr() as *mut i32,
                ROWS as i32,
                VOCAB as i32,
                params_dev.as_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        let mut out_b = vec![0u8; ROWS * 4];
        out_dev.copy_to_host_async(&mut out_b, &stream).unwrap();
        stream.sync().unwrap();
        for r in 0..ROWS {
            let id = i32::from_le_bytes(out_b[r * 4..(r + 1) * 4].try_into().unwrap());
            assert_eq!(id, (r * 317 + 42) as i32, "greedy mismatch at row {r}");
        }

        // 2. Sampled mode (temp = 0.5 -> inv_temp = 2.0): top-2 peaks have >99.99% mass; over 16 seeds both should appear
        let inv_t: f32 = 2.0;
        params_b[0..4].copy_from_slice(&inv_t.to_le_bytes());
        let mut saw_first = 0usize;
        let mut saw_second = 0usize;
        for s in 1u64..=16 {
            params_b[8..16].copy_from_slice(&(s.wrapping_mul(0x517cc1b727220a95u64)).to_le_bytes());
            params_dev.copy_from_host_async(&params_b, &stream).unwrap();
            check(unsafe {
                ffi::barbatos_sample_gumbel_f32(
                    logits_dev.as_ptr() as *const f32,
                    out_dev.as_mut_ptr() as *mut i32,
                    ROWS as i32,
                    VOCAB as i32,
                    params_dev.as_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();
            out_dev.copy_to_host_async(&mut out_b, &stream).unwrap();
            stream.sync().unwrap();
            for r in 0..ROWS {
                let id = i32::from_le_bytes(out_b[r * 4..(r + 1) * 4].try_into().unwrap());
                let p0 = (r * 317 + 42) as i32;
                let p1 = p0 + 1;
                assert!(
                    id == p0 || id == p1,
                    "unexpected low-prob token {id} at row {r}"
                );
                if id == p0 {
                    saw_first += 1;
                }
                if id == p1 {
                    saw_second += 1;
                }
            }
        }
        assert!(
            saw_first > 0 && saw_second > 0,
            "Gumbel sampler failed to explore both peaks: {saw_first}/{saw_second}"
        );

        // 3. Per-row mixed mode (`_pad = 1`): even rows greedy (inv_temp=0.0), odd rows sampled (inv_temp=2.0)
        let mut per_row_dev = DeviceBuf::alloc(ROWS * 16).unwrap();
        let mut per_row_b = vec![0u8; ROWS * 16];
        let mut odd_p0 = 0usize;
        let mut odd_p1 = 0usize;
        for s in 1u64..=16 {
            for r in 0..ROWS {
                let inv_r: f32 = if r % 2 == 0 { 0.0 } else { 2.0 };
                let seed_r: u64 = (s * 17 + r as u64).wrapping_mul(0x517cc1b727220a95u64);
                per_row_b[r * 16..r * 16 + 4].copy_from_slice(&inv_r.to_le_bytes());
                per_row_b[r * 16 + 4..r * 16 + 8].copy_from_slice(&1u32.to_le_bytes());
                per_row_b[r * 16 + 8..r * 16 + 16].copy_from_slice(&seed_r.to_le_bytes());
            }
            per_row_dev
                .copy_from_host_async(&per_row_b, &stream)
                .unwrap();
            check(unsafe {
                ffi::barbatos_sample_gumbel_f32(
                    logits_dev.as_ptr() as *const f32,
                    out_dev.as_mut_ptr() as *mut i32,
                    ROWS as i32,
                    VOCAB as i32,
                    per_row_dev.as_ptr(),
                    stream.raw(),
                )
            })
            .unwrap();
            out_dev.copy_to_host_async(&mut out_b, &stream).unwrap();
            stream.sync().unwrap();
            for r in 0..ROWS {
                let id = i32::from_le_bytes(out_b[r * 4..(r + 1) * 4].try_into().unwrap());
                let p0 = (r * 317 + 42) as i32;
                let p1 = p0 + 1;
                if r % 2 == 0 {
                    assert_eq!(id, p0, "per-row greedy row {r} drifted to {id}");
                } else {
                    assert!(
                        id == p0 || id == p1,
                        "per-row sampled row {r} picked unexpected {id}"
                    );
                    if id == p0 {
                        odd_p0 += 1;
                    }
                    if id == p1 {
                        odd_p1 += 1;
                    }
                }
            }
        }
        assert!(
            odd_p0 > 0 && odd_p1 > 0,
            "per-row Gumbel failed to explore both peaks: {odd_p0}/{odd_p1}"
        );
    }

    #[test]
    fn cuda_f32_and_ctrl_bf16_tile64_mma_parity() {
        if device_count().unwrap_or(0) == 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        const ROWS: usize = 73; // >= 32 triggers tile64 MMA; 73%64=9 exercises partial tail
        const IN_DIM: usize = 256;
        const OUT_DIM: usize = 128;
        const RANK: usize = 64;
        const CTRL_DIM: usize = 137; // non-64 multiple tail

        let mut rng: u64 = 0x7711_3399_aabb_ccdd;
        let mut next_f = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (u - 0.5) * 1.2
        };
        let f32_to_bf16 = |v: f32| -> u16 {
            ((v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1))) >> 16) as u16
        };
        let f32_as_bytes = |s: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
        };
        let u16_as_bytes = |s: &[u16]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
        };

        // ---- 1. barbatos_f32_gemm_f32 (TF32 tile64 MMA vs rows=1 F32 reference) ----
        let w_h: Vec<f32> = (0..OUT_DIM * IN_DIM).map(|_| next_f()).collect();
        let x_h: Vec<f32> = (0..ROWS * IN_DIM).map(|_| next_f()).collect();
        let mut w_dev = DeviceBuf::alloc(w_h.len() * 4).unwrap();
        let mut x_dev = DeviceBuf::alloc(x_h.len() * 4).unwrap();
        let mut out_mma = DeviceBuf::alloc(ROWS * OUT_DIM * 4).unwrap();
        let mut out_ref = DeviceBuf::alloc(ROWS * OUT_DIM * 4).unwrap();
        w_dev
            .copy_from_host_async(f32_as_bytes(&w_h), &stream)
            .unwrap();
        x_dev
            .copy_from_host_async(f32_as_bytes(&x_h), &stream)
            .unwrap();

        check(unsafe {
            ffi::barbatos_f32_gemm_f32(
                w_dev.as_ptr() as *const f32,
                x_dev.as_ptr() as *const f32,
                out_mma.as_mut_ptr() as *mut f32,
                ROWS as i32,
                OUT_DIM as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
        for r in 0..ROWS {
            check(unsafe {
                ffi::barbatos_f32_gemm_f32(
                    w_dev.as_ptr() as *const f32,
                    (x_dev.as_ptr() as *const f32).add(r * IN_DIM),
                    (out_ref.as_mut_ptr() as *mut f32).add(r * OUT_DIM),
                    1,
                    OUT_DIM as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        let mut mb = vec![0u8; ROWS * OUT_DIM * 4];
        let mut rb = vec![0u8; ROWS * OUT_DIM * 4];
        out_mma.copy_to_host_async(&mut mb, &stream).unwrap();
        out_ref.copy_to_host_async(&mut rb, &stream).unwrap();
        stream.sync().unwrap();
        let (mm, rf) = (bytes_as_f32(&mb), bytes_as_f32(&rb));
        let mut max_err = 0.0f32;
        let mut max_abs = 0.0f32;
        for i in 0..rf.len() {
            assert!(rf[i].is_finite() && mm[i].is_finite());
            max_abs = max_abs.max(rf[i].abs());
            max_err = max_err.max((rf[i] - mm[i]).abs());
        }
        assert!(max_abs > 1.0);
        assert!(
            max_err < 5e-3 * max_abs,
            "TF32 F32 GEMM err={max_err}, abs={max_abs}"
        );

        // ---- 2. barbatos_ctrl_down_bf16 (BF16 tile64 MMA vs rows=1 reference, 3 slots) ----
        let d_h: Vec<Vec<u16>> = (0..3)
            .map(|_| (0..RANK * IN_DIM).map(|_| f32_to_bf16(next_f())).collect())
            .collect();
        let pair_h: Vec<f32> = (0..3 * ROWS * IN_DIM).map(|_| next_f()).collect();
        let mut d_devs: Vec<DeviceBuf> = Vec::new();
        for s in 0..3 {
            let mut b = DeviceBuf::alloc(d_h[s].len() * 2).unwrap();
            b.copy_from_host_async(u16_as_bytes(&d_h[s]), &stream)
                .unwrap();
            d_devs.push(b);
        }
        let mut pair_dev = DeviceBuf::alloc(pair_h.len() * 4).unwrap();
        pair_dev
            .copy_from_host_async(f32_as_bytes(&pair_h), &stream)
            .unwrap();
        let mut z_mma = DeviceBuf::alloc(3 * ROWS * RANK * 4).unwrap();
        let mut z_ref = DeviceBuf::alloc(3 * ROWS * RANK * 4).unwrap();

        check(unsafe {
            ffi::barbatos_ctrl_down_bf16(
                d_devs[0].as_ptr() as *const u16,
                d_devs[1].as_ptr() as *const u16,
                d_devs[2].as_ptr() as *const u16,
                pair_dev.as_ptr() as *const f32,
                z_mma.as_mut_ptr() as *mut f32,
                3,
                ROWS as i32,
                RANK as i32,
                IN_DIM as i32,
                stream.raw(),
            )
        })
        .unwrap();
        for s in 0..3 {
            for r in 0..ROWS {
                check(unsafe {
                    ffi::barbatos_ctrl_down_bf16(
                        d_devs[s].as_ptr() as *const u16,
                        d_devs[s].as_ptr() as *const u16,
                        d_devs[s].as_ptr() as *const u16,
                        (pair_dev.as_ptr() as *const f32).add((s * ROWS + r) * IN_DIM),
                        (z_ref.as_mut_ptr() as *mut f32).add((s * ROWS + r) * RANK),
                        1,
                        1,
                        RANK as i32,
                        IN_DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
        }
        let mut zmb = vec![0u8; 3 * ROWS * RANK * 4];
        let mut zrb = vec![0u8; 3 * ROWS * RANK * 4];
        z_mma.copy_to_host_async(&mut zmb, &stream).unwrap();
        z_ref.copy_to_host_async(&mut zrb, &stream).unwrap();
        stream.sync().unwrap();
        let (zm, zr) = (bytes_as_f32(&zmb), bytes_as_f32(&zrb));
        let mut z_err = 0.0f32;
        let mut z_abs = 0.0f32;
        for i in 0..zr.len() {
            assert!(zr[i].is_finite() && zm[i].is_finite());
            z_abs = z_abs.max(zr[i].abs());
            z_err = z_err.max((zr[i] - zm[i]).abs());
        }
        assert!(z_abs > 1.0);
        assert!(
            z_err < 2e-2 * z_abs,
            "ctrl_down BF16 MMA err={z_err}, abs={z_abs}"
        );

        // ---- 3. barbatos_ctrl_gfb_3x_bf16 (BF16 tile64 MMA vs rows=1 reference, non-64 dim=137) ----
        let dest_h: Vec<f32> = (0..3 * ROWS * CTRL_DIM).map(|_| next_f()).collect();
        let msg_h: Vec<f32> = (0..3 * ROWS * CTRL_DIM).map(|_| next_f()).collect();
        let z_in_h: Vec<f32> = (0..3 * ROWS * RANK).map(|_| next_f() * 0.25).collect();
        let mut dest_dev = DeviceBuf::alloc(dest_h.len() * 4).unwrap();
        let mut msg_dev = DeviceBuf::alloc(msg_h.len() * 4).unwrap();
        let mut zin_dev = DeviceBuf::alloc(z_in_h.len() * 4).unwrap();
        dest_dev
            .copy_from_host_async(f32_as_bytes(&dest_h), &stream)
            .unwrap();
        msg_dev
            .copy_from_host_async(f32_as_bytes(&msg_h), &stream)
            .unwrap();
        zin_dev
            .copy_from_host_async(f32_as_bytes(&z_in_h), &stream)
            .unwrap();

        let mut g_devs = Vec::new();
        let mut f_devs = Vec::new();
        for _ in 0..3 {
            let gh: Vec<u16> = (0..CTRL_DIM * RANK)
                .map(|_| f32_to_bf16(next_f() * 0.3))
                .collect();
            let fh: Vec<u16> = (0..CTRL_DIM * RANK)
                .map(|_| f32_to_bf16(next_f() * 0.3))
                .collect();
            let mut gd = DeviceBuf::alloc(gh.len() * 2).unwrap();
            let mut fd = DeviceBuf::alloc(fh.len() * 2).unwrap();
            gd.copy_from_host_async(u16_as_bytes(&gh), &stream).unwrap();
            fd.copy_from_host_async(u16_as_bytes(&fh), &stream).unwrap();
            g_devs.push(gd);
            f_devs.push(fd);
        }
        let mut gfb_mma = DeviceBuf::alloc(3 * ROWS * CTRL_DIM * 4).unwrap();
        let mut gfb_ref = DeviceBuf::alloc(3 * ROWS * CTRL_DIM * 4).unwrap();

        check(unsafe {
            ffi::barbatos_ctrl_gfb_3x_bf16(
                dest_dev.as_ptr() as *const f32,
                1,
                msg_dev.as_ptr() as *const f32,
                zin_dev.as_ptr() as *const f32,
                g_devs[0].as_ptr() as *const u16,
                f_devs[0].as_ptr() as *const u16,
                g_devs[1].as_ptr() as *const u16,
                f_devs[1].as_ptr() as *const u16,
                g_devs[2].as_ptr() as *const u16,
                f_devs[2].as_ptr() as *const u16,
                gfb_mma.as_mut_ptr() as *mut f32,
                ROWS as i32,
                CTRL_DIM as i32,
                RANK as i32,
                stream.raw(),
            )
        })
        .unwrap();
        for s in 0..3 {
            for r in 0..ROWS {
                check(unsafe {
                    ffi::barbatos_ctrl_gain_forget_blend_bf16(
                        (dest_dev.as_ptr() as *const f32).add((s * ROWS + r) * CTRL_DIM),
                        (msg_dev.as_ptr() as *const f32).add((s * ROWS + r) * CTRL_DIM),
                        (zin_dev.as_ptr() as *const f32).add((s * ROWS + r) * RANK),
                        g_devs[s].as_ptr() as *const u16,
                        f_devs[s].as_ptr() as *const u16,
                        (gfb_ref.as_mut_ptr() as *mut f32).add((s * ROWS + r) * CTRL_DIM),
                        1,
                        CTRL_DIM as i32,
                        RANK as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
        }
        let mut gmb = vec![0u8; 3 * ROWS * CTRL_DIM * 4];
        let mut grb = vec![0u8; 3 * ROWS * CTRL_DIM * 4];
        gfb_mma.copy_to_host_async(&mut gmb, &stream).unwrap();
        gfb_ref.copy_to_host_async(&mut grb, &stream).unwrap();
        stream.sync().unwrap();
        let (gm, gr) = (bytes_as_f32(&gmb), bytes_as_f32(&grb));
        let mut g_err = 0.0f32;
        let mut g_abs = 0.0f32;
        for i in 0..gr.len() {
            assert!(gr[i].is_finite() && gm[i].is_finite());
            g_abs = g_abs.max(gr[i].abs());
            g_err = g_err.max((gr[i] - gm[i]).abs());
        }
        assert!(g_abs > 0.1);
        assert!(
            g_err < 2e-2 * g_abs.max(1.0),
            "ctrl_gfb_3x BF16 MMA err={g_err}, abs={g_abs}"
        );

        // 4. barbatos_bf16_gemm_f32 (lm_head tilek<4, 16> for rows=16, out_dim=4096, in_dim=256)
        const LM_ROWS: usize = 16;
        const LM_OUT: usize = 4096;
        const LM_IN: usize = 256;
        let mut lm_w_bf16 = vec![0u16; LM_OUT * LM_IN];
        let mut lm_w_f32 = vec![0.0f32; LM_OUT * LM_IN];
        for i in 0..lm_w_bf16.len() {
            let v = (((i * 29 + 7) % 31) as f32 - 15.0) * 0.03;
            let b = f32_to_bf16(v);
            lm_w_bf16[i] = b;
            lm_w_f32[i] = f32::from_bits((b as u32) << 16);
        }
        let mut lm_x = vec![0.0f32; LM_ROWS * LM_IN];
        for i in 0..lm_x.len() {
            lm_x[i] = (((i * 19 + 5) % 23) as f32 - 11.0) * 0.04;
        }
        let mut lm_w_dev = DeviceBuf::alloc(LM_OUT * LM_IN * 2).unwrap();
        let mut lm_x_dev = DeviceBuf::alloc(LM_ROWS * LM_IN * 4).unwrap();
        let mut lm_out_dev = DeviceBuf::alloc(LM_ROWS * LM_OUT * 4).unwrap();
        let lm_w_bytes = unsafe {
            std::slice::from_raw_parts(lm_w_bf16.as_ptr() as *const u8, lm_w_bf16.len() * 2)
        };
        let lm_x_bytes =
            unsafe { std::slice::from_raw_parts(lm_x.as_ptr() as *const u8, lm_x.len() * 4) };
        lm_w_dev.copy_from_host_async(lm_w_bytes, &stream).unwrap();
        lm_x_dev.copy_from_host_async(lm_x_bytes, &stream).unwrap();
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                lm_w_dev.as_ptr() as *const u16,
                lm_x_dev.as_ptr() as *const f32,
                lm_out_dev.as_mut_ptr() as *mut f32,
                LM_ROWS as i32,
                LM_OUT as i32,
                LM_IN as i32,
                stream.raw(),
            )
        })
        .unwrap();
        let mut lm_ob = vec![0u8; LM_ROWS * LM_OUT * 4];
        lm_out_dev.copy_to_host_async(&mut lm_ob, &stream).unwrap();
        stream.sync().unwrap();
        let lm_gpu = bytes_as_f32(&lm_ob);
        let mut lm_err = 0.0f32;
        let mut lm_abs = 0.0f32;
        for r in 0..LM_ROWS {
            for o in (0..LM_OUT).step_by(17) {
                let mut acc = 0.0f32;
                for k in 0..LM_IN {
                    acc += lm_w_f32[o * LM_IN + k] * lm_x[r * LM_IN + k];
                }
                let got = lm_gpu[r * LM_OUT + o];
                assert!(got.is_finite());
                lm_abs = lm_abs.max(acc.abs());
                lm_err = lm_err.max((got - acc).abs());
            }
        }
        assert!(lm_abs > 0.1);
        assert!(
            lm_err < 2e-2 * lm_abs.max(1.0),
            "lm_head BF16 MMA err={lm_err}, abs={lm_abs}"
        );
    }

    #[test]
    fn cuda_pdl_chain_coherency_parity() {
        if device_count().unwrap_or(0) == 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        const DIM: usize = 2304;
        const N_BLOCKS: usize = DIM / 32;
        const STEPS: usize = 48;

        let mut rng: u64 = 0x1234_5678_9abc_def0;
        let mut next_f = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (u - 0.5) * 0.25
        };

        // Q8_0 SoA square weight [DIM, DIM]
        let qs_bytes = DIM * DIM;
        let ds_bytes = DIM * N_BLOCKS * 2;
        let mut w_soa = vec![0u8; qs_bytes + ds_bytes];
        let mut rng_w: u64 = 0xfeed_face_cafe_babe;
        for b in w_soa[..qs_bytes].iter_mut() {
            rng_w = rng_w
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (((rng_w >> 56) as i8).clamp(-64, 64)) as u8;
        }
        let scale_f16: u16 = 0x2400; // small scale so 48 iterations stay bounded
        for bi in 0..(DIM * N_BLOCKS) {
            let b = scale_f16.to_le_bytes();
            w_soa[qs_bytes + bi * 2] = b[0];
            w_soa[qs_bytes + bi * 2 + 1] = b[1];
        }
        let mut w_soa_dev = DeviceBuf::alloc(w_soa.len()).unwrap();
        w_soa_dev.copy_from_host_async(&w_soa, &stream).unwrap();

        let nw_host = vec![1.0f32; DIM];
        let mut nw_dev = DeviceBuf::alloc(DIM * 4).unwrap();
        nw_dev
            .copy_from_host_async(f32_as_bytes(&nw_host), &stream)
            .unwrap();

        for &rows in &[1usize, 4usize, 8usize] {
            let x_init: Vec<f32> = (0..rows * DIM).map(|_| next_f()).collect();
            let mut x_ref = DeviceBuf::alloc(rows * DIM * 4).unwrap();
            let mut x_pdl = DeviceBuf::alloc(rows * DIM * 4).unwrap();
            let mut y_tmp = DeviceBuf::alloc(rows * DIM * 4).unwrap();
            let mut q8_buf = DeviceBuf::alloc(rows * N_BLOCKS * 48).unwrap();

            // 1. Strictly serialized reference (stream.sync() after EVERY kernel)
            x_ref
                .copy_from_host_async(f32_as_bytes(&x_init), &stream)
                .unwrap();
            stream.sync().unwrap();
            for _ in 0..STEPS {
                check(unsafe {
                    ffi::barbatos_rmsnorm_f32(
                        x_ref.as_ptr() as *const f32,
                        nw_dev.as_ptr() as *const f32,
                        y_tmp.as_mut_ptr() as *mut f32,
                        rows as i32,
                        DIM as i32,
                        1e-6,
                        stream.raw(),
                    )
                })
                .unwrap();
                stream.sync().unwrap();
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        y_tmp.as_ptr() as *const f32,
                        q8_buf.as_mut_ptr(),
                        rows as i32,
                        DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                stream.sync().unwrap();
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        w_soa_dev.as_ptr(),
                        q8_buf.as_ptr(),
                        x_ref.as_mut_ptr() as *mut f32,
                        rows as i32,
                        DIM as i32,
                        DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                stream.sync().unwrap();
            }

            // 2. Full 48-step PDL CUDA Graph reusing exact same scratch buffers back-to-back!
            x_pdl
                .copy_from_host_async(f32_as_bytes(&x_init), &stream)
                .unwrap();
            stream.sync().unwrap();
            CudaGraphExec::begin_capture(&stream).unwrap();
            for _ in 0..STEPS {
                check(unsafe {
                    ffi::barbatos_rmsnorm_f32(
                        x_pdl.as_ptr() as *const f32,
                        nw_dev.as_ptr() as *const f32,
                        y_tmp.as_mut_ptr() as *mut f32,
                        rows as i32,
                        DIM as i32,
                        1e-6,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        y_tmp.as_ptr() as *const f32,
                        q8_buf.as_mut_ptr(),
                        rows as i32,
                        DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        w_soa_dev.as_ptr(),
                        q8_buf.as_ptr(),
                        x_pdl.as_mut_ptr() as *mut f32,
                        rows as i32,
                        DIM as i32,
                        DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            let graph = CudaGraphExec::end_capture(&stream).unwrap();
            // Replay 5 times from same initial state to catch any non-deterministic race!
            for trial in 0..5 {
                x_pdl
                    .copy_from_host_async(f32_as_bytes(&x_init), &stream)
                    .unwrap();
                graph.launch(&stream).unwrap();
                let mut ref_b = vec![0u8; rows * DIM * 4];
                let mut pdl_b = vec![0u8; rows * DIM * 4];
                x_ref.copy_to_host_async(&mut ref_b, &stream).unwrap();
                x_pdl.copy_to_host_async(&mut pdl_b, &stream).unwrap();
                stream.sync().unwrap();
                let rf = bytes_as_f32(&ref_b);
                let pf = bytes_as_f32(&pdl_b);
                let mut max_err = 0.0f32;
                for i in 0..rf.len() {
                    max_err = max_err.max((rf[i] - pf[i]).abs());
                }
                assert_eq!(
                    max_err, 0.0,
                    "PDL coherency mismatch for rows={rows} trial={trial}: max_err={max_err}"
                );
            }
        }
    }

    #[test]
    fn cuda_q8_0_soa_swiglu_mma_parity() {
        if device_count().unwrap_or(0) == 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        // Exercise SM 12.0 INT8 Tensor Core SwiGLU path (`rows >= 9 && in_dim % 128 == 0`)
        // on DFlash2 batched dimensions (`rows = 32`, plus partial-tile `rows = 16, 24`).
        const OUT_DIM: usize = 512;
        const IN_DIM: usize = 256;
        const N_BLOCKS: usize = IN_DIM / 32;

        let mut rng: u64 = 0x55aa_1234_9876_fedc;
        let mut next_u8 = || -> u8 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((rng >> 56) as i8).clamp(-64, 64)) as u8
        };
        let mut make_soa = |scale_f16: u16| -> Vec<u8> {
            let qs_bytes = OUT_DIM * IN_DIM;
            let ds_bytes = OUT_DIM * N_BLOCKS * 2;
            let mut v = vec![0u8; qs_bytes + ds_bytes];
            for b in v[..qs_bytes].iter_mut() {
                *b = next_u8();
            }
            let sb = scale_f16.to_le_bytes();
            for bi in 0..(OUT_DIM * N_BLOCKS) {
                v[qs_bytes + bi * 2] = sb[0];
                v[qs_bytes + bi * 2 + 1] = sb[1];
            }
            v
        };

        let wg_h = make_soa(0x2800);
        let wu_h = make_soa(0x2800);
        let mut wg_dev = DeviceBuf::alloc(wg_h.len()).unwrap();
        let mut wu_dev = DeviceBuf::alloc(wu_h.len()).unwrap();
        wg_dev.copy_from_host_async(&wg_h, &stream).unwrap();
        wu_dev.copy_from_host_async(&wu_h, &stream).unwrap();

        for &rows in &[16usize, 24usize, 32usize] {
            let x_h: Vec<f32> = (0..rows * IN_DIM)
                .map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.05)
                .collect();
            let mut x_dev = DeviceBuf::alloc(x_h.len() * 4).unwrap();
            let mut q8_dev = DeviceBuf::alloc(rows * N_BLOCKS * 48).unwrap();
            let mut out_mma = DeviceBuf::alloc(rows * OUT_DIM * 4).unwrap();
            let mut out_ref = DeviceBuf::alloc(rows * OUT_DIM * 4).unwrap();
            x_dev
                .copy_from_host_async(f32_as_bytes(&x_h), &stream)
                .unwrap();

            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    x_dev.as_ptr() as *const f32,
                    q8_dev.as_mut_ptr(),
                    rows as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();

            // Batched MMA kernel
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    wg_dev.as_ptr(),
                    wu_dev.as_ptr(),
                    q8_dev.as_ptr(),
                    out_mma.as_mut_ptr() as *mut f32,
                    rows as i32,
                    OUT_DIM as i32,
                    IN_DIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();

            // Row-by-row dp4a reference (`rows = 1` bypasses MMA)
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                        wg_dev.as_ptr(),
                        wu_dev.as_ptr(),
                        (q8_dev.as_ptr() as *const u8).add(r * N_BLOCKS * 48) as *const c_void,
                        (out_ref.as_mut_ptr() as *mut f32).add(r * OUT_DIM),
                        1,
                        OUT_DIM as i32,
                        IN_DIM as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }

            let mut mb = vec![0u8; rows * OUT_DIM * 4];
            let mut rb = vec![0u8; rows * OUT_DIM * 4];
            out_mma.copy_to_host_async(&mut mb, &stream).unwrap();
            out_ref.copy_to_host_async(&mut rb, &stream).unwrap();
            stream.sync().unwrap();
            let (mm, rf) = (bytes_as_f32(&mb), bytes_as_f32(&rb));
            let mut max_err = 0.0f32;
            let mut max_abs = 0.0f32;
            for i in 0..rf.len() {
                assert!(rf[i].is_finite() && mm[i].is_finite());
                max_abs = max_abs.max(rf[i].abs());
                max_err = max_err.max((rf[i] - mm[i]).abs());
            }
            assert!(max_abs > 0.05);
            assert!(
                max_err < 1e-4 * max_abs.max(1.0),
                "q8_0_soa_swiglu_mma mismatch for rows={rows}: max_err={max_err}, max_abs={max_abs}"
            );
        }
    }

    #[test]
    fn cuda_qwen4_hc_gdn_qsa_ple_and_dual_ops_hardware_parity() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        let _info = init_device(0).expect("CUDA device 0");
        let stream = CudaStream::new().unwrap();

        let f32_bytes = f32_as_bytes;
        let bytes_f32 = bytes_as_f32;

        // 1. Qwen4 HC exact FP32 (compiled WITHOUT --use_fast_math)
        {
            const ROWS: usize = 2;
            const H: usize = 64;
            const HC: usize = 4;
            let x: Vec<f32> = (0..ROWS * H)
                .map(|i| ((i as f32 * 0.13).sin()) * 0.5)
                .collect();
            let w: Vec<f32> = (0..HC * H)
                .map(|i| 1.0 + 0.05 * ((i as f32 * 0.07).cos()))
                .collect();
            let up: Vec<f32> = (0..ROWS * HC * H)
                .map(|i| ((i as f32 * 0.11).cos()) * 0.4)
                .collect();
            let inj: Vec<f32> = vec![0.2, -0.3, 0.5, 0.1, -0.1, 0.4, 0.0, 0.25];
            let branch: Vec<f32> = (0..ROWS * H)
                .map(|i| ((i as f32 * 0.19).sin()) * 0.3)
                .collect();

            let mut d_x = DeviceBuf::alloc(ROWS * H * 4).unwrap();
            let mut d_h = DeviceBuf::alloc(ROWS * HC * H * 4).unwrap();
            let mut d_h0 = DeviceBuf::alloc(ROWS * HC * H * 4).unwrap();
            let mut d_w = DeviceBuf::alloc(HC * H * 4).unwrap();
            let mut d_hn = DeviceBuf::alloc(ROWS * HC * H * 4).unwrap();
            let mut d_up = DeviceBuf::alloc(ROWS * HC * H * 4).unwrap();
            let mut d_mix = DeviceBuf::alloc(ROWS * H * 4).unwrap();
            let mut d_inj = DeviceBuf::alloc(ROWS * HC * 4).unwrap();
            let mut d_br = DeviceBuf::alloc(ROWS * H * 4).unwrap();

            d_x.copy_from_host_async(f32_bytes(&x), &stream).unwrap();
            d_w.copy_from_host_async(f32_bytes(&w), &stream).unwrap();
            d_up.copy_from_host_async(f32_bytes(&up), &stream).unwrap();
            d_inj
                .copy_from_host_async(f32_bytes(&inj), &stream)
                .unwrap();
            d_br.copy_from_host_async(f32_bytes(&branch), &stream)
                .unwrap();

            check(unsafe {
                ffi::barbatos_qwen4_hc_expand_f32(
                    d_x.as_ptr() as *const f32,
                    d_h.as_mut_ptr() as *mut f32,
                    ROWS as i32,
                    H as i32,
                    HC as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(
                    d_h0.as_mut_ptr(),
                    d_h.as_ptr(),
                    ROWS * HC * H * 4,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
                    d_h.as_ptr() as *const f32,
                    d_w.as_ptr() as *const f32,
                    d_hn.as_mut_ptr() as *mut f32,
                    ROWS as i32,
                    H as i32,
                    HC as i32,
                    1e-6,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_hc_mix_f32(
                    d_hn.as_ptr() as *const f32,
                    d_up.as_ptr() as *const f32,
                    d_mix.as_mut_ptr() as *mut f32,
                    ROWS as i32,
                    H as i32,
                    HC as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_hc_inject_add_f32(
                    d_h.as_mut_ptr() as *mut f32,
                    d_br.as_ptr() as *const f32,
                    d_inj.as_ptr() as *const f32,
                    ROWS as i32,
                    H as i32,
                    HC as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_loop_exit_blend_f32(
                    d_h0.as_ptr() as *const f32,
                    d_h.as_mut_ptr() as *mut f32,
                    (ROWS * HC * H) as i32,
                    0.35,
                    stream.raw(),
                )
            })
            .unwrap();

            // Adaptive Gen-5 contraction-gated norm-preserving HC loop blend hardware test:
            // Stream 0: clean refinement (cos ~ 0.85, moderate delta) -> boosts/preserves alpha
            // Stream 1: divergent norm blowup (3x norm, anti-aligned) -> clamps rho=0.85 and damps alpha -> 0.08!
            let mut h0_ad = vec![0.0f32; HC * H];
            let mut h1_ad = vec![0.0f32; HC * H];
            for c in 0..H {
                h0_ad[c] = if c % 2 == 0 { 1.0 } else { 0.0 };
                h1_ad[c] = if c % 2 == 0 { 0.9 } else { 0.45 };
                h0_ad[H + c] = 1.0;
                h1_ad[H + c] = -3.0; // divergent + 3x norm blowup!
                h0_ad[2 * H + c] = 1.0;
                h1_ad[2 * H + c] = 1.0;
                h0_ad[3 * H + c] = 1.0;
                h1_ad[3 * H + c] = 1.0;
            }
            let mut d_a0 = DeviceBuf::alloc(HC * H * 4).unwrap();
            let mut d_a1 = DeviceBuf::alloc(HC * H * 4).unwrap();
            let mut d_dr = DeviceBuf::alloc(HC * 4).unwrap();
            d_a0.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(h0_ad.as_ptr() as *const u8, HC * H * 4) },
                &stream,
            )
            .unwrap();
            d_a1.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(h1_ad.as_ptr() as *const u8, HC * H * 4) },
                &stream,
            )
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_loop_adaptive_blend_f32(
                    d_a0.as_ptr() as *const f32,
                    d_a1.as_mut_ptr() as *mut f32,
                    d_dr.as_mut_ptr() as *mut f32,
                    1,
                    H as i32,
                    HC as i32,
                    0.35,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut out_ad = vec![0.0f32; HC * H];
            let mut out_dr = vec![0.0f32; HC];
            d_a1.copy_to_host_async(
                unsafe {
                    std::slice::from_raw_parts_mut(out_ad.as_mut_ptr() as *mut u8, HC * H * 4)
                },
                &stream,
            )
            .unwrap();
            d_dr.copy_to_host_async(
                unsafe { std::slice::from_raw_parts_mut(out_dr.as_mut_ptr() as *mut u8, HC * 4) },
                &stream,
            )
            .unwrap();
            stream.sync().unwrap();
            assert!(
                out_dr[0] > 0.3 && out_dr[0] < 0.7,
                "expected moderate angular drift on stream 0, got {}",
                out_dr[0]
            );
            assert!(
                out_dr[1] > 1.9,
                "expected max angular drift (~2.0) on anti-aligned stream 1, got {}",
                out_dr[1]
            );
            // Anti-aligned divergent stream 1 must cleanly fall back to pure Pass 0 (+1.0)!
            assert!(
                (out_ad[H] - 1.0).abs() < 1e-4,
                "anti-aligned stream 1 should fall back to Pass 0 (+1.0), got {}",
                out_ad[H]
            );

            // Sparse QSA deadlock-free test at seq_len = 2400 > budget (2048)!
            {
                const MAX_CTX: usize = 2560;
                const POS: i32 = 2400;
                const NH: usize = 16;
                const NHK: usize = 2;
                const HD: usize = 256;
                let mut d_q = DeviceBuf::alloc(NH * HD * 4).unwrap();
                let mut d_g = DeviceBuf::alloc(NH * HD * 4).unwrap();
                let mut d_kc = DeviceBuf::alloc(MAX_CTX * NHK * HD).unwrap();
                let mut d_vc = DeviceBuf::alloc(MAX_CTX * NHK * HD).unwrap();
                let mut d_iq = DeviceBuf::alloc(4 * 128 * 4).unwrap();
                let mut d_ib = DeviceBuf::alloc((MAX_CTX / 4) * 128).unwrap();
                let mut d_out = DeviceBuf::alloc(NH * HD * 4).unwrap();
                d_q.zero_async(&stream).unwrap();
                d_g.zero_async(&stream).unwrap();
                d_kc.zero_async(&stream).unwrap();
                d_vc.zero_async(&stream).unwrap();
                d_iq.zero_async(&stream).unwrap();
                d_ib.zero_async(&stream).unwrap();
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_f32(
                        d_q.as_ptr() as *const f32,
                        d_g.as_ptr() as *const f32,
                        d_kc.as_ptr() as *const u8,
                        d_vc.as_ptr() as *const u8,
                        d_iq.as_ptr() as *const f32,
                        d_ib.as_ptr() as *const u8,
                        d_out.as_mut_ptr() as *mut f32,
                        1,
                        POS,
                        NH as i32,
                        NHK as i32,
                        HD as i32,
                        2048,
                        stream.raw(),
                    )
                })
                .unwrap();
                let mut out_qsa = vec![0.0f32; NH * HD];
                d_out
                    .copy_to_host_async(
                        unsafe {
                            std::slice::from_raw_parts_mut(
                                out_qsa.as_mut_ptr() as *mut u8,
                                NH * HD * 4,
                            )
                        },
                        &stream,
                    )
                    .unwrap();
                stream.sync().unwrap();
                assert!(
                    out_qsa.iter().all(|v| v.is_finite()),
                    "sparse QSA >2048 produced non-finite output"
                );
            }

            let mut out_mix_b = vec![0u8; ROWS * H * 4];
            let mut out_h_b = vec![0u8; ROWS * HC * H * 4];
            d_mix.copy_to_host_async(&mut out_mix_b, &stream).unwrap();
            d_h.copy_to_host_async(&mut out_h_b, &stream).unwrap();
            stream.sync().unwrap();

            // Exact CPU reference check
            let out_mix = bytes_f32(&out_mix_b);
            let out_h = bytes_f32(&out_h_b);
            for r in 0..ROWS {
                let sq: f32 = (0..H).map(|c| x[r * H + c] * x[r * H + c]).sum();
                let inv_rms = 1.0 / (sq / H as f32 + 1e-6).sqrt();
                for c in 0..H {
                    let mut ref_mix = 0.0f32;
                    for s in 0..HC {
                        let hn = x[r * H + c] * inv_rms * w[s * H + c];
                        let u = up[(r * HC + s) * H + c];
                        ref_mix += (1.0 / (1.0 + (-u).exp())) * hn;
                        let iw = 2.0 / (1.0 + (-inj[r * HC + s] / 4.0).exp());
                        let h1 = x[r * H + c] + branch[r * H + c] * iw;
                        let ref_blend = 0.65 * x[r * H + c] + 0.35 * h1;
                        assert!((out_h[(r * HC + s) * H + c] - ref_blend).abs() < 1e-5);
                    }
                    assert!((out_mix[r * H + c] - ref_mix / 4.0).abs() < 1e-5);
                }
            }
        }

        // 2. Qwen4 GDN conv1d + 3-step delta-rule recurrence + gated norm parity
        {
            const ROWS: usize = 3;
            const NK: usize = 16;
            const NV: usize = 32;
            const D: usize = 128;
            const CDIM: usize = (NK * 2 + NV) * D; // 8192
            let qkv_in: Vec<f32> = (0..ROWS * CDIM)
                .map(|i| ((i as f32 * 0.017).sin()) * 0.25)
                .collect();
            let conv_w: Vec<f32> = (0..CDIM * 4)
                .map(|i| ((i as f32 * 0.031).cos()) * 0.2)
                .collect();
            let alpha: Vec<f32> = vec![0.1; ROWS * NV];
            let beta: Vec<f32> = vec![0.2; ROWS * NV];
            let ssm_a: Vec<f32> = vec![-0.5; NV];
            let dt_b: Vec<f32> = vec![0.05; NV];
            let z: Vec<f32> = (0..ROWS * NV * D)
                .map(|i| ((i as f32 * 0.023).sin()) * 0.5)
                .collect();
            let norm_w: Vec<f32> = (0..D)
                .map(|i| 0.8 + 0.1 * (i as f32 * 0.05).cos())
                .collect();

            let mut d_qkv = DeviceBuf::alloc(qkv_in.len() * 4).unwrap();
            let mut d_cw = DeviceBuf::alloc(conv_w.len() * 4).unwrap();
            let mut d_cst = DeviceBuf::alloc(CDIM * 3 * 4).unwrap();
            let mut d_qkv_s = DeviceBuf::alloc(qkv_in.len() * 4).unwrap();
            let mut d_al = DeviceBuf::alloc(alpha.len() * 4).unwrap();
            let mut d_be = DeviceBuf::alloc(beta.len() * 4).unwrap();
            let mut d_a = DeviceBuf::alloc(ssm_a.len() * 4).unwrap();
            let mut d_dt = DeviceBuf::alloc(dt_b.len() * 4).unwrap();
            let mut d_ssm = DeviceBuf::alloc(NV * D * D * 4).unwrap();
            let mut d_out = DeviceBuf::alloc(ROWS * NV * D * 4).unwrap();
            let mut d_z = DeviceBuf::alloc(z.len() * 4).unwrap();
            let mut d_nw = DeviceBuf::alloc(norm_w.len() * 4).unwrap();

            d_qkv
                .copy_from_host_async(f32_bytes(&qkv_in), &stream)
                .unwrap();
            d_cw.copy_from_host_async(f32_bytes(&conv_w), &stream)
                .unwrap();
            d_cst.zero_async(&stream).unwrap();
            d_al.copy_from_host_async(f32_bytes(&alpha), &stream)
                .unwrap();
            d_be.copy_from_host_async(f32_bytes(&beta), &stream)
                .unwrap();
            d_a.copy_from_host_async(f32_bytes(&ssm_a), &stream)
                .unwrap();
            d_dt.copy_from_host_async(f32_bytes(&dt_b), &stream)
                .unwrap();
            d_ssm.zero_async(&stream).unwrap();
            d_z.copy_from_host_async(f32_bytes(&z), &stream).unwrap();
            d_nw.copy_from_host_async(f32_bytes(&norm_w), &stream)
                .unwrap();

            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                    d_qkv.as_ptr() as *const f32,
                    d_cw.as_ptr() as *const f32,
                    d_cst.as_mut_ptr() as *mut f32,
                    d_qkv_s.as_mut_ptr() as *mut f32,
                    ROWS as i32,
                    CDIM as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_gdn_recurrence_f32(
                    d_qkv_s.as_ptr() as *const f32,
                    d_al.as_ptr() as *const f32,
                    d_be.as_ptr() as *const f32,
                    d_a.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    d_ssm.as_mut_ptr() as *mut f32,
                    d_out.as_mut_ptr() as *mut f32,
                    ROWS as i32,
                    NK as i32,
                    NV as i32,
                    D as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_gdn_norm_gate_f32(
                    d_out.as_mut_ptr() as *mut f32,
                    d_z.as_ptr() as *const f32,
                    d_nw.as_ptr() as *const f32,
                    ROWS as i32,
                    NV as i32,
                    D as i32,
                    1e-6,
                    stream.raw(),
                )
            })
            .unwrap();

            let mut out_b = vec![0u8; ROWS * NV * D * 4];
            d_out.copy_to_host_async(&mut out_b, &stream).unwrap();
            stream.sync().unwrap();
            let out = bytes_f32(&out_b);
            assert!(out.iter().all(|v| v.is_finite()));
            assert!(out.iter().any(|&v| v.abs() > 1e-4));
        }

        // 3. Dual-Motor Softmax-256 Router + GPU Top-64 Logits + Entropy + Margin + Plato's Key Diversity Gate
        {
            const VOCAB: usize = 248_320;
            const K: usize = 64;
            let mut logits = vec![-5.0f32; VOCAB];
            logits[42] = 6.0;
            logits[12345] = 4.5;
            logits[200000] = 3.0;
            let mut d_log = DeviceBuf::alloc(VOCAB * 4).unwrap();
            let mut d_ids = DeviceBuf::alloc(K * 4).unwrap();
            let mut d_prb = DeviceBuf::alloc(K * 4).unwrap();
            let mut d_ent = DeviceBuf::alloc(4).unwrap();
            let mut d_mar = DeviceBuf::alloc(4).unwrap();
            d_log
                .copy_from_host_async(f32_bytes(&logits), &stream)
                .unwrap();

            check(unsafe {
                ffi::barbatos_topk_logits_f32(
                    d_log.as_ptr() as *const f32,
                    d_ids.as_mut_ptr() as *mut i32,
                    d_prb.as_mut_ptr() as *mut f32,
                    d_ent.as_mut_ptr() as *mut f32,
                    d_mar.as_mut_ptr() as *mut f32,
                    1,
                    VOCAB as i32,
                    K as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut ids_b = vec![0u8; K * 4];
            let mut prb_b = vec![0u8; K * 4];
            let mut ent_b = [0u8; 4];
            let mut mar_b = [0u8; 4];
            d_ids.copy_to_host_async(&mut ids_b, &stream).unwrap();
            d_prb.copy_to_host_async(&mut prb_b, &stream).unwrap();
            d_ent.copy_to_host_async(&mut ent_b, &stream).unwrap();
            d_mar.copy_to_host_async(&mut mar_b, &stream).unwrap();
            stream.sync().unwrap();

            let ids = bytes_as_i32(&ids_b);
            let prb = bytes_f32(&prb_b);
            let ent = f32::from_le_bytes(ent_b);
            let mar = f32::from_le_bytes(mar_b);
            assert_eq!(ids[0], 42);
            assert_eq!(ids[1], 12345);
            assert_eq!(ids[2], 200000);
            assert!(prb[0] > prb[1] && prb[1] > prb[2]);
            assert!((mar - (prb[0] - prb[1])).abs() < 1e-5);
            // Verify exact full-vocab Shannon entropy against FP64 CPU reference (not truncated Top-K!)
            let gmax = 6.0f64;
            let mut z = 0.0f64;
            let mut wsum = 0.0f64;
            for &v in &logits {
                let dx = v as f64 - gmax;
                let e = dx.exp();
                z += e;
                wsum += dx * e;
            }
            let exact_cpu_ent = (z.ln() - wsum / z) as f32;
            assert!(
                (ent - exact_cpu_ent).abs() < 2e-3,
                "GPU full-vocab entropy={ent} vs CPU FP64 exact={exact_cpu_ent}"
            );

            // Softmax-256 MoE router
            let mut rlog = vec![0.0f32; 256];
            for e in 0..8 {
                rlog[248 + e] = 2.0 + e as f32 * 0.5;
            }
            let mut d_rlog = DeviceBuf::alloc(256 * 4).unwrap();
            let mut d_eids = DeviceBuf::alloc(8 * 4).unwrap();
            let mut d_ew = DeviceBuf::alloc(8 * 4).unwrap();
            d_rlog
                .copy_from_host_async(f32_bytes(&rlog), &stream)
                .unwrap();
            check(unsafe {
                ffi::barbatos_moe_route_softmax(
                    d_rlog.as_ptr() as *const f32,
                    d_eids.as_mut_ptr() as *mut i32,
                    d_ew.as_mut_ptr() as *mut f32,
                    1,
                    256,
                    8,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut eids_b = vec![0u8; 8 * 4];
            let mut ew_b = vec![0u8; 8 * 4];
            d_eids.copy_to_host_async(&mut eids_b, &stream).unwrap();
            d_ew.copy_to_host_async(&mut ew_b, &stream).unwrap();
            stream.sync().unwrap();
            let eids = bytes_as_i32(&eids_b);
            let ew = bytes_f32(&ew_b);
            assert_eq!(eids[0], 255);
            assert_eq!(eids[7], 248);
            let wsum: f32 = ew.iter().sum();
            assert!(
                (wsum - 1.0).abs() < 1e-5,
                "softmax top-8 weights sum={wsum}"
            );
        }
    }

    #[test]
    fn cuda_q8_0_aos_and_bf16_tile64_mma_parity() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        // Test all 3 N_TILES paths (N_TILES=2 at rows=9, N_TILES=4 at rows=23, N_TILES=8 at rows=73 & out_dim=1088)
        for &(rows, out_dim, in_dim) in &[
            (9usize, 192usize, 256usize),
            (23, 320, 512),
            (73, 1088, 256),
        ] {
            let n_blocks = in_dim / 32;
            let row_bytes = n_blocks * 34;
            let mut w_q8 = vec![0u8; out_dim * row_bytes];
            let mut w_f32 = vec![0.0f32; out_dim * in_dim];
            let mut w_bf16 = vec![0u16; out_dim * in_dim];
            let mut s: u32 = 1337 + (rows as u32) * 31;
            let mut next_u = || -> f32 {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
            };
            // Build exact AoS Q8_0 (scale = 0.015625 = 2^-6 exact in f16!) + exact BF16 weights
            let scale_f16_bits: u16 = 0x2400; // 2^-6 = 0.015625 exactly in IEEE f16
            let scale_f32: f32 = 0.015625;
            for m in 0..out_dim {
                for b in 0..n_blocks {
                    let off = m * row_bytes + b * 34;
                    w_q8[off..off + 2].copy_from_slice(&scale_f16_bits.to_le_bytes());
                    for j in 0..32 {
                        let q = ((next_u() * 100.0).round() as i32).clamp(-127, 127) as i8;
                        w_q8[off + 2 + j] = q as u8;
                        let vf = (q as f32) * scale_f32;
                        let bf = (vf.to_bits() >> 16) as u16;
                        w_bf16[m * in_dim + b * 32 + j] = bf;
                        w_f32[m * in_dim + b * 32 + j] = f32::from_bits((bf as u32) << 16);
                    }
                }
            }
            let x_f32: Vec<f32> = (0..rows * in_dim).map(|_| next_u() * 0.5).collect();

            // 1. Verify Q8_0 AoS MMA vs single-row Q8_0 GEMV reference (exact bit/FP32 match!)
            let mut d_wq8 = DeviceBuf::alloc(w_q8.len()).unwrap();
            let mut d_x = DeviceBuf::alloc(x_f32.len() * 4).unwrap();
            let mut d_xq8 = DeviceBuf::alloc(rows * n_blocks * 48).unwrap();
            let mut d_out_mma = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
            let mut d_out_ref = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
            d_wq8.copy_from_host_async(&w_q8, &stream).unwrap();
            d_x.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(x_f32.as_ptr() as *const u8, x_f32.len() * 4) },
                &stream,
            )
            .unwrap();
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_x.as_ptr() as *const f32,
                    d_xq8.as_mut_ptr(),
                    rows as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_q8_0_gemm_preq_f32(
                    d_wq8.as_ptr(),
                    d_xq8.as_ptr(),
                    d_out_mma.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            // Compare against row-by-row `rows=1` reference path!
            for r in 0..rows {
                unsafe {
                    let xr = (d_xq8.as_ptr() as *const u8).add(r * n_blocks * 48)
                        as *const std::ffi::c_void;
                    let yr = (d_out_ref.as_mut_ptr() as *mut f32).add(r * out_dim);
                    check(ffi::barbatos_q8_0_gemm_preq_f32(
                        d_wq8.as_ptr(),
                        xr,
                        yr,
                        1,
                        out_dim as i32,
                        in_dim as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                }
            }
            let mut mma_b = vec![0u8; rows * out_dim * 4];
            let mut ref_b = vec![0u8; rows * out_dim * 4];
            d_out_mma.copy_to_host_async(&mut mma_b, &stream).unwrap();
            d_out_ref.copy_to_host_async(&mut ref_b, &stream).unwrap();
            stream.sync().unwrap();
            let y_mma = bytes_as_f32(&mma_b);
            let y_ref = bytes_as_f32(&ref_b);
            let mut max_q8_err = 0.0f32;
            for i in 0..y_mma.len() {
                max_q8_err = max_q8_err.max((y_mma[i] - y_ref[i]).abs());
            }
            assert!(
                max_q8_err < 1e-4,
                "Q8_0 AoS MMA mismatch (rows={rows}, out={out_dim}, in={in_dim}): max_err={max_q8_err}"
            );

            // 2. Verify BF16 tile64 MMA vs CPU reference (for rows >= 16)
            if rows >= 16 {
                let mut d_wbf = DeviceBuf::alloc(w_bf16.len() * 2).unwrap();
                d_wbf
                    .copy_from_host_async(
                        unsafe {
                            std::slice::from_raw_parts(
                                w_bf16.as_ptr() as *const u8,
                                w_bf16.len() * 2,
                            )
                        },
                        &stream,
                    )
                    .unwrap();
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        d_wbf.as_ptr() as *const u16,
                        d_x.as_ptr() as *const f32,
                        d_out_mma.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                d_out_mma.copy_to_host_async(&mut mma_b, &stream).unwrap();
                stream.sync().unwrap();
                let y_bf = bytes_as_f32(&mma_b);
                let mut max_bf_err = 0.0f32;
                for r in 0..rows {
                    for m in 0..out_dim {
                        let mut acc = 0.0f64;
                        for k in 0..in_dim {
                            // match bf16 activation truncation tolerance
                            let xbf = f32::from_bits(
                                (x_f32[r * in_dim + k].to_bits() + 0x7fff) & 0xffff0000,
                            );
                            acc += (w_f32[m * in_dim + k] as f64) * (xbf as f64);
                        }
                        max_bf_err = max_bf_err.max((y_bf[r * out_dim + m] - acc as f32).abs());
                    }
                }
                assert!(
                    max_bf_err < 1e-2,
                    "BF16 tile64 MMA mismatch (rows={rows}, out={out_dim}, in={in_dim}): max_err={max_bf_err}"
                );
            }
        }
    }

    #[test]
    fn cuda_qwen4_wy16_gdn_and_splitk_qsa_hardware_parity() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let mut seed: u64 = 0x51A7_BEEF_CAFE_1234;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };

        // 1. WY-16 TF32 Tensor Core GDN Prefill vs Exact Token-by-Token Reference (rows=77 -> 4 full + 13 tail!)
        let rows = 77usize;
        let nk = 16usize;
        let nv = 32usize;
        let d = 128usize;
        let conv_dim = (nk * 2 + nv) * d; // 8192

        let qkv: Vec<f32> = (0..rows * conv_dim).map(|_| next_f() * 0.5).collect();
        let alpha: Vec<f32> = (0..rows * nv).map(|_| next_f() * 0.5 - 1.0).collect();
        let beta: Vec<f32> = (0..rows * nv).map(|_| next_f() * 0.8).collect();
        let ssm_a: Vec<f32> = (0..nv).map(|_| -0.1 - 0.3 * (next_f().abs())).collect();
        let dt_bias: Vec<f32> = (0..nv).map(|_| next_f() * 0.2).collect();
        let init_state: Vec<f32> = (0..nv * d * d).map(|_| next_f() * 0.05).collect();

        let to_bytes =
            |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        let mut d_qkv = DeviceBuf::alloc(qkv.len() * 4).unwrap();
        let mut d_a = DeviceBuf::alloc(alpha.len() * 4).unwrap();
        let mut d_b = DeviceBuf::alloc(beta.len() * 4).unwrap();
        let mut d_sa = DeviceBuf::alloc(ssm_a.len() * 4).unwrap();
        let mut d_dt = DeviceBuf::alloc(dt_bias.len() * 4).unwrap();
        let mut d_st_wy = DeviceBuf::alloc(init_state.len() * 4).unwrap();
        let mut d_st_ref = DeviceBuf::alloc(init_state.len() * 4).unwrap();
        let mut d_out_wy = DeviceBuf::alloc(rows * nv * d * 4).unwrap();
        let mut d_out_ref = DeviceBuf::alloc(rows * nv * d * 4).unwrap();

        d_qkv.copy_from_host_async(to_bytes(&qkv), &stream).unwrap();
        d_a.copy_from_host_async(to_bytes(&alpha), &stream).unwrap();
        d_b.copy_from_host_async(to_bytes(&beta), &stream).unwrap();
        d_sa.copy_from_host_async(to_bytes(&ssm_a), &stream)
            .unwrap();
        d_dt.copy_from_host_async(to_bytes(&dt_bias), &stream)
            .unwrap();
        d_st_wy
            .copy_from_host_async(to_bytes(&init_state), &stream)
            .unwrap();
        d_st_ref
            .copy_from_host_async(to_bytes(&init_state), &stream)
            .unwrap();

        // Run WY-16 (rows=77 >= 32)
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_f32(
                d_qkv.as_ptr() as *const f32,
                d_a.as_ptr() as *const f32,
                d_b.as_ptr() as *const f32,
                d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                d_st_wy.as_mut_ptr() as *mut f32,
                d_out_wy.as_mut_ptr() as *mut f32,
                rows as i32,
                nk as i32,
                nv as i32,
                d as i32,
                stream.raw(),
            )
        })
        .unwrap();

        // Run exact serial token-by-token (rows=1 x 77)
        for r in 0..rows {
            unsafe {
                check(ffi::barbatos_qwen4_gdn_recurrence_f32(
                    (d_qkv.as_ptr() as *const f32).add(r * conv_dim),
                    (d_a.as_ptr() as *const f32).add(r * nv),
                    (d_b.as_ptr() as *const f32).add(r * nv),
                    d_sa.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    d_st_ref.as_mut_ptr() as *mut f32,
                    (d_out_ref.as_mut_ptr() as *mut f32).add(r * nv * d),
                    1,
                    nk as i32,
                    nv as i32,
                    d as i32,
                    stream.raw(),
                ))
                .unwrap();
            }
        }

        let mut out_wy_b = vec![0u8; rows * nv * d * 4];
        let mut out_ref_b = vec![0u8; rows * nv * d * 4];
        let mut st_wy_b = vec![0u8; init_state.len() * 4];
        let mut st_ref_b = vec![0u8; init_state.len() * 4];
        d_out_wy.copy_to_host_async(&mut out_wy_b, &stream).unwrap();
        d_out_ref
            .copy_to_host_async(&mut out_ref_b, &stream)
            .unwrap();
        d_st_wy.copy_to_host_async(&mut st_wy_b, &stream).unwrap();
        d_st_ref.copy_to_host_async(&mut st_ref_b, &stream).unwrap();
        stream.sync().unwrap();

        let o_wy = bytes_as_f32(&out_wy_b);
        let o_rf = bytes_as_f32(&out_ref_b);
        let s_wy = bytes_as_f32(&st_wy_b);
        let s_rf = bytes_as_f32(&st_ref_b);
        let max_o_err = o_wy
            .iter()
            .zip(o_rf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mut max_s_err = 0.0f32;
        let mut worst_i = 0usize;
        for (i, (&a, &b)) in s_wy.iter().zip(s_rf.iter()).enumerate() {
            let e = (a - b).abs();
            if e > max_s_err {
                max_s_err = e;
                worst_i = i;
            }
        }
        eprintln!(
            "WY-16 TF32 GDN Prefill (rows=77): max_out_err={max_o_err:.6}, max_state_err={max_s_err:.6} at idx={worst_i} (hv={}, k={}, v={}): wy={:.6} vs ref={:.6}",
            worst_i / 16384, (worst_i % 16384) / 128, worst_i % 128, s_wy[worst_i], s_rf[worst_i]
        );
        assert!(
            max_o_err < 2e-3,
            "WY-16 GDN output error too high: {max_o_err}"
        );
        assert!(
            max_s_err < 2e-3,
            "WY-16 GDN state error too high: {max_s_err}"
        );

        // 2. FlashDecoding Split-KV QSA (exact pos=713 AND sparse pos=2500!) vs reference GQA-8 kernel!
        let max_ctx = 2560usize;
        let q: Vec<f32> = (0..16 * 256).map(|_| next_f() * 0.5).collect();
        let gate: Vec<f32> = (0..16 * 256).map(|_| next_f() * 0.5).collect();
        let idx_q: Vec<f32> = (0..4 * 128).map(|_| next_f() * 0.5).collect();
        // Valid FP8 E4M3 bytes (avoid NaN 0x7f / 0xff)
        let k_fp8: Vec<u8> = (0..max_ctx * 2 * 256)
            .map(|_| (((next_f().abs() * 60.0) as u8) & 0x3f) | 0x20)
            .collect();
        let v_fp8: Vec<u8> = (0..max_ctx * 2 * 256)
            .map(|_| (((next_f().abs() * 60.0) as u8) & 0x3f) | 0x20)
            .collect();
        let idx_k_fp8: Vec<u8> = (0..(max_ctx / 4) * 128)
            .map(|_| (((next_f().abs() * 60.0) as u8) & 0x3f) | 0x20)
            .collect();

        let mut d_q = DeviceBuf::alloc(q.len() * 4).unwrap();
        let mut d_g = DeviceBuf::alloc(gate.len() * 4).unwrap();
        let mut d_iq = DeviceBuf::alloc(idx_q.len() * 4).unwrap();
        let mut d_kc = DeviceBuf::alloc(k_fp8.len()).unwrap();
        let mut d_vc = DeviceBuf::alloc(v_fp8.len()).unwrap();
        let mut d_ik = DeviceBuf::alloc(idx_k_fp8.len()).unwrap();
        let mut d_o_sk = DeviceBuf::alloc(16 * 256 * 4).unwrap();
        let mut d_o_rf = DeviceBuf::alloc(16 * 256 * 4).unwrap();
        let mut d_split = DeviceBuf::alloc(1536 * 1024).unwrap();

        d_q.copy_from_host_async(to_bytes(&q), &stream).unwrap();
        d_g.copy_from_host_async(to_bytes(&gate), &stream).unwrap();
        d_iq.copy_from_host_async(to_bytes(&idx_q), &stream)
            .unwrap();
        d_kc.copy_from_host_async(&k_fp8, &stream).unwrap();
        d_vc.copy_from_host_async(&v_fp8, &stream).unwrap();
        d_ik.copy_from_host_async(&idx_k_fp8, &stream).unwrap();

        for pos in [713i32, 2500i32] {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                    d_q.as_ptr() as *const f32,
                    d_g.as_ptr() as *const f32,
                    d_kc.as_ptr() as *const u8,
                    d_vc.as_ptr() as *const u8,
                    d_iq.as_ptr() as *const f32,
                    d_ik.as_ptr() as *const u8,
                    d_o_sk.as_mut_ptr() as *mut f32,
                    d_split.as_mut_ptr(),
                    1,
                    pos,
                    16,
                    2,
                    256,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_f32(
                    d_q.as_ptr() as *const f32,
                    d_g.as_ptr() as *const f32,
                    d_kc.as_ptr() as *const u8,
                    d_vc.as_ptr() as *const u8,
                    d_iq.as_ptr() as *const f32,
                    d_ik.as_ptr() as *const u8,
                    d_o_rf.as_mut_ptr() as *mut f32,
                    1,
                    pos,
                    16,
                    2,
                    256,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
            let mut sk_b = vec![0u8; 16 * 256 * 4];
            let mut rf_b = vec![0u8; 16 * 256 * 4];
            d_o_sk.copy_to_host_async(&mut sk_b, &stream).unwrap();
            d_o_rf.copy_to_host_async(&mut rf_b, &stream).unwrap();
            stream.sync().unwrap();
            let osk = bytes_as_f32(&sk_b);
            let orf = bytes_as_f32(&rf_b);
            let max_e = osk
                .iter()
                .zip(orf.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("FlashDecoding Split-KV QSA (pos={pos}): max_err={max_e:.6}");
            let tol = if pos < 2048 { 1e-4 } else { 5e-3 };
            assert!(
                max_e < tol,
                "Split-KV QSA mismatch at pos={pos}: max_err={max_e}"
            );
        }

        // 3. FP16 Tensor Core QSA Prefill FlashAttention (rows=37, pos_start=13) vs exact rows=1 reference!
        let pf_rows = 37usize;
        let pf_pos0 = 13i32;
        let pf_q: Vec<f32> = (0..pf_rows * 16 * 256).map(|_| next_f() * 0.5).collect();
        let pf_g: Vec<f32> = (0..pf_rows * 16 * 256).map(|_| next_f() * 0.5).collect();
        let mut d_pf_q = DeviceBuf::alloc(pf_q.len() * 4).unwrap();
        let mut d_pf_g = DeviceBuf::alloc(pf_g.len() * 4).unwrap();
        let mut d_pf_mma = DeviceBuf::alloc(pf_q.len() * 4).unwrap();
        let mut d_pf_ref = DeviceBuf::alloc(pf_q.len() * 4).unwrap();
        d_pf_q
            .copy_from_host_async(to_bytes(&pf_q), &stream)
            .unwrap();
        d_pf_g
            .copy_from_host_async(to_bytes(&pf_g), &stream)
            .unwrap();

        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_f32(
                d_pf_q.as_ptr() as *const f32,
                d_pf_g.as_ptr() as *const f32,
                d_kc.as_ptr() as *const u8,
                d_vc.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_ik.as_ptr() as *const u8,
                d_pf_mma.as_mut_ptr() as *mut f32,
                pf_rows as i32,
                pf_pos0,
                16,
                2,
                256,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
        for r in 0..pf_rows {
            unsafe {
                check(ffi::barbatos_qwen4_qsa_attn_gate_f32(
                    (d_pf_q.as_ptr() as *const f32).add(r * 16 * 256),
                    (d_pf_g.as_ptr() as *const f32).add(r * 16 * 256),
                    d_kc.as_ptr() as *const u8,
                    d_vc.as_ptr() as *const u8,
                    d_iq.as_ptr() as *const f32,
                    d_ik.as_ptr() as *const u8,
                    (d_pf_ref.as_mut_ptr() as *mut f32).add(r * 16 * 256),
                    1,
                    pf_pos0 + r as i32,
                    16,
                    2,
                    256,
                    2048,
                    stream.raw(),
                ))
                .unwrap();
            }
        }
        let mut mma_b = vec![0u8; pf_q.len() * 4];
        let mut ref_b = vec![0u8; pf_q.len() * 4];
        d_pf_mma.copy_to_host_async(&mut mma_b, &stream).unwrap();
        d_pf_ref.copy_to_host_async(&mut ref_b, &stream).unwrap();
        stream.sync().unwrap();
        let o_mma = bytes_as_f32(&mma_b);
        let o_ref = bytes_as_f32(&ref_b);
        let max_pf_err = o_mma
            .iter()
            .zip(o_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("FP16 MMA QSA Prefill (rows={pf_rows}, pos0={pf_pos0}): max_err={max_pf_err:.6}");
        assert!(
            max_pf_err < 5e-3,
            "FP16 MMA QSA prefill mismatch: {max_pf_err}"
        );
    }

    #[test]
    fn cuda_qwen4_spec_rollback_and_multi_hc_hardware_parity() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        let _gpu = init_device(0).expect("CUDA device 0 required");
        let stream = CudaStream::new().expect("stream");
        let mut rng = 0x51a7_c0de_1234_9876u64;
        let mut next_f = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            (bits - 0.5) * 2.0
        };
        let to_bytes = |v: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
        };

        // 1. GDN conv1d + recurrence per-step snapshot parity (rows=8 vs 8x serial rows=1)
        let rows = 8usize;
        let kh = 16usize;
        let vh = 32usize;
        let d = 128usize;
        let conv_dim = (kh * 2 + vh) * d;
        let ssm_elems = vh * d * d;
        let conv_elems = conv_dim * 3;

        let qkv_in: Vec<f32> = (0..rows * conv_dim).map(|_| next_f() * 0.4).collect();
        let conv_w: Vec<f32> = (0..conv_dim * 4).map(|_| next_f() * 0.3).collect();
        let conv_init: Vec<f32> = (0..conv_elems).map(|_| next_f() * 0.2).collect();
        let alpha: Vec<f32> = (0..rows * vh).map(|_| next_f() * 0.5).collect();
        let beta: Vec<f32> = (0..rows * vh).map(|_| next_f() * 0.5).collect();
        let ssm_a: Vec<f32> = (0..vh).map(|_| -0.15 - next_f().abs() * 0.25).collect();
        let dt_b: Vec<f32> = (0..vh).map(|_| next_f() * 0.3).collect();
        let ssm_init: Vec<f32> = (0..ssm_elems).map(|_| next_f() * 0.1).collect();

        let mut d_qkv = DeviceBuf::alloc(qkv_in.len() * 4).unwrap();
        let mut d_cw = DeviceBuf::alloc(conv_w.len() * 4).unwrap();
        let mut d_cs_snap = DeviceBuf::alloc(conv_elems * 4).unwrap();
        let mut d_cs_snaps = DeviceBuf::alloc((rows - 1) * conv_elems * 4).unwrap();
        let mut d_qkv_out = DeviceBuf::alloc(qkv_in.len() * 4).unwrap();
        let mut d_a = DeviceBuf::alloc(alpha.len() * 4).unwrap();
        let mut d_b = DeviceBuf::alloc(beta.len() * 4).unwrap();
        let mut d_sa = DeviceBuf::alloc(ssm_a.len() * 4).unwrap();
        let mut d_dt = DeviceBuf::alloc(dt_b.len() * 4).unwrap();
        let mut d_ssm_snap = DeviceBuf::alloc(ssm_elems * 4).unwrap();
        let mut d_ssm_snaps = DeviceBuf::alloc((rows - 1) * ssm_elems * 4).unwrap();
        let mut d_out_snap = DeviceBuf::alloc(rows * vh * d * 4).unwrap();

        d_qkv
            .copy_from_host_async(to_bytes(&qkv_in), &stream)
            .unwrap();
        d_cw.copy_from_host_async(to_bytes(&conv_w), &stream)
            .unwrap();
        d_cs_snap
            .copy_from_host_async(to_bytes(&conv_init), &stream)
            .unwrap();
        d_a.copy_from_host_async(to_bytes(&alpha), &stream).unwrap();
        d_b.copy_from_host_async(to_bytes(&beta), &stream).unwrap();
        d_sa.copy_from_host_async(to_bytes(&ssm_a), &stream)
            .unwrap();
        d_dt.copy_from_host_async(to_bytes(&dt_b), &stream).unwrap();
        d_ssm_snap
            .copy_from_host_async(to_bytes(&ssm_init), &stream)
            .unwrap();

        check(unsafe {
            ffi::barbatos_qwen4_gdn_conv1d_silu_snap_f32(
                d_qkv.as_ptr() as *const f32,
                d_cw.as_ptr() as *const f32,
                d_cs_snap.as_mut_ptr() as *mut f32,
                d_cs_snaps.as_mut_ptr() as *mut f32,
                d_qkv_out.as_mut_ptr() as *mut f32,
                rows as i32,
                conv_dim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_snap_f32(
                d_qkv_out.as_ptr() as *const f32,
                d_a.as_ptr() as *const f32,
                d_b.as_ptr() as *const f32,
                d_sa.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                d_ssm_snap.as_mut_ptr() as *mut f32,
                d_ssm_snaps.as_mut_ptr() as *mut f32,
                d_out_snap.as_mut_ptr() as *mut f32,
                rows as i32,
                kh as i32,
                vh as i32,
                d as i32,
                stream.raw(),
            )
        })
        .unwrap();

        let mut d_cs_ref = DeviceBuf::alloc(conv_elems * 4).unwrap();
        let mut d_ssm_ref = DeviceBuf::alloc(ssm_elems * 4).unwrap();
        let mut d_qkv_1 = DeviceBuf::alloc(conv_dim * 4).unwrap();
        let mut d_out_1 = DeviceBuf::alloc(vh * d * 4).unwrap();
        d_cs_ref
            .copy_from_host_async(to_bytes(&conv_init), &stream)
            .unwrap();
        d_ssm_ref
            .copy_from_host_async(to_bytes(&ssm_init), &stream)
            .unwrap();

        let mut max_conv_err = 0.0f32;
        let mut max_ssm_err = 0.0f32;
        for r in 0..rows {
            unsafe {
                check(ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                    (d_qkv.as_ptr() as *const f32).add(r * conv_dim),
                    d_cw.as_ptr() as *const f32,
                    d_cs_ref.as_mut_ptr() as *mut f32,
                    d_qkv_1.as_mut_ptr() as *mut f32,
                    1,
                    conv_dim as i32,
                    stream.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_qwen4_gdn_recurrence_f32(
                    d_qkv_1.as_ptr() as *const f32,
                    (d_a.as_ptr() as *const f32).add(r * vh),
                    (d_b.as_ptr() as *const f32).add(r * vh),
                    d_sa.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    d_ssm_ref.as_mut_ptr() as *mut f32,
                    d_out_1.as_mut_ptr() as *mut f32,
                    1,
                    kh as i32,
                    vh as i32,
                    d as i32,
                    stream.raw(),
                ))
                .unwrap();
            }
            let mut cs_ref = vec![0.0f32; conv_elems];
            let mut cs_got = vec![0.0f32; conv_elems];
            let mut ss_ref = vec![0.0f32; ssm_elems];
            let mut ss_got = vec![0.0f32; ssm_elems];
            unsafe {
                d_cs_ref
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            cs_ref.as_mut_ptr() as *mut u8,
                            conv_elems * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
                d_ssm_ref
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            ss_ref.as_mut_ptr() as *mut u8,
                            ssm_elems * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
                if r + 1 < rows {
                    check(ffi::barbatos_cuda_memcpy_d2h_async(
                        cs_got.as_mut_ptr() as *mut std::ffi::c_void,
                        (d_cs_snaps.as_ptr() as *const f32).add(r * conv_elems)
                            as *const std::ffi::c_void,
                        conv_elems * 4,
                        stream.raw(),
                    ))
                    .unwrap();
                    check(ffi::barbatos_cuda_memcpy_d2h_async(
                        ss_got.as_mut_ptr() as *mut std::ffi::c_void,
                        (d_ssm_snaps.as_ptr() as *const f32).add(r * ssm_elems)
                            as *const std::ffi::c_void,
                        ssm_elems * 4,
                        stream.raw(),
                    ))
                    .unwrap();
                } else {
                    d_cs_snap
                        .copy_to_host_async(
                            std::slice::from_raw_parts_mut(
                                cs_got.as_mut_ptr() as *mut u8,
                                conv_elems * 4,
                            ),
                            &stream,
                        )
                        .unwrap();
                    d_ssm_snap
                        .copy_to_host_async(
                            std::slice::from_raw_parts_mut(
                                ss_got.as_mut_ptr() as *mut u8,
                                ssm_elems * 4,
                            ),
                            &stream,
                        )
                        .unwrap();
                }
            }
            stream.sync().unwrap();
            for (a, b) in cs_ref.iter().zip(cs_got.iter()) {
                max_conv_err = max_conv_err.max((a - b).abs());
            }
            for (a, b) in ss_ref.iter().zip(ss_got.iter()) {
                max_ssm_err = max_ssm_err.max((a - b).abs());
            }
        }
        eprintln!("GDN Snap Rollback Parity (rows={rows}): max_conv_err={max_conv_err:.7}, max_ssm_err={max_ssm_err:.7}");
        assert!(
            max_conv_err < 1e-6,
            "GDN conv snap mismatch: {max_conv_err}"
        );
        assert!(max_ssm_err < 1e-5, "GDN ssm snap mismatch: {max_ssm_err}");

        // 2. Multi-row Split-KV QSA (rows=8) vs scalar QSA reference
        let max_ctx = 512usize;
        let q_m: Vec<f32> = (0..rows * 16 * 256).map(|_| next_f() * 0.5).collect();
        let g_m: Vec<f32> = (0..rows * 16 * 256).map(|_| next_f() * 0.5).collect();
        let k_c: Vec<u8> = (0..max_ctx * 2 * 256)
            .map(|i| ((i * 17 + 5) & 0x3f) as u8)
            .collect();
        let v_c: Vec<u8> = (0..max_ctx * 2 * 256)
            .map(|i| ((i * 31 + 11) & 0x3f) as u8)
            .collect();
        let iq_m: Vec<f32> = (0..rows * 4 * 128).map(|_| next_f() * 0.5).collect();
        let ik_c: Vec<u8> = vec![0x38u8; (max_ctx / 4) * 128];
        let mut d_qm = DeviceBuf::alloc(q_m.len() * 4).unwrap();
        let mut d_gm = DeviceBuf::alloc(g_m.len() * 4).unwrap();
        let mut d_kc = DeviceBuf::alloc(k_c.len()).unwrap();
        let mut d_vc = DeviceBuf::alloc(v_c.len()).unwrap();
        let mut d_iq = DeviceBuf::alloc(iq_m.len() * 4).unwrap();
        let mut d_ik = DeviceBuf::alloc(ik_c.len()).unwrap();
        let mut d_o_sk = DeviceBuf::alloc(q_m.len() * 4).unwrap();
        let mut d_o_rf = DeviceBuf::alloc(q_m.len() * 4).unwrap();
        let mut d_split = DeviceBuf::alloc(rows * 1536 * 1024).unwrap();
        d_qm.copy_from_host_async(to_bytes(&q_m), &stream).unwrap();
        d_gm.copy_from_host_async(to_bytes(&g_m), &stream).unwrap();
        d_kc.copy_from_host_async(&k_c, &stream).unwrap();
        d_vc.copy_from_host_async(&v_c, &stream).unwrap();
        d_iq.copy_from_host_async(to_bytes(&iq_m), &stream).unwrap();
        d_ik.copy_from_host_async(&ik_c, &stream).unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                d_qm.as_ptr() as *const f32,
                d_gm.as_ptr() as *const f32,
                d_kc.as_ptr() as *const u8,
                d_vc.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_ik.as_ptr() as *const u8,
                d_o_sk.as_mut_ptr() as *mut f32,
                d_split.as_mut_ptr(),
                rows as i32,
                200,
                16,
                2,
                256,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_f32(
                d_qm.as_ptr() as *const f32,
                d_gm.as_ptr() as *const f32,
                d_kc.as_ptr() as *const u8,
                d_vc.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_ik.as_ptr() as *const u8,
                d_o_rf.as_mut_ptr() as *mut f32,
                rows as i32,
                200,
                16,
                2,
                256,
                2048,
                stream.raw(),
            )
        })
        .unwrap();
        let mut osk = vec![0.0f32; q_m.len()];
        let mut orf = vec![0.0f32; q_m.len()];
        unsafe {
            d_o_sk
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(osk.as_mut_ptr() as *mut u8, q_m.len() * 4),
                    &stream,
                )
                .unwrap();
            d_o_rf
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(orf.as_mut_ptr() as *mut u8, q_m.len() * 4),
                    &stream,
                )
                .unwrap();
        }
        stream.sync().unwrap();
        let max_qsa_e = osk
            .iter()
            .zip(orf.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("Multi-Row Split-KV QSA (rows={rows}, pos=200): max_err={max_qsa_e:.7}");
        assert!(
            max_qsa_e < 1e-4,
            "Multi-row Split-KV QSA mismatch: {max_qsa_e}"
        );

        // 3. Multi-row argmax parity
        let vocab = 10000usize;
        let logits_h: Vec<f32> = (0..rows * vocab).map(|_| next_f() * 10.0).collect();
        let mut d_log = DeviceBuf::alloc(logits_h.len() * 4).unwrap();
        let mut d_arg = DeviceBuf::alloc(rows * 4).unwrap();
        d_log
            .copy_from_host_async(to_bytes(&logits_h), &stream)
            .unwrap();
        check(unsafe {
            ffi::barbatos_argmax_rows_f32(
                d_log.as_ptr() as *const f32,
                d_arg.as_mut_ptr() as *mut i32,
                rows as i32,
                vocab as i32,
                stream.raw(),
            )
        })
        .unwrap();
        let mut got_ids = vec![0i32; rows];
        unsafe {
            d_arg
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(got_ids.as_mut_ptr() as *mut u8, rows * 4),
                    &stream,
                )
                .unwrap();
        }
        stream.sync().unwrap();
        for r in 0..rows {
            let row = &logits_h[r * vocab..(r + 1) * vocab];
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (j, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = j;
                }
            }
            assert_eq!(got_ids[r] as usize, best_i, "argmax mismatch at row {r}");
        }
    }

    #[test]
    fn cuda_qwen4_sparse_prefill_mma_hardware_parity() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        let _ = init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let mut seed = 0x5150_9a5a_1234_5678u64;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (u32::MAX >> 1) as f32) * 2.0 - 1.0
        };
        let to_bytes = |s: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
        };

        let rows = 37usize; // tests both full 16-row tiles and partial 5-row tail!
        let pos_start = 4096usize;
        let max_ctx = 4352usize;
        let budget = 2048i32;
        let q: Vec<f32> = (0..rows * 16 * 256).map(|_| next_f() * 0.4).collect();
        let gate: Vec<f32> = (0..rows * 16 * 256).map(|_| next_f() * 0.5).collect();
        let idx_q: Vec<f32> = (0..rows * 4 * 128).map(|_| next_f() * 0.6).collect();
        let k_fp8: Vec<u8> = (0..max_ctx * 2 * 256)
            .map(|_| (((next_f().abs() * 60.0) as u8) & 0x3f) | 0x20)
            .collect();
        let v_fp8: Vec<u8> = (0..max_ctx * 2 * 256)
            .map(|_| (((next_f().abs() * 60.0) as u8) & 0x3f) | 0x20)
            .collect();
        let idx_k_fp8: Vec<u8> = (0..(max_ctx / 4) * 128)
            .map(|_| (((next_f().abs() * 60.0) as u8) & 0x3f) | 0x20)
            .collect();

        let mut d_q = DeviceBuf::alloc(q.len() * 4).unwrap();
        let mut d_g = DeviceBuf::alloc(gate.len() * 4).unwrap();
        let mut d_iq = DeviceBuf::alloc(idx_q.len() * 4).unwrap();
        let mut d_kc = DeviceBuf::alloc(k_fp8.len()).unwrap();
        let mut d_vc = DeviceBuf::alloc(v_fp8.len()).unwrap();
        let mut d_ik = DeviceBuf::alloc(idx_k_fp8.len()).unwrap();
        let mut d_o_mma = DeviceBuf::alloc(q.len() * 4).unwrap();
        let mut d_o_ref = DeviceBuf::alloc(q.len() * 4).unwrap();
        let mut d_split = DeviceBuf::alloc(12 * 1024 * 1024).unwrap();

        d_q.copy_from_host_async(to_bytes(&q), &stream).unwrap();
        d_g.copy_from_host_async(to_bytes(&gate), &stream).unwrap();
        d_iq.copy_from_host_async(to_bytes(&idx_q), &stream)
            .unwrap();
        d_kc.copy_from_host_async(&k_fp8, &stream).unwrap();
        d_vc.copy_from_host_async(&v_fp8, &stream).unwrap();
        d_ik.copy_from_host_async(&idx_k_fp8, &stream).unwrap();

        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                d_q.as_ptr() as *const f32,
                d_g.as_ptr() as *const f32,
                d_kc.as_ptr() as *const u8,
                d_vc.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_ik.as_ptr() as *const u8,
                d_o_mma.as_mut_ptr() as *mut f32,
                d_split.as_mut_ptr(),
                rows as i32,
                pos_start as i32,
                16,
                2,
                256,
                budget,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_f32(
                d_q.as_ptr() as *const f32,
                d_g.as_ptr() as *const f32,
                d_kc.as_ptr() as *const u8,
                d_vc.as_ptr() as *const u8,
                d_iq.as_ptr() as *const f32,
                d_ik.as_ptr() as *const u8,
                d_o_ref.as_mut_ptr() as *mut f32,
                rows as i32,
                pos_start as i32,
                16,
                2,
                256,
                budget,
                stream.raw(),
            )
        })
        .unwrap();

        let mut omma = vec![0.0f32; q.len()];
        let mut oref = vec![0.0f32; q.len()];
        unsafe {
            d_o_mma
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(omma.as_mut_ptr() as *mut u8, q.len() * 4),
                    &stream,
                )
                .unwrap();
            d_o_ref
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(oref.as_mut_ptr() as *mut u8, q.len() * 4),
                    &stream,
                )
                .unwrap();
        }
        stream.sync().unwrap();
        let max_err = omma
            .iter()
            .zip(oref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mean_err = omma
            .iter()
            .zip(oref.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (omma.len() as f32);
        eprintln!("Sparse Prefill MMA QSA (rows={rows}, pos={pos_start}): max_err={max_err:.6}, mean_err={mean_err:.7}");
        // Note: exact 15-bit FP16 radix top-K selection is strictly MORE accurate than the
        // legacy 64-bin scalar tie-breaker; on uniform-positive random keys, cut_bin tie-breaks account for ~1.5e-2 max diff.
        assert!(
            max_err < 2.0e-2 && mean_err < 1e-3,
            "Sparse Prefill MMA QSA mismatch: max={max_err} mean={mean_err}"
        );
    }

    #[test]
    #[ignore = "heavy GPU microbenchmark (>1.8 GiB VRAM)"]
    fn cuda_qwen4_sparse_prefill_41k_bench() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        let _ = init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let budget = 2048i32;

        // Microbenchmark at 41K context (rows=512, pos_start=40960): MMA Indexer + 8KB Attn vs Legacy GQA8
        let bm_rows = 512usize;
        let bm_pos = 40960usize;
        let bm_ctx = 41472usize;
        let mut d_bq = DeviceBuf::alloc(bm_rows * 16 * 256 * 4).unwrap();
        let mut d_bg = DeviceBuf::alloc(bm_rows * 16 * 256 * 4).unwrap();
        let mut d_biq = DeviceBuf::alloc(bm_rows * 4 * 128 * 4).unwrap();
        let mut d_bkc = DeviceBuf::alloc(bm_ctx * 2 * 256).unwrap();
        let mut d_bvc = DeviceBuf::alloc(bm_ctx * 2 * 256).unwrap();
        let mut d_bik = DeviceBuf::alloc((bm_ctx / 4) * 128).unwrap();
        let mut d_bo = DeviceBuf::alloc(bm_rows * 16 * 256 * 4).unwrap();
        let mut d_bsplit = DeviceBuf::alloc(12 * 1024 * 1024).unwrap();
        d_bq.zero_async(&stream).unwrap();
        d_bg.zero_async(&stream).unwrap();
        d_biq.zero_async(&stream).unwrap();
        d_bkc.zero_async(&stream).unwrap();
        d_bvc.zero_async(&stream).unwrap();
        d_bik.zero_async(&stream).unwrap();
        d_bo.zero_async(&stream).unwrap();
        d_bsplit.zero_async(&stream).unwrap();
        stream.sync().unwrap();
        // Warmup
        for _ in 0..2 {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                    d_bq.as_ptr() as *const f32,
                    d_bg.as_ptr() as *const f32,
                    d_bkc.as_ptr() as *const u8,
                    d_bvc.as_ptr() as *const u8,
                    d_biq.as_ptr() as *const f32,
                    d_bik.as_ptr() as *const u8,
                    d_bo.as_mut_ptr() as *mut f32,
                    d_bsplit.as_mut_ptr(),
                    bm_rows as i32,
                    bm_pos as i32,
                    16,
                    2,
                    256,
                    budget,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_f32(
                    d_bq.as_ptr() as *const f32,
                    d_bg.as_ptr() as *const f32,
                    d_bkc.as_ptr() as *const u8,
                    d_bvc.as_ptr() as *const u8,
                    d_biq.as_ptr() as *const f32,
                    d_bik.as_ptr() as *const u8,
                    d_bo.as_mut_ptr() as *mut f32,
                    bm_rows as i32,
                    bm_pos as i32,
                    16,
                    2,
                    256,
                    budget,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let iters = 5usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                    d_bq.as_ptr() as *const f32,
                    d_bg.as_ptr() as *const f32,
                    d_bkc.as_ptr() as *const u8,
                    d_bvc.as_ptr() as *const u8,
                    d_biq.as_ptr() as *const f32,
                    d_bik.as_ptr() as *const u8,
                    d_bo.as_mut_ptr() as *mut f32,
                    d_bsplit.as_mut_ptr(),
                    bm_rows as i32,
                    bm_pos as i32,
                    16,
                    2,
                    256,
                    budget,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let ms_mma = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_f32(
                    d_bq.as_ptr() as *const f32,
                    d_bg.as_ptr() as *const f32,
                    d_bkc.as_ptr() as *const u8,
                    d_bvc.as_ptr() as *const u8,
                    d_biq.as_ptr() as *const f32,
                    d_bik.as_ptr() as *const u8,
                    d_bo.as_mut_ptr() as *mut f32,
                    bm_rows as i32,
                    bm_pos as i32,
                    16,
                    2,
                    256,
                    budget,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let ms_ref = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        eprintln!("41K QSA Prefill (rows={bm_rows}, pos={bm_pos}): MMA+8KB={ms_mma:.2}ms vs Legacy={ms_ref:.2}ms (speedup={:.2}x)", ms_ref / ms_mma);
    }

    #[test]
    fn cuda_dense_gemv_rows4to8_bench_and_parity() {
        if device_count().unwrap_or(0) == 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        let mut rng: u64 = 0x55aa_1234_9876_fedc;
        let mut next_f = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (u - 0.5) * 1.5
        };
        let f32_to_f16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let mant = (bits >> 13) & 0x3ff;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7c00
            } else {
                sign | ((exp as u16) << 10) | (mant as u16)
            }
        };
        let f32_to_bf16 = |v: f32| -> u16 {
            ((v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1))) >> 16) as u16
        };
        let make_q8_soa =
            |rows_w: usize, in_dim: usize, rng_fn: &mut dyn FnMut() -> f32| -> Vec<u8> {
                let n_blocks = in_dim / 32;
                let qs_bytes = rows_w * in_dim;
                let ds_bytes = rows_w * n_blocks * 2;
                let mut buf = vec![0u8; qs_bytes + ds_bytes];
                for o in 0..rows_w {
                    for b in 0..n_blocks {
                        let mut blk = [0.0f32; 32];
                        let mut amax = 0.0f32;
                        for k in 0..32 {
                            blk[k] = rng_fn();
                            amax = amax.max(blk[k].abs());
                        }
                        let d = amax / 127.0;
                        let inv = if d > 0.0 { 127.0 / amax } else { 0.0 };
                        for k in 0..32 {
                            let q = (blk[k] * inv).round().clamp(-127.0, 127.0) as i8;
                            buf[o * in_dim + b * 32 + k] = q as u8;
                        }
                        let d16 = f32_to_f16(d).to_le_bytes();
                        let off = qs_bytes + (o * n_blocks + b) * 2;
                        buf[off] = d16[0];
                        buf[off + 1] = d16[1];
                    }
                }
                buf
            };

        // 1. Hardware parity check for rows=4, 5, 7, 8 on q8_0_soa_gemm_preq & swiglu & bf16_gemm(out_dim=1,4)
        for &rows in &[4usize, 5, 7, 8] {
            let out_dim = 256usize;
            let in_dim = 512usize;
            let w_soa = make_q8_soa(out_dim, in_dim, &mut next_f);
            let w2_soa = make_q8_soa(out_dim, in_dim, &mut next_f);
            let x_h: Vec<f32> = (0..rows * in_dim).map(|_| next_f()).collect();
            let mut d_w = DeviceBuf::alloc(w_soa.len()).unwrap();
            let mut d_w2 = DeviceBuf::alloc(w2_soa.len()).unwrap();
            let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
            let mut d_xq = DeviceBuf::alloc(rows * (in_dim / 32) * 48).unwrap();
            let mut d_o = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
            let mut d_ref = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
            d_w.copy_from_host_async(&w_soa, &stream).unwrap();
            d_w2.copy_from_host_async(&w2_soa, &stream).unwrap();
            d_x.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) },
                &stream,
            )
            .unwrap();
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_x.as_ptr() as *const f32,
                    d_xq.as_mut_ptr(),
                    rows as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();

            // GEMM multi vs 1-row reference
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_w.as_ptr(),
                    d_xq.as_ptr(),
                    d_o.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_w.as_ptr(),
                        (d_xq.as_ptr() as *const u8).add(r * (in_dim / 32) * 48) as *const c_void,
                        (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim),
                        1,
                        out_dim as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            let mut ho = vec![0.0f32; rows * out_dim];
            let mut hr = vec![0.0f32; rows * out_dim];
            unsafe {
                d_o.copy_to_host_async(
                    std::slice::from_raw_parts_mut(ho.as_mut_ptr() as *mut u8, ho.len() * 4),
                    &stream,
                )
                .unwrap();
                d_ref
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(hr.as_mut_ptr() as *mut u8, hr.len() * 4),
                        &stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            let err = ho
                .iter()
                .zip(hr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-4, "q8_0_soa_gemm_preq rows={rows} max_err={err}");

            // SwiGLU multi vs 1-row reference
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    d_w.as_ptr(),
                    d_w2.as_ptr(),
                    d_xq.as_ptr(),
                    d_o.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                        d_w.as_ptr(),
                        d_w2.as_ptr(),
                        (d_xq.as_ptr() as *const u8).add(r * (in_dim / 32) * 48) as *const c_void,
                        (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim),
                        1,
                        out_dim as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            unsafe {
                d_o.copy_to_host_async(
                    std::slice::from_raw_parts_mut(ho.as_mut_ptr() as *mut u8, ho.len() * 4),
                    &stream,
                )
                .unwrap();
                d_ref
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(hr.as_mut_ptr() as *mut u8, hr.len() * 4),
                        &stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            let err_s = ho
                .iter()
                .zip(hr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err_s < 1e-3,
                "q8_0_soa_swiglu_preq rows={rows} max_err={err_s}"
            );

            // BF16 small out_dim=1, 4 parity
            for &od in &[1usize, 4] {
                let wb: Vec<u16> = (0..od * in_dim).map(|_| f32_to_bf16(next_f())).collect();
                let mut d_wb = DeviceBuf::alloc(wb.len() * 2).unwrap();
                let mut d_ob = DeviceBuf::alloc(rows * od * 4).unwrap();
                let mut d_rb = DeviceBuf::alloc(rows * od * 4).unwrap();
                d_wb.copy_from_host_async(
                    unsafe { std::slice::from_raw_parts(wb.as_ptr() as *const u8, wb.len() * 2) },
                    &stream,
                )
                .unwrap();
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        d_wb.as_ptr() as *const u16,
                        d_x.as_ptr() as *const f32,
                        d_ob.as_mut_ptr() as *mut f32,
                        rows as i32,
                        od as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                for r in 0..rows {
                    check(unsafe {
                        ffi::barbatos_bf16_gemm_f32(
                            d_wb.as_ptr() as *const u16,
                            (d_x.as_ptr() as *const f32).add(r * in_dim),
                            (d_rb.as_mut_ptr() as *mut f32).add(r * od),
                            1,
                            od as i32,
                            in_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                let mut hob = vec![0.0f32; rows * od];
                let mut hrb = vec![0.0f32; rows * od];
                unsafe {
                    d_ob.copy_to_host_async(
                        std::slice::from_raw_parts_mut(hob.as_mut_ptr() as *mut u8, hob.len() * 4),
                        &stream,
                    )
                    .unwrap();
                    d_rb.copy_to_host_async(
                        std::slice::from_raw_parts_mut(hrb.as_mut_ptr() as *mut u8, hrb.len() * 4),
                        &stream,
                    )
                    .unwrap();
                }
                stream.sync().unwrap();
                let eb = hob
                    .iter()
                    .zip(hrb.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(eb < 1e-4, "bf16_gemm rows={rows} od={od} max_err={eb}");
            }
            // BF16 rows=4..8 MMA parity (od=256 -> splitk, od=4096 -> nosmem)
            for &od in &[256usize, 4096] {
                let wb: Vec<u16> = (0..od * in_dim).map(|_| f32_to_bf16(next_f())).collect();
                let mut d_wb = DeviceBuf::alloc(wb.len() * 2).unwrap();
                let mut d_ob = DeviceBuf::alloc(rows * od * 4).unwrap();
                let mut d_rb = DeviceBuf::alloc(rows * od * 4).unwrap();
                d_wb.copy_from_host_async(
                    unsafe { std::slice::from_raw_parts(wb.as_ptr() as *const u8, wb.len() * 2) },
                    &stream,
                )
                .unwrap();
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        d_wb.as_ptr() as *const u16,
                        d_x.as_ptr() as *const f32,
                        d_ob.as_mut_ptr() as *mut f32,
                        rows as i32,
                        od as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                for r in 0..rows {
                    check(unsafe {
                        ffi::barbatos_bf16_gemm_f32(
                            d_wb.as_ptr() as *const u16,
                            (d_x.as_ptr() as *const f32).add(r * in_dim),
                            (d_rb.as_mut_ptr() as *mut f32).add(r * od),
                            1,
                            od as i32,
                            in_dim as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                let mut hob = vec![0.0f32; rows * od];
                let mut hrb = vec![0.0f32; rows * od];
                unsafe {
                    d_ob.copy_to_host_async(
                        std::slice::from_raw_parts_mut(hob.as_mut_ptr() as *mut u8, hob.len() * 4),
                        &stream,
                    )
                    .unwrap();
                    d_rb.copy_to_host_async(
                        std::slice::from_raw_parts_mut(hrb.as_mut_ptr() as *mut u8, hrb.len() * 4),
                        &stream,
                    )
                    .unwrap();
                }
                stream.sync().unwrap();
                let max_abs = hrb.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let eb = hob
                    .iter()
                    .zip(hrb.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    eb < 2e-2 * max_abs.max(1.0),
                    "bf16_gemm MMA rows={rows} od={od} max_err={eb} abs={max_abs}"
                );
            }
        }

        // 1b. Prefill tile32 MMA parity (rows=73, out_dim=256, in_dim=512)
        {
            let rows = 73usize;
            let out_dim = 256usize;
            let in_dim = 512usize;
            let w_soa = make_q8_soa(out_dim, in_dim, &mut next_f);
            let w2_soa = make_q8_soa(out_dim, in_dim, &mut next_f);
            let wb: Vec<u16> = (0..out_dim * in_dim)
                .map(|_| f32_to_bf16(next_f()))
                .collect();
            let x_h: Vec<f32> = (0..rows * in_dim).map(|_| next_f()).collect();
            let mut d_w = DeviceBuf::alloc(w_soa.len()).unwrap();
            let mut d_w2 = DeviceBuf::alloc(w2_soa.len()).unwrap();
            let mut d_wb = DeviceBuf::alloc(wb.len() * 2).unwrap();
            let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
            let mut d_xq = DeviceBuf::alloc(rows * (in_dim / 32) * 48).unwrap();
            let mut d_o = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
            let mut d_ref = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
            d_w.copy_from_host_async(&w_soa, &stream).unwrap();
            d_w2.copy_from_host_async(&w2_soa, &stream).unwrap();
            d_wb.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(wb.as_ptr() as *const u8, wb.len() * 2) },
                &stream,
            )
            .unwrap();
            d_x.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) },
                &stream,
            )
            .unwrap();
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_x.as_ptr() as *const f32,
                    d_xq.as_mut_ptr(),
                    rows as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();

            // Q8 tile32 GEMM
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_w.as_ptr(),
                    d_xq.as_ptr(),
                    d_o.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_w.as_ptr(),
                        (d_xq.as_ptr() as *const u8).add(r * (in_dim / 32) * 48) as *const c_void,
                        (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim),
                        1,
                        out_dim as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            let mut ho = vec![0.0f32; rows * out_dim];
            let mut hr = vec![0.0f32; rows * out_dim];
            unsafe {
                d_o.copy_to_host_async(
                    std::slice::from_raw_parts_mut(ho.as_mut_ptr() as *mut u8, ho.len() * 4),
                    &stream,
                )
                .unwrap();
                d_ref
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(hr.as_mut_ptr() as *mut u8, hr.len() * 4),
                        &stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            let err = ho
                .iter()
                .zip(hr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-4, "q8 tile32 GEMM max_err={err}");

            // Q8 tile32 SwiGLU
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    d_w.as_ptr(),
                    d_w2.as_ptr(),
                    d_xq.as_ptr(),
                    d_o.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                        d_w.as_ptr(),
                        d_w2.as_ptr(),
                        (d_xq.as_ptr() as *const u8).add(r * (in_dim / 32) * 48) as *const c_void,
                        (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim),
                        1,
                        out_dim as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            unsafe {
                d_o.copy_to_host_async(
                    std::slice::from_raw_parts_mut(ho.as_mut_ptr() as *mut u8, ho.len() * 4),
                    &stream,
                )
                .unwrap();
                d_ref
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(hr.as_mut_ptr() as *mut u8, hr.len() * 4),
                        &stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            let err_s = ho
                .iter()
                .zip(hr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_s < 1e-3, "q8 tile32 SwiGLU max_err={err_s}");

            // BF16 tile32 GEMM
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    d_wb.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_o.as_mut_ptr() as *mut f32,
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        d_wb.as_ptr() as *const u16,
                        (d_x.as_ptr() as *const f32).add(r * in_dim),
                        (d_ref.as_mut_ptr() as *mut f32).add(r * out_dim),
                        1,
                        out_dim as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            unsafe {
                d_o.copy_to_host_async(
                    std::slice::from_raw_parts_mut(ho.as_mut_ptr() as *mut u8, ho.len() * 4),
                    &stream,
                )
                .unwrap();
                d_ref
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(hr.as_mut_ptr() as *mut u8, hr.len() * 4),
                        &stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            let max_abs = hr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let eb = ho
                .iter()
                .zip(hr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                eb < 2e-2 * max_abs.max(1.0),
                "bf16 tile32 max_err={eb} abs={max_abs}"
            );
        }
    }

    #[test]
    #[ignore = "heavy GPU microbenchmark (>1.8 GiB VRAM)"]
    fn cuda_dense_gemv_rows4to8_bench() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        // 2. Microbenchmark real shapes at rows=4, 8
        let bench_gemm = |label: &str, rows: usize, out_dim: usize, in_dim: usize| {
            let n_blocks = in_dim / 32;
            let mut d_w = DeviceBuf::alloc(out_dim * in_dim + out_dim * n_blocks * 2).unwrap();
            let mut d_xq = DeviceBuf::alloc(rows * n_blocks * 48).unwrap();
            let mut d_o = DeviceBuf::alloc(rows * out_dim * 4).unwrap();
            d_w.zero_async(&stream).unwrap();
            d_xq.zero_async(&stream).unwrap();
            d_o.zero_async(&stream).unwrap();
            stream.sync().unwrap();
            for _ in 0..10 {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_w.as_ptr(),
                        d_xq.as_ptr(),
                        d_o.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            let iters = 200usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_w.as_ptr(),
                        d_xq.as_ptr(),
                        d_o.as_mut_ptr() as *mut f32,
                        rows as i32,
                        out_dim as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!("BENCH gemm {label:22} r={rows} ({out_dim}x{in_dim}): {us:6.2} us");
        };
        for &r in &[4usize, 8] {
            bench_gemm("qwen4_ssm_out", r, 2048, 4096);
            bench_gemm("qwen4_attn_out", r, 2048, 2048);
            bench_gemm("qwen4_shexp_down", r, 2048, 512);
            bench_gemm("inkling_wo", r, 2304, 3072);
            bench_gemm("lm_head_32k", r, 32768, 2048);
        }

        let bench_swiglu = |label: &str, rows: usize, n_ff: usize, in_dim: usize| {
            let n_blocks = in_dim / 32;
            let mut d_w1 = DeviceBuf::alloc(n_ff * in_dim + n_ff * n_blocks * 2).unwrap();
            let mut d_w2 = DeviceBuf::alloc(n_ff * in_dim + n_ff * n_blocks * 2).unwrap();
            let mut d_xq = DeviceBuf::alloc(rows * n_blocks * 48).unwrap();
            let mut d_o = DeviceBuf::alloc(rows * n_ff * 4).unwrap();
            d_w1.zero_async(&stream).unwrap();
            d_w2.zero_async(&stream).unwrap();
            d_xq.zero_async(&stream).unwrap();
            d_o.zero_async(&stream).unwrap();
            stream.sync().unwrap();
            for _ in 0..10 {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                        d_w1.as_ptr(),
                        d_w2.as_ptr(),
                        d_xq.as_ptr(),
                        d_o.as_mut_ptr() as *mut f32,
                        rows as i32,
                        n_ff as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            let iters = 200usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                        d_w1.as_ptr(),
                        d_w2.as_ptr(),
                        d_xq.as_ptr(),
                        d_o.as_mut_ptr() as *mut f32,
                        rows as i32,
                        n_ff as i32,
                        in_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!("BENCH swiglu {label:20} r={rows} ({n_ff}x{in_dim}): {us:6.2} us");
        };
        for &r in &[4usize, 8] {
            bench_swiglu("qwen4_shexp", r, 512, 2048);
            bench_swiglu("qwen4_df2_mlp", r, 6144, 2048);
            bench_swiglu("inkling_df2_mlp", r, 6144, 2304);
        }

        // BF16 small_out benchmark (rows=7, 1x2048)
        {
            let mut d_wb = DeviceBuf::alloc(2048 * 2).unwrap();
            let mut d_x = DeviceBuf::alloc(8 * 2048 * 4).unwrap();
            let mut d_o = DeviceBuf::alloc(8 * 4).unwrap();
            d_wb.zero_async(&stream).unwrap();
            d_x.zero_async(&stream).unwrap();
            d_o.zero_async(&stream).unwrap();
            for &r in &[1usize, 4, 7, 8] {
                for _ in 0..10 {
                    check(unsafe {
                        ffi::barbatos_bf16_gemm_f32(
                            d_wb.as_ptr() as *const u16,
                            d_x.as_ptr() as *const f32,
                            d_o.as_mut_ptr() as *mut f32,
                            r as i32,
                            1,
                            2048,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                stream.sync().unwrap();
                let iters = 500usize;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    check(unsafe {
                        ffi::barbatos_bf16_gemm_f32(
                            d_wb.as_ptr() as *const u16,
                            d_x.as_ptr() as *const f32,
                            d_o.as_mut_ptr() as *mut f32,
                            r as i32,
                            1,
                            2048,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                stream.sync().unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                eprintln!("BENCH bf16_small_out       r={r} (1x2048): {us:6.2} us");
            }
        }

        // 3. Prefill & quantize benchmarks (rows=512, 1024)
        for &r in &[512usize, 1024] {
            bench_gemm("prefill_hc_down", r, 256, 8192);
            bench_gemm("prefill_ssm_out", r, 2048, 4096);
            bench_swiglu("prefill_shexp", r, 512, 2048);
        }
        // BF16 prefill router (256x2048) & hc_down (256x8192) + F32 inkling router (128x2304)
        for &(label, rows, od, id) in &[
            ("bf16_router_r8", 8usize, 256usize, 2048usize),
            ("bf16_router_r512", 512, 256, 2048),
            ("bf16_hc_down_r512", 512, 256, 8192),
            ("bf16_lmhead32k_r8", 8, 32768, 2048),
        ] {
            let mut d_wb = DeviceBuf::alloc(od * id * 2).unwrap();
            let mut d_x = DeviceBuf::alloc(rows * id * 4).unwrap();
            let mut d_o = DeviceBuf::alloc(rows * od * 4).unwrap();
            d_wb.zero_async(&stream).unwrap();
            d_x.zero_async(&stream).unwrap();
            d_o.zero_async(&stream).unwrap();
            stream.sync().unwrap();
            for _ in 0..5 {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        d_wb.as_ptr() as *const u16,
                        d_x.as_ptr() as *const f32,
                        d_o.as_mut_ptr() as *mut f32,
                        rows as i32,
                        od as i32,
                        id as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            let iters = 100usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        d_wb.as_ptr() as *const u16,
                        d_x.as_ptr() as *const f32,
                        d_o.as_mut_ptr() as *mut f32,
                        rows as i32,
                        od as i32,
                        id as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!("BENCH bf16 {label:22} r={rows} ({od}x{id}): {us:7.2} us");
        }
        // Quantize Q8_1 benchmark
        for &(rows, id) in &[(1usize, 8192usize), (8, 2048), (8, 8192), (512, 2048)] {
            let mut d_x = DeviceBuf::alloc(rows * id * 4).unwrap();
            let mut d_xq = DeviceBuf::alloc(rows * (id / 32) * 48).unwrap();
            d_x.zero_async(&stream).unwrap();
            d_xq.zero_async(&stream).unwrap();
            for _ in 0..10 {
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        d_x.as_ptr() as *const f32,
                        d_xq.as_mut_ptr(),
                        rows as i32,
                        id as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            let iters = 500usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        d_x.as_ptr() as *const f32,
                        d_xq.as_mut_ptr(),
                        rows as i32,
                        id as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!("BENCH quantize_q8_1        r={rows:3} (id={id}): {us:6.2} us");
        }
    }

    #[test]
    fn cuda_moe_nvfp4_bench_and_parity() {
        if device_count().unwrap_or(0) == 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        let mut rng: u64 = 0x1357_9bdf_2468_ace0;
        let next_u32 = |st: &mut u64| -> u32 {
            *st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*st >> 32) as u32
        };
        let next_f = |st: &mut u64| -> f32 {
            let u = (next_u32(st) >> 8) as f32 / (1u32 << 24) as f32;
            (u - 0.5) * 1.2
        };

        // Helper: allocate `n_unique` random valid NVFP4 expert blobs of shape (n_embd, n_ff) and map `n_exp` ptrs
        let make_nvfp4_experts = |n_embd: usize,
                                  n_ff: usize,
                                  n_unique: usize,
                                  n_exp: usize,
                                  st: &mut u64|
         -> (Vec<DeviceBuf>, DeviceBuf) {
            let gu_row_bytes = (n_embd / 64) * 36;
            let d_row_bytes = (n_ff / 64) * 36;
            let tail_off = 2 * n_ff * gu_row_bytes + n_embd * d_row_bytes;
            let blob_bytes = (tail_off + 16 + 255) & !255;
            let mut bufs = Vec::with_capacity(n_unique);
            for _ in 0..n_unique {
                let mut h = vec![0u8; blob_bytes];
                // Fill valid UE4M3 scales (0x30..0x3c ~ 0.25..1.5) and random FP4 nibbles
                for b in 0..(tail_off / 36) {
                    let off = b * 36;
                    for s in 0..4 {
                        h[off + s] = (0x30 + (next_u32(st) & 7)) as u8;
                    }
                    for q in 0..32 {
                        h[off + 4 + q] = (next_u32(st) & 0xFF) as u8;
                    }
                }
                let tails: [f32; 4] = [0.15, 0.15, 0.15, 0.0];
                for (i, t) in tails.iter().enumerate() {
                    h[tail_off + i * 4..tail_off + (i + 1) * 4].copy_from_slice(&t.to_le_bytes());
                }
                let mut d = DeviceBuf::alloc(blob_bytes).unwrap();
                d.copy_from_host_async(&h, &stream).unwrap();
                bufs.push(d);
            }
            let ptrs_h: Vec<u64> = (0..n_exp)
                .map(|e| bufs[e % n_unique].as_ptr() as u64)
                .collect();
            let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
            ptrs_d
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_h.len() * 8)
                    },
                    &stream,
                )
                .unwrap();
            (bufs, ptrs_d)
        };

        // 1. Hardware parity check:
        //    (a) general shape (512, 256) rows=8 (grouped) & rows=128 (prefill MMA) vs rows=1
        //    (b) exact Qwen4 fast512 shape (2048, 512) rows=8 exercising moe_down_sum_nvfp4_grouped_c4_fast512_kernel!
        for &(n_embd, n_ff, row_cases) in &[
            (512usize, 256usize, &[8usize, 128][..]),
            (2048usize, 512usize, &[8usize][..]),
        ] {
            let k = 8usize;
            let n_exp = 32usize;
            let (_bufs, ptrs_d) = make_nvfp4_experts(n_embd, n_ff, 8, n_exp, &mut rng);
            let mut scratch_gu = DeviceBuf::alloc(128 * k * n_ff * 4).unwrap();
            let mut scratch_q8 = DeviceBuf::alloc(24 * 1024 * 1024).unwrap();

            for &rows in row_cases {
                let x_h: Vec<f32> = (0..rows * n_embd).map(|_| next_f(&mut rng)).collect();
                let mut ids_h = Vec::with_capacity(rows * k);
                let mut wts_h = Vec::with_capacity(rows * k);
                for _r in 0..rows {
                    let mut chosen = Vec::new();
                    while chosen.len() < k {
                        let e = (next_u32(&mut rng) as usize) % n_exp;
                        if !chosen.contains(&e) {
                            chosen.push(e);
                        }
                    }
                    for e in chosen {
                        ids_h.push(e as i32);
                        wts_h.push(1.0f32 / k as f32);
                    }
                }
                let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
                let mut d_ids = DeviceBuf::alloc(ids_h.len() * 4).unwrap();
                let mut d_wts = DeviceBuf::alloc(wts_h.len() * 4).unwrap();
                let mut d_out = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
                let mut d_ref = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
                d_x.copy_from_host_async(
                    unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) },
                    &stream,
                )
                .unwrap();
                d_ids
                    .copy_from_host_async(
                        unsafe {
                            std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, ids_h.len() * 4)
                        },
                        &stream,
                    )
                    .unwrap();
                d_wts
                    .copy_from_host_async(
                        unsafe {
                            std::slice::from_raw_parts(wts_h.as_ptr() as *const u8, wts_h.len() * 4)
                        },
                        &stream,
                    )
                    .unwrap();

                check(unsafe {
                    ffi::barbatos_moe_forward_overlay(
                        d_x.as_ptr() as *const f32,
                        d_ids.as_ptr() as *const i32,
                        d_wts.as_ptr() as *const f32,
                        ptrs_d.as_ptr() as *const u64,
                        scratch_gu.as_mut_ptr() as *mut f32,
                        d_out.as_mut_ptr() as *mut f32,
                        scratch_q8.as_mut_ptr(),
                        rows as i32,
                        n_embd as i32,
                        n_ff as i32,
                        k as i32,
                        40,
                        0.0,
                        0.0,
                        stream.raw(),
                    )
                })
                .unwrap();
                for r in 0..rows {
                    check(unsafe {
                        ffi::barbatos_moe_forward_overlay(
                            (d_x.as_ptr() as *const f32).add(r * n_embd),
                            (d_ids.as_ptr() as *const i32).add(r * k),
                            (d_wts.as_ptr() as *const f32).add(r * k),
                            ptrs_d.as_ptr() as *const u64,
                            scratch_gu.as_mut_ptr() as *mut f32,
                            (d_ref.as_mut_ptr() as *mut f32).add(r * n_embd),
                            scratch_q8.as_mut_ptr(),
                            1,
                            n_embd as i32,
                            n_ff as i32,
                            k as i32,
                            40,
                            0.0,
                            0.0,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                let mut ho = vec![0.0f32; rows * n_embd];
                let mut hr = vec![0.0f32; rows * n_embd];
                unsafe {
                    d_out
                        .copy_to_host_async(
                            std::slice::from_raw_parts_mut(
                                ho.as_mut_ptr() as *mut u8,
                                ho.len() * 4,
                            ),
                            &stream,
                        )
                        .unwrap();
                    d_ref
                        .copy_to_host_async(
                            std::slice::from_raw_parts_mut(
                                hr.as_mut_ptr() as *mut u8,
                                hr.len() * 4,
                            ),
                            &stream,
                        )
                        .unwrap();
                }
                stream.sync().unwrap();
                let max_abs = hr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let max_err = ho
                    .iter()
                    .zip(hr.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs > 1e-3 && max_err < 2e-2 * max_abs.max(1.0),
                    "NVFP4 MoE ({n_embd}x{n_ff}) rows={rows} max_err={max_err} max_abs={max_abs}"
                );
                eprintln!("PARITY NVFP4 MoE ({n_embd}x{n_ff}) rows={rows}: max_err={max_err:.6} / max_abs={max_abs:.4}");
            }
        }
    }

    #[test]
    #[ignore = "heavy GPU microbenchmark (>1.8 GiB VRAM)"]
    fn cuda_moe_nvfp4_microbench() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let mut rng: u64 = 0x1357_9bdf_2468_ace0;
        let next_u32 = |st: &mut u64| -> u32 {
            *st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*st >> 32) as u32
        };
        let make_nvfp4_experts = |n_embd: usize,
                                  n_ff: usize,
                                  n_unique: usize,
                                  n_exp: usize,
                                  st: &mut u64|
         -> (Vec<DeviceBuf>, DeviceBuf) {
            let gu_row_bytes = (n_embd / 64) * 36;
            let d_row_bytes = (n_ff / 64) * 36;
            let tail_off = 2 * n_ff * gu_row_bytes + n_embd * d_row_bytes;
            let blob_bytes = (tail_off + 16 + 255) & !255;
            let mut bufs = Vec::with_capacity(n_unique);
            for _ in 0..n_unique {
                let mut h = vec![0u8; blob_bytes];
                for b in 0..(tail_off / 36) {
                    let off = b * 36;
                    for s in 0..4 {
                        h[off + s] = (0x30 + (next_u32(st) & 7)) as u8;
                    }
                    for q in 0..32 {
                        h[off + 4 + q] = (next_u32(st) & 0xFF) as u8;
                    }
                }
                let tails: [f32; 4] = [0.15, 0.15, 0.15, 0.0];
                for (i, t) in tails.iter().enumerate() {
                    h[tail_off + i * 4..tail_off + (i + 1) * 4].copy_from_slice(&t.to_le_bytes());
                }
                let mut d = DeviceBuf::alloc(blob_bytes).unwrap();
                d.copy_from_host_async(&h, &stream).unwrap();
                bufs.push(d);
            }
            let ptrs_h: Vec<u64> = (0..n_exp)
                .map(|e| bufs[e % n_unique].as_ptr() as u64)
                .collect();
            let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
            ptrs_d
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_h.len() * 8)
                    },
                    &stream,
                )
                .unwrap();
            (bufs, ptrs_d)
        };

        // 2. Real-shape microbenchmark: Qwen4 (2048, 512, E=256, k=8) & Inkling (2304, 1152, E=128, k=8)
        for &(label, n_embd, n_ff, n_exp) in &[
            ("qwen4_moe", 2048usize, 512usize, 256usize),
            ("inkling_moe", 2304, 1152, 128),
        ] {
            let k = 8usize;
            let (_bufs, ptrs_d) = make_nvfp4_experts(n_embd, n_ff, 8, n_exp, &mut rng);
            let mut scratch_gu = DeviceBuf::alloc(16 * k * n_ff * 4).unwrap();
            let mut scratch_q8 = DeviceBuf::alloc(48 * 1024 * 1024).unwrap();
            scratch_gu.zero_async(&stream).unwrap();
            scratch_q8.zero_async(&stream).unwrap();
            for &rows in &[1usize, 8, 512, 1024] {
                let mut ids_h = Vec::with_capacity(rows * k);
                let mut wts_h = Vec::with_capacity(rows * k);
                for r in 0..rows {
                    for s in 0..k {
                        // Zipf-like / realistic routing with locality across adjacent rows
                        let e =
                            ((r / 2) * 3 + s * 17 + (next_u32(&mut rng) as usize % (n_exp / 4)))
                                % n_exp;
                        ids_h.push(e as i32);
                        wts_h.push(0.125f32);
                    }
                }
                let mut d_x = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
                let mut d_ids = DeviceBuf::alloc(ids_h.len() * 4).unwrap();
                let mut d_wts = DeviceBuf::alloc(wts_h.len() * 4).unwrap();
                let mut d_out = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
                d_x.zero_async(&stream).unwrap();
                d_out.zero_async(&stream).unwrap();
                d_ids
                    .copy_from_host_async(
                        unsafe {
                            std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, ids_h.len() * 4)
                        },
                        &stream,
                    )
                    .unwrap();
                d_wts
                    .copy_from_host_async(
                        unsafe {
                            std::slice::from_raw_parts(wts_h.as_ptr() as *const u8, wts_h.len() * 4)
                        },
                        &stream,
                    )
                    .unwrap();
                stream.sync().unwrap();
                for _ in 0..3 {
                    check(unsafe {
                        ffi::barbatos_moe_forward_overlay(
                            d_x.as_ptr() as *const f32,
                            d_ids.as_ptr() as *const i32,
                            d_wts.as_ptr() as *const f32,
                            ptrs_d.as_ptr() as *const u64,
                            scratch_gu.as_mut_ptr() as *mut f32,
                            d_out.as_mut_ptr() as *mut f32,
                            scratch_q8.as_mut_ptr(),
                            rows as i32,
                            n_embd as i32,
                            n_ff as i32,
                            k as i32,
                            40,
                            0.0,
                            0.0,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                stream.sync().unwrap();
                let iters = if rows >= 512 { 15usize } else { 80usize };
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    check(unsafe {
                        ffi::barbatos_moe_forward_overlay(
                            d_x.as_ptr() as *const f32,
                            d_ids.as_ptr() as *const i32,
                            d_wts.as_ptr() as *const f32,
                            ptrs_d.as_ptr() as *const u64,
                            scratch_gu.as_mut_ptr() as *mut f32,
                            d_out.as_mut_ptr() as *mut f32,
                            scratch_q8.as_mut_ptr(),
                            rows as i32,
                            n_embd as i32,
                            n_ff as i32,
                            k as i32,
                            40,
                            0.0,
                            0.0,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                stream.sync().unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                eprintln!("BENCH {label:12} r={rows:4} ({n_embd}x{n_ff} E={n_exp}): {us:7.2} us");
            }
        }
    }

    #[test]
    #[ignore]
    fn cuda_moe_nvfp4_cold_c12_bench() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let mut rng: u64 = 0x55aa_1357_2468_9bdf;
        let next_u32 = |st: &mut u64| -> u32 {
            *st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*st >> 32) as u32
        };
        let n_embd = 2048usize;
        let n_ff = 512usize;
        let n_exp = 256usize;
        let k = 8usize;
        let gu_row_bytes = (n_embd / 64) * 36;
        let d_row_bytes = (n_ff / 64) * 36;
        let tail_off = 2 * n_ff * gu_row_bytes + n_embd * d_row_bytes;
        let blob_bytes = (tail_off + 16 + 255) & !255;
        // 4 layers x 256 distinct experts = 1,024 blobs = ~1.81 GiB (>18x Blackwell 96 MiB L2!)
        let n_layers = 4usize;
        let mut h_blob = vec![0u8; blob_bytes];
        for b in 0..(tail_off / 36) {
            let off = b * 36;
            for s in 0..4 {
                h_blob[off + s] = (0x30 + (next_u32(&mut rng) & 7)) as u8;
            }
            for q in 0..32 {
                h_blob[off + 4 + q] = (next_u32(&mut rng) & 0xFF) as u8;
            }
        }
        let tails: [f32; 4] = [0.15, 0.15, 0.15, 0.0];
        for (i, t) in tails.iter().enumerate() {
            h_blob[tail_off + i * 4..tail_off + (i + 1) * 4].copy_from_slice(&t.to_le_bytes());
        }
        let mut layer_slabs = Vec::with_capacity(n_layers);
        let mut layer_ptrs = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let slab = DeviceBuf::alloc(n_exp * blob_bytes).unwrap();
            let base = slab.as_ptr() as u64;
            // Populate first 4 blobs and D2D-fill rest fast on GPU
            let mut ptrs_h = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                let off = e * blob_bytes;
                ptrs_h.push(base + off as u64);
                if e == 0 {
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_h2d_async(
                            (base + off as u64) as *mut std::ffi::c_void,
                            h_blob.as_ptr() as *const std::ffi::c_void,
                            blob_bytes,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                } else {
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            (base + off as u64) as *mut std::ffi::c_void,
                            base as *const std::ffi::c_void,
                            blob_bytes,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
            }
            let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
            ptrs_d
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_h.len() * 8)
                    },
                    &stream,
                )
                .unwrap();
            layer_slabs.push(slab);
            layer_ptrs.push(ptrs_d);
        }
        let mut scratch_gu = DeviceBuf::alloc(16 * k * n_ff * 4).unwrap();
        let mut scratch_q8 = DeviceBuf::alloc(48 * 1024 * 1024).unwrap();
        scratch_gu.zero_async(&stream).unwrap();
        scratch_q8.zero_async(&stream).unwrap();
        stream.sync().unwrap();

        for &(label, rows, span) in &[
            ("cold r=1  (u=8)", 1usize, 8usize),
            ("cold r=6  (div)", 6usize, 140usize),
            ("cold r=8  (div)", 8usize, 140usize),
            ("cold r=12 (div)", 12usize, 140usize),
            ("cold r=12 (max)", 12usize, 256usize),
            ("cold r=12 (shr)", 12usize, 16usize),
            ("cold r=24 (pf)", 24usize, 256usize),
            ("cold r=64 (pf)", 64usize, 256usize),
        ] {
            let mut ids_h = Vec::with_capacity(rows * k);
            let mut wts_h = Vec::with_capacity(rows * k);
            let mut uniq = std::collections::HashSet::new();
            for r in 0..rows {
                let mut used = std::collections::HashSet::new();
                for s in 0..k {
                    let mut e = ((r * 13 + s * 29 + (next_u32(&mut rng) as usize)) % span) % n_exp;
                    while !used.insert(e) {
                        e = (e + 1) % n_exp;
                    }
                    uniq.insert(e);
                    ids_h.push(e as i32);
                    wts_h.push(0.125f32);
                }
            }
            let mut d_x = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
            let mut d_ids = DeviceBuf::alloc(ids_h.len() * 4).unwrap();
            let mut d_wts = DeviceBuf::alloc(wts_h.len() * 4).unwrap();
            let mut d_out = DeviceBuf::alloc(rows * n_embd * 4).unwrap();
            d_x.zero_async(&stream).unwrap();
            d_out.zero_async(&stream).unwrap();
            d_ids
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, ids_h.len() * 4)
                    },
                    &stream,
                )
                .unwrap();
            d_wts
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(wts_h.as_ptr() as *const u8, wts_h.len() * 4)
                    },
                    &stream,
                )
                .unwrap();
            stream.sync().unwrap();
            for li in 0..n_layers {
                check(unsafe {
                    ffi::barbatos_moe_forward_overlay(
                        d_x.as_ptr() as *const f32,
                        d_ids.as_ptr() as *const i32,
                        d_wts.as_ptr() as *const f32,
                        layer_ptrs[li].as_ptr() as *const u64,
                        scratch_gu.as_mut_ptr() as *mut f32,
                        d_out.as_mut_ptr() as *mut f32,
                        scratch_q8.as_mut_ptr(),
                        rows as i32,
                        n_embd as i32,
                        n_ff as i32,
                        k as i32,
                        40,
                        0.0,
                        0.0,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            let rounds = 10usize;
            let total_calls = rounds * n_layers;
            let t0 = std::time::Instant::now();
            for _ in 0..rounds {
                for li in 0..n_layers {
                    check(unsafe {
                        ffi::barbatos_moe_forward_overlay(
                            d_x.as_ptr() as *const f32,
                            d_ids.as_ptr() as *const i32,
                            d_wts.as_ptr() as *const f32,
                            layer_ptrs[li].as_ptr() as *const u64,
                            scratch_gu.as_mut_ptr() as *mut f32,
                            d_out.as_mut_ptr() as *mut f32,
                            scratch_q8.as_mut_ptr(),
                            rows as i32,
                            n_embd as i32,
                            n_ff as i32,
                            k as i32,
                            40,
                            0.0,
                            0.0,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
            }
            stream.sync().unwrap();
            let us_per_layer = t0.elapsed().as_secs_f64() * 1e6 / total_calls as f64;
            let ms_40l = us_per_layer * 40.0 / 1000.0;
            let gb_per_s = (uniq.len() as f64 * blob_bytes as f64) / (us_per_layer * 1e-6) / 1e9;
            eprintln!("COLD {label:16} uniq={:2} | {us_per_layer:6.1} us/L | 40L={ms_40l:5.2} ms | eff_BW={gb_per_s:6.1} GB/s", uniq.len());
        }
        drop(layer_slabs);
    }

    #[test]
    fn cuda_qwen4_gdn_log_commit_parity_and_bench() {
        if device_count().unwrap_or(0) == 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        let mut rng: u64 = 0xdead_beef_cafe_babe;
        let mut next_f = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (u - 0.5) * 0.8
        };

        // 1. 2D Parallel Conv1d Prefill Parity (rows=73 vs 1-row serial loop)
        {
            let rows = 73usize;
            let c_dim = 512usize;
            let qkv_h: Vec<f32> = (0..rows * c_dim).map(|_| next_f()).collect();
            let cw_h: Vec<f32> = (0..c_dim * 4).map(|_| next_f()).collect();
            let st_init: Vec<f32> = (0..c_dim * 3).map(|_| next_f()).collect();

            let mut d_qkv = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
            let mut d_cw = DeviceBuf::alloc(cw_h.len() * 4).unwrap();
            let mut d_st_par = DeviceBuf::alloc(st_init.len() * 4).unwrap();
            let mut d_st_ref = DeviceBuf::alloc(st_init.len() * 4).unwrap();
            let mut d_out_par = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
            let mut d_out_ref = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
            unsafe {
                d_qkv
                    .copy_from_host_async(
                        std::slice::from_raw_parts(qkv_h.as_ptr() as *const u8, qkv_h.len() * 4),
                        &stream,
                    )
                    .unwrap();
                d_cw.copy_from_host_async(
                    std::slice::from_raw_parts(cw_h.as_ptr() as *const u8, cw_h.len() * 4),
                    &stream,
                )
                .unwrap();
                d_st_par
                    .copy_from_host_async(
                        std::slice::from_raw_parts(
                            st_init.as_ptr() as *const u8,
                            st_init.len() * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
                d_st_ref
                    .copy_from_host_async(
                        std::slice::from_raw_parts(
                            st_init.as_ptr() as *const u8,
                            st_init.len() * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
            }
            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                    d_qkv.as_ptr() as *const f32,
                    d_cw.as_ptr() as *const f32,
                    d_st_par.as_mut_ptr() as *mut f32,
                    d_out_par.as_mut_ptr() as *mut f32,
                    rows as i32,
                    c_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            for r in 0..rows {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                        (d_qkv.as_ptr() as *const f32).add(r * c_dim),
                        d_cw.as_ptr() as *const f32,
                        d_st_ref.as_mut_ptr() as *mut f32,
                        (d_out_ref.as_mut_ptr() as *mut f32).add(r * c_dim),
                        1,
                        c_dim as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            let mut ho_p = vec![0.0f32; qkv_h.len()];
            let mut ho_r = vec![0.0f32; qkv_h.len()];
            let mut hs_p = vec![0.0f32; st_init.len()];
            let mut hs_r = vec![0.0f32; st_init.len()];
            unsafe {
                d_out_par
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            ho_p.as_mut_ptr() as *mut u8,
                            ho_p.len() * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
                d_out_ref
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            ho_r.as_mut_ptr() as *mut u8,
                            ho_r.len() * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
                d_st_par
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            hs_p.as_mut_ptr() as *mut u8,
                            hs_p.len() * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
                d_st_ref
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            hs_r.as_mut_ptr() as *mut u8,
                            hs_r.len() * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            let err_o = ho_p
                .iter()
                .zip(ho_r.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let err_s = hs_p
                .iter()
                .zip(hs_r.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err_o < 1e-5 && err_s == 0.0,
                "conv1d prefill parity err_o={err_o} err_s={err_s}"
            );
        }

        // 2. GDN Log + Commit-All bit-exact parity vs Snap + Memcpy (including double-rollback via from_base=1!)
        {
            let nk = 16usize;
            let nv = 32usize;
            let hd = 128usize;
            let rows = 8usize;
            let conv_dim = (nk * 2 + nv) * hd;
            let ssm_elems = nv * hd * hd;
            let log_row_elems = (nk + nv) * hd + 2 * nv;

            let qkv_h: Vec<f32> = (0..rows * conv_dim).map(|_| next_f()).collect();
            let alpha_h: Vec<f32> = (0..rows * nv).map(|_| next_f()).collect();
            let beta_h: Vec<f32> = (0..rows * nv).map(|_| next_f()).collect();
            let a_h: Vec<f32> = (0..nv).map(|_| -0.1 - next_f().abs()).collect();
            let dt_h: Vec<f32> = (0..nv).map(|_| next_f()).collect();
            let s0_h: Vec<f32> = (0..ssm_elems).map(|_| next_f() * 0.1).collect();

            let mut d_qkv = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
            let mut d_alpha = DeviceBuf::alloc(alpha_h.len() * 4).unwrap();
            let mut d_beta = DeviceBuf::alloc(beta_h.len() * 4).unwrap();
            let mut d_a = DeviceBuf::alloc(a_h.len() * 4).unwrap();
            let mut d_dt = DeviceBuf::alloc(dt_h.len() * 4).unwrap();
            let mut d_s_snap = DeviceBuf::alloc(ssm_elems * 4).unwrap();
            let mut d_snaps = DeviceBuf::alloc((rows - 1) * ssm_elems * 4).unwrap();
            let mut d_s_log = DeviceBuf::alloc(ssm_elems * 4).unwrap();
            let mut d_s_base = DeviceBuf::alloc(ssm_elems * 4).unwrap();
            let mut d_log = DeviceBuf::alloc(rows * log_row_elems * 4).unwrap();
            let mut d_o_snap = DeviceBuf::alloc(rows * nv * hd * 4).unwrap();
            let mut d_o_log = DeviceBuf::alloc(rows * nv * hd * 4).unwrap();
            let mut d_ptrs = DeviceBuf::alloc(8).unwrap();
            let ptr_val: u64 = d_s_log.as_ptr() as u64;
            unsafe {
                d_qkv
                    .copy_from_host_async(
                        std::slice::from_raw_parts(qkv_h.as_ptr() as *const u8, qkv_h.len() * 4),
                        &stream,
                    )
                    .unwrap();
                d_alpha
                    .copy_from_host_async(
                        std::slice::from_raw_parts(
                            alpha_h.as_ptr() as *const u8,
                            alpha_h.len() * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
                d_beta
                    .copy_from_host_async(
                        std::slice::from_raw_parts(beta_h.as_ptr() as *const u8, beta_h.len() * 4),
                        &stream,
                    )
                    .unwrap();
                d_a.copy_from_host_async(
                    std::slice::from_raw_parts(a_h.as_ptr() as *const u8, a_h.len() * 4),
                    &stream,
                )
                .unwrap();
                d_dt.copy_from_host_async(
                    std::slice::from_raw_parts(dt_h.as_ptr() as *const u8, dt_h.len() * 4),
                    &stream,
                )
                .unwrap();
                d_s_snap
                    .copy_from_host_async(
                        std::slice::from_raw_parts(s0_h.as_ptr() as *const u8, s0_h.len() * 4),
                        &stream,
                    )
                    .unwrap();
                d_s_log
                    .copy_from_host_async(
                        std::slice::from_raw_parts(s0_h.as_ptr() as *const u8, s0_h.len() * 4),
                        &stream,
                    )
                    .unwrap();
                d_ptrs
                    .copy_from_host_async(&ptr_val.to_le_bytes(), &stream)
                    .unwrap();
            }

            check(unsafe {
                ffi::barbatos_qwen4_gdn_recurrence_snap_f32(
                    d_qkv.as_ptr() as *const f32,
                    d_alpha.as_ptr() as *const f32,
                    d_beta.as_ptr() as *const f32,
                    d_a.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    d_s_snap.as_mut_ptr() as *mut f32,
                    d_snaps.as_mut_ptr() as *mut f32,
                    d_o_snap.as_mut_ptr() as *mut f32,
                    rows as i32,
                    nk as i32,
                    nv as i32,
                    hd as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_gdn_recurrence_log_f32(
                    d_qkv.as_ptr() as *const f32,
                    d_alpha.as_ptr() as *const f32,
                    d_beta.as_ptr() as *const f32,
                    d_a.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    d_s_log.as_ptr() as *const f32,
                    d_log.as_mut_ptr() as *mut f32,
                    d_o_log.as_mut_ptr() as *mut f32,
                    rows as i32,
                    nk as i32,
                    nv as i32,
                    hd as i32,
                    stream.raw(),
                )
            })
            .unwrap();

            // Verify outputs match bit-for-bit
            let mut ho_s = vec![0.0f32; rows * nv * hd];
            let mut ho_l = vec![0.0f32; rows * nv * hd];
            unsafe {
                d_o_snap
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            ho_s.as_mut_ptr() as *mut u8,
                            ho_s.len() * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
                d_o_log
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(
                            ho_l.as_mut_ptr() as *mut u8,
                            ho_l.len() * 4,
                        ),
                        &stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            let err_out = ho_s
                .iter()
                .zip(ho_l.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_out == 0.0, "GDN log vs snap output mismatch: {err_out}");

            // Commit keep_len=6 (from_base=0, saves S_0 into d_s_base), then double-rollback to keep_len=2 (from_base=1), then keep_len=8!
            for &(keep_len, from_base) in &[(6usize, 0i32), (2, 1), (8, 1)] {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_commit_all_f32(
                        d_ptrs.as_ptr() as *const u64,
                        d_s_base.as_mut_ptr() as *mut f32,
                        d_log.as_ptr() as *const f32,
                        1,
                        rows as i32,
                        keep_len as i32,
                        from_base,
                        nk as i32,
                        nv as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
                let mut h_got = vec![0.0f32; ssm_elems];
                let mut h_exp = vec![0.0f32; ssm_elems];
                unsafe {
                    d_s_log
                        .copy_to_host_async(
                            std::slice::from_raw_parts_mut(
                                h_got.as_mut_ptr() as *mut u8,
                                ssm_elems * 4,
                            ),
                            &stream,
                        )
                        .unwrap();
                    if keep_len == rows {
                        d_s_snap
                            .copy_to_host_async(
                                std::slice::from_raw_parts_mut(
                                    h_exp.as_mut_ptr() as *mut u8,
                                    ssm_elems * 4,
                                ),
                                &stream,
                            )
                            .unwrap();
                    } else {
                        check(ffi::barbatos_cuda_memcpy_d2h_async(
                            h_exp.as_mut_ptr() as *mut std::ffi::c_void,
                            (d_snaps.as_ptr() as *const u8).add((keep_len - 1) * ssm_elems * 4)
                                as *const c_void,
                            ssm_elems * 4,
                            stream.raw(),
                        ))
                        .unwrap();
                    }
                }
                stream.sync().unwrap();
                let err_st = h_got
                    .iter()
                    .zip(h_exp.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    err_st < 1e-6,
                    "GDN commit keep_len={keep_len} from_base={from_base} mismatch: {err_st}"
                );
            }
        }
    }

    #[test]
    #[ignore = "heavy GPU microbenchmark (>1.8 GiB VRAM)"]
    fn cuda_qwen4_gdn_log_commit_bench() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        {
            let nk = 16usize;
            let nv = 32usize;
            let hd = 128usize;
            let rows = 8usize;
            let conv_dim = (nk * 2 + nv) * hd;
            let ssm_elems = nv * hd * hd;
            let log_row_elems = (nk + nv) * hd + 2 * nv;

            let mut d_qkv = DeviceBuf::alloc(rows * conv_dim * 4).unwrap();
            let mut d_alpha = DeviceBuf::alloc(rows * nv * 4).unwrap();
            let mut d_beta = DeviceBuf::alloc(rows * nv * 4).unwrap();
            let mut d_a = DeviceBuf::alloc(nv * 4).unwrap();
            let mut d_dt = DeviceBuf::alloc(nv * 4).unwrap();
            let mut d_snaps = DeviceBuf::alloc((rows - 1) * ssm_elems * 4).unwrap();
            let mut d_o_snap = DeviceBuf::alloc(rows * nv * hd * 4).unwrap();
            let mut d_o_log = DeviceBuf::alloc(rows * nv * hd * 4).unwrap();
            d_qkv.zero_async(&stream).unwrap();
            d_alpha.zero_async(&stream).unwrap();
            d_beta.zero_async(&stream).unwrap();
            d_a.zero_async(&stream).unwrap();
            d_dt.zero_async(&stream).unwrap();
            d_snaps.zero_async(&stream).unwrap();
            d_o_snap.zero_async(&stream).unwrap();
            d_o_log.zero_async(&stream).unwrap();

            // Microbenchmark: 18-visit scaled (36 MiB total VRAM, safe!) Legacy Snap+Rollback vs New Log+CommitAll
            let n_vis = 18usize;
            let mut ssm_bufs: Vec<DeviceBuf> = (0..n_vis)
                .map(|_| {
                    let mut b = DeviceBuf::alloc(ssm_elems * 4).unwrap();
                    b.zero_async(&stream).unwrap();
                    b
                })
                .collect();
            let ptrs_h: Vec<u64> = ssm_bufs.iter().map(|b| b.as_ptr() as u64).collect();
            let mut d_vptrs = DeviceBuf::alloc(n_vis * 8).unwrap();
            unsafe {
                d_vptrs
                    .copy_from_host_async(
                        std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, n_vis * 8),
                        &stream,
                    )
                    .unwrap();
            }
            let mut d_log_all = DeviceBuf::alloc(n_vis * rows * log_row_elems * 4).unwrap();
            let mut d_base_all = DeviceBuf::alloc(n_vis * ssm_elems * 4).unwrap();
            d_log_all.zero_async(&stream).unwrap();
            d_base_all.zero_async(&stream).unwrap();
            stream.sync().unwrap();

            let iters = 20usize;
            // Legacy: n_vis x snap_kernel + n_vis x memcpy_d2d
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                for l in 0..n_vis {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_snap_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            ssm_bufs[l].as_mut_ptr() as *mut f32,
                            d_snaps.as_mut_ptr() as *mut f32,
                            d_o_snap.as_mut_ptr() as *mut f32,
                            rows as i32,
                            nk as i32,
                            nv as i32,
                            hd as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                for l in 0..n_vis {
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            ssm_bufs[l].as_mut_ptr(),
                            d_snaps.as_ptr(),
                            ssm_elems * 4,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
            }
            stream.sync().unwrap();
            let us_old = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // New: n_vis x log_kernel + 1 x commit_all_kernel (keep_len=4)
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                for l in 0..n_vis {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_log_f32(
                            d_qkv.as_ptr() as *const f32,
                            d_alpha.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            d_a.as_ptr() as *const f32,
                            d_dt.as_ptr() as *const f32,
                            ssm_bufs[l].as_ptr() as *const f32,
                            (d_log_all.as_mut_ptr() as *mut f32).add(l * rows * log_row_elems),
                            d_o_log.as_mut_ptr() as *mut f32,
                            rows as i32,
                            nk as i32,
                            nv as i32,
                            hd as i32,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                }
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_commit_all_f32(
                        d_vptrs.as_ptr() as *const u64,
                        d_base_all.as_mut_ptr() as *mut f32,
                        d_log_all.as_ptr() as *const f32,
                        n_vis as i32,
                        rows as i32,
                        4,
                        0,
                        nk as i32,
                        nv as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
            stream.sync().unwrap();
            let us_new = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!("BENCH GDN verify+commit (x{n_vis}, scaled 3x for 54 visits): Legacy={us_old:.1}us vs New={us_new:.1}us (speedup={:.2}x, est 54-visit saved={:.2}ms)",
                us_old / us_new, (us_old - us_new) * 3.0 / 1000.0);
        }
    }

    #[test]
    #[ignore = "heavy GPU microbenchmark (>1.8 GiB VRAM)"]
    fn cuda_qwen4_component_profile_bench() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        fn measure<F: FnMut()>(stream: &CudaStream, iters: usize, mut f: F) -> f64 {
            for _ in 0..5 {
                f();
            }
            stream.sync().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                f();
            }
            stream.sync().unwrap();
            t0.elapsed().as_secs_f64() * 1e6 / iters as f64
        }

        // Shared small buffers (<120 MiB total!)
        let mut d_h = DeviceBuf::alloc(1024 * 8192 * 4).unwrap();
        let mut d_hn = DeviceBuf::alloc(1024 * 8192 * 4).unwrap();
        let mut d_bo = DeviceBuf::alloc(1024 * 4096 * 4).unwrap();
        let mut d_bi = DeviceBuf::alloc(1024 * 2048 * 4).unwrap();
        let mut d_inj = DeviceBuf::alloc(1024 * 4 * 4).unwrap();
        let mut d_z = DeviceBuf::alloc(1024 * 256 * 4).unwrap();
        let mut d_q8 = DeviceBuf::alloc(1024 * 256 * 48).unwrap();
        let mut d_w_norm = DeviceBuf::alloc(8192 * 4).unwrap();
        let mut d_w_hc_down = DeviceBuf::alloc(256 * 8192 + 256 * 256 * 2).unwrap();
        let mut d_w_hc_inj = DeviceBuf::alloc(4 * 8192 * 2).unwrap();
        let mut d_w_hc_up = DeviceBuf::alloc(8192 * 256 + 8192 * 8 * 2).unwrap();
        let mut d_w_qkv = DeviceBuf::alloc(8192 * 2048 + 8192 * 64 * 2).unwrap();
        let mut d_w_gate = DeviceBuf::alloc(4096 * 2048 + 4096 * 64 * 2).unwrap();
        let mut d_w_tiny = DeviceBuf::alloc(512 * 2048 + 512 * 64 * 2).unwrap();
        let mut d_o_qkv = DeviceBuf::alloc(1024 * 8192 * 4).unwrap();
        let mut d_o_gate = DeviceBuf::alloc(1024 * 4096 * 4).unwrap();
        let mut d_o_tiny = DeviceBuf::alloc(1024 * 512 * 4).unwrap();
        for b in [
            &mut d_h,
            &mut d_hn,
            &mut d_bo,
            &mut d_bi,
            &mut d_inj,
            &mut d_z,
            &mut d_q8,
            &mut d_w_norm,
            &mut d_w_hc_down,
            &mut d_w_hc_inj,
            &mut d_w_hc_up,
            &mut d_w_qkv,
            &mut d_w_gate,
            &mut d_w_tiny,
            &mut d_o_qkv,
            &mut d_o_gate,
            &mut d_o_tiny,
        ] {
            b.zero_async(&stream).unwrap();
        }

        eprintln!("=== QWEN4 VERIFY (rows=8) COMPONENT PROFILE (scaled to 72 visits) ===");
        let r8 = 8i32;
        let us_hc_inj = measure(&stream, 200, || {
            check(unsafe {
                ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                    d_h.as_ptr() as *mut f32,
                    d_bo.as_ptr() as *const f32,
                    d_inj.as_ptr() as *const f32,
                    d_w_norm.as_ptr() as *const f32,
                    d_hn.as_ptr() as *mut f32,
                    d_q8.as_ptr() as *mut std::ffi::c_void,
                    r8,
                    2048,
                    4,
                    1e-6,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let us_hc_down = measure(&stream, 200, || {
            check(unsafe {
                ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                    d_w_hc_down.as_ptr(),
                    d_w_hc_inj.as_ptr() as *const u16,
                    d_q8.as_ptr(),
                    d_hn.as_ptr() as *const f32,
                    d_z.as_ptr() as *mut f32,
                    d_inj.as_ptr() as *mut f32,
                    r8,
                    256,
                    8192,
                    4,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let us_hc_up = measure(&stream, 200, || {
            check(unsafe {
                ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                    d_w_hc_up.as_ptr(),
                    d_z.as_ptr() as *const f32,
                    d_hn.as_ptr() as *const f32,
                    d_bi.as_ptr() as *mut f32,
                    d_q8.as_ptr() as *mut std::ffi::c_void,
                    r8,
                    2048,
                    256,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        eprintln!("  HC (x145): inj_norm={us_hc_inj:5.2}us + down={us_hc_down:5.2}us + up={us_hc_up:5.2}us = {:5.2}us -> x145 = {:5.2}ms",
            us_hc_inj + us_hc_down + us_hc_up, (us_hc_inj + us_hc_down + us_hc_up) * 145.0 / 1000.0);

        let us_gdn_q6 = measure(&stream, 200, || {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    d_w_qkv.as_ptr(),
                    d_o_qkv.as_ptr() as *mut f32,
                    8192,
                    d_w_gate.as_ptr(),
                    d_o_gate.as_ptr() as *mut f32,
                    4096,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    32,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    d_q8.as_ptr(),
                    r8,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let us_qsa_q6 = measure(&stream, 200, || {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    d_w_qkv.as_ptr(),
                    d_o_qkv.as_ptr() as *mut f32,
                    8192,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    512,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    512,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    512,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    128,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    d_q8.as_ptr(),
                    r8,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        eprintln!("  GDN q6_preq (x54): {us_gdn_q6:5.2}us -> x54 = {:5.2}ms | QSA q6_preq (x18): {us_qsa_q6:5.2}us -> x18 = {:5.2}ms",
            us_gdn_q6 * 54.0 / 1000.0, us_qsa_q6 * 18.0 / 1000.0);

        // QSA attention verify rows=8 at pos=512 and pos=40960
        {
            let max_ctx = 41216usize;
            let mut d_kc = DeviceBuf::alloc(max_ctx * 2 * 256).unwrap();
            let mut d_vc = DeviceBuf::alloc(max_ctx * 2 * 256).unwrap();
            let mut d_ik = DeviceBuf::alloc((max_ctx / 4) * 128).unwrap();
            let mut d_iq = DeviceBuf::alloc(8 * 4 * 128 * 4).unwrap();
            let mut d_split = DeviceBuf::alloc(12 * 1024 * 1024).unwrap();
            d_kc.zero_async(&stream).unwrap();
            d_vc.zero_async(&stream).unwrap();
            d_ik.zero_async(&stream).unwrap();
            d_iq.zero_async(&stream).unwrap();
            d_split.zero_async(&stream).unwrap();
            for &pos in &[512i32, 40960i32] {
                let us_qsa = measure(&stream, 50, || {
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                            d_o_gate.as_ptr() as *const f32,
                            d_o_gate.as_ptr() as *const f32,
                            d_kc.as_ptr() as *const u8,
                            d_vc.as_ptr() as *const u8,
                            d_iq.as_ptr() as *const f32,
                            d_ik.as_ptr() as *const u8,
                            d_bo.as_ptr() as *mut f32,
                            d_split.as_ptr() as *mut std::ffi::c_void,
                            r8,
                            pos,
                            16,
                            2,
                            256,
                            2048,
                            stream.raw(),
                        )
                    })
                    .unwrap();
                });
                eprintln!(
                    "  QSA attn r=8 pos={pos:5} (x18): {us_qsa:6.2}us -> x18 = {:5.2}ms",
                    us_qsa * 18.0 / 1000.0
                );
            }
        }

        // Prefill rows=1024 components
        eprintln!("=== QWEN4 PREFILL (rows=1024) COMPONENT PROFILE (scaled to 72 visits) ===");
        let r1024 = 1024i32;
        let us_p_hc_inj = measure(&stream, 30, || {
            check(unsafe {
                ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                    d_h.as_ptr() as *mut f32,
                    d_bo.as_ptr() as *const f32,
                    d_inj.as_ptr() as *const f32,
                    d_w_norm.as_ptr() as *const f32,
                    d_hn.as_ptr() as *mut f32,
                    d_q8.as_ptr() as *mut std::ffi::c_void,
                    r1024,
                    2048,
                    4,
                    1e-6,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let us_p_gdn_q6 = measure(&stream, 30, || {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    d_w_qkv.as_ptr(),
                    d_o_qkv.as_ptr() as *mut f32,
                    8192,
                    d_w_gate.as_ptr(),
                    d_o_gate.as_ptr() as *mut f32,
                    4096,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    32,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    d_q8.as_ptr(),
                    r1024,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let us_p_qsa_q6 = measure(&stream, 30, || {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                    d_w_qkv.as_ptr(),
                    d_o_qkv.as_ptr() as *mut f32,
                    8192,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    512,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    512,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    512,
                    d_w_tiny.as_ptr(),
                    d_o_tiny.as_ptr() as *mut f32,
                    128,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    d_q8.as_ptr(),
                    r1024,
                    2048,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let us_p_gdn_rec = {
            let mut d_ssm = DeviceBuf::alloc(32 * 128 * 128 * 4).unwrap();
            let mut d_ab = DeviceBuf::alloc(1024 * 32 * 4).unwrap();
            let mut d_a = DeviceBuf::alloc(32 * 4).unwrap();
            d_ssm.zero_async(&stream).unwrap();
            d_ab.zero_async(&stream).unwrap();
            d_a.zero_async(&stream).unwrap();
            measure(&stream, 30, || {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_recurrence_f32(
                        d_o_qkv.as_ptr() as *const f32,
                        d_ab.as_ptr() as *const f32,
                        d_ab.as_ptr() as *const f32,
                        d_a.as_ptr() as *const f32,
                        d_a.as_ptr() as *const f32,
                        d_ssm.as_ptr() as *mut f32,
                        d_o_gate.as_ptr() as *mut f32,
                        r1024,
                        16,
                        32,
                        128,
                        stream.raw(),
                    )
                })
                .unwrap();
            })
        };
        eprintln!("  Prefill r=1024: hc_inj_norm={us_p_hc_inj:6.1}us (x144={:.1}ms) | gdn_q6={us_p_gdn_q6:6.1}us (x54={:.1}ms) | qsa_q6={us_p_qsa_q6:6.1}us (x18={:.1}ms) | gdn_rec={us_p_gdn_rec:6.1}us (x54={:.1}ms)",
            us_p_hc_inj * 144.0 / 1000.0, us_p_gdn_q6 * 54.0 / 1000.0, us_p_qsa_q6 * 18.0 / 1000.0, us_p_gdn_rec * 54.0 / 1000.0);

        // Full 248,320 vocab LM head (rows=7 draft & rows=8 verify) + argmax_rows + qdf2_top16
        {
            let vocab = 248_320usize;
            let mut d_lm = DeviceBuf::alloc(vocab * 2048 + vocab * 64 * 2).unwrap(); // 540 MiB
            let mut d_logits = DeviceBuf::alloc(8 * vocab * 4).unwrap();
            let mut d_arg = DeviceBuf::alloc(8 * 4).unwrap();
            let mut d_top_scr = DeviceBuf::alloc(8 * 256 * 17 * 8).unwrap();
            let mut d_cand = DeviceBuf::alloc(8 * 32 * 4).unwrap();
            let mut d_tlse = DeviceBuf::alloc(8 * 16 * 4).unwrap();
            d_lm.zero_async(&stream).unwrap();
            d_logits.zero_async(&stream).unwrap();
            d_arg.zero_async(&stream).unwrap();
            d_top_scr.zero_async(&stream).unwrap();
            d_cand.zero_async(&stream).unwrap();
            d_tlse.zero_async(&stream).unwrap();
            let us_lm7 = measure(&stream, 20, || {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_lm.as_ptr(),
                        d_q8.as_ptr(),
                        d_logits.as_ptr() as *mut f32,
                        7,
                        vocab as i32,
                        2048,
                        stream.raw(),
                    )
                })
                .unwrap();
            });
            let us_lm8 = measure(&stream, 20, || {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        d_lm.as_ptr(),
                        d_q8.as_ptr(),
                        d_logits.as_ptr() as *mut f32,
                        8,
                        vocab as i32,
                        2048,
                        stream.raw(),
                    )
                })
                .unwrap();
            });
            let us_argmax8 = measure(&stream, 50, || {
                check(unsafe {
                    ffi::barbatos_argmax_rows_f32(
                        d_logits.as_ptr() as *const f32,
                        d_arg.as_ptr() as *mut i32,
                        8,
                        vocab as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            });
            let us_top16_7 = measure(&stream, 50, || {
                check(unsafe {
                    ffi::barbatos_qdf2_top16(
                        d_logits.as_ptr() as *const f32,
                        7,
                        vocab as i32,
                        0.0,
                        d_top_scr.as_ptr() as *mut std::ffi::c_void,
                        d_cand.as_ptr() as *mut i32,
                        d_tlse.as_ptr() as *mut f32,
                        stream.raw(),
                    )
                })
                .unwrap();
            });
            eprintln!("  LM_HEAD 248320x2048: r=7={us_lm7:6.1}us + top16={us_top16_7:5.1}us | r=8={us_lm8:6.1}us + argmax={us_argmax8:5.1}us | SUM={:.2}ms",
                (us_lm7 + us_top16_7 + us_lm8 + us_argmax8) / 1000.0);
        }

        // Cold-HBM NVFP4 MoE r=8 (256 unique experts = 452 MiB >> 128 MiB L2, rotating 4 sets of 64 experts!)
        {
            let n_embd = 2048usize;
            let n_ff = 512usize;
            let k = 8usize;
            let n_exp = 256usize;
            let gu_row_bytes = (n_embd / 64) * 36;
            let d_row_bytes = (n_ff / 64) * 36;
            let tail_off = 2 * n_ff * gu_row_bytes + n_embd * d_row_bytes;
            let blob_bytes = (tail_off + 16 + 255) & !255;
            let mut big = DeviceBuf::alloc(n_exp * blob_bytes).unwrap(); // 452 MiB
            big.zero_async(&stream).unwrap();
            let ptrs_h: Vec<u64> = (0..n_exp)
                .map(|e| (big.as_ptr() as u64) + (e * blob_bytes) as u64)
                .collect();
            let mut ptrs_d = DeviceBuf::alloc(n_exp * 8).unwrap();
            ptrs_d
                .copy_from_host_async(
                    unsafe { std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, n_exp * 8) },
                    &stream,
                )
                .unwrap();
            let mut d_ids_sets = Vec::new();
            for s in 0..4i32 {
                let ids_h: Vec<i32> = (0..64i32).map(|i| (s * 64 + i) % 256).collect();
                let mut d_ids = DeviceBuf::alloc(64 * 4).unwrap();
                d_ids
                    .copy_from_host_async(
                        unsafe { std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, 64 * 4) },
                        &stream,
                    )
                    .unwrap();
                d_ids_sets.push(d_ids);
            }
            let wts_h = vec![0.125f32; 64];
            let mut d_wts = DeviceBuf::alloc(64 * 4).unwrap();
            d_wts
                .copy_from_host_async(
                    unsafe { std::slice::from_raw_parts(wts_h.as_ptr() as *const u8, 64 * 4) },
                    &stream,
                )
                .unwrap();
            let mut d_gu = DeviceBuf::alloc(8 * k * n_ff * 4).unwrap();
            let mut d_aux = DeviceBuf::alloc(8 * 1024 * 1024).unwrap();
            d_gu.zero_async(&stream).unwrap();
            d_aux.zero_async(&stream).unwrap();
            let mut rot = 0usize;
            let us_moe_cold = measure(&stream, 40, || {
                let ids = &d_ids_sets[rot & 3];
                rot += 1;
                check(unsafe {
                    ffi::barbatos_moe_forward_overlay(
                        d_bi.as_ptr() as *const f32,
                        ids.as_ptr() as *const i32,
                        d_wts.as_ptr() as *const f32,
                        ptrs_d.as_ptr() as *const u64,
                        d_gu.as_ptr() as *mut f32,
                        d_bo.as_ptr() as *mut f32,
                        d_aux.as_ptr() as *mut std::ffi::c_void,
                        8,
                        n_embd as i32,
                        n_ff as i32,
                        k as i32,
                        40,
                        0.0,
                        0.0,
                        stream.raw(),
                    )
                })
                .unwrap();
            });
            eprintln!("  TRUE COLD-HBM NVFP4 MoE r=8 (452MiB ring, 64 experts): {us_moe_cold:6.1}us ({:.0} GB/s) -> x72 = {:5.2}ms",
                (64.0 * blob_bytes as f64) / (us_moe_cold * 1e3), us_moe_cold * 72.0 / 1000.0);
        }

        // True Cold-HBM Q8_0 SoA GEMM r=8 (16x GDN q6 = 430 MiB ring >> 128 MiB L2) & HC (64x = 272 MiB ring)
        {
            let ring = 16usize;
            let qkv_b = 8192 * 2048 + 8192 * 64 * 2;
            let gate_b = 4096 * 2048 + 4096 * 64 * 2;
            let mut d_qkv_ring = DeviceBuf::alloc(ring * qkv_b).unwrap();
            let mut d_gate_ring = DeviceBuf::alloc(ring * gate_b).unwrap();
            d_qkv_ring.zero_async(&stream).unwrap();
            d_gate_ring.zero_async(&stream).unwrap();
            let mut rot = 0usize;
            let us_q6_cold = measure(&stream, 48, || {
                let idx = rot % ring;
                rot += 1;
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                        (d_qkv_ring.as_ptr() as *const u8).add(idx * qkv_b) as *const c_void,
                        d_o_qkv.as_ptr() as *mut f32,
                        8192,
                        (d_gate_ring.as_ptr() as *const u8).add(idx * gate_b) as *const c_void,
                        d_o_gate.as_ptr() as *mut f32,
                        4096,
                        d_w_tiny.as_ptr(),
                        d_o_tiny.as_ptr() as *mut f32,
                        32,
                        d_w_tiny.as_ptr(),
                        d_o_tiny.as_ptr() as *mut f32,
                        32,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        d_q8.as_ptr(),
                        r8,
                        2048,
                        stream.raw(),
                    )
                })
                .unwrap();
            });
            eprintln!("  TRUE COLD-HBM GDN q6 r=8 (430MiB ring): {us_q6_cold:6.1}us ({:.0} GB/s) -> x54+18qsa = {:5.2}ms",
                ((qkv_b + gate_b) as f64) / (us_q6_cold * 1e3), us_q6_cold * 69.0 / 1000.0);
        }
        {
            let ring = 64usize;
            let down_b = 256 * 8192 + 256 * 256 * 2;
            let up_b = 8192 * 256 + 8192 * 8 * 2;
            let mut d_dr = DeviceBuf::alloc(ring * down_b).unwrap();
            let mut d_ur = DeviceBuf::alloc(ring * up_b).unwrap();
            d_dr.zero_async(&stream).unwrap();
            d_ur.zero_async(&stream).unwrap();
            let mut rot = 0usize;
            let us_hc_d_cold = measure(&stream, 64, || {
                let idx = rot % ring;
                rot += 1;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                        (d_dr.as_ptr() as *const u8).add(idx * down_b) as *const c_void,
                        d_w_hc_inj.as_ptr() as *const u16,
                        d_q8.as_ptr(),
                        d_hn.as_ptr() as *const f32,
                        d_z.as_ptr() as *mut f32,
                        d_inj.as_ptr() as *mut f32,
                        r8,
                        256,
                        8192,
                        4,
                        stream.raw(),
                    )
                })
                .unwrap();
            });
            rot = 0;
            let us_hc_u_cold = measure(&stream, 64, || {
                let idx = rot % ring;
                rot += 1;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                        (d_ur.as_ptr() as *const u8).add(idx * up_b) as *const c_void,
                        d_z.as_ptr() as *const f32,
                        d_hn.as_ptr() as *const f32,
                        d_bi.as_ptr() as *mut f32,
                        d_q8.as_ptr() as *mut std::ffi::c_void,
                        r8,
                        2048,
                        256,
                        stream.raw(),
                    )
                })
                .unwrap();
            });
            eprintln!("  TRUE COLD-HBM HC r=8 (272MiB ring): down={us_hc_d_cold:5.1}us + up={us_hc_u_cold:5.1}us + inj={us_hc_inj:4.1}us -> x145 = {:5.2}ms",
                (us_hc_d_cold + us_hc_u_cold + us_hc_inj) * 145.0 / 1000.0);
        }
    }

    #[test]
    fn cuda_q8_0_soa_shexp_fused_multi_parity_and_bench() {
        if device_count().unwrap_or(0) == 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        let h_dim = 2048usize;
        let n_ff = 512usize;
        let mut rng: u64 = 0xfeed_face_cafe_beef;
        let next_u32 = |st: &mut u64| -> u32 {
            *st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*st >> 32) as u32
        };
        let next_f = |st: &mut u64| -> f32 {
            ((next_u32(st) >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.8
        };
        let make_soa = |out_d: usize, in_d: usize, st: &mut u64| -> DeviceBuf {
            let nb = in_d / 32;
            let mut h = vec![0u8; out_d * in_d + out_d * nb * 2];
            for v in h[..out_d * in_d].iter_mut() {
                *v = ((next_u32(st) & 0x7F) as i8 - 64) as u8;
            }
            let ds_off = out_d * in_d;
            let scale_f16: u16 = 0x2900; // ~0.008 in fp16
            for i in 0..(out_d * nb) {
                h[ds_off + i * 2..ds_off + i * 2 + 2].copy_from_slice(&scale_f16.to_le_bytes());
            }
            let mut d = DeviceBuf::alloc(h.len()).unwrap();
            d.copy_from_host_async(&h, &stream).unwrap();
            d
        };

        let d_wg = make_soa(n_ff, h_dim, &mut rng);
        let d_wu = make_soa(n_ff, h_dim, &mut rng);
        let d_wd = make_soa(h_dim, n_ff, &mut rng);
        let gate_inp_h: Vec<u16> = (0..h_dim)
            .map(|_| (next_f(&mut rng).to_bits() >> 16) as u16)
            .collect();
        let mut d_gi = DeviceBuf::alloc(h_dim * 2).unwrap();
        d_gi.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(gate_inp_h.as_ptr() as *const u8, h_dim * 2) },
            &stream,
        )
        .unwrap();

        let mut d_q8 = DeviceBuf::alloc(16 * (h_dim / 32) * 48).unwrap();
        let mut d_sh = DeviceBuf::alloc(16 * n_ff * 4).unwrap();
        let mut d_so = DeviceBuf::alloc(16 * h_dim * 4).unwrap();
        let mut d_sig = DeviceBuf::alloc(16 * 4).unwrap();
        let mut d_q8_h = DeviceBuf::alloc(16 * (n_ff / 32) * 48).unwrap();

        for &rows in &[2usize, 5, 8, 9, 12, 16] {
            let x_h: Vec<f32> = (0..rows * h_dim).map(|_| next_f(&mut rng)).collect();
            let base_h: Vec<f32> = (0..rows * h_dim).map(|_| next_f(&mut rng)).collect();
            let mut d_x = DeviceBuf::alloc(x_h.len() * 4).unwrap();
            let mut d_out_fused = DeviceBuf::alloc(base_h.len() * 4).unwrap();
            let mut d_out_ref = DeviceBuf::alloc(base_h.len() * 4).unwrap();
            d_x.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) },
                &stream,
            )
            .unwrap();
            d_out_fused
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(base_h.as_ptr() as *const u8, base_h.len() * 4)
                    },
                    &stream,
                )
                .unwrap();
            d_out_ref
                .copy_from_host_async(
                    unsafe {
                        std::slice::from_raw_parts(base_h.as_ptr() as *const u8, base_h.len() * 4)
                    },
                    &stream,
                )
                .unwrap();

            // Pre-quantize input x once (same as executor after hc_up_q8)
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_x.as_ptr() as *const f32,
                    d_q8.as_mut_ptr(),
                    rows as i32,
                    h_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();

            // Reference 5-launch path
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    d_wg.as_ptr(),
                    d_wu.as_ptr(),
                    d_q8.as_ptr(),
                    d_sh.as_mut_ptr() as *mut f32,
                    rows as i32,
                    n_ff as i32,
                    h_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_sh.as_ptr() as *const f32,
                    d_q8_h.as_mut_ptr(),
                    rows as i32,
                    n_ff as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_wd.as_ptr(),
                    d_q8_h.as_ptr(),
                    d_so.as_mut_ptr() as *mut f32,
                    rows as i32,
                    h_dim as i32,
                    n_ff as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    d_gi.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_sig.as_mut_ptr() as *mut f32,
                    rows as i32,
                    1,
                    h_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_shared_expert_gate_add_f32(
                    d_out_ref.as_mut_ptr() as *mut f32,
                    d_so.as_ptr() as *const f32,
                    d_sig.as_ptr() as *const f32,
                    rows as i32,
                    h_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();

            // New 2-launch fused path
            check(unsafe {
                ffi::barbatos_q8_0_soa_shexp_fused_multi_f32(
                    d_wg.as_ptr(),
                    d_wu.as_ptr(),
                    d_wd.as_ptr(),
                    d_gi.as_ptr() as *const u16,
                    d_q8.as_ptr(),
                    d_x.as_ptr() as *const f32,
                    d_sh.as_mut_ptr(),
                    d_sig.as_mut_ptr() as *mut f32,
                    d_out_fused.as_mut_ptr() as *mut f32,
                    rows as i32,
                    h_dim as i32,
                    n_ff as i32,
                    h_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();

            let mut hf = vec![0.0f32; rows * h_dim];
            let mut hr = vec![0.0f32; rows * h_dim];
            unsafe {
                d_out_fused
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(hf.as_mut_ptr() as *mut u8, hf.len() * 4),
                        &stream,
                    )
                    .unwrap();
                d_out_ref
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(hr.as_mut_ptr() as *mut u8, hr.len() * 4),
                        &stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            let max_abs = hr.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let max_err = hf
                .iter()
                .zip(hr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs > 1e-3 && max_err < 1e-3 * max_abs.max(1.0),
                "shexp_fused_multi rows={rows} max_err={max_err} max_abs={max_abs}"
            );
            eprintln!(
                "PARITY shexp_fused_multi rows={rows}: max_err={max_err:.6} / max_abs={max_abs:.4}"
            );
        }
    }

    #[test]
    #[ignore = "heavy GPU microbenchmark (>1.8 GiB VRAM)"]
    fn cuda_q8_0_soa_shexp_fused_multi_bench() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let h_dim = 2048usize;
        let n_ff = 512usize;
        let mut d_wg = DeviceBuf::alloc(n_ff * h_dim + n_ff * (h_dim / 32) * 2).unwrap();
        let mut d_wu = DeviceBuf::alloc(n_ff * h_dim + n_ff * (h_dim / 32) * 2).unwrap();
        let mut d_wd = DeviceBuf::alloc(h_dim * n_ff + h_dim * (n_ff / 32) * 2).unwrap();
        let mut d_gi = DeviceBuf::alloc(h_dim * 2).unwrap();
        let mut d_q8 = DeviceBuf::alloc(8 * (h_dim / 32) * 48).unwrap();
        let mut d_sh = DeviceBuf::alloc(8 * n_ff * 4).unwrap();
        let mut d_so = DeviceBuf::alloc(8 * h_dim * 4).unwrap();
        let mut d_sig = DeviceBuf::alloc(8 * 4).unwrap();
        let mut d_q8_h = DeviceBuf::alloc(8 * (n_ff / 32) * 48).unwrap();
        let mut d_x = DeviceBuf::alloc(8 * h_dim * 4).unwrap();
        let mut d_out_fused = DeviceBuf::alloc(8 * h_dim * 4).unwrap();
        let mut d_out_ref = DeviceBuf::alloc(8 * h_dim * 4).unwrap();
        for b in [
            &mut d_wg,
            &mut d_wu,
            &mut d_wd,
            &mut d_gi,
            &mut d_q8,
            &mut d_sh,
            &mut d_so,
            &mut d_sig,
            &mut d_q8_h,
            &mut d_x,
            &mut d_out_fused,
            &mut d_out_ref,
        ] {
            b.zero_async(&stream).unwrap();
        }
        stream.sync().unwrap();

        fn meas<F: FnMut()>(s: &CudaStream, n: usize, mut f: F) -> f64 {
            for _ in 0..8 {
                f();
            }
            s.sync().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                f();
            }
            s.sync().unwrap();
            t0.elapsed().as_secs_f64() * 1e6 / n as f64
        }
        let us_5 = meas(&stream, 100, || {
            check(unsafe {
                ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                    d_wg.as_ptr(),
                    d_wu.as_ptr(),
                    d_q8.as_ptr(),
                    d_sh.as_mut_ptr() as *mut f32,
                    8,
                    n_ff as i32,
                    h_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    d_sh.as_ptr() as *const f32,
                    d_q8_h.as_mut_ptr(),
                    8,
                    n_ff as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    d_wd.as_ptr(),
                    d_q8_h.as_ptr(),
                    d_so.as_mut_ptr() as *mut f32,
                    8,
                    h_dim as i32,
                    n_ff as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    d_gi.as_ptr() as *const u16,
                    d_x.as_ptr() as *const f32,
                    d_sig.as_mut_ptr() as *mut f32,
                    8,
                    1,
                    h_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_shared_expert_gate_add_f32(
                    d_out_ref.as_mut_ptr() as *mut f32,
                    d_so.as_ptr() as *const f32,
                    d_sig.as_ptr() as *const f32,
                    8,
                    h_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        let us_2 = meas(&stream, 100, || {
            check(unsafe {
                ffi::barbatos_q8_0_soa_shexp_fused_multi_f32(
                    d_wg.as_ptr(),
                    d_wu.as_ptr(),
                    d_wd.as_ptr(),
                    d_gi.as_ptr() as *const u16,
                    d_q8.as_ptr(),
                    d_x.as_ptr() as *const f32,
                    d_sh.as_mut_ptr(),
                    d_sig.as_mut_ptr() as *mut f32,
                    d_out_fused.as_mut_ptr() as *mut f32,
                    8,
                    h_dim as i32,
                    n_ff as i32,
                    h_dim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        });
        eprintln!("BENCH shexp r=8 (x72/step): 5-launch={us_5:.2}us ({:.2}ms) vs 2-launch fused={us_2:.2}us ({:.2}ms) -> {:.2}x",
            us_5 * 72.0 / 1000.0, us_2 * 72.0 / 1000.0, us_5 / us_2);
    }

    #[test]
    fn cuda_apply_penalties_f32_parity() {
        if device_count().unwrap_or(0) == 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let vocab = 1024usize;
        let rows = 2usize;
        let mut logits_h = vec![-2.0f32; rows * vocab];
        // Row 0: token 10 = +4.0 (count=2), token 11 = -3.0 (count=1), token 12 = +3.5 (unseen)
        logits_h[10] = 4.0;
        logits_h[11] = -3.0;
        logits_h[12] = 3.5;
        // Row 1: neutral penalties -> unchanged
        logits_h[vocab + 10] = 4.0;

        let mut d_logits = DeviceBuf::alloc(logits_h.len() * 4).unwrap();
        d_logits
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(logits_h.as_ptr() as *const u8, logits_h.len() * 4)
                },
                &stream,
            )
            .unwrap();
        let descs_h = [
            BarbatosLogitPenaltyDesc {
                presence_penalty: 1.0,
                frequency_penalty: 0.25,
                repetition_penalty: 2.0,
                n_entries: 2,
                entry_offset: 0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
            BarbatosLogitPenaltyDesc::default(),
        ];
        let ids_h = [10i32, 11i32];
        let cnts_h = [2u16, 1u16];
        let mut d_descs = DeviceBuf::alloc(std::mem::size_of_val(&descs_h)).unwrap();
        let mut d_ids = DeviceBuf::alloc(std::mem::size_of_val(&ids_h)).unwrap();
        let mut d_cnts = DeviceBuf::alloc(std::mem::size_of_val(&cnts_h)).unwrap();
        unsafe {
            d_descs
                .copy_from_host_async(
                    std::slice::from_raw_parts(
                        descs_h.as_ptr() as *const u8,
                        std::mem::size_of_val(&descs_h),
                    ),
                    &stream,
                )
                .unwrap();
            d_ids
                .copy_from_host_async(
                    std::slice::from_raw_parts(
                        ids_h.as_ptr() as *const u8,
                        std::mem::size_of_val(&ids_h),
                    ),
                    &stream,
                )
                .unwrap();
            d_cnts
                .copy_from_host_async(
                    std::slice::from_raw_parts(
                        cnts_h.as_ptr() as *const u8,
                        std::mem::size_of_val(&cnts_h),
                    ),
                    &stream,
                )
                .unwrap();
        }
        check(unsafe {
            ffi::barbatos_apply_penalties_f32(
                d_logits.as_mut_ptr() as *mut f32,
                rows as i32,
                vocab as i32,
                d_descs.as_ptr(),
                d_ids.as_ptr() as *const i32,
                d_cnts.as_ptr() as *const u16,
                stream.raw(),
            )
        })
        .unwrap();
        let mut out_h = vec![0.0f32; rows * vocab];
        unsafe {
            d_logits
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(out_h.as_mut_ptr() as *mut u8, out_h.len() * 4),
                    &stream,
                )
                .unwrap();
        }
        stream.sync().unwrap();
        // Row 0, tok 10: (4.0 / 2.0) - 1.0 - 0.25*2 = 0.5
        assert!((out_h[10] - 0.5).abs() < 1e-5, "tok 10 got {}", out_h[10]);
        // Row 0, tok 11: (-3.0 * 2.0) - 1.0 - 0.25*1 = -7.25
        assert!(
            (out_h[11] - (-7.25)).abs() < 1e-5,
            "tok 11 got {}",
            out_h[11]
        );
        // Row 0, tok 12: untouched -> 3.5 (now beats tok 10!)
        assert!((out_h[12] - 3.5).abs() < 1e-5, "tok 12 got {}", out_h[12]);
        // Row 1, tok 10: neutral desc -> untouched 4.0
        assert!(
            (out_h[vocab + 10] - 4.0).abs() < 1e-5,
            "row 1 tok 10 got {}",
            out_h[vocab + 10]
        );
    }

    #[test]
    fn cuda_sample_topkp_and_batch_gdn_parity() {
        if device_count().unwrap_or(0) == 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        // 1. Hardware parity for barbatos_sample_topkp_f32 (greedy, top_k=5, top_p=0.5, mixed per-row)
        #[repr(C, align(16))]
        #[derive(Clone, Copy)]
        struct TopKpParams {
            inv_temp: f32,
            min_p: f32,
            top_p: f32,
            top_k: i32,
            seed: u64,
            per_row: u32,
            pad: u32,
        }
        let vocab = 65_536usize;
        let rows = 4usize;
        let mut logits_h = vec![-20.0f32; rows * vocab];
        for r in 0..rows {
            // Put 10 known high logits per row
            for j in 0..10 {
                logits_h[r * vocab + 1000 + r * 100 + j] = 10.0 - j as f32 * 0.5;
            }
        }
        let mut d_logits = DeviceBuf::alloc(logits_h.len() * 4).unwrap();
        d_logits
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(logits_h.as_ptr() as *const u8, logits_h.len() * 4)
                },
                &stream,
            )
            .unwrap();
        let mut d_out = DeviceBuf::alloc(rows * 4).unwrap();
        let params_h = [
            TopKpParams {
                inv_temp: 0.0,
                min_p: 0.05,
                top_p: 0.95,
                top_k: 20,
                seed: 1,
                per_row: 1,
                pad: 0,
            }, // row 0: greedy -> 1000
            TopKpParams {
                inv_temp: 1.0 / 0.6,
                min_p: 0.05,
                top_p: 0.95,
                top_k: 3,
                seed: 42,
                per_row: 1,
                pad: 0,
            }, // row 1: top_k=3 -> in 1100..1103
            TopKpParams {
                inv_temp: 1.0 / 0.7,
                min_p: 0.05,
                top_p: 0.10,
                top_k: 20,
                seed: 99,
                per_row: 1,
                pad: 0,
            }, // row 2: top_p=0.10 -> top1 = 1200
            TopKpParams {
                inv_temp: 1.0 / 0.8,
                min_p: 0.05,
                top_p: 0.95,
                top_k: 20,
                seed: 123,
                per_row: 1,
                pad: 0,
            }, // row 3: in 1300..1310
        ];
        let mut d_params = DeviceBuf::alloc(std::mem::size_of_val(&params_h)).unwrap();
        d_params
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(
                        params_h.as_ptr() as *const u8,
                        std::mem::size_of_val(&params_h),
                    )
                },
                &stream,
            )
            .unwrap();
        check(unsafe {
            ffi::barbatos_sample_topkp_f32(
                d_logits.as_ptr() as *const f32,
                d_out.as_mut_ptr() as *mut i32,
                rows as i32,
                vocab as i32,
                d_params.as_ptr(),
                stream.raw(),
            )
        })
        .unwrap();
        let mut out_ids = [0i32; 4];
        unsafe {
            d_out
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(out_ids.as_mut_ptr() as *mut u8, 16),
                    &stream,
                )
                .unwrap();
        }
        stream.sync().unwrap();
        assert_eq!(out_ids[0], 1000, "greedy row 0");
        assert!(
            (1100..1103).contains(&out_ids[1]),
            "top_k=3 row 1 got {}",
            out_ids[1]
        );
        assert_eq!(out_ids[2], 1200, "top_p=0.10 row 2 got {}", out_ids[2]);
        assert!(
            (1300..1310).contains(&out_ids[3]),
            "sampled row 3 got {}",
            out_ids[3]
        );

        // 2. Exact hardware parity for batched GDN conv1d+SiLU & GDN recurrence across B=4 independent slots!
        let batch = 4usize;
        let nk = 16usize;
        let nv = 32usize;
        let hd = 128usize;
        let cdim = (nk * 2 + nv) * hd; // 8192
        let mut rng: u64 = 0x55aa_1234_9876_fedc;
        let mut next_f = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 0.5
        };
        let qkv_h: Vec<f32> = (0..batch * cdim).map(|_| next_f()).collect();
        let cw_h: Vec<f32> = (0..cdim * 4).map(|_| next_f()).collect();
        let alpha_h: Vec<f32> = (0..batch * nv).map(|_| next_f()).collect();
        let beta_h: Vec<f32> = (0..batch * nv).map(|_| next_f()).collect();
        let a_h: Vec<f32> = (0..nv).map(|_| -0.1 - next_f().abs()).collect();
        let dt_h: Vec<f32> = (0..nv).map(|_| next_f()).collect();

        let mut d_qkv = DeviceBuf::alloc(qkv_h.len() * 4).unwrap();
        let mut d_cw = DeviceBuf::alloc(cw_h.len() * 4).unwrap();
        let mut d_alpha = DeviceBuf::alloc(alpha_h.len() * 4).unwrap();
        let mut d_beta = DeviceBuf::alloc(beta_h.len() * 4).unwrap();
        let mut d_a = DeviceBuf::alloc(a_h.len() * 4).unwrap();
        let mut d_dt = DeviceBuf::alloc(dt_h.len() * 4).unwrap();
        d_qkv
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(qkv_h.as_ptr() as *const u8, qkv_h.len() * 4) },
                &stream,
            )
            .unwrap();
        d_cw.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(cw_h.as_ptr() as *const u8, cw_h.len() * 4) },
            &stream,
        )
        .unwrap();
        d_alpha
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(alpha_h.as_ptr() as *const u8, alpha_h.len() * 4)
                },
                &stream,
            )
            .unwrap();
        d_beta
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(beta_h.as_ptr() as *const u8, beta_h.len() * 4)
                },
                &stream,
            )
            .unwrap();
        d_a.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(a_h.as_ptr() as *const u8, a_h.len() * 4) },
            &stream,
        )
        .unwrap();
        d_dt.copy_from_host_async(
            unsafe { std::slice::from_raw_parts(dt_h.as_ptr() as *const u8, dt_h.len() * 4) },
            &stream,
        )
        .unwrap();

        let mut conv_batch = Vec::new();
        let mut conv_ref = Vec::new();
        let mut ssm_batch = Vec::new();
        let mut ssm_ref = Vec::new();
        let mut conv_ptrs_h = Vec::new();
        let mut ssm_ptrs_h = Vec::new();
        for _ in 0..batch {
            let cs: Vec<f32> = (0..cdim * 3).map(|_| next_f()).collect();
            let ss: Vec<f32> = (0..nv * hd * hd).map(|_| next_f() * 0.1).collect();
            let mut db_c = DeviceBuf::alloc(cs.len() * 4).unwrap();
            let mut dr_c = DeviceBuf::alloc(cs.len() * 4).unwrap();
            let mut db_s = DeviceBuf::alloc(ss.len() * 4).unwrap();
            let mut dr_s = DeviceBuf::alloc(ss.len() * 4).unwrap();
            db_c.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(cs.as_ptr() as *const u8, cs.len() * 4) },
                &stream,
            )
            .unwrap();
            dr_c.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(cs.as_ptr() as *const u8, cs.len() * 4) },
                &stream,
            )
            .unwrap();
            db_s.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(ss.as_ptr() as *const u8, ss.len() * 4) },
                &stream,
            )
            .unwrap();
            dr_s.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(ss.as_ptr() as *const u8, ss.len() * 4) },
                &stream,
            )
            .unwrap();
            conv_ptrs_h.push(db_c.as_ptr() as u64);
            ssm_ptrs_h.push(db_s.as_ptr() as u64);
            conv_batch.push(db_c);
            conv_ref.push(dr_c);
            ssm_batch.push(db_s);
            ssm_ref.push(dr_s);
        }
        let mut d_conv_ptrs = DeviceBuf::alloc(batch * 8).unwrap();
        let mut d_ssm_ptrs = DeviceBuf::alloc(batch * 8).unwrap();
        d_conv_ptrs
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(conv_ptrs_h.as_ptr() as *const u8, batch * 8) },
                &stream,
            )
            .unwrap();
        d_ssm_ptrs
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(ssm_ptrs_h.as_ptr() as *const u8, batch * 8) },
                &stream,
            )
            .unwrap();

        let mut d_silu_b = DeviceBuf::alloc(batch * cdim * 4).unwrap();
        let mut d_silu_r = DeviceBuf::alloc(batch * cdim * 4).unwrap();
        let mut d_out_b = DeviceBuf::alloc(batch * nv * hd * 4).unwrap();
        let mut d_out_r = DeviceBuf::alloc(batch * nv * hd * 4).unwrap();

        // Batched 2-launch path
        check(unsafe {
            ffi::barbatos_qwen4_gdn_conv1d_silu_batch_f32(
                d_qkv.as_ptr() as *const f32,
                d_cw.as_ptr() as *const f32,
                d_conv_ptrs.as_ptr() as *const u64,
                d_silu_b.as_mut_ptr() as *mut f32,
                batch as i32,
                cdim as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_recurrence_batch_f32(
                d_silu_b.as_ptr() as *const f32,
                d_alpha.as_ptr() as *const f32,
                d_beta.as_ptr() as *const f32,
                d_a.as_ptr() as *const f32,
                d_dt.as_ptr() as *const f32,
                d_ssm_ptrs.as_ptr() as *const u64,
                d_out_b.as_mut_ptr() as *mut f32,
                batch as i32,
                nk as i32,
                nv as i32,
                hd as i32,
                stream.raw(),
            )
        })
        .unwrap();

        // Reference per-slot 1-row calls
        for b in 0..batch {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                    (d_qkv.as_ptr() as *const f32).add(b * cdim),
                    d_cw.as_ptr() as *const f32,
                    conv_ref[b].as_mut_ptr() as *mut f32,
                    (d_silu_r.as_mut_ptr() as *mut f32).add(b * cdim),
                    1,
                    cdim as i32,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_gdn_recurrence_f32(
                    (d_silu_r.as_ptr() as *const f32).add(b * cdim),
                    (d_alpha.as_ptr() as *const f32).add(b * nv),
                    (d_beta.as_ptr() as *const f32).add(b * nv),
                    d_a.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    ssm_ref[b].as_mut_ptr() as *mut f32,
                    (d_out_r.as_mut_ptr() as *mut f32).add(b * nv * hd),
                    1,
                    nk as i32,
                    nv as i32,
                    hd as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        let mut hb = vec![0.0f32; batch * nv * hd];
        let mut hr = vec![0.0f32; batch * nv * hd];
        unsafe {
            d_out_b
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(hb.as_mut_ptr() as *mut u8, hb.len() * 4),
                    &stream,
                )
                .unwrap();
            d_out_r
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(hr.as_mut_ptr() as *mut u8, hr.len() * 4),
                    &stream,
                )
                .unwrap();
        }
        stream.sync().unwrap();
        let max_err = hb
            .iter()
            .zip(hr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "batch GDN max_err={max_err}");
        eprintln!("PARITY sample_topkp + batch_gdn (B=4): max_err={max_err:.8}");
    }

    #[test]
    fn cuda_qwen4_gdn_batch_spec_verify_commit_parity() {
        if device_count().unwrap_or(0) == 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();
        let batch = 4usize;
        let k_steps = 4usize;
        let n_lin = 3usize;
        let nk = 16usize;
        let nv = 32usize;
        let hd = 128usize;
        let cdim = (nk * 2 + nv) * hd;
        let conv_elems = cdim * 3;
        let ssm_elems = nv * hd * hd;
        let log_row_stride = (nk + nv) * hd + 2 * nv;
        let keep_lens: [i32; 4] = [1, 2, 3, 4];

        let mut st = 0xfeed_cafe_1234_5678u64;
        let mut next_f = |scale: f32| -> f32 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((st >> 33) as i32 as f32) / (i32::MAX as f32)) * scale
        };

        let h_qkv: Vec<f32> = (0..batch * k_steps * cdim).map(|_| next_f(0.4)).collect();
        let h_cw: Vec<f32> = (0..cdim * 4).map(|_| next_f(0.25)).collect();
        let h_alpha: Vec<f32> = (0..batch * k_steps * nv).map(|_| next_f(0.8)).collect();
        let h_beta: Vec<f32> = (0..batch * k_steps * nv).map(|_| next_f(1.2)).collect();
        let h_a: Vec<f32> = (0..nv).map(|_| -0.15 - next_f(0.1).abs()).collect();
        let h_dt: Vec<f32> = (0..nv).map(|_| next_f(0.5)).collect();

        let upload = |v: &[f32]| -> DeviceBuf {
            let mut d = DeviceBuf::alloc(v.len() * 4).unwrap();
            d.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) },
                &stream,
            )
            .unwrap();
            d
        };
        let d_qkv = upload(&h_qkv);
        let d_cw = upload(&h_cw);
        let d_alpha = upload(&h_alpha);
        let d_beta = upload(&h_beta);
        let d_a = upload(&h_a);
        let d_dt = upload(&h_dt);

        // Allocate [n_lin * batch] conv & ssm states for both batched path and reference path
        let mut conv_b = Vec::new();
        let mut conv_r = Vec::new();
        let mut ssm_b = Vec::new();
        let mut ssm_r = Vec::new();
        let mut conv_ptrs_h = Vec::with_capacity(n_lin * batch);
        let mut ssm_ptrs_h = Vec::with_capacity(n_lin * batch);
        for _ in 0..(n_lin * batch) {
            let hc: Vec<f32> = (0..conv_elems).map(|_| next_f(0.3)).collect();
            let hs: Vec<f32> = (0..ssm_elems).map(|_| next_f(0.05)).collect();
            let dc = upload(&hc);
            let dr_c = upload(&hc);
            let ds = upload(&hs);
            let dr_s = upload(&hs);
            conv_ptrs_h.push(dc.as_ptr() as u64);
            ssm_ptrs_h.push(ds.as_ptr() as u64);
            conv_b.push(dc);
            conv_r.push(dr_c);
            ssm_b.push(ds);
            ssm_r.push(dr_s);
        }
        let mut d_conv_ptrs = DeviceBuf::alloc(n_lin * batch * 8).unwrap();
        let mut d_ssm_ptrs = DeviceBuf::alloc(n_lin * batch * 8).unwrap();
        let mut d_keep = DeviceBuf::alloc(batch * 4).unwrap();
        unsafe {
            d_conv_ptrs
                .copy_from_host_async(
                    std::slice::from_raw_parts(
                        conv_ptrs_h.as_ptr() as *const u8,
                        n_lin * batch * 8,
                    ),
                    &stream,
                )
                .unwrap();
            d_ssm_ptrs
                .copy_from_host_async(
                    std::slice::from_raw_parts(ssm_ptrs_h.as_ptr() as *const u8, n_lin * batch * 8),
                    &stream,
                )
                .unwrap();
            d_keep
                .copy_from_host_async(
                    std::slice::from_raw_parts(keep_lens.as_ptr() as *const u8, batch * 4),
                    &stream,
                )
                .unwrap();
        }
        let mut d_conv_snaps =
            DeviceBuf::alloc(n_lin * batch * (k_steps - 1) * conv_elems * 4).unwrap();
        let mut d_log_all = DeviceBuf::alloc(n_lin * batch * k_steps * log_row_stride * 4).unwrap();
        let mut d_silu_b = DeviceBuf::alloc(batch * k_steps * cdim * 4).unwrap();
        let mut d_silu_r = DeviceBuf::alloc(batch * k_steps * cdim * 4).unwrap();
        let mut d_out_b = DeviceBuf::alloc(batch * k_steps * nv * hd * 4).unwrap();
        let mut d_out_r = DeviceBuf::alloc(batch * k_steps * nv * hd * 4).unwrap();

        let mut max_out_err = 0.0f32;
        for lin in 0..n_lin {
            unsafe {
                let cp = (d_conv_ptrs.as_ptr() as *const u64).add(lin * batch);
                let sp = (d_ssm_ptrs.as_ptr() as *const u64).add(lin * batch);
                let cs = (d_conv_snaps.as_mut_ptr() as *mut f32)
                    .add(lin * batch * (k_steps - 1) * conv_elems);
                let lg = (d_log_all.as_mut_ptr() as *mut f32)
                    .add(lin * batch * k_steps * log_row_stride);
                check(ffi::barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
                    d_qkv.as_ptr() as *const f32,
                    d_cw.as_ptr() as *const f32,
                    cp,
                    cs,
                    d_silu_b.as_mut_ptr() as *mut f32,
                    batch as i32,
                    k_steps as i32,
                    cdim as i32,
                    stream.raw(),
                ))
                .unwrap();
                check(ffi::barbatos_qwen4_gdn_recurrence_batch_log_f32(
                    d_silu_b.as_ptr() as *const f32,
                    d_alpha.as_ptr() as *const f32,
                    d_beta.as_ptr() as *const f32,
                    d_a.as_ptr() as *const f32,
                    d_dt.as_ptr() as *const f32,
                    sp,
                    lg,
                    d_out_b.as_mut_ptr() as *mut f32,
                    batch as i32,
                    k_steps as i32,
                    nk as i32,
                    nv as i32,
                    hd as i32,
                    stream.raw(),
                ))
                .unwrap();
            }
            // Compare verify outputs against single-lane k_steps pass on temp copies
            for b in 0..batch {
                let idx = lin * batch + b;
                let mut tmp_c = DeviceBuf::alloc(conv_elems * 4).unwrap();
                let mut tmp_s = DeviceBuf::alloc(ssm_elems * 4).unwrap();
                tmp_c.copy_from_device_async(&conv_r[idx], &stream).unwrap();
                tmp_s.copy_from_device_async(&ssm_r[idx], &stream).unwrap();
                unsafe {
                    check(ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                        (d_qkv.as_ptr() as *const f32).add(b * k_steps * cdim),
                        d_cw.as_ptr() as *const f32,
                        tmp_c.as_mut_ptr() as *mut f32,
                        (d_silu_r.as_mut_ptr() as *mut f32).add(b * k_steps * cdim),
                        k_steps as i32,
                        cdim as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                    check(ffi::barbatos_qwen4_gdn_recurrence_f32(
                        (d_silu_r.as_ptr() as *const f32).add(b * k_steps * cdim),
                        (d_alpha.as_ptr() as *const f32).add(b * k_steps * nv),
                        (d_beta.as_ptr() as *const f32).add(b * k_steps * nv),
                        d_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        tmp_s.as_mut_ptr() as *mut f32,
                        (d_out_r.as_mut_ptr() as *mut f32).add(b * k_steps * nv * hd),
                        k_steps as i32,
                        nk as i32,
                        nv as i32,
                        hd as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                }
            }
            let mut hb = vec![0.0f32; batch * k_steps * nv * hd];
            let mut hr = vec![0.0f32; batch * k_steps * nv * hd];
            unsafe {
                d_out_b
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(hb.as_mut_ptr() as *mut u8, hb.len() * 4),
                        &stream,
                    )
                    .unwrap();
                d_out_r
                    .copy_to_host_async(
                        std::slice::from_raw_parts_mut(hr.as_mut_ptr() as *mut u8, hr.len() * 4),
                        &stream,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            let err = hb
                .iter()
                .zip(hr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            max_out_err = max_out_err.max(err);
        }

        // Now commit/rollback ALL [n_lin * batch] states in 2 GPU launches with heterogeneous keep_lens=[1,2,3,4]!
        check(unsafe {
            ffi::barbatos_qwen4_gdn_commit_batch_all_f32(
                d_ssm_ptrs.as_ptr() as *const u64,
                d_log_all.as_ptr() as *const f32,
                d_keep.as_ptr() as *const i32,
                n_lin as i32,
                batch as i32,
                k_steps as i32,
                nk as i32,
                nv as i32,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_gdn_conv_commit_batch_all_f32(
                d_conv_ptrs.as_ptr() as *const u64,
                d_conv_snaps.as_ptr() as *const f32,
                d_keep.as_ptr() as *const i32,
                n_lin as i32,
                batch as i32,
                k_steps as i32,
                conv_elems as i32,
                stream.raw(),
            )
        })
        .unwrap();

        // Advance reference states by exact keep_lens[b] and compare final SSM + conv states!
        let mut max_ssm_err = 0.0f32;
        let mut max_conv_err = 0.0f32;
        for lin in 0..n_lin {
            for b in 0..batch {
                let idx = lin * batch + b;
                let kl = keep_lens[b] as usize;
                unsafe {
                    check(ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                        (d_qkv.as_ptr() as *const f32).add(b * k_steps * cdim),
                        d_cw.as_ptr() as *const f32,
                        conv_r[idx].as_mut_ptr() as *mut f32,
                        (d_silu_r.as_mut_ptr() as *mut f32).add(b * k_steps * cdim),
                        kl as i32,
                        cdim as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                    check(ffi::barbatos_qwen4_gdn_recurrence_f32(
                        (d_silu_r.as_ptr() as *const f32).add(b * k_steps * cdim),
                        (d_alpha.as_ptr() as *const f32).add(b * k_steps * nv),
                        (d_beta.as_ptr() as *const f32).add(b * k_steps * nv),
                        d_a.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        ssm_r[idx].as_mut_ptr() as *mut f32,
                        (d_out_r.as_mut_ptr() as *mut f32).add(b * k_steps * nv * hd),
                        kl as i32,
                        nk as i32,
                        nv as i32,
                        hd as i32,
                        stream.raw(),
                    ))
                    .unwrap();
                }
                let mut sb = vec![0.0f32; ssm_elems];
                let mut sr = vec![0.0f32; ssm_elems];
                let mut cb = vec![0.0f32; conv_elems];
                let mut cr = vec![0.0f32; conv_elems];
                unsafe {
                    ssm_b[idx]
                        .copy_to_host_async(
                            std::slice::from_raw_parts_mut(
                                sb.as_mut_ptr() as *mut u8,
                                ssm_elems * 4,
                            ),
                            &stream,
                        )
                        .unwrap();
                    ssm_r[idx]
                        .copy_to_host_async(
                            std::slice::from_raw_parts_mut(
                                sr.as_mut_ptr() as *mut u8,
                                ssm_elems * 4,
                            ),
                            &stream,
                        )
                        .unwrap();
                    conv_b[idx]
                        .copy_to_host_async(
                            std::slice::from_raw_parts_mut(
                                cb.as_mut_ptr() as *mut u8,
                                conv_elems * 4,
                            ),
                            &stream,
                        )
                        .unwrap();
                    conv_r[idx]
                        .copy_to_host_async(
                            std::slice::from_raw_parts_mut(
                                cr.as_mut_ptr() as *mut u8,
                                conv_elems * 4,
                            ),
                            &stream,
                        )
                        .unwrap();
                }
                stream.sync().unwrap();
                max_ssm_err = max_ssm_err.max(
                    sb.iter()
                        .zip(sr.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max),
                );
                max_conv_err = max_conv_err.max(
                    cb.iter()
                        .zip(cr.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max),
                );
            }
        }
        assert!(
            max_out_err < 1e-5,
            "batch spec GDN out max_err={max_out_err}"
        );
        assert!(
            max_ssm_err < 1e-5,
            "batch spec GDN ssm commit max_err={max_ssm_err}"
        );
        assert!(
            max_conv_err < 1e-6,
            "batch spec GDN conv commit max_err={max_conv_err}"
        );
        eprintln!("PARITY batch_spec_gdn (B=4, K=4, keep=[1,2,3,4]): out={max_out_err:.8} ssm={max_ssm_err:.8} conv={max_conv_err:.8}");
    }

    #[test]
    fn sampler_param_structs_abi_layout() {
        assert_eq!(std::mem::size_of::<BarbatosGumbelParams>(), 16);
        assert_eq!(std::mem::size_of::<BarbatosTopKpParams>(), 32);
        assert_eq!(std::mem::align_of::<BarbatosTopKpParams>(), 16);
        assert_eq!(std::mem::size_of::<BarbatosKvEncoding>(), 1);
    }

    #[test]
    fn zero_sized_device_and_pinned_buf_alloc_and_drop() {
        let dev = DeviceBuf::alloc(0).expect("DeviceBuf::alloc(0) should succeed without panic");
        assert_eq!(dev.bytes(), 0);
        drop(dev);

        let mut pinned =
            PinnedBuf::alloc(0).expect("PinnedBuf::alloc(0) should succeed without panic");
        assert_eq!(pinned.bytes(), 0);
        assert!(pinned.as_slice().is_empty());
        assert!(pinned.as_mut_slice().is_empty());
        drop(pinned);
    }

    #[test]
    fn copy_range_overflow_overlap_and_size_mismatch_rejected() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        let mut buf = DeviceBuf::alloc(32).unwrap();
        buf.zero_async(&stream).unwrap();

        // Integer overflow in copy_range_h2d_async / copy_range_d2h_async
        let src = [1u8; 4];
        let mut dst = [0u8; 4];
        assert!(matches!(
            buf.copy_range_h2d_async(usize::MAX - 1, &src, &stream),
            Err(CudaError::SizeMismatch { .. })
        ));
        assert!(matches!(
            buf.copy_range_d2h_async(usize::MAX - 1, &mut dst, &stream),
            Err(CudaError::SizeMismatch { .. })
        ));
        assert!(matches!(
            buf.copy_range_h2d_async(30, &src, &stream),
            Err(CudaError::SizeMismatch { .. })
        ));
        assert!(matches!(
            buf.copy_range_d2h_async(30, &mut dst, &stream),
            Err(CudaError::SizeMismatch { .. })
        ));

        // Integer overflow and overlap rejection in copy_within_d2d_async
        assert!(matches!(
            buf.copy_within_d2d_async(usize::MAX - 1, 0, 4, &stream),
            Err(CudaError::SizeMismatch { .. })
        ));
        assert!(matches!(
            buf.copy_within_d2d_async(0, usize::MAX - 1, 4, &stream),
            Err(CudaError::SizeMismatch { .. })
        ));
        // Partial overlap [4..12) vs [0..8)
        assert!(matches!(
            buf.copy_within_d2d_async(4, 0, 8, &stream),
            Err(CudaError::Runtime { .. })
        ));
        // Exact overlap [0..8) vs [0..8)
        assert!(matches!(
            buf.copy_within_d2d_async(0, 0, 8, &stream),
            Err(CudaError::Runtime { .. })
        ));
        // Non-overlapping [16..24) <- [0..8) succeeds
        buf.copy_within_d2d_async(16, 0, 8, &stream).unwrap();
        // Zero-byte copy succeeds even when dst_off == src_off
        buf.copy_within_d2d_async(4, 4, 0, &stream).unwrap();

        // copy_from_device_async rejects src larger than dst
        let mut small = DeviceBuf::alloc(16).unwrap();
        assert!(matches!(
            small.copy_from_device_async(&buf, &stream),
            Err(CudaError::SizeMismatch {
                expected: 16,
                actual: 32
            })
        ));
        // Zero-sized DeviceBuf operations are no-ops
        let mut zero_dev = DeviceBuf::alloc(0).unwrap();
        zero_dev.zero_async(&stream).unwrap();
        zero_dev.copy_from_host_async(&[], &stream).unwrap();
        zero_dev.copy_to_host_async(&mut [], &stream).unwrap();
        buf.copy_from_device_async(&zero_dev, &stream).unwrap();
        stream.sync().unwrap();
    }

    #[test]
    fn vec_add_and_residual_compact_bounds_checked() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        let a = DeviceBuf::alloc(16).unwrap();
        let b = DeviceBuf::alloc(16).unwrap();
        let mut out = DeviceBuf::alloc(12).unwrap();
        // out is too small for n = 4 (needs 16 bytes)
        assert!(matches!(
            vec_add_f32(&a, &b, &mut out, 4, &stream),
            Err(CudaError::SizeMismatch {
                expected: 16,
                actual: 12
            })
        ));
        // n > i32::MAX rejected
        assert!(matches!(
            vec_add_f32(&a, &b, &mut out, (i32::MAX as usize) + 1, &stream),
            Err(CudaError::Runtime { .. })
        ));
        // n = 0 succeeds
        vec_add_f32(&a, &b, &mut out, 0, &stream).unwrap();

        // residual_compact_page bounds & overflow checks
        let fp8_small = DeviceBuf::alloc(BARBATOS_FP8_PAGE_BYTES).unwrap();
        let mut res2_small = DeviceBuf::alloc(BARBATOS_RES2_PAGE_BYTES).unwrap();
        assert!(matches!(
            residual_compact_page(&fp8_small, 1, &mut res2_small, 0, &stream),
            Err(CudaError::SizeMismatch { .. })
        ));
        assert!(matches!(
            residual_compact_page(&fp8_small, 0, &mut res2_small, 1, &stream),
            Err(CudaError::SizeMismatch { .. })
        ));
        assert!(matches!(
            residual_compact_page(&fp8_small, u32::MAX, &mut res2_small, 0, &stream),
            Err(CudaError::SizeMismatch { .. })
        ));
        stream.sync().unwrap();
    }

    #[test]
    fn cuda_qwen4_qsa_batch_parity_and_bench() {
        if device_count().unwrap_or(0) <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaBatchSlot {
            k_cache: u64,
            v_cache: u64,
            idx_k_raw_cache: u64,
            idx_k_blk_cache: u64,
            max_ctx: i32,
            pad: i32,
        }

        let b_len = 12usize;
        let n_head = 16usize;
        let n_head_kv = 2usize;
        let head_dim = 256usize;
        let n_rot = 64usize;
        let max_ctx = 4096usize;
        let budget = 2048usize;
        let q_dim = n_head * head_dim; // 4096
        let q_proj_dim = q_dim * 2; // 8192
        let kv_dim = n_head_kv * head_dim; // 512
        let q8_row_bytes = (q_dim / 32) * 48;

        let mut rng: u64 = 0xfeed_beef_1234_5678;
        let mut rng_u8: u64 = 0x1234_5678_feed_beef;
        let mut next_f = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((rng >> 40) as u32) as f32 / (1u32 << 24) as f32 - 0.5) * 1.2
        };

        let make_f32_buf = |n: usize, nf: &mut dyn FnMut() -> f32| -> DeviceBuf {
            let h: Vec<f32> = (0..n).map(|_| nf()).collect();
            let mut d = DeviceBuf::alloc(n * 4).unwrap();
            d.copy_from_host_async(
                unsafe { std::slice::from_raw_parts(h.as_ptr() as *const u8, n * 4) },
                &stream,
            )
            .unwrap();
            d
        };
        let make_u8_buf = |n: usize, rng_st: &mut u64| -> DeviceBuf {
            let mut h = vec![0u8; n];
            for v in h.iter_mut() {
                *rng_st = rng_st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                // Safe non-NaN FP8 E4M3 range (0x18..0x57)
                *v = (0x20 + ((*rng_st >> 32) & 0x2F)) as u8;
            }
            let mut d = DeviceBuf::alloc(n).unwrap();
            d.copy_from_host_async(&h, &stream).unwrap();
            d
        };

        let d_q_proj = make_f32_buf(b_len * q_proj_dim, &mut next_f);
        let d_k_proj = make_f32_buf(b_len * kv_dim, &mut next_f);
        let d_v_proj = make_f32_buf(b_len * kv_dim, &mut next_f);
        let d_q_norm = make_f32_buf(head_dim, &mut next_f);
        let d_k_norm = make_f32_buf(head_dim, &mut next_f);
        let d_idx_q_in = make_f32_buf(b_len * 512, &mut next_f);
        let d_idx_k_in = make_f32_buf(b_len * 128, &mut next_f);
        let d_idx_q_norm = make_f32_buf(128, &mut next_f);
        let d_idx_k_norm = make_f32_buf(128, &mut next_f);

        // Mix dense (pos < 2048) and sparse (pos > 2048, including (pos & 3) == 3 block compress!)
        let pos_h: Vec<i32> = vec![
            15, 63, 127, 255, 511, 1023, 2047, 2503, 3000, 3199, 3555, 4091,
        ];
        let mut d_pos = DeviceBuf::alloc(b_len * 4).unwrap();
        d_pos
            .copy_from_host_async(
                unsafe { std::slice::from_raw_parts(pos_h.as_ptr() as *const u8, b_len * 4) },
                &stream,
            )
            .unwrap();

        let mut k_ref = Vec::with_capacity(b_len);
        let mut v_ref = Vec::with_capacity(b_len);
        let mut raw_ref = Vec::with_capacity(b_len);
        let mut blk_ref = Vec::with_capacity(b_len);
        let mut k_bat = Vec::with_capacity(b_len);
        let mut v_bat = Vec::with_capacity(b_len);
        let mut raw_bat = Vec::with_capacity(b_len);
        let mut blk_bat = Vec::with_capacity(b_len);
        let mut slots_h = Vec::with_capacity(b_len);

        for _ in 0..b_len {
            let kr = make_u8_buf(max_ctx * kv_dim, &mut rng_u8);
            let vr = make_u8_buf(max_ctx * kv_dim, &mut rng_u8);
            let rr = make_f32_buf(32 * 128, &mut next_f);
            let br = make_u8_buf((max_ctx / 4) * 128, &mut rng_u8);
            let mut kb = DeviceBuf::alloc(kr.bytes()).unwrap();
            let mut vb = DeviceBuf::alloc(vr.bytes()).unwrap();
            let mut rb = DeviceBuf::alloc(rr.bytes()).unwrap();
            let mut bb = DeviceBuf::alloc(br.bytes()).unwrap();
            kb.copy_from_device_async(&kr, &stream).unwrap();
            vb.copy_from_device_async(&vr, &stream).unwrap();
            rb.copy_from_device_async(&rr, &stream).unwrap();
            bb.copy_from_device_async(&br, &stream).unwrap();
            slots_h.push(QsaBatchSlot {
                k_cache: kb.as_ptr() as u64,
                v_cache: vb.as_ptr() as u64,
                idx_k_raw_cache: rb.as_ptr() as u64,
                idx_k_blk_cache: bb.as_ptr() as u64,
                max_ctx: max_ctx as i32,
                pad: 0,
            });
            k_ref.push(kr);
            v_ref.push(vr);
            raw_ref.push(rr);
            blk_ref.push(br);
            k_bat.push(kb);
            v_bat.push(vb);
            raw_bat.push(rb);
            blk_bat.push(bb);
        }
        let mut d_slots = DeviceBuf::alloc(b_len * std::mem::size_of::<QsaBatchSlot>()).unwrap();
        d_slots
            .copy_from_host_async(
                unsafe {
                    std::slice::from_raw_parts(slots_h.as_ptr() as *const u8, d_slots.bytes())
                },
                &stream,
            )
            .unwrap();

        let mut d_q_out_ref = DeviceBuf::alloc(b_len * q_dim * 4).unwrap();
        let mut d_gate_ref = DeviceBuf::alloc(b_len * q_dim * 4).unwrap();
        let mut d_idx_q_out_ref = DeviceBuf::alloc(b_len * 512 * 4).unwrap();
        let mut d_q8_ref = DeviceBuf::alloc(b_len * q8_row_bytes).unwrap();

        let mut d_q_out_bat = DeviceBuf::alloc(b_len * q_dim * 4).unwrap();
        let mut d_gate_bat = DeviceBuf::alloc(b_len * q_dim * 4).unwrap();
        let mut d_idx_q_out_bat = DeviceBuf::alloc(b_len * 512 * 4).unwrap();
        let mut d_q8_bat = DeviceBuf::alloc(b_len * q8_row_bytes).unwrap();

        let mut d_split = DeviceBuf::alloc(16 * 1536 * 1024).unwrap();
        d_split.zero_async(&stream).unwrap();

        // 1. Reference 12 x serial 1-row calls
        for bi in 0..b_len {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_prep_all_1row_f32(
                    (d_q_proj.as_ptr() as *const f32).add(bi * q_proj_dim),
                    (d_k_proj.as_ptr() as *const f32).add(bi * kv_dim),
                    (d_v_proj.as_ptr() as *const f32).add(bi * kv_dim),
                    d_q_norm.as_ptr() as *const f32,
                    d_k_norm.as_ptr() as *const f32,
                    (d_idx_q_in.as_ptr() as *const f32).add(bi * 512),
                    (d_idx_k_in.as_ptr() as *const f32).add(bi * 128),
                    d_idx_q_norm.as_ptr() as *const f32,
                    d_idx_k_norm.as_ptr() as *const f32,
                    (d_q_out_ref.as_mut_ptr() as *mut f32).add(bi * q_dim),
                    (d_gate_ref.as_mut_ptr() as *mut f32).add(bi * q_dim),
                    k_ref[bi].as_mut_ptr() as *mut u8,
                    v_ref[bi].as_mut_ptr() as *mut u8,
                    (d_idx_q_out_ref.as_mut_ptr() as *mut f32).add(bi * 512),
                    raw_ref[bi].as_mut_ptr() as *mut f32,
                    blk_ref[bi].as_mut_ptr() as *mut u8,
                    0,
                    (d_pos.as_ptr() as *const i32).add(bi),
                    max_ctx as i32,
                    n_head as i32,
                    n_head_kv as i32,
                    head_dim as i32,
                    n_rot as i32,
                    1_000_000.0,
                    1e-6,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_f32(
                    (d_q_out_ref.as_ptr() as *const f32).add(bi * q_dim),
                    (d_gate_ref.as_ptr() as *const f32).add(bi * q_dim),
                    k_ref[bi].as_ptr() as *const u8,
                    v_ref[bi].as_ptr() as *const u8,
                    (d_idx_q_out_ref.as_ptr() as *const f32).add(bi * 512),
                    blk_ref[bi].as_ptr() as *const u8,
                    (d_q8_ref.as_mut_ptr() as *mut u8).add(bi * q8_row_bytes)
                        as *mut std::ffi::c_void,
                    d_split.as_mut_ptr(),
                    0,
                    (d_pos.as_ptr() as *const i32).add(bi),
                    n_head as i32,
                    n_head_kv as i32,
                    budget as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }

        // 2. New batched multi-slot calls (1 prep + 1 attn for all 12 slots!)
        check(unsafe {
            ffi::barbatos_qwen4_qsa_prep_all_batch_f32(
                d_q_proj.as_ptr() as *const f32,
                d_k_proj.as_ptr() as *const f32,
                d_v_proj.as_ptr() as *const f32,
                d_q_norm.as_ptr() as *const f32,
                d_k_norm.as_ptr() as *const f32,
                d_idx_q_in.as_ptr() as *const f32,
                d_idx_k_in.as_ptr() as *const f32,
                d_idx_q_norm.as_ptr() as *const f32,
                d_idx_k_norm.as_ptr() as *const f32,
                d_q_out_bat.as_mut_ptr() as *mut f32,
                d_gate_bat.as_mut_ptr() as *mut f32,
                d_idx_q_out_bat.as_mut_ptr() as *mut f32,
                d_slots.as_ptr(),
                d_pos.as_ptr() as *const i32,
                b_len as i32,
                n_head as i32,
                n_head_kv as i32,
                head_dim as i32,
                n_rot as i32,
                1_000_000.0,
                1e-6,
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
                d_q_out_bat.as_ptr() as *const f32,
                d_gate_bat.as_ptr() as *const f32,
                d_idx_q_out_bat.as_ptr() as *const f32,
                d_slots.as_ptr(),
                d_q8_bat.as_mut_ptr(),
                d_split.as_mut_ptr(),
                d_pos.as_ptr() as *const i32,
                b_len as i32,
                n_head as i32,
                n_head_kv as i32,
                budget as i32,
                stream.raw(),
            )
        })
        .unwrap();

        let mut h_ref = vec![0u8; b_len * q8_row_bytes];
        let mut h_bat = vec![0u8; b_len * q8_row_bytes];
        d_q8_ref.copy_to_host_async(&mut h_ref, &stream).unwrap();
        d_q8_bat.copy_to_host_async(&mut h_bat, &stream).unwrap();
        stream.sync().unwrap();

        // Dequantize Q8_1 blocks (32 int8 + f32 scale at offset 32, stride 48) and compare!
        let n_blk = b_len * (q_dim / 32);
        let mut max_err = 0.0f32;
        let mut max_abs = 0.0f32;
        for blk in 0..n_blk {
            let off = blk * 48;
            let dr = f32::from_le_bytes(h_ref[off + 32..off + 36].try_into().unwrap());
            let db = f32::from_le_bytes(h_bat[off + 32..off + 36].try_into().unwrap());
            for j in 0..32 {
                let vr = (h_ref[off + j] as i8) as f32 * dr;
                let vb = (h_bat[off + j] as i8) as f32 * db;
                max_abs = max_abs.max(vr.abs());
                max_err = max_err.max((vr - vb).abs());
            }
        }
        assert!(
            max_abs > 1e-3 && max_err < 1e-2 * max_abs.max(1.0),
            "QSA batch parity failed: max_err={max_err} max_abs={max_abs}"
        );

        // 3. Speed comparison (10 QSA layers x 20 iters)
        let iters = 200usize;
        stream.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            for bi in 0..b_len {
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_prep_all_1row_f32(
                        (d_q_proj.as_ptr() as *const f32).add(bi * q_proj_dim),
                        (d_k_proj.as_ptr() as *const f32).add(bi * kv_dim),
                        (d_v_proj.as_ptr() as *const f32).add(bi * kv_dim),
                        d_q_norm.as_ptr() as *const f32,
                        d_k_norm.as_ptr() as *const f32,
                        (d_idx_q_in.as_ptr() as *const f32).add(bi * 512),
                        (d_idx_k_in.as_ptr() as *const f32).add(bi * 128),
                        d_idx_q_norm.as_ptr() as *const f32,
                        d_idx_k_norm.as_ptr() as *const f32,
                        (d_q_out_ref.as_mut_ptr() as *mut f32).add(bi * q_dim),
                        (d_gate_ref.as_mut_ptr() as *mut f32).add(bi * q_dim),
                        k_ref[bi].as_mut_ptr() as *mut u8,
                        v_ref[bi].as_mut_ptr() as *mut u8,
                        (d_idx_q_out_ref.as_mut_ptr() as *mut f32).add(bi * 512),
                        raw_ref[bi].as_mut_ptr() as *mut f32,
                        blk_ref[bi].as_mut_ptr() as *mut u8,
                        0,
                        (d_pos.as_ptr() as *const i32).add(bi),
                        max_ctx as i32,
                        n_head as i32,
                        n_head_kv as i32,
                        head_dim as i32,
                        n_rot as i32,
                        1_000_000.0,
                        1e-6,
                        stream.raw(),
                    )
                })
                .unwrap();
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_f32(
                        (d_q_out_ref.as_ptr() as *const f32).add(bi * q_dim),
                        (d_gate_ref.as_ptr() as *const f32).add(bi * q_dim),
                        k_ref[bi].as_ptr() as *const u8,
                        v_ref[bi].as_ptr() as *const u8,
                        (d_idx_q_out_ref.as_ptr() as *const f32).add(bi * 512),
                        blk_ref[bi].as_ptr() as *const u8,
                        (d_q8_ref.as_mut_ptr() as *mut u8).add(bi * q8_row_bytes)
                            as *mut std::ffi::c_void,
                        d_split.as_mut_ptr(),
                        0,
                        (d_pos.as_ptr() as *const i32).add(bi),
                        n_head as i32,
                        n_head_kv as i32,
                        budget as i32,
                        stream.raw(),
                    )
                })
                .unwrap();
            }
        }
        stream.sync().unwrap();
        let serial_10l_ms = t0.elapsed().as_secs_f64() * 1000.0 * 10.0 / iters as f64;

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_prep_all_batch_f32(
                    d_q_proj.as_ptr() as *const f32,
                    d_k_proj.as_ptr() as *const f32,
                    d_v_proj.as_ptr() as *const f32,
                    d_q_norm.as_ptr() as *const f32,
                    d_k_norm.as_ptr() as *const f32,
                    d_idx_q_in.as_ptr() as *const f32,
                    d_idx_k_in.as_ptr() as *const f32,
                    d_idx_q_norm.as_ptr() as *const f32,
                    d_idx_k_norm.as_ptr() as *const f32,
                    d_q_out_bat.as_mut_ptr() as *mut f32,
                    d_gate_bat.as_mut_ptr() as *mut f32,
                    d_idx_q_out_bat.as_mut_ptr() as *mut f32,
                    d_slots.as_ptr(),
                    d_pos.as_ptr() as *const i32,
                    b_len as i32,
                    n_head as i32,
                    n_head_kv as i32,
                    head_dim as i32,
                    n_rot as i32,
                    1_000_000.0,
                    1e-6,
                    stream.raw(),
                )
            })
            .unwrap();
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
                    d_q_out_bat.as_ptr() as *const f32,
                    d_gate_bat.as_ptr() as *const f32,
                    d_idx_q_out_bat.as_ptr() as *const f32,
                    d_slots.as_ptr(),
                    d_q8_bat.as_mut_ptr(),
                    d_split.as_mut_ptr(),
                    d_pos.as_ptr() as *const i32,
                    b_len as i32,
                    n_head as i32,
                    n_head_kv as i32,
                    budget as i32,
                    stream.raw(),
                )
            })
            .unwrap();
        }
        stream.sync().unwrap();
        let batch_10l_ms = t1.elapsed().as_secs_f64() * 1000.0 * 10.0 / iters as f64;
        eprintln!(
            "PARITY+BENCH QSA batch B={b_len} (mixed dense+sparse): max_err={max_err:.6}/{max_abs:.4} | 10L serial={serial_10l_ms:.2}ms -> batch={batch_10l_ms:.2}ms ({:.2}x faster!)",
            serial_10l_ms / batch_10l_ms
        );
    }
}
