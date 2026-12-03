//! Safe RAII Rust wrappers over `kiln_cuda.h` (CUDA 13.0 / SM 12.0 Blackwell).

use std::ffi::{c_char, c_void, CStr};
use std::ptr::NonNull;
use thiserror::Error;

pub const KILN_PAGE_TOKENS: usize = 16;
pub const KILN_HEAD_DIM: usize = 128;
pub const KILN_KV_HEADS: usize = 8;
pub const KILN_Q_HEADS: usize = 24;
pub const KILN_FULL_VISITS: usize = 8;
pub const KILN_RES_VISITS: usize = 4;
pub const KILN_RES_VEC_BYTES: usize = 36;

/// Bytes per 16-token full-attention page in FP8 (`8 visits * 2 (K,V) * 16 tok * 8 heads * 128`).
pub const KILN_FP8_PAGE_BYTES: usize =
    KILN_FULL_VISITS * 2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM; // 262,144 B (256 KiB)

/// Bytes per 16-token ResidualQuant INT2 page (`4 non-anchor visits * 2 (K,V) * 16 tok * 8 heads * 36 B`).
pub const KILN_RES2_PAGE_BYTES: usize =
    KILN_RES_VISITS * 2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_RES_VEC_BYTES; // 36,864 B (36 KiB)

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
pub enum KilnKvEncoding {
    Fp8Exact = 0,
    LoopResidualInt2 = 1,
    LoopAnchorShared = 2,
}

pub mod ffi {
    use super::*;
    extern "C" {
        pub fn kiln_cuda_device_count() -> i32;
        pub fn kiln_cuda_init(device_id: i32, out_info: *mut RawGpuInfo) -> i32;
        pub fn kiln_cuda_mem_info(device_id: i32, out_free: *mut u64, out_total: *mut u64) -> i32;

        pub fn kiln_cuda_stream_create(out_stream: *mut *mut c_void) -> i32;
        pub fn kiln_cuda_stream_destroy(stream: *mut c_void) -> i32;
        pub fn kiln_cuda_stream_sync(stream: *mut c_void) -> i32;

        pub fn kiln_cuda_malloc(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
        pub fn kiln_cuda_free(ptr: *mut c_void) -> i32;
        pub fn kiln_cuda_malloc_pinned(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
        pub fn kiln_cuda_free_pinned(ptr: *mut c_void) -> i32;
        pub fn kiln_cuda_memset_async(ptr: *mut c_void, value: i32, bytes: usize, stream: *mut c_void) -> i32;
        pub fn kiln_cuda_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
        pub fn kiln_cuda_memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
        pub fn kiln_cuda_memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;

        pub fn kiln_cuda_last_error() -> *const c_char;
        pub fn kiln_cuda_vec_add_f32(a: *const f32, b: *const f32, out: *mut f32, n: i32, stream: *mut c_void) -> i32;
        pub fn kiln_argmax_f32(logits: *const f32, out_ids: *mut i32, rows: i32, vocab: i32, stream: *mut c_void) -> i32;
        pub fn kiln_graph_begin_capture(stream: *mut c_void) -> i32;
        pub fn kiln_graph_end_capture(stream: *mut c_void, out_exec: *mut *mut c_void) -> i32;
        pub fn kiln_graph_launch(exec: *mut c_void, stream: *mut c_void) -> i32;
        pub fn kiln_graph_destroy(exec: *mut c_void) -> i32;
        pub fn kiln_cuda_event_create(out_event: *mut *mut c_void) -> i32;
        pub fn kiln_cuda_event_destroy(event: *mut c_void) -> i32;
        pub fn kiln_cuda_event_record(event: *mut c_void, stream: *mut c_void) -> i32;
        pub fn kiln_cuda_event_elapsed_ms(out_ms: *mut f32, start_event: *mut c_void, end_event: *mut c_void) -> i32;
        pub fn kiln_contrastive_blend_f32(dst_logits: *mut f32, early_logits: *const f32, n: i32, alpha: f32, stream: *mut c_void) -> i32;

        // Dense & Embedding
        pub fn kiln_embed_rmsnorm_bf16(
            embed_bf16: *const u16,
            norm_w: *const f32,
            token_ids: *const i32,
            out_f32: *mut f32,
            rows: i32,
            n_embd: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_rmsnorm_f32(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_q8_0_gemm_f32(
            w_q8_0: *const c_void,
            x_f32: *const f32,
            out_f32: *mut f32,
            rows: i32,
            out_dim: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_quantize_q8_1_f32(
            x_f32: *const f32,
            x_q8_1: *mut c_void,
            rows: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_q8_0_soa_gemm_preq_f32(
            w_q8_soa: *const c_void,
            x_q8_1: *const c_void,
            out_f32: *mut f32,
            rows: i32,
            out_dim: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_q8_0_soa_swiglu_preq_f32(
            w_gate_soa: *const c_void,
            w_up_soa: *const c_void,
            x_q8_1: *const c_void,
            out_f32: *mut f32,
            rows: i32,
            n_ff: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_q8_0_soa_gemm_q6_preq_f32(
            w0: *const c_void, out0: *mut f32, d0: i32,
            w1: *const c_void, out1: *mut f32, d1: i32,
            w2: *const c_void, out2: *mut f32, d2: i32,
            w3: *const c_void, out3: *mut f32, d3: i32,
            w4: *const c_void, out4: *mut f32, d4: i32,
            w5: *const c_void, out5: *mut f32, d5: i32,
            x_q8_1: *const c_void,
            rows: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_q8_0_gemm_preq_f32(
            w_q8_0: *const c_void,
            x_q8_1: *const c_void,
            out_f32: *mut f32,
            rows: i32,
            out_dim: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_q8_0_gemm_q4_preq_f32(
            w0: *const c_void, out0: *mut f32, d0: i32,
            w1: *const c_void, out1: *mut f32, d1: i32,
            w2: *const c_void, out2: *mut f32, d2: i32,
            w3: *const c_void, out3: *mut f32, d3: i32,
            x_q8_1: *const c_void,
            rows: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_bf16_gemm_f32(
            w_bf16: *const u16,
            x_f32: *const f32,
            out_f32: *mut f32,
            rows: i32,
            out_dim: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_f32_gemm_f32(
            w_f32: *const f32,
            x_f32: *const f32,
            out_f32: *mut f32,
            rows: i32,
            out_dim: i32,
            in_dim: i32,
            stream: *mut c_void,
        ) -> i32;

        // Inkling 2 ops
        pub fn kiln_attnres_mix(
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
        pub fn kiln_ctrl_pair_norm(
            dest: *const f32,
            msg: *const f32,
            pair_out: *mut f32,
            rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_ctrl_blend(
            dest: *const f32,
            msg: *const f32,
            gain_out: *const f32,
            forget_out: *const f32,
            out: *mut f32,
            rows: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_ctrl_gain_forget_blend_bf16(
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
        pub fn kiln_ctrl_pair_norm_3x(
            dest_base: *const f32,
            dest_is_distinct: i32,
            msg_base: *const f32,
            pair_out_3x: *mut f32,
            rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_ctrl_down_bf16(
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
        pub fn kiln_ctrl_gfb_3x_bf16(
            dest_base: *const f32,
            dest_is_distinct: i32,
            msg_base: *const f32,
            z_3x: *const f32,
            g0: *const u16, f0: *const u16,
            g1: *const u16, f1: *const u16,
            g2: *const u16, f2: *const u16,
            out_3x: *mut f32,
            rows: i32,
            dim: i32,
            rank: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_rmsnorm_multi_f32(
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
        pub fn kiln_attn_prep_and_store(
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
        pub fn kiln_attn_prep_and_store_batch(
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
        pub fn kiln_post_conv_resid(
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
        pub fn kiln_post_conv_resid_batch(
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
        pub fn kiln_attnres_rmsnorm_q8_1row(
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
        pub fn kiln_loop_pre_ctrl_1row(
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
        pub fn kiln_post_conv_attnres_rmsnorm_1row(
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
        pub fn kiln_post_conv_attnres_rmsnorm_batch(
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
        pub fn kiln_logit_softcap_f32(logits: *mut f32, n: i32, cap: f32, stream: *mut c_void) -> i32;

        // Attention & Cross-Loop ResidualQuant
        pub fn kiln_swa_attn_f32(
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
        pub fn kiln_swa_attn_batch_f32(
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
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_paged_full_attn_f32(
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
        pub fn kiln_paged_full_attn_batch_f32(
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
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_residual_compact_page(
            fp8_page_pool: *const u8,
            src_fp8_page_id: u32,
            res2_page_pool: *mut u8,
            dst_res2_page_id: u32,
            stream: *mut c_void,
        ) -> i32;

        // MoE & Overlay Dispatch
        pub fn kiln_moe_route_sigmoid(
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
        pub fn kiln_moe_forward_overlay(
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
        pub fn kiln_dflash2_make_mask(
            emb_bf16: *const u16,
            mask_id: i32,
            embed_norm: *const f32,
            eps: f32,
            mask_out: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_dflash2_gather_q8_soa_rows(
            src_bf16: *const u16,
            ids: *const i32,
            dst_q8_soa: *mut c_void,
            n_short: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_dflash2_gather_bf16_rows(
            src_bf16: *const u16,
            ids: *const i32,
            dst_bf16: *mut u16,
            n_short: i32,
            dim: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_dflash2_pack_taps_q8_1(
            tap: *const f32,
            tap_stride_rows: i32,
            row0: i32,
            rows: i32,
            out_q8_1: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_dflash2_kv_commit(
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
        pub fn kiln_dflash2_block_inputs_norm_q8(
            emb_bf16: *const u16,
            meta_dev: *const i32,
            embed_norm: *const f32,
            target_eps: f32,
            mask_vec: *const f32,
            l0_attn_norm: *const f32,
            df2_eps: f32,
            x_out: *mut f32,
            xn_out: *mut f32,
            act_q8_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_dflash2_conv2_pre_q8(
            z: *const f32,
            dyn_w: *const f32,
            base: *const f32,
            act_q8_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_dflash2_conv2_post_add_norm_q8(
            z: *const f32,
            dyn_w: *const f32,
            base: *const f32,
            x: *mut f32,
            norm_w: *const f32,
            eps: f32,
            xn_out: *mut f32,
            act_q8_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_dflash2_block_qk_prep(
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
        pub fn kiln_dflash2_block_attn_q8(
            q_rot: *const f32,
            k_ring: *const u16,
            v_ring: *const u16,
            meta_dev: *const i32,
            cap: i32,
            window: i32,
            out_q8: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_dflash2_norm_draft_rows(
            x: *const f32,
            norm_w: *const f32,
            eps: f32,
            n_drafts: i32,
            hd_out: *mut f32,
            hd_q8_out: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn kiln_dflash2_top16(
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
        pub fn kiln_dflash2_select(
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
    }
}

pub fn check(code: i32) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe {
        let ptr = ffi::kiln_cuda_last_error();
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
    let n = unsafe { ffi::kiln_cuda_device_count() };
    if n < 0 {
        check(1)?;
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
    check(unsafe { ffi::kiln_cuda_init(device_id, &mut raw) })?;
    let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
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
    check(unsafe { ffi::kiln_cuda_mem_info(device_id, &mut free, &mut total) })?;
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
        check(unsafe { ffi::kiln_cuda_stream_create(&mut raw) })?;
        Ok(Self {
            raw: NonNull::new(raw).expect("non-null cudaStream_t"),
        })
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw.as_ptr()
    }

    pub fn sync(&self) -> Result<()> {
        check(unsafe { ffi::kiln_cuda_stream_sync(self.raw.as_ptr()) })
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        let _ = unsafe { ffi::kiln_cuda_stream_destroy(self.raw.as_ptr()) };
    }
}

pub struct CudaGraphExec {
    raw: NonNull<c_void>,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    pub fn begin_capture(stream: &CudaStream) -> Result<()> {
        check(unsafe { ffi::kiln_graph_begin_capture(stream.raw()) })
    }

    pub fn end_capture(stream: &CudaStream) -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::kiln_graph_end_capture(stream.raw(), &mut raw) })?;
        Ok(Self {
            raw: NonNull::new(raw).expect("non-null cudaGraphExec_t"),
        })
    }

    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        check(unsafe { ffi::kiln_graph_launch(self.raw.as_ptr(), stream.raw()) })
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        let _ = unsafe { ffi::kiln_graph_destroy(self.raw.as_ptr()) };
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
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::kiln_cuda_malloc(&mut raw, bytes) })?;
        Ok(Self {
            ptr: NonNull::new(raw).expect("non-null device ptr"),
            bytes,
        })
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
        check(unsafe { ffi::kiln_cuda_memset_async(self.ptr.as_ptr(), 0, self.bytes, stream.raw()) })
    }

    pub fn copy_from_host_async(&mut self, src: &[u8], stream: &CudaStream) -> Result<()> {
        if src.len() > self.bytes {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: src.len(),
            });
        }
        check(unsafe {
            ffi::kiln_cuda_memcpy_h2d_async(
                self.ptr.as_ptr(),
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw(),
            )
        })
    }

    pub fn copy_to_host_async(&self, dst: &mut [u8], stream: &CudaStream) -> Result<()> {
        if dst.len() > self.bytes {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: dst.len(),
            });
        }
        check(unsafe {
            ffi::kiln_cuda_memcpy_d2h_async(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr.as_ptr() as *const c_void,
                dst.len(),
                stream.raw(),
            )
        })
    }

    pub fn copy_from_device_async(&mut self, src: &DeviceBuf, stream: &CudaStream) -> Result<()> {
        let n = src.bytes.min(self.bytes);
        check(unsafe {
            ffi::kiln_cuda_memcpy_d2d_async(
                self.ptr.as_ptr(),
                src.ptr.as_ptr() as *const c_void,
                n,
                stream.raw(),
            )
        })
    }

    pub fn copy_range_h2d_async(&mut self, dst_off: usize, src: &[u8], stream: &CudaStream) -> Result<()> {
        if dst_off + src.len() > self.bytes {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: dst_off + src.len(),
            });
        }
        check(unsafe {
            ffi::kiln_cuda_memcpy_h2d_async(
                (self.ptr.as_ptr() as *mut u8).add(dst_off) as *mut c_void,
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw(),
            )
        })
    }

    pub fn copy_range_d2h_async(&self, src_off: usize, dst: &mut [u8], stream: &CudaStream) -> Result<()> {
        if src_off + dst.len() > self.bytes {
            return Err(CudaError::SizeMismatch {
                expected: self.bytes,
                actual: src_off + dst.len(),
            });
        }
        check(unsafe {
            ffi::kiln_cuda_memcpy_d2h_async(
                dst.as_mut_ptr() as *mut c_void,
                (self.ptr.as_ptr() as *const u8).add(src_off) as *const c_void,
                dst.len(),
                stream.raw(),
            )
        })
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        let _ = unsafe { ffi::kiln_cuda_free(self.ptr.as_ptr()) };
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
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::kiln_cuda_malloc_pinned(&mut raw, bytes) })?;
        Ok(Self {
            ptr: NonNull::new(raw as *mut u8).expect("non-null pinned ptr"),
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
        let _ = unsafe { ffi::kiln_cuda_free_pinned(self.ptr.as_ptr() as *mut c_void) };
    }
}

pub fn vec_add_f32(a: &DeviceBuf, b: &DeviceBuf, out: &mut DeviceBuf, n: usize, stream: &CudaStream) -> Result<()> {
    check(unsafe {
        ffi::kiln_cuda_vec_add_f32(
            a.as_ptr() as *const f32,
            b.as_ptr() as *const f32,
            out.as_mut_ptr() as *mut f32,
            n as i32,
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
    check(unsafe {
        ffi::kiln_residual_compact_page(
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

    fn bytes_as_f32(s: &[u8]) -> &[f32] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const f32, s.len() / 4) }
    }

    #[test]
    fn cuda_blackwell_smoke_vec_add() {
        let info = init_device(0).expect("init_device(0)");
        assert!(info.compute_major >= 8);
        let stream = CudaStream::new().unwrap();
        let a_host: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
        let b_host: Vec<f32> = (0..1024).map(|i| 100.0 - i as f32 * 0.25).collect();
        let bytes = a_host.len() * 4;
        let mut a_dev = DeviceBuf::alloc(bytes).unwrap();
        let mut b_dev = DeviceBuf::alloc(bytes).unwrap();
        let mut out_dev = DeviceBuf::alloc(bytes).unwrap();
        a_dev.copy_from_host_async(f32_as_bytes(&a_host), &stream).unwrap();
        b_dev.copy_from_host_async(f32_as_bytes(&b_host), &stream).unwrap();
        vec_add_f32(&a_dev, &b_dev, &mut out_dev, a_host.len(), &stream).unwrap();
        let mut pinned = PinnedBuf::alloc(bytes).unwrap();
        out_dev.copy_to_host_async(pinned.as_mut_slice(), &stream).unwrap();
        stream.sync().unwrap();
        let out = bytes_as_f32(pinned.as_slice());
        for i in 0..a_host.len() {
            assert!((out[i] - (a_host[i] + b_host[i])).abs() < 1e-5);
        }
    }

    #[test]
    fn cuda_residual_compact_and_paged_full_attn_parity() {
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        // Build a synthetic 1-page FP8 pool where Pass 0 (visit 1) is highly correlated with Pass 2 (visit 5)
        // (simulating real cross-loop KV correlation in Inkling 2!).
        let mut fp8_host = vec![0u8; KILN_FP8_PAGE_BYTES];
        let visit_stride = 2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
        let kv_stride = KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;

        // Fill visit 5 (L11 pass 2 anchor) and visit 1 (L11 pass 0):
        // Use realistic ~10% cross-loop drift (e.g., 1.0 -> 1.125, -1.0 -> -0.875) across 128 dims.
        // E4M3 codes: 0x38=1.0, 0x39=1.125, 0xB8=-1.0, 0xB6=-0.875, 0x34=0.75, 0x35=0.8125, 0xB4=-0.75, 0xB5=-0.8125
        let anc_pal: [u8; 4] = [0x38, 0xB8, 0x34, 0xB4];
        let p0_pal: [u8; 4] = [0x39, 0xB6, 0x35, 0xB5];
        for kv in 0..2 {
            for t in 0..KILN_PAGE_TOKENS {
                for h in 0..KILN_KV_HEADS {
                    for d in 0..KILN_HEAD_DIM {
                        let off = kv * kv_stride + ((t * KILN_KV_HEADS + h) * KILN_HEAD_DIM + d);
                        let sel = ((t * 7 + h * 13 + d * 3) ^ (d >> 2)) & 3;
                        fp8_host[5 * visit_stride + off] = anc_pal[sel];
                        fp8_host[1 * visit_stride + off] = if (d & 3) == 0 { p0_pal[sel] } else { anc_pal[sel] };
                    }
                }
            }
        }

        let mut fp8_dev = DeviceBuf::alloc(KILN_FP8_PAGE_BYTES).unwrap();
        let mut res2_dev = DeviceBuf::alloc(KILN_RES2_PAGE_BYTES).unwrap();
        fp8_dev.copy_from_host_async(&fp8_host, &stream).unwrap();
        res2_dev.zero_async(&stream).unwrap();

        // Compact page 0 -> res2 page 0 on GPU via Walsh-Hadamard ResidualQuant
        residual_compact_page(&fp8_dev, 0, &mut res2_dev, 0, &stream).unwrap();

        // Run Paged Full Attention on visit 1 in BOTH Fp8Exact and LoopResidualInt2 modes and compare outputs!
        let q_host = vec![0.25f32; KILN_Q_HEADS * KILN_HEAD_DIM];
        let r_host = vec![0.0f32; KILN_Q_HEADS * 16];
        let sink_host = vec![0.0f32; KILN_Q_HEADS];
        let gate_host = vec![1.0f32; KILN_Q_HEADS * KILN_HEAD_DIM];
        let rel_host = vec![0.0f32; 16 * 1024];
        let pos_host = [15i32];
        let page_ids_host = [0u32];
        let res2_ids_host = [0u32];
        let enc_exact = [KilnKvEncoding::Fp8Exact as u8];
        let enc_res2 = [KilnKvEncoding::LoopResidualInt2 as u8];

        let mut q_dev = DeviceBuf::alloc(q_host.len() * 4).unwrap();
        let mut r_dev = DeviceBuf::alloc(r_host.len() * 4).unwrap();
        let mut sink_dev = DeviceBuf::alloc(sink_host.len() * 4).unwrap();
        let mut gate_dev = DeviceBuf::alloc(gate_host.len() * 4).unwrap();
        let mut rel_dev = DeviceBuf::alloc(rel_host.len() * 4).unwrap();
        let mut pos_dev = DeviceBuf::alloc(4).unwrap();
        let mut pids_dev = DeviceBuf::alloc(4).unwrap();
        let mut rids_dev = DeviceBuf::alloc(4).unwrap();
        let mut enc_dev = DeviceBuf::alloc(1).unwrap();
        let mut out_exact_dev = DeviceBuf::alloc(KILN_Q_HEADS * KILN_HEAD_DIM * 4).unwrap();
        let mut out_res2_dev = DeviceBuf::alloc(KILN_Q_HEADS * KILN_HEAD_DIM * 4).unwrap();

        q_dev.copy_from_host_async(f32_as_bytes(&q_host), &stream).unwrap();
        r_dev.copy_from_host_async(f32_as_bytes(&r_host), &stream).unwrap();
        sink_dev.copy_from_host_async(f32_as_bytes(&sink_host), &stream).unwrap();
        gate_dev.copy_from_host_async(f32_as_bytes(&gate_host), &stream).unwrap();
        rel_dev.copy_from_host_async(f32_as_bytes(&rel_host), &stream).unwrap();
        pos_dev.copy_from_host_async(&pos_host[0].to_le_bytes(), &stream).unwrap();
        pids_dev.copy_from_host_async(&page_ids_host[0].to_le_bytes(), &stream).unwrap();
        rids_dev.copy_from_host_async(&res2_ids_host[0].to_le_bytes(), &stream).unwrap();

        // Exact FP8 run
        enc_dev.copy_from_host_async(&enc_exact, &stream).unwrap();
        check(unsafe {
            ffi::kiln_paged_full_attn_f32(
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
            ffi::kiln_paged_full_attn_f32(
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

        let mut out_exact_bytes = vec![0u8; KILN_Q_HEADS * KILN_HEAD_DIM * 4];
        let mut out_res2_bytes = vec![0u8; KILN_Q_HEADS * KILN_HEAD_DIM * 4];
        out_exact_dev.copy_to_host_async(&mut out_exact_bytes, &stream).unwrap();
        out_res2_dev.copy_to_host_async(&mut out_res2_bytes, &stream).unwrap();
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
        let mut fp8_host = vec![0u8; NUM_PAGES * KILN_FP8_PAGE_BYTES];
        let visit_stride = 2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
        let kv_stride = KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
        let pal: [u8; 8] = [0x38, 0xB8, 0x34, 0xB4, 0x3A, 0xBA, 0x30, 0xB0];
        for pg in 0..NUM_PAGES {
            for kv in 0..2 {
                for t in 0..KILN_PAGE_TOKENS {
                    for h in 0..KILN_KV_HEADS {
                        for d in 0..KILN_HEAD_DIM {
                            let off = pg * KILN_FP8_PAGE_BYTES
                                + kv * kv_stride
                                + ((t * KILN_KV_HEADS + h) * KILN_HEAD_DIM + d);
                            fp8_host[off] = pal[(pg * 5 + kv * 3 + t * 7 + h * 11 + d) & 7];
                        }
                    }
                }
            }
        }
        let _ = visit_stride;

        let mut q_host = vec![0.0f32; ROWS * KILN_Q_HEADS * KILN_HEAD_DIM];
        let mut r_host = vec![0.0f32; ROWS * KILN_Q_HEADS * 16];
        let mut sink_host = vec![0.0f32; ROWS * KILN_Q_HEADS];
        let mut gate_host = vec![0.0f32; ROWS * KILN_Q_HEADS * KILN_HEAD_DIM];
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
        let enc_host = vec![KilnKvEncoding::Fp8Exact as u8; NUM_PAGES];

        let mut fp8_dev = DeviceBuf::alloc(fp8_host.len()).unwrap();
        let mut q_dev = DeviceBuf::alloc(q_host.len() * 4).unwrap();
        let mut r_dev = DeviceBuf::alloc(r_host.len() * 4).unwrap();
        let mut sink_dev = DeviceBuf::alloc(sink_host.len() * 4).unwrap();
        let mut gate_dev = DeviceBuf::alloc(gate_host.len() * 4).unwrap();
        let mut rel_dev = DeviceBuf::alloc(rel_host.len() * 4).unwrap();
        let mut pos_dev = DeviceBuf::alloc(pos_host.len() * 4).unwrap();
        let mut pids_dev = DeviceBuf::alloc(page_ids_host.len() * 4).unwrap();
        let mut enc_dev = DeviceBuf::alloc(enc_host.len()).unwrap();
        let mut splitk_dev = DeviceBuf::alloc(ROWS * KILN_Q_HEADS * 8 * 132 * 4).unwrap();
        let mut out_ref_dev = DeviceBuf::alloc(ROWS * KILN_Q_HEADS * KILN_HEAD_DIM * 4).unwrap();
        let mut out_gqa_sk_dev = DeviceBuf::alloc(ROWS * KILN_Q_HEADS * KILN_HEAD_DIM * 4).unwrap();
        let mut out_gqa_1_dev = DeviceBuf::alloc(ROWS * KILN_Q_HEADS * KILN_HEAD_DIM * 4).unwrap();

        fp8_dev.copy_from_host_async(&fp8_host, &stream).unwrap();
        q_dev.copy_from_host_async(f32_as_bytes(&q_host), &stream).unwrap();
        r_dev.copy_from_host_async(f32_as_bytes(&r_host), &stream).unwrap();
        sink_dev.copy_from_host_async(f32_as_bytes(&sink_host), &stream).unwrap();
        gate_dev.copy_from_host_async(f32_as_bytes(&gate_host), &stream).unwrap();
        rel_dev.copy_from_host_async(f32_as_bytes(&rel_host), &stream).unwrap();
        let pos_bytes: Vec<u8> = pos_host.iter().flat_map(|x| x.to_le_bytes()).collect();
        let pid_bytes: Vec<u8> = page_ids_host.iter().flat_map(|x| x.to_le_bytes()).collect();
        pos_dev.copy_from_host_async(&pos_bytes, &stream).unwrap();
        pids_dev.copy_from_host_async(&pid_bytes, &stream).unwrap();
        enc_dev.copy_from_host_async(&enc_host, &stream).unwrap();

        // Reference: rows=1 per row using single-head paged_full_attn_f32_kernel
        for row in 0..ROWS {
            check(unsafe {
                ffi::kiln_paged_full_attn_f32(
                    (q_dev.as_ptr() as *const f32).add(row * KILN_Q_HEADS * KILN_HEAD_DIM),
                    (r_dev.as_ptr() as *const f32).add(row * KILN_Q_HEADS * 16),
                    (sink_dev.as_ptr() as *const f32).add(row * KILN_Q_HEADS),
                    (gate_dev.as_ptr() as *const f32).add(row * KILN_Q_HEADS * KILN_HEAD_DIM),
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
                    (out_ref_dev.as_mut_ptr() as *mut f32).add(row * KILN_Q_HEADS * KILN_HEAD_DIM),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    stream.raw(),
                )
            })
            .unwrap();
        }

        // GQA-3 SPLIT_K=3 path (rows=16 with splitk_scratch != null)
        check(unsafe {
            ffi::kiln_paged_full_attn_f32(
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
            ffi::kiln_paged_full_attn_f32(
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

        let nbytes = ROWS * KILN_Q_HEADS * KILN_HEAD_DIM * 4;
        let mut ref_b = vec![0u8; nbytes];
        let mut sk_b = vec![0u8; nbytes];
        let mut g1_b = vec![0u8; nbytes];
        out_ref_dev.copy_to_host_async(&mut ref_b, &stream).unwrap();
        out_gqa_sk_dev.copy_to_host_async(&mut sk_b, &stream).unwrap();
        out_gqa_1_dev.copy_to_host_async(&mut g1_b, &stream).unwrap();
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
    }

    #[test]
    fn cuda_moe_large_batch_mma_parity() {
        let count = device_count().unwrap_or(0);
        if count <= 0 {
            return;
        }
        init_device(0).unwrap();
        let stream = CudaStream::new().unwrap();

        const ROWS: usize = 96;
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
                let eid = if j == 0 && r < 72 {
                    0 // 72 tokens -> multi-pass m_base (64 + 8)
                } else if j == 1 && r < 33 {
                    1 // 33 tokens -> n_mt = 3
                } else if j == 2 && r < 17 {
                    2 // 17 tokens -> n_mt = 2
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

        x_dev.copy_from_host_async(f32_as_bytes(&x_host), &stream).unwrap();
        let ids_bytes: Vec<u8> = ids_host.iter().flat_map(|x| x.to_le_bytes()).collect();
        ids_dev.copy_from_host_async(&ids_bytes, &stream).unwrap();
        ws_dev.copy_from_host_async(f32_as_bytes(&ws_host), &stream).unwrap();
        nv_slab_dev.copy_from_host_async(&nv_slab_host, &stream).unwrap();
        q8_slab_dev.copy_from_host_async(&q8_slab_host, &stream).unwrap();

        let nv_ptrs: Vec<u64> = (0..N_EXPERTS)
            .map(|i| nv_slab_dev.device_addr() + ((i & 3) * nv_blob_bytes) as u64)
            .collect();
        let q8_ptrs: Vec<u64> = (0..N_EXPERTS)
            .map(|i| q8_slab_dev.device_addr() + ((i & 3) * q8_blob_bytes) as u64)
            .collect();
        let nv_ptr_b: Vec<u8> = nv_ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
        let q8_ptr_b: Vec<u8> = q8_ptrs.iter().flat_map(|x| x.to_le_bytes()).collect();
        nv_ptrs_dev.copy_from_host_async(&nv_ptr_b, &stream).unwrap();
        q8_ptrs_dev.copy_from_host_async(&q8_ptr_b, &stream).unwrap();

        // 1. NVFP4 (quant_type = 40): reference (scratch_q8_1 == null) vs MMA (scratch_q8_1 != null)
        check(unsafe {
            ffi::kiln_moe_forward_overlay(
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
            ffi::kiln_moe_forward_overlay(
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
        assert!(nv_max_abs > 1e-3, "NVFP4 reference output unexpectedly near zero: {nv_max_abs}");
        assert!(
            nv_max_err < 0.05 * nv_max_abs.max(1.0),
            "NVFP4 MMA parity err too high: max_err={nv_max_err}, max_abs={nv_max_abs}"
        );

        // 2. Q8_0 (quant_type = 8): reference (scratch_q8_1 == null) vs MMA (scratch_q8_1 != null)
        check(unsafe {
            ffi::kiln_moe_forward_overlay(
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
            ffi::kiln_moe_forward_overlay(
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
        assert!(q8_max_abs > 1e-3, "Q8_0 reference output unexpectedly near zero: {q8_max_abs}");
        assert!(
            q8_max_err < 0.05 * q8_max_abs.max(1.0),
            "Q8_0 MMA parity err too high: max_err={q8_max_err}, max_abs={q8_max_abs}"
        );
    }
}
