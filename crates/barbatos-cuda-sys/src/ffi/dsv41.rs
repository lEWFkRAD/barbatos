//! DeepSeek-V4.1-Flash native IQ MoE and PCIe 5.0 dual-stream expert tiering FFI.
//!
//! Mirrors `cuda/include/barbatos_dsv41_moe.h`. Multi-session continuous batching
//! (`rows = 1..256`, `k = 6`) is handled by `dsv41_moe_forward_tiered`, which deduplicates
//! unique tier-1 (host-RAM) expert ids across all rows before issuing PCIe H2D copies.

use std::ffi::c_void;

pub const BARBATOS_DSV41_N_EMBD: i32 = 5120;
pub const BARBATOS_DSV41_N_FF: i32 = 2304;
pub const BARBATOS_DSV41_N_EXPERT: i32 = 384;
pub const BARBATOS_DSV41_TOP_K: i32 = 6;
pub const BARBATOS_DSV41_ROUTED_SCALE: f32 = 1.5;
pub const BARBATOS_DSV41_SWIGLU_LIMIT: f32 = 10.0;
pub const BARBATOS_DSV41_DEFAULT_RING_BYTES: u64 = 64 * 1024 * 1024;

// GGML-compatible quant type ids (Dsv41QuantType).
pub const DSV41_QT_IQ2_XXS: i32 = 16;
pub const DSV41_QT_IQ2_XS: i32 = 17;
pub const DSV41_QT_IQ1_S: i32 = 19;
pub const DSV41_QT_IQ2_S: i32 = 22;
pub const DSV41_QT_IQ1_M: i32 = 29;
pub const DSV41_QT_Q2_K: i32 = 10;
pub const DSV41_QT_Q3_K: i32 = 11;

/// Compact per-expert descriptor. `tier`: 0 = VRAM resident (device pointers),
/// 1 = pinned host RAM (host pointers staged over PCIe 5.0).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Dsv41ExpertDesc {
    pub ptr_gate: u64,
    pub ptr_up: u64,
    pub ptr_down: u64,
    pub type_gate: i32,
    pub type_up: i32,
    pub type_down: i32,
    pub tier: i32,
}

/// Cumulative staging counters for one `Dsv41StagingCtx`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Dsv41StagingStats {
    pub hits: u64,
    pub copies: u64,
    pub evictions: u64,
    pub waves: u64,
    pub deduped_miss_pairs: u64,
}

/// Opaque host-side staging context.
#[repr(C)]
pub struct Dsv41StagingCtx {
    _private: [u8; 0],
}

/// Opaque shared Copy-Engine staging pool reused across sequentially executed layers.
/// Slots are tagged `(layer_id, expert_id)` so the pool acts as a cross-layer LRU cache.
#[repr(C)]
pub struct Dsv41SharedRing {
    _private: [u8; 0],
}

/// Opaque persistent device scratch for the Rung-1 zero-sync grouped MoE path.
#[repr(C)]
pub struct Dsv41GroupedWorkspace {
    _private: [u8; 0],
}

extern "C" {
    // ---- Geometry / size helpers ----
    pub fn dsv41_quant_block_bytes(type_: i32) -> i32;
    pub fn dsv41_expert_tensor_bytes(
        type_: i32,
        rows: i32,
        cols: i32,
        out_bytes: *mut u64,
    ) -> i32;
    pub fn dsv41_expert_blob_bytes(
        desc: *const Dsv41ExpertDesc,
        n_embd: i32,
        n_ff: i32,
        out_bytes: *mut u64,
    ) -> i32;
    pub fn dsv41_scratch_bytes(
        rows: i32,
        k: i32,
        n_embd: i32,
        n_ff: i32,
        out_xq_bytes: *mut u64,
        out_hq_bytes: *mut u64,
        out_h_bytes: *mut u64,
    ) -> i32;

    // ---- 1. Router ----
    pub fn dsv41_moe_route_sqrtsoftplus(
        logits: *const f32,
        bias: *const f32,
        out_ids: *mut i32,
        out_weights: *mut f32,
        rows: i32,
        n_expert: i32,
        k: i32,
        routed_scale: f32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 2. Native IQ MoE forward (single stream) ----
    pub fn dsv41_moe_forward(
        x_f32: *const f32,
        descs: *const Dsv41ExpertDesc,
        expert_ids: *const i32,
        expert_weights: *const f32,
        h_scratch: *mut f32,
        xq_scratch: *mut c_void,
        hq_scratch: *mut c_void,
        out_f32: *mut f32,
        rows: i32,
        n_embd: i32,
        n_ff: i32,
        k: i32,
        swiglu_limit: f32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 3. Dual-stream PCIe 5.0 expert staging ----
    pub fn dsv41_staging_create(
        out_ctx: *mut *mut Dsv41StagingCtx,
        descs_host: *const Dsv41ExpertDesc,
        n_expert: i32,
        n_embd: i32,
        n_ff: i32,
        ring_bytes: u64,
    ) -> i32;
    pub fn dsv41_staging_destroy(ctx: *mut Dsv41StagingCtx) -> i32;
    pub fn dsv41_shared_ring_create(
        out_ring: *mut *mut Dsv41SharedRing,
        ring_bytes: u64,
    ) -> i32;
    pub fn dsv41_shared_ring_destroy(ring: *mut Dsv41SharedRing) -> i32;
    pub fn dsv41_shared_ring_bytes(ring: *const Dsv41SharedRing) -> u64;
    pub fn dsv41_shared_ring_slot_bytes(ring: *const Dsv41SharedRing) -> u64;
    pub fn dsv41_shared_ring_num_slots(ring: *const Dsv41SharedRing) -> i32;
    pub fn dsv41_staging_create_shared(
        out_ctx: *mut *mut Dsv41StagingCtx,
        descs_host: *const Dsv41ExpertDesc,
        n_expert: i32,
        n_embd: i32,
        n_ff: i32,
        shared_ring: *mut Dsv41SharedRing,
        layer_id: u32,
    ) -> i32;
    pub fn dsv41_staging_create_with_shared_ring(
        out_ctx: *mut *mut Dsv41StagingCtx,
        descs_host: *const Dsv41ExpertDesc,
        n_expert: i32,
        n_embd: i32,
        n_ff: i32,
        shared_ring: *mut Dsv41SharedRing,
        layer_id: u32,
    ) -> i32;
    pub fn dsv41_staging_slot_bytes(ctx: *const Dsv41StagingCtx) -> u64;
    pub fn dsv41_staging_num_slots(ctx: *const Dsv41StagingCtx) -> i32;
    pub fn dsv41_staging_stats(
        ctx: *const Dsv41StagingCtx,
        out_hits: *mut u64,
        out_copies: *mut u64,
        out_evictions: *mut u64,
        out_waves: *mut u64,
    ) -> i32;
    pub fn dsv41_staging_stats_ex(
        ctx: *const Dsv41StagingCtx,
        out_stats: *mut Dsv41StagingStats,
    ) -> i32;
    pub fn dsv41_staging_reset_lru(ctx: *mut Dsv41StagingCtx) -> i32;

    pub fn dsv41_moe_forward_tiered(
        ctx: *mut Dsv41StagingCtx,
        x_f32: *const f32,
        descs_dev: *const Dsv41ExpertDesc,
        expert_ids_dev: *const i32,
        expert_weights_dev: *const f32,
        h_scratch: *mut f32,
        xq_scratch: *mut c_void,
        hq_scratch: *mut c_void,
        out_f32: *mut f32,
        rows: i32,
        k: i32,
        n_embd: i32,
        n_ff: i32,
        swiglu_limit: f32,
        stream_a: *mut c_void,
        stream_b: *mut c_void,
    ) -> i32;

    // ---- 4. UVA mapped-pinned host memory helpers ----
    pub fn dsv41_host_get_device_ptr(
        out_dev_ptr: *mut *mut c_void,
        host_ptr: *mut c_void,
    ) -> i32;
    pub fn dsv41_malloc_mapped_pinned(
        out_host_ptr: *mut *mut c_void,
        out_dev_ptr: *mut *mut c_void,
        bytes: usize,
    ) -> i32;
    pub fn dsv41_free_pinned(host_ptr: *mut c_void);

    // ---- 5. Rung-1 zero-sync expert-grouped MoE ----
    pub fn dsv41_grouped_ws_create(
        out_ws: *mut *mut Dsv41GroupedWorkspace,
        max_pairs: i32,
        n_expert: i32,
    ) -> i32;
    pub fn dsv41_grouped_ws_destroy(ws: *mut Dsv41GroupedWorkspace) -> i32;
    pub fn dsv41_grouped_ws_cold_reads_dev_ptr(
        ws: *const Dsv41GroupedWorkspace,
    ) -> *mut u64;
    pub fn dsv41_grouped_ws_reset_cold_reads(
        ws: *mut Dsv41GroupedWorkspace,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_moe_forward_grouped(
        ws: *mut Dsv41GroupedWorkspace,
        x_f32: *const f32,
        descs_dev: *const Dsv41ExpertDesc,
        expert_ids_dev: *const i32,
        expert_weights_dev: *const f32,
        h_scratch: *mut f32,
        xq_scratch: *mut c_void,
        hq_scratch: *mut c_void,
        out_f32: *mut f32,
        rows: i32,
        k: i32,
        n_embd: i32,
        n_ff: i32,
        swiglu_limit: f32,
        stream: *mut c_void,
        tc_iq: i32,
    ) -> i32;

    // ---- 6. Multi-session non-MoE ops (barbatos_dsv41_ops.h) ----
    pub fn dsv41_ops_hc_mixes_workspace_floats(n_rows: i32) -> u64;
    pub fn dsv41_ops_sparse_mqa_workspace_floats(n_rows: i32, n_sel: i32) -> u64;
    pub fn dsv41_ops_compress_workspace_bytes(n_rows: i32) -> u64;
    pub fn dsv41_ops_indexer_scores_bytes(n_rows: i32, score_cap: i32) -> u64;

    pub fn dsv41_hc_mixes_f32(
        x: *const f32,
        hc_fn: *const f32,
        hc_scale: *const f32,
        hc_base: *const f32,
        ws: *mut f32,
        coef: *mut f32,
        n_rows: i32,
        n_embd: i32,
        rms_eps: f32,
        hc_eps: f32,
        sinkhorn_iters: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_hc_pre_f32(
        x: *const f32,
        pre: *const f32,
        pre_stride: i32,
        out: *mut f32,
        n_rows: i32,
        n_embd: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_hc_post_f32(
        f: *const f32,
        x: *const f32,
        coef: *const f32,
        coef_stride: i32,
        out: *mut f32,
        n_rows: i32,
        n_embd: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_hc_expand_f32(
        emb: *const f32,
        x: *mut f32,
        n_rows: i32,
        n_embd: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn dsv41_engram_rows_to_f32(
        rows: *const c_void,
        row_bytes: i32,
        type_id: i32,
        n_rows: i32,
        out_f32: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_engram_project_bf16_f32(
        rows_f32: *const f32,
        engram_kv_bf16: *const u16,
        kv_out: *mut f32,
        n_rows: i32,
        n_embd: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_engram_gate_add_f32(
        kv: *const f32,
        gate_w: *const f32,
        keep: *const f32,
        x: *mut f32,
        n_rows: i32,
        n_embd: i32,
        rms_eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn dsv41_kv_window_write_f32(
        kv_raw: *const f32,
        norm_w: *const f32,
        slot_ids: *const i32,
        positions: *const i32,
        slot_swa_ptrs: *const u64,
        n_rows: i32,
        rms_eps: f32,
        rope_freq: *const f32,
        kv_out: *mut f32,
        fp8: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_compress_kv_write_f32(
        ckv: *const f32,
        csc: *const f32,
        norm_w: *const f32,
        slot_ids: *const i32,
        positions: *const i32,
        slot_kv_ptrs: *const u64,
        slot_state_kv_ptrs: *const u64,
        slot_state_score_ptrs: *const u64,
        comp_pre: *mut f32,
        row_of: *mut i32,
        n_rows: i32,
        n_slots: i32,
        ratio: i32,
        rms_eps: f32,
        rope_freq: *const f32,
        fp8: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_index_key_write_f32(
        comp_pre: *const f32,
        row_of: *const i32,
        slot_ids: *const i32,
        positions: *const i32,
        slot_ik_ptrs: *const u64,
        w_idx_k: *const c_void,
        w_idx_k_bf16: i32,
        idx_k_norm_w: *const f32,
        n_rows: i32,
        ratio: i32,
        rms_eps: f32,
        rope_freq: *const f32,
        fp8: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn dsv41_q_rope_inplace_f32(
        q_full: *mut f32,
        positions: *const i32,
        rope_freq: *const f32,
        n_rows: i32,
        n_head: i32,
        head_dim: i32,
        rope_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn dsv41_idx_rope_round_f32(
        iq: *mut f32,
        positions: *const i32,
        n_rows: i32,
        rope_freq: *const f32,
        fp8: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_idx_score_f32(
        iq: *const f32,
        iw: *const f32,
        positions: *const i32,
        slot_ids: *const i32,
        slot_ik_ptrs: *const u64,
        n_rows: i32,
        score_cap: i32,
        ratio: i32,
        block_size: i32,
        blk_ok: *const u8,
        blk_ld: i32,
        w_scale: f32,
        scores: *mut f32,
        fp8: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_idx_mark_blocks_f32(
        cand_ids: *const i32,
        cand_n: *const i32,
        n_rows: i32,
        n_blk: i32,
        positions: *const i32,
        score_cap: i32,
        ratio: i32,
        block_size: i32,
        blk_ok: *mut u8,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_idx_block_max_f32(
        scores: *const f32,
        positions: *const i32,
        n_rows: i32,
        score_cap: i32,
        ratio: i32,
        block_size: i32,
        bscore: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_idx_topk_f32(
        scores: *const f32,
        score_cap: i32,
        k: i32,
        out_ids: *mut i32,
        out_ld: i32,
        out_n: *mut i32,
        positions: *const i32,
        n_rows: i32,
        ratio: i32,
        block_size: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn dsv41_sparse_mqa_f32(
        q: *const f32,
        slot_swa_ptrs: *const u64,
        slot_kv_ptrs: *const u64,
        slot_ids: *const i32,
        positions: *const i32,
        sel: *const i32,
        comp_limit: *const i32,
        n_rows: i32,
        n_sel: i32,
        ratio: i32,
        sinks: *const f32,
        scale: f32,
        rope_step: *const f32,
        rope_mscale: f32,
        out: *mut f32,
        workspace: *mut f32,
        fmt: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_attn_out_grouped_a_f32(
        attn: *const f32,
        wo_a: *const c_void,
        wo_a_bf16: i32,
        oa: *mut f32,
        n_rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_attn_out_grouped_b_f32(
        oa: *const f32,
        wo_b: *const c_void,
        wo_b_bf16: i32,
        out: *mut f32,
        n_rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_attn_out_grouped_f32(
        attn: *const f32,
        wo_a: *const c_void,
        wo_a_bf16: i32,
        wo_b: *const c_void,
        wo_b_bf16: i32,
        oa: *mut f32,
        out: *mut f32,
        n_rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_attn_out_grouped_a_q8_0_soa_f32(
        attn: *const f32,
        wo_a_q8_0_soa: *const c_void,
        oa: *mut f32,
        n_rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_swiglu_clamped_f32(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n_elems: i32,
        limit: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn dsv41_gemm_f32_f32(
        w_f32: *const f32,
        x_f32: *const f32,
        y_f32: *mut f32,
        n_rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
}
