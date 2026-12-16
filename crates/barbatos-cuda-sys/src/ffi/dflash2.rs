//! Qwen4 (`barbatos_qdf2_*`) and Inkling-2 (`barbatos_dflash2_*`) DFlash2 speculative drafter FFI.

use std::ffi::c_void;

extern "C" {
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
    pub fn barbatos_qdf2_block_inputs_norm_q8_batch(
        emb_bf16: *const u16,
        meta_dev: *const i32,
        mask_vec: *const f32,
        l0_attn_norm: *const f32,
        df2_eps: f32,
        batch: i32,
        x_out: *mut f32,
        xn_out: *mut f32,
        act_q8_out: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_qdf2_conv2_pre_q8_batch(
        z: *const f32,
        dyn_w: *const f32,
        base: *const f32,
        batch: i32,
        act_q8_out: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_qdf2_conv2_post_add_norm_q8_batch(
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
    pub fn barbatos_qdf2_block_qk_prep_batch(
        q: *const f32,
        kb: *const f32,
        vb: *const f32,
        q_norm: *const f32,
        k_norm: *const f32,
        eps: f32,
        rope_base: f32,
        meta_dev: *const i32,
        q_rot_out: *mut f32,
        k_rings_dev: *const u64,
        v_rings_dev: *const u64,
        batch: i32,
        cap: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_qdf2_block_attn_q8_batch(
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
    pub fn barbatos_qdf2_norm_draft_rows_batch(
        x: *const f32,
        norm_w: *const f32,
        eps: f32,
        batch: i32,
        n_drafts: i32,
        hd_out: *mut f32,
        hd_q8_out: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_qdf2_select_batch(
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
    #[cfg(not(target_os = "macos"))]
    pub fn barbatos_qdf2_select_sampled_batch(
        meta_dev: *const i32,
        cand: *const i32,
        tail_lse: *const f32,
        g: *const f32,
        pred: *const u16,
        succ: *const u16,
        sample_params_dev: *const c_void,
        batch: i32,
        n_drafts: i32,
        cap: f32,
        ids_out: *mut i32,
        conf_out: *mut f32,
        draft_q_ids_out: *mut i32,
        draft_q_probs_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_qdf2_pack_taps_q8_1_indexed(
        tap: *const f32,
        tap_stride_rows: i32,
        commit_meta: *const i32,
        total_rows: i32,
        out_q8_1: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_qdf2_kv_commit_all_layers_batch(
        kb: *const f32,
        vb: *const f32,
        k_norm_ptrs: *const u64,
        eps: f32,
        rope_base: f32,
        commit_meta: *const i32,
        k_rings_dev: *const u64,
        v_rings_dev: *const u64,
        n_layers: i32,
        batch: i32,
        total_rows: i32,
        cap: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_qdf2_top16_mapped(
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
    pub fn barbatos_qdf2_apply_penalties_mapped_f32(
        logits: *mut f32,
        rows: i32,
        n_cols: i32,
        base_rows: i32,
        special_tok_ids_dev: *const i32,
        descs_dev: *const c_void,
        token_ids_dev: *const i32,
        token_counts_dev: *const u16,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(not(target_os = "macos"))]
    pub fn barbatos_qdf2_block_attn_q8_tc_batch(
        q_rot: *const f32,
        k_rings_dev: *const u64,
        v_rings_dev: *const u64,
        meta_dev: *const i32,
        batch: i32,
        cap: i32,
        window: i32,
        out_rows_per_blk: i32,
        out_q8: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(not(target_os = "macos"))]
    pub fn barbatos_qdf2_block_attn_q8_tc(
        q_rot: *const f32,
        k_ring: *const u16,
        v_ring: *const u16,
        meta_dev: *const i32,
        cap: i32,
        window: i32,
        out_rows_per_blk: i32,
        out_q8: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(not(target_os = "macos"))]
    pub fn barbatos_qdf2_block_attn_q8_batch_rows(
        q_rot: *const f32,
        k_rings_dev: *const u64,
        v_rings_dev: *const u64,
        meta_dev: *const i32,
        batch: i32,
        cap: i32,
        window: i32,
        out_rows_per_blk: i32,
        out_q8: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(not(target_os = "macos"))]
    pub fn barbatos_qdf2_conv2_pre_q8_strided(
        z: *const f32,
        dyn_w: *const f32,
        base: *const f32,
        batch: i32,
        rows_per_blk: i32,
        act_q8_out: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(not(target_os = "macos"))]
    pub fn barbatos_qdf2_conv2_post_add_norm_q8_strided(
        z: *const f32,
        dyn_w: *const f32,
        base: *const f32,
        x: *mut f32,
        norm_w: *const f32,
        eps: f32,
        batch: i32,
        rows_per_blk: i32,
        dyn_stride_per_blk: i32,
        xn_out: *mut f32,
        act_q8_out: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(not(target_os = "macos"))]
    pub fn barbatos_qdf2_apply_penalties_invmap_f32(
        logits: *mut f32,
        rows: i32,
        n_cols: i32,
        n_vocab: i32,
        tok_to_col_dev: *const i32,
        descs_dev: *const c_void,
        token_ids_dev: *const i32,
        token_counts_dev: *const u16,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(not(target_os = "macos"))]
    pub fn barbatos_qdf2_gather_q8_soa_rows(
        src_q8_soa: *const c_void,
        src_rows: i32,
        col_map_dev: *const i32,
        dst_rows: i32,
        dim: i32,
        dst_q8_soa: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(not(target_os = "macos"))]
    pub fn barbatos_qdf2_gather_nvfp4_rows(
        src_nvfp4: *const c_void,
        src_rows: i32,
        col_map_dev: *const i32,
        dst_rows: i32,
        row_bytes: i32,
        dst_nvfp4: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(feature = "inkling2")]
    // DFlash2 Block-8 Speculative Drafter
    pub fn barbatos_dflash2_make_mask(
        emb_bf16: *const u16,
        mask_id: i32,
        embed_norm: *const f32,
        eps: f32,
        mask_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(feature = "inkling2")]
    pub fn barbatos_dflash2_gather_q8_soa_rows(
        src_bf16: *const u16,
        ids: *const i32,
        dst_q8_soa: *mut c_void,
        n_short: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(feature = "inkling2")]
    pub fn barbatos_dflash2_pack_taps_q8_1(
        tap: *const f32,
        tap_stride_rows: i32,
        row0: i32,
        rows: i32,
        out_q8_1: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(feature = "inkling2")]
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
    #[cfg(feature = "inkling2")]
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
    #[cfg(feature = "inkling2")]
    pub fn barbatos_dflash2_conv2_pre_q8(
        z: *const f32,
        dyn_w: *const f32,
        base: *const f32,
        batch: i32,
        act_q8_out: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(feature = "inkling2")]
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
    #[cfg(feature = "inkling2")]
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
    #[cfg(feature = "inkling2")]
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
    #[cfg(feature = "inkling2")]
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
    #[cfg(feature = "inkling2")]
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
    #[cfg(feature = "inkling2")]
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
}
