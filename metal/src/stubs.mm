#include "barbatos_metal_internal.h"

// Auto-generated stubs for C ABI functions not yet implemented on Metal.
// As each module (dense_gemv, moe, qwen4_hc, qwen4_gdn, qwen4_qsa, qwen4_ple)
// lands, its functions are removed from this file.

extern "C" {

int32_t barbatos_embed_rmsnorm_bf16( const uint16_t* embed_bf16, const float* norm_w, const int32_t* token_ids, float* out_f32, int32_t rows, int32_t n_embd, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_embed_rmsnorm_bf16: not yet implemented on Metal backend");
}

int32_t barbatos_rmsnorm_f32( const float* x, const float* w, float* out, int32_t rows, int32_t dim, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_rmsnorm_f32: not yet implemented on Metal backend");
}

int32_t barbatos_q8_0_gemm_f32( const void* w_q8_0, const float* x_f32, float* out_f32, int32_t rows, int32_t out_dim, int32_t in_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_q8_0_gemm_f32: not yet implemented on Metal backend");
}

int32_t barbatos_quantize_q8_1_f32( const float* x_f32, void* x_q8_1, int32_t rows, int32_t in_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_quantize_q8_1_f32: not yet implemented on Metal backend");
}

int32_t barbatos_q8_0_soa_gemm_preq_f32( const void* w_q8_soa, const void* x_q8_1, float* out_f32, int32_t rows, int32_t out_dim, int32_t in_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_q8_0_soa_gemm_preq_f32: not yet implemented on Metal backend");
}

int32_t barbatos_q8_0_soa_swiglu_preq_f32( const void* w_gate_soa, const void* w_up_soa, const void* x_q8_1, float* out_f32, int32_t rows, int32_t n_ff, int32_t in_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_q8_0_soa_swiglu_preq_f32: not yet implemented on Metal backend");
}

int32_t barbatos_q8_0_soa_gemm_q6_preq_f32( const void* w0, float* out0, int32_t d0, const void* w1, float* out1, int32_t d1, const void* w2, float* out2, int32_t d2, const void* w3, float* out3, int32_t d3, const void* w4, float* out4, int32_t d4, const void* w5, float* out5, int32_t d5, const void* x_q8_1, int32_t rows, int32_t in_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_q8_0_soa_gemm_q6_preq_f32: not yet implemented on Metal backend");
}

int32_t barbatos_q8_0_gemm_preq_f32( const void* w_q8_0, const void* x_q8_1, float* out_f32, int32_t rows, int32_t out_dim, int32_t in_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_q8_0_gemm_preq_f32: not yet implemented on Metal backend");
}

int32_t barbatos_q8_0_gemm_q4_preq_f32( const void* w0, float* out0, int32_t d0, const void* w1, float* out1, int32_t d1, const void* w2, float* out2, int32_t d2, const void* w3, float* out3, int32_t d3, const void* x_q8_1, int32_t rows, int32_t in_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_q8_0_gemm_q4_preq_f32: not yet implemented on Metal backend");
}

int32_t barbatos_bf16_gemm_f32( const uint16_t* w_bf16, const float* x_f32, float* out_f32, int32_t rows, int32_t out_dim, int32_t in_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_bf16_gemm_f32: not yet implemented on Metal backend");
}

int32_t barbatos_f32_gemm_f32( const float* w_f32, const float* x_f32, float* out_f32, int32_t rows, int32_t out_dim, int32_t in_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_f32_gemm_f32: not yet implemented on Metal backend");
}

int32_t barbatos_attnres_mix( const float* const* state_ptrs_host, int32_t n_states, const float* queries, int32_t n_queries, int32_t rows, int32_t dim, float eps, float* out, int64_t out_stride, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_attnres_mix: not yet implemented on Metal backend");
}

int32_t barbatos_ctrl_pair_norm( const float* dest, const float* msg, float* pair_out, int32_t rows, int32_t dim, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_ctrl_pair_norm: not yet implemented on Metal backend");
}

int32_t barbatos_ctrl_blend( const float* dest, const float* msg, const float* gain_out, const float* forget_out, float* out, int32_t rows, int32_t dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_ctrl_blend: not yet implemented on Metal backend");
}

int32_t barbatos_ctrl_gain_forget_blend_bf16( const float* dest, const float* msg, const float* z_f32, const uint16_t* gain_bf16, const uint16_t* forget_bf16, float* out, int32_t rows, int32_t dim, int32_t rank, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_ctrl_gain_forget_blend_bf16: not yet implemented on Metal backend");
}

int32_t barbatos_ctrl_pair_norm_3x( const float* dest_base, int32_t dest_is_distinct, const float* msg_base, float* pair_out_3x, int32_t rows, int32_t dim, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_ctrl_pair_norm_3x: not yet implemented on Metal backend");
}

int32_t barbatos_ctrl_down_bf16( const uint16_t* down0, const uint16_t* down1, const uint16_t* down2, const float* pair_in, float* z_out, int32_t n_slots, int32_t rows, int32_t rank, int32_t in_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_ctrl_down_bf16: not yet implemented on Metal backend");
}

int32_t barbatos_ctrl_gfb_3x_bf16( const float* dest_base, int32_t dest_is_distinct, const float* msg_base, const float* z_3x, const uint16_t* g0, const uint16_t* f0, const uint16_t* g1, const uint16_t* f1, const uint16_t* g2, const uint16_t* f2, float* out_3x, int32_t rows, int32_t dim, int32_t rank, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_ctrl_gfb_3x_bf16: not yet implemented on Metal backend");
}

int32_t barbatos_rmsnorm_multi_f32( const float* x_base, const float* w0, const float* w1, const float* w2, float* out_base, void* q8_1_out_base, int32_t n_slots, int32_t rows, int32_t dim, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_rmsnorm_multi_f32: not yet implemented on Metal backend");
}

int32_t barbatos_attn_prep_and_store( const float* yq, const float* yr, const float* yk, const float* yv, const float* yk_taps, const float* yv_taps, const float* k_conv_w, const float* v_conv_w, const float* q_clip_w, const float* r_clip_w, float* k_ring, float* v_ring, const int32_t* pos, int32_t rows, int32_t is_full, float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps, uint8_t* swa_k_fp8, uint8_t* swa_v_fp8, int32_t swa_cap, uint8_t* fp8_page_pool, const uint32_t* page_ids, int32_t full_visit_idx, float* q_out, float* r_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_attn_prep_and_store: not yet implemented on Metal backend");
}

int32_t barbatos_attn_prep_and_store_batch( const float* yq, const float* yr, const float* yk, const float* yv, const float* yk_taps, const float* yv_taps, const float* k_conv_w, const float* v_conv_w, const float* q_clip_w, const float* r_clip_w, const uint64_t* k_ring_tbl, const uint64_t* v_ring_tbl, const uint64_t* swa_k_tbl, const uint64_t* swa_v_tbl, const int32_t* batch_slots, int32_t batch_page_stride, const int32_t* pos, int32_t rows, int32_t is_full, float qk_clip, float rel_clip, float log_floor, float log_alpha, float eps, int32_t swa_cap, uint8_t* fp8_page_pool, const uint32_t* batch_page_ids, int32_t full_visit_idx, float* q_out, float* r_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_attn_prep_and_store_batch: not yet implemented on Metal backend");
}

int32_t barbatos_post_conv_resid( const float* x, const float* taps, float* ring, const float* resid, const int32_t* pos, float* out, int32_t rows, int32_t dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_post_conv_resid: not yet implemented on Metal backend");
}

int32_t barbatos_post_conv_resid_batch( const float* x, const float* taps, const uint64_t* ring_tbl, const int32_t* batch_slots, const float* resid, const int32_t* pos, float* out, int32_t rows, int32_t dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_post_conv_resid_batch: not yet implemented on Metal backend");
}

int32_t barbatos_attnres_rmsnorm_q8_1row( const float* const* state_ptrs_host, int32_t n_states, const float* queries, int32_t n_queries, const float* w0, const float* w1, const float* w2, void* q8_1_out_base, int32_t rows, int32_t dim, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_attnres_rmsnorm_q8_1row: not yet implemented on Metal backend");
}

int32_t barbatos_loop_pre_ctrl_1row( const float* bank0, const float* bank1, const float* msg_query, const float* const* state_ptrs_host, int32_t n_states, const float* attn_res_query, int32_t n_in, float* msgs_out, float* mix_out, float* pair_out_3x, int32_t rows, int32_t dim, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_loop_pre_ctrl_1row: not yet implemented on Metal backend");
}

int32_t barbatos_post_conv_attnres_rmsnorm_1row( const float* x, const float* taps, float* ring, const float* resid_add, const int32_t* pos, float* resid_out, const float* const* prior_block_ptrs_host, int32_t n_prior_blocks, const float* res_query, const float* norm_w, const float* msg3_for_pair, float* pair_out, float* final_out, int32_t rows, int32_t dim, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_post_conv_attnres_rmsnorm_1row: not yet implemented on Metal backend");
}

int32_t barbatos_post_conv_attnres_rmsnorm_batch( const float* x, const float* taps, const uint64_t* ring_tbl, const int32_t* batch_slots, const float* resid_add, const int32_t* pos, float* resid_out, const float* const* prior_block_ptrs_host, int32_t n_prior_blocks, const float* res_query, const float* norm_w, const float* msg3_for_pair, float* pair_out, float* final_out, int32_t rows, int32_t dim, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_post_conv_attnres_rmsnorm_batch: not yet implemented on Metal backend");
}

int32_t barbatos_logit_softcap_f32(float* logits, int32_t n, float cap, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_logit_softcap_f32: not yet implemented on Metal backend");
}

int32_t barbatos_swa_attn_f32( const float* q, const float* r, const float* sink, const float* gate, const float* rel_table, const uint8_t* k_ring_fp8, const uint8_t* v_ring_fp8, const int32_t* pos, int32_t rows, int32_t swa_cap, int32_t window, float* out, void* out_q8_1, float* splitk_scratch, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_swa_attn_f32: not yet implemented on Metal backend");
}

int32_t barbatos_swa_attn_batch_f32( const float* q, const float* r, const float* sink, const float* gate, const float* rel_table, const uint64_t* k_ring_tbl, const uint64_t* v_ring_tbl, const int32_t* batch_slots, const int32_t* pos, int32_t rows, int32_t swa_cap, int32_t window, float* out, void* out_q8_1, float* splitk_scratch, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_swa_attn_batch_f32: not yet implemented on Metal backend");
}

int32_t barbatos_paged_full_attn_f32( const float* q, const float* r, const float* sink, const float* gate, const float* rel_table, const uint8_t* fp8_page_pool, const uint8_t* res2_page_pool, const uint32_t* page_ids, const uint32_t* res2_page_ids, const uint8_t* page_encodings, const int32_t* pos, int32_t rows, int32_t full_visit_idx, int32_t anchor_visit_idx, int32_t res_slot_idx, float* out, void* out_q8_1, float* splitk_scratch, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_paged_full_attn_f32: not yet implemented on Metal backend");
}

int32_t barbatos_paged_full_attn_batch_f32( const float* q, const float* r, const float* sink, const float* gate, const float* rel_table, const uint8_t* fp8_page_pool, const uint8_t* res2_page_pool, const uint32_t* batch_page_ids, const uint32_t* batch_res2_page_ids, const uint8_t* batch_page_encodings, int32_t batch_page_stride, const int32_t* pos, int32_t rows, int32_t full_visit_idx, int32_t anchor_visit_idx, int32_t res_slot_idx, float* out, void* out_q8_1, float* splitk_scratch, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_paged_full_attn_batch_f32: not yet implemented on Metal backend");
}

int32_t barbatos_residual_compact_page( const uint8_t* fp8_page_pool, uint32_t src_fp8_page_id, uint8_t* res2_page_pool, uint32_t dst_res2_page_id, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_residual_compact_page: not yet implemented on Metal backend");
}

int32_t barbatos_moe_route_sigmoid( const float* logits, const float* bias, int32_t* out_ids, float* out_weights, int32_t rows, int32_t n_expert, int32_t k, float weight_scale, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_moe_route_sigmoid: not yet implemented on Metal backend");
}

int32_t barbatos_moe_route_softmax( const float* logits, int32_t* out_ids, float* out_weights, int32_t rows, int32_t n_expert, int32_t k, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_moe_route_softmax: not yet implemented on Metal backend");
}

int32_t barbatos_moe_forward_overlay( const float* x_f32, const int32_t* expert_ids, const float* expert_weights, const uint64_t* expert_ptrs, float* scratch_gu, float* out_f32, void* scratch_q8_1, int32_t rows, int32_t n_embd, int32_t n_ff, int32_t k, int32_t quant_type, float gate_softcap, float up_softcap, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_moe_forward_overlay: not yet implemented on Metal backend");
}

int32_t barbatos_dflash2_make_mask( const uint16_t* emb_bf16, int32_t mask_id, const float* embed_norm, float eps, float* mask_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_dflash2_make_mask: not yet implemented on Metal backend");
}

int32_t barbatos_dflash2_gather_q8_soa_rows( const uint16_t* src_bf16, const int32_t* ids, void* dst_q8_soa, int32_t n_short, int32_t dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_dflash2_gather_q8_soa_rows: not yet implemented on Metal backend");
}

int32_t barbatos_dflash2_gather_bf16_rows( const uint16_t* src_bf16, const int32_t* ids, uint16_t* dst_bf16, int32_t n_short, int32_t dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_dflash2_gather_bf16_rows: not yet implemented on Metal backend");
}

int32_t barbatos_dflash2_pack_taps_q8_1( const float* tap, int32_t tap_stride_rows, int32_t row0, int32_t rows, void* out_q8_1, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_dflash2_pack_taps_q8_1: not yet implemented on Metal backend");
}

int32_t barbatos_dflash2_kv_commit( const float* kb, const float* vb, const float* k_norm, float eps, float rope_base, const int32_t* pos_dev, int32_t rows, uint16_t* k_ring, uint16_t* v_ring, int32_t cap, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_dflash2_kv_commit: not yet implemented on Metal backend");
}

int32_t barbatos_dflash2_block_inputs_norm_q8( const uint16_t* emb_bf16, const int32_t* meta_dev, const float* embed_norm, float target_eps, const float* mask_vec, const float* l0_attn_norm, float df2_eps, int32_t batch, float* x_out, float* xn_out, void* act_q8_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_dflash2_block_inputs_norm_q8: not yet implemented on Metal backend");
}

int32_t barbatos_dflash2_conv2_pre_q8( const float* z, const float* dyn, const float* base, int32_t batch, void* act_q8_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_dflash2_conv2_pre_q8: not yet implemented on Metal backend");
}

int32_t barbatos_dflash2_conv2_post_add_norm_q8( const float* z, const float* dyn, const float* base, float* x, const float* norm_w, float eps, int32_t batch, float* xn_out, void* act_q8_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_dflash2_conv2_post_add_norm_q8: not yet implemented on Metal backend");
}

int32_t barbatos_dflash2_block_qk_prep( const float* q, const float* kb, const float* vb, const float* q_norm, const float* k_norm, float eps, float rope_base, const int32_t* meta_dev, int32_t batch, float* q_rot_out, const uint64_t* k_rings_dev, const uint64_t* v_rings_dev, int32_t cap, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_dflash2_block_qk_prep: not yet implemented on Metal backend");
}

int32_t barbatos_dflash2_block_attn_q8( const float* q_rot, const uint64_t* k_rings_dev, const uint64_t* v_rings_dev, const int32_t* meta_dev, int32_t batch, int32_t cap, int32_t window, void* out_q8, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_dflash2_block_attn_q8: not yet implemented on Metal backend");
}

int32_t barbatos_dflash2_norm_draft_rows( const float* x, const float* norm_w, float eps, int32_t batch, int32_t n_drafts, float* hd_out, void* hd_q8_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_dflash2_norm_draft_rows: not yet implemented on Metal backend");
}

int32_t barbatos_dflash2_top16( const float* logits, int32_t n_drafts, int32_t n_vocab, int32_t n_cols, const int32_t* col_map, float cap, void* scratch, int32_t* cand_out, float* tail_lse_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_dflash2_top16: not yet implemented on Metal backend");
}

int32_t barbatos_dflash2_select( const int32_t* meta_dev, const int32_t* cand, const float* tail_lse, const float* g, const uint16_t* pred, const uint16_t* succ, int32_t batch, int32_t n_drafts, float cap, int32_t* ids_out, float* conf_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_dflash2_select: not yet implemented on Metal backend");
}

int32_t barbatos_embed_bf16_f32( const uint16_t* embed_bf16, const int32_t* token_ids, float* out_f32, int32_t rows, int32_t n_embd, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_embed_bf16_f32: not yet implemented on Metal backend");
}

int32_t barbatos_shared_expert_gate_add_f32( float* out_inout, const float* shexp_out, const float* gate_scalar, int32_t rows, int32_t dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_shared_expert_gate_add_f32: not yet implemented on Metal backend");
}

int32_t barbatos_silu_mul_f32( const float* gate, const float* up, float* out, int32_t n, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_silu_mul_f32: not yet implemented on Metal backend");
}

int32_t barbatos_topk_logits_f32( const float* logits, int32_t* out_ids, float* out_probs, float* out_entropy, float* out_margin, int32_t rows, int32_t vocab, int32_t k, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_topk_logits_f32: not yet implemented on Metal backend");
}

int32_t barbatos_platos_key_inject_f32( float* h_inout, const float* peer_proj, const float* gate_logit, int32_t rows, int32_t dim, float g_max, float bias_g, float lambda_div, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_platos_key_inject_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_expand_f32( const float* x, float* h_out, int32_t rows, int32_t h_dim, int32_t hc_count, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_expand_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_group_rmsnorm_f32( const float* h, const float* w, float* out, int32_t rows, int32_t h_dim, int32_t hc_count, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_group_rmsnorm_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_silu_div_f32( float* z, int32_t rows, int32_t lowrank, int32_t hc_count, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_silu_div_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_mix_f32( const float* h_norm, const float* up_logits, float* mixed_out, int32_t rows, int32_t h_dim, int32_t hc_count, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_mix_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_inject_add_f32( float* h_inout, const float* branch_out, const float* inj_logits, int32_t rows, int32_t h_dim, int32_t hc_count, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_inject_add_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_loop_exit_blend_f32( const float* h_pass0, float* h_pass1_inout, int32_t n_elems, float alpha, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_loop_exit_blend_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_loop_adaptive_blend_f32( const float* h_pass0, float* h_pass1_inout, float* out_drift, int32_t rows, int32_t h_dim, int32_t hc_count, float alpha_base, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_loop_adaptive_blend_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_loop_v4_entry_prep_f32( const float* anchor, const float* s_prev, const float* norm_a_w1p, const float* norm_s_w1p, float* cat_out, float* s_hat_out, int32_t rows, int32_t h_dim, int32_t hc_count, int32_t s_hat_rms_match, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_loop_v4_entry_prep_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_loop_v4_entry_finish_f32( const float* anchor, const float* s_hat, const float* delta, const float* gs_tanh, const float* gm_eff, float* h_out, int32_t rows, int32_t h_dim, int32_t hc_count, int32_t delta_rms_match, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_loop_v4_entry_finish_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_loop_v4_mixer_finish_f32( float* h_inout, const float* delta, const float* one_plus_dk_eff, const float* gamma_eff, int32_t rows, int32_t h_dim, int32_t hc_count, int32_t delta_rms_match, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_loop_v4_mixer_finish_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_loop_v4_loop_cd_f32( float* h_inout, const float* h_ref, int32_t rows, int32_t h_dim, int32_t hc_count, int32_t per_stream, float omega, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_loop_v4_loop_cd_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_down_silu_inject_1row_f32( const uint16_t* down_bf16, const uint16_t* inject_bf16, const float* h_norm, float* z_out, float* inj_out, int32_t lowrank, int32_t hc_dim, int32_t hc_count, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_down_silu_inject_1row_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_up_mix_1row_f32( const uint16_t* up_bf16, const float* hc_z, const float* h_norm, float* mixed_out, int32_t h_dim, int32_t lowrank, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_up_mix_1row_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32( const float* h, const float* w, float* out_f32, void* out_q8, int32_t h_dim, int32_t hc_count, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_inject_rmsnorm_q8_1row_f32( float* h_inout, const float* branch_out, const float* inj_logits, const float* next_norm_w, float* out_f32, void* out_q8, int32_t h_dim, int32_t hc_count, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_inject_rmsnorm_q8_1row_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_norm_gate_q8_1row_f32( const float* x_in, const float* z, const float* norm_w, void* out_q8, int32_t num_v_heads, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_norm_gate_q8_1row_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_conv1d_silu_batch_f32( const float* qkv_in, const float* conv_w, const uint64_t* conv_ptrs, float* qkv_out, int32_t batch, int32_t conv_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_conv1d_silu_batch_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_recurrence_batch_f32( const float* qkv_silu, const float* alpha, const float* beta_raw, const float* ssm_a, const float* dt_bias, const uint64_t* ssm_ptrs, float* out, int32_t batch, int32_t num_k_heads, int32_t num_v_heads, int32_t head_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_recurrence_batch_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32( const float* qkv_in, const float* conv_w, const uint64_t* conv_ptrs, float* conv_snaps_visit, float* qkv_out, int32_t batch, int32_t k_steps, int32_t conv_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_recurrence_batch_log_f32( const float* qkv_silu, const float* alpha, const float* beta_raw, const float* ssm_a, const float* dt_bias, const uint64_t* ssm_ptrs, float* gdn_log_visit, float* out, int32_t batch, int32_t k_steps, int32_t num_k_heads, int32_t num_v_heads, int32_t head_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_recurrence_batch_log_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_commit_batch_all_f32( const uint64_t* ssm_ptrs_all, const float* gdn_log_all, const int32_t* keep_lens, int32_t n_lin, int32_t batch, int32_t k_steps, int32_t num_k_heads, int32_t num_v_heads, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_commit_batch_all_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_conv_commit_batch_all_f32( const uint64_t* conv_ptrs_all, const float* conv_snaps_all, const int32_t* keep_lens, int32_t n_lin, int32_t batch, int32_t k_steps, int32_t conv_elems, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_conv_commit_batch_all_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_prep_all_1row_f32( const float* q_proj, const float* k_proj, const float* v_proj, const float* q_norm, const float* k_norm, const float* idx_q_in, const float* idx_k_in, const float* idx_q_norm, const float* idx_k_norm, float* q_out, float* gate_out, uint8_t* k_cache, uint8_t* v_cache, float* idx_q_out, float* idx_k_raw_cache, uint8_t* idx_k_blk_cache, int32_t pos_start, const int32_t* pos_dev, int32_t max_ctx, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_rot, float rope_theta, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_prep_all_1row_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_f32( const float* q, const float* gate, const uint8_t* k_cache, const uint8_t* v_cache, const float* idx_q, const uint8_t* idx_k_blk, void* out_q8, void* split_scratch, int32_t pos_start, const int32_t* pos_dev, int32_t n_head, int32_t n_head_kv, int32_t budget, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_prep_all_batch_f32( const float* q_proj, const float* k_proj, const float* v_proj, const float* q_norm, const float* k_norm, const float* idx_q_in, const float* idx_k_in, const float* idx_q_norm, const float* idx_k_norm, float* q_out, float* gate_out, float* idx_q_out, const void* slots_dev, const int32_t* pos_dev, int32_t b_len, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t n_rot, float rope_theta, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_prep_all_batch_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32( const float* q, const float* gate, const float* idx_q, const void* slots_dev, void* out_q8, void* split_scratch, const int32_t* pos_dev, int32_t b_len, int32_t n_head, int32_t n_head_kv, int32_t budget, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32: not yet implemented on Metal backend");
}

int32_t barbatos_moe_route_softmax_zero_1row( const float* logits, int32_t* out_ids, float* out_weights, float* out_zero, int32_t zero_elems, int32_t n_expert, int32_t k, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_moe_route_softmax_zero_1row: not yet implemented on Metal backend");
}

int32_t barbatos_moe_forward_nvfp4_1row_prezeroed( const float* x_f32, const int32_t* expert_ids, const float* expert_weights, const uint64_t* expert_ptrs, float* scratch_gu, float* out_f32, int32_t n_embd, int32_t n_ff, int32_t k, float gate_softcap, float up_softcap, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_moe_forward_nvfp4_1row_prezeroed: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_down_q8_silu_inject_1row_f32( const void* down_q8_soa, const uint16_t* inject_bf16, const void* h_q8, const float* h_norm, float* z_out, float* inj_out, int32_t lowrank, int32_t hc_dim, int32_t hc_count, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_down_q8_silu_inject_1row_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_up_q8_mix_1row_f32( const void* up_q8_soa, const float* hc_z, const float* h_norm, float* mixed_out, int32_t h_dim, int32_t lowrank, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_up_q8_mix_1row_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_up_q8_mix_q8_1row_f32( const void* up_q8_soa, const float* hc_z, const float* h_norm, float* mixed_out, void* q8_out, int32_t h_dim, int32_t lowrank, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_up_q8_mix_q8_1row_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_conv1d_silu_f32( const float* qkv_in, const float* conv_w, float* conv_state, float* qkv_out, int32_t rows, int32_t conv_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_conv1d_silu_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_recurrence_f32( const float* qkv_silu, const float* alpha, const float* beta_raw, const float* ssm_a, const float* dt_bias, float* ssm_state, float* out, int32_t rows, int32_t num_k_heads, int32_t num_v_heads, int32_t head_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_recurrence_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_norm_gate_f32( float* x_inout, const float* z, const float* norm_w, int32_t rows, int32_t num_v_heads, int32_t head_dim, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_norm_gate_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_q_prep_f32( const float* q_proj, const float* q_norm, float* q_out, float* gate_out, int32_t rows, int32_t pos_start, int32_t n_head, int32_t head_dim, int32_t n_rot, float rope_theta, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_q_prep_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_kv_commit_f32( const float* k_proj, const float* v_proj, const float* k_norm, uint8_t* k_cache, uint8_t* v_cache, int32_t rows, int32_t pos_start, int32_t max_ctx, int32_t n_head_kv, int32_t head_dim, int32_t n_rot, float rope_theta, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_kv_commit_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_indexer_prep_f32( const float* idx_q_in, const float* idx_k_in, const float* idx_q_norm, const float* idx_k_norm, float* idx_q_out, float* idx_k_raw_cache, uint8_t* idx_k_blk_cache, int32_t rows, int32_t pos_start, int32_t max_ctx, int32_t n_rot, float rope_theta, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_indexer_prep_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_attn_gate_f32( const float* q, const float* gate, const uint8_t* k_cache, const uint8_t* v_cache, const float* idx_q, const uint8_t* idx_k_blk, float* out, int32_t rows, int32_t pos_start, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t budget, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_attn_gate_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_q_prep_dpos_f32( const float* q_proj, const float* q_norm, float* q_out, float* gate_out, int32_t rows, const int32_t* pos_dev, int32_t n_head, int32_t head_dim, int32_t n_rot, float rope_theta, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_q_prep_dpos_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_kv_commit_dpos_f32( const float* k_proj, const float* v_proj, const float* k_norm, uint8_t* k_cache, uint8_t* v_cache, int32_t rows, const int32_t* pos_dev, int32_t max_ctx, int32_t n_head_kv, int32_t head_dim, int32_t n_rot, float rope_theta, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_kv_commit_dpos_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_indexer_prep_dpos_f32( const float* idx_q_in, const float* idx_k_in, const float* idx_q_norm, const float* idx_k_norm, float* idx_q_out, float* idx_k_raw_cache, uint8_t* idx_k_blk_cache, int32_t rows, const int32_t* pos_dev, int32_t max_ctx, int32_t n_rot, float rope_theta, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_indexer_prep_dpos_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_attn_gate_dpos_f32( const float* q, const float* gate, const uint8_t* k_cache, const uint8_t* v_cache, const float* idx_q, const uint8_t* idx_k_blk, float* out, int32_t rows, const int32_t* pos_dev, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t budget, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_attn_gate_dpos_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_f32( const float* q, const float* gate, const uint8_t* k_cache, const uint8_t* v_cache, const float* idx_q, const uint8_t* idx_k_blk, float* out, void* split_scratch, int32_t rows, int32_t pos_start, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t budget, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_attn_gate_splitk_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_dpos_f32( const float* q, const float* gate, const uint8_t* k_cache, const uint8_t* v_cache, const float* idx_q, const uint8_t* idx_k_blk, float* out, void* split_scratch, int32_t rows, const int32_t* pos_dev, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t budget, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_attn_gate_splitk_dpos_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_f32( const float* q, const float* gate, const uint8_t* k_cache, const uint8_t* v_cache, const float* idx_q, const uint8_t* idx_k_blk, void* out_q8, void* split_scratch, int32_t rows, const int32_t* pos_dev, int32_t n_head, int32_t n_head_kv, int32_t budget, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_f32: not yet implemented on Metal backend");
}

int32_t barbatos_q8_0_soa_shexp_fused_1row_f32( const void* w_gate_soa, const void* w_up_soa, const void* w_down_soa, const uint16_t* w_gate_inp_bf16, const float* x_f32, float* shexp_h_buf, float* shexp_sig_buf, float* branch_out_inout, int32_t out_dim, int32_t n_ff, int32_t in_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_q8_0_soa_shexp_fused_1row_f32: not yet implemented on Metal backend");
}

int32_t barbatos_q8_0_soa_shexp_fused_multi_f32( const void* w_gate_soa, const void* w_up_soa, const void* w_down_soa, const uint16_t* w_gate_inp_bf16, const void* x_q8_1, const float* x_f32, void* shexp_h_q8_buf, float* shexp_sig_buf, float* branch_out_inout, int32_t rows, int32_t out_dim, int32_t n_ff, int32_t in_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_q8_0_soa_shexp_fused_multi_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_ple_gate_f32( const float* key_normed, const float* query_normed, const float* value, float* gated_out, int32_t rows, int32_t h_dim, int32_t hc_count, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_ple_gate_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_ple_dilated_conv_add_f32( float* h_inout, const float* gated_raw, const float* gated_normed, const uint16_t* conv_w_f16, float* hist, int32_t rows, int32_t C, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_ple_dilated_conv_add_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_ple_dilated_conv_add_snap_f32( float* h_inout, const float* gated_raw, const float* gated_normed, const uint16_t* conv_w_f16, float* hist, float* hist_snaps, int32_t rows, int32_t C, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_ple_dilated_conv_add_snap_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_conv1d_silu_snap_f32( const float* qkv_in, const float* conv_w, float* conv_state, float* conv_snaps, float* qkv_out, int32_t rows, int32_t conv_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_conv1d_silu_snap_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_recurrence_snap_f32( const float* qkv_silu, const float* alpha, const float* beta_raw, const float* ssm_a, const float* dt_bias, float* ssm_state, float* ssm_snaps, float* out, int32_t rows, int32_t num_k_heads, int32_t num_v_heads, int32_t head_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_recurrence_snap_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_recurrence_log_f32( const float* qkv_silu, const float* alpha, const float* beta_raw, const float* ssm_a, const float* dt_bias, const float* ssm_state, float* gdn_log_visit, float* out, int32_t rows, int32_t num_k_heads, int32_t num_v_heads, int32_t head_dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_recurrence_log_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_commit_all_f32( const uint64_t* ssm_ptrs, float* ssm_base_all, const float* gdn_log_all, int32_t n_lin, int32_t max_rows, int32_t keep_len, int32_t from_base, int32_t num_k_heads, int32_t num_v_heads, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_commit_all_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_gdn_conv_commit_all_f32( const uint64_t* conv_ptrs, const float* conv_snaps_all, int32_t n_lin, int32_t max_snaps, int32_t snap_idx, int32_t conv_elems, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_gdn_conv_commit_all_f32: not yet implemented on Metal backend");
}

int32_t barbatos_argmax_rows_f32( const float* logits, int32_t* out_ids, int32_t rows, int32_t vocab, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_argmax_rows_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_mean_f32( const float* h, float* out, int32_t rows, int32_t h_dim, int32_t hc_count, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_mean_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32( const float* h, const float* w, float* out_f32, void* out_q8, int32_t rows, int32_t h_dim, int32_t hc_count, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32( float* h_inout, const float* branch_out, const float* inj_logits, const float* next_norm_w, float* out_f32, void* out_q8, int32_t rows, int32_t h_dim, int32_t hc_count, float eps, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_down_q8_silu_inject_multi_f32( const void* down_q8_soa, const uint16_t* inject_bf16, const void* h_q8, const float* h_norm, float* z_out, float* inj_out, int32_t rows, int32_t lowrank, int32_t hc_dim, int32_t hc_count, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_down_q8_silu_inject_multi_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen4_hc_up_q8_mix_q8_multi_f32( const void* up_q8_soa, const float* hc_z, const float* h_norm, float* mixed_out, void* q8_out, int32_t rows, int32_t h_dim, int32_t lowrank, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qwen4_hc_up_q8_mix_q8_multi_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qdf2_quantize_bf16_to_q8_soa( const uint16_t* src_bf16, void* dst_q8_soa, int32_t n_rows, int32_t dim, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qdf2_quantize_bf16_to_q8_soa: not yet implemented on Metal backend");
}

int32_t barbatos_qdf2_make_mask( const uint16_t* emb_bf16, int32_t mask_id, float* mask_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qdf2_make_mask: not yet implemented on Metal backend");
}

int32_t barbatos_qdf2_pack_taps_q8_1( const float* tap, int32_t tap_stride_rows, int32_t row0, int32_t rows, void* out_q8_1, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qdf2_pack_taps_q8_1: not yet implemented on Metal backend");
}

int32_t barbatos_qdf2_kv_commit( const float* kb, const float* vb, const float* k_norm, float eps, float rope_base, int32_t pos0, int32_t rows, uint16_t* k_ring, uint16_t* v_ring, int32_t cap, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qdf2_kv_commit: not yet implemented on Metal backend");
}

int32_t barbatos_qdf2_block_inputs_norm_q8( const uint16_t* emb_bf16, const int32_t* meta_dev, const float* mask_vec, const float* l0_attn_norm, float df2_eps, float* x_out, float* xn_out, void* act_q8_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qdf2_block_inputs_norm_q8: not yet implemented on Metal backend");
}

int32_t barbatos_qdf2_conv2_pre_q8( const float* z, const float* dyn, const float* base, void* act_q8_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qdf2_conv2_pre_q8: not yet implemented on Metal backend");
}

int32_t barbatos_qdf2_conv2_post_add_norm_q8( const float* z, const float* dyn, const float* base, float* x, const float* norm_w, float eps, float* xn_out, void* act_q8_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qdf2_conv2_post_add_norm_q8: not yet implemented on Metal backend");
}

int32_t barbatos_qdf2_block_qk_prep( const float* q, const float* kb, const float* vb, const float* q_norm, const float* k_norm, float eps, float rope_base, const int32_t* meta_dev, float* q_rot_out, uint16_t* k_ring, uint16_t* v_ring, int32_t cap, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qdf2_block_qk_prep: not yet implemented on Metal backend");
}

int32_t barbatos_qdf2_block_attn_q8( const float* q_rot, const uint16_t* k_ring, const uint16_t* v_ring, const int32_t* meta_dev, int32_t cap, int32_t window, void* out_q8, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qdf2_block_attn_q8: not yet implemented on Metal backend");
}

int32_t barbatos_qdf2_norm_draft_rows( const float* x, const float* norm_w, float eps, int32_t n_drafts, float* hd_out, void* hd_q8_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qdf2_norm_draft_rows: not yet implemented on Metal backend");
}

int32_t barbatos_qdf2_top16( const float* logits, int32_t n_drafts, int32_t n_vocab, float cap, void* scratch, int32_t* cand_out, float* tail_lse_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qdf2_top16: not yet implemented on Metal backend");
}

int32_t barbatos_qdf2_select( const int32_t* meta_dev, const int32_t* cand, const float* tail_lse, const float* g, const uint16_t* pred, const uint16_t* succ, int32_t n_drafts, float cap, int32_t* ids_out, float* conf_out, void* stream ) {
    return barbatos_metal::set_error(-1, "barbatos_qdf2_select: not yet implemented on Metal backend");
}

} // extern "C"
