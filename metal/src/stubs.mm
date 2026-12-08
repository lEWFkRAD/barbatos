#include "barbatos_metal_internal.h"

extern "C" {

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
