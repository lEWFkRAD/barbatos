#include "barbatos_metal_internal.h"
#include "barbatos_glimmer_ops.h"
#include "barbatos_glimmer_fa2.h"
#include "barbatos_glimmer_dflash2.h"
#include "barbatos_glimmer_cublaslt.h"
#include "barbatos_qwen3_embed.h"

// Glimmer / FA2 / DFlash2 / cublasLt / qwen3_embed stubs for Metal parity.
// Generated from cuda/include/barbatos_*.h declarations; all return
// "not yet implemented on Metal backend" until real Metal kernels land.
extern "C" {

int32_t barbatos_glimmer_apply_penalties_bf16(void* logits_bf16, const int32_t* counts, const int32_t* token_ids, const float* penalties, int32_t rows, int32_t n_vocab, int32_t max_per_row, float output_multiplier, float softcap, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_apply_penalties_bf16: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_apply_penalties_f32(float* logits_f32, const int32_t* counts, const int32_t* token_ids, const float* penalties, int32_t rows, int32_t n_vocab, int32_t max_per_row, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_apply_penalties_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_argmax_f32(const float* logits, int32_t* out_ids, int32_t rows, int32_t n_vocab, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_argmax_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_bf16_to_f32(const uint16_t* in_bf16, float* out_f32, int64_t n, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_bf16_to_f32: not yet implemented on Metal backend");
}

int barbatos_glimmer_df2_clear_cells(const GdfDescriptor *, int slot, int lo_pos, int hi_pos, void *stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_df2_clear_cells: not yet implemented on Metal backend");
}

int barbatos_glimmer_df2_commit(const GdfDescriptor *, int n, const float *taps, const int *pairs, void *stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_df2_commit: not yet implemented on Metal backend");
}

int barbatos_glimmer_df2_commit_slot(const GdfDescriptor *, int n, const float *taps, int token_stride, int tap_stride, int slot, int pos0, void *stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_df2_commit_slot: not yet implemented on Metal backend");
}

int barbatos_glimmer_df2_commit_strided(const GdfDescriptor *, int n, const float *taps, int token_stride, int tap_stride, const int *pairs, void *stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_df2_commit_strided: not yet implemented on Metal backend");
}

int barbatos_glimmer_df2_forward(const GdfDescriptor *, int b, int k, void *stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_df2_forward: not yet implemented on Metal backend");
}

size_t barbatos_glimmer_df2_workspace_bytes(int batch) {
    (void)0; return 0;
}

int32_t barbatos_glimmer_embed_rmsnorm_f32(const void* embd_nvfp4, float embd_gscale, const int32_t* token_ids, float* out_f32, int32_t rows, int32_t n_embd, int32_t n_vocab, float eps, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_embed_rmsnorm_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_fa2_prefill_gate_f32(const float* q_f32, const float* gate_f32, const int32_t* slot_ids, const int32_t* positions, const void* const* k_ptrs, const void* const* v_ptrs, float* out_f32, int32_t rows, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float attn_scale, int32_t is_swa, int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_fa2_prefill_gate_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_fa2_prefill_slot_gate_f32(const float* q_f32, const float* gate_f32, int32_t slot_id, int32_t pos_start, const void* k_slot_ptr, const void* v_slot_ptr, float* out_f32, int32_t q_len, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float attn_scale, int32_t is_swa, int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_fa2_prefill_slot_gate_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32(const float* q_f32, const float* gate_f32, int32_t slot_id, int32_t pos_start, const void* k_slot_ptr, const void* v_slot_ptr, float* out_f32, int32_t q_len, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float attn_scale, int32_t is_swa, int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4, void* partial_scratch, int32_t max_splits, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_fa2_prewarm(void) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_fa2_prewarm: not yet implemented on Metal backend");
}

size_t barbatos_glimmer_fa2_splitk_scratch_bytes(int32_t q_len, int32_t n_head, int32_t max_splits) {
    (void)0; return 0;
}

int32_t barbatos_glimmer_fa2_verify_splitk_gate_f32(const float* q_f32, const float* gate_f32, const int32_t* slot_ids, const int32_t* positions, uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs, float* out_f32, int32_t n_runs, int32_t run_len, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float attn_scale, int32_t is_swa, int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4, void* partial_scratch, int32_t max_splits, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_fa2_verify_splitk_gate_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_gqa_attn_gate_f32(const float* q, const float* gate, const int32_t* slot_ids, const int32_t* positions, uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs, float* out, int32_t rows, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float attn_scale, int32_t is_swa, int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_gqa_attn_gate_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_gqa_attn_gate_splitk_f32(const float* q, const float* gate, const int32_t* slot_ids, const int32_t* positions, uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs, float* out, int32_t rows, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float attn_scale, int32_t is_swa, int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4, void* split_scratch, int32_t max_splits, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_gqa_attn_gate_splitk_f32: not yet implemented on Metal backend");
}

size_t barbatos_glimmer_gqa_splitk_scratch_bytes(int32_t rows, int32_t n_head, int32_t max_splits) {
    (void)0; return 0;
}

int32_t barbatos_glimmer_host_argmax_f32(const float* logits, int32_t* out_ids, int32_t rows, int32_t n_vocab) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_host_argmax_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_host_embed_rmsnorm_f32(const void* embd_nvfp4, float embd_gscale, const int32_t* token_ids, float* out_f32, int32_t rows, int32_t n_embd, int32_t n_vocab, float eps) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_host_embed_rmsnorm_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_host_gqa_attn_gate_f32(const float* q, const float* gate, const int32_t* slot_ids, const int32_t* positions, uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs, float* out, int32_t rows, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float attn_scale, int32_t is_swa, int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_host_gqa_attn_gate_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_host_logits_softcap_f32(float* logits_inout, int32_t rows, int32_t n_vocab, float output_multiplier, float softcap) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_host_logits_softcap_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_host_nvfp4_kv_encode_f32(const float* in_f32, void* out_bytes, int32_t n_head_kv, int32_t head_dim) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_host_nvfp4_kv_encode_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_host_nvfp4_kv_roundtrip_f32(const float* in_f32, float* out_f32, int32_t n_head_kv, int32_t head_dim) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_host_nvfp4_kv_roundtrip_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_host_post_ablate_rmsnorm_add_f32(const float* sublayer_out, const float* post_norm_w, const float* ablate_v, const float* ablate_s, int32_t ablate_rank, float* residual_inout, int32_t rows, int32_t dim, float post_eps) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_host_post_ablate_rmsnorm_add_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_host_rmsnorm_f32(const float* x, const float* weight_f32, float* out, int32_t rows, int32_t dim, float eps) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_host_rmsnorm_f32: not yet implemented on Metal backend");
}

size_t barbatos_glimmer_kv_row_bytes(int32_t n_head_kv, int32_t head_dim, int32_t kv_nvfp4) {
    (void)0; return 0;
}

int32_t barbatos_glimmer_logits_softcap_f32(float* logits_inout, int32_t rows, int32_t n_vocab, float output_multiplier, float softcap, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_logits_softcap_f32: not yet implemented on Metal backend");
}

size_t barbatos_glimmer_lt_act_scratch_bytes(int32_t max_rows, int32_t max_k) {
    (void)0; return 0;
}

int32_t barbatos_glimmer_lt_convert_weight(const void* w_36b_nvfp4, uint8_t* dst_codes, uint8_t* dst_swizzled_scales, int32_t out_dim, int32_t in_dim, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_convert_weight: not yet implemented on Metal backend");
}

BarbatosGlimmerLtCtx* barbatos_glimmer_lt_create(size_t workspace_bytes) {
    (void)0; return nullptr;
}

void barbatos_glimmer_lt_destroy(BarbatosGlimmerLtCtx* ctx) {
    barbatos_metal::set_error(-1, "barbatos_glimmer_lt_destroy: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_lt_gemm_bf16(BarbatosGlimmerLtCtx* ctx, const uint8_t* w_codes, const uint8_t* w_scales, float w_gscale, const float* x_f32, void* out_bf16, void* scratch, int32_t rows, int32_t out_dim, int32_t in_dim, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_gemm_bf16: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_lt_gemm_f32(BarbatosGlimmerLtCtx* ctx, const uint8_t* w_codes, const uint8_t* w_scales, float w_gscale, const float* x_f32, float* out_f32, void* scratch, int32_t rows, int32_t out_dim, int32_t in_dim, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_gemm_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_lt_gemm_prequant_bf16(BarbatosGlimmerLtCtx* ctx, const uint8_t* w_codes, const uint8_t* w_scales, float w_gscale, const uint8_t* x_codes, const uint8_t* x_scales, const float* x_gscale_dev, void* out_bf16, float* d_alpha_tmp, int32_t rows, int32_t out_dim, int32_t in_dim, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_gemm_prequant_bf16: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_lt_gemm_prequant_f32(BarbatosGlimmerLtCtx* ctx, const uint8_t* w_codes, const uint8_t* w_scales, float w_gscale, const uint8_t* x_codes, const uint8_t* x_scales, const float* x_gscale_dev, float* out_f32, float* d_alpha_tmp, int32_t rows, int32_t out_dim, int32_t in_dim, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_gemm_prequant_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_lt_post_add_rmsnorm_quant_bf16(const void* sublayer_bf16, const float* post_norm_w_f32, const float* ablate_v_f32, const float* ablate_s_f32, int32_t ablate_rank, float post_eps, float* residual_inout_f32, const float* next_norm_w_f32, float next_eps, float static_next_gscale, float* x_norm_scratch_opt, uint8_t* dst_codes, uint8_t* dst_swizzled_scales, float* dst_a_gscale_dev, int32_t rows, int32_t k, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_post_add_rmsnorm_quant_bf16: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_lt_prewarm(BarbatosGlimmerLtCtx* ctx, int32_t rows, int32_t out_dim, int32_t in_dim, int32_t out_bf16) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_prewarm: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_lt_quant_f32(const float* x_f32, uint8_t* dst_codes, uint8_t* dst_swizzled_scales, float* dst_a_gscale_dev, int32_t rows, int32_t k, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_quant_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_lt_rmsnorm_quant_f32(const float* x_f32, const float* norm_w_f32, float eps, float static_a_gscale, float* x_norm_scratch_opt, uint8_t* dst_codes, uint8_t* dst_swizzled_scales, float* dst_a_gscale_dev, int32_t rows, int32_t k, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_rmsnorm_quant_f32: not yet implemented on Metal backend");
}

void barbatos_glimmer_lt_scratch_layout(int32_t max_rows, int32_t max_k, size_t* codes_off, size_t* scales_off, size_t* gscale_off, size_t* alpha_off, size_t* bf16_off) {
    barbatos_metal::set_error(-1, "barbatos_glimmer_lt_scratch_layout: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_lt_swiglu_quant_bf16(const void* gate_up_bf16, uint8_t* dst_codes, uint8_t* dst_swizzled_scales, float* dst_gscale_dev, int32_t rows, int32_t n_ff, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_swiglu_quant_bf16: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_lt_swiglu_quant_bf16_ex(const void* gate_up_bf16, float static_a_gscale, uint8_t* dst_codes, uint8_t* dst_swizzled_scales, float* dst_gscale_dev, int32_t rows, int32_t n_ff, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_swiglu_quant_bf16_ex: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_lt_swiglu_quant_f32(const float* gate_up_f32, uint8_t* dst_codes, uint8_t* dst_swizzled_scales, float* dst_gscale_dev, int32_t rows, int32_t n_ff, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_swiglu_quant_f32: not yet implemented on Metal backend");
}

size_t barbatos_glimmer_lt_weight_codes_bytes(int32_t out_dim, int32_t in_dim) {
    (void)0; return 0;
}

size_t barbatos_glimmer_lt_weight_scales_bytes(int32_t out_dim, int32_t in_dim) {
    (void)0; return 0;
}

int32_t barbatos_glimmer_nvfp4_fused_gate_up_swiglu_f32(const void* w_gate_nvfp4, float gs_gate, const void* w_up_nvfp4, float gs_up, const float* x_f32, float* out_f32, int32_t rows, int32_t n_ff, int32_t in_dim, void* scratch, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_nvfp4_fused_gate_up_swiglu_f32: not yet implemented on Metal backend");
}

size_t barbatos_glimmer_nvfp4_fused_gate_up_swiglu_scratch_bytes(int32_t rows, int32_t n_ff, int32_t in_dim) {
    (void)0; return 0;
}

int32_t barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32(const uint16_t* sublayer_out_bf16, const float* post_norm_w, const float* ablate_v, const float* ablate_s, int32_t ablate_rank, float* residual_inout, int32_t rows, int32_t dim, float post_eps, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_post_ablate_rmsnorm_add_f32(const float* sublayer_out, const float* post_norm_w, const float* ablate_v, const float* ablate_s, int32_t ablate_rank, float* residual_inout, int32_t rows, int32_t dim, float post_eps, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_post_ablate_rmsnorm_add_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_qk_norm_rope_kv_write_f32(float* q_inout, float* k_inout, const float* v_in, const int32_t* slot_ids, const int32_t* positions, uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs, int32_t rows, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float rms_eps, float qk_scale_factor, float rope_theta, int32_t is_swa, int32_t kv_cap, int32_t kv_nvfp4, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_qk_norm_rope_kv_write_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_rmsnorm_f32(const float* x, const float* weight_f32, float* out, int32_t rows, int32_t dim, float eps, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_rmsnorm_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_softcap_and_sample_bf16(const void* logits_bf16, int32_t* out_ids, int32_t rows, int32_t n_vocab, float output_multiplier, float softcap, const void* sample_params_dev, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_softcap_and_sample_bf16: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_softcap_and_sample_f32(const float* logits, int32_t* out_ids, int32_t rows, int32_t n_vocab, float output_multiplier, float softcap, const void* sample_params_dev, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_softcap_and_sample_f32: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_bf16(const uint16_t* qkvg_bf16, float* q_out, float* gate_out, const int32_t* slot_ids, const int32_t* positions, uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs, int32_t rows, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float rms_eps, float qk_scale_factor, float rope_theta, int32_t is_swa, int32_t kv_cap, int32_t kv_nvfp4, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_bf16: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_f32(const float* qkvg_f32, float* q_out, float* gate_out, const int32_t* slot_ids, const int32_t* positions, uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs, int32_t rows, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float rms_eps, float qk_scale_factor, float rope_theta, int32_t is_swa, int32_t kv_cap, int32_t kv_nvfp4, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen3_causal_softmax_f32(float* scores, int32_t heads, int32_t rows, float scale, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_qwen3_causal_softmax_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen3_merge_heads_f32(const float* x, float* out, int32_t rows, int32_t heads, int32_t head_dim, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_qwen3_merge_heads_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen3_qk_norm_rope_f32(float* x, const float* norm_w, int32_t rows, int32_t heads, int32_t head_dim, float eps, double theta, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_qwen3_qk_norm_rope_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen3_split_heads_f32(const float* x, float* out, int32_t rows, int32_t heads, int32_t head_dim, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_qwen3_split_heads_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen3_swiglu_f32(const float* gate, const float* up, float* out, int32_t n, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_qwen3_swiglu_f32: not yet implemented on Metal backend");
}

int32_t barbatos_qwen3_transpose_f32(const float* x, float* out, int32_t rows, int32_t cols, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_qwen3_transpose_f32: not yet implemented on Metal backend");
}

int barbatos_glimmer_df2_commit_indexed(const GdfDescriptor *, int n, const float *taps, int token_stride, int tap_stride, const int *src_rows, const int *pairs, void *stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_df2_commit_indexed: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_lt_bf16_prewarm(BarbatosGlimmerLtCtx* ctx, int32_t rows, int32_t out_dim, int32_t in_dim) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_bf16_prewarm: not yet implemented on Metal backend");
}

int32_t barbatos_glimmer_lt_bf16_gemm_f32(BarbatosGlimmerLtCtx* ctx, const uint16_t* w_bf16, const float* x_f32, uint16_t* x_bf16_scratch, float* out_f32, int32_t rows, int32_t out_dim, int32_t in_dim, void* stream) {
    return barbatos_metal::set_error(-1, "barbatos_glimmer_lt_bf16_gemm_f32: not yet implemented on Metal backend");
}

} // extern "C"
