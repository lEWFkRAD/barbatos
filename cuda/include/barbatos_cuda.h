#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t device_id;
    int32_t compute_major;
    int32_t compute_minor;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
    char name[128];
} BarbatosGpuInfo;

// Page encodings for the 8 full-attention visits (page_size = 16 tokens)
#ifdef __cplusplus
enum BarbatosKvEncoding : uint8_t {
#else
enum BarbatosKvEncoding {
#endif
    BARBATOS_KV_FP8_EXACT = 0,          // Full FP8 E4M3 per visit
    BARBATOS_KV_LOOP_RESIDUAL_INT2 = 1, // Pass-2 FP8 anchor + rotated INT2 residuals for Pass 0/1
    BARBATOS_KV_LOOP_ANCHOR_SHARED = 2, // Pass 0/1 reuse Pass-2 FP8 anchor directly
};

// Constants matching Inkling 2 Mini
#define BARBATOS_PAGE_TOKENS 16
#define BARBATOS_HEAD_DIM 128
#define BARBATOS_KV_HEADS 8
#define BARBATOS_Q_HEADS 24
#define BARBATOS_REL_LEN 16
#define BARBATOS_REL_EXTENT 1024
#define BARBATOS_CONV_LEN 4
#define BARBATOS_CONV_RING 16

// ---- Device, Stream, & Memory (device.cu) ----
int32_t barbatos_cuda_device_count(void);
int32_t barbatos_cuda_init(int32_t device_id, BarbatosGpuInfo* out_info);
int32_t barbatos_cuda_mem_info(int32_t device_id, uint64_t* out_free, uint64_t* out_total);

int32_t barbatos_cuda_stream_create(void** out_stream);
int32_t barbatos_cuda_stream_destroy(void* stream);
int32_t barbatos_cuda_stream_sync(void* stream);

int32_t barbatos_cuda_malloc(void** out_ptr, size_t bytes);
#ifdef __APPLE__
int32_t barbatos_metal_mmap_file_buf(int32_t fd, uint64_t file_offset, size_t bytes, void** out_ptr);
int32_t barbatos_metal_mmap_expert_slab(
    int32_t fd,
    uint64_t file_offset,
    size_t n_expert,
    size_t blob_bytes,
    void** out_ptr
);
#endif
int32_t barbatos_cuda_free(void* ptr);
int32_t barbatos_cuda_malloc_pinned(void** out_ptr, size_t bytes);
int32_t barbatos_cuda_free_pinned(void* ptr);
int32_t barbatos_cuda_memset_async(void* ptr, int32_t value, size_t bytes, void* stream);
int32_t barbatos_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream);
int32_t barbatos_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream);
int32_t barbatos_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream);
const char* barbatos_cuda_last_error(void);

// ---- CUDA Virtual Memory Management (VMM) for Dynamic Paged KV + CoW Sharing ----
int32_t barbatos_vmm_granularity(int32_t device_id, size_t* out_granularity);
int32_t barbatos_vmm_reserve(size_t aligned_bytes, size_t alignment, uint64_t* out_va);
int32_t barbatos_vmm_free_va(uint64_t va, size_t aligned_bytes);
int32_t barbatos_vmm_alloc_chunk(int32_t device_id, size_t chunk_bytes, uint64_t* out_handle);
int32_t barbatos_vmm_release_chunk(uint64_t handle);
int32_t barbatos_vmm_map(
    uint64_t va,
    size_t offset,
    size_t chunk_bytes,
    uint64_t handle,
    int32_t device_id,
    int32_t read_only
);
int32_t barbatos_vmm_set_access(
    uint64_t va,
    size_t offset,
    size_t chunk_bytes,
    int32_t device_id,
    int32_t read_only
);
int32_t barbatos_vmm_unmap(uint64_t va, size_t offset, size_t chunk_bytes);

int32_t barbatos_cuda_vec_add_f32(const float* a, const float* b, float* out, int32_t n, void* stream);

// GPU-side batched argmax: out_ids[r] = argmax_j logits[r * vocab + j] (eliminates 800 KiB D2H on greedy decode!)
int32_t barbatos_argmax_f32(
    const float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    void* stream
);

// 16-byte device parameter struct for barbatos_sample_gumbel_f32.
// When per_row != 0, sample_params_dev points to an array of `rows` structs (one per row).
typedef struct BarbatosGumbelParams {
    float inv_temp;
    uint32_t per_row;
    uint64_t seed;
} BarbatosGumbelParams;

// GPU-side CUDA-Graph-capturable exact Gumbel-Max sampler (when params->inv_temp <= 0, exact greedy argmax).
// sample_params_dev points to 16-byte device struct BarbatosGumbelParams { float inv_temp; uint32_t per_row; uint64_t seed; }.
int32_t barbatos_sample_gumbel_f32(
    const float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    const void* sample_params_dev,
    void* stream
);

// 32-byte device parameter struct for barbatos_sample_topkp_f32.
// When per_row != 0, params_dev points to an array of `rows` structs (one per row).
typedef struct BarbatosTopKpParams {
    float inv_temp;
    float min_p;
    float top_p;
    int32_t top_k;
    uint64_t seed;
    uint32_t per_row;
    uint32_t pad;
} BarbatosTopKpParams;

// GPU-side CUDA-Graph-capturable exact temperature + min_p + top_k (<=64) + top_p nucleus sampler.
// params_dev points to 32-byte struct BarbatosTopKpParams { float inv_temp; float min_p; float top_p; int32_t top_k; uint64_t seed; uint32_t per_row; uint32_t pad; }.
int32_t barbatos_sample_topkp_f32(
    const float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    const void* params_dev,
    void* stream
);

// 32-byte per-row logit penalty descriptor for barbatos_apply_penalties_f32.
typedef struct BarbatosLogitPenaltyDesc {
    float presence_penalty;
    float frequency_penalty;
    float repetition_penalty;
    int32_t n_entries;
    int32_t entry_offset;
    int32_t pad0;
    int32_t pad1;
    int32_t pad2;
} BarbatosLogitPenaltyDesc;

// GPU-side CUDA-Graph-capturable in-place presence/frequency/repetition logit penalty pass.
// Runs before barbatos_sample_topkp_f32; no-op in ~1us when n_entries == 0 or penalties are neutral.
int32_t barbatos_apply_penalties_f32(
    float* logits,
    int32_t rows,
    int32_t vocab,
    const void* descs_dev,
    const int32_t* token_ids_dev,
    const uint16_t* token_counts_dev,
    void* stream
);

// Fused in-place penalties + split-vocab argmax_part (+ full top-k/p sampling when sample_params_dev != NULL).
// Eliminates 1 launch and 1 full logits pass at B=64; bit-exact vs unfused penalties + argmax/sample_topkp.
int32_t barbatos_apply_penalties_and_argmax_part_f32(
    float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    const void* descs_dev,
    const int32_t* token_ids_dev,
    const uint16_t* token_counts_dev,
    const void* sample_params_dev,
    void* stream
);

// GPU-side CUDA-Graph-capturable exact Leviathan et al. speculative rejection sampling verification.
// Handles mixed-temperature batches (inv_temp <= 0 -> exact greedy; inv_temp > 0 -> exact
// acceptance min(1, p(d_i)/q(d_i)) + exact residual max(0, p(x) - q(x)) / Z + exact bonus p(x)).
// `valid_drafts_dev`: optional [batch] i32 capping verifiable drafts per lane (nullable -> all k_steps-1).
int32_t barbatos_spec_reject_verify_f32(
    const float* verify_logits,
    const int32_t* draft_ids,
    const int32_t* draft_q_ids,
    const float* draft_q_probs,
    const int32_t* valid_drafts_dev,
    const void* sample_params_dev,
    int32_t batch,
    int32_t k_steps,
    int32_t vocab,
    int32_t* out_tokens,
    int32_t* out_keep_lens,
    void* stream
);

// CUDA Graph capture/replay for zero-launch-overhead 48-visit decode!
int32_t barbatos_graph_begin_capture(void* stream);
int32_t barbatos_graph_end_capture(void* stream, void** out_exec);
int32_t barbatos_graph_launch(void* exec, void* stream);
int32_t barbatos_graph_destroy(void* exec);

// CUDA Events for zero-sync GPU hardware profiling & multi-stream fork/join
int32_t barbatos_cuda_event_create(void** out_event);
int32_t barbatos_cuda_event_create_notiming(void** out_event);
int32_t barbatos_cuda_event_destroy(void* event);
int32_t barbatos_cuda_event_record(void* event, void* stream);
int32_t barbatos_cuda_stream_wait_event(void* stream, void* event);
int32_t barbatos_cuda_event_elapsed_ms(float* out_ms, void* start_event, void* end_event);

// L2 cache persistence window control (Blackwell / Hopper 96 MiB L2)
int32_t barbatos_cuda_set_l2_persist(void* stream, void* base_ptr, size_t num_bytes, float hit_ratio);
int32_t barbatos_cuda_set_l2_persist_limit(size_t bytes);

// LoopCD contrastive logit blend: dst[i] = (1 + alpha) * dst[i] - alpha * early[i]
int32_t barbatos_contrastive_blend_f32(
    float* dst_logits,
    const float* early_logits,
    int32_t n,
    float alpha,
    void* stream
);

// ---- Dense & Embedding Kernels (dense_gemv.cu) ----

// Embed token_ids[rows] from BF16 table [vocab, n_embd], apply RMSNorm(weight, eps) -> out[rows, n_embd]
int32_t barbatos_embed_rmsnorm_bf16(
    const uint16_t* embed_bf16,
    const float* norm_w,
    const int32_t* token_ids,
    float* out_f32,
    int32_t rows,
    int32_t n_embd,
    float eps,
    void* stream
);

// Weighted RMSNorm: out[r, c] = x[r, c] * rsqrt(mean(x^2) + eps) * w[c]
int32_t barbatos_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
);

// Pre-quantize x_f32[rows, in_dim] -> 16-byte-aligned Q8_1 blocks (48 bytes per 32 floats) ONCE per activation vector
int32_t barbatos_quantize_q8_1_f32(
    const float* x_f32,
    void* x_q8_1,
    int32_t rows,
    int32_t in_dim,
    void* stream
);

// Zero-SMEM, 128-bit int4 coalesced SoA Q8_0 GEMV/GEMM against pre-quantized Q8_1 activation!
int32_t barbatos_q8_0_soa_gemm_preq_f32(
    const void* w_q8_soa,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
);

// Fused SoA Q8_0 Gate + Up + standard SiLU SwiGLU (`silu(gate) * up`) with 8-row weight reuse (for DFlash2 MLPs)!
int32_t barbatos_q8_0_soa_swiglu_preq_f32(
    const void* w_gate_soa,
    const void* w_up_soa,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t n_ff,
    int32_t in_dim,
    void* stream
);

// Fused SoA Q8_0 SwiGLU directly emitting quantized Q8_1 blocks (eliminates intermediate FP32 HBM + quantize_q8_1).
int32_t barbatos_q8_0_soa_swiglu_preq_q8_f32(
    const void* w_gate_soa,
    const void* w_up_soa,
    const void* x_q8_1,
    void* out_q8_1,
    int32_t rows,
    int32_t n_ff,
    int32_t in_dim,
    void* stream
);

// Fused 6-way (or 4-way when d4=d5=0) SoA Q8_0 projection sharing a single pre-quantized Q8_1 activation!
int32_t barbatos_q8_0_soa_gemm_q6_preq_f32(
    const void* w0, float* out0, int32_t d0,
    const void* w1, float* out1, int32_t d1,
    const void* w2, float* out2, int32_t d2,
    const void* w3, float* out3, int32_t d3,
    const void* w4, float* out4, int32_t d4,
    const void* w5, float* out5, int32_t d5,
    const void* x_q8_1,
    int32_t rows,
    int32_t in_dim,
    void* stream
);

// BF16 matrix [out_dim, in_dim] * x_f32[rows, in_dim] -> out_f32[rows, out_dim]
int32_t barbatos_bf16_gemm_f32(
    const uint16_t* w_bf16,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
);

// F32 matrix [out_dim, in_dim] * x_f32[rows, in_dim] -> out_f32[rows, out_dim]
int32_t barbatos_f32_gemm_f32(
    const float* w_f32,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
);

// ---- Inkling 2 Architectural Ops (inkling_ops.cu) ----

// Block-attention residual mix:
// states[0..n_states-1] each [rows, dim]; queries[n_queries, dim]
// out[q * out_stride + r * dim ..]
int32_t barbatos_attnres_mix(
    const float* const* state_ptrs_host, // host array of n_states device pointers (up to 6)
    int32_t n_states,
    const float* queries,
    int32_t n_queries,
    int32_t rows,
    int32_t dim,
    float eps,
    float* out,
    int64_t out_stride,
    void* stream
);

// Fused loop-controller gain + forget BF16 projections + tanh blend (replaces 3 serial launches with 1!)
int32_t barbatos_ctrl_gain_forget_blend_bf16(
    const float* dest,
    const float* msg,
    const float* z_f32,
    const uint16_t* gain_bf16,
    const uint16_t* forget_bf16,
    float* out,
    int32_t rows,
    int32_t dim,
    int32_t rank,
    void* stream
);

int32_t barbatos_ctrl_down_bf16(
    const uint16_t* down0,
    const uint16_t* down1,
    const uint16_t* down2,
    const float* pair_in,
    float* z_out,
    int32_t n_slots,
    int32_t rows,
    int32_t rank,
    int32_t in_dim,
    void* stream
);

int32_t barbatos_ctrl_gfb_3x_bf16(
    const float* dest_base,
    int32_t dest_is_distinct,
    const float* msg_base,
    const float* z_3x,
    const uint16_t* g0, const uint16_t* f0,
    const uint16_t* g1, const uint16_t* f1,
    const uint16_t* g2, const uint16_t* f2,
    float* out_3x,
    int32_t rows,
    int32_t dim,
    int32_t rank,
    void* stream
);

int32_t barbatos_rmsnorm_multi_f32(
    const float* x_base,
    const float* w0,
    const float* w1,
    const float* w2,
    float* out_base,
    void* q8_1_out_base, // optional: if non-NULL, fuses Q8_1 quantization for all n_slots directly in registers!
    int32_t n_slots,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
);

// Attention prep + KV cache store (supports BOTH SWA ring and Paged Full-Attention FP8 pool!):
// If is_full == 0: writes into swa_k_ring / swa_v_ring at pos % swa_cap.
// If is_full == 1: writes into fp8_page_pool at page_ids[pos / 16], full_visit_idx, slot (pos % 16).
int32_t barbatos_attn_prep_and_store(
    const float* yq,         // [rows, 3072]
    const float* yr,         // [rows, 384]
    const float* yk,         // [rows, 1024]
    const float* yv,         // [rows, 1024]
    const float* yk_taps,    // [rows, 32] (NULL if !is_full)
    const float* yv_taps,    // [rows, 32] (NULL if !is_full)
    const float* k_conv_w,   // [1024, 4]
    const float* v_conv_w,   // [1024, 4]
    const float* q_clip_w,   // [24, 128]
    const float* r_clip_w,   // [24, 16]
    float* k_ring,           // [16, 1024]
    float* v_ring,           // [16, 1024]
    const int32_t* pos,      // [rows]
    int32_t rows,
    int32_t is_full,
    float qk_clip,
    float rel_clip,
    float log_floor,
    float log_alpha,
    float eps,
    // SWA target (used when is_full == 0)
    uint8_t* swa_k_fp8,      // [swa_cap, 8, 128]
    uint8_t* swa_v_fp8,      // [swa_cap, 8, 128]
    int32_t swa_cap,
    // Paged Full target (used when is_full == 1)
    uint8_t* fp8_page_pool,  // [num_pages, 8_full_visits, 2_kv, 16_tok, 8_heads, 128]
    const uint32_t* page_ids,// [max_pages] device ptr
    int32_t full_visit_idx,  // 0..7
    // Outputs
    float* q_out,            // [rows, 24, 128]
    float* r_out,            // [rows, 24, 16]
    void* stream
);

// Independent-sequence batched attention prep + KV store (continuous batching B = 2..16!)
int32_t barbatos_attn_prep_and_store_batch(
    const float* yq,
    const float* yr,
    const float* yk,
    const float* yv,
    const float* yk_taps,
    const float* yv_taps,
    const float* k_conv_w,
    const float* v_conv_w,
    const float* q_clip_w,
    const float* r_clip_w,
    const uint64_t* k_ring_tbl,
    const uint64_t* v_ring_tbl,
    const uint64_t* swa_k_tbl,
    const uint64_t* swa_v_tbl,
    const int32_t* batch_slots,
    int32_t batch_page_stride,
    const int32_t* pos,
    int32_t rows,
    int32_t is_full,
    float qk_clip,
    float rel_clip,
    float log_floor,
    float log_alpha,
    float eps,
    int32_t swa_cap,
    uint8_t* fp8_page_pool,
    const uint32_t* batch_page_ids,
    int32_t full_visit_idx,
    float* q_out,
    float* r_out,
    void* stream
);

// Post-sublayer 4-tap short conv + ring update + optional residual add:
// out = (conv(x, taps, ring) + x) * rsqrt(5) + (add_resid ? resid : 0)
int32_t barbatos_post_conv_resid(
    const float* x,          // [rows, dim]
    const float* taps,       // [dim, 4]
    float* ring,             // [16, dim]
    const float* resid,      // [rows, dim] or NULL
    const int32_t* pos,      // [rows]
    float* out,              // [rows, dim]
    int32_t rows,
    int32_t dim,
    void* stream
);

int32_t barbatos_post_conv_resid_batch(
    const float* x,
    const float* taps,
    const uint64_t* ring_tbl,
    const int32_t* batch_slots,
    const float* resid,
    const int32_t* pos,
    float* out,
    int32_t rows,
    int32_t dim,
    void* stream
);

// Multi-row super-kernel fusing attnres_mix + rmsnorm + in-register Q8_1 quantization (for !has_msgs attention inputs!)
int32_t barbatos_attnres_rmsnorm_q8_1row(
    const float* const* state_ptrs_host,
    int32_t n_states,
    const float* queries,
    int32_t n_queries,
    const float* w0,
    const float* w1,
    const float* w2,
    void* q8_1_out_base,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
);

// Multi-row super-kernel fusing msg_mix(2->4) + attn_mix(N->n_in) + ctrl_pair_norm_3x into ONE launch!
int32_t barbatos_loop_pre_ctrl_1row(
    const float* bank0,
    const float* bank1,
    const float* msg_query,
    const float* const* state_ptrs_host,
    int32_t n_states,
    const float* attn_res_query,
    int32_t n_in,
    float* msgs_out,
    float* mix_out,
    float* pair_out_3x,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
);

// Multi-row super-kernel fusing post_conv_resid + ring_update + attnres_mix (+ rmsnorm OR ctrl_pair_norm)!
int32_t barbatos_post_conv_attnres_rmsnorm_1row(
    const float* x,
    const float* taps,
    float* ring,
    const float* resid_add,
    const int32_t* pos,
    float* resid_out,
    const float* const* prior_block_ptrs_host,
    int32_t n_prior_blocks,
    const float* res_query,
    const float* norm_w,
    const float* msg3_for_pair, // optional: if non-NULL (looped FFN), fuses ctrl_pair_norm(mix, msg3) -> pair_out!
    float* pair_out,
    float* final_out,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
);

int32_t barbatos_post_conv_attnres_rmsnorm_batch(
    const float* x,
    const float* taps,
    const uint64_t* ring_tbl,
    const int32_t* batch_slots,
    const float* resid_add,
    const int32_t* pos,
    float* resid_out,
    const float* const* prior_block_ptrs_host,
    int32_t n_prior_blocks,
    const float* res_query,
    const float* norm_w,
    const float* msg3_for_pair,
    float* pair_out,
    float* final_out,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
);

// Logit softcapping: out[i] = cap * tanh(x[i] / cap)
int32_t barbatos_logit_softcap_f32(float* logits, int32_t n, float cap, void* stream);

// ---- Attention & Cross-Loop ResidualQuant Kernels (attention.cu) ----

// SWA ring attention + fused sigmoid(gate) -> out[rows, 3072] (and optional fused Q8_1 output!)
int32_t barbatos_swa_attn_f32(
    const float* q,          // [rows, 24, 128]
    const float* r,          // [rows, 24, 16]
    const float* sink,       // [rows, 24]
    const float* gate,       // [rows, 3072]
    const float* rel_table,  // [1024, 16] transposed
    const uint8_t* k_ring_fp8, // [swa_cap, 8, 128]
    const uint8_t* v_ring_fp8, // [swa_cap, 8, 128]
    const int32_t* pos,      // [rows]
    int32_t rows,
    int32_t swa_cap,
    int32_t window,
    float* out,              // [rows, 3072] (may be NULL if out_q8_1 is provided)
    void* out_q8_1,          // optional [rows, 96] SmemQ8_1 output
    float* splitk_scratch,   // optional Split-K scratch: up to 1.22 MiB (rows*24*8*132*4 B for rows=2..32; 4*24*130*4 B for rows==1)
    void* stream
);

int32_t barbatos_swa_attn_batch_f32(
    const float* q,
    const float* r,
    const float* sink,
    const float* gate,
    const float* rel_table,
    const uint64_t* k_ring_tbl,
    const uint64_t* v_ring_tbl,
    const int32_t* batch_slots,
    const int32_t* pos,
    int32_t rows,
    int32_t swa_cap,
    int32_t window,
    float* out,
    void* out_q8_1,
    float* splitk_scratch,
    void* stream
);

// Paged full-attention decode supporting mixed Fp8Exact + LoopResidualInt2 + LoopAnchorShared pages!
// fp8_page_pool layout: [page_id][8 full visits][2 (K=0,V=1)][16 tokens][8 kv_heads][128] (E4M3, 256 KiB/page)
// res2_page_pool layout: [res2_page_id][4 looped non-anchor visits][2 (K=0,V=1)][16 tokens][8 kv_heads]
//   where each 128-dim vector = 32 bytes packed INT2 + 4 bytes FP16(alpha) + FP16(scale) = 36 bytes!
int32_t barbatos_paged_full_attn_f32(
    const float* q,                // [rows, 24, 128]
    const float* r,                // [rows, 24, 16]
    const float* sink,             // [rows, 24]
    const float* gate,             // [rows, 3072]
    const float* rel_table,        // [1024, 16] transposed
    const uint8_t* fp8_page_pool,
    const uint8_t* res2_page_pool, // may be NULL if no pages use LoopResidualInt2
    const uint32_t* page_ids,      // [num_pages] physical page index in fp8_page_pool
    const uint32_t* res2_page_ids, // [num_pages] physical page index in res2_page_pool (or UINT32_MAX)
    const uint8_t* page_encodings, // [num_pages] BarbatosKvEncoding
    const int32_t* pos,            // [rows]
    int32_t rows,
    int32_t full_visit_idx,        // 0..7
    int32_t anchor_visit_idx,      // pass-2 visit idx (5 or 6) or -1
    int32_t res_slot_idx,          // 0..3 for looped non-anchor visits, or -1
    float* out,                    // [rows, 3072] (may be NULL if out_q8_1 is provided)
    void* out_q8_1,                // optional [rows, 96] SmemQ8_1 output
    float* splitk_scratch,         // optional Split-K scratch: up to 1.22 MiB (rows*24*8*132*4 B for rows=2..32; 4*24*130*4 B for rows==1)
    void* stream
);

int32_t barbatos_paged_full_attn_batch_f32(
    const float* q,
    const float* r,
    const float* sink,
    const float* gate,
    const float* rel_table,
    const uint8_t* fp8_page_pool,
    const uint8_t* res2_page_pool,
    const uint32_t* batch_page_ids,
    const uint32_t* batch_res2_page_ids,
    const uint8_t* batch_page_encodings,
    int32_t batch_page_stride,
    const int32_t* pos,
    int32_t rows,
    int32_t full_visit_idx,
    int32_t anchor_visit_idx,
    int32_t res_slot_idx,
    float* out,
    void* out_q8_1,
    float* splitk_scratch,
    void* stream
);

// Cross-loop ResidualQuant compactor:
// Compresses a single 16-token page's 4 non-anchor looped visits (full visits 1,2,3,4 -> L11p0, L17p0, L11p1, L17p1)
// relative to their Pass-2 FP8 anchors (full visits 5,6 -> L11p2, L17p2) using Walsh-Hadamard rotation + LS scale + INT2.
int32_t barbatos_residual_compact_page(
    const uint8_t* fp8_page_pool,
    uint32_t src_fp8_page_id,
    uint8_t* res2_page_pool,
    uint32_t dst_res2_page_id,
    void* stream
);

// ---- MoE Routing & Live RSI Overlay Dispatch (moe_overlay.cu) ----

// Sigmoid router + exp_probs_b top-k selection + normalized weights * weight_scale
int32_t barbatos_moe_route_sigmoid(
    const float* logits,     // [rows, n_expert]
    const float* bias,       // [n_expert]
    int32_t* out_ids,        // [rows, k]
    float* out_weights,      // [rows, k]
    int32_t rows,
    int32_t n_expert,
    int32_t k,
    float weight_scale,
    void* stream
);

// Softmax router + top-k selection + renormalization (Qwen4-35B-A3B: 256 experts, top-8)
int32_t barbatos_moe_route_softmax(
    const float* logits,     // [rows, n_expert]
    int32_t* out_ids,        // [rows, k]
    float* out_weights,      // [rows, k]
    int32_t rows,
    int32_t n_expert,
    int32_t k,
    void* stream
);

// MoE Top-K expert forward using per-layer device pointer table `expert_ptrs[128]` (live RSI overlay!)
// Supports quant_type == 40 (NVFP4: 36B blocks + 16B FP32 {s_gate, s_up, s_down, 0} tail)
// and quant_type == 8 (Q8_0: 34B blocks).
// Computes exact softcapped SwiGLU:
//   h = gate_softcap * tanh(g / gate_softcap) * sigmoid(g) * up_softcap * tanh(u / up_softcap)
// and accumulates weighted sum over k experts into out_f32[rows, n_embd].
int32_t barbatos_moe_forward_overlay(
    const float* x_f32,            // [rows, n_embd]
    const int32_t* expert_ids,     // [rows, k]
    const float* expert_weights,   // [rows, k]
    const uint64_t* expert_ptrs,   // [n_expert] device array of device pointers (from active RSI overlay!)
    float* scratch_gu,             // [rows * k * n_ff] FP32 scratch for hidden h
    float* out_f32,                // [rows, n_embd]
    void* scratch_q8_1,            // pre-quantized Q8_1 / MMA scratch (up to ~86 MiB for NVFP4 large-batch prefill; also used by Q8_0 coda experts L20..23)
    int32_t rows,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    int32_t quant_type,            // 40 = NVFP4, 8 = Q8_0
    float gate_softcap,
    float up_softcap,
    void* stream
);

// Runtime M_TILE override for large-batch NVFP4 MoE MMA (0 = auto heuristic, 32/64/128 = forced).
void barbatos_set_moe_m_tile(int32_t m_tile);

// Fused 1-launch MoE router BF16 GEMM + top-k softmax + grouped NVFP4/MXF4 prep (rows 1..=64).
int32_t barbatos_moe_router_top8_prep_nvfp4_f32(
    const uint16_t* w_router_bf16,
    const float* x_f32,
    float* router_logits_scratch,
    int32_t* out_ids,
    float* out_weights,
    float* out_zero,
    void* scratch_aux,
    int32_t rows,
    int32_t n_embd,
    int32_t n_expert,
    int32_t k,
    int32_t prep_mode,
    void* stream
);

// End-to-end fused Qwen4 NVFP4 MoE (router+top8+prep + up + down = 3 launches/layer, rows 1..=64).
int32_t barbatos_moe_router_top8_forward_overlay_f32(
    const uint16_t* w_router_bf16,
    const float* x_f32,
    float* router_logits_scratch,
    int32_t* out_ids,
    float* out_weights,
    const uint64_t* expert_ptrs,
    float* scratch_gu,
    float* out_f32,
    void* scratch_aux,
    int32_t rows,
    int32_t n_embd,
    int32_t n_ff,
    int32_t n_expert,
    int32_t k,
    int32_t quant_type,
    float gate_softcap,
    float up_softcap,
    void* stream
);

// ---- DFlash2 Block-8 Speculative Drafter Kernels (dflash2.cu) ----

int32_t barbatos_dflash2_make_mask(
    const uint16_t* emb_bf16,
    int32_t mask_id,
    const float* embed_norm,
    float eps,
    float* mask_out,
    void* stream
);

int32_t barbatos_dflash2_gather_q8_soa_rows(
    const uint16_t* src_bf16,
    const int32_t* ids,
    void* dst_q8_soa,
    int32_t n_short,
    int32_t dim,
    void* stream
);

int32_t barbatos_dflash2_pack_taps_q8_1(
    const float* tap,
    int32_t tap_stride_rows,
    int32_t row0,
    int32_t rows,
    void* out_q8_1,
    void* stream
);

int32_t barbatos_dflash2_kv_commit(
    const float* kb,
    const float* vb,
    const float* k_norm,
    float eps,
    float rope_base,
    const int32_t* pos_dev,
    int32_t rows,
    uint16_t* k_ring,
    uint16_t* v_ring,
    int32_t cap,
    void* stream
);

int32_t barbatos_dflash2_block_inputs_norm_q8(
    const uint16_t* emb_bf16,
    const int32_t* meta_dev,
    const float* embed_norm,
    float target_eps,
    const float* mask_vec,
    const float* l0_attn_norm,
    float df2_eps,
    int32_t batch,
    float* x_out,
    float* xn_out,
    void* act_q8_out,
    void* stream
);

int32_t barbatos_dflash2_conv2_pre_q8(
    const float* z,
    const float* dyn,
    const float* base,
    int32_t batch,
    void* act_q8_out,
    void* stream
);

int32_t barbatos_dflash2_conv2_post_add_norm_q8(
    const float* z,
    const float* dyn,
    const float* base,
    float* x,
    const float* norm_w,
    float eps,
    int32_t batch,
    float* xn_out,
    void* act_q8_out,
    void* stream
);

int32_t barbatos_dflash2_block_qk_prep(
    const float* q,
    const float* kb,
    const float* vb,
    const float* q_norm,
    const float* k_norm,
    float eps,
    float rope_base,
    const int32_t* meta_dev,
    int32_t batch,
    float* q_rot_out,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    int32_t cap,
    void* stream
);

int32_t barbatos_dflash2_block_attn_q8(
    const float* q_rot,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    const int32_t* meta_dev,
    int32_t batch,
    int32_t cap,
    int32_t window,
    void* out_q8,
    void* stream
);

int32_t barbatos_dflash2_norm_draft_rows(
    const float* x,
    const float* norm_w,
    float eps,
    int32_t batch,
    int32_t n_drafts,
    float* hd_out,
    void* hd_q8_out,
    void* stream
);

int32_t barbatos_dflash2_top16(
    const float* logits,
    int32_t n_drafts,
    int32_t n_vocab,
    int32_t n_cols,
    const int32_t* col_map,
    float cap,
    void* scratch,
    int32_t* cand_out,
    float* tail_lse_out,
    void* stream
);

int32_t barbatos_dflash2_select(
    const int32_t* meta_dev,
    const int32_t* cand,
    const float* tail_lse,
    const float* g,
    const uint16_t* pred,
    const uint16_t* succ,
    int32_t batch,
    int32_t n_drafts,
    float cap,
    int32_t* ids_out,
    float* conf_out,
    void* stream
);

// ---- Qwen4-35B-A3B & Dual-Motor Kernels (qwen4_hc.cu, qwen4_gdn.cu, qwen4_qsa.cu, qwen4_ple.cu, dual_ops.cu) ----

int32_t barbatos_embed_bf16_f32(
    const uint16_t* embed_bf16,
    const int32_t* token_ids,
    float* out_f32,
    int32_t rows,
    int32_t n_embd,
    void* stream
);

int32_t barbatos_shared_expert_gate_add_f32(
    float* out_inout,
    const float* shexp_out,
    const float* gate_scalar,
    int32_t rows,
    int32_t dim,
    void* stream
);

int32_t barbatos_topk_logits_f32(
    const float* logits,
    int32_t* out_ids,
    float* out_probs,
    float* out_entropy,
    float* out_margin,
    int32_t rows,
    int32_t vocab,
    int32_t k,
    void* stream
);

int32_t barbatos_platos_key_inject_f32(
    float* h_inout,
    const float* peer_proj,
    const float* gate_logit,
    int32_t rows,
    int32_t dim,
    float g_max,
    float bias_g,
    float lambda_div,
    void* stream
);

int32_t barbatos_qwen4_hc_expand_f32(
    const float* x,
    float* h_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
);

int32_t barbatos_qwen4_hc_group_rmsnorm_f32(
    const float* h,
    const float* w,
    float* out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_hc_silu_div_f32(
    float* z,
    int32_t rows,
    int32_t lowrank,
    int32_t hc_count,
    void* stream
);

int32_t barbatos_qwen4_hc_silu_div_q8_f32(
    const float* z_in,
    void* z_q8_out,
    const float* inj_partials,
    float* inj_out,
    int32_t rows,
    int32_t lowrank,
    int32_t hc_count,
    void* stream
);

int32_t barbatos_qwen4_hc_mix_f32(
    const float* h_norm,
    const float* up_logits,
    float* mixed_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
);

int32_t barbatos_qwen4_hc_inject_add_f32(
    float* h_inout,
    const float* branch_out,
    const float* inj_logits,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
);

int32_t barbatos_qwen4_loop_exit_blend_f32(
    const float* h_pass0,
    float* h_pass1_inout,
    int32_t n_elems,
    float alpha,
    void* stream
);

int32_t barbatos_qwen4_loop_adaptive_blend_f32(
    const float* h_pass0,
    float* h_pass1_inout,
    float* out_drift,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float alpha_base,
    void* stream
);

int32_t barbatos_qwen4_hc_down_silu_inject_1row_f32(
    const uint16_t* down_bf16,
    const uint16_t* inject_bf16,
    const float* h_norm,
    float* z_out,
    float* inj_out,
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count,
    void* stream
);

int32_t barbatos_qwen4_hc_up_mix_1row_f32(
    const uint16_t* up_bf16,
    const float* hc_z,
    const float* h_norm,
    float* mixed_out,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
);

int32_t barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32(
    const float* h,
    const float* w,
    float* out_f32,
    void* out_q8,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_hc_inject_rmsnorm_q8_1row_f32(
    float* h_inout,
    const float* branch_out,
    const float* inj_logits,
    const float* next_norm_w,
    float* out_f32,
    void* out_q8,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
    const float* x_in,
    const float* z,
    const float* norm_w,
    void* out_q8,
    int32_t num_v_heads,
    float eps,
    void* stream
);

// Batched 1-token-per-slot GDN conv1d+SiLU across `batch` independent Qwen4 lanes in ONE launch!
int32_t barbatos_qwen4_gdn_conv1d_silu_batch_f32(
    const float* qkv_in,          // [batch, conv_dim]
    const float* conv_w,          // [conv_dim, 4]
    const uint64_t* conv_ptrs,    // [batch] device pointers to each slot's [conv_dim, 3]
    float* qkv_out,               // [batch, conv_dim]
    int32_t batch,
    int32_t conv_dim,
    void* stream
);

// Batched 1-token-per-slot GDN recurrence across `batch` independent Qwen4 lanes in ONE launch!
int32_t barbatos_qwen4_gdn_recurrence_batch_f32(
    const float* qkv_silu,        // [batch, conv_dim]
    const float* alpha,           // [batch, num_v_heads]
    const float* beta_raw,        // [batch, num_v_heads]
    const float* ssm_a,           // [num_v_heads]
    const float* dt_bias,         // [num_v_heads]
    const uint64_t* ssm_ptrs,     // [batch] device pointers to each slot's [num_v_heads, 128, 128]
    float* out,                   // [batch, num_v_heads * 128]
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

// Fused Batched 1-token-per-slot GDN recurrence + RMSNorm + Sigmoid-Gate + Q8_1 quant (0 gdn_out roundtrip!)
int32_t barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_f32(
    const float* qkv_silu,        // [batch, conv_dim]
    const float* alpha,           // [batch, num_v_heads]
    const float* beta_raw,        // [batch, num_v_heads]
    const float* ssm_a,           // [num_v_heads]
    const float* dt_bias,         // [num_v_heads]
    const uint64_t* ssm_ptrs,     // [batch]
    const float* z_gate,          // [batch, num_v_heads * 128]
    const float* norm_w,          // [128]
    void* out_q8,                 // [batch * num_v_heads * 4] Q8_1
    float rms_eps,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
    const float* qkv_in,          // [batch * k_steps, conv_dim]
    const float* conv_w,          // [conv_dim, 4]
    const uint64_t* conv_ptrs,    // [batch]
    float* conv_snaps_visit,      // [batch, k_steps - 1, conv_dim, 3]
    float* qkv_out,               // [batch * k_steps, conv_dim]
    int32_t batch,
    int32_t k_steps,
    int32_t conv_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_batch_log_f32(
    const float* qkv_silu,        // [batch * k_steps, conv_dim]
    const float* alpha,           // [batch * k_steps, num_v_heads]
    const float* beta_raw,        // [batch * k_steps, num_v_heads]
    const float* ssm_a,           // [num_v_heads]
    const float* dt_bias,         // [num_v_heads]
    const uint64_t* ssm_ptrs,     // [batch] (read-only)
    float* gdn_log_visit,         // [batch * k_steps, log_row_stride]
    float* out,                   // [batch * k_steps, num_v_heads * 128]
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_commit_batch_all_f32(
    const uint64_t* ssm_ptrs_all, // [n_lin * batch]
    const float* gdn_log_all,     // [n_lin, batch, k_steps, log_row_stride]
    const int32_t* keep_lens,     // [batch]
    int32_t n_lin,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
);

int32_t barbatos_qwen4_gdn_conv_commit_batch_all_f32(
    const uint64_t* conv_ptrs_all, // [n_lin * batch]
    const float* conv_snaps_all,   // [n_lin, batch, k_steps - 1, conv_elems]
    const int32_t* keep_lens,      // [batch]
    int32_t n_lin,
    int32_t batch,
    int32_t k_steps,
    int32_t conv_elems,
    void* stream
);

int32_t barbatos_qwen4_spec_accept_batch_i32(
    const int32_t* flat_tokens,    // [batch * k_steps]
    const int32_t* sample_out,     // [batch * k_steps]
    int32_t* keep_lens,            // [batch]
    int32_t batch,
    int32_t k_steps,
    void* stream
);

int32_t barbatos_qwen4_ple_conv_commit_batch_f32(
    const uint64_t* ple_ptrs,      // [batch]
    const float* ple_conv_snaps,   // [batch, max_snaps, ple_step_elems]
    const int32_t* keep_lens,      // [batch]
    int32_t batch,
    int32_t k_steps,
    int32_t max_snaps,
    int32_t ple_step_elems,
    void* stream
);

int32_t barbatos_qwen4_qsa_prep_all_1row_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
);

int32_t barbatos_qwen4_qsa_prep_all_batch_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    float* idx_q_out,
    const void* slots_dev,
    const int32_t* pos_dev,
    int32_t b_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slots_dev,
    void* out_q8,
    void* split_scratch,
    const int32_t* pos_dev,
    int32_t b_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slots_dev,
    void* out_q8,
    void* split_scratch,
    const int32_t* pos_dev,
    int32_t total_rows,
    int32_t k_steps,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_nvfp4_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slots_dev,
    void* out_q8,
    void* split_scratch,
    const int32_t* pos_dev,
    int32_t total_rows,
    int32_t k_steps,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
);

// Standalone Stage-0 sparse indexer entrypoints + scratch layout introspection (parity & bench).
void barbatos_qwen4_qsa_scratch_sel_layout(
    size_t* row_stride,
    size_t* off_sel_blk,
    size_t* off_sel_cnt
);

int32_t barbatos_qwen4_qsa_sparse_select_f32(
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t budget,
    void* stream
);

int32_t barbatos_qwen4_qsa_sparse_select_batch_f32(
    const float* idx_q,
    const void* slots_dev,
    void* split_scratch,
    const int32_t* pos_dev,
    int32_t total_rows,
    int32_t k_steps,
    int32_t budget,
    void* stream
);

// Runtime QSA decode split-K selector (0 = batch-adaptive auto; explicit 8, 16, 32, or 64).
void barbatos_set_qsa_split_k(int32_t split_k);

// Runtime QSA decode radix indexer override (<0 = env default, 0 = legacy 64-bin, >0 = 1-pass FP16-radix).
void barbatos_set_qsa_radix_decode(int32_t enabled);
void barbatos_set_qsa_batch_shared_kv(int32_t enabled);
void barbatos_set_qsa_prefill_sparse_2row(int32_t enabled);

int32_t barbatos_moe_route_softmax_zero_1row(
    const float* logits,
    int32_t* out_ids,
    float* out_weights,
    float* out_zero,
    int32_t zero_elems,
    int32_t n_expert,
    int32_t k,
    void* stream
);

int32_t barbatos_moe_forward_nvfp4_1row_prezeroed(
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint64_t* expert_ptrs,
    float* scratch_gu,
    float* out_f32,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap,
    void* stream
);

int32_t barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
    const void* down_q8_soa,
    const uint16_t* inject_bf16,
    const void* h_q8,
    const float* h_norm,
    float* z_out,
    float* inj_out,
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count,
    void* stream
);

int32_t barbatos_qwen4_hc_up_q8_mix_1row_f32(
    const void* up_q8_soa,
    const float* hc_z,
    const float* h_norm,
    float* mixed_out,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
);

int32_t barbatos_qwen4_hc_up_q8_mix_q8_1row_f32(
    const void* up_q8_soa,
    const float* hc_z,
    const float* h_norm,
    float* mixed_out,
    void* q8_out,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
);

int32_t barbatos_qwen4_gdn_conv1d_silu_f32(
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* qkv_out,
    int32_t rows,
    int32_t conv_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_norm_gate_f32(
    float* x_inout,
    const float* z,
    const float* norm_w,
    int32_t rows,
    int32_t num_v_heads,
    int32_t head_dim,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_q_prep_f32(
    const float* q_proj,
    const float* q_norm,
    float* q_out,
    float* gate_out,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_kv_commit_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    int32_t rows,
    int32_t pos_start,
    int32_t max_ctx,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_indexer_prep_f32(
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    int32_t rows,
    int32_t pos_start,
    int32_t max_ctx,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
);

int32_t barbatos_qwen4_qsa_q_prep_dpos_f32(
    const float* q_proj,
    const float* q_norm,
    float* q_out,
    float* gate_out,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_kv_commit_dpos_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_indexer_prep_dpos_f32(
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_splitk_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_splitk_dpos_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
);

int32_t barbatos_q8_0_soa_shexp_fused_1row_f32(
    const void* w_gate_soa,
    const void* w_up_soa,
    const void* w_down_soa,
    const uint16_t* w_gate_inp_bf16,
    const float* x_f32,
    float* shexp_h_buf,
    float* shexp_sig_buf,
    float* branch_out_inout,
    int32_t out_dim,
    int32_t n_ff,
    int32_t in_dim,
    void* stream
);

// Fused 2-launch Multi-Row (2..8 rows) Qwen4 Shared Expert (replaces 5 launches/layer -> 2 launches/layer!):
// Stage 1: INT8 TC vec128 SwiGLU(gate, up) -> direct Q8_1 `shexp_h_q8_buf` + parallel scalar gate `shexp_sig_buf`!
// Stage 2: INT8 TC vec128 down-proj + fused `branch_out += sig * y` epilogue!
int32_t barbatos_q8_0_soa_shexp_fused_multi_f32(
    const void* w_gate_soa,
    const void* w_up_soa,
    const void* w_down_soa,
    const uint16_t* w_gate_inp_bf16,
    const void* x_q8_1,
    const float* x_f32,
    void* shexp_h_q8_buf,
    float* shexp_sig_buf,
    float* branch_out_inout,
    int32_t rows,
    int32_t out_dim,
    int32_t n_ff,
    int32_t in_dim,
    void* stream
);

int32_t barbatos_qwen4_ple_gather_f32(
    const uint8_t* table,
    const uint64_t* row_ids,
    float* out,
    int32_t n_rows,
    uint64_t total_rows,
    int32_t is_q8,
    void* stream
);

int32_t barbatos_qwen4_ple_gather_q8_0_f32(
    const uint8_t* table,
    const uint64_t* row_ids,
    float* out,
    int32_t n_rows,
    uint64_t total_rows,
    void* stream
);

int32_t barbatos_qwen4_ple_gather_nvfp4_f32(
    const uint8_t* table,
    const uint64_t* row_ids,
    float* out,
    int32_t n_rows,
    uint64_t total_rows,
    void* stream
);

int32_t barbatos_qwen4_ple_gate_f32(
    const float* key_normed,
    const float* query_normed,
    const float* value,
    float* gated_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
);

int32_t barbatos_qwen4_ple_dilated_conv_add_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    float* hist,
    int32_t rows,
    int32_t C,
    void* stream
);

int32_t barbatos_qwen4_ple_dilated_conv_add_snap_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    float* hist,
    float* hist_snaps,
    int32_t rows,
    int32_t C,
    void* stream
);

int32_t barbatos_qwen4_ple_dilated_conv_add_batch_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    const uint64_t* hist_ptrs,
    int32_t batch,
    int32_t C,
    void* stream
);

int32_t barbatos_qwen4_ple_dilated_conv_add_batch_snap_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    const uint64_t* hist_ptrs,
    float* hist_snaps_all,
    int32_t batch,
    int32_t k_steps,
    int32_t max_snaps,
    int32_t C,
    void* stream
);

int32_t barbatos_qwen4_qsa_prep_all_batch_multi_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    float* idx_q_out,
    const void* slots_dev,
    const int32_t* pos_dev,
    int32_t total_rows,
    int32_t k_steps,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_prep_all_batch_multi_nvfp4_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    float* idx_q_out,
    const void* slots_dev,
    const int32_t* pos_dev,
    int32_t total_rows,
    int32_t k_steps,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_kv_commit_nvfp4_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    uint8_t* k_scl,
    uint8_t* v_scl,
    int32_t rows,
    int32_t pos_start,
    int32_t max_ctx,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_kv_commit_dpos_nvfp4_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    uint8_t* k_scl,
    uint8_t* v_scl,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_prep_all_1row_nvfp4_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    uint8_t* k_scl,
    uint8_t* v_scl,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_prep_all_batch_nvfp4_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    float* idx_q_out,
    const void* slots_dev,
    const int32_t* pos_dev,
    int32_t b_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slots_dev,
    void* out_q8,
    void* split_scratch,
    const int32_t* pos_dev,
    int32_t b_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_splitk_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    uint8_t* shadow_k,
    uint8_t* shadow_v,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_splitk_dpos_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    uint8_t* shadow_k,
    uint8_t* shadow_v,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    int32_t seq_cap,
    void* stream
);

int32_t barbatos_qwen4_gdn_conv1d_silu_snap_f32(
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* conv_snaps,
    float* qkv_out,
    int32_t rows,
    int32_t conv_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_log_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    float* gdn_log_visit,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_commit_all_f32(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    int32_t n_lin,
    int32_t max_rows,
    int32_t keep_len,
    int32_t from_base,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
);

int32_t barbatos_qwen4_gdn_conv_commit_all_f32(
    const uint64_t* conv_ptrs,
    const float* conv_snaps_all,
    int32_t n_lin,
    int32_t max_snaps,
    int32_t snap_idx,
    int32_t conv_elems,
    void* stream
);

// Device-keep_len variants for single-lane (B=1) folded CUDA-Graph accept + commit
// (saves pre-step ssm_base_all in-place when non-null for mid-block TIR rollback safety).
int32_t barbatos_qwen4_gdn_commit_all_dev_keep_f32(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    const int32_t* keep_len_dev,
    int32_t n_lin,
    int32_t max_rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
);

int32_t barbatos_qwen4_gdn_commit_all_dev_keep_fp16state_f32(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    const int32_t* keep_len_dev,
    int32_t n_lin,
    int32_t max_rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
);

int32_t barbatos_qwen4_gdn_conv_commit_all_dev_keep_f32(
    const uint64_t* conv_ptrs,
    const float* conv_snaps_all,
    const int32_t* keep_len_dev,
    int32_t n_lin,
    int32_t k_steps,
    int32_t max_snaps,
    int32_t conv_elems,
    void* stream
);

int32_t barbatos_qwen4_hc_mean_f32(
    const float* h,
    float* out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
);

int32_t barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
    const float* h,
    const float* w,
    float* out_f32,
    void* out_q8,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_hc_group_rmsnorm_q8_inj_multi_f32(
    const float* h,
    const float* w,
    float* out_f32,
    void* out_q8,
    const uint16_t* inject_bf16,
    float* inj_partials,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
    float* h_inout,
    const float* branch_out,
    const float* inj_logits,
    const float* next_norm_w,
    float* out_f32,
    void* out_q8,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_hc_inject_rmsnorm_q8_inj_multi_f32(
    float* h_inout,
    const float* branch_out,
    const float* inj_logits,
    const float* next_norm_w,
    float* out_f32,
    void* out_q8,
    const uint16_t* next_inject_bf16,
    float* inj_partials,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
    const void* down_q8_soa,
    const uint16_t* inject_bf16,
    const void* h_q8,
    const float* h_norm,
    float* z_out,
    float* inj_out,
    int32_t rows,
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count,
    void* stream
);

int32_t barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
    const void* up_q8_soa,
    const float* hc_z,
    const float* h_norm,
    float* mixed_out,
    void* q8_out,
    int32_t rows,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
);

#if defined(__linux__)
// CUDA BatchSpec only: 26,28,30,32 rows. HC dimensions 2048 x 4, rank 256.
// acts: 256 x 48 bytes/row in, 64 x 48 bytes/row out; mixed and inject optional.
int32_t barbatos_qwen4_hc_verify32_f32(
    const void* down, const void* up, const uint16_t* inject,
    const float* norm, void* acts, float* z, float* inj, float* mixed,
    int32_t rows, void* stream);
// hidden is FP32 [rows,512], NOT Q8_1. sig is FP32 [rows]. in/out widths 2048.
int32_t barbatos_qwen4_shexp_verify32_f32(
    const void* gate, const void* up, const void* down, const uint16_t* gate_inp,
    const void* x_q8, const float* x, float* hidden, float* sig, float* out,
    int32_t rows, int32_t out_dim, int32_t n_ff, int32_t in_dim, void* stream);
// Single-pass 32-row Q8_0 preq verification GEMM (rows in {26,28,30,32}; out_dim >= 4096; in_dim % 128 == 0).
int32_t barbatos_qwen4_gemm_preq_verify32_f32(
    const void* w_q8_soa,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
);
// Single-pass 32-row 6-way Q6 verification GEMM (rows in {26,28,30,32}; in_dim % 128 == 0; d_i >= 0; total_t >= 200).
int32_t barbatos_qwen4_gemm_q6_verify32_f32(
    const void* w0, float* out0, int32_t d0,
    const void* w1, float* out1, int32_t d1,
    const void* w2, float* out2, int32_t d2,
    const void* w3, float* out3, int32_t d3,
    const void* w4, float* out4, int32_t d4,
    const void* w5, float* out5, int32_t d5,
    const void* x_q8_1,
    int32_t rows,
    int32_t in_dim,
    void* stream
);

// ---- Packed 24-row speculative verification kernels (Linux CUDA only) ----
typedef struct {
    int32_t row_start;  // anchor row index in [0, total_rows)
    int32_t row_len;    // 1 + depth_b in [1, 4] (1 => anchor-only)
    int32_t snap_base;  // GDN conv snapshot offset in [0, total_snaps]; unused when row_len == 1
    int32_t _pad;
} BarbatosPackedLaneDesc; // 16 bytes, align 16

int32_t barbatos_qwen4_ple_dilated_conv_add_packed_snap_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    const uint64_t* hist_ptrs,
    float* hist_snaps_all,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t batch,
    int32_t total_rows,
    int32_t max_snaps,
    int32_t C,
    void* stream
);

int32_t barbatos_qwen4_ple_conv_commit_packed_f32(
    const uint64_t* ple_ptrs,
    const float* ple_conv_snaps,
    const int32_t* keep_lens,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t batch,
    int32_t max_snaps,
    int32_t ple_step_elems,
    void* stream
);

int32_t barbatos_qwen4_gdn_conv1d_silu_packed_snap_f32(
    const float* qkv_in,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    float* conv_snaps_visit,
    float* qkv_out,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t batch,
    int32_t total_rows,
    int32_t total_snaps,
    int32_t conv_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_packed_log_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    float* out,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t batch,
    int32_t total_rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_spec_accept_packed_i32(
    const int32_t* flat_tokens,
    const int32_t* sample_out,
    int32_t* keep_lens,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t batch,
    int32_t total_rows,
    void* stream
);

int32_t barbatos_qwen4_gdn_commit_packed_all_f32(
    const uint64_t* ssm_ptrs_all,
    const float* gdn_log_all,
    const int32_t* keep_lens,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t n_lin,
    int32_t batch,
    int32_t total_rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
);

int32_t barbatos_qwen4_gdn_conv_commit_packed_all_f32(
    const uint64_t* conv_ptrs_all,
    const float* conv_snaps_all,
    const int32_t* keep_lens,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t n_lin,
    int32_t batch,
    int32_t total_snaps,
    int32_t conv_elems,
    void* stream
);

int32_t barbatos_qwen4_qsa_prep_all_packed_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    float* idx_q_out,
    const void* slots_dev,
    const int32_t* pos_dev,
    const int32_t* row_start_len,
    int32_t total_rows,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_prep_all_packed_nvfp4_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    float* idx_q_out,
    const void* slots_dev,
    const int32_t* pos_dev,
    const int32_t* row_start_len,
    int32_t total_rows,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

// Opt-in 32-row (rows 25..=32, even or odd) BF16 GEMM entry point for wide dense
// shapes (MoE router 256x2048, PLE key 8192x2048, etc.): out_dim in 32..=8192, in_dim % 64 == 0,
// 16-byte aligned w_bf16/x_f32. Default barbatos_bf16_gemm_f32 is unchanged.
int32_t barbatos_bf16_gemm_32_f32(
    const uint16_t* w_bf16,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
);
// Opt-in 32-row (rows 25..=32) Q8_0 preq attn_out GEMM entry point: out_dim in
// 512..=4096, in_dim % 128 == 0, 16-byte aligned Q8_0 SoA / Q8_1 activations.
int32_t barbatos_q8_0_soa_gemm_preq_outproj32_f32(
    const void* w_q8_soa,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
);

// ---- 64-lane helper entry points (rows 25..=64, odd and even; Linux CUDA only) ----
// HC two-launch path, same signature as verify32 but accepts 25..=64 rows.
int32_t barbatos_qwen4_hc_batch64_f32(
    const void* down, const void* up, const uint16_t* inject,
    const float* norm, void* acts, float* z, float* inj, float* mixed,
    int32_t rows, void* stream);
// Shared expert: hidden is FP32 [rows,512], sig is FP32 [rows]; widths 2048.
int32_t barbatos_qwen4_shexp_batch64_f32(
    const void* gate, const void* up, const void* down, const uint16_t* gate_inp,
    const void* x_q8, const float* x, float* hidden, float* sig, float* out,
    int32_t rows, int32_t out_dim, int32_t n_ff, int32_t in_dim, void* stream);
// Q8_0 preq GEMM for 25..=64 rows (out_dim >= 4096: nosmem<4>; else <1,4>).
int32_t barbatos_qwen4_gemm_preq_batch64_f32(
    const void* w_q8_soa,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
);
// Six-way Q6 preq GEMM for 25..=64 rows (q6<4,2> across blockIdx.y).
int32_t barbatos_qwen4_gemm_q6_batch64_f32(
    const void* w0, float* out0, int32_t d0,
    const void* w1, float* out1, int32_t d1,
    const void* w2, float* out2, int32_t d2,
    const void* w3, float* out3, int32_t d3,
    const void* w4, float* out4, int32_t d4,
    const void* w5, float* out5, int32_t d5,
    const void* x_q8_1,
    int32_t rows,
    int32_t in_dim,
    void* stream
);
// Wide BF16 GEMM for 25..=64 rows using bf16_gemm_rows8_mma_splitk_kernel.
int32_t barbatos_bf16_gemm_64_f32(
    const uint16_t* w_bf16,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
);

// Native Blackwell NVFP4 dense GEMM (qwen4_nvfp4_dense.cu).
// w_nvfp4: [out_dim][in_dim/64][36] 36-byte NVFP4 blocks; x_f32: [rows, in_dim] FP32.
// scratch: see barbatos_qwen4_nvfp4_dense_scratch_bytes(rows, in_dim).
int32_t barbatos_qwen4_nvfp4_dense_gemm_f32(
    const void* w_nvfp4,
    float w_gscale,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* scratch,
    void* stream
);
// Same NVFP4 dense GEMM consuming pre-quantized 48-byte Barbatos SmemQ8_1 activations.
int32_t barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32(
    const void* w_nvfp4,
    float w_gscale,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* scratch,
    void* stream
);
size_t barbatos_qwen4_nvfp4_dense_scratch_bytes(int32_t rows, int32_t in_dim);
size_t barbatos_qwen4_nvfp4_shexp_scratch_bytes(int32_t rows, int32_t in_dim, int32_t n_ff);
// Fused NVFP4 shared expert: gate + up + SwiGLU + scalar_gate + down + residual add (3-4 launches total).
int32_t barbatos_qwen4_nvfp4_shexp_fused_f32(
    const void* w_gate_nvfp4,
    float gs_gate,
    const void* w_up_nvfp4,
    float gs_up,
    const void* w_down_nvfp4,
    float gs_down,
    const uint16_t* w_gate_inp_bf16,
    const float* x_f32,
    float* branch_out_inout,
    int32_t rows,
    int32_t out_dim,
    int32_t n_ff,
    int32_t in_dim,
    void* scratch,
    void* stream
);
// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i] over n FP32 elements.
int32_t barbatos_qwen4_nvfp4_dense_swiglu_f32(
    const float* gate,
    const float* up,
    float* out,
    int32_t n,
    void* stream
);
#endif

int32_t barbatos_qwen4_hc_up_q8_mix_preq_f32(
    const void* up_q8_soa,
    const void* z_q8_1,
    const float* h_norm,
    float* mixed_out,
    int32_t rows,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
);

int32_t barbatos_qwen4_hc_up_q8_mix_q8_preq_f32(
    const void* up_q8_soa,
    const void* z_q8_1,
    const float* h_norm,
    float* mixed_out,
    void* q8_out,
    int32_t rows,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
);

// ---- Qwen4-35B-A3B DFlash2 Block-8 Speculative Drafter (qwen4_dflash2.cu) ----

int32_t barbatos_qdf2_quantize_bf16_to_q8_soa(
    const uint16_t* src_bf16,
    void* dst_q8_soa,
    int32_t n_rows,
    int32_t dim,
    void* stream
);

int32_t barbatos_qdf2_make_mask(
    const uint16_t* emb_bf16,
    int32_t mask_id,
    float* mask_out,
    void* stream
);

int32_t barbatos_qdf2_pack_taps_q8_1(
    const float* tap,
    int32_t tap_stride_rows,
    int32_t row0,
    int32_t rows,
    void* out_q8_1,
    void* stream
);

int32_t barbatos_qdf2_kv_commit(
    const float* kb,
    const float* vb,
    const float* k_norm,
    float eps,
    float rope_base,
    int32_t pos0,
    int32_t rows,
    uint16_t* k_ring,
    uint16_t* v_ring,
    int32_t cap,
    void* stream
);

int32_t barbatos_qdf2_block_inputs_norm_q8(
    const uint16_t* emb_bf16,
    const int32_t* meta_dev,
    const float* mask_vec,
    const float* l0_attn_norm,
    float df2_eps,
    float* x_out,
    float* xn_out,
    void* act_q8_out,
    void* stream
);

int32_t barbatos_qdf2_conv2_pre_q8(
    const float* z,
    const float* dyn,
    const float* base,
    void* act_q8_out,
    void* stream
);

int32_t barbatos_qdf2_conv2_post_add_norm_q8(
    const float* z,
    const float* dyn,
    const float* base,
    float* x,
    const float* norm_w,
    float eps,
    float* xn_out,
    void* act_q8_out,
    void* stream
);

int32_t barbatos_qdf2_block_qk_prep(
    const float* q,
    const float* kb,
    const float* vb,
    const float* q_norm,
    const float* k_norm,
    float eps,
    float rope_base,
    const int32_t* meta_dev,
    float* q_rot_out,
    uint16_t* k_ring,
    uint16_t* v_ring,
    int32_t cap,
    void* stream
);

int32_t barbatos_qdf2_block_attn_q8(
    const float* q_rot,
    const uint16_t* k_ring,
    const uint16_t* v_ring,
    const int32_t* meta_dev,
    int32_t cap,
    int32_t window,
    void* out_q8,
    void* stream
);

int32_t barbatos_qdf2_norm_draft_rows(
    const float* x,
    const float* norm_w,
    float eps,
    int32_t n_drafts,
    float* hd_out,
    void* hd_q8_out,
    void* stream
);

int32_t barbatos_qdf2_top16(
    const float* logits,
    int32_t n_drafts,
    int32_t n_vocab,
    float cap,
    void* scratch,
    int32_t* cand_out,
    float* tail_lse_out,
    void* stream
);

int32_t barbatos_qdf2_select(
    const int32_t* meta_dev,
    const int32_t* cand,
    const float* tail_lse,
    const float* g,
    const uint16_t* pred,
    const uint16_t* succ,
    int32_t n_drafts,
    float cap,
    int32_t* ids_out,
    float* conf_out,
    void* stream
);

int32_t barbatos_qdf2_block_inputs_norm_q8_batch(
    const uint16_t* emb_bf16,
    const int32_t* meta_dev,
    const float* mask_vec,
    const float* l0_attn_norm,
    float df2_eps,
    int32_t batch,
    float* x_out,
    float* xn_out,
    void* act_q8_out,
    void* stream
);

int32_t barbatos_qdf2_conv2_pre_q8_batch(
    const float* z,
    const float* dyn,
    const float* base,
    int32_t batch,
    void* act_q8_out,
    void* stream
);

int32_t barbatos_qdf2_conv2_post_add_norm_q8_batch(
    const float* z,
    const float* dyn,
    const float* base,
    float* x,
    const float* norm_w,
    float eps,
    int32_t batch,
    float* xn_out,
    void* act_q8_out,
    void* stream
);

int32_t barbatos_qdf2_block_qk_prep_batch(
    const float* q,
    const float* kb,
    const float* vb,
    const float* q_norm,
    const float* k_norm,
    float eps,
    float rope_base,
    const int32_t* meta_dev,
    float* q_rot_out,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    int32_t batch,
    int32_t cap,
    void* stream
);

int32_t barbatos_qdf2_block_attn_q8_batch(
    const float* q_rot,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    const int32_t* meta_dev,
    int32_t batch,
    int32_t cap,
    int32_t window,
    void* out_q8,
    void* stream
);

int32_t barbatos_qdf2_norm_draft_rows_batch(
    const float* x,
    const float* norm_w,
    float eps,
    int32_t batch,
    int32_t n_drafts,
    float* hd_out,
    void* hd_q8_out,
    void* stream
);

int32_t barbatos_qdf2_select_batch(
    const int32_t* meta_dev,
    const int32_t* cand,
    const float* tail_lse,
    const float* g,
    const uint16_t* pred,
    const uint16_t* succ,
    int32_t batch,
    int32_t n_drafts,
    float cap,
    int32_t* ids_out,
    float* conf_out,
    void* stream
);

// Sampled variant of barbatos_qdf2_select_batch for exact speculative rejection sampling.
// `sample_params_dev`: [batch] array of BarbatosTopKpParams (32B each). When inv_temp > 0,
// samples each draft token autoregressively from normalized top-16 q_d and writes the exact
// 16-entry (token_id, q_prob) distribution to draft_q_ids_out / draft_q_probs_out.
int32_t barbatos_qdf2_select_sampled_batch(
    const int32_t* meta_dev,
    const int32_t* cand,
    const float* tail_lse,
    const float* g,
    const uint16_t* pred,
    const uint16_t* succ,
    const void* sample_params_dev,
    int32_t batch,
    int32_t n_drafts,
    float cap,
    int32_t* ids_out,
    float* conf_out,
    int32_t* draft_q_ids_out,
    float* draft_q_probs_out,
    void* stream
);

int32_t barbatos_qdf2_pack_taps_q8_1_indexed(
    const float* tap,
    int32_t tap_stride_rows,
    const int32_t* commit_meta,
    int32_t total_rows,
    void* out_q8_1,
    void* stream
);

int32_t barbatos_qdf2_kv_commit_all_layers_batch(
    const float* kb,
    const float* vb,
    const uint64_t* k_norm_ptrs,
    float eps,
    float rope_base,
    const int32_t* commit_meta,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    int32_t n_layers,
    int32_t batch,
    int32_t total_rows,
    int32_t cap,
    void* stream
);

int32_t barbatos_qdf2_top16_mapped(
    const float* logits,
    int32_t n_drafts,
    int32_t n_vocab,
    int32_t n_cols,
    const int32_t* col_map,
    float cap,
    void* scratch,
    int32_t* cand_out,
    float* tail_lse_out,
    void* stream
);

// Penalty-safe mapped draft logit penalty pass for `BARBATOS_QWEN4_DFLASH2_SPECIAL_MAP=1`.
// Columns `[0, base_rows)` identity-map to token IDs `0..base_rows-1`; columns `[base_rows, n_cols)`
// (up to 256 entries) map via `special_tok_ids_dev[0 .. n_cols - base_rows - 1]` (e.g., `col_map + base_rows`).
// Applies identical ban/repetition/presence/frequency penalties as `barbatos_apply_penalties_f32`
// without aliasing unmapped mid-vocab IDs onto special-token columns.
int32_t barbatos_qdf2_apply_penalties_mapped_f32(
    float* logits,
    int32_t rows,
    int32_t n_cols,
    int32_t base_rows,
    const int32_t* special_tok_ids_dev,
    const void* descs_dev,
    const int32_t* token_ids_dev,
    const uint16_t* token_counts_dev,
    void* stream
);

// FP16 Tensor Core m16n8k16 GQA-8 DFlash2 block attention (1 CTA per (kv_head, b, split_k),
// 4x fewer KV ring reads than scalar) with configurable active output rows per block (1..=8).
int32_t barbatos_qdf2_block_attn_q8_tc_batch(
    const float* q_rot,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    const int32_t* meta_dev,
    int32_t batch,
    int32_t cap,
    int32_t window,
    int32_t out_rows_per_blk,
    void* out_q8,
    void* stream
);

int32_t barbatos_qdf2_block_attn_q8_tc(
    const float* q_rot,
    const uint16_t* k_ring,
    const uint16_t* v_ring,
    const int32_t* meta_dev,
    int32_t cap,
    int32_t window,
    int32_t out_rows_per_blk,
    void* out_q8,
    void* stream
);

int32_t barbatos_qdf2_block_attn_q8_batch_rows(
    const float* q_rot,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    const int32_t* meta_dev,
    int32_t batch,
    int32_t cap,
    int32_t window,
    int32_t out_rows_per_blk,
    void* out_q8,
    void* stream
);

int32_t barbatos_qdf2_conv2_pre_q8_strided(
    const float* z,
    const float* dyn,
    const float* base,
    int32_t batch,
    int32_t rows_per_blk,
    void* act_q8_out,
    void* stream
);

int32_t barbatos_qdf2_conv2_post_add_norm_q8_strided(
    const float* z,
    const float* dyn,
    const float* base,
    float* x,
    const float* norm_w,
    float eps,
    int32_t batch,
    int32_t rows_per_blk,
    int32_t dyn_stride_per_blk,
    float* xn_out,
    void* act_q8_out,
    void* stream
);

// General O(1) inverse-mapped logit penalties for arbitrary frequency-ranked draft col_maps.
int32_t barbatos_qdf2_apply_penalties_invmap_f32(
    float* logits,
    int32_t rows,
    int32_t n_cols,
    int32_t n_vocab,
    const int32_t* tok_to_col_dev,
    const void* descs_dev,
    const int32_t* token_ids_dev,
    const uint16_t* token_counts_dev,
    void* stream
);

int32_t barbatos_qdf2_gather_q8_soa_rows(
    const void* src_q8_soa,
    int32_t src_rows,
    const int32_t* col_map_dev,
    int32_t dst_rows,
    int32_t dim,
    void* dst_q8_soa,
    void* stream
);

int32_t barbatos_qdf2_gather_nvfp4_rows(
    const void* src_nvfp4,
    int32_t src_rows,
    const int32_t* col_map_dev,
    int32_t dst_rows,
    int32_t row_bytes,
    void* dst_nvfp4,
    void* stream
);


// ---- Qwen3-VL Vision Tower (qwen4_vision.cu) ----
// F32 activations, BF16 weights as stored in the pack's vision/mmproj section.

// Per-row LayerNorm with BF16 weight/bias (either may be NULL): out = norm(x) * w + b
int32_t barbatos_vit_layernorm_f32(
    const float* x,
    const uint16_t* w_bf16,
    const uint16_t* b_bf16,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
);

// x[row, c] += bias_bf16[c]
int32_t barbatos_vit_add_bias_bf16_f32(
    float* x_inout,
    const uint16_t* bias_bf16,
    int32_t rows,
    int32_t dim,
    void* stream
);

// Elementwise GELU, tanh approximation (ggml_gelu flavor, pinned to the llama.cpp reference)
int32_t barbatos_vit_gelu_tanh_f32(const float* x, float* out, int32_t n, void* stream);

// dst[p] = src[perm[p]] row-wise (spatial-merge token permutation)
int32_t barbatos_vit_permute_rows_f32(
    const float* src,
    float* dst,
    const int32_t* perm,
    int32_t rows,
    int32_t dim,
    void* stream
);

// x[row] += bilinear interpolation (align-corners) of the learned position table
// (pos_side x pos_side grid, BF16) at the row's (pos_x, pos_y) grid coordinate
int32_t barbatos_vit_pos_embed_add_bf16(
    float* x_inout,
    const uint16_t* pos_bf16,
    const int32_t* pos_x,
    const int32_t* pos_y,
    int32_t rows,
    int32_t dim,
    int32_t pos_side,
    int32_t grid_w,
    int32_t grid_h,
    void* stream
);

// Vision M-RoPE (ggml rope_vision) in place on one Q or K slice of a fused
// [rows, row_stride] buffer; slice starts at slice_offset within each row
int32_t barbatos_vit_rope_f32(
    float* qk,
    int32_t slice_offset,
    int32_t row_stride,
    int32_t rows,
    int32_t n_heads,
    int32_t head_dim,
    const int32_t* pos_x,
    const int32_t* pos_y,
    float theta_base,
    void* stream
);

// Full bidirectional SDPA over a fused QKV buffer ([rows, 3 * hidden] rows:
// Q | K | V), writing [rows, hidden]
int32_t barbatos_vit_sdpa_f32(
    const float* qkv,
    float* out,
    int32_t rows,
    int32_t hidden,
    int32_t n_heads,
    float scale,
    void* stream
);


// Explicit FP32 WY-16 prefill entry (reference/parity testing only; same math as
// barbatos_qwen4_gdn_recurrence_f32's rows>=32 branch).
int32_t barbatos_qwen4_gdn_prefill_wy16_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

// Opt-in FP16 recurrent-state entry points (BARBATOS_QWEN4_GDN_STATE_FP16=1).
// They read/write the GDN state matrix as packed __half (2 bytes/element) while
// keeping all recurrence math in FP32 registers. Existing FP32 entry points above
// are unchanged. `ssm_state`/`ssm_ptrs` buffers must be allocated at half size
// (`num_v_heads * 128 * 128 * 2` bytes per visit/head).
int32_t barbatos_qwen4_gdn_recurrence_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_1row_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_prefill_wy16_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_prefill_wy32_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_log_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    float* gdn_log_visit,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_commit_all_fp16state_f32(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    int32_t n_lin,
    int32_t max_rows,
    int32_t keep_len,
    int32_t from_base,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_batch_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_batch_log_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    float* out,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_commit_batch_all_fp16state_f32(
    const uint64_t* ssm_ptrs_all,
    const float* gdn_log_all,
    const int32_t* keep_lens,
    int32_t n_lin,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
);

// Runtime V_SPLITS override for GDN testing/benchmarking: -1 = env/default, 0 = force 1, 1 = auto, 2/4 = force.
void barbatos_qwen4_gdn_set_vsplit_override(int32_t mode);

// Fused single-slot GDN recurrence + per-head RMSNorm + sigmoid(z_gate) + Q8_1 quantization (supports V_SPLITS=4/2/1).
int32_t barbatos_qwen4_gdn_recurrence_norm_gate_q8_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_norm_gate_q8_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

// Fused single-slot speculative log-only GDN recurrence + RMSNorm + sigmoid(z_gate) + Q8_1.
int32_t barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

// Fused BatchSpec log-only GDN recurrence + RMSNorm + sigmoid(z_gate) + Q8_1 (supports V_SPLITS=4/2/1).
int32_t barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

typedef struct BarbatosQwen4DraftBridgeMeta {
    int32_t anchor;
    int32_t prev0;
    int32_t prev1;
    int32_t eos_id;
    int32_t gpu_lane_idx;
    int32_t pad;
} BarbatosQwen4DraftBridgeMeta;

typedef struct BarbatosQwen4PleHashConst {
    int64_t multipliers[3];
    int64_t vocab_sizes[16];
    int64_t offsets[16];
} BarbatosQwen4PleHashConst;

int32_t barbatos_qwen4_bridge_draft_to_verify(
    const BarbatosQwen4DraftBridgeMeta* meta,
    const int32_t* df2_ids,
    const int32_t* lkp_drafts,
    const int32_t* df2_q_ids,
    const float* df2_q_probs,
    int32_t* tok_ids_out,
    uint64_t* ple_row_ids_out,
    int32_t* reject_draft_ids_out,
    int32_t* reject_q_ids_out,
    float* reject_q_probs_out,
    const BarbatosQwen4PleHashConst* ple_const,
    int32_t batch,
    int32_t n_drafts,
    int32_t n_vocab,
    int32_t use_rejection,
    void* stream
);

// Slot-agnostic / dynamic-position indirect prefill helpers for CUDA-Graphed Bucketed Piggyback.
int32_t barbatos_qwen4_ple_dilated_conv_add_indirect_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    const uint64_t* hist_ptr_dev,
    int32_t rows,
    int32_t C,
    void* stream
);
int32_t barbatos_qwen4_gdn_conv1d_silu_indirect_f32(
    const float* qkv_in,
    const float* conv_w,
    const uint64_t* conv_state_ptr_dev,
    float* qkv_out,
    int32_t rows,
    int32_t conv_dim,
    void* stream
);
int32_t barbatos_qwen4_gdn_recurrence_indirect_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_state_ptr_dev,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);
int32_t barbatos_qwen4_gdn_recurrence_fp16state_indirect_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_state_ptr_dev,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);
int32_t barbatos_qwen4_qsa_kv_commit_slot_dpos_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    const void* slot_dev,
    const int32_t* pos_dev,
    int32_t rows,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);
int32_t barbatos_qwen4_qsa_kv_commit_slot_dpos_nvfp4_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    const void* slot_dev,
    const int32_t* pos_dev,
    int32_t rows,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);
int32_t barbatos_qwen4_qsa_indexer_prep_slot_dpos_f32(
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* idx_q_out,
    const void* slot_dev,
    const int32_t* pos_dev,
    int32_t rows,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);
int32_t barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slot_dev,
    const int32_t* pos_dev,
    float* out,
    void* split_scratch,
    int32_t rows,
    int32_t regime,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
);
int32_t barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_nvfp4_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slot_dev,
    const int32_t* pos_dev,
    float* out,
    void* split_scratch,
    int32_t rows,
    int32_t regime,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
);
int32_t barbatos_qwen4_qsa_prefill_2stage_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    size_t split_scratch_bytes,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
);
int32_t barbatos_qwen4_qsa_prefill_2stage_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    size_t split_scratch_bytes,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
);
int32_t barbatos_qwen4_qsa_prep_all_dpos_multi_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);
int32_t barbatos_qwen4_qsa_prep_all_dpos_multi_nvfp4_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    uint8_t* k_scl,
    uint8_t* v_scl,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);
int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
);
int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
);

// Runtime test/benchmark override for BARBATOS_QWEN4_DENSE_CTA_FIX (-1=env/default, 0=off, 1=on).
int32_t barbatos_qwen4_dense_cta_fix_set_override(int32_t mode);

// Direct TF32 vs BF16 Tensor Core WY32 GDN prefill entry points (parity & benchmarking).
int32_t barbatos_qwen4_gdn_prefill_wy32_tf32_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);
int32_t barbatos_qwen4_gdn_prefill_wy32_tf32_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);
int32_t barbatos_qwen4_gdn_prefill_wy32_bf16_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);
int32_t barbatos_qwen4_gdn_prefill_wy32_bf16_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

// Fused prefill WY32(BF16 TC)/WY16 + per-head RMSNorm + sigmoid(z) + Q8_1 quantization.
int32_t barbatos_qwen4_gdn_prefill_norm_gate_q8_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* gdn_out_scratch,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);
int32_t barbatos_qwen4_gdn_prefill_norm_gate_q8_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* gdn_out_scratch,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

// Fused conv1d_silu + GDN recurrence + per-head RMSNorm + sigmoid(z) + Q8_1 quantization
// for Single (K=1), Batch (B=1..64), and BatchSpec (K=2..8).
int32_t barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_f32(
    const float* qkv_raw,
    const float* conv_w,
    float* conv_state,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);
int32_t barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_fp16state_f32(
    const float* qkv_raw,
    const float* conv_w,
    float* conv_state,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);
int32_t barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_f32(
    const float* qkv_raw,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);
int32_t barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_fp16state_f32(
    const float* qkv_raw,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);
int32_t barbatos_qwen4_gdn_conv_recurrence_batch_log_norm_gate_q8_f32(
    const float* qkv_raw,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    float* conv_snaps_visit,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);
int32_t barbatos_qwen4_gdn_conv_recurrence_batch_log_norm_gate_q8_fp16state_f32(
    const float* qkv_raw,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    float* conv_snaps_visit,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

// ---- DDTree + Twig Hybrid Tree Speculative Decoding (Qwen4 B=1, T <= 24, branches <= 4, depth <= 8) ----
#define BARBATOS_QWEN4_TREE_MAX_NODES 24
#define BARBATOS_QWEN4_TREE_MAX_BRANCHES 4
#define BARBATOS_QWEN4_TREE_MAX_DEPTH 8

typedef struct BarbatosQwen4TreeMeta {
    int32_t n_nodes;             // 1..=24
    int32_t n_branches;          // 1..=4
    int32_t tok_ids[24];         // tok_ids[0] = anchor
    int8_t  parent[24];          // parent[0] = -1, parent[u] < u (topological order)
    int8_t  depth[24];           // depth[0] = 0, depth[u] in 0..=7
    uint32_t tree_mask[24];      // ancestor bitmask incl. self (bit v set iff v is ancestor of u or v == u)
    int8_t  anc3[24][3];         // GDN 4-tap conv1d ancestor indices ({-3,-2,-1} pre-tree or [0..23] in-tree)
    int8_t  anc9[24][9];         // PLE dilation-3 conv ancestor indices ({-9..-1} pre-tree or [0..23] in-tree)
    int8_t  branch_nodes[4][8];  // root-to-leaf node sequence per branch (branch_nodes[b][0] = 0)
    int8_t  branch_lens[4];      // length of each branch (1..=8)
    int8_t  owner_branch[24];    // smallest branch index owning node u (zero write races)
    int8_t  child_offset[24];    // start offset in children[] for node u's children
    int8_t  child_count[24];     // number of children of node u
    int8_t  children[24];        // packed child node indices
    float   node_prob[24];       // conditional draft prob q(tok[u] | parent[u]), node_prob[0] = 1.0f
    int32_t _pad;                // pad to exact 768 bytes (16-byte aligned)
} BarbatosQwen4TreeMeta;

int32_t barbatos_qdf2_select_tree_f32(
    const int32_t* meta_dev,
    const int32_t* cand,
    const float* tail_lse,
    const float* g,
    const uint16_t* pred,
    const uint16_t* succ,
    int32_t n_drafts,
    int32_t tree_nodes,
    int32_t max_branches,
    float cap,
    BarbatosQwen4TreeMeta* out_tree,
    void* stream
);

int32_t barbatos_qwen4_qsa_prep_tree_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    float* q_out,
    float* gate_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* idx_q_out,
    float* idx_k_tree_save,
    void* split_scratch,
    const BarbatosQwen4TreeMeta* tree_meta,
    int32_t tree_nodes,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_prep_tree_nvfp4_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    float* q_out,
    float* gate_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    uint8_t* k_scl,
    uint8_t* v_scl,
    float* idx_q_out,
    float* idx_k_tree_save,
    void* split_scratch,
    const BarbatosQwen4TreeMeta* tree_meta,
    int32_t tree_nodes,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_tree_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* out_q8,
    void* split_scratch,
    const BarbatosQwen4TreeMeta* tree_meta,
    int32_t tree_nodes,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
);

int32_t barbatos_qwen4_qsa_attn_gate_tree_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* out_q8,
    void* split_scratch,
    const BarbatosQwen4TreeMeta* tree_meta,
    int32_t tree_nodes,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
);

int32_t barbatos_qwen4_qsa_tree_compact_kv_f32(
    const void* qsa_slots_dev,
    const uint64_t* idx_k_norm_ptrs_dev,
    const float* idx_k_tree_save_all,
    const int32_t* accepted_nodes_dev,
    const int32_t* keep_len_dev,
    int32_t keep_len_host,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_qsa,
    int32_t max_tree_nodes,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_qsa_tree_compact_kv_nvfp4_f32(
    const void* qsa_slots_dev,
    const uint64_t* idx_k_norm_ptrs_dev,
    const float* idx_k_tree_save_all,
    const int32_t* accepted_nodes_dev,
    const int32_t* keep_len_dev,
    int32_t keep_len_host,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_qsa,
    int32_t max_tree_nodes,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
);

int32_t barbatos_qwen4_gdn_conv1d_silu_tree_f32(
    const float* qkv_in,
    const float* conv_w,
    const float* conv_state,
    const BarbatosQwen4TreeMeta* tree_meta,
    float* conv_snaps,
    float* qkv_out,
    int32_t tree_nodes,
    int32_t C,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_tree_log_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    const BarbatosQwen4TreeMeta* tree_meta,
    float* gdn_log_visit,
    float* out,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t tree_nodes,
    int32_t max_branches,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_recurrence_tree_log_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    const BarbatosQwen4TreeMeta* tree_meta,
    float* gdn_log_visit,
    float* out,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t tree_nodes,
    int32_t max_branches,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_commit_tree_all_f32(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    const int32_t* accepted_nodes_dev,
    const int32_t* keep_len_dev,
    int32_t keep_len_host,
    int32_t n_lin,
    int32_t max_rows,
    int32_t from_base,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_commit_tree_all_fp16state_f32(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    const int32_t* accepted_nodes_dev,
    const int32_t* keep_len_dev,
    int32_t keep_len_host,
    int32_t n_lin,
    int32_t max_rows,
    int32_t from_base,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
);

int32_t barbatos_qwen4_gdn_conv_commit_tree_all_f32(
    const uint64_t* conv_ptrs,
    const float* conv_snaps_all,
    const int32_t* accepted_nodes_dev,
    const int32_t* keep_len_dev,
    int32_t keep_len_host,
    int32_t n_lin,
    int32_t max_nodes,
    int32_t conv_elems,
    void* stream
);

int32_t barbatos_qwen4_ple_tree_row_ids_u64(
    const BarbatosQwen4TreeMeta* tree_meta,
    const int32_t* prev_ctx_dev,
    int32_t prev0_host,
    int32_t prev1_host,
    int32_t eos_id,
    const BarbatosQwen4PleHashConst* ple_const,
    int32_t tree_nodes,
    int32_t n_vocab,
    int32_t* tok_ids_out,
    uint64_t* ple_row_ids_out,
    void* stream
);

int32_t barbatos_qwen4_ple_dilated_conv_add_tree_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    const float* hist,
    float* hist_snaps,
    const BarbatosQwen4TreeMeta* tree_meta,
    int32_t tree_nodes,
    int32_t C,
    void* stream
);

int32_t barbatos_qwen4_ple_conv_commit_tree_f32(
    float* hist,
    const float* hist_snaps,
    const int32_t* accepted_nodes_dev,
    const int32_t* keep_len_dev,
    int32_t keep_len_host,
    int32_t max_nodes,
    int32_t C,
    void* stream
);

int32_t barbatos_spec_tree_accept_greedy_i32(
    const BarbatosQwen4TreeMeta* tree_meta,
    const int32_t* argmax_ids,
    int32_t* accepted_nodes_out,
    int32_t* accepted_tokens_out,
    int32_t* keep_len_out,
    void* stream
);

#ifdef __cplusplus
}
#endif
