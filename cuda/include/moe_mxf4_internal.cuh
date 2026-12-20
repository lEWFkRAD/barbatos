#ifndef BARBATOS_MOE_MXF4_H
#define BARBATOS_MOE_MXF4_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Internal cross-TU Blackwell OMMA.SF.16864 (`mxf4nvf4`) MoE dispatch helpers
// defined in `cuda/src/moe_mxf4.cu` and called from `cuda/src/moe_overlay.cu`.
int32_t barbatos_moe_prefill_fp4_enabled(void);
int32_t barbatos_moe_prefill_fp4_decode_enabled(void);
int32_t barbatos_moe_prefill_mxf4_f32(
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint64_t* expert_ptrs,
    float* scratch_h_f32,
    float* out_f32,
    void* scratch_aux,
    size_t scratch_bytes,
    int32_t rows,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap,
    void* stream
);
int32_t barbatos_moe_prefill_mxf4_prepped_f32(
    const float* expert_weights,
    const uint64_t* expert_ptrs,
    float* out_f32,
    void* scratch_aux,
    size_t scratch_bytes,
    int32_t rows,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap,
    void* stream
);

#ifdef __cplusplus
}
#endif

#endif // BARBATOS_MOE_MXF4_H
