//! Raw `extern "C"` FFI declarations grouped by kernel domain and re-exported flatly as `ffi::*`.

pub mod dense;
pub mod device;
pub mod dflash2;
pub mod dsv41;
pub mod dsv41_dspark;
pub mod dsv41_nvfp4;
pub mod glimmer;
pub mod glimmer_cublaslt;
pub mod glimmer_dflash2;
pub mod glimmer_fa2;
#[cfg(feature = "inkling2")]
pub mod inkling;
pub mod moe;
pub mod qwen3_embed;
pub mod qwen4;
pub mod vision;

pub use dense::*;
pub use device::*;
pub use dflash2::*;
pub use dsv41::*;
pub use dsv41_dspark::*;
pub use dsv41_nvfp4::*;
pub use glimmer::*;
pub use glimmer_cublaslt::*;
pub use glimmer_dflash2::*;
#[cfg(not(feature = "rust-kernels"))]
pub use glimmer_fa2::*;
#[cfg(feature = "inkling2")]
pub use inkling::*;
pub use moe::*;
pub use qwen3_embed::*;
pub use qwen4::*;
pub use vision::*;

// An explicit import takes precedence over the globs above.
#[cfg(feature = "rust-kernels")]
pub use crate::rk::switch::{
    barbatos_glimmer_apply_penalties_bf16,
    barbatos_glimmer_apply_penalties_f32,
    barbatos_glimmer_argmax_f32,
    barbatos_glimmer_bf16_to_f32,
    barbatos_glimmer_df2_clear_cells,
    barbatos_glimmer_df2_commit_indexed,
    barbatos_glimmer_df2_commit_slot,
    barbatos_glimmer_df2_forward,
    barbatos_glimmer_embed_rmsnorm_f32,
    barbatos_glimmer_fa2_prefill_gate_f32,
    barbatos_glimmer_fa2_prefill_slot_gate_f32,
    barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32,
    barbatos_glimmer_fa2_prewarm,
    barbatos_glimmer_fa2_splitk_scratch_bytes,
    barbatos_glimmer_fa2_verify_splitk_gate_f32,
    barbatos_glimmer_gqa_attn_gate_f32,
    barbatos_glimmer_gqa_attn_gate_splitk_f32,
    barbatos_glimmer_logits_softcap_f32,
    barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32,
    barbatos_glimmer_post_ablate_rmsnorm_add_f32,
    barbatos_glimmer_qk_norm_rope_kv_write_f32,
    barbatos_glimmer_rmsnorm_f32,
    barbatos_glimmer_softcap_and_sample_bf16,
    barbatos_glimmer_softcap_and_sample_f32,
    barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_bf16,
    barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_f32,
};

// Pure-kernel cublasLt entries switch at runtime; the context/prewarm/GEMM
// entries stay the C++ declarations above.
#[cfg(feature = "rust-kernels")]
pub use crate::rk::switch::{
    barbatos_glimmer_lt_act_scratch_bytes,
    barbatos_glimmer_lt_convert_weight,
    barbatos_glimmer_lt_post_add_rmsnorm_quant_bf16,
    barbatos_glimmer_lt_quant_f32,
    barbatos_glimmer_lt_rmsnorm_quant_f32,
    barbatos_glimmer_lt_scratch_layout,
    barbatos_glimmer_lt_swiglu_quant_bf16,
    barbatos_glimmer_lt_swiglu_quant_bf16_ex,
    barbatos_glimmer_lt_swiglu_quant_f32,
    barbatos_glimmer_lt_weight_codes_bytes,
    barbatos_glimmer_lt_weight_scales_bytes,
};
