//! Zero-Restart Surgical MoE Expert Delta Overlay Engine for Barbatos (`barbatos-rsi`).
//!
//! Enables live, lock-free mounting, A/B shadow routing, promotion, rollback, and
//! refcounted VRAM reclamation of surgical MoE expert deltas (NVFP4 layers `0..=19`,
//! Q8_0 layers `20..=23`) without repatching the 19 GiB `.basalt` container or restarting
//! the inference server.

pub mod bundle;
pub mod dense_lora;
pub mod quant;
pub mod qwen4;
pub mod registry;

pub use bundle::{
    DeltaBundle, DeltaManifest, ExpertFormat, ExpertPatch, ManifestPatchEntry, BARBATOS_RSI_MAGIC,
    BARBATOS_RSI_VERSION, MAX_BUNDLE_TOTAL_BYTES,
};
pub use dense_lora::{
    apply_dense_lora_delta_cpu, bf16_bits_to_f32, decode_lora_matrix_to_f32,
    encode_f32_to_lora_bytes, f32_to_bf16_bits, is_barbrsi3_file, DenseLoraBundle, DenseLoraDtype,
    DenseLoraEntry, DenseLoraManifest, DenseLoraManifestEntry, DenseLoraTarget, DenseOverlayHandle,
    DenseOverlayInfo, DenseOverlayRegistry, DenseOverlayTargetSlot, UploadedDenseLoraPair,
    BARBATOS_RSI3_MAGIC, BARBATOS_RSI3_VERSION, BASE_DENSE_OVERLAY_ID, GLIMMER_ARCH,
    MAX_ACTIVE_DENSE_OVERLAYS, MAX_DENSE_LORA_RANK,
};
pub use quant::{
    dequantize_nvfp4_matrix, dequantize_q8_0, f16_bits_to_f32, f32_to_f16_bits, f32_to_ue4m3,
    pack_f32_expert_for_layer, pack_nvfp4_expert_blob, pack_q8_0_expert_blob, quantize_e2m1,
    quantize_nvfp4_matrix, quantize_q8_0, try_quantize_nvfp4_matrix, try_quantize_q8_0,
    ue4m3_to_f32, unpack_nvfp4_expert_blob, unpack_q8_0_expert_blob, validate_nvfp4_scales,
    validate_q8_0_scales, E2M1_LUT, EXPERTS_PER_LAYER, EXPERT_MATRIX_ELEMS, EXPERT_TOTAL_ELEMS,
    F32_EXPERT_BLOB_BYTES, NUM_LAYERS, NVFP4_BLOCK_BYTES, NVFP4_EXPERT_BLOB_BYTES, NVFP4_LAYER_END,
    NVFP4_MATRIX_BYTES, NVFP4_TAIL_BYTES, N_EMBD, N_FF_EXP, Q8_0_BLOCK_BYTES,
    Q8_0_EXPERT_BLOB_BYTES, Q8_0_MATRIX_BYTES, QK8_0, QK_NVFP4, QK_NVFP4_SUB, UE4M3_LUT,
};
pub use qwen4::{
    is_barbrsi2_file, pack_f32_expert_for_geometry, unpack_expert_for_geometry,
    validate_blob_for_geometry, DynamicDeltaBundle, DynamicOverlayHandle, DynamicOverlayRegistry,
    RsiGeometry, BARBATOS_RSI2_MAGIC, BARBATOS_RSI2_VERSION,
};
pub use registry::{
    verify_model_pack_compatibility, ExpertAllocation, ExpertOverlayRegistry, OverlayHandle,
    OverlayId, OverlayInfo, OverlayTable, UploadedExpert, BASE_OVERLAY_ID, EXPERT_PTR_TABLE_BYTES,
    MAX_ACTIVE_OVERLAYS,
};
