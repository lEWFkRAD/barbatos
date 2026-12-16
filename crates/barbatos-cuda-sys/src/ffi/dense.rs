//! Dense GEMV/GEMM (Q8_0, BF16, F32), embeddings, RMSNorm, SwiGLU, Top-K, and Plato's Key FFI.

use std::ffi::c_void;

extern "C" {
    pub fn barbatos_rmsnorm_f32(
        x: *const f32,
        w: *const f32,
        out: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_quantize_q8_1_f32(
        x_f32: *const f32,
        x_q8_1: *mut c_void,
        rows: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_q8_0_soa_gemm_preq_f32(
        w_q8_soa: *const c_void,
        x_q8_1: *const c_void,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_q8_0_soa_swiglu_preq_f32(
        w_gate_soa: *const c_void,
        w_up_soa: *const c_void,
        x_q8_1: *const c_void,
        out_f32: *mut f32,
        rows: i32,
        n_ff: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_q8_0_soa_gemm_q6_preq_f32(
        w0: *const c_void,
        out0: *mut f32,
        d0: i32,
        w1: *const c_void,
        out1: *mut f32,
        d1: i32,
        w2: *const c_void,
        out2: *mut f32,
        d2: i32,
        w3: *const c_void,
        out3: *mut f32,
        d3: i32,
        w4: *const c_void,
        out4: *mut f32,
        d4: i32,
        w5: *const c_void,
        out5: *mut f32,
        d5: i32,
        x_q8_1: *const c_void,
        rows: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(target_os = "linux")]
    pub fn barbatos_qwen4_gemm_preq_verify32_f32(
        w_q8_soa: *const c_void,
        x_q8_1: *const c_void,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(target_os = "linux")]
    pub fn barbatos_qwen4_gemm_q6_verify32_f32(
        w0: *const c_void,
        out0: *mut f32,
        d0: i32,
        w1: *const c_void,
        out1: *mut f32,
        d1: i32,
        w2: *const c_void,
        out2: *mut f32,
        d2: i32,
        w3: *const c_void,
        out3: *mut f32,
        d3: i32,
        w4: *const c_void,
        out4: *mut f32,
        d4: i32,
        w5: *const c_void,
        out5: *mut f32,
        d5: i32,
        x_q8_1: *const c_void,
        rows: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_bf16_gemm_f32(
        w_bf16: *const u16,
        x_f32: *const f32,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(target_os = "linux")]
    pub fn barbatos_bf16_gemm_32_f32(
        w_bf16: *const u16,
        x_f32: *const f32,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    #[cfg(target_os = "linux")]
    pub fn barbatos_q8_0_soa_gemm_preq_outproj32_f32(
        w_q8_soa: *const c_void,
        x_q8_1: *const c_void,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_f32_gemm_f32(
        w_f32: *const f32,
        x_f32: *const f32,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    // Qwen4-35B-A3B & Dual-Motor kernels
    pub fn barbatos_embed_bf16_f32(
        embed_bf16: *const u16,
        token_ids: *const i32,
        out_f32: *mut f32,
        rows: i32,
        n_embd: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_shared_expert_gate_add_f32(
        out_inout: *mut f32,
        shexp_out: *const f32,
        gate_scalar: *const f32,
        rows: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_topk_logits_f32(
        logits: *const f32,
        out_ids: *mut i32,
        out_probs: *mut f32,
        out_entropy: *mut f32,
        out_margin: *mut f32,
        rows: i32,
        vocab: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_platos_key_inject_f32(
        h_inout: *mut f32,
        peer_proj: *const f32,
        gate_logit: *const f32,
        rows: i32,
        dim: i32,
        g_max: f32,
        bias_g: f32,
        lambda_div: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_q8_0_soa_shexp_fused_1row_f32(
        w_gate_soa: *const c_void,
        w_up_soa: *const c_void,
        w_down_soa: *const c_void,
        w_gate_inp_bf16: *const u16,
        x_f32: *const f32,
        shexp_h_buf: *mut f32,
        shexp_sig_buf: *mut f32,
        branch_out_inout: *mut f32,
        out_dim: i32,
        n_ff: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn barbatos_q8_0_soa_shexp_fused_multi_f32(
        w_gate_soa: *const c_void,
        w_up_soa: *const c_void,
        w_down_soa: *const c_void,
        w_gate_inp_bf16: *const u16,
        x_q8_1: *const c_void,
        x_f32: *const f32,
        shexp_h_q8_buf: *mut c_void,
        shexp_sig_buf: *mut f32,
        branch_out_inout: *mut f32,
        rows: i32,
        out_dim: i32,
        n_ff: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    /// CUDA batch64 Q8_0 preq GEMM, 25..=64 rows (odd & even).
    #[cfg(target_os = "linux")]
    pub fn barbatos_qwen4_gemm_preq_batch64_f32(
        w_q8_soa: *const c_void,
        x_q8_1: *const c_void,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    /// Alias for `barbatos_qwen4_gemm_preq_batch64_f32`.
    #[cfg(target_os = "linux")]
    pub fn barbatos_q8_0_soa_gemm_preq_batch64_f32(
        w_q8_soa: *const c_void,
        x_q8_1: *const c_void,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    /// CUDA batch64 six-way Q6 preq GEMM, 25..=64 rows (odd & even).
    #[cfg(target_os = "linux")]
    pub fn barbatos_qwen4_gemm_q6_batch64_f32(
        w0: *const c_void,
        out0: *mut f32,
        d0: i32,
        w1: *const c_void,
        out1: *mut f32,
        d1: i32,
        w2: *const c_void,
        out2: *mut f32,
        d2: i32,
        w3: *const c_void,
        out3: *mut f32,
        d3: i32,
        w4: *const c_void,
        out4: *mut f32,
        d4: i32,
        w5: *const c_void,
        out5: *mut f32,
        d5: i32,
        x_q8_1: *const c_void,
        rows: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    /// CUDA 64-row BF16 GEMM, 25..=64 rows (odd & even), rows8 MMA split-K.
    #[cfg(target_os = "linux")]
    pub fn barbatos_bf16_gemm_64_f32(
        w_bf16: *const u16,
        x_f32: *const f32,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
    /// Native Blackwell NVFP4 dense GEMM (36-byte blocks, FP32 activations).
    #[cfg(target_os = "linux")]
    pub fn barbatos_qwen4_nvfp4_dense_gemm_f32(
        w_nvfp4: *const c_void,
        w_gscale: f32,
        x_f32: *const f32,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        scratch: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    /// Native Blackwell NVFP4 dense GEMM consuming pre-quantized 48-byte Barbatos SmemQ8_1 activations.
    #[cfg(target_os = "linux")]
    pub fn barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32(
        w_nvfp4: *const c_void,
        w_gscale: f32,
        x_q8_1: *const c_void,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        scratch: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    /// Safe scratch upper bound for `barbatos_qwen4_nvfp4_dense_gemm_f32`.
    #[cfg(target_os = "linux")]
    pub fn barbatos_qwen4_nvfp4_dense_scratch_bytes(rows: i32, in_dim: i32) -> usize;
    /// Safe scratch upper bound for `barbatos_qwen4_nvfp4_shexp_fused_f32`.
    #[cfg(target_os = "linux")]
    pub fn barbatos_qwen4_nvfp4_shexp_scratch_bytes(rows: i32, in_dim: i32, n_ff: i32) -> usize;
    /// Fused NVFP4 shared expert: gate + up + SwiGLU + scalar_gate + down + residual add.
    #[cfg(target_os = "linux")]
    pub fn barbatos_qwen4_nvfp4_shexp_fused_f32(
        w_gate_nvfp4: *const c_void,
        gs_gate: f32,
        w_up_nvfp4: *const c_void,
        gs_up: f32,
        w_down_nvfp4: *const c_void,
        gs_down: f32,
        w_gate_inp_bf16: *const u16,
        x_f32: *const f32,
        branch_out_inout: *mut f32,
        rows: i32,
        out_dim: i32,
        n_ff: i32,
        in_dim: i32,
        scratch: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    /// Elementwise FP32 SwiGLU: `out = silu(gate) * up`.
    #[cfg(target_os = "linux")]
    pub fn barbatos_qwen4_nvfp4_dense_swiglu_f32(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;
}
