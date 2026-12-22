//! Muse Glimmer 1.5 30B native Blackwell SM 12.0 cublasLt NVFP4 W4A4 engine FFI
//! (`barbatos_glimmer_lt_*`).
//!
//! Mirrors `cuda/include/barbatos_glimmer_cublaslt.h` one-for-one; implemented in
//! `cuda/src/glimmer_cublaslt.cu`. Links `cublasLt` (the crate `build.rs` must also link
//! `-lcublasLt` alongside `-lcudart`).
//!
//! ## Return codes
//! `0` = ok, `-1` = invalid argument (nothing launched), `-2` = GEMM bucket used inside CUDA
//! Graph capture without a prior `prewarm` outside capture, `-3` = cublasLt error,
//! `-4` = CUDA error.
//!
//! ## CUDA Graph capture safety
//! * Every `(rows, out_dim, in_dim, out_bf16)` bucket must be `prewarm`ed BEFORE
//!   `cudaStreamBeginCapture`. Inside capture the engine performs zero heap allocations, zero
//!   cublasLt heuristic queries and zero host synchronizations.
//! * The per-matrix global scale is passed to cublasLt through a DEVICE pointer
//!   (`CUBLASLT_POINTER_MODE_DEVICE`): `gemm_prequant_*` launches a 1-thread kernel writing
//!   `d_alpha_tmp[0] = x_gscale_dev[0] * w_gscale`; `d_alpha_tmp == NULL` falls back to a
//!   context-internal device alpha slot (single-stream only).
//!
//! ## NVFP4 formats
//! * Weight conversion (load time): Barbatos 36-byte split-half blocks
//!   `[out_dim][in_dim/64][36]` -> linear E2M1 codes `[out_dim, in_dim/2]` + 128x4 swizzled
//!   UE4M3 block scales `[round_up(out_dim,128) * round_up(in_dim/16,4)]`.
//! * Activation quantization: `quant_f32` / `swiglu_quant_f32` / `swiglu_quant_bf16` write
//!   linear E2M1 codes, 128x4 swizzled UE4M3 scales (rows padded to 128 with zero) and a
//!   2-float device pair `[0] = a_gscale = tensor_amax / (6*448)`, `[1] = internal amax temp`.
//!   `dst_a_gscale_dev` / `dst_gscale_dev` MUST point to at least 2 device floats; pass
//!   `ctx` scratch + `scratch_layout(...).gscale_off` for the canonical layout.
//! * `barbatos_glimmer_lt_weight_codes_bytes` etc. require `in_dim % 64 == 0` (all Glimmer
//!   dense shapes: 6656, 19968, 4096, 8704, 39936, 202048, 33280).

use std::ffi::c_void;

// ---- Return codes ----
pub const BARBATOS_GLIMMER_LT_OK: i32 = 0;
pub const BARBATOS_GLIMMER_LT_ERR_ARG: i32 = -1;
pub const BARBATOS_GLIMMER_LT_ERR_NOT_PREWARMED: i32 = -2;
pub const BARBATOS_GLIMMER_LT_ERR_CUBLAS: i32 = -3;
pub const BARBATOS_GLIMMER_LT_ERR_CUDA: i32 = -4;

pub const BARBATOS_GLIMMER_LT_MAX_DIM: i32 = 262144;
pub const BARBATOS_GLIMMER_LT_DEFAULT_WORKSPACE_BYTES: usize = 64 << 20;

/// Opaque cublasLt NVFP4 engine context (handle + workspace + cached plans).
#[repr(C)]
pub struct BarbatosGlimmerLtCtx {
    _private: [u8; 0],
}

extern "C" {
    // ---- 1. Context ----
    /// Creates the context: cublasLt handle, device workspace (`workspace_bytes`, 0 = 64 MiB),
    /// device zero scalar (beta), internal alpha slot, and one eager warm-up GEMM.
    /// Returns NULL on failure.
    pub fn barbatos_glimmer_lt_create(workspace_bytes: usize) -> *mut BarbatosGlimmerLtCtx;

    /// Destroys the context (cached plans + per-plan temporary buffers, workspace, handle).
    pub fn barbatos_glimmer_lt_destroy(ctx: *mut BarbatosGlimmerLtCtx);

    /// Builds and caches descriptors / layouts / heuristic algorithm for
    /// `(rows, out_dim, in_dim, out_bf16)`. MUST be called for every bucket executed inside a
    /// CUDA Graph BEFORE capture. `out_bf16`: 0 = out_f32, 1 = out_bf16. Idempotent.
    pub fn barbatos_glimmer_lt_prewarm(
        ctx: *mut BarbatosGlimmerLtCtx,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        out_bf16: i32,
    ) -> i32;

    /// Prewarms a BF16xBF16->F32 cublasLt Tensor Core GEMM bucket (must be called
    /// before CUDA Graph capture). Idempotent.
    pub fn barbatos_glimmer_lt_bf16_prewarm(
        ctx: *mut BarbatosGlimmerLtCtx,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;

    /// BF16 weights times F32 activations, `out[rows, out_dim]`. `x_bf16_scratch` holds `rows * in_dim`.
    ///
    /// # Safety
    /// Device pointers must match those shapes and `ctx` must come from `barbatos_glimmer_lt_create`.
    pub fn barbatos_glimmer_lt_bf16_gemm_f32(
        ctx: *mut BarbatosGlimmerLtCtx,
        w_bf16: *const u16,
        x_f32: *const f32,
        x_bf16_scratch: *mut u16,
        out_f32: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 2. Weight conversion (load time) ----
    /// Linear E2M1 code bytes: `out_dim * (in_dim / 2)`.
    pub fn barbatos_glimmer_lt_weight_codes_bytes(out_dim: i32, in_dim: i32) -> usize;

    /// 128x4 swizzled UE4M3 scale bytes: `round_up(out_dim,128) * round_up(in_dim/16,4)`.
    pub fn barbatos_glimmer_lt_weight_scales_bytes(out_dim: i32, in_dim: i32) -> usize;

    /// Converts Barbatos 36-byte split-half blocks `[out_dim][in_dim/64][36]` into linear E2M1
    /// codes `[out_dim, in_dim/2]` and 128x4 swizzled UE4M3 scales (padding zeroed). Async on
    /// `stream`. Requires `in_dim % 64 == 0`, `out_dim > 0`.
    pub fn barbatos_glimmer_lt_convert_weight(
        w_36b_nvfp4: *const c_void,
        dst_codes: *mut u8,
        dst_swizzled_scales: *mut u8,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 3. Activation quantization (CUDA-Graph safe, zero host sync) ----
    /// Canonical activation scratch size for `max_rows` rows and `max_k` columns (use the
    /// largest in_dim / out_dim sharing the scratch). Regions (each 256B aligned): act codes,
    /// act scales, gscale pair (2 floats), alpha (1 float), BF16 output temp.
    pub fn barbatos_glimmer_lt_act_scratch_bytes(max_rows: i32, max_k: i32) -> usize;

    /// Byte offsets of the canonical scratch regions; any out pointer may be NULL:
    /// `codes_off`, `scales_off`, `gscale_off` (2 floats), `alpha_off` (1 float), `bf16_off`.
    pub fn barbatos_glimmer_lt_scratch_layout(
        max_rows: i32,
        max_k: i32,
        codes_off: *mut usize,
        scales_off: *mut usize,
        gscale_off: *mut usize,
        alpha_off: *mut usize,
        bf16_off: *mut usize,
    );

    /// Quantizes `x_f32 [rows, k]` (`k % 64 == 0`) to linear E2M1 codes `[rows, k/2]` and
    /// 128x4 swizzled UE4M3 scales (`dst_a_gscale_dev` = 2 device floats; on return `[0]` =
    /// `amax / (6*448)`; padding rows zeroed). Zero host sync; graph capturable.
    pub fn barbatos_glimmer_lt_quant_f32(
        x_f32: *const f32,
        dst_codes: *mut u8,
        dst_swizzled_scales: *mut u8,
        dst_a_gscale_dev: *mut f32,
        rows: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused SwiGLU + NVFP4 quantize from fused GateUp F32 output `[rows, 2*n_ff]`
    /// (columns `[0..n_ff)` = gate, `[n_ff..2*n_ff)` = up): computes `silu(gate) * up` in
    /// registers and writes codes `[rows, n_ff/2]`, 128x4 swizzled scales, gscale pair.
    /// `n_ff % 64 == 0`. Zero host sync; graph capturable.
    pub fn barbatos_glimmer_lt_swiglu_quant_f32(
        gate_up_f32: *const f32,
        dst_codes: *mut u8,
        dst_swizzled_scales: *mut u8,
        dst_gscale_dev: *mut f32,
        rows: i32,
        n_ff: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Same as `swiglu_quant_f32` but reads BF16 GateUp output `[rows, 2*n_ff]` (pairs with
    /// `gemm_prequant_bf16`).
    pub fn barbatos_glimmer_lt_swiglu_quant_bf16(
        gate_up_bf16: *const c_void,
        dst_codes: *mut u8,
        dst_swizzled_scales: *mut u8,
        dst_gscale_dev: *mut f32,
        rows: i32,
        n_ff: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused RMSNorm + NVFP4 quantize from raw F32 hidden states `x_f32 [rows, k]`:
    /// `y = (x * rsqrt(mean(x^2) + eps)) * norm_w_f32` (effective weight; caller pre-shifts).
    /// `static_a_gscale > 0.0` (Meta `input_scale` = `calibrated_amax / 2688.0`): ONE kernel
    /// launch, single global read of `x` (SMEM-resident for `k <= 12288`), no `x_norm`
    /// traffic, no amax pass, no memset; writes `dst_a_gscale_dev[0] = static_a_gscale`.
    /// `static_a_gscale <= 0.0`: dynamic tensor amax; `x_norm_scratch_opt` is REQUIRED
    /// (`rows * k` floats); Launch 0 resets, Launch 1 writes RMSNorm + atomicMax, Launch 2
    /// quantizes (inline padding, no memset); writes `[0] = amax / 2688.0`.
    /// `dst_a_gscale_dev` MUST point to at least 2 device floats. `k % 64 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_lt_rmsnorm_quant_f32(
        x_f32: *const f32,
        norm_w_f32: *const f32,
        eps: f32,
        static_a_gscale: f32,
        x_norm_scratch_opt: *mut f32,
        dst_codes: *mut u8,
        dst_swizzled_scales: *mut u8,
        dst_a_gscale_dev: *mut f32,
        rows: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Fused BF16 sublayer post-processing + next-sublayer RMSNorm + NVFP4 quantize in one
    /// shared-memory pass: BF16 `[rows, k]` -> rank-0/1/2 ablation -> post-RMSNorm + in-place
    /// FP32 residual add -> next RMSNorm -> quantize (no global x re-read).
    /// `static_next_gscale > 0.0`: ONE launch total (single read of sublayer, inline padded-row
    /// scale zeroing, no memset), writes `dst_a_gscale_dev[0] = static_next_gscale`
    /// (`[1] = 0`). `static_next_gscale <= 0.0`: dynamic tensor amax; `x_norm_scratch_opt` is
    /// REQUIRED (`rows * k` floats); writes `[0] = amax / 2688.0`. `dst_a_gscale_dev` MUST point
    /// to >= 2 device floats. `k % 64 == 0`, `k <= 12288`. Zero host sync; graph capturable.
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_lt_post_add_rmsnorm_quant_bf16(
        sublayer_bf16: *const c_void,
        post_norm_w_f32: *const f32,
        ablate_v_f32: *const f32,
        ablate_s_f32: *const f32,
        ablate_rank: i32,
        post_eps: f32,
        residual_inout_f32: *mut f32,
        next_norm_w_f32: *const f32,
        next_eps: f32,
        static_next_gscale: f32,
        x_norm_scratch_opt: *mut f32,
        dst_codes: *mut u8,
        dst_swizzled_scales: *mut u8,
        dst_a_gscale_dev: *mut f32,
        rows: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    /// SwiGLU + NVFP4 quantize from BF16 GateUp `[rows, 2*n_ff]` with calibrated static MLP
    /// input scale (`meta.mlp_input_scales[tensor]`, i.e. Meta `input_scale` =
    /// `calibrated_amax / 2688.0`). `static_a_gscale > 0.0`: ONE launch, reads gate_up once,
    /// block scale clamped to `[2^-9, 448.0]`, E2M1 clamped to `[-6, 6]`, padded-row scales
    /// zeroed inline, writes `dst_gscale_dev[0] = static_a_gscale` (`[1] = 0`).
    /// `static_a_gscale <= 0.0`: delegates to `swiglu_quant_bf16` (dynamic, memset-free).
    /// `dst_gscale_dev` MUST point to at least 2 device floats. `n_ff % 64 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_lt_swiglu_quant_bf16_ex(
        gate_up_bf16: *const c_void,
        static_a_gscale: f32,
        dst_codes: *mut u8,
        dst_swizzled_scales: *mut u8,
        dst_gscale_dev: *mut f32,
        rows: i32,
        n_ff: i32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 4. GEMM entry points (CUDA-Graph safe) ----
    /// Row-major GEMM: `out[row, n] = (a_gscale * w_gscale) * sum_k dq(x[row,k]) * dq(w[n,k])`
    /// with pre-quantized NVFP4 operands (linear codes + 128x4 swizzled scales):
    /// `w_codes [out_dim, in_dim/2]`, `w_scales [round_up(out_dim,128)*round_up(in_dim/16,4)]`,
    /// `x_codes [rows, in_dim/2]`, `x_scales [round_up(rows,128)*round_up(in_dim/16,4)]`.
    /// `x_gscale_dev`: device float pair from a quantizer (`[0]` = a_gscale).
    /// `d_alpha_tmp`: device float[1] where `x_gscale_dev[0] * w_gscale` is written on GPU;
    /// NULL uses the context-internal alpha slot (single stream only).
    /// Bucket must be prewarmed before capture; outside capture a missing plan is built lazily.
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_lt_gemm_prequant_f32(
        ctx: *mut BarbatosGlimmerLtCtx,
        w_codes: *const u8,
        w_scales: *const u8,
        w_gscale: f32,
        x_codes: *const u8,
        x_scales: *const u8,
        x_gscale_dev: *const f32,
        out_f32: *mut f32,
        d_alpha_tmp: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    /// BF16 output variant of `gemm_prequant_f32` (halves output write traffic for fused
    /// GateUp -> `swiglu_quant_bf16`).
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_lt_gemm_prequant_bf16(
        ctx: *mut BarbatosGlimmerLtCtx,
        w_codes: *const u8,
        w_scales: *const u8,
        w_gscale: f32,
        x_codes: *const u8,
        x_scales: *const u8,
        x_gscale_dev: *const f32,
        out_bf16: *mut c_void,
        d_alpha_tmp: *mut f32,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Convenience: `quant_f32(x_f32, ...)` then `gemm_prequant_f32`. `scratch` MUST be laid
    /// out for exactly `(rows, in_dim)` (`act_scratch_bytes(rows, in_dim)` bytes at least).
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_lt_gemm_f32(
        ctx: *mut BarbatosGlimmerLtCtx,
        w_codes: *const u8,
        w_scales: *const u8,
        w_gscale: f32,
        x_f32: *const f32,
        out_f32: *mut f32,
        scratch: *mut c_void,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Convenience: `quant_f32(x_f32, ...)` then `gemm_prequant_bf16`. `scratch` laid out for
    /// exactly `(rows, in_dim)`.
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_lt_gemm_bf16(
        ctx: *mut BarbatosGlimmerLtCtx,
        w_codes: *const u8,
        w_scales: *const u8,
        w_gscale: f32,
        x_f32: *const f32,
        out_bf16: *mut c_void,
        scratch: *mut c_void,
        rows: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32;
}
