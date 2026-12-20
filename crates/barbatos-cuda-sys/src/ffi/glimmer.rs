//! Muse Glimmer 1.5 30B dense-decoder ops FFI (`barbatos_glimmer_*`).
//!
//! Mirrors `cuda/include/barbatos_glimmer_ops.h` (CONTRACT.md Section 2) one-for-one.
//! Implemented in `cuda/src/glimmer_ops.cu` as strict IEEE FP32 (no fast-math).
//!
//! All GPU entry points return `i32`: `0` = ok, `-1` = invalid argument (nothing launched),
//! `> 0` = `cudaError_t` from the launch / underlying call.
//!
//! The `barbatos_glimmer_host_*` helpers are plain CPU reference implementations of the same
//! math (same argument validation and the same NVFP4 quantization / decoding arithmetic) for
//! GPU-free parity tests.

use std::ffi::c_void;

// ---- Model geometry (Muse Glimmer 1.5 30B) ----
pub const BARBATOS_GLIMMER_N_LAYERS: i32 = 52;
pub const BARBATOS_GLIMMER_N_EMBD: i32 = 6656;
pub const BARBATOS_GLIMMER_N_FF: i32 = 19968;
pub const BARBATOS_GLIMMER_N_VOCAB: i32 = 202048;
pub const BARBATOS_GLIMMER_N_HEAD: i32 = 32;
pub const BARBATOS_GLIMMER_N_HEAD_KV: i32 = 2;
pub const BARBATOS_GLIMMER_HEAD_DIM: i32 = 128;
pub const BARBATOS_GLIMMER_SLIDING_WINDOW: i32 = 2048;
pub const BARBATOS_GLIMMER_RMS_NORM_EPS: f32 = 1e-5;
pub const BARBATOS_GLIMMER_POST_NORM_EPS: f32 = 1e-8;
pub const BARBATOS_GLIMMER_QK_SCALE_FACTOR: f32 = 3.87;
pub const BARBATOS_GLIMMER_OUTPUT_MULTIPLIER: f32 = 0.19611613513818404;
pub const BARBATOS_GLIMMER_FINAL_LOGIT_SOFTCAP: f32 = 20.0;

// ---- NVFP4 block geometry ----
/// Values per 36-byte weight/embedding NVFP4 block.
pub const BARBATOS_GLIMMER_NVFP4_BLOCK_ELEMS: i32 = 64;
/// Bytes per 64-value NVFP4 block.
pub const BARBATOS_GLIMMER_NVFP4_BLOCK_BYTES: i32 = 36;
/// Values per UE4M3-scaled NVFP4 KV subblock.
pub const BARBATOS_GLIMMER_KV_NVFP4_SUBBLOCK_ELEMS: i32 = 16;
/// Subblocks per 128-dim KV head.
pub const BARBATOS_GLIMMER_KV_NVFP4_SUBBLOCKS: i32 = 8;
/// Bytes per 128-dim QAD unit-scale NVFP4 KV head (8 scale bytes + 64 code bytes).
pub const BARBATOS_GLIMMER_KV_NVFP4_HEAD_BYTES: i32 = 72;
/// Floats per FlashDecoding Split-K GQA partial: o[128], m, l, padded to 136.
pub const BARBATOS_GLIMMER_GQA_SPLIT_PARTIAL_FLOATS: i32 = 136;

// ---- Error codes ----
pub const BARBATOS_GLIMMER_OK: i32 = 0;
pub const BARBATOS_GLIMMER_ERR_ARG: i32 = -1;

extern "C" {
    // ---- 1. Embedding gather + weightless RMSNorm ----
    /// `embd_nvfp4`: `[n_vocab][n_embd/64][36]` NVFP4; `out_f32[row]` = weightless RMSNorm
    /// (`eps = 1e-5`) of the gathered, `embd_gscale`-scaled embedding row.
    pub fn barbatos_glimmer_embed_rmsnorm_f32(
        embd_nvfp4: *const c_void,
        embd_gscale: f32,
        token_ids: *const i32,
        out_f32: *mut f32,
        rows: i32,
        n_embd: i32,
        n_vocab: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 2. Weight-applied RMSNorm ----
    /// `out = x * rsqrt(mean(x^2) + eps) * weight_f32` (pre-shifted `1+w` or final `w`).
    /// float4-vectorized, PDL-enabled; requires `dim % 4 == 0` and 16-byte aligned pointers.
    pub fn barbatos_glimmer_rmsnorm_f32(
        x: *const f32,
        weight_f32: *const f32,
        out: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 3. Fused ablate + post-RMSNorm + residual add ----
    /// Single-launch per row: `sublayer_out` is cached once in shared memory, rank-0/1/2
    /// ablation `y -= s[r] * (v[r] . y) * v[r]` is applied in shared memory, then
    /// `residual_inout[j] += y[j] * rsqrt(mean(y^2) + post_eps) * post_norm_w[j]`.
    /// `ablate_rank` must be 0, 1 or 2 (anything else returns `-1`).
    pub fn barbatos_glimmer_post_ablate_rmsnorm_add_f32(
        sublayer_out: *const f32,
        post_norm_w: *const f32,
        ablate_v: *const f32,
        ablate_s: *const f32,
        ablate_rank: i32,
        residual_inout: *mut f32,
        rows: i32,
        dim: i32,
        post_eps: f32,
        stream: *mut c_void,
    ) -> i32;

    /// Same fused ablation + post-RMSNorm + residual add, reading `sublayer_out` as BF16
    /// (e.g. directly from a cublasLt BF16 O_proj / Down output). Requires 8-byte aligned
    /// `sublayer_out_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32(
        sublayer_out_bf16: *const u16,
        post_norm_w: *const f32,
        ablate_v: *const f32,
        ablate_s: *const f32,
        ablate_rank: i32,
        residual_inout: *mut f32,
        rows: i32,
        dim: i32,
        post_eps: f32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 2b. BF16 -> FP32 conversion helper ----
    /// `out_f32[i] = bf16_to_f32(in_bf16[i])` for `n` elements (128-bit vectorized).
    /// Requires 16-byte aligned pointers.
    pub fn barbatos_glimmer_bf16_to_f32(
        in_bf16: *const u16,
        out_f32: *mut f32,
        n: i64,
        stream: *mut c_void,
    ) -> i32;

    // ---- 4. QK RMSNorm + RoPE + KV cache write ----
    /// Per-head weightless RMSNorm on Q (`* qk_scale_factor`) and K (`* 1.0`), then NEOX
    /// half-split RoPE when `rope_theta > 0` (NoPE when `<= 0`), then K and V are written to
    /// `slot_k_ptrs[slot]` / `slot_v_ptrs[slot]` at `idx = is_swa ? pos % kv_cap : pos`:
    /// BF16 `[kv_cap][n_head_kv][head_dim]` when `kv_nvfp4 == 0`, otherwise QAD unit-scale
    /// NVFP4 `[kv_cap][n_head_kv][72]` (`global_scale = 1`, 8 UE4M3 scale bytes + 64 E2M1 code
    /// bytes per 128-dim head; requires `head_dim == 128`).
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_qk_norm_rope_kv_write_f32(
        q_inout: *mut f32,
        k_inout: *mut f32,
        v_in: *const f32,
        slot_ids: *const i32,
        positions: *const i32,
        slot_k_ptrs: *const u64,
        slot_v_ptrs: *const u64,
        rows: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        rms_eps: f32,
        qk_scale_factor: f32,
        rope_theta: f32,
        is_swa: i32,
        kv_cap: i32,
        kv_nvfp4: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Single-launch split of a fused row-major `[rows, 8704]` QKVG buffer
    /// (`[q:4096][k:256][v:256][gate:4096]`) with QK-norm, optional NEOX RoPE,
    /// KV cache write, and contiguous FP32 `q_out` / `gate_out` output.
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_f32(
        qkvg_f32: *const f32,
        q_out: *mut f32,
        gate_out: *mut f32,
        slot_ids: *const i32,
        positions: *const i32,
        slot_k_ptrs: *const u64,
        slot_v_ptrs: *const u64,
        rows: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        rms_eps: f32,
        qk_scale_factor: f32,
        rope_theta: f32,
        is_swa: i32,
        kv_cap: i32,
        kv_nvfp4: i32,
        stream: *mut c_void,
    ) -> i32;

    /// Same fused split/QK-norm/RoPE/KV-write kernel, reading the fused QKVG
    /// buffer as BF16 (widened to FP32 internally); outputs are FP32.
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_bf16(
        qkvg_bf16: *const u16,
        q_out: *mut f32,
        gate_out: *mut f32,
        slot_ids: *const i32,
        positions: *const i32,
        slot_k_ptrs: *const u64,
        slot_v_ptrs: *const u64,
        rows: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        rms_eps: f32,
        qk_scale_factor: f32,
        rope_theta: f32,
        is_swa: i32,
        kv_cap: i32,
        kv_nvfp4: i32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 5. Causal GQA attention with fused sigmoid output gate ----
    /// Exact causal GQA (`n_head = 32`, `n_head_kv = 2`, `head_dim = 128`) with online FP32
    /// FlashAttention softmax and fused `sigmoid(gate) * attn_out` output scaling.
    /// SWA: window `[max(0, pos - sliding_window + 1), pos]` reading ring index `t % kv_cap`.
    /// Global: `[0, pos]` reading linear index `t`.
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_gqa_attn_gate_f32(
        q: *const f32,
        gate: *const f32,
        slot_ids: *const i32,
        positions: *const i32,
        slot_k_ptrs: *const u64,
        slot_v_ptrs: *const u64,
        out: *mut f32,
        rows: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        attn_scale: f32,
        is_swa: i32,
        sliding_window: i32,
        kv_cap: i32,
        kv_nvfp4: i32,
        stream: *mut c_void,
    ) -> i32;

    /// FlashDecoding Split-K multi-SM GQA attention. Same math/arguments as
    /// [`barbatos_glimmer_gqa_attn_gate_f32`] plus `split_scratch` (sized with
    /// [`barbatos_glimmer_gqa_splitk_scratch_bytes`]) and `max_splits`. Split count is a
    /// pure function of `(rows, n_head_kv, max_splits)`, so it is CUDA-Graph capture safe.
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_gqa_attn_gate_splitk_f32(
        q: *const f32,
        gate: *const f32,
        slot_ids: *const i32,
        positions: *const i32,
        slot_k_ptrs: *const u64,
        slot_v_ptrs: *const u64,
        out: *mut f32,
        rows: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        attn_scale: f32,
        is_swa: i32,
        sliding_window: i32,
        kv_cap: i32,
        kv_nvfp4: i32,
        split_scratch: *mut c_void,
        max_splits: i32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 6. In-place logit softcap ----
    /// `v = softcap * tanhf((v * output_multiplier) / softcap)` or `v *= output_multiplier`
    /// when `softcap <= 0`.
    pub fn barbatos_glimmer_logits_softcap_f32(
        logits_inout: *mut f32,
        rows: i32,
        n_vocab: i32,
        output_multiplier: f32,
        softcap: f32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 6b. Fused logit softcap + sample (read-only logits; BF16 or F32 input) ----
    /// Fused final-logit softcap + greedy argmax / temperature+min_p+top_k+top_p sampling.
    /// `sample_params_dev` is NULL (greedy) or a 16-byte-aligned array of 32-byte structs
    /// binary-compatible with `BarbatosTopKpParams`:
    /// `{ f32 inv_temp; f32 min_p; f32 top_p; i32 top_k; u64 seed; u32 per_row; u32 pad; }`.
    /// Greedy when params is NULL, `inv_temp <= 0`, or `top_k == 1`. Softcap is applied in
    /// registers with strict `tanhf` (input logits are read-only, never modified in global
    /// memory), matching `logits_softcap_f32` exactly. `_bf16` reads BF16 logits and cuts
    /// LM-head read traffic in half. Graph-capturable, zero host sync.
    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_softcap_and_sample_f32(
        logits: *const f32,
        out_ids: *mut i32,
        rows: i32,
        n_vocab: i32,
        output_multiplier: f32,
        softcap: f32,
        sample_params_dev: *const c_void,
        stream: *mut c_void,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_softcap_and_sample_bf16(
        logits_bf16: *const c_void,
        out_ids: *mut i32,
        rows: i32,
        n_vocab: i32,
        output_multiplier: f32,
        softcap: f32,
        sample_params_dev: *const c_void,
        stream: *mut c_void,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_apply_penalties_bf16(
        logits_bf16: *mut c_void,
        counts: *const i32,
        token_ids: *const i32,
        penalties: *const f32,
        rows: i32,
        n_vocab: i32,
        max_per_row: i32,
        output_multiplier: f32,
        softcap: f32,
        stream: *mut c_void,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_apply_penalties_f32(
        logits_f32: *mut f32,
        counts: *const i32,
        token_ids: *const i32,
        penalties: *const f32,
        rows: i32,
        n_vocab: i32,
        max_per_row: i32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 7. Greedy argmax ----
    /// `out_ids[row] = argmax_j logits[row, j]` (ties -> smallest index).
    pub fn barbatos_glimmer_argmax_f32(
        logits: *const f32,
        out_ids: *mut i32,
        rows: i32,
        n_vocab: i32,
        stream: *mut c_void,
    ) -> i32;

    // ---- 8. Fused NVFP4 gate/up GEMM + SwiGLU ----
    /// `out[rows][n_ff] = silu(W_gate . x) * (W_up . x)` via the proven qwen4 NVFP4 dense
    /// GEMM + SwiGLU kernels. `scratch` MUST be sized with
    /// [`barbatos_glimmer_nvfp4_fused_gate_up_swiglu_scratch_bytes`] (it is larger than
    /// `barbatos_qwen4_nvfp4_dense_scratch_bytes` alone: it also stages the `[rows][n_ff]` up
    /// projection; the gate projection lands in `out_f32` and is overwritten in place).
    pub fn barbatos_glimmer_nvfp4_fused_gate_up_swiglu_f32(
        w_gate_nvfp4: *const c_void,
        gs_gate: f32,
        w_up_nvfp4: *const c_void,
        gs_up: f32,
        x_f32: *const f32,
        out_f32: *mut f32,
        rows: i32,
        n_ff: i32,
        in_dim: i32,
        scratch: *mut c_void,
        stream: *mut c_void,
    ) -> i32;

    // ---- Size helpers ----
    pub fn barbatos_glimmer_nvfp4_fused_gate_up_swiglu_scratch_bytes(
        rows: i32,
        n_ff: i32,
        in_dim: i32,
    ) -> usize;

    pub fn barbatos_glimmer_kv_row_bytes(n_head_kv: i32, head_dim: i32, kv_nvfp4: i32) -> usize;

    /// Scratch bytes required by [`barbatos_glimmer_gqa_attn_gate_splitk_f32`].
    pub fn barbatos_glimmer_gqa_splitk_scratch_bytes(
        rows: i32,
        n_head: i32,
        max_splits: i32,
    ) -> usize;

    // ---- 9. Host-CPU reference helpers (GPU-free parity tests) ----
    /// Mirrors [`barbatos_glimmer_embed_rmsnorm_f32`] (36-byte NVFP4 gather + weightless RMSNorm).
    pub fn barbatos_glimmer_host_embed_rmsnorm_f32(
        embd_nvfp4: *const c_void,
        embd_gscale: f32,
        token_ids: *const i32,
        out_f32: *mut f32,
        rows: i32,
        n_embd: i32,
        n_vocab: i32,
        eps: f32,
    ) -> i32;

    /// Mirrors [`barbatos_glimmer_rmsnorm_f32`].
    pub fn barbatos_glimmer_host_rmsnorm_f32(
        x: *const f32,
        weight_f32: *const f32,
        out: *mut f32,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> i32;

    pub fn barbatos_glimmer_host_post_ablate_rmsnorm_add_f32(
        sublayer_out: *const f32,
        post_norm_w: *const f32,
        ablate_v: *const f32,
        ablate_s: *const f32,
        ablate_rank: i32,
        residual_inout: *mut f32,
        rows: i32,
        dim: i32,
        post_eps: f32,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    pub fn barbatos_glimmer_host_gqa_attn_gate_f32(
        q: *const f32,
        gate: *const f32,
        slot_ids: *const i32,
        positions: *const i32,
        slot_k_ptrs: *const u64,
        slot_v_ptrs: *const u64,
        out: *mut f32,
        rows: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        attn_scale: f32,
        is_swa: i32,
        sliding_window: i32,
        kv_cap: i32,
        kv_nvfp4: i32,
    ) -> i32;

    /// Encodes `in_f32[n_head_kv][128]` into `n_head_kv` consecutive 72-byte QAD unit-scale
    /// NVFP4 heads at `out_bytes`.
    pub fn barbatos_glimmer_host_nvfp4_kv_encode_f32(
        in_f32: *const f32,
        out_bytes: *mut c_void,
        n_head_kv: i32,
        head_dim: i32,
    ) -> i32;

    /// Encodes then decodes `in_f32[n_head_kv][128]` through the 72-byte NVFP4 head format.
    pub fn barbatos_glimmer_host_nvfp4_kv_roundtrip_f32(
        in_f32: *const f32,
        out_f32: *mut f32,
        n_head_kv: i32,
        head_dim: i32,
    ) -> i32;

    pub fn barbatos_glimmer_host_logits_softcap_f32(
        logits_inout: *mut f32,
        rows: i32,
        n_vocab: i32,
        output_multiplier: f32,
        softcap: f32,
    ) -> i32;

    pub fn barbatos_glimmer_host_argmax_f32(
        logits: *const f32,
        out_ids: *mut i32,
        rows: i32,
        n_vocab: i32,
    ) -> i32;
}
