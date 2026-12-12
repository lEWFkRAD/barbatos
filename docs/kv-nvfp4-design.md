# NVFP4 KV cache for Barbatos Qwen4 (design, 2026-12-12)

## Current state (verified in source)
- Full-attention layers store KV per slot in `qsa_k`/`qsa_v` (slot.rs): one
  DeviceBuf per layer, layout [max_ctx, n_head_kv, head_dim], head_dim = 256.
- Storage format today is FP8 e4m3, 1 byte/elem, UNSCALED (raw values; K is
  RMSNorm'd before store, V is stored raw). kv_bytes = max_ctx * n_head_kv * 256.
- Write path: `qwen4_qsa_kv_commit_kernel` (cuda/src/qwen4_qsa.cu:126) takes
  f32 k_proj/v_proj, applies k_norm + RoPE to K, converts f32->fp8_e4m3.
  Batch/1-row prep kernels at :1171 and :1415 feed the same commit.
- Decode read path (hot): `qwen4_qsa_decode_splitk_gqa8_kernel` (:1049) and
  `qwen4_qsa_decode_splitk_gqa8_batch_kernel` (:1819, the CUDA-graphed batch
  step). Reads convert fp8x2 -> half2 in-kernel (PTX helper).
- Sparse selection (score/select kernels) reads the indexer buffers
  (qsa_idx_k_raw / qsa_idx_k_blk), NOT the main KV. Indexer stays FP8.
- Prefill read path: prefill_exact_mma (:1962), prefill_indexer_mma (:2156),
  prefill_score_hist_mma (:2203), prefill_sparse_attn (:2439) read the cache
  for history during chunked prefill.
- Slot fork/rollback copies (slot.rs) are raw byte copies: format-agnostic,
  but byte counts derive from buffer sizes, so they follow automatically.
- `profile.rs` declares `kv_quant: Option<String>`; nothing consumes it.

## 4-bit KV format (`kv_quant = "nvfp4"`)
- Asymmetric unsigned 4-bit codes (`0..15`), 2 per byte (low nibble = even dim).
- Block = 16 consecutive dims (one head_dim=256 row = 16 blocks).
- Per-block metadata: 2 bytes `[min_fp8, scale_fp8]` (aligned `uint16_t`),
  with `val = min_fp8 + code * scale_fp8`, `scale_fp8 = fp8((max - min_q) / 15)`.
  Decoded in-kernel via a single hardware PTX `cvt.rn.f16x2.e4m3x2` + branchless FMA
  (replacing the earlier scalar e2m1 switch LUT, which was 1.2x-2.3x slower than FP8
  and had ~2x higher attention MSE on biased Qwen4 K/V blocks).
- Packed layout mirrors the FP8 layout with dim axis halved:
  data `[max_ctx, n_head_kv, 128]` bytes; metadata `[max_ctx, n_head_kv, 32]` bytes.
- Bytes per token per head: 160 vs 256 (FP8) = 1.60x smaller pool footprint.

## Plan
- Phase 1 (this branch): flag wiring (`kv_quant`: unset/"none" = FP8 path
  unchanged; "nvfp4" = new path; anything else = hard error at startup).
  Slot allocates packed buffers only when enabled. NVFP4 commit kernel
  variant. Decode splitk kernels (single + batch) get NVFP4 read variants
  selected at launch. Prefill history reads go through a dequantize kernel
  that materializes the needed FP8 slice into scratch; existing prefill
  kernels unchanged.
- Phase 2: native NVFP4 prefill reads if Phase 1 numbers justify it.
- Gates: round-trip error test (quantize/dequantize on representative K/V);
  existing crate suites green; live staging run with production paused:
  greedy parity vs ~/kv4-baselines/prod-greedy.json (tolerance contract),
  needle retrieval at long context, then payoff measurements (KV bytes/token,
  max lanes at fixed VRAM, decode tok/s at long context and high lane count).

## Risks
- V stored raw: if V outliers exceed block-scale fidelity, parity shows it
  first on the explain/code baselines. Per-channel K scaling is the known
  refinement if K round-trip error is too high (KIVI-style); v1 is per-block
  for both, measured before refined.
- CUDA graphs capture buffer addresses: packed buffers are allocated at slot
  init like the FP8 ones, so graph capture sees stable pointers.
