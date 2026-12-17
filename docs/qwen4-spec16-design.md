# Qwen4 Spec16 Single-Pass Verification Design (2026-12-14)

## Overview
Barbatos serves `Qwen4-35B-A3B` on RTX PRO 6000 (Blackwell, `sm_120a`) with 32 continuous-batching lanes at 262,144 context (`NVFP4` VMM paged KV + GPU-resident BF16 PLE + DFlash2 speculative decoding).

The qualified 12-lane release (`9aca37b`) capped batched speculation at `B=12` (`24` verification rows at depth `2`). Raising concurrency to `B=13..=16` requires `26..=32` verification rows. Without 32-row fast paths, four dense/mixing stages fall off their 24-row kernel limits and drop throughput below the 12-lane build.

## Opt-In Flag Matrix (All Default OFF)

All switches latch once per process via `OnceLock` and activate only on Linux CUDA for the validated Qwen4 geometry (`hidden=2048`, `hc_count=4`, `lowrank=256`, `n_ff_shared=512`). Ordinary decode (`B <= 24`) and prefill are unaffected when switches are off.

| Environment Variable | Default | Scope | Role |
|---|---|---|---|
| `BARBATOS_QWEN4_WIDE_SPEC_BATCH=1` | `0` | Linux CUDA | Lifts DFlash2 batch cap from `6` to `12` (`<= 24` rows). |
| `BARBATOS_QWEN4_SPEC16=1` | `0` | Linux CUDA + `WIDE_SPEC_BATCH=1` | Opens `B=13..=16` at 1 draft per lane (`26, 28, 30, 32` rows). |
| `BARBATOS_QWEN4_DRAFT_LRU=1` | `0` | All | 24-entry LRU for the DFlash2 drafter graph cache; updates recency only after a successful launch. |
| `BARBATOS_QWEN4_VERIFY_HC32=1` | `0` | `B=13..=16, K=2` | Single-pass 32-row HC mixing (`barbatos_qwen4_hc_verify32_f32`, 8-row tiles). |
| `BARBATOS_QWEN4_VERIFY_SHEXP32=1` | `0` | `B=13..=16, K=2` | Single-pass 32-row shared expert (`barbatos_qwen4_shexp_verify32_f32`, FP32 intermediates). |
| `BARBATOS_QWEN4_VERIFY_HEAD32=1` | `0` | Requires `VERIFY_HC32=1` | Lifts the 24-row gate on the verification output HC head only. |
| `BARBATOS_QWEN4_VERIFY_GEMM32=1` | `0` | `B=13..=16, K=2` | Single-pass `nosmem<4>` LM head (`barbatos_qwen4_gemm_preq_verify32_f32`) and `q6<4,2>` QKV/GQA projections (`barbatos_qwen4_gemm_q6_verify32_f32`). |
| `BARBATOS_QWEN4_GRAPH_PROBE=1` | `0` | Diagnostic only | Counts hits, misses, fills, evictions, and capture host timings; exposed on authorized `/v1/status` only when idle. |
| `BARBATOS_QWEN4_PACKED_VERIFY=1` | `0` | Optional follow-up branch | Packs up to 16 anchors + 8 selected drafts into `<= 24` rows. Remains default OFF. |

## Kernel Contracts
- Every `*_verify32_f32` entry point accepts only even row counts `{26, 28, 30, 32}` and returns `cudaErrorInvalidValue` for every other size or null pointer.
- All kernels tile in 8-row chunks (`nr = min(8, rows - r0)`) with `griddepcontrol` PDL barriers and preserve exact eager-vs-CUDA-graph replay parity.
- Independent Blackwell parity suites (`verify_hc`, `verify_shared`, `verify_gemm32`) test all four supported row counts against 1-row scalar baselines, poison outputs before graph replay to prevent stale-buffer false passes, check tail canaries, and assert invalid-shape rejections.

## Empirical Findings (Isolated `PrivateNetwork=yes`, RTX PRO 6000)

### 1. Why Single-Pass 32-Row Beat Packed 24-Row (`shootout-20261214`, 39/39 waves)
Once `GEMM32` removed the remaining 24-row dense GEMM cliffs, uniform 32-row verification ran at `12.93 ms/step` vs packed 24-row's `12.65 ms/step` (only `+2.2%` per step) while committing `28%` more tokens per step (`402` vs `446` steps at width 16) and needing less than half as many CUDA graph captures (`30` vs `68`):
- **Arm X (32-row single-pass + LRU):** `1,699.0` agg dec tok/s (`+4.9%` vs `9aca37b`, `+6.9%` vs packed), `58/58` strict JSONL jobs (`4.424`/s, `+18.9%` vs `9aca37b`), `p95 = 3.490 s` (`-199 ms`), peak `69 C`.

### 2. Full 16 to 32 Concurrent Session Curve (`sweep32-20261214`, 21/21 waves)
Live `166e290` (`df2_max_batch=16`, ordinary decode cap `24`) scales from `1,726.6 tok/s` at `C=16` (`107.9 tok/s/user`) to `2,067.1 tok/s` at `C=24` (`86.1 tok/s/user`), holding steady at `2,066.5` (`C=28`) and `2,052.7 tok/s` (`C=32`, `9,934 MiB` free VRAM remaining).

### 3. Why `BARBATOS_QWEN4_BATCH_DECODE32=1` Was Parked (`717c4a9`)
Lifting ordinary 1-token batched decode from `24` to `32` cut batch steps (`517 -> 384` at `C=32`), but step time rose linearly (`11.30 ms` at `B=24` -> `13.49 ms` at `B=28` -> `14.86 ms` at `B=32`, `~0.464 ms/tok`), netting only `+0.45%` overall speed (`-1.94%` at `C=28`, `+3.80%` at `C=32`) while regressing strict formatting (`54/84` vs `75/84`). Root causes:
1. `bf16_gemm_f32` (`dense_gemv.cu:4005`) still caps its fast path at `rows <= 24`, hitting 40 MoE router GEMMs + 30 GDN alpha/beta GEMMs per step.
2. At `B=24`, Qwen4-35B-A3B is already near its per-token MoE (`B * 8` active experts across 40 layers) plus GDN SSM state plus NVFP4 KV bandwidth floor (`~0.46 ms/tok`).

Re-opening `decode32` requires profiling per-bucket step latency (`BARBATOS_QWEN4_BATCH_PROF=1`), closing the `bf16_gemm_f32` 24-row cliff, and running deterministic seeded parity checks explaining the blank-line regression.
