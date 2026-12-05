# BARBATOS (`ASW-G-08`) — Twin-Reactor Dual-Motor Engine Report

**Date:** 2026-12-05  
**Architecture:** Co-resident Twin-Reactor Engine pairing **Motor A (`inkling2-mini` + GPU DFlash2)** + **Motor B (`Qwen4-35B-A3B-Obliterated` + Open-Channel `v4` `T=3` + GPU DFlash2 + Native TIR)** over EVOI v3 Optimal Stopping, Depth-1 Bipartite TIR, UTF-8 Byte-Trie KL-Barycenter, and Level-3 Plato's Key (`platos_key_v1.pkey`).  
**Endpoints:** `barbatos`, `barbatos-barycenter`, `inkling2-mini`, and `qwen4-35b-a3b` (with `dual-motor` / `dual-barycenter` aliases) served natively on Rust/CUDA `:8012` and production door `:8010`.

---

## 1. Full Official Benchmark Results (Uncapped 16K Frontier Budget + Fast-Budget)

Evaluated with the exact official cached datasets & deterministic graders from `recursive-self-improving-loopers/scripts/eval_public_benchmarks.py` (live `python_calc` TIR enabled on both motors).

### Full AIME 2025 (30 / 30 Official — Uncapped 16,384-Token Frontier Budget)

| System | Full AIME 2025 (30) | Avg Wall | Motor B Calls | Notes |
|---|---:|---:|---:|---|
| **`qwen4-35b-a3b`** | 22 / 30 (73.3%) | 58.77 s | — | Standalone Looped Qwen4 + TIR |
| **`inkling2-mini`** | 26 / 30 (86.7%) | 20.19 s | 0 / 30 | Standalone Inkling 2 Mini + TIR |
| **`barbatos`** | **27 / 30 (90.0%)** | **34.91 s** | **2 / 30 (6.7%)** | **100% EVOI trigger precision (`2/2` true Inkling misses; rescued `aime25_27`; `93.3%` zero Motor B cost!)** |

### Full MATH-500 (500 / 500 Official — 8K Frontier Budget vs 2K Fast Budget)

| System | Full MATH-500 @ 8K (500) | Full MATH-500 @ 2K (500) | Notes |
|---|---:|---:|---|
| **`inkling2-mini`** | 450 / 500 (90.0%) | 427 / 500 (85.4%) | `+4.6%` jump with 8K budget |
| **`qwen4-35b-a3b`** | 453 / 500 (90.6%) | 445 / 500 (89.0%) | `+1.6%` jump with 8K budget |
| **`barbatos`** | **455 / 500 (91.0%)** | **451 / 500 (90.2%)** | **Beats both standalone models at BOTH 2K and 8K!** |

---

## 2. Standard 6-Benchmark Dev vs Locked Held-Out Results (96 Items, Fast 2K–3K Budget)

Evaluated with the exact official cached datasets & deterministic graders from `recursive-self-improving-loopers/scripts/eval_public_benchmarks.py` across **AIME 2025**, **MATH-500**, **GPQA Diamond**, **MMLU-Pro**, **HumanEval**, and **LiveCodeBench v6** (strictly zero overlap between Dev and Locked Held-Out).

### A. Dev Split (48 Items — 8 per Benchmark)

| System | Dev Total (48) | AIME 2025 | MATH-500 | GPQA Diamond | MMLU-Pro | HumanEval | LiveCodeBench v6 | Avg Wall | Motor B Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`inkling2-mini`** | 35 / 48 (72.9%) | 7 / 8 | 7 / 8 | 3 / 8 | 7 / 8 | 8 / 8 | 3 / 8 | 2.64 s | 0 / 48 |
| **`qwen4-35b-a3b`** | 37 / 48 (77.1%) | 7 / 8 | 6 / 8 | 6 / 8 | 7 / 8 | 8 / 8 | 3 / 8 | 12.30 s | — |
| **Baseline `dual-motor`** | 41 / 48 (85.4%) | 7 / 8 | 7 / 8 | 7 / 8 | 7 / 8 | 8 / 8 | 5 / 8 | 7.47 s | 24 / 48 |
| **`barbatos` (Iter 2)** | **42 / 48 (87.5%)** | **8 / 8** | **7 / 8** | **7 / 8** | **7 / 8** | **8 / 8** | **5 / 8** | **7.93 s** | **14 / 48** |

### B. Strictly Untouched Locked Held-Out Split (48 Items — 8 per Benchmark, Zero Overlap)

| System | Held-Out Total (48) | AIME 2025 | MATH-500 | GPQA Diamond | MMLU-Pro | HumanEval | LiveCodeBench v6 | Avg Wall | Motor B Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`inkling2-mini`** | 30 / 48 (62.5%) | 3 / 8 | 7 / 8 | 4 / 8 | 5 / 8 | **8 / 8** | 3 / 8 | 2.88 s | 0 / 48 |
| **`qwen4-35b-a3b`** | 32 / 48 (66.7%) | **4 / 8** | **8 / 8** | **5 / 8** | 5 / 8 | 6 / 8 | **4 / 8** | 10.19 s | — |
| **`barbatos`** | **33 / 48 (68.8%)** | 3 / 8 | **8 / 8** | **5 / 8** | 5 / 8 | **8 / 8** | **4 / 8** | **9.05 s** | **18 / 48** |

### C. Combined 96-Item 6-Benchmark Standard Frontier Total

| System | Combined (96) | AIME 2025 (16) | MATH-500 (16) | GPQA (16) | MMLU-Pro (16) | HumanEval (16) | LiveCodeBench (16) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`inkling2-mini`** | 65 / 96 (67.7%) | 10 / 16 | 14 / 16 | 7 / 16 | 12 / 16 | **16 / 16** | 6 / 16 |
| **`qwen4-35b-a3b`** | 69 / 96 (71.9%) | **11 / 16** | 14 / 16 | 11 / 16 | 12 / 16 | 14 / 16 | 7 / 16 |
| **`barbatos`** | **75 / 96 (78.1%)** | **11 / 16** | **15 / 16** | **12 / 16** | **12 / 16** | **16 / 16** | **9 / 16** |

- **`+10.4%`** over standalone `inkling2-mini` (`75/96` vs `65/96`), **`+6.2%`** over standalone `qwen4-35b-a3b` (`75/96` vs `69/96`), beating or tying both standalone engines across all 6 standard frontier benchmarks.
- **GPQA Diamond Frontier Split (`106` items @ 12K budget):** `barbatos` **81 / 106 (`76.4%`)** vs `inkling2-mini` 78 / 107 (`72.9%`) and `qwen4-35b-a3b` 77 / 106 (`72.6%`) — leading both standalone engines by **+3.5 to +3.8 pp**.

---

## 3. Native Rust/CUDA Barbatos Speed & Prefill Climb (RTX PRO 6000 Blackwell)

Measured live via `tools/bench_barbatos_speed.py` and `:8010` / `:8012` production verification (`62.4 GiB` co-resident VRAM for BOTH engines + BOTH GPU DFlash2 speculative drafters + Open-Channel `v4` `T=3` adapter + Plato's Key + 64K context — leaving `35.5 GiB` free on one RTX PRO 6000 Blackwell).

| Engine / Model | Short TTFT | Decode (`n=256`, Prose / Code & TIR) | Cold ~6K Prefill | Warm Prefix Reuse |
|---|---:|---:|---:|---:|
| **`barbatos:qwen4`** *(Obliterated `v4` `T=3`, **72 virtual layers** + GPU DFlash2)* | **`0.060 s`** | **`124.9 tok/s`** prose · **`204–264 tok/s`** code/TIR *(up to `461.5 tok/s` base `T=1`)* | **`1.524 s` (`3,875 tok/s`)** *(5.5× faster than Pass 0!)* | **`0.070 s` (`84,821 tok/s`)** |
| **`barbatos:inkling`** *(Inkling 2 Mini, 48 visits + GPU DFlash2)* | `0.068 s` | **`229.3–241.6 tok/s`** prose *(up to `376 tok/s` short burst)* | `0.545 s` (`11,500 tok/s`) | **`0.058 s` (`109,200 tok/s`)** |
| **`barbatos:dual`** *(Twin-Reactor EVOI + Byte-Trie Barycenter)* | **`0.049 s`** | **`238.9–273.9 tok/s`** prose *(up to `337 tok/s` short burst)* | `0.562 s` (`11,400 tok/s`) | **`0.058 s` (`110,600 tok/s`)** |

### Kernel & Runtime Milestones Landed (100% Release + Blackwell Hardware Parity Tests Passing)
1. **Native Blackwell GPU Qwen4 DFlash2 Block-8 Speculative Decoding (`cuda/src/qwen4_dflash2.cu`, `qwen4_dflash2.rs`):** On-GPU BF16→Q8_0 SoA quantization of `RadixArk/Qwen4-35B-A3B-Dflash2` (`515 MiB` VRAM), CUDA-Graphed ~0.5 ms drafting (`NextAttnHc` taps `[19, 23, 27, 31, 35]`, `AL = 5.2–6.4` on code/TIR), CUDA-Graphed 72-visit block-8 verify with exact per-step GDN/PLE snapshots (`max_err = 0.0`), multi-row Split-KV QSA, parallel multi-row fused Q8_0 SoA HC kernels, and exact mid-block `</tool_call>` Tier-0 TIR rollback — boosting live `v4` `T=3` decode from `102.3 tok/s` up to **`263.6 tok/s`** (`461.5 tok/s` on base `T=1`).
2. **All-MMA SM 12.0 WY-16 TF32 GDN Prefill & FP16 Tensor Core QSA Prefill (`qwen4_gdn.cu`, `qwen4_qsa.cu`):** Cut Qwen4 6K cold prefill from `8.35s → 4.71s → 1.524s` (`3,875 tok/s`, **5.5×** speedup) with exact hardware parity.
3. **FlashDecoding Split-KV QSA (`SPLIT_K=32`) & Fused Q8_0 SoA HC + PDL (`qwen4_qsa.cu`, `qwen4_hc.cu`):** `17×` faster QSA decode (`0.37 ms` for 8 tokens), fused `inject+rmsnorm+Q8_1` and `up+mix+Q8_1` 1-row & multi-row PDL kernels, and zero-syscall `mmap` PLE table.
4. **Dual-Motor Prefix Snapshots (`runtime.rs`, `qwen4_executor.rs`, `dual_motor.rs`):** Multi-system CoW snapshots on Motor A (`109K–152K tok/s` warm reuse) and 4-aligned GPU D2D recurrent + DFlash2 KV-ring snapshots on Motor B (`84.8K–98.4K tok/s` warm reuse).
