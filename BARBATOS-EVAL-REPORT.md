# BARBATOS (`ASW-G-08`) — Twin-Reactor Dual-Motor Engine Report

**Date:** 2026-12-04  
**Architecture:** Co-resident Twin-Reactor Engine pairing **Motor A (`inkling2-mini`)** + **Motor B (`Qwen4-35B-A3B-Looped-Gen4`)** over EVOI v3 Optimal Stopping, Depth-1 Bipartite TIR, UTF-8 Byte-Trie KL-Barycenter, and Level-3 Plato's Key (`platos_key_v1.pkey`).  
**Endpoints:** `barbatos` & `barbatos-barycenter` (with `dual-motor` / `dual-barycenter` backwards-compatible aliases) exposed via loopback `:8014`, native Rust/CUDA `:8012`, and owner-gated door `:8010`.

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
- **Full 1,567-Item Official 6-Benchmark Eval (`AIME 2025` 30 + `HumanEval` 164 + `GPQA Diamond` 198 + `LiveCodeBench v6` 175 + `MATH-500` 500 + `MMLU-Pro` 500):** In progress via `tools/bench_standard_frontier.py --split full --concurrency 2` with per-item JSONL checkpointing and an `80°C` GPU thermal guard.

---

## 2. Native Rust/CUDA Barbatos Speed & Prefill Climb (RTX PRO 6000 Blackwell)

Measured live via `tools/bench_barbatos_speed.py` (53.4 GiB co-resident VRAM for BOTH engines in native Barbatos vs ~68+ GiB running `basalt-engine` + `llama-server` separately).

| Engine / Model | Short TTFT | Decode tok/s | Cold ~6K Prefill | Warm Prefix Reuse |
|---|---:|---:|---:|---:|
| **`basalt:inkling`** (current `:8011`) | 0.052 s | **290.1 tok/s** | **0.340 s (18,503 tok/s)** | 0.102 s (61,898 tok/s) |
| **`barbatos:inkling`** (native `:8012`, Pass 1) | 0.059 s | 193.0 tok/s | 0.551 s (11,421 tok/s) | **0.041 s (152,140 tok/s)** (**2.5× faster!**) |
| **`llama:qwen4`** (current `:8013`) | 0.098 s | **165.9 tok/s** | **0.735 s (8,709 tok/s)** | 0.097 s (66,107 tok/s) |
| **`barbatos:qwen4`** (native `:8012`, Pass 1) | **0.044 s** (**2.2× faster!**) | 81.9 tok/s *(+14%)* | 4.705 s *(down from 8.35s, +77%)* | **0.057 s (98,384 tok/s)** (**1.7× faster!**) |
| **`barbatos:dual`** (native `:8012`, Pass 1) | **0.055 s** | 245.2 tok/s | 0.575 s (11,145 tok/s) | *(next: `sys_end` hint pass)* |

### Pass 1 Kernel & Runtime Upgrades Landed (`106/106` Release + Blackwell Parity Tests Passing)
1. **Motor A Multi-System Prefix Snapshot (`crates/barbatos-core/src/runtime.rs`):** Fixed `find_system_prefix_end` to scan past leading `<|message_system|>tool_declare` blocks and snapshot system prompts with `>= 4` trailing user tokens (`0.528s → 0.041s`, `152.1K tok/s`).
2. **Motor B 4-Aligned Recurrent Prefix Snapshot (`qwen4_executor.rs` + `dual_motor.rs`):** Added lazy ~88 MiB GPU D2D snapshot/restore of `gdn_ssm`, `gdn_conv`, and `ple_conv_hist` at 4-token-aligned `<|im_end|>` boundaries (`8.23s → 0.057s`, `98.4K tok/s`).
3. **Zero-Spill 128-CTA Blackwell GDN Kernel (`cuda/src/qwen4_gdn.cu`):** Replaced 32-CTA `float col[128]` register-spilling recurrence with 128-CTA (`dim3(32, 4)`) `float col[32]` zero-spill tiled K/V recurrence (`+14%` Qwen4 decode, `2.2×` faster short TTFT).
4. **Warp-Cooperative GQA-8 Shared-KV QSA Kernel (`cuda/src/qwen4_qsa.cu`):** Collapsed 16 Q-heads into 2 shared-KV CTAs per row (`TK=4` coalesced FP8→SMEM tiles, pure warp-shuffle dot products, 8× parallel warp block scoring with zero barriers inside indexer loops — cutting Qwen4 cold prefill `8.35s → 4.71s`).

### Remaining Native Speed Targets (Pass 2)
- **Motor A Cold Prefill (`11.4K → >20K tok/s`) & Decode (`193–245 → >300 tok/s`)**
- **Motor B Cold Prefill (`1.19K → >9K tok/s`) & Decode (`82 → >170 tok/s` via chunked WY GDN prefill + wider Qwen4 batch rows / MTP speculative drafting)**
