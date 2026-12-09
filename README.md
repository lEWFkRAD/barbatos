<p align="center">
  <img src="assets/barbatos-hero.jpg" alt="BARBATOS // ASW-G-08 Looped-MoE Inference Engine" width="100%" />
</p>

<h1 align="center">BARBATOS (<code>ASW-G-08</code>)</h1>

<p align="center">
  <strong>Native Rust + NVIDIA MoE Inference Engine</strong><br/>
  Production configuration: <code>Qwen4-35B-A3B</code> standalone on <code>:8012</code> &#183; Adaptive Batched DFlash2 &#183; Native In-Loop TIR &#183; Parallel Tool-Call Batches &#183; Hardware Profiles from Blackwell <code>sm_120a</code> to Ampere <code>sm_86</code>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-7_Crates-DEA584?style=for-the-badge&logo=rust&logoColor=white" alt="Rust" />
  <img src="https://img.shields.io/badge/CUDA-sm__120a_Blackwell-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA sm_120a" />
  <img src="https://img.shields.io/badge/Production-Qwen4--35B--A3B_Standalone-2B4C59?style=for-the-badge" alt="Production: Qwen4-35B-A3B standalone" />
</p>

---

**Barbatos (`ASW-G-08`)** is a ground-up **Rust + CUDA** single-process, single-GPU Mixture-of-Experts inference engine with full CUDA Graphs, exact GPU `top_k/top_p/min_p` sampling, and native in-loop Tool-Integrated Reasoning (TIR). Barbatos is the successor to the Basalt engine; Basalt ran on `:8011` and is now off.

## Current Production Configuration

Since 2026-12-06, Barbatos on `:8012` runs the **Qwen4-35B-A3B pack alone**. Inkling is not loaded, and there is no dual or peer arrangement in the running engine. The `:8010` door routes by what the engine advertises: `qwen4-35b-a3b` serves under its own name, and a request for `inkling2-mini` returns an honest error instead of being silently served by Qwen.

- **Qwen4-35B-A3B (standalone):** 40-layer hybrid **Gated DeltaNet (GDN)** (`30`) + **Query-Sparse Attention (QSA)** (`10`) + 4-stream **Hyper-Connections (HC)** (`NVFP4 + Q8_0`), isolated chat lanes with pass-aware prefix and conversation checkpoints, mmap + background-prewarmed `Q4_0` Per-Layer Embeddings (`0 GiB` VRAM), CUDA-Graphed **Adaptive Batched DFlash2** (`B=1->K=8`, `B=2->K=4`, `B=3->K=2`, `B=4..6->K=1`) with L2-resident 32K draft head & Prompt-Lookup, native in-loop **TIR** (`python_calc`, `ctx_grep`, `ctx_lines`, `ctx_info`), **parallel tool-call batches** in the TIR FSM, worker pool, and generation loops (MOD-76, merged to main 2026-12-07), plus optional reversible **Open-Channel `v4` (`T=3`, `L12..27`)** loop adapter & per-request `loop_passes` (`1..=3`) / `qwen4-35b-a3b-fast` routing.
- Standalone mode is automatic: when the `--model` pack is a Qwen4 pack and `--peer-model` is omitted, the server loads Qwen4 through the standalone path and serves `qwen4-35b-a3b` (plus the `qwen4-35b-a3b-fast` alias). `serve --max-ctx` defaults to `262144`. The 320K context and 590K hot KV figures in the historical sections below are pack and lane capabilities of the co-resident configuration, not the shipped default.

## Historical / Optional: Co-Resident Twin-Reactor (Dual-Motor) Mode

The engine code still supports the co-resident Twin-Reactor configuration: pass an Inkling pack as `--model` and a Qwen4 pack as `--peer-model` and both motors load in one process on one **RTX PRO 6000 Blackwell (`96 GiB`)**, with zero model swapping. This was the production configuration until 2026-12-06. It is **not** the current deployment, and the Motor A, Motor B, and Barycenter descriptions below describe that mode only.

- **Motor A (Cobalt Reactor) — `Inkling 2 Mini`:** 48-visit looped MoE (`NVFP4 + Q8_0`) with **full native SWA**, Split-State Paged CoW KV (**`589,824` hot FP8 KV tokens** across `36,864` GPU pages + Cross-Loop `ResidualQuant` INT2 compaction + RAM/NVMe spill), `12` micro-state slots (`8` active + `4` TIR rollback/`fork_think` reserve), exact sampled & batched 5-layer GPU **DFlash2**, native in-loop **TIR**, and zero-restart **Surgical RSI** expert overlays.
- **Motor B (Crimson Reactor) — `Qwen4-35B-A3B`:** 40-layer hybrid **Gated DeltaNet (GDN)** (`30`) + **Query-Sparse Attention (QSA)** (`10`) + 4-stream **Hyper-Connections (HC)** (`NVFP4 + Q8_0`), **`6 × 320K` isolated chat lanes + `1 × 65K` dedicated peer/barycenter tail lane** (`7` slots), mmap + background-prewarmed `Q4_0` Per-Layer Embeddings (`0 GiB` VRAM), CUDA-Graphed **Adaptive Batched DFlash2** (`B=1→K=8`, `B=2→K=4`, `B=3→K=2`, `B=4..6→K=1`) with L2-resident 32K draft head & Prompt-Lookup, native in-loop **TIR** (`python_calc`, `ctx_grep`, `ctx_lines`, `ctx_info`), plus optional reversible **Open-Channel `v4` (`T=3`, `L12..27`)** loop adapter & per-request `loop_passes` (`1..=3`) / `qwen4-35b-a3b-fast` routing.
- **The Barycenter Core (Gold Bridge):** Couples both reactors through **EVOI v3 Optimal Stopping** (calling Motor B only when Motor A's uncertainty spikes), **Depth-1 Zero-HTTP Bipartite TIR** (`motor_consult` / `motor_delegate` routed onto Motor B's dedicated 65K tail lane with zero chat eviction), cross-tokenizer **UTF-8 Byte-Trie KL-Barycenter** decoding (`<8 µs`), and **Level-3 Plato's Key** (`2304 ↔ 2048`) latent-space bridging.

<p align="center">
  <img src="assets/barbatos-reactors.jpg" alt="Twin Ahab Reactor Architecture — Motor A Cobalt, Barycenter Gold Prism, Motor B Crimson" width="100%" />
</p>

---

## Twin-Reactor Architecture (Historical / Optional Mode)

This diagram shows the co-resident dual-motor mode. The current production deployment is the Qwen4 standalone configuration described above.

```mermaid
flowchart LR
    REQ["OpenAI / Chat Request<br/>(barbatos | barbatos-barycenter)"] --> MA

    subgraph GPU["Single NVIDIA RTX PRO 6000 Blackwell (95.0 / 97.9 GiB Warm · Full 320K Ctx & 6 Qwen4 Lanes)"]
        direction LR
        MA["Motor A · Inkling 2 Mini<br/>48-Visit Looped MoE · NVFP4/Q8<br/>Full Native SWA · 590K Hot FP8 KV<br/>12 Micro Slots · Batched DFlash2"]
        EVOI{"Barycenter Core<br/>EVOI v3 Optimal Stopping<br/>Byte-Trie KL-Barycenter (&lt;8 us)<br/>Plato's Key (2304 ↔ 2048)"}
        MB["Motor B · Qwen4-35B-A3B<br/>30 GDN + 10 QSA · 4-Stream HC<br/>6 x 320K Chat + 1 x 65K Peer Lane<br/>Adaptive Batched DFlash2 · Prompt-Lookup"]
        TIR["Native In-Loop TIR Bus<br/>python_calc · ctx_grep · motor_consult"]
        MA <-->|"Fast Draft / Uncertainty Telemetry"| EVOI
        EVOI <-->|"Selective Escalation / Barycenter"| MB
        MA <--> TIR
        MB <--> TIR
    end

    EVOI --> OUT["Unified SSE / JSON Response"]
```

---

## Historical Benchmark Receipts: Co-Resident Dual-Motor Configuration (Measured 2026-12-05)

> These receipts were measured on 2026-12-05 in the co-resident Twin-Reactor configuration (Inkling Motor A + Qwen4 Motor B on `:8012`). That configuration was retired on 2026-12-06. The numbers below, including the combined `barbatos` (Twin-Reactor) columns, the 535 tok/s class throughput figures, and the throughput table, do not describe the current Qwen4-only production deployment. No Qwen4-only benchmark set has been published yet.

All scores below are evaluated on the official cached datasets with deterministic graders (`python_calc` TIR enabled uniformly across all three arms; `0` errors across completed suites). Full details live in [`BARBATOS-EVAL-REPORT.md`](BARBATOS-EVAL-REPORT.md).

### Official Frontier-Budget Benchmarks (Full Splits)

| Benchmark | Thinking Budget | `inkling2-mini` (Motor A) | `qwen4-35b-a3b` (Motor B) | **`barbatos` (Twin-Reactor)** | Key Takeaway |
|---|---:|---:|---:|---:|---|
| **AIME 2025** (`30/30` full) | `16,384` tok | 26 / 30 (`86.7%`) | 22 / 30 (`73.3%`) | **27 / 30 (`90.0%`)** | **100% EVOI trigger precision** (`2/30` Motor B calls; `93.3%` at zero Motor B cost) |
| **MATH-500** (`500/500` full) | `8,192` tok | 450 / 500 (`90.0%`) | 453 / 500 (`90.6%`) | **455 / 500 (`91.0%`)** | Beats both standalone models (`90.2%` at 2K fast budget too) |
| **GPQA Diamond** *(106-item frontier split)* | `12,288` tok | 78 / 107 (`72.9%`) | 77 / 106 (`72.6%`) | **81 / 106 (`76.4%`)** | Leads both standalone engines by **+3.5 to +3.8 pp** |

### 6-Benchmark Dev vs. Locked Held-Out (96 Items, Fast 2K–3K Budget, Zero Overlap)

| System | Dev (`48`) | Locked Held-Out (`48`) | **Combined (`96`)** | AIME (`16`) | MATH-500 (`16`) | GPQA (`16`) | MMLU-Pro (`16`) | HumanEval (`16`) | LCB v6 (`16`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`inkling2-mini`** | 35 / 48 (`72.9%`) | 30 / 48 (`62.5%`) | 65 / 96 (`67.7%`) | 10/16 | 14/16 | 7/16 | 12/16 | **16/16** | 6/16 |
| **`qwen4-35b-a3b`** | 37 / 48 (`77.1%`) | 32 / 48 (`66.7%`) | 69 / 96 (`71.9%`) | **11/16** | 14/16 | 11/16 | 12/16 | 14/16 | 7/16 |
| **`barbatos`** | **42 / 48 (`87.5%`)** | **33 / 48 (`68.8%`)** | **75 / 96 (`78.1%`)** | **11/16** | **15/16** | **12/16** | **12/16** | **16/16** | **9/16** |

> **Honesty Note:** Scores above include deterministic `python_calc` TIR across all compared models and are not directly apples-to-apples with pure-text no-tool leaderboards.

### Blackwell Live Throughput (`RTX PRO 6000 Blackwell 96 GiB`, Co-Resident Twin-Reactor on `:8012`)

| Model & Concurrency | Sampling Profile | Aggregate Decode | Per-Lane Speed | Notes |
|---|---|---:|---:|---|
| **`Inkling 2 Mini` · `C=1`** | `temp=0.6, k=40, p=0.95` | **`~299 tok/s`** | `~299 tok/s` | Full native SWA + exact sampled DFlash2 |
| **`Inkling 2 Mini` · `C=4`** | `temp=0.6–0.7, k=40, p=0.95` | **`416–469 tok/s`** | `~122 tok/s` | Batched DFlash2 + full native SWA + `590K` hot FP8 KV |
| **`Qwen4-35B-A3B` · `C=1`** *(40L base, `passes=1`)* | `temp=0.6 / 0.0` (code / count) | **`342–422 tok/s`** | `342–422 tok/s` | DFlash2 `K=8` (`32K` L2 draft head, `acc 4.1–6.5`) + Prompt-Lookup |
| **`Qwen4-35B-A3B` · `C=2`** *(Code)* | `temp=0.6, k=20, p=0.95` | **`415.9 tok/s`** | **`222.2 tok/s`** | Adaptive Batched DFlash2 `K=4` (`8` rows, `6.18 tok/step`, `acc 3.11`) |
| **`Qwen4-35B-A3B` · `C=4`** *(Mixed)* | `temp=0.6, k=20, p=0.95` | **`416.9 tok/s`** | `105.8 tok/s` | Continuous batching (`avg_B=3.99`, 1× weight read) |
| **`Qwen4-35B-A3B` · `C=6`** *(Mixed)* | `temp=0.6 / 0.0` (greedy) | **`496.6–535.3 tok/s`** | `84–91 tok/s` | 6-lane continuous batch (`1,320` tok in `2.47 s`) |
| **`Qwen4-35B-A3B` · Optional `v4 T=3`** *(72 visits)* | `temp=0.6, k=20, p=0.95` | **`277 tok/s`** (`C=4`) · **`223–285 tok/s`** (`C=1` code) | `70 tok/s` (`C=4`) | Reversible via `--qwen4-loop-adapter`; per-request `loop_passes` / `qwen4-35b-a3b-fast` |

*Verified live with `4/4` warm lane isolation hits after `barbatos-barycenter`, `0` errors / `0` 503s (`/v1/status` avg `2.3 ms`), `95.0 / 97.9 GiB` steady-state warm VRAM (`51°C`), and `0` `compute-sanitizer --tool memcheck` errors.*

---

## Blackwell `sm_120a` Kernel & Engine Highlights

| Subsystem | Source | Highlights |
|---|---|---|
| **INT8 & BF16 Tensor Core GEMMs** | `cuda/src/dense_gemv.cu` | Blackwell `sm_120a` `mma.sync.m16n8k32` (SoA & AoS `Q8_0 × Q8_1` 64×64 & `vec128` `cp.async` MMA tiles), 4/5-way fused GDN/QSA input projections, fused 2-launch shared expert, 4-warp split-K BF16 router, Q8_0 SoA `lm_head` (`1.59 TB/s`). |
| **Native `sm_120a` NVFP4 MoE** | `cuda/src/moe_overlay.cu` | Hardware `cvt.rn.f16x2.e2m1x2` + `mma.m16n8k16` deduplicated `r=1` NVFP4 MoE (`-20.5%` Qwen4 / `-30.2%` Inkling), expert-grouped `__half2` decode/verify (`rows=2..64`), large-batch `M_TILE=128` Tensor Core MoE, and per-layer lock-free RSI overlay tables. |
| **Gated DeltaNet (GDN) + Batched Verify** | `cuda/src/qwen4_gdn.cu` | TF32 Tensor Core **Chunked Parallel WY-16/WY-32 GDN Prefill**, zero-spill 128-CTA decode recurrence, 1-launch batched `B=2..6` GDN kernels, and **4 batched speculative verify/commit kernels** (`conv1d_silu_batch_snap`, `recurrence_batch_log`, `commit_batch_all`, `conv_commit_batch_all` — `1e-8` hardware parity, 2-launch per-lane commit/rollback). |
| **Query-Sparse Attention (QSA)** | `cuda/src/qwen4_qsa.cu` | **FlashDecoding Split-KV (`SPLIT_K=32`, 64 CTAs)** + parallel 1-pass sparse indexer (`17×` faster decode), fused 23-CTA `q_prep + kv_commit + indexer_prep`, and **FP16 Tensor Core `mma.m16n8k16` QSA Prefill**. |
| **Exact GPU Sampling & PDL** | `cuda/src/device.cu`, `cuda/include/barbatos_pdl.cuh` | CUDA-Graph-capturable `float4`-vectorized `barbatos_sample_topkp_f32` (`temperature`, `top_k`, `top_p`, `min_p`) with exact 64-bit `__clzll` Gumbel sampling (works inside both `C=1..6` decode and speculative DFlash2 verify), plus fenced `sm_120a` PDL & `L2::256B` prefetch helpers. |
| **Adaptive Batched DFlash2 & Prompt-Lookup** | `cuda/src/{dflash2,qwen4_dflash2}.cu`, `crates/barbatos-core/src/{dflash2,qwen4_dflash2}.rs` | Native Blackwell 5-layer GPU speculative drafters for **both** motors with exact `temp > 0` target-distribution matching, L2-resident `32K` Qwen4 draft head (`68 MiB`), `<3 µs` CPU Prompt-Lookup auto-speculation, and adaptive `B → K` Qwen4 batch scheduling (`B=1→K=8`, `B=2→K=4`, `B=3→K=2`, `B=4..6→K=1`). |
| **4-Stream HC, PLE & Optional `v4` Loop** | `cuda/src/qwen4_hc.cu`, `crates/barbatos-loader/src/basalt_mf.rs`, `crates/barbatos-core/src/qwen4_loop_v4.rs` | Strict IEEE FP32 4-stream Hyper-Connections with fused Q8_0 PDL kernels, zero-syscall `mmap` + 8-row `_mm_prefetch` + background sequential page-cache pre-warmed `Q4_0` PLE table (`0 GiB` VRAM), pass-sized GPU slot allocation (`max_passes=1` reclaims `~12.3 GiB` VRAM), and optional reversible Open-Channel `v4` (`T=3`) adapter support. |
| **Split-State Paged CoW KV + Prefix Snapshots** | `crates/barbatos-kv/`, `crates/barbatos-core/src/runtime.rs` | `12`-slot full-native-SWA micro-state pool + **`589,824`-token (`36,864`-page)** FP8 Paged CoW KV arena with `ResidualQuant` INT2 compaction & RAM/NVMe tiering on Motor A; `6 × 320K` isolated chat lanes + `1 × 65K` peer tail lane with pass-aware 4-aligned prefix & conversation checkpoints on Motor B. |
| **Native TIR & Zero-Restart RSI** | `crates/barbatos-tir/`, `crates/barbatos-rsi/` | In-loop TIR FSM (`python_calc`, `ctx_grep`, `ctx_lines`, `ctx_info`, `motor_consult`, `motor_delegate`), HMAC-gated Unix-socket Tier-1 worker, exact KV rollback & deep-turn KV folding, and live Shadow A/B surgical MoE expert delta overlays (`X-Barbatos-Overlay`). |

### Crate Map (`7 Rust Crates + SM 12.0 CUDA Library`)

| Crate / Directory | Role |
|---|---|
| `cuda/` | Blackwell SM 12.0 C-ABI kernels (`dense_gemv`, `moe_overlay`, `inkling_ops`, `attention`, `dflash2`, `qwen4_dflash2`, `qwen4_hc`, `qwen4_gdn`, `qwen4_qsa`, `qwen4_ple`, `dual_ops`) |
| `crates/barbatos-cuda-sys` | `nvcc -arch=sm_120 -O3` build system, safe RAII `DeviceBuf` / `CudaStream` / `CudaGraphExec`, and hardware parity test suite |
| `crates/barbatos-loader` | `BASALTMF v2` (`.basalt`) SHA-256 verified container reader, Inkling BPE & Qwen4 tiktoken/chat tokenizers |
| `crates/barbatos-kv` | Split-State Paged CoW KV arena, radix prefix tree, `ResidualQuant` INT2 compaction, 3-tier GPU/RAM/NVMe mover |
| `crates/barbatos-tir` | Native in-loop TIR state machine, secret redactor, read-only/mutating gate, Unix-socket worker client |
| `crates/barbatos-rsi` | Surgical NVFP4 / Q8_0 MoE expert delta overlays with atomic promote/rollback and refcounted VRAM reclamation |
| `crates/barbatos-core` | `Inkling2Executor`, `Qwen4Executor`, `Qwen4LoopAdapterV4`, `DualMotorCoordinator`, EVOI v3, UTF-8 Byte-Trie KL-Barycenter, Plato's Key bridge |
| `crates/barbatos-server` | OpenAI-compatible Axum HTTP/SSE server (`/v1/chat/completions`, `/v1/models`, `/v1/health`, `/v1/status`, `/v1/kv/telemetry`, `/v1/rsi/overlays/*`) |
| `tools/` | `pack_qwen4_basalt.py` (BF16 → NVFP4/Q8_0 `.basalt` packer), `dual_motor_service.py`, `train_platos_key.py`, `bench_standard_frontier.py`, `bench_barbatos_speed.py` |

---

## Hardware Profiles

Barbatos ships a hardware profile system (`profiles/`, loaded with `--profile` / `--profile-id`) that carries per-GPU runtime priors and configuration, including the TurboFit ceiling handoff. Profiles on main today:

- `profiles/initial-priors.v1.json` (initial priors registry)
- `profiles/sm86-rtx3050-6g-bonsai.v1.json` (Ampere `sm_86`, RTX 3050 6 GB, MOD-38)

The production target remains Blackwell `sm_120a` on the RTX PRO 6000 (96 GiB). The `sm_86` profile proves the profile path on a 6 GB Ampere card; it does not by itself prove larger card tiers.

---

## Apple Silicon Metal Backend (On Main)

- **macOS Metal backend (`metal/`, profile `apple-m4pro-24g-barbatos-metal-v1`):** Native Metal 3.1 GPU backend for standalone `Qwen4-35B-A3B` (`NVFP4` + `Q8_0` coda + sparse mmap expert slabs), with dual strict-FP32 (`MTLMathModeSafe`) and fast-math (`MTLMathModeFast`) shader libraries, expert-grouped `simdgroup_float8x8` MoE prefill, `64×64` / `8×64` `simdgroup_float8x8` dense GEMM, 8-warp-parallel QSA sparse indexing, and full 12-kernel **Qwen4 DFlash2** speculative drafting support (`19/19` Metal GPU parity tests passing on Apple M4 Pro). The Inkling (Motor A) and legacy dual-motor Metal paths remain stubs in `metal/src/stubs.mm`.

## In Development (Not on Main)

- **MTP speculative decoding** (branch `feat/spec-selector-mtp`): a `--spec dflash2|mtp|none` selector with hard pre-load validation, an MTP loader, and an MTP forward. DFlash2 and MTP are alternatives per run, never both. No MTP forward has executed yet, and the production Qwen4 pack has no MTP head (the Looped pack is the test target). Not merged to main.

---

## Quickstart

### 1. Build & Run Blackwell Hardware Parity Tests

```bash
cargo test --release --workspace
cargo build --release -p barbatos-server
```

### 2. Pack a BF16 `Qwen4-35B-A3B` Checkpoint into `.basalt` (NVFP4 + Q8_0 Coda)

```bash
python3 tools/pack_qwen4_basalt.py \
  --model-dir /path/to/Qwen4-35B-A3B-BF16 \
  --no-gen4 \
  --name Qwen4-35B-A3B-Base-NVFP4-q8coda \
  --out /path/to/Qwen4-35B-A3B-Base-NVFP4-q8coda.basalt
```

### 3. Direct GPU Generation with Open-Channel `v4` (`T=3`) + Qwen4 DFlash2

```bash
./target/release/barbatos generate \
  --model /path/to/Qwen4-35B-A3B-Obliterated-NVFP4-q8coda.basalt \
  --qwen4-loop-adapter /path/to/qwen4-loop-v4-t3 \
  --qwen4-dflash2 /path/to/Qwen4-35B-A3B-Dflash2 \
  --prompt "Solve for all real x: x^3 - 6x^2 + 11x - 6 = 0" \
  --max-tokens 512 --reasoning-effort high
```

### 4. Launch the Production Server: Qwen4 Standalone (`:8012`)

```bash
./target/release/barbatos serve \
  --model /path/to/Qwen4-35B-A3B.basalt
```

Standalone mode is selected automatically when the `--model` pack is a Qwen4 pack and `--peer-model` is not passed. Defaults: `--bind 127.0.0.1:8012` and `--max-ctx 262144`. Exposes `qwen4-35b-a3b` (plus the `qwen4-35b-a3b-fast` alias) over OpenAI-compatible `/v1/chat/completions`.

### 5. Optional: Launch the Co-Resident Twin-Reactor Server (Historical Mode)

```bash
./target/release/barbatos serve \
  --model /path/to/Inkling-2-Mini.basalt \
  --peer-model /path/to/Qwen4-35B-A3B-Obliterated-NVFP4-q8coda.basalt \
  --qwen4-loop-adapter /path/to/qwen4-loop-v4-t3 \
  --qwen4-dflash2 /path/to/Qwen4-35B-A3B-Dflash2 \
  --bind 127.0.0.1:8012 \
  --load-dflash2 \
  --auto-residual-compact
```

Exposes `barbatos`, `barbatos-barycenter`, `inkling2-mini`, and `qwen4-35b-a3b` (plus `dual-motor` / `dual-barycenter` aliases) over OpenAI-compatible `/v1/chat/completions`. This is the configuration that ran in production until 2026-12-06; the code still supports it, but it is not the current deployment.

---

## Interactive Visuals & Deep Dives

- **[`barbatos_dual_motor_spec.pdf`](barbatos_dual_motor_spec.pdf)** — One-page architecture & benchmark spec sheet (co-resident era, measured 2026-12-05) (lanes, 320K context / 590K hot KV, `C=1..C=6` speeds, and TIR coupling).
- **[`BARBATOS-EVAL-REPORT.md`](BARBATOS-EVAL-REPORT.md)** — Full benchmark receipts, EVOI trigger telemetry, and Blackwell speed climb numbers.
- **[`DUAL-MOTOR-SPEC.md`](DUAL-MOTOR-SPEC.md)** — Mathematical & engineering specification for EVOI v3 optimal stopping, UTF-8 Byte-Trie KL-Barycenter, and Plato's Key.
- **[`barbatos-rack-explainer.html`](barbatos-rack-explainer.html)** — Interactive Twin-Reactor Blackwell rack & kernel architecture diagram.
- **[`platos-key-explainer.html`](platos-key-explainer.html)** — Interactive Level-3 Plato's Key (`2304 ↔ 2048`) isometric latent bridge explainer.
- **[`barbatos-explainer.html`](barbatos-explainer.html)** — Interactive ASW-G-08 technical architecture explainer.
- **[`barbatos-animation.html`](barbatos-animation.html)** — Animated Twin-Reactor visual walkthrough.
- **[`docs/architecture.html`](docs/architecture.html)** — Deep-dive engine & KV subsystem schematic.

## Credits

Barbatos is built by Jeffrey A. Watts of Onyx Intelligence Systems LLC. TurboFit, the model fit and authentication tooling used with this engine, was built by Christopher Hardwick. Jeffrey A. Watts is a contributor to TurboFit. Modesty, the personal agent that runs on this engine, is built by Jeffrey A. Watts with Nicho and Glizzy.
