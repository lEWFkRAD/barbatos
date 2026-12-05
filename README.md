<p align="center">
  <img src="assets/barbatos-hero.jpg" alt="BARBATOS // ASW-G-08 Twin-Reactor Looped-MoE Engine" width="100%" />
</p>

<h1 align="center">BARBATOS (<code>ASW-G-08</code>)</h1>

<p align="center">
  <strong>Native Rust + NVIDIA Blackwell (SM 12.0) Twin-Reactor Looped-MoE Inference Engine</strong><br/>
  Co-Resident <code>Inkling 2 Mini</code> (Motor A) + <code>Looped Qwen4-35B-A3B</code> (Motor B) · Open-Channel <code>v4</code> Pure Recurrence (<code>T=3</code>) · EVOI Optimal Stopping · UTF-8 Byte-Trie KL-Barycenter · Native In-Loop TIR · Zero-Restart Surgical RSI Overlays
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-7_Crates-DEA584?style=for-the-badge&logo=rust&logoColor=white" alt="Rust" />
  <img src="https://img.shields.io/badge/CUDA-SM__120_Blackwell-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA SM 12.0" />
  <img src="https://img.shields.io/badge/AIME_2025_(16K_TIR)-90.0%25_(27%2F30)-E63946?style=for-the-badge" alt="AIME 2025 90%" />
  <img src="https://img.shields.io/badge/MATH--500_(8K_TIR)-91.0%25_(455%2F500)-3A86FF?style=for-the-badge" alt="MATH-500 91%" />
  <img src="https://img.shields.io/badge/Co--Resident_VRAM-53.4_GiB-D4AF37?style=for-the-badge" alt="53.4 GiB Co-Resident VRAM" />
</p>

---

**Barbatos (`ASW-G-08`)** is a ground-up **Rust + CUDA 13.0 (`sm_120`)** single-process, single-GPU **Twin-Reactor** inference engine that co-hosts two heterogeneous looped Mixture-of-Experts models simultaneously on one **RTX PRO 6000 Blackwell (`96 GiB`)**:

- **Motor A (Cobalt Reactor) — `Inkling 2 Mini`:** 48-visit looped MoE with Split-State Paged CoW KV, Cross-Loop `ResidualQuant` INT2 compression, 5-layer GPU **DFlash2** block-8 speculative decoding, native in-loop **Tool-Integrated Reasoning (TIR)**, and zero-restart **Surgical RSI** expert overlays.
- **Motor B (Crimson Reactor) — `Looped Qwen4-35B-A3B`:** 40-layer hybrid **Gated DeltaNet (GDN)** + **Query-Sparse Attention (QSA)** + 4-stream **Hyper-Connections (HC)** with NVMe-offloaded `Q4_0` Per-Layer Embeddings (`0 GiB` VRAM), Blackwell CUDA-Graph decode, and native **Open-Channel `v4` Pure-Recurrence (`T=3`, `L12..27`)** sidecar support (`0` active LoRAs, `100%` frozen base weights).
- **The Barycenter Core (Gold Bridge):** Couples both reactors through **EVOI v3 Optimal Stopping** (calling Motor B only when Motor A's metacognitive uncertainty spikes), **Depth-1 Bipartite TIR**, cross-tokenizer **UTF-8 Byte-Trie KL-Barycenter** decoding, and **Level-3 Plato's Key** (`2304 ↔ 2048`) latent-space bridging.

<p align="center">
  <img src="assets/barbatos-reactors.jpg" alt="Twin Ahab Reactor Architecture — Motor A Cobalt, Barycenter Gold Prism, Motor B Crimson" width="100%" />
</p>

---

## Twin-Reactor Architecture

```mermaid
flowchart LR
    REQ["OpenAI / Chat Request<br/>(barbatos | barbatos-barycenter)"] --> MA

    subgraph GPU["Single NVIDIA RTX PRO 6000 Blackwell (53.4 GiB Co-Resident VRAM)"]
        direction LR
        MA["Motor A · Inkling 2 Mini<br/>48-Visit Looped MoE · NVFP4/Q8<br/>DFlash2 Spec · Paged CoW KV"]
        EVOI{"Barycenter Core<br/>EVOI v3 Optimal Stopping<br/>Byte-Trie KL-Barycenter<br/>Plato's Key (2304 ↔ 2048)"}
        MB["Motor B · Looped Qwen4-35B-A3B<br/>30 GDN + 10 QSA · 4-Stream HC<br/>Open-Channel v4 Recurrence (T=3)<br/>Offloaded Q4_0 PLE (0 GiB VRAM)"]
        TIR["Native In-Loop TIR Bus<br/>python_calc · ctx_grep · motor_consult"]
        MA <-->|"Fast Draft / Uncertainty Telemetry"| EVOI
        EVOI <-->|"Selective Escalation / Barycenter"| MB
        MA <--> TIR
        MB <--> TIR
    end

    EVOI --> OUT["Unified SSE / JSON Response"]
```

---

## Verified Benchmark Receipts

All scores below are evaluated on the official cached datasets with deterministic graders (`python_calc` TIR enabled uniformly across all three arms; `0` errors across completed suites). Full details live in [`BARBATOS-EVAL-REPORT.md`](BARBATOS-EVAL-REPORT.md).

### Official Frontier-Budget Benchmarks (Full Splits)

| Benchmark | Thinking Budget | `inkling2-mini` (Motor A) | `qwen4-35b-a3b` (Motor B) | **`barbatos` (Twin-Reactor)** | Key Takeaway |
|---|---:|---:|---:|---:|---|
| **AIME 2025** (`30/30` full) | `16,384` tok | 26 / 30 (`86.7%`) | 22 / 30 (`73.3%`) | **27 / 30 (`90.0%`)** | **100% EVOI trigger precision** (`2/30` Motor B calls; `93.3%` at zero Motor B cost) |
| **MATH-500** (`500/500` full) | `8,192` tok | 450 / 500 (`90.0%`) | 453 / 500 (`90.6%`) | **455 / 500 (`91.0%`)** | Beats both standalone models (`90.2%` at 2K fast budget too) |
| **GPQA Diamond** *(in-progress `106/198`)* | `12,288` tok | 78 / 107 (`72.9%`) | 77 / 106 (`72.6%`) | **81 / 106 (`76.4%`)** | Leading both standalone engines by **+3.5 to +3.8 pp** *(full 1,567-item 6-bench run active)* |

### 6-Benchmark Dev vs. Locked Held-Out (96 Items, Fast 2K–3K Budget, Zero Overlap)

| System | Dev (`48`) | Locked Held-Out (`48`) | **Combined (`96`)** | AIME (`16`) | MATH-500 (`16`) | GPQA (`16`) | MMLU-Pro (`16`) | HumanEval (`16`) | LCB v6 (`16`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`inkling2-mini`** | 35 / 48 (`72.9%`) | 30 / 48 (`62.5%`) | 65 / 96 (`67.7%`) | 10/16 | 14/16 | 7/16 | 12/16 | **16/16** | 6/16 |
| **`qwen4-35b-a3b`** | 37 / 48 (`77.1%`) | 32 / 48 (`66.7%`) | 69 / 96 (`71.9%`) | **11/16** | 14/16 | 11/16 | 12/16 | 14/16 | 7/16 |
| **`barbatos`** | **42 / 48 (`87.5%`)** | **33 / 48 (`68.8%`)** | **75 / 96 (`78.1%`)** | **11/16** | **15/16** | **12/16** | **12/16** | **16/16** | **9/16** |

> **Honesty Note:** Scores above include deterministic `python_calc` TIR across all compared models and are not directly apples-to-apples with pure-text no-tool leaderboards.

---

## Blackwell SM 12.0 Kernel & Engine Highlights

| Subsystem | Source | Highlights |
|---|---|---|
| **INT8 & BF16 Tensor Core GEMMs** | `cuda/src/dense_gemv.cu` | Blackwell SM 12.0 `mma.sync.m16n8k32` (both SoA & AoS `Q8_0 × Q8_1` 64×64 MMA tiles, cutting Qwen4 prefill HBM reads up to `64×`), `mma.sync.m16n8k16` 64×64 SMEM-tiled BF16 MMA, PDL kernel chaining, K-specialized `lm_head`. |
| **NVFP4 & Q8_0 MoE Dispatch** | `cuda/src/moe_overlay.cu` | Sigmoid / softmax-256 routers, per-layer lock-free overlay pointer tables, fused Q8_1 prep + grouped expert dispatch, and large-batch `M_TILE=128` Tensor Core NVFP4 & Q8_0 MoE kernels. |
| **Gated DeltaNet (GDN)** | `cuda/src/qwen4_gdn.cu` | Zero-spill 128-CTA (`dim3(32, 4)`, `float col[32]`/thread) Blackwell GDN recurrence + causal depthwise `conv1d + SiLU` + gated RMSNorm (`0` local-memory register spills). |
| **Query-Sparse Attention (QSA)** | `cuda/src/qwen4_qsa.cu` | Warp-cooperative GQA-8 shared-KV (`TK=4` FP8→SMEM) kernel with 8× parallel warp indexer block scoring and device-position (`d_pos`) CUDA-Graph compatibility. |
| **4-Stream HC & Open-Channel `v4` Loop** | `cuda/src/qwen4_hc.cu`, `crates/barbatos-core/src/qwen4_loop_v4.rs` | Strict IEEE FP32 (compiled *without* `--use_fast_math`) 4-stream Hyper-Connections, Gen-5 contraction-gated adaptive exit blend, and bit-exact **Open-Channel `v4` (`delta_rms_match=true`, `s_hat_mode="rms_match"`, `LoopCD-Hidden`)** pure-recurrence adapter loader for [`Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (`T=3, L12..27`, `24 MB` VRAM, `0` LoRAs). |
| **DFlash2 Speculative Decoding** | `cuda/src/dflash2.cu`, `crates/barbatos-core/src/dflash2.rs` | 5-layer GPU block-8 confidence-gated speculative drafter with slot-agnostic batched verification. |
| **Split-State Paged CoW KV + Prefix Snapshots** | `crates/barbatos-kv/`, `crates/barbatos-core/src/runtime.rs` | Fixed micro-state pool + 16-tok Paged CoW full-attention KV with `ResidualQuant` INT2 (`256 KiB → 164 KiB → 128 KiB`), multi-system CoW prefix snapshots (`152K tok/s` warm reuse on Motor A), and 4-aligned ~88 MiB GPU D2D recurrent snapshots (`98K tok/s` warm reuse on Motor B). |
| **Native TIR & Zero-Restart RSI** | `crates/barbatos-tir/`, `crates/barbatos-rsi/` | In-loop TIR FSM (`python_calc`, `ctx_grep`, `ctx_lines`, `motor_consult`, `motor_delegate`), HMAC-gated Unix socket workers, and live Shadow A/B surgical MoE expert delta overlays (`X-Barbatos-Overlay`). |

### Crate Map (`7 Rust Crates + SM 12.0 CUDA Library`)

| Crate / Directory | Role |
|---|---|
| `cuda/` | Blackwell SM 12.0 C-ABI kernels (`dense_gemv`, `moe_overlay`, `inkling_ops`, `attention`, `dflash2`, `qwen4_hc`, `qwen4_gdn`, `qwen4_qsa`, `qwen4_ple`, `dual_ops`) |
| `crates/barbatos-cuda-sys` | `nvcc -arch=sm_120 -O3` build system, safe RAII `DeviceBuf` / `CudaStream` / `CudaGraphExec`, and hardware parity test suite |
| `crates/barbatos-loader` | `BASALTMF v2` (`.basalt`) SHA-256 verified container reader, Inkling BPE & Qwen4 tiktoken/chat tokenizers |
| `crates/barbatos-kv` | Split-State Paged CoW KV arena, radix prefix tree, `ResidualQuant` INT2 compaction, 3-tier GPU/RAM/NVMe mover |
| `crates/barbatos-tir` | Native in-loop TIR state machine, secret redactor, read-only/mutating gate, Unix-socket worker client |
| `crates/barbatos-rsi` | Surgical NVFP4 / Q8_0 MoE expert delta overlays with atomic promote/rollback and refcounted VRAM reclamation |
| `crates/barbatos-core` | `Inkling2Executor`, `Qwen4Executor`, `Qwen4LoopAdapterV4`, `DualMotorCoordinator`, EVOI v3, UTF-8 Byte-Trie KL-Barycenter, Plato's Key bridge |
| `crates/barbatos-server` | OpenAI-compatible Axum HTTP/SSE server (`/v1/chat/completions`, `/v1/models`, `/v1/health`, `/v1/status`, `/v1/kv/telemetry`, `/v1/rsi/overlays/*`) |
| `tools/` | `pack_qwen4_basalt.py` (BF16 → NVFP4/Q8_0 `.basalt` packer), `dual_motor_service.py`, `train_platos_key.py`, `bench_standard_frontier.py`, `bench_barbatos_speed.py` |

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

### 3. Direct GPU Generation with Open-Channel `v4` (`T=3`) Pure Recurrence

```bash
./target/release/barbatos generate \
  --model /path/to/Qwen4-35B-A3B-Base-NVFP4-q8coda.basalt \
  --qwen4-loop-adapter /path/to/qwen4-loop-v4-t3 \
  --prompt "Solve for all real x: x^3 - 6x^2 + 11x - 6 = 0" \
  --max-tokens 512 --reasoning-effort high
```

### 4. Launch Co-Resident Barbatos Twin-Reactor Server (`:8012`)

```bash
./target/release/barbatos serve \
  --model /path/to/Inkling-2-Mini.basalt \
  --peer-model /path/to/Qwen4-35B-A3B-Base-NVFP4-q8coda.basalt \
  --qwen4-loop-adapter /path/to/qwen4-loop-v4-t3 \
  --bind 127.0.0.1:8012 \
  --load-dflash2 \
  --auto-residual-compact
```

Exposes `barbatos`, `barbatos-barycenter`, `inkling2-mini`, and `qwen4-35b-a3b` (plus `dual-motor` / `dual-barycenter` aliases) over OpenAI-compatible `/v1/chat/completions`.

---

## Interactive Visuals & Deep Dives

- **[`BARBATOS-EVAL-REPORT.md`](BARBATOS-EVAL-REPORT.md)** — Full benchmark receipts, EVOI trigger telemetry, and Blackwell speed climb numbers.
- **[`DUAL-MOTOR-SPEC.md`](DUAL-MOTOR-SPEC.md)** — Mathematical & engineering specification for EVOI v3 optimal stopping, UTF-8 Byte-Trie KL-Barycenter, and Plato's Key.
- **[`barbatos-explainer.html`](barbatos-explainer.html)** — Interactive ASW-G-08 technical architecture explainer.
- **[`barbatos-animation.html`](barbatos-animation.html)** — Animated Twin-Reactor visual walkthrough.
