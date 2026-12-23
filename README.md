<p align="center">
  <img src="assets/barbatos-hero.jpg" alt="BARBATOS // ASW-G-08 MoE Inference Engine" width="100%" />
</p>

<h1 align="center">BARBATOS (<code>ASW-G-08</code>)</h1>

<p align="center">
  <strong>Native Rust + NVIDIA MoE Inference Engine</strong><br/>
  Production configuration: <code>Qwen4-35B-A3B</code> standalone on <code>:8012</code> &#183; Native Vision &#183; 32/64-Lane Scaling &#183; SPEC16 &amp; 24-Row Packed Verify &#183; Exact Rejection Sampling &#183; Native In-Loop TIR &#183; Hardware Profiles from Blackwell <code>sm_120a</code> to Ampere <code>sm_86</code>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-7_Crates-DEA584?style=for-the-badge&logo=rust&logoColor=white" alt="Rust" />
  <img src="https://img.shields.io/badge/CUDA-sm__120a_Blackwell-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA sm_120a" />
  <img src="https://img.shields.io/badge/Production-Qwen4--35B--A3B_Standalone-2B4C59?style=for-the-badge" alt="Production: Qwen4-35B-A3B standalone" />
</p>

---

**Barbatos (`ASW-G-08`)** is a ground-up **Rust + CUDA** (and macOS **Metal 3.1**) single-process, single-GPU Mixture-of-Experts inference engine with full CUDA Graphs, exact GPU `top_k/top_p/min_p` sampling, native vision, and in-loop Tool-Integrated Reasoning (TIR). Barbatos is the successor to the Basalt engine; Basalt ran on `:8011` and is now off.

## Current Production Configuration

Since 2026-12-06, Barbatos on `:8012` runs **Qwen4-35B-A3B standalone**. Inkling is not loaded, and there is no dual or peer arrangement in the running engine. The `:8010` door routes by what the engine advertises: `qwen4-35b-a3b` serves under its own name, and a request for `inkling2-mini` returns an honest error instead of being silently served by Qwen.

- **Qwen4-35B-A3B (standalone):** 40-layer hybrid **Gated DeltaNet (GDN)** (`30`) + **Query-Sparse Attention (QSA)** (`10`) + 4-stream **Hyper-Connections (HC)** (`NVFP4 + Q8_0`), VMM dynamic paged KV with `NVFP4`/`FP8` KV quantization, optional FP16 GDN recurrent state, and `0 GiB`-VRAM mmap + background-prewarmed `Q4_0` Per-Layer Embeddings (PLE).
- **32-Lane Production Pool & Opt-In 64-Lane Scaling:** Standalone mode defaults to `--max-ctx 262144` across up to `32` isolated chat lanes (`BARBATOS_QWEN4_SLOTS=32`) with pass-aware prefix and conversation checkpoints, and supports opt-in **64-lane scaling** (`BARBATOS_QWEN4_BATCH64=1` / `BARBATOS_QWEN4_SLOTS64=1`) with dedicated `batch64` HC, shared-expert, Q8/Q6 preq, and BF16 GEMM kernels.
- **Native Qwen4 Vision:** End-to-end multimodal support reading the `vision/mmproj` section (`333` BF16 tensors) from `.basalt` packs, Pillow-exact bicubic preprocessing (`crates/barbatos-core/src/qwen4/vision_preprocess.rs`), a 27-block GPU ViT vision tower (`vision.rs`), and seamless vision embedding splicing into LM prefill (`vision_splice.rs`). See [`docs/vision-design.md`](docs/vision-design.md).
- **SPEC16, 24-Row Packed Verify, Exact Rejection Sampling & 262K O(1) Prompt Lookup:** CUDA-Graphed **Adaptive Batched DFlash2** scales up to `df2_max_batch=16` (`BARBATOS_QWEN4_WIDE_SPEC_BATCH=1`, `BARBATOS_QWEN4_SPEC16=1`) plus nonuniform **24-row packed verify** (`BARBATOS_QWEN4_PACKED_VERIFY=1`, `qwen4/packed_verify/`). Speculative decoding uses **exact speculative rejection sampling** (`qwen4/rejection.rs`), penalty-aware drafting, and **262K O(1) hashed n-gram prompt lookup** (`qwen4/lookup_index.rs`).
- **Native In-Loop TIR & Parallel Tool-Call Batches:** In-loop Tier-0 tools (`python_calc`, `ctx_grep`, `ctx_lines`, `ctx_info`), parallel read-only tool-call wave execution, and HMAC-gated Unix-socket Tier-1 syscalls including read-only **`cua_inspect`**, **`sight_pointer`**, and **`sight_read_region`**.
- **Standalone Auto-Selection:** Passing a Qwen4 `.basalt` pack to `--model` without `--peer-model` automatically activates standalone mode and serves `qwen4-35b-a3b` (plus `qwen4-35b-a3b-fast`), with `--spec dflash2|none` for explicit speculation control.

## Historical / Optional: Co-Resident Twin-Reactor (Dual-Motor) Mode

The engine codebase still retains support for the historical co-resident Twin-Reactor mode (pass an Inkling pack as `--model` and a Qwen4 pack as `--peer-model`), which ran in production on a single **RTX PRO 6000 Blackwell (`96 GiB`)** until 2026-12-06. Historical Twin-Reactor specs, interactive HTML explainers, and Dec 5 dual-motor evaluation reports are preserved in git tag `archive/twin-reactor-inkling2`.

<p align="center">
  <img src="assets/barbatos-reactors.jpg" alt="Twin Ahab Reactor Architecture — Historical Co-Resident Mode" width="100%" />
</p>

---

## Blackwell `sm_120a` Kernel & Engine Highlights

| Subsystem | Source | Highlights |
|---|---|---|
| **INT8, NVFP4 & BF16 Dense GEMMs** | `cuda/src/dense_gemv.cu`, `cuda/src/qwen4_nvfp4_dense.cu` | Blackwell `sm_120a` `mma.sync.m16n8k32` (SoA & AoS `Q8_0 × Q8_1` 64×64 & `vec128` `cp.async` MMA tiles, `rows=4/N_TILES=2` lean low-batch MMA), `batch64` Q8/Q6/BF16 kernels (`rows=25..=64`), optional NVFP4 dense & LM-head kernels (`BARBATOS_QWEN4_NVFP4_DENSE=1`), 4/5-way fused GDN/QSA input projections, fused 2-launch shared expert, and Q8_0 SoA `lm_head` (`1.59 TB/s`). |
| **Native `sm_120a` NVFP4 MoE** | `cuda/src/moe_overlay.cu`, `cuda/src/moe_mxf4.cu` | Hardware `cvt.rn.f16x2.e2m1x2` + `mma.m16n8k16` & `OMMA.SF.16864` (`mxf4nvf4`) NVFP4 MoE, lean low-batch NVFP4 MoE, expert-grouped `__half2` decode/verify (`rows=2..64`), large-batch `M_TILE=128` Tensor Core MoE, and per-layer lock-free RSI overlay tables. |
| **Gated DeltaNet (GDN) + Packed/Batched Verify** | `cuda/src/qwen4_gdn.cu` | TF32 Tensor Core **Chunked Parallel WY-16/WY-32 GDN Prefill**, zero-spill 128-CTA & v-split decode recurrence, optional FP16 GDN recurrent state (`BARBATOS_QWEN4_GDN_STATE_FP16=1`), 1-launch batched GDN kernels up to 64 lanes, and packed/batched speculative verify/commit kernels with exact GPU rollback. |
| **Query-Sparse Attention (QSA) & NVFP4 KV** | `cuda/src/qwen4_qsa.cu` | **FlashDecoding Split-KV (`SPLIT_K=32`)** + parallel 1-pass sparse indexer, fused `q_prep + kv_commit + indexer_prep` (1-row, batched, multi-row, and packed variants), native **NVFP4 KV** decode/verify kernels, and **FP16 Tensor Core `mma.m16n8k16` QSA Prefill**. |
| **Native Qwen4 Vision** | `crates/barbatos-core/src/qwen4/vision*.rs`, `cuda/src/qwen4_vision.cu` | BASALTMF `vision/mmproj` BF16 weight loader, Pillow-exact bicubic image preprocessing & patchification, 27-block ViT GPU forward pass, and multimodal embedding splicing into LM prefill (`docs/vision-design.md`). |
| **Exact GPU Sampling & Rejection Sampling** | `cuda/src/device.cu`, `crates/barbatos-core/src/qwen4/rejection.rs` | CUDA-Graph-capturable `float4`-vectorized `barbatos_sample_topkp_f32` (`temperature`, `top_k`, `top_p`, `min_p`), exact speculative rejection sampling (`barbatos_spec_reject_batch_f32`), penalty-aware drafting, and fenced `sm_120a` PDL helpers. |
| **SPEC16, 24-Row Packed Verify & 262K Lookup** | `cuda/src/qwen4_dflash2.cu`, `crates/barbatos-core/src/qwen4_dflash2.rs`, `crates/barbatos-core/src/qwen4/{packed_verify,lookup_index}.rs` | Native Blackwell 5-layer GPU speculative drafter with L2-resident `32K` Qwen4 draft head, adaptive `B → K` batch scheduling up to `SPEC16` (`B=1..=16`), 24-row nonuniform packed verify graph cache, and 262K O(1) hashed n-gram prompt lookup. |
| **4-Stream HC & Zero-VRAM PLE** | `cuda/src/qwen4_hc.cu`, `cuda/src/qwen4_ple.cu`, `crates/barbatos-loader/src/basalt_mf.rs` | Strict IEEE FP32 4-stream Hyper-Connections with fused Q8_0 PDL & `batch64` kernels, zero-syscall `mmap` + background page-cache prewarmed `Q4_0` PLE table (`0 GiB` VRAM), and packed PLE gather/gate kernels. |
| **Native TIR & Zero-Restart RSI** | `crates/barbatos-tir/`, `crates/barbatos-rsi/` | In-loop TIR FSM (`python_calc`, `ctx_grep`, `ctx_lines`, `ctx_info`, `cua_inspect`, `sight_pointer`, `sight_read_region`), parallel read-only tool-call wave scheduler, HMAC-gated Unix-socket Tier-1 worker, exact KV rollback & deep-turn KV folding, and live Shadow A/B surgical MoE expert delta overlays (`X-Barbatos-Overlay`). |

### Crate Map (`7 Rust Crates + SM 12.0 CUDA / Metal 3.1 Libraries`)

| Crate / Directory | Role |
|---|---|
| `cuda/` | Blackwell SM 12.0 C-ABI kernels (`dense_gemv`, `moe_overlay`, `moe_mxf4`, `qwen4_nvfp4_dense`, `qwen4_dflash2`, `qwen4_hc`, `qwen4_gdn`, `qwen4_qsa`, `qwen4_ple`, `qwen4_vision`, `device`, plus legacy `inkling_ops`/`attention`/`dflash2`/`dual_ops`) |
| `metal/` | Apple Silicon Metal 3.1 GPU backend for standalone `Qwen4-35B-A3B` (`NVFP4 + Q8_0` coda + sparse mmap expert slabs + 12-kernel DFlash2) |
| `crates/barbatos-cuda-sys` | `nvcc` / `clang++` build system, safe RAII `DeviceBuf` / `PagedDeviceBuf` / `CudaStream` / `CudaGraphExec`, and GPU hardware parity test suite |
| `crates/barbatos-loader` | `BASALTMF v2` (`.basalt`) SHA-256 verified container reader (including `vision/mmproj` and `ple` sections), Qwen4 tiktoken/chat & Inkling BPE tokenizers |
| `crates/barbatos-kv` | Split-State Paged CoW KV arena, radix prefix tree, `ResidualQuant` INT2 compaction, 3-tier GPU/RAM/NVMe mover |
| `crates/barbatos-tir` | Native in-loop TIR state machine, parallel tool-call wave planner, secret redactor, read-only/mutating gate (`cua_inspect`, `sight_pointer`, `sight_read_region`), Unix-socket worker client |
| `crates/barbatos-rsi` | Surgical NVFP4 / Q8_0 MoE expert delta overlays with atomic promote/rollback and refcounted VRAM reclamation |
| `crates/barbatos-core` | `Qwen4Executor`, `Qwen4PeerRuntime`, `Qwen4VisionTower`, `Qwen4Dflash2`, packed verify, exact rejection sampling, 262K O(1) lookup index, plus retained `Inkling2Executor` & `DualMotorCoordinator` |
| `crates/barbatos-server` | OpenAI-compatible Axum HTTP/SSE server (`/v1/chat/completions`, `/v1/models`, `/health`, `/v1/status`, `/v1/telemetry`, `/v1/kv/telemetry`, `/v1/rsi/overlays/*`) |
| `tools/` | `pack_qwen4_basalt.py` (BF16 → NVFP4/Q8_0 `.basalt` packer), `merge_qwen4_lora_basalt.py`, `barbatos_install.py`, `barbatos_tune.py`, `barbatos_receipt.py`, `qwen4_quant_cuda.cu`, `vision-parity/` |
| `deploy/` | Standalone Qwen4 systemd unit (`barbatos.service`), launcher (`barbatos-start.sh`), and live drift verifier (`verify-live.sh`) |

---

## Hardware Profiles & Receipts

Barbatos ships a hardware profile system (`profiles/`, loaded with `--profile` / `--profile-id`) that carries per-GPU runtime priors and configuration, including the TurboFit ceiling handoff, alongside machine-readable benchmark receipts in `receipts/`:

- `profiles/hardware-profile.schema.v1.json` (JSON Schema v1)
- `profiles/initial-priors.v1.json` (initial priors registry)
- `profiles/sm86-rtx3050-6g-bonsai.v1.json` (Ampere `sm_86`, RTX 3050 6 GB, MOD-38)
- `profiles/sm86-rtx3080-10g-qwen4-v1.json` (Ampere `sm_86`, RTX 3080 10 GB, Qwen4 partial expert residency proof lane, MOD-83)
- `receipts/sm120-rtxpro6000-qwen4-c12-2026-12-08.json` (Blackwell `sm_120` RTX PRO 6000 96 GiB standalone Qwen4 C=12 receipt)

The production target remains Blackwell `sm_120a` on the RTX PRO 6000 (96 GiB).

---

## Apple Silicon Metal Backend (On Main)

- **macOS Metal backend (`metal/`, profile `apple-m4pro-24g-barbatos-metal-v1`):** Native Metal 3.1 GPU backend for standalone `Qwen4-35B-A3B` (`NVFP4` + `Q8_0` coda + sparse mmap expert slabs), with dual strict-FP32 (`MTLMathModeSafe`) and fast-math (`MTLMathModeFast`) shader libraries, expert-grouped `simdgroup_float8x8` MoE prefill, `64×64` / `8×64` `simdgroup_float8x8` dense GEMM, 8-warp-parallel QSA sparse indexing, and full 12-kernel **Qwen4 DFlash2** speculative drafting support (`19/19` Metal GPU parity tests passing on Apple M4 Pro). Legacy Inkling / dual-motor Metal paths remain stubs in `metal/src/stubs.mm`.

---

## Quickstart

### 1. Build & Run Unit Tests

```bash
cargo test --locked --workspace --lib
cargo build --release -p barbatos-server
```

`scripts/check_release.py` checks a running Glimmer engine for mistakes that no error message shows, such as
wrong answers behind a partly cached text. Run it on every new release before it takes traffic.

### 2. Pack a BF16 `Qwen4-35B-A3B` Checkpoint into `.basalt` (NVFP4 + Q8_0 Coda)

```bash
python3 tools/pack_qwen4_basalt.py \
  --model-dir /path/to/Qwen4-35B-A3B-BF16 \
  --no-gen4 \
  --name Qwen4-35B-A3B-Base-NVFP4-q8coda \
  --out /path/to/Qwen4-35B-A3B-Base-NVFP4-q8coda.basalt
```

### 3. Direct GPU Generation with Qwen4 + DFlash2

```bash
./target/release/barbatos generate \
  --model /path/to/Qwen4-35B-A3B-Obliterated-NVFP4-q8coda.basalt \
  --qwen4-dflash2 /path/to/Qwen4-35B-A3B-Dflash2 \
  --prompt "Solve for all real x: x^3 - 6x^2 + 11x - 6 = 0" \
  --max-tokens 512 --reasoning-effort high
```

### 4. Launch the Production Server: Qwen4 Standalone (`:8012`)

```bash
./target/release/barbatos serve \
  --model /path/to/Qwen4-35B-A3B-Obliterated-NVFP4-q8coda.basalt \
  --qwen4-dflash2 /path/to/Qwen4-35B-A3B-Dflash2
```

Standalone mode is selected automatically when the `--model` pack is a Qwen4 pack and `--peer-model` is omitted. Defaults: `--bind 127.0.0.1:8012` and `--max-ctx 262144`. Exposes `qwen4-35b-a3b` (plus `qwen4-35b-a3b-fast`) over OpenAI-compatible `/v1/chat/completions`, including multimodal image inputs. Use `deploy/barbatos.service` + `deploy/barbatos-start.sh` for systemd deployment and `deploy/verify-live.sh` to verify live health and drift.

---

## Documentation

- [`docs/vision-design.md`](docs/vision-design.md) — Native Qwen4 vision inventory, tensor layout, and architecture specification (shipped).
- [`docs/INSTALLER-TURBOFIT-INTEGRATION.md`](docs/INSTALLER-TURBOFIT-INTEGRATION.md) — Hardware profile, TurboFit ceiling handoff, and installer integration guide.
- Historical Twin-Reactor specs, interactive HTML explainers, and Dec 5 dual-motor evaluation reports are archived in git tag `archive/twin-reactor-inkling2`.

## Credits

Barbatos is built by Jeffrey A. Watts of Onyx Intelligence Systems LLC. TurboFit, the model fit and authentication tooling used with this engine, was built by Christopher Hardwick. Jeffrey A. Watts is a contributor to TurboFit. Modesty, the personal agent that runs on this engine, is built by Jeffrey A. Watts with Nicho and Glizzy.
