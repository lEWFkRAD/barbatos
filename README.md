# Kiln — Clean-Slate Looped MoE + Native TIR + Surgical RSI Inference Engine

**Kiln** is a ground-up **Rust + SM 12.0 CUDA 13.0** inference engine built specifically for **Looped MoE Transformers** (`Inkling 2 Mini`), **Split-State Paged CoW KV with Cross-Loop ResidualQuant Compression**, **Native In-Loop Tool-Integrated Reasoning (TIR)**, and **Zero-Restart Surgical MoE RSI Expert Overlays**, while serving as a drop-in `:8010` / `:8012` backend for **Modesty**.

## Architecture (`7 Rust Crates + SM120 CUDA Kernel Library`)

| Component | Path | Responsibility |
|---|---|---|
| **CUDA Kernels** | `cuda/src/*.cu` | Blackwell SM 12.0 C-ABI kernels: `device.cu`, `dense_gemv.cu` (Q8_0/BF16/F32/embed), `inkling_ops.cu` (`attnres_mix`, gated loop controllers `ctrl_pair_norm`/`ctrl_blend`, 4-tap short-conv, logit softcap), `attention.cu` (SWA ring + Paged 16-tok Full Attention + fused Randomized Walsh-Hadamard ResidualQuant INT2 compaction/decode), `moe_overlay.cu` (sigmoid top-8 router + per-layer overlay pointer-table NVFP4/Q8_0 MoE dispatch). |
| **`kiln-cuda-sys`** | `crates/kiln-cuda-sys/` | `build.rs` invoking `nvcc -arch=sm_120 -O3` + safe RAII `CudaStream`, `DeviceBuf`, `PinnedBuf`, and FFI wrappers. |
| **`kiln-loader`** | `crates/kiln-loader/` | Pluggable `ModelPack` trait, byte-exact `BASALTMF` v2 (`.basalt`) container reader with SHA-256 verification, GPT-2 byte-level BPE tokenizer, and Inkling 2 chat template renderer. |
| **`kiln-kv`** | `crates/kiln-kv/` | Split-State Paged CoW KV Manager: fixed ~100 MiB/slot Micro-State Pool (40 SWA rings + 4 conv rings) + 16-tok Paged CoW Full-Attention KV (8 full visits: `256 KiB Fp8Exact -> 164 KiB LoopResidualInt2 -> 128 KiB LoopAnchorShared`) + Radix Prefix Tree + 3-tier GPU/RAM/NVMe (`4 KiB`-aligned) mover. |
| **`kiln-tir`** | `crates/kiln-tir/` | Native in-loop TIR FSM, triple-locked loopback/HMAC security gate, read-only vs. mutating classifier, secret redactor, native Tier-0 (`ctx_grep`/`ctx_lines`/`tax_lookup`/`python_calc`), async `0600` Unix-socket `tir_worker.py` client, and Modesty `TirEventParser` telemetry markers. |
| **`kiln-rsi`** | `crates/kiln-rsi/` | Zero-restart Surgical MoE Expert Delta Overlay Engine: exact Inkling 2 NVFP4 (`4,478,992` B) & Q8_0 (`8,460,288` B) quantizers, `KILNRSI1` & `manifest.json` bundle loaders, lock-free `[24][128]` GPU pointer table overlays, live Shadow A/B routing (`X-Kiln-Overlay`), atomic promote/rollback, and refcounted VRAM reclamation. |
| **`kiln-core`** | `crates/kiln-core/` | 48-visit `Inkling2Executor`, `Dflash2Weights` loader, `CorpusNgramDrafter`, `LoopScheduleMode`, and unified `KilnEngine` runtime. |
| **`kiln-server`** | `crates/kiln-server/` | Drop-in Modesty/OpenAI Axum HTTP/SSE server (`/v1/health`, `/v1/status`, `/v1/models`, `/v1/chat/completions`, `/v1/kv/telemetry`, `/v1/rsi/overlays/*`) + `kiln inspect|generate|serve` CLI. |

## Quickstart

```bash
# Build & test (offline, 60/60 workspace tests)
cargo test --offline --workspace
cargo build --offline --release -p kiln-server

# Inspect a live BASALTMF v2 pack & Blackwell GPU
./target/release/kiln inspect --model /path/to/Inkling-2-Mini.basalt

# Run direct GPU generation (with optional Cross-Loop ResidualQuant INT2)
./target/release/kiln generate --model /path/to/Inkling-2-Mini.basalt \
  --prompt "Compute 17 * 23 + 19 step by step." --reasoning-effort low --residual-compact

# Serve on staging port :8012 (Modesty drop-in + live RSI + TIR)
./target/release/kiln serve --model /path/to/Inkling-2-Mini.basalt \
  --bind 127.0.0.1:8012 --load-dflash2 --auto-residual-compact

# Run 5-part live Blackwell GPU E2E verification suite
python3 scripts/verify_e2e_live.py
```
