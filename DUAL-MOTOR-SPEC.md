# Barbatos Twin-Reactor — Mathematical & Engineering Specification

**Status:** Active Takeover Specification (2026-12-04)  
**Target Engine:** `/home/jeffrey-watts/barbatos` (Rust + SM 12.0 CUDA)  
**Target Hardware:** Single NVIDIA RTX PRO 6000 Blackwell (`95.59 GiB` VRAM, `sm_120a`), `62 GiB` host RAM, `1.8 TB` Gen4 NVMe  
**Motors:**
- **Motor A (Default Driver):** Inkling 2 Mini (`24L`, looped `[6,18)×3` → 48 visits, `H=2304`, 128 experts top-8, `nvfp4+q8coda` + DFlash2)
- **Motor B (Specialist / Co-Reasoner):** Looped Qwen4-35B-A3B (`40L` = 30 GDN + 10 QSA, looped `[16,24)×2`, `α=0.35`, `blend=exit` → 48 visits, `H=2048`, 256 experts top-8, `nvfp4+q8coda` + MTP + offloaded NVFP4 PLE + Gen-4 BF16 loop-control weights)

---

## 1. Non-Negotiable Constraints & Safety Invariants

1. **Zero Production Disruption:** Live Inkling (`inkling-basalt-pinned.service` `:8011`, `basalt-door-8010.service` `:8010`) and live Looped Qwen4 (`qwen4-35b.service` `:8013`/`:8015`) remain untouched until every parity, speed, and blind-eval gate passes on staging `:8012` (`barbatos.service`).
2. **Preserve Existing Builds:** Never delete existing GGUF builds without explicit approval.
3. **No Weight Merging / No Brute-Force Double Decoding:** Both models stay intact in their own native spaces; coupling is sparse, event-driven, and mathematically justified by Expected Value of Information (EVOI).
4. **Honest Gating:** Every milestone requires deterministic numeric parity and blind held-out wins (never promote on regressions; report losses transparently). Production Inkling cutover rules from `CLIMB-PREFILL-BRIEF.md` (`76/76` tests, TTFT `≤ 0.65s`, decode `≥ 270 t/s`) remain binding.

---

## 2. Exact Hardware Memory & Disk Budgets

### 2.1 VRAM Budget on RTX PRO 6000 Blackwell (`95.59 GiB`)

**Critical Barbatos Fix Identified (`barbatos-core/src/executor.rs:42-77`):**
`SlotMicroGpu::alloc` currently sets `swa_cap = (1024 + MAX_EXEC_ROWS=3584).next_power_of_two() = 8192`, costing `659.5 MiB/slot` (`12.88 GiB` for 20 slots). Decoupling `swa_cap` from prefill chunk size to `2048` (`179.5 MiB/slot`) reclaims **9.37 GiB VRAM** with zero accuracy change (SWA window is 1024).

| Component | Allocation | VRAM (GiB) | Notes |
|---|---:|---:|---|
| Host fixed (Onyx sidecar + Desktop/CUDA ctx) | Fixed | **8.00** | Leaves `87.59 GiB` for Barbatos |
| **Motor A — Inkling 2 Mini** | | **24.64** | |
| • Weights (`nvfp4+q8coda`, DFlash2, scratch) | Static | 19.12 | Existing live `.basalt` |
| • Full-Attn Paged KV (196K tokens, FP8 + Res2) | Paged Arena | 3.42 | 8 full visits |
| • 12 Micro-state slots (`swa_cap=2048` + conv) | Fixed/slot | 2.10 | Down from 12.88 GiB |
| **Motor B — Looped Qwen4-35B-A3B** | | **27.72** | |
| • Routed experts (`L0..35` NVFP4, `L36..39` Q8_0) | Static | 18.38 | 256 exp/L, `2048×512` |
| • Dense Q8_0 (GDN, QSA, shared exp) + BF16 HC/router | Static | 1.78 | Includes Gen-4 BF16 controls |
| • Token embedding + LM head (BF16, `248,320×2048`) | Static | 1.89 | Untied |
| • MTP draft layer (`mtp.layers.0`, NVFP4+Q8) | Static | 0.51 | Speculative draft |
| • Offloaded PLE staging + hot-row cache | Pinned/VRAM | 0.05 | 10.74 GiB table stays on NVMe |
| • Activation scratch + CUDA graphs | Workspace | 0.60 | Dual-stream safe |
| • QSA Paged KV + Indexer K-cache (256K FP8) | Paged Arena | 3.38 | 12 full visits (10 + 2 looped) |
| • 16 GDN recurrent + conv slots (`36` linear visits) | Fixed/slot | 1.18 | `36×32×128×128×2B` + conv |
| **Coupling, RSI Overlays & L3 Bridge** | Shared | **0.55** | Semaphores, top-K buffers, `W_AB/W_BA` |
| **Total Dual-Resident VRAM** | | **60.91** | **`34.68 GiB` FREE headroom** |

*(Loading BOTH vision encoders simultaneously adds only `1.44 GiB`, leaving `33.24 GiB` free.)*

### 2.2 PLE N-Gram Table Offloading Architecture (`0 GiB` VRAM)

Qwen4's Per-Layer N-Gram Embedding (`ple_layer_ids = [2]` → 0-indexed **Layer 1**) has `128 shards × [1,250,028, 128] = 160,003,584 rows × 128 dims` (`20.48B` params = `40.96 GB` BF16).

- **Storage format in `.basalt` `ple` section:** Quantized **4-bit per-row NVFP4/Q4_0** (`72 B/row` = 4 blocks of 32 dims × 18 B in Q4_0, or 2 blocks of 64 dims × 36 B + 4 B FP32 row scale = `76 B/row` in NVFP4). At `72 B/row` (Q4_0, exact ggml type 2, trivial 10-cycle CPU SIMD dequant!) or `76 B/row` (NVFP4), total table size is **`10.73–11.33 GiB`** on NVMe (matching the live GGUF's `11.5 GB` 4-bit table that won our overnight blind evals!).
- **Why Q4_0 (`72 B/row`, `10.73 GiB`) is mathematically optimal for offloaded CPU-gather PLE:**
  - Each 128-dim row is 4 independent 32-element blocks (`f16 scale + 16 nibble bytes = 18 B`, 4 × 18 = `72 B` exact).
  - Row byte offset is pure `row_idx * 72` — zero index indirection, single `pread` per head!
  - Per token, Qwen4 hashes `(tok[t], tok[t-1], tok[t-2])` into **16 row indices** (`16 × 72 B = 1,152 B` total per token!).
  - **100% Latency Hiding:** Because the 16 row indices depend **only on token IDs** (known before Layer 0 starts!), Barbatos issues the 16 `pread` + AVX2 dequant calls on a dedicated CPU thread **in parallel with Layer 0 GPU execution** (`~150 µs` on GPU vs `~25–40 µs` NVMe/page-cache gather). By the time Layer 0 finishes, the `16 × 128 × BF16 = 4 KiB` gathered vector is already in pinned host memory and DMA-copied asynchronously onto the Layer 1 stream.
  - **Zero host RAM pressure:** The `10.73 GiB` section is read via `pread` (or `mmap` with `MADV_RANDOM`), letting the Linux page cache hold hot n-grams in spare RAM (`25 GiB` available) without ever locking memory or risking OOM.

### 2.3 Disk Budget (`/dev/nvme0n1p3`)

- After the completed `114 GB` BF16 `Qwen/Qwen4-35B-A3B` download: **`~64 GiB` free** on NVMe.
- **Comprehensive v1 `.basalt` pack size:** **`~34.2 GiB`**:
  - `experts` (L0..35 NVFP4 + L36..39 Q8_0): `18.38 GiB`
  - `gguf` (Q8_0 dense + BF16 embed/head/HC/router + F32 norms + Gen-4 loop controls + MTP): `4.25 GiB`
  - `ple` (Q4_0 offloaded n-gram table, `160,003,584 × 72 B`): `10.73 GiB`
  - `vision/mmproj` (BF16/F32 Qwen4 vision tower, lazy-loaded): `0.84 GiB`
  - `tokenizer/*`, `meta`, `experts.layout`: `0.03 GiB`
- Leaves **`~30 GiB` free** on NVMe immediately without deleting any GGUF build.

---

## 3. `BASALTMF v2` Pack Schema for `qwen4_moe`

Every section is `2 MiB`-aligned with SHA-256 verification in the 64-byte header + 128-byte TOC entries, fully compatible with `barbatos-loader/src/basalt_mf.rs`:

| Section Name | Format / Contents | Loaded At |
|---|---|---|
| `meta` | JSON (`arch: "qwen4_moe"`, `gguf_kv`, `tensors`, `loop_schedule`, `ple_layout`, `gen4_overlay`) | Startup |
| `experts` | 40 layers × 256 experts, contiguous `[gate \| up \| down]` (`L0..35` NVFP4 type 40 + 16B FP32 tail; `L36..39` Q8_0 type 8) | Startup → VRAM |
| `experts.layout` | `layer gu_type d_type section_offset blob_bytes` (40 lines) | Startup |
| `gguf` | All non-expert text tensors in Basalt/GGUF canonical names + `mtp.*` | Startup → VRAM |
| `ple` | Raw flat `160,003,584 × 72 B` Q4_0 n-gram rows (`shard_0..127` concatenated in order) | **Lazy NVMe (`pread`)** |
| `vision/mmproj` | Vision tower tensors (`model.visual.*` BF16/F32) | **Lazy on demand** |
| `tokenizer/tiktoken.model` | Native Qwen4 tiktoken BPE ranks (248,044 base tokens) | Startup |
| `tokenizer/tokenizer.json` | HF compat BPE JSON (cross-validation + fallback) | Startup |
| `tokenizer/tokenizer_config.json` | Special token map (`248044..248319`) | Startup |
| `tokenizer/chat_template.jinja` | Qwen4 ChatML / `<think>` / XML tool-call template | Startup |

### 3.1 Exact Weight Transforms & Gen-4 Looped Baking

1. **Gen-4 Looped Control Weights (`best_controls_gen4.pt`):** Overlaid onto BF16 source tensors **before** quantization/reordering for all 72 keys across layers `16..23`:
   - `attn_hyper_connection.{input_mix_weight_down, input_mix_weight_up, block_inject_weight}` → BF16
   - `mlp_hyper_connection.{input_mix_weight_down, input_mix_weight_up, block_inject_weight}` → BF16
   - `mlp.gate`, `mlp.shared_expert_gate` → BF16
   - `linear_attn.out_proj` (L16,17,18,20,21,22) → GDN `vcols` reorder → Q8_0
   - `self_attn.o_proj` (L19,23) → Q8_0
2. **Runtime Loop Schedule Metadata (`meta.gguf_kv`):**
   - `qwen4_moe.loop.start = 16`, `qwen4_moe.loop.end = 24`, `qwen4_moe.loop.count = 2`, `qwen4_moe.loop.alpha = 0.35`, `qwen4_moe.loop.blend = "exit"`.
   - Engine dynamically executes `passes ∈ {1, 2, 3}` (default `2` with exit blend `H_out = (1 - α) H_pass0 + α H_pass1`, where `H ∈ ℝ^{4×2048}` is the 4-stream HC state).
3. **7 Mandatory Qwen4 Correctness Rules (Verified Against Basalt `qwen4exp`):**
   - **GDN V-head reorder (`16K / 32V`, `v_per_k = 2`):** `src_v = (j % 16) * 2 + (j // 16)` applied to `attn_qkv` (V rows `4096..8192`), `ssm_conv1d` (V channels `4096..8192`), `attn_gate` (all 32 V-head blocks), `ssm_out` (columns), `ssm_a` (`-exp(A_log)` in f64→f32), `ssm_dt.bias`, `ssm_alpha`, `ssm_beta`.
   - **RMSNorm `+1` Offset Folding:** Fold `w + 1.0` in F32 for `hc_*_norm`, `ple_norm_*`, `attn_{q,k}_norm`, `indexer.{q,k}_norm`, `output_hc_norm`. **NEVER add `+1` to `linear_attn.norm.weight` (`ssm_norm.weight`)!**
   - **PLE Conv1D Input:** Dilated causal conv1d (`k=4, d=3`, history depth `9`) consumes `grouped_norm(gated, ple_norm_conv)`, never raw `gated`.
   - **QSA `attn_q` Layout & Gates:** Per-head contiguous `[q (256) | gate (256)]`; both QSA output gate and GDN `z` gate use **sigmoid** (not SiLU).
   - **QSA Sparse Indexer:** Pools 4 **raw** (unnormed, unrotated) keys by mean → RMSNorm → NEOX RoPE at block's first cell `b*4` (`n_rot=64`, `θ=1e7`); score = `∑_{h=0}^3 ReLU(q_h · k_b) + 1e9` on tail blocks; selects top-`2048` tokens (exact full-attention when `seq_len ≤ 2048`).
   - **MoE Router Precision:** `ffn_gate_inp` consumes BF16/FP32 activations (never Q8/FP16); uses **softmax top-8** (renormalized over top-8), un-softcapped SwiGLU `silu(gate) * up`, plus 1D sigmoid-gated shared expert.
   - **CUDA Compilation Precision:** Compile `qwen4_hc.cu` (4-stream hyper-connection gated residual) **without** `--use_fast_math`; compile `qwen4_gdn.cu`, `qwen4_qsa.cu`, `qwen4_ple.cu`, `moe_overlay.cu` with `--use_fast_math` on `sm_120a`.

---

## 4. Mathematical Framework for Dual-Motor Coupling

Rather than brute-force running both models on every token, Barbatos Twin-Reactor implements a **3-tier mathematically principled hierarchy** where compute is spent strictly when marginal expected value exceeds marginal latency cost.

### 4.1 Level 1 — Value-of-Information (EVOI) Optimal Stopping & TIR Bus

At decode step $t$ of the driver motor (Motor A = Inkling 2 Mini), let $p_A(\cdot \mid x_{<t})$ be Motor A's top-$K$ ($K=64$) next-token distribution (computed in `<2 µs` via warp-bitonic `barbatos_topk_logits_f32`), with Shannon entropy $H_t = -\sum_{i=1}^K p_i \log p_i$, top-2 margin $m_t = p_{(1)} - p_{(2)}$, and loop-pass divergence $D_t = \mathrm{JS}(p_A^{(\text{pass } 2)} \,\|\, p_A^{(\text{pass } 3)})$ (available for free from Inkling's existing looped forward pass!).

Define Motor A's calibrated epistemic uncertainty score:
$$u_t = w_H \cdot \frac{H_t}{\log K} + w_m \cdot (1 - m_t) + w_D \cdot \frac{D_t}{\log 2} \in [0, 1]$$

A cross-motor intervention $a \in \{\text{none}, \text{byte\_barycenter}, \text{motor\_consult}, \text{motor\_delegate}\}$ has expected value of information:
$$\mathrm{EVOI}(a \mid u_t) = \Delta P_{\text{correct}}(a \mid u_t) \cdot V_{\text{task}} - \lambda_{\text{lat}} \cdot \tau(a)$$
where $\tau(\text{none}) = 0$, $\tau(\text{byte\_barycenter}) \approx 4\text{ ms}$ (1 step of Motor B), $\tau(\text{motor\_consult}) \approx 180\text{ ms}$, and $\tau(\text{motor\_delegate}) \approx 900\text{ ms}$.

To prevent oscillation ("thrashing") at decision boundaries, EVOI uses **Schmitt-trigger hysteresis + cooldown**:
- Trigger threshold $\theta_{\text{hi}}$, release threshold $\theta_{\text{lo}} < \theta_{\text{hi}}$, minimum cooldown $C_{\min}$ tokens between consultations.
- **Result:** On confident tokens ($u_t < \theta_{\text{lo}}$, ~85–92% of tokens), Motor A runs at full native `270+ t/s` with **zero** Motor B compute.

### 4.2 Level 1B — `<8 µs` Precision-Weighted UTF-8 Byte-Trie KL-Barycenter

Because Inkling (`V_A = 200,058`) and Qwen4 (`V_B = 248,320`) have **disjoint vocabularies**, token-level logit averaging is undefined. The mathematically exact cross-tokenizer fusion is the **Precision-Weighted KL-Barycenter (Product of Experts) in UTF-8 Byte Space**:

1. Each motor projects its top-$K$ ($K=64$) token probabilities onto a shared **sparse UTF-8 byte-prefix trie** (preallocated fixed arena of `512` nodes → **zero heap allocations**, `<8 µs` on CPU):
   $$q_m(b_1 \dots b_r) = \sum_{v \in \mathrm{TopK}_m : \mathrm{bytes}(v) \text{ starts with } b_1 \dots b_r} p_m(v)$$
2. Compute **inverse-entropy (precision) weights** so the more confident motor dominates locally:
   $$\pi_m = \frac{1 / (H_m + \epsilon)}{\sum_{j \in \{A, B\}} 1 / (H_j + \epsilon)}, \qquad \pi_A + \pi_B = 1$$
3. At each byte depth $r$ along the trie, form the exact **KL-barycenter** minimizing $\sum_m \pi_m D_{\mathrm{KL}}(q^* \,\|\, q_m)$:
   $$q^*(b_r \mid b_{<r}) \propto q_A(b_r \mid b_{<r})^{\pi_A} \cdot q_B(b_r \mid b_{<r})^{\pi_B}$$
   (with Laplace floor $\varepsilon = 10^{-6}$ on single-motor support so valid multi-byte continuations are never zeroed out).
4. Commit the shortest complete UTF-8 scalar sequence (or longest common valid token prefix) and advance both KV caches identically via byte-exact re-tokenization of the committed string.
5. **Theorem (Zero-Cost Collapse Prevention):** When Motor A is sharp ($H_A \to 0$) and Motor B is flat ($H_B \gg 0$), $\pi_A \to 1$ automatically; when both are uncertain with different hypotheses, $q^*$ amplifies their **shared semantic intersection** in byte space.

### 4.3 Level 1C — Deadlock-Free Bipartite Depth-1 TIR Bus & 3-Pool Token Accounting

Inside `barbatos-tir/src/fsm.rs` and `barbatos-core/src/dual_motor.rs`:
- **New TIR tools:** `motor_consult(query, budget_tokens)` (short verification/second-opinion) and `motor_delegate(subproblem, budget_tokens)` (deep symbolic/math solve by Looped Qwen4).
- **Deadlock Freedom (Proof by Bipartite Acyclicity):**
  1. Partition each motor's execution slots into disjoint semaphores: `external_slot_semaphore` (HTTP/client requests) and `callee_slot_semaphore` (inter-motor TIR calls, strictly reserved `2` slots per motor).
  2. Enforce strict **depth-1 DAG** (`call_depth < 1`): a callee servicing `motor_consult` / `motor_delegate` has cross-motor tools masked out of its TIR FSM.
  3. Because the wait-for graph is strictly directed from `external_slots → callee_slots` with maximum path length 1, **circular wait is impossible by construction** (no livelock, no slot starvation).
- **Pause-and-Wait with `DecodePauseGuard`:** Caller's KV/GDN slot stays pinned in VRAM (zero recompute on resume!) while callee runs; RAII guard guarantees slot release even on cancellation/timeout.
- **3-Pool Token Budget (`ThreePoolTokenBudget`):**
  1. `caller_reasoning_pool`: Caller's `<think>` tokens before consult.
  2. `inter_motor_payload_pool`: Callee's generation tokens (hard-capped per call).
  3. `guaranteed_answer_floor`: Reserved tail tokens (`≥ 256`) that **cannot** be consumed by inter-motor calls, guaranteeing the driver always finishes its final answer cleanly.
- **Version-Pinned Paired Journal (`RequestJournalEntry`):** Every `motor_consult` / `motor_delegate` records `(pack_sha256_A, pack_sha256_B, prompt_hash, hidden_state_A_2304, hidden_state_B_2048, logits_topk_A, logits_topk_B, outcome_verified)` — providing clean, version-consistent training pairs for Level 3!

### 4.4 Level 2 — Pass-Boundary Structured Handoff & Adaptive Loop Coupling

Both Inkling (`[6,18)×3`) and Looped Qwen4 (`[16,24)×2`) are **looped architectures** whose intermediate pass states expose an internal self-consistency signal:
$$\delta_{\text{loop}}(m) = \frac{\|h_m^{(\text{pass } p)} - h_m^{(\text{pass } p-1)}\|_2}{\|h_m^{(\text{pass } p-1)}\|_2 + \epsilon}$$
When Motor A's loop fails to contract ($\delta_{\text{loop}}(A) > \tau_{\text{div}}$) across consecutive reasoning steps, it emits a compact typed JSON handoff packet (`{goal, partial_state, verified_facts, open_subquestion, budget}`) to Motor B (`Qwen4` at `passes=2` or `3`), and injects Motor B's verified lemma back into Motor A's context stream before Motor A continues.

### 4.5 Level 3 — Gated Isometric Plato's Key (`2304 ↔ 2048`) (Research Track, Gated on L1/L2)

Trained strictly offline on **version-pinned L1 paired journals** (never online weight mutation):
- Fit orthogonal Procrustes / Stiefel-constrained linear maps $W_{A\to B} \in \mathbb{R}^{2048 \times 2304}$, $W_{B\to A} \in \mathbb{R}^{2304 \times 2048}$ ($W^\top W = I$) via SVD on whitened paired residual states.
- **Diversity-Preserving Zero-Init Injection Gate:**
  $$g(h_A, \tilde{h}_B) = g_{\max} \cdot \sigma\!\left(v^\top [h_A; \tilde{h}_B] + b_g\right) \cdot \left(1 - \lambda_{\text{div}} \max(0, \cos(h_A, \tilde{h}_B))^2\right)$$
  with $b_g = -6.0$ (exact identity at init), $g_{\max} = 0.25$, and diversity damping factor $1 - \lambda_{\text{div}} \max(0, \cos)^2$ so the bridge injects **orthogonal complementary information** rather than redundant agreement (preventing homogenization / mode collapse!).
- **Injection Points:** Into Qwen4's 4th hyper-connection stream (`hc_stream[3]`) at loop entry `L16`, and into Inkling's `BUF_BANKOUT` at loop entry `L6`.
- **Promotion Gate:** Must preserve productive disagreement rate and beat L1+L2 Dual-Motor on blind held-out `gpqa_diamond_50` + `blind_dsr_hard_64` with zero regression on `aime2025_30`.

---

## 5. Ordered Milestone Plan & Exit Gates

| Milestone | Scope | Concrete Exit Gate |
|---|---|---|
| **M1 — Comprehensive Qwen4 `.basalt` Packer** | `tools/pack_qwen4_basalt.py` + Blackwell `fp4q_cuda.so`: converts BF16 `Qwen/Qwen4-35B-A3B` + Gen-4 BF16 loop controls → `34.2 GiB` `BASALTMF v2` (`nvfp4+q8coda`, Q8 dense, BF16 emb/head, MTP, offloaded Q4_0 PLE, lazy vision, native `tiktoken.model`). | All section SHA-256 pass; exact tensor count/shape audit; NVMe headroom `≥ 25 GiB`. |
| **M2 — Qwen4 Loader, Tokenizer & SM 12.0 Kernels** | `barbatos-loader` (`ModelArch::Qwen4Moe`, `Qwen4Tokenizer` w/ exact `tiktoken.model` + Qwen4 chat/tool template, lazy PLE `pread` slice reader); `barbatos-cuda-sys` (`moe_overlay.cu` 256-exp + softmax + un-softcapped SwiGLU, `qwen4_gdn.cu`, `qwen4_hc.cu` w/o `--use_fast_math`, `qwen4_qsa.cu`, `qwen4_ple.cu`, `barbatos_topk_logits_f32`); `barbatos-kv` (parameterized page size, CoW partial-page D2D fix, `SlotStateGpu::Qwen4`, Inkling `swa_cap=2048` fix). | `cargo test --release --workspace` passes; `Qwen4Tokenizer` 100% bit-exact vs `tokenization_qwen4.py` on 1,000 multilingual/code/tool strings; zero regression on Inkling tests. |
| **M3 — Qwen4 Executor & Numeric Parity** | `Qwen4Executor` in `barbatos-core` with runtime `[16,24)×2, α=0.35, blend=exit` loop + async Layer-0-overlapped PLE prefetch; generalize `BarbatosEngine` over `ModelExecutor::{Inkling2, Qwen4}`. | Greedy token & top-1 logit parity vs live `:8015` `llama-server` on `eval_loop_ab.py` prompts; Inkling staging scorecard (`76/76`, TTFT `≤ 0.65s`, decode `≥ 270 t/s`) passes cleanly. |
| **M4 — Dual-Motor Residency + L1/L2 Coupling** | `DualMotorCoordinator` (`external`/`callee` semaphores, `DecodePauseGuard`, `ThreePoolTokenBudget`, version-pinned journal); `barbatos-tir` `motor_consult` / `motor_delegate`; `barbatos-core/src/coupling/{evoi, byte_barycenter, handoff}.rs`. | Dual-resident VRAM `≤ 63 GiB` on staging `:8012`; `<8 µs` byte-barycenter bench; 0 deadlocks under 16-way concurrent stress; 3-way blind eval proves Dual-Motor beats the stronger single motor with full token/loop-pass cost ledger. |
| **M5 — Level 3 Plato's Key (Gated Research)** | Offline orthogonal Procrustes + diversity-preserving gate trained on L1 paired journals; inject into `hc_stream[3]` / `BUF_BANKOUT`. | Blind held-out GPQA + DSR-Hard win over L1+L2 Dual-Motor without losing productive disagreement. |
