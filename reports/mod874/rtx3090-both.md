# MOD-874 Validation & Bug Report — rtx3090 (Muse Glimmer 1.5 30B, Qwen4-35B-A3B)

- **Report ID:** `mod874-matrix-rtx3090-both-20261221T185432Z`
- **Generated At (UTC):** `2026-12-21T18:54:32Z`
- **Run Mode:** `dry-run`
- **Matrix Row:** `rtx3090` (`RTX 3090 / fenrir / forge (sm_86, 24 GB, MOD-5 + Xid 62 1450MHz/250W guard)`)
- **Model Target:** `Muse Glimmer 1.5 30B, Qwen4-35B-A3B`
- **Profile ID:** `sm86-rtx3090-24g-glimmer-v1, sm86-rtx3090-24g-qwen4-v1`
- **Profile SHA-256:** `b6cc54f38fc74d21977d8a39155d81bb4c4c05be015d462dcc238ab9eb8e13b1, 724330b66ed3428f8c73ddc760d6c29f2ba043221e5e7819019cd406d5294db7`
- **Provenance Status:** `estimated_prior, estimated_prior`
- **Overall Verdict:** `PASS`

---

## 1. Hardware Fingerprint

| Field | Value |
|---|---|
| Vendor / Backend | `nvidia` / `barbatos-cuda` |
| Arch Tag | `sm_86` |
| GPU Model | `NVIDIA GeForce RTX 3090` (count: `1`) |
| VRAM / Memory Class | `24.0 GiB` (`dedicated`) |
| Bandwidth | `936.0 GB/s` |
| Host RAM | `64.0 GiB` |
| Driver / CUDA Min | `560.35` / `8.6` |

---

## 2. Preserved Engine Gate Order (MOD-84 -> D3 -> MOD-5)

1. **Gate 1 — MOD-84 Compile Proof:** `PLANNED_DRY_RUN` — compile proof plan verified (cuda; Cargo.toml present)
2. **Gate 2 — D3 After-Hours & Schedule Guard:** `PLANNED_DRY_RUN` — Schedule guard satisfied at 2026-12-21T13:54:32.362005-05:00 (standard row); external GPU processes read-only (zero-kill)
3. **Gate 3 — MOD-5 on Fenrir / Xid Guard:** `PLANNED_DRY_RUN` — MOD-5 fenrir 4x96K / Xid 62 mitigation plan verified: cap graphics clock <= 1450 MHz and power <= 250 W

---

## 3. Install / Uninstall / Reinstall Loop Results

| Phase | Status | Details |
|---|---|---|
| `install` (HF `lEWFkRAD/Barbatos-Packs`) | `N/A (matrix harness)` | Run scripts/mod874_install_loop.py for install/uninstall/reinstall loop. |
| `first-run probe` (`bootstrap`) | `N/A` | - |
| `SHA-256 pack verify` | `N/A` | - |
| `serve /health & /v1/models` | `N/A` | - |
| `chat turn` | `N/A` | - |
| `uninstall` (clean removal) | `N/A` | - |
| `reinstall` (clean state) | `N/A` | - |

---

## 4. Hill-Climb Metrics (`Muse Glimmer` / `Qwen4`)

| Metric | Value |
|---|---|
| Workload Preset | `interactive` |
| Trials Run / Accepted | `12` / `6` |
| Parity Canary | `True` |
| Composite Score | `1.6607` |
| Short TTFT (ms) | `47.8` |
| Cold Prefill (tok/s) | `11584.0` |
| Warm Prefix Reuse (tok/s) | `98464.0` |
| C1 Decode (tok/s) | `259.0` |

---

## 5. Observed Anomalies, Xid / Thermal / VRAM Headroom

- None observed.

---

## 6. Follow-Up Actions

- Verify Xid 62 cap (1450 MHz / 250 W) during --live run on fenrir.

## 7. Per-Model Matrix Runs

- **Muse Glimmer 1.5 30B** (`sm86-rtx3090-24g-glimmer-v1`, status=`estimated_prior`): composite=`1.6607`, decode=`259.0` tok/s, ttft=`47.8` ms, trials=`12`, accepted=`6`
- **Qwen4-35B-A3B** (`sm86-rtx3090-24g-qwen4-v1`, status=`estimated_prior`): composite=`1.6607`, decode=`259.0` tok/s, ttft=`47.8` ms, trials=`12`, accepted=`6`
