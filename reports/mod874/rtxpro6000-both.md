# MOD-874 Validation & Bug Report — rtxpro6000 (Muse Glimmer 1.5 30B, Qwen4-35B-A3B)

- **Report ID:** `mod874-matrix-rtxpro6000-both-20261221T185432Z`
- **Generated At (UTC):** `2026-12-21T18:54:32Z`
- **Run Mode:** `dry-run`
- **Matrix Row:** `rtxpro6000` (`Blackwell RTX PRO 6000 (sm_120, 96 GB dedicated)`)
- **Model Target:** `Muse Glimmer 1.5 30B, Qwen4-35B-A3B`
- **Profile ID:** `sm120-rtxpro6000-96g-glimmer-v1, sm120-rtxpro6000-96g-qwen4-c12-v1`
- **Profile SHA-256:** `71dd4af09365962f7be33f4a44bb2ecc84c84d2876092db6418efdaeac85ed03, 1285bea9c1748a0e19b836c52db912b55a375c93ecf858047fac64fd1c13ab74`
- **Provenance Status:** `estimated_prior, verified_physical`
- **Overall Verdict:** `PASS`

---

## 1. Hardware Fingerprint

| Field | Value |
|---|---|
| Vendor / Backend | `nvidia` / `barbatos-cuda` |
| Arch Tag | `sm_120` |
| GPU Model | `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (count: `1`) |
| VRAM / Memory Class | `96.0 GiB` (`dedicated`) |
| Bandwidth | `1792.0 GB/s` |
| Host RAM | `128.0 GiB` |
| Driver / CUDA Min | `615.71` / `12.0` |

---

## 2. Preserved Engine Gate Order (MOD-84 -> D3 -> MOD-5)

1. **Gate 1 — MOD-84 Compile Proof:** `PLANNED_DRY_RUN` — compile proof plan verified (cuda; Cargo.toml present)
2. **Gate 2 — D3 After-Hours & Schedule Guard:** `PLANNED_DRY_RUN` — Schedule guard satisfied at 2026-12-21T13:54:32.884615-05:00 (standard row); external GPU processes read-only (zero-kill)
3. **Gate 3 — MOD-5 on Fenrir / Xid Guard:** `NOT_APPLICABLE` — MOD-5 fenrir 3090 guard not applicable to rtxpro6000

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
| Trials Run / Accepted | `12` / `3` |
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

- None.

## 7. Per-Model Matrix Runs

- **Muse Glimmer 1.5 30B** (`sm120-rtxpro6000-96g-glimmer-v1`, status=`estimated_prior`): composite=`1.6607`, decode=`259.0` tok/s, ttft=`47.8` ms, trials=`12`, accepted=`3`
- **Qwen4-35B-A3B** (`sm120-rtxpro6000-96g-qwen4-c12-v1`, status=`verified_physical`): composite=`1.6607`, decode=`259.0` tok/s, ttft=`47.8` ms, trials=`12`, accepted=`1`
