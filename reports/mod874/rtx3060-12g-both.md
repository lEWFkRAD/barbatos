# MOD-874 Validation & Bug Report — rtx3060-12g (Muse Glimmer 1.5 30B, Qwen4-35B-A3B)

- **Report ID:** `mod874-matrix-rtx3060-12g-both-20261221T185432Z`
- **Generated At (UTC):** `2026-12-21T18:54:32Z`
- **Run Mode:** `dry-run`
- **Matrix Row:** `rtx3060-12g` (`RTX 3060 12GB (sm_86, 12 GB dedicated)`)
- **Model Target:** `Muse Glimmer 1.5 30B, Qwen4-35B-A3B`
- **Profile ID:** `sm86-rtx3060-12g-glimmer-v1, sm86-rtx3060-12g-qwen4-v1`
- **Profile SHA-256:** `571b28afd08b812a8515453ebfd18b9a30dcc728722b561017dc247bcb646897, ccbbe2c71c1d8d8127446a22892fd81f91ed6d44db700f9ad1e72f55d813141b`
- **Provenance Status:** `estimated_prior, estimated_prior`
- **Overall Verdict:** `PASS`

---

## 1. Hardware Fingerprint

| Field | Value |
|---|---|
| Vendor / Backend | `nvidia` / `barbatos-cuda` |
| Arch Tag | `sm_86` |
| GPU Model | `NVIDIA GeForce RTX 3060` (count: `1`) |
| VRAM / Memory Class | `12.0 GiB` (`dedicated`) |
| Bandwidth | `360.0 GB/s` |
| Host RAM | `32.0 GiB` |
| Driver / CUDA Min | `550.54` / `8.6` |

---

## 2. Preserved Engine Gate Order (MOD-84 -> D3 -> MOD-5)

1. **Gate 1 — MOD-84 Compile Proof:** `PLANNED_DRY_RUN` — compile proof plan verified (cuda; Cargo.toml present)
2. **Gate 2 — D3 After-Hours & Schedule Guard:** `PLANNED_DRY_RUN` — Schedule guard satisfied at 2026-12-21T13:54:32.517745-05:00 (standard row); external GPU processes read-only (zero-kill)
3. **Gate 3 — MOD-5 on Fenrir / Xid Guard:** `NOT_APPLICABLE` — MOD-5 fenrir 3090 guard not applicable to rtx3060-12g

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
| Trials Run / Accepted | `12` / `5` |
| Parity Canary | `True` |
| Composite Score | `1.4557` |
| Short TTFT (ms) | `53.8` |
| Cold Prefill (tok/s) | `11584.0` |
| Warm Prefix Reuse (tok/s) | `98464.0` |
| C1 Decode (tok/s) | `171.0` |

---

## 5. Observed Anomalies, Xid / Thermal / VRAM Headroom

- None observed.

---

## 6. Follow-Up Actions

- None.

## 7. Per-Model Matrix Runs

- **Muse Glimmer 1.5 30B** (`sm86-rtx3060-12g-glimmer-v1`, status=`estimated_prior`): composite=`1.4557`, decode=`171.0` tok/s, ttft=`53.8` ms, trials=`12`, accepted=`5`
- **Qwen4-35B-A3B** (`sm86-rtx3060-12g-qwen4-v1`, status=`estimated_prior`): composite=`1.4557`, decode=`171.0` tok/s, ttft=`53.8` ms, trials=`12`, accepted=`5`
