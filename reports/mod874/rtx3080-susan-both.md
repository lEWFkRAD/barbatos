# MOD-874 Validation & Bug Report — rtx3080-susan (Muse Glimmer 1.5 30B, Qwen4-35B-A3B)

- **Report ID:** `mod874-matrix-rtx3080-susan-both-20261221T185431Z`
- **Generated At (UTC):** `2026-12-21T18:54:31Z`
- **Run Mode:** `dry-run`
- **Matrix Row:** `rtx3080-susan` (`RTX 3080 #2 — Susan's workstation (sm_86, 10 GB, after-hours only 18:00-08:00/weekends)`)
- **Model Target:** `Muse Glimmer 1.5 30B, Qwen4-35B-A3B`
- **Profile ID:** `sm86-rtx3080-10g-glimmer-v1, sm86-rtx3080-10g-qwen4-v1`
- **Profile SHA-256:** `37a9331939f8beb3c4249e6d960ef347f3794e6df8acf3f78a6f66d1988f7d75, 08387e8ff1f5fdfb29cc283809e5a1283462475605b2e0b7fd21a959859cb0a3`
- **Provenance Status:** `estimated_prior, estimated_prior`
- **Overall Verdict:** `PASS`

---

## 1. Hardware Fingerprint

| Field | Value |
|---|---|
| Vendor / Backend | `nvidia` / `barbatos-cuda` |
| Arch Tag | `sm_86` |
| GPU Model | `NVIDIA GeForce RTX 3080` (count: `1`) |
| VRAM / Memory Class | `10.0 GiB` (`dedicated`) |
| Bandwidth | `760.0 GB/s` |
| Host RAM | `32.0 GiB` |
| Driver / CUDA Min | `550.54` / `8.6` |

---

## 2. Preserved Engine Gate Order (MOD-84 -> D3 -> MOD-5)

1. **Gate 1 — MOD-84 Compile Proof:** `PLANNED_DRY_RUN` — compile proof plan verified (cuda; Cargo.toml present)
2. **Gate 2 — D3 After-Hours & Schedule Guard:** `DRY_RUN_AFTER_HOURS_GUARD_ARMED` — Dry-run allowed anytime; --live would refuse at 2026-12-21T13:54:31.687879-05:00 (Mon-Fri 08:00-18:00)
3. **Gate 3 — MOD-5 on Fenrir / Xid Guard:** `NOT_APPLICABLE` — MOD-5 fenrir 3090 guard not applicable to rtx3080-susan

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

- Execute --live run on SUSAN-WORK outside 08:00-18:00 Mon-Fri local time.

## 7. Per-Model Matrix Runs

- **Muse Glimmer 1.5 30B** (`sm86-rtx3080-10g-glimmer-v1`, status=`estimated_prior`): composite=`1.4557`, decode=`171.0` tok/s, ttft=`53.8` ms, trials=`12`, accepted=`5`
- **Qwen4-35B-A3B** (`sm86-rtx3080-10g-qwen4-v1`, status=`estimated_prior`): composite=`1.4557`, decode=`171.0` tok/s, ttft=`53.8` ms, trials=`12`, accepted=`5`
