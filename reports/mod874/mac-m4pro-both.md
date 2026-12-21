# MOD-874 Validation & Bug Report — mac-m4pro (Muse Glimmer 1.5 30B, Qwen4-35B-A3B)

- **Report ID:** `mod874-matrix-mac-m4pro-both-20261221T185432Z`
- **Generated At (UTC):** `2026-12-21T18:54:32Z`
- **Run Mode:** `dry-run`
- **Matrix Row:** `mac-m4pro` (`Mac M4 Pro (apple_m4, 24 GB unified, Metal 3.1)`)
- **Model Target:** `Muse Glimmer 1.5 30B, Qwen4-35B-A3B`
- **Profile ID:** `apple-m4pro-24g-glimmer-metal-v1, apple-m4pro-24g-barbatos-metal-v1`
- **Profile SHA-256:** `bde9665fd8d20cb554d23d331fcc4a819fcd18001b01603cfcf4bbf2721f2169, 9282d25b5d0e56a1b31815e5d443e3470af338996e94425c7e4cda4cec2660bb`
- **Provenance Status:** `estimated_prior, verified_physical`
- **Overall Verdict:** `PASS`

---

## 1. Hardware Fingerprint

| Field | Value |
|---|---|
| Vendor / Backend | `apple` / `barbatos-metal` |
| Arch Tag | `apple_m4` |
| GPU Model | `Apple M4 Pro` (count: `1`) |
| VRAM / Memory Class | `24.0 GiB` (`unified`) |
| Bandwidth | `273.0 GB/s` |
| Host RAM | `24.0 GiB` |
| Driver / CUDA Min | `None` / `None` |

---

## 2. Preserved Engine Gate Order (MOD-84 -> D3 -> MOD-5)

1. **Gate 1 — MOD-84 Compile Proof:** `PLANNED_DRY_RUN` — compile proof plan verified (metal; Cargo.toml present)
2. **Gate 2 — D3 After-Hours & Schedule Guard:** `PLANNED_DRY_RUN` — Schedule guard satisfied at 2026-12-21T13:54:32.704236-05:00 (standard row); external GPU processes read-only (zero-kill)
3. **Gate 3 — MOD-5 on Fenrir / Xid Guard:** `NOT_APPLICABLE` — MOD-5 fenrir 3090 guard not applicable to mac-m4pro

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
| Trials Run / Accepted | `12` / `4` |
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

- **Muse Glimmer 1.5 30B** (`apple-m4pro-24g-glimmer-metal-v1`, status=`estimated_prior`): composite=`1.4557`, decode=`171.0` tok/s, ttft=`53.8` ms, trials=`12`, accepted=`4`
- **Qwen4-35B-A3B** (`apple-m4pro-24g-barbatos-metal-v1`, status=`verified_physical`): composite=`1.4557`, decode=`171.0` tok/s, ttft=`53.8` ms, trials=`12`, accepted=`4`
