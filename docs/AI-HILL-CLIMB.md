# MOD-1145: AI-Assisted Hill Climb Agent for Barbatos

**Status:** Implemented (`tools/barbatos_hill_climb_agent.py`, integrated via `tools/barbatos_install.py`)
**Depends on:** `profiles/hardware-profile.schema.v1.json`, `profiles/initial-priors.v1.json`, `tools/barbatos_tune.py`, `tools/barbatos_install.py`, `tools/barbatos_receipt.py`

> **NEEDS_DECISION / LEGAL_REVIEW_REQUIRED (Pre-Launch Gate):**
> Barbatos Pro AI-assisted hill climb adjusts **Barbatos software/runtime execution knobs only** (tile sizes, split-K, prefill chunk rows, speculative verification thresholds, CUDA graph capture, KV quantization). It **never** overclocks GPU clocks or voltage and **never** overrides vendor wattage/TDP limits. All runs enforce hard wattage, thermal, VRAM, parity, and stability cutoffs with byte-identical automatic rollback. Before public Pro launch, counsel signoff is required on the customer ToS / warranty / liability disclosure presented when recording `tuning-consent.json`.

## Overview

`barbatos_hill_climb_agent.py` implements an iterative, hypothesis-driven tuning loop modeled on the Glimmer hill climb run on `onyx`. It tunes Barbatos runtime engine knobs for the customer's exact GPU/system while enforcing legal consent, hardware health, wattage/thermal/VRAM/parity safety cutoffs, convergence dormancy, and autonomy boundaries.

```text
legal consent gate (tuning-consent.json or --accept-tuning-terms; LEGAL_REVIEW_REQUIRED)
  -> probe hardware
  -> convergence fingerprint dormancy check (hardware_id, driver_version, barbatos_version, model_pack_sha)
     & monthly session cap (default 8 sessions/month)
  -> idle & AC power gate (GPU util < 15%, temp < 60C, on AC)
  -> healthy-hardware pre-flight gate (readable temp/power sensors, no active throttling,
     no critical ECC/Xid errors, baseline temp >= 10C below max_temp_c)
  -> hardware class check (unknown hardware first run -> PendingApproval)
  -> capture byte-exact pre-session LKG snapshot
  -> measure baseline incumbent (parity canary + micro-scorecard + wattage/temp/VRAM)
  -> loop (<= 12 trials, <= 600s, plateau stop after 3 non-improving trials,
           TurboFit roofline stop at >= 93% bandwidth ceiling):
       propose candidate (heuristic or local loopback LLM agent)
       -> autonomy boundary gate (out-of-envelope -> PendingApproval; power/clock/voltage -> PROHIBITED + LEGAL_REVIEW_REQUIRED)
       -> capture byte-exact pre-trial LKG snapshot
       -> measure candidate on scratch bind (127.0.0.1:8123)
       -> enforce hard gates:
            * thermal <= min(prior.max_temp_c, 85C)
            * power <= min(max_power_w, 95% stock TDP, 100% stock TDP)
            * free VRAM >= prior.min_free_vram_gib
            * parity canary == PASS
          -> ANY violation / crash / timeout -> automatic byte-identical rollback to LKG
       -> compare composite score against incumbent (gain >= 1.0%)
          * insufficient gain or regression -> reject, preserve byte-identical LKG
          * verified strictly better -> atomic swap active-profile.json + turbofit-ceiling.json
  -> persist converged fingerprint on plateau / roofline / search exhaustion
  -> emit structured JSON report + customer-visible Markdown report
  -> (opt-in only) emit sanitized zero-PII telemetry receipt
```

## Hardware-Protection Gates

### 1. Healthy-Hardware Pre-Flight Gate
Before running any trial, the agent verifies hardware health (`probe_hardware_health` / `evaluate_hardware_health`):
- Temperature and power sensors (`temperature.gpu`, `power.draw`, `power.limit` / `power.default_limit`) must be readable on live NVIDIA GPUs.
- No active hardware/thermal/power throttling (`clocks_throttle_reasons.active` HW/SW thermal slowdown or power brake bits must be clear).
- No reported uncorrected ECC errors (`ecc.errors.uncorrected.volatile.total == 0`) or critical GPU Xid errors.
- Idle baseline temperature must be at least `10°C` below `max_temp_c`.

If any check fails, the agent exits with code `11` (`status: "unhealthy_hardware"`) and leaves `active-profile.json` untouched.

### 2. Hard GPU Wattage / Power Limit Gate
- Safety envelope enforces both `max_power_w` (when configured) and `max_power_pct_of_tdp` (default conservative **95% of stock TDP**, and hard-capped at `<= 100%` stock TDP).
- Every trial samples `power_draw_w`, `power_limit_w`, and `tdp_w` (via `nvidia-smi` on live NVIDIA GPUs).
- Any trial exceeding the active wattage ceiling is aborted immediately with `failure_category: "power_violation"`, triggers automatic byte-identical rollback to last-known-good, and records the exact wattage violation in the customer report.
- Raising GPU wattage limits, clocks, or voltage is **explicitly prohibited autonomously** (`category: "power_clock_voltage_prohibited"`) and blocked behind explicit customer approval **plus** `LEGAL_REVIEW_REQUIRED`.

### 3. Convergence, TurboFit Roofline & Dormancy Stopping Rules
- **Plateau stop:** Stops the session early and marks converged after `plateau_trials` (default `3`) consecutive rejected or rolled-back trials.
- **TurboFit roofline stop:** Estimates theoretical memory-bandwidth decode ceiling for the active model pack and stops as converged once measured decode throughput reaches `>= roofline_stop_pct` (default `93%`).
- **Fingerprint-based dormancy:** Persists `(hardware_id, driver_version, barbatos_version, model_pack_sha)` in `<config_dir>/hill-climb/convergence-state.json`. Subsequent runs with the same converged fingerprint skip cleanly (`status: "dormant_converged"`) unless one of the 4 inputs changed or the customer passes `--force-retune`.
- **Monthly session cap:** All runs (including `--force-retune`) are bounded by `--max-monthly-sessions` (default `8` sessions per UTC month; exits with code `12`, `status: "monthly_cap_reached"`).

### 4. Legal Consent Gate (`LEGAL_REVIEW_REQUIRED`)
- Hill climb refuses to run (exit code `5`, `status: "consent_required"`) unless `<config_dir>/hill-climb/tuning-consent.json` exists with valid `consent_version`, `accepted: true`, and `accepted_at` (or `--accept-tuning-terms` is passed explicitly).
- Scope recorded in `tuning-consent.json` is explicitly bounded to `barbatos_software_runtime_knobs_only` with `overclocking_prohibited: true`, `hardware_protection_enforced: true`, and `legal_review_status: "LEGAL_REVIEW_REQUIRED"`.
- **Release gate:** Counsel signoff on customer ToS, warranty, and liability disclosure is required before enabling Pro hill climb in public release builds.

## Autonomy Boundary

| Scope | Policy | Behavior |
|---|---|---|
| **Runtime engine knobs inside prior envelope** (`qsa_split_k`, `moe_m_tile`, `prefill_chunk_rows`, `dflash2_*`, `cuda_graphs`, `kv_quant`, `tir_enabled`, Blackwell Ultra V2 knobs, and non-expanding `slots`/`max_ctx`/`moe_expert_budget_gib`) when consented, healthy, idle, & on AC | **Autonomous** | Measured on scratch bind (`127.0.0.1:8123`) and promoted atomically ONLY when parity passes, temp `<= 85°C`, power `<= 95% TDP`, free VRAM `>= min_free_vram_gib`, and composite gain `>= 1.0%`. |
| **Raising thermal ceiling or relaxing VRAM reserve** (`safety_envelope` expansion, or increasing `slots`/`max_ctx`/`moe_expert_budget_gib` above prior ceiling) | **Approval Required** | Emits a digest-bound `PendingApproval` (`category: safety_envelope_expansion`). Refuses to apply until explicitly approved. |
| **Model class or model pack changes** (`model_target` mutation) | **Approval Required** | Emits a `PendingApproval` (`category: model_pack_change`) and refuses to apply until explicitly approved. |
| **Driver / OS / system changes** | **Approval Required** | Emits a `PendingApproval` (`category: driver_change`) and refuses to apply until explicitly approved. |
| **First run on an unknown hardware class** | **Approval Required** | Emits a `PendingApproval` (`category: unknown_hardware_first_run`) and pauses until approved. |
| **Raising GPU wattage limit, clocks, or voltage** | **Prohibited / Approval + Legal Review** | Classified as `power_clock_voltage_prohibited` with `LEGAL_REVIEW_REQUIRED`; never executed autonomously. |

## Automatic & Explicit Rollback

All snapshots are stored under `<config_dir>/hill-climb/snapshots/` using atomic byte writes (`tmp -> fsync -> os.replace -> dir fsync`) with raw-file SHA-256 verification.

1. **Automatic rollback:** Before every trial, `active-profile.json` (and `turbofit-ceiling.json` if present) is snapshotted byte-for-byte. Any thermal violation, wattage/power violation, VRAM violation, parity canary failure, crash/timeout, or post-promotion verification failure immediately restores the byte-identical pre-trial LKG snapshot, verifies SHA-256 equality, and logs a `RollbackEvent`.
2. **Explicit rollback:**

```bash
python3 tools/barbatos_hill_climb_agent.py rollback --config-dir ~/.config/barbatos
# or via barbatos_install.py:
python3 tools/barbatos_install.py rollback --config-dir ~/.config/barbatos
```

## CLI Reference

```bash
# Inspect or record customer tuning consent (LEGAL_REVIEW_REQUIRED gate)
python3 tools/barbatos_hill_climb_agent.py consent --config-dir ~/.config/barbatos --accept

# Run a simulated / dry-run hill climb session (CI-safe)
python3 tools/barbatos_hill_climb_agent.py run \
  --config-dir ~/.config/barbatos \
  --profile-id sm86-rtx3090-24g-glimmer-v1 \
  --accept-tuning-terms --dry-run --assume-idle

# Run live against staging scratch server (127.0.0.1:8123; live serving port untouched)
python3 tools/barbatos_hill_climb_agent.py run \
  --config-dir ~/.config/barbatos \
  --live --model-path /path/to/model.basalt

# Force retune after convergence (still bounded by monthly session cap)
python3 tools/barbatos_hill_climb_agent.py run \
  --config-dir ~/.config/barbatos \
  --force-retune --live --model-path /path/to/model.basalt

# Inspect or approve PendingApproval proposals
python3 tools/barbatos_hill_climb_agent.py approvals --config-dir ~/.config/barbatos
python3 tools/barbatos_hill_climb_agent.py approvals --config-dir ~/.config/barbatos --approve <proposal_id>

# View the latest customer-visible report (Markdown or JSON)
python3 tools/barbatos_hill_climb_agent.py report --config-dir ~/.config/barbatos --format markdown

# Roll back explicitly to byte-identical prior known-good profile
python3 tools/barbatos_hill_climb_agent.py rollback --config-dir ~/.config/barbatos
```

## Customer-Visible Reports & Zero-PII Telemetry

Every session writes `<config_dir>/hill-climb/last-report.json` and `<config_dir>/hill-climb/last-report.md` covering baseline vs final metrics (including power draw & wattage headroom, thermal headroom, VRAM headroom, parity status, and TurboFit roofline utilization), accepted changes, rejected proposals with exact reasons, rollbacks exercised, pending approvals, convergence/dormancy state, and legal consent state.

**Telemetry is OFF by default.** Only when `--telemetry-opt-in` (or `BARBATOS_TELEMETRY_OPT_IN=1`) is explicitly enabled does the agent emit `<config_dir>/hill-climb/telemetry-receipt.json`, sanitized and strictly validated via `tools/barbatos_receipt.py` (zero PII, zero prompts, zero filesystem paths, zero hostnames). Local LLM proposer mode (`--llm-url`) is strictly restricted to loopback addresses (`127.0.0.1`, `localhost`, `::1`).
