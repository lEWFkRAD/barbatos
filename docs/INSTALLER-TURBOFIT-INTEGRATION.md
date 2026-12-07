# MOD-19 Integration Design & Installer Contract: Barbatos Auto-Hillclimb

Date: 2026-12-07
Epic: MOD-15 (Barbatos Auto-Hillclimb & Hardware Prior Registry)
Depends on: MOD-16 (`hardware-profile.schema.v1.json`, `profiles/initial-priors.v1.json`), MOD-17 (`barbatos serve --profile` loader), MOD-18 (`barbatos_tune.py` hillclimber)
Status: design contract. This document pins the installer flow, the TurboFit ceiling handoff, the background hillclimb bounds, and the telemetry receipt protocol.

## 1. First-Run Store Installer Flow

The flow is identical on Steam, Microsoft Store, App Store, and Linux package installs. The store wrapper owns binary placement only. All tuning logic lives in `barbatos_tune.py` and `barbatos serve`.

### Step 1: Probe and match (must complete in under 2 seconds)

1. Run `barbatos_tune.py probe`.
2. The probe queries NVML or `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,compute_cap,temperature.gpu` once. On Apple silicon it reads the Metal device name and unified memory size. On DGX Spark GB10 it reads the same NVML path.
3. Compute the normalized hardware fingerprint. The fingerprint is the tuple `{vendor, sm_tag, vram_gib_bucket, bandwidth_class, backend}`. It contains no serial numbers, no hostnames, no usernames, and no filesystem paths.
   - `sm_tag` is derived from compute capability, e.g. `sm_86`, `sm_89`, `sm_120`, `sm_121`.
   - `vram_gib_bucket` snaps to the TurboFit ladder rungs: 8, 12, 16, 24, 32, 48, 64, 96, 128+.
   - `backend` is one of `cuda`, `metal`, `unified`.
4. Match the fingerprint against `profiles/initial-priors.v1.json`.
   - Exact match: all five fields equal a registry row. Use that row.
   - Nearest-neighbor match: fall back by VRAM bucket first, then SM family, then bandwidth class. Take the closest row and mark the selection `matched_via=nearest_neighbor`.
   - No row within two rungs: select the smallest registry row that fits free VRAM and mark the selection `matched_via=fallback_minimal`.
5. Emit one machine-readable line: `BARBATOS_INSTALL_MATCH profile_id=<id> matched_via=<exact|nearest_neighbor|fallback_minimal>`.

### Step 2: Download and verify the model pack

1. Determine pack size from free VRAM at probe time.
   - Free VRAM >= 19 GiB: download the matched `.basalt` pack. The Inkling 2 Mini NVFP4-q8coda pack is 19 GiB on disk including the bundled DFlash2 drafter.
   - Free VRAM < 19 GiB: download the TurboFit rung pack whose rung is the largest rung that fits free VRAM minus the 5 percent headroom reservation. Examples: a 16 GB card gets the 16G rung pack, a 24 GB card gets the 24G rung pack.
2. Download the pack from the store CDN into the app-owned data directory. On Steam this is the Steam content folder. On Microsoft Store and App Store this is the sandboxed application data directory. On Linux this is `~/.local/share/barbatos/packs/`.
3. Verify SHA-256 of the downloaded pack against the pinned hash in the registry row.
   - Match: proceed to step 3.
   - Mismatch: retry the download once. If the second hash mismatches, abort with exit code 3 and print `BARBATOS_PACK_HASH_MISMATCH expected=<hash> got=<hash>`. Never launch a server on an unverified pack.
4. The pack file is read-only after verification. The installer never mutates it.

### Step 3: Activate and serve

1. Write `~/.config/barbatos/active-profile.json` atomically. Write to a temp file in the same directory, fsync, then rename over the target. The file is a schema v1.0.0 profile object with `provenance.status` set to the registry row status and `provenance.source` set to `installer:first-run`.
2. Launch `barbatos serve --profile ~/.config/barbatos/active-profile.json`.
3. The server runs the MOD-17 startup validation, prints `BARBATOS_PROFILE_ACTIVE id=<profile_id> sha256=<sha256> status=<status>`, and exposes the resolved profile on `GET /v1/runtime/profile`.
4. The store wrapper reports install complete only after the server responds to one health probe.

Failure contract: if any step fails, the installer leaves `active-profile.json` untouched and exits non-zero. A failed first run never produces a half-written config.

## 2. TurboFit Healing Ceiling Contract

`barbatos_tune.py turbofit-ceiling` emits an exact JSON handoff. TurboFit consumes it verbatim. The hillclimbed profile becomes the healing ceiling. TurboFit never proposes a configuration above the ceiling.

### Handoff payload

`barbatos_tune.py turbofit-ceiling` writes exactly this object to stdout and to `--out` when given:

```json
{
  "contract": "barbatos-turbofit-ceiling",
  "contract_version": "1.0.0",
  "ceiling_profile_id": "<profile_id from profiles/initial-priors.v1.json>",
  "ceiling_sha256": "<canonical sha256 of the ceiling profile>",
  "provenance_status": "verified_physical | verified_community | estimated_prior",
  "runtime_config": {
    "max_ctx": 320000,
    "slots": 7,
    "qsa_split_k": 32,
    "moe_m_tile": 128,
    "prefill_chunk_rows": 2048,
    "dflash2_verify_block": 8,
    "dflash2_draft_conf": 0.55,
    "dflash2_batch_conf": 0.70,
    "extra_env": {}
  },
  "step_down_order": ["context", "slots", "model_class", "unload"],
  "heal_target": "ceiling",
  "pressure_signal": "external_gpu_processes_readonly"
}
```

Field rules:

1. `ceiling_profile_id` and `ceiling_sha256` pin the exact hillclimbed profile. TurboFit treats it as the top rung. It may step down from it. It may never step up past it.
2. `provenance_status` is copied from the ceiling profile. TurboFit applies the same rule as the registry: never mix estimated priors or vendor claims with physically verified receipts.
3. `step_down_order` is fixed. Under external GPU pressure TurboFit steps down in exactly this order: context first, then slots, then model class, then unload. Each step is one rung of the ladder. No step skips more than one rung at a time.
4. `heal_target: ceiling` means that when measured external pressure clears for 30 consecutive seconds, TurboFit steps back up one rung at a time until it reaches the ceiling profile again. Healing stops at the ceiling. It never overshoots.
5. `pressure_signal: external_gpu_processes_readonly` declares the zero-kill invariant below.

### Zero-kill invariant

External GPU processes are read-only pressure signals.

1. TurboFit and Barbatos never kill, suspend, signal, or evict any process they did not start.
2. Pressure is computed only from observed VRAM used by external processes and observed GPU utilization. Both are sampled read-only.
3. All adjustment happens inside Barbatos own footprint. Barbatos shrinks its context, drops slots, swaps model class, or unloads itself. It never touches another process.
4. If Barbatos is already at the bottom rung and external pressure persists, Barbatos stays idle and waits. It does not preempt.

## 3. Optional Background Hillclimb

The background hillclimber is off by default. It runs only under one of two triggers.

### Triggers

1. User opt-in: the user passes `--background-hillclimb` or sets `BARBATOS_BACKGROUND_HILLCLIMB=1` in the launcher. Opt-in persists across restarts.
2. Idle GPU gate: all three conditions hold simultaneously for 60 consecutive seconds.
   - GPU utilization below 15 percent.
   - GPU temperature below 60 C.
   - Host on AC power. A laptop on battery never triggers the hillclimb.

### Bounds

1. Wall clock cap: 10 minutes per session. The runner hard-stops at 10 minutes regardless of trial count.
2. Trial cap: 12 trials per session. The runner hard-stops at 12 trials regardless of elapsed time.
3. Scratch port: the trial server binds to `127.0.0.1:8123` only. It never binds the serving port. The serving instance on `--profile ~/.config/barbatos/active-profile.json` keeps running untouched during the whole session.
4. The scratch server uses `--ignore-vram-guard` for probing only, per MOD-17. It never allocates more VRAM than free VRAM minus 2 GiB reserve.

### Swap rule

The atomic swap of `~/.config/barbatos/active-profile.json` happens only if both conditions hold:

1. The parity canary passes against the live serving instance. The canary is the same parity check `barbatos_tune.py verify-live` runs.
2. The composite score improves by at least 1 percent over the current active profile. The composite score is the weighted scorecard output from `scripts/barbatos-scorecard.py` under the installed preset weights.

If either condition fails, the trial artifacts are discarded. The active profile is left byte-identical. The swap is written atomically via temp file plus rename, same as the installer flow. A winning trial writes a new receipt with `provenance.source` set to `background-hillclimb:<date>` and `provenance.status` set per the promotion rule in section 4.

## 4. Opt-In Anonymized Telemetry Receipt Protocol

Telemetry is off by default. The user opts in once. Once opted in, every completed hillclimb session and every successful install emits one receipt. Receipts are the only outbound payload.

### What a receipt contains

Zero PII. Zero prompts. Zero filesystem paths. Zero hostnames. Zero serial numbers. Only these fields:

```json
{
  "receipt_version": "1.0.0",
  "hardware_fingerprint": {
    "vendor": "nvidia",
    "sm_tag": "sm_120",
    "vram_gib_bucket": 96,
    "bandwidth_class": "1792",
    "backend": "cuda"
  },
  "engine_commit": "26e6a4c",
  "model_pack_sha256": "<sha256 of the .basalt pack>",
  "winning_runtime_config": {
    "max_ctx": 320000,
    "slots": 7,
    "qsa_split_k": 32,
    "moe_m_tile": 128,
    "prefill_chunk_rows": 2048,
    "dflash2_verify_block": 8,
    "dflash2_draft_conf": 0.55,
    "dflash2_batch_conf": 0.70,
    "extra_env": {}
  },
  "scorecard": {
    "composite_score": 1.0,
    "ttft_p50_ms": 49,
    "decode_tok_s": 229,
    "parity_canary_passed": true
  },
  "provenance_status": "verified_physical",
  "recorded_at": "2026-12-07T00:00:00Z"
}
```

Field rules:

1. `hardware_fingerprint` is the normalized tuple from section 1. Nothing else about the machine leaves the device.
2. `engine_commit` is the Barbatos engine git commit. No branch name, no remote URL.
3. `model_pack_sha256` identifies the model pack by content hash only. No pack name, no version string, no path.
4. `winning_runtime_config` is the exact config that won the session. It is replayable on any device with the same fingerprint.
5. `scorecard` carries only aggregate metrics. No token content, no prompt content, no completion content ever appears.

### Promotion rule

Every registry row carries exactly one `provenance.status`. The statuses promote upward only. They never demote silently.

1. `estimated_prior`: a row derived from vendor claims, ladder heuristics, or cross-card extrapolation. This is the starting state for a new hardware bucket. It is never presented as measured truth.
2. `verified_community`: one or more receipts exist for this exact fingerprint from community devices, but fewer than three independent devices have reported. Community verification requires at least three independent device fingerprints before a row is marked community-verified.
3. `verified_physical`: a receipt exists from a physically verified reference device, or three or more independent community receipts agree within 5 percent on composite score for the same fingerprint. Reference-device receipts promote directly to `verified_physical`.

Promotion mechanics:

1. A receipt from the reference device promotes its fingerprint row to `verified_physical` immediately.
2. A receipt from a community device increments the community counter for that fingerprint. At three agreeing receipts the row promotes to `verified_community`.
3. Once a row reaches `verified_community` or `verified_physical`, a later `estimated_prior` row for the same fingerprint is retired. Estimated priors never override verified rows.
4. A receipt whose composite score deviates more than 5 percent from the current verified row does not promote. It is logged as an outlier and kept for review. It never changes the row status.

This is the MOD-16 rule applied verbatim: never mix estimated priors or vendor claims with physically verified receipts.

## 5. Contract Summary

| Surface | Contract |
|---|---|
| First run | Probe under 2s, match exact or nearest-neighbor prior, download and SHA-256 verify `.basalt` pack or TurboFit rung, atomic write of `active-profile.json`, launch `barbatos serve --profile`. |
| TurboFit ceiling | Exact JSON handoff from `barbatos_tune.py turbofit-ceiling`. Hillclimbed profile is the ceiling. Step down context then slots then model class then unload. Heal back to ceiling when pressure clears. Zero-kill invariant holds. |
| Background hillclimb | Opt-in or idle GPU under 15 percent util, under 60 C, on AC power. Bounded to 10 minutes and 12 trials on scratch port 8123. Atomic swap only on parity canary pass plus composite gain of at least 1 percent. |
| Telemetry receipt | Opt-in, zero PII, zero prompts, zero paths. Fingerprint, engine commit, pack SHA-256, winning runtime_config, scorecard only. Promotion runs estimated_prior then verified_community then verified_physical. |