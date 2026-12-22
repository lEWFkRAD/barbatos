# MOD-1145: AI-Assisted Hill Climb Agent for Barbatos

**Status:** Implemented (`tools/barbatos_hill_climb_agent.py`, integrated via `tools/barbatos_install.py`)
**Depends on:** `profiles/hardware-profile.schema.v1.json`, `profiles/initial-priors.v1.json`, `tools/barbatos_tune.py`, `tools/barbatos_install.py`, `tools/barbatos_receipt.py`

## Overview

`barbatos_hill_climb_agent.py` implements an iterative, hypothesis-driven tuning loop modeled on the Glimmer hill climb run on `onyx`. It tunes Barbatos runtime engine knobs for the customer's exact GPU/system while enforcing hard thermal, VRAM, parity, and autonomy boundaries.

```text
probe hardware
  -> idle & AC power gate (GPU util < 15%, temp < 60C, on AC)
  -> hardware class check (unknown hardware first run -> PendingApproval)
  -> capture byte-exact pre-session LKG snapshot
  -> measure baseline incumbent (parity canary + micro-scorecard)
  -> loop (<= 12 trials, <= 600s):
       propose candidate (heuristic or local loopback LLM agent)
       -> autonomy boundary gate (out-of-envelope -> PendingApproval, refuse to apply)
       -> capture byte-exact pre-trial LKG snapshot
       -> measure candidate on scratch bind (127.0.0.1:8123)
       -> enforce hard gates: thermal <= 85C, free VRAM >= min_free_vram_gib, parity == PASS
          * violation / crash / timeout -> automatic byte-identical rollback to LKG
       -> compare composite score against incumbent (gain >= 1.0%)
          * insufficient gain or regression -> reject, preserve byte-identical LKG
          * verified strictly better -> atomic swap active-profile.json + turbofit-ceiling.json
  -> emit structured JSON report + customer-visible Markdown report
  -> (opt-in only) emit sanitized zero-PII telemetry receipt
```

## Autonomy Boundary

| Scope | Policy | Behavior |
|---|---|---|
| **Runtime engine knobs inside prior envelope** (`qsa_split_k`, `moe_m_tile`, `prefill_chunk_rows`, `dflash2_*`, `cuda_graphs`, `kv_quant`, `tir_enabled`, Blackwell Ultra V2 knobs, and non-expanding `slots`/`max_ctx`/`moe_expert_budget_gib`) when idle & on AC power | **Autonomous** | Measured on scratch bind (`127.0.0.1:8123`) and promoted atomically ONLY when parity canary passes, thermal <= `min(prior.max_temp_c, 85°C)`, free VRAM >= `prior.min_free_vram_gib`, and composite gain >= `1.0%`. |
| **Raising thermal ceiling or relaxing VRAM reserve** (`safety_envelope` expansion, or increasing `slots`/`max_ctx`/`moe_expert_budget_gib` above prior ceiling) | **Approval Required** | Emits a digest-bound `PendingApproval` (`category: safety_envelope_expansion`) with rationale, risk, and current vs requested bounds. Refuses to apply until explicitly approved. |
| **Model class or model pack changes** (`model_target` mutation) | **Approval Required** | Emits a `PendingApproval` (`category: model_pack_change`) and refuses to apply until explicitly approved. |
| **Driver / OS / system changes** | **Approval Required** | Emits a `PendingApproval` (`category: driver_change`) and refuses to apply until explicitly approved. |
| **First run on an unknown hardware class** | **Approval Required** | Emits a `PendingApproval` (`category: unknown_hardware_first_run`) and pauses tuning until the customer approves running on that hardware class. |

## Automatic & Explicit Rollback

All snapshots are stored under `<config_dir>/hill-climb/snapshots/` using atomic byte writes (`tmp -> fsync -> os.replace -> dir fsync`) with raw-file SHA-256 verification.

1. **Automatic rollback:** Before every trial, `active-profile.json` (and `turbofit-ceiling.json` if present) is snapshotted byte-for-byte. Any thermal violation, VRAM violation, parity canary failure, crash/timeout, or post-promotion verification failure immediately restores the byte-identical pre-trial LKG snapshot, verifies SHA-256 equality, and logs a `RollbackEvent`.
2. **Explicit rollback:** Customers can restore the prior known-good profile at any time:

```bash
python3 tools/barbatos_hill_climb_agent.py rollback --config-dir ~/.config/barbatos
# or via barbatos_install.py:
python3 tools/barbatos_install.py rollback --config-dir ~/.config/barbatos
```

Supported `--target` values:
- `prior` (default): restores `current_lkg` if `active-profile.json` was altered/corrupted, or restores `pre-session` if the session promoted a new profile.
- `pre-session`: always restores the byte-identical profile captured before the hill climb session began.
- `last-known-good`: restores the latest verified LKG snapshot.

## CLI Reference

```bash
# Run a simulated / dry-run hill climb session (CI-safe)
python3 tools/barbatos_hill_climb_agent.py run \
  --config-dir ~/.config/barbatos \
  --profile-id sm86-rtx3090-24g-glimmer-v1 \
  --dry-run --assume-idle

# Run live against staging scratch server (127.0.0.1:8123; live serving port untouched)
python3 tools/barbatos_hill_climb_agent.py run \
  --config-dir ~/.config/barbatos \
  --live --model-path /path/to/model.basalt

# Inspect or approve PendingApproval proposals
python3 tools/barbatos_hill_climb_agent.py approvals --config-dir ~/.config/barbatos
python3 tools/barbatos_hill_climb_agent.py approvals --config-dir ~/.config/barbatos --approve <proposal_id>

# View the latest customer-visible report (Markdown or JSON)
python3 tools/barbatos_hill_climb_agent.py report --config-dir ~/.config/barbatos --format markdown
python3 tools/barbatos_hill_climb_agent.py report --config-dir ~/.config/barbatos --format json

# Roll back explicitly to byte-identical prior known-good profile
python3 tools/barbatos_hill_climb_agent.py rollback --config-dir ~/.config/barbatos
```

## Customer-Visible Reports & Zero-PII Telemetry

Every session writes both:
- `<config_dir>/hill-climb/last-report.json` — structured machine-readable receipt/report.
- `<config_dir>/hill-climb/last-report.md` — clean human-readable customer report showing:
  - Baseline vs final metrics (C1 decode tok/s, cold prefill tok/s, warm reuse tok/s, short TTFT ms, composite score, GPU temp & thermal headroom, free VRAM & VRAM headroom, parity canary status).
  - Every accepted change with gain % and rationale.
  - Every rejected proposal with exact rejection reason.
  - Every automatic or explicit rollback exercised (with SHA-256 byte-identity proof).
  - Every pending approval proposal with rationale, risk, and approval command.

**Telemetry is OFF by default.** Only when `--telemetry-opt-in` (or `BARBATOS_TELEMETRY_OPT_IN=1`) is explicitly enabled does the agent emit `<config_dir>/hill-climb/telemetry-receipt.json`, sanitized and strictly validated via `tools/barbatos_receipt.py` (zero PII, zero prompts, zero filesystem paths, zero hostnames). Local LLM proposer mode (`--llm-url`) is strictly restricted to loopback addresses (`127.0.0.1`, `localhost`, `::1`).
