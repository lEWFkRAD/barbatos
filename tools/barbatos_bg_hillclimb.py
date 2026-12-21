#!/usr/bin/env python3
"""Opt-in background hillclimb runner around barbatos_tune.py (MOD-810 / MOD-811).

Wraps the existing tuner (`tools/barbatos_tune.py`) and installer promotion gate
(`tools/barbatos_install.py`) without rewriting them:
  - Opt-in only (default OFF): requires `--background-hillclimb` or
    `BARBATOS_BACKGROUND_HILLCLIMB=1`.
  - Sustained idle gate: GPU utilization <15% AND temp <60C AND on AC power
    continuously for 60s (`--idle-window-sec`).
  - Hard safety caps: max 12 trials, max 10 minutes per session, scratch bind
    strictly `127.0.0.1:8123` only so the live server is never touched.
  - Atomic promotion: emits a session receipt every run and promotes
    `active-profile.json` ONLY when `parity_canary_passed` is true AND
    composite score improves >= 1.0%.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from typing import Any, Callable, Dict, List, Optional, Tuple

_TOOLS_DIR = pathlib.Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import barbatos_install  # noqa: E402

ENV_OPT_IN = "BARBATOS_BACKGROUND_HILLCLIMB"
SCRATCH_BIND = "127.0.0.1:8123"
MAX_TRIALS_CAP = 12
MAX_MINUTES_CAP = 10.0
MIN_GAIN_PCT_REQUIRED = 1.0
DEFAULT_IDLE_WINDOW_SEC = 60.0
DEFAULT_IDLE_POLL_SEC = 5.0

EXIT_OK = 0
EXIT_NOT_ENABLED = 0
EXIT_VALIDATION = 2
EXIT_NOT_IDLE = 10
EXIT_TUNE_FAILED = 12


def is_opt_in_enabled(cli_flag: bool, env: Optional[Dict[str, str]] = None) -> bool:
    if cli_flag:
        return True
    env_map = env if env is not None else os.environ
    val = (env_map.get(ENV_OPT_IN) or "").strip().lower()
    return val in ("1", "true", "yes", "on")


def probe_idle_once() -> Tuple[bool, Dict[str, Any]]:
    """Call barbatos_install.cmd_idle_check and return (idle_ready, payload)."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = barbatos_install.cmd_idle_check(argparse.Namespace())
    raw = buf.getvalue().strip()
    try:
        payload = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        payload = {"idle_ready": False, "reasons": ["invalid_idle_check_json"]}
    return (rc == 0 and bool(payload.get("idle_ready"))), payload


def wait_for_sustained_idle(
    window_sec: float = DEFAULT_IDLE_WINDOW_SEC,
    poll_sec: float = DEFAULT_IDLE_POLL_SEC,
    probe_fn: Callable[[], Tuple[bool, Dict[str, Any]]] = probe_idle_once,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> Tuple[bool, List[Dict[str, Any]]]:
    """Require GPU <15% util, <60C, and AC power continuously for `window_sec`."""
    samples: List[Dict[str, Any]] = []
    start = monotonic_fn()
    step = max(0.0, poll_sec)
    while True:
        ready, payload = probe_fn()
        samples.append(payload)
        if not ready:
            return False, samples
        elapsed = monotonic_fn() - start
        if elapsed >= window_sec:
            return True, samples
        remaining = window_sec - elapsed
        if step > 0:
            sleep_fn(min(step, remaining))
        else:
            # Zero-poll mode is only permitted when window_sec <= 0; fail closed otherwise
            # so callers cannot bypass a sustained idle window by passing --idle-poll-sec 0.
            return (window_sec <= 0), samples


def validate_session_caps(
    bind: str,
    max_trials: int,
    max_minutes: float,
    min_gain_pct: float,
    idle_window_sec: float = DEFAULT_IDLE_WINDOW_SEC,
    idle_poll_sec: float = DEFAULT_IDLE_POLL_SEC,
) -> Optional[str]:
    if bind != SCRATCH_BIND:
        return f"scratch bind must be strictly '{SCRATCH_BIND}' (got '{bind}'); live server must remain untouched"
    if max_trials < 1 or max_trials > MAX_TRIALS_CAP:
        return f"max_trials must be in 1..={MAX_TRIALS_CAP} (got {max_trials})"
    if max_minutes <= 0 or max_minutes > MAX_MINUTES_CAP:
        return f"max_minutes must be in (0, {MAX_MINUTES_CAP}] (got {max_minutes})"
    if min_gain_pct < MIN_GAIN_PCT_REQUIRED:
        return f"min_gain_pct must be >= {MIN_GAIN_PCT_REQUIRED}% (got {min_gain_pct})"
    if idle_window_sec < 0:
        return f"idle_window_sec must be >= 0 (got {idle_window_sec})"
    if idle_window_sec > 0 and idle_poll_sec <= 0:
        return f"idle_poll_sec must be > 0 when idle_window_sec > 0 (got {idle_poll_sec})"
    return None


def _run_tuner_subprocess(
    *,
    tune_script: pathlib.Path,
    model_path: Optional[str],
    barbatos_bin: str,
    preset: str,
    max_trials: int,
    min_gain_pct: float,
    timeout_sec: float,
    out_profile: pathlib.Path,
    out_receipt: pathlib.Path,
    dry_run: bool,
) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable,
        str(tune_script),
        "run",
        "--bind",
        SCRATCH_BIND,
        "--preset",
        preset,
        "--max-trials",
        str(max_trials),
        "--min-gain-pct",
        str(min_gain_pct),
        "--out-profile",
        str(out_profile),
        "--out-receipt",
        str(out_receipt),
    ]
    if dry_run:
        cmd.append("--dry-run")
    else:
        if not model_path:
            raise ValueError("--model-path is required when not running in --dry-run mode")
        cmd.extend(["--model-path", model_path, "--barbatos-bin", barbatos_bin])
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)


def run_background_session(
    args: argparse.Namespace,
    *,
    env: Optional[Dict[str, str]] = None,
    probe_fn: Callable[[], Tuple[bool, Dict[str, Any]]] = probe_idle_once,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    tuner_runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Tuple[int, Dict[str, Any]]:
    # 1. Opt-in gate (default OFF)
    if not is_opt_in_enabled(bool(args.background_hillclimb), env=env):
        return EXIT_NOT_ENABLED, {
            "step": "background_hillclimb",
            "ran": False,
            "promoted": False,
            "reason": "opt_in_disabled",
            "hint": f"Pass --background-hillclimb or set {ENV_OPT_IN}=1 to enable.",
        }

    # 2. Hard cap validation (12 trials, 10 minutes, 127.0.0.1:8123 only, >=1% gain, positive idle poll)
    cap_err = validate_session_caps(
        args.bind,
        args.max_trials,
        args.max_minutes,
        args.min_gain_pct,
        idle_window_sec=args.idle_window_sec,
        idle_poll_sec=args.idle_poll_sec,
    )
    if cap_err:
        return EXIT_VALIDATION, {
            "step": "background_hillclimb",
            "ran": False,
            "promoted": False,
            "reason": "cap_violation",
            "error": cap_err,
        }

    # 3. Sustained idle gate (GPU <15%, temp <60C, AC power for idle_window_sec)
    idle_ok, idle_samples = wait_for_sustained_idle(
        window_sec=args.idle_window_sec,
        poll_sec=args.idle_poll_sec,
        probe_fn=probe_fn,
        sleep_fn=sleep_fn,
        monotonic_fn=monotonic_fn,
    )
    if not idle_ok:
        last = idle_samples[-1] if idle_samples else {}
        return EXIT_NOT_IDLE, {
            "step": "background_hillclimb",
            "ran": False,
            "promoted": False,
            "reason": "not_idle",
            "idle_samples": len(idle_samples),
            "last_idle_check": last,
        }

    config_dir = pathlib.Path(args.config_dir).expanduser()
    receipts_dir = pathlib.Path(args.receipts_dir).expanduser() if args.receipts_dir else (config_dir / "receipts")
    receipts_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    final_receipt_path = receipts_dir / f"bg-hillclimb-{ts}.json"

    runner_fn = tuner_runner or _run_tuner_subprocess
    tune_script = _TOOLS_DIR / "barbatos_tune.py"
    timeout_sec = float(args.max_minutes) * 60.0

    with tempfile.TemporaryDirectory(prefix="barbatos-bg-hillclimb-") as tmp:
        tmp_dir = pathlib.Path(tmp)
        cand_profile_path = tmp_dir / "candidate-profile.json"
        raw_receipt_path = tmp_dir / "raw-receipt.json"

        try:
            proc = runner_fn(
                tune_script=tune_script,
                model_path=args.model_path,
                barbatos_bin=args.barbatos_bin,
                preset=args.preset,
                max_trials=args.max_trials,
                min_gain_pct=args.min_gain_pct,
                timeout_sec=timeout_sec,
                out_profile=cand_profile_path,
                out_receipt=raw_receipt_path,
                dry_run=bool(args.dry_run),
            )
        except subprocess.TimeoutExpired:
            receipt = {
                "schema_version": "1.0.0",
                "mode": "background_hillclimb",
                "scratch_bind": SCRATCH_BIND,
                "live_server_untouched": True,
                "status": "timeout",
                "max_minutes_cap": args.max_minutes,
                "promoted": False,
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            barbatos_install._atomic_write_json(final_receipt_path, receipt)
            return EXIT_TUNE_FAILED, {
                "step": "background_hillclimb",
                "ran": True,
                "promoted": False,
                "reason": "timeout",
                "receipt_path": str(final_receipt_path),
            }

        if proc.returncode != 0 or not cand_profile_path.is_file() or not raw_receipt_path.is_file():
            receipt = {
                "schema_version": "1.0.0",
                "mode": "background_hillclimb",
                "scratch_bind": SCRATCH_BIND,
                "live_server_untouched": True,
                "status": "tune_failed",
                "returncode": proc.returncode,
                "stderr_tail": (proc.stderr or "")[-600:],
                "promoted": False,
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            barbatos_install._atomic_write_json(final_receipt_path, receipt)
            return EXIT_TUNE_FAILED, {
                "step": "background_hillclimb",
                "ran": True,
                "promoted": False,
                "reason": "tune_failed",
                "returncode": proc.returncode,
                "receipt_path": str(final_receipt_path),
            }

        raw_receipt = json.loads(raw_receipt_path.read_text(encoding="utf-8"))
        # Parity canary must be explicitly true to allow promotion; --dry-run never promotes.
        parity_passed = raw_receipt.get("parity_canary_passed") is True
        raw_receipt["mode"] = "background_hillclimb"
        raw_receipt["scratch_bind"] = SCRATCH_BIND
        raw_receipt["live_server_untouched"] = True
        raw_receipt["idle_samples"] = len(idle_samples)
        raw_receipt["dry_run"] = bool(args.dry_run)
        raw_receipt["hard_caps"] = {
            "max_trials": args.max_trials,
            "max_minutes": args.max_minutes,
            "min_gain_pct": args.min_gain_pct,
            "scratch_bind": SCRATCH_BIND,
        }

        promoted = False
        if args.dry_run:
            promote_reason = "dry_run"
        elif not parity_passed:
            promote_reason = "parity_canary_not_passed"
        else:
            promo_args = argparse.Namespace(
                candidate_profile=str(cand_profile_path),
                candidate_receipt=str(raw_receipt_path),
                config_dir=str(config_dir),
                min_gain_pct=float(args.min_gain_pct),
                force=False,
            )
            p_buf = io.StringIO()
            with redirect_stdout(p_buf):
                promo_rc = barbatos_install.cmd_promote(promo_args)
            if promo_rc == 0:
                promoted = True
                promote_reason = "promoted"
            else:
                promote_reason = "gain_below_threshold_or_validation_failed"

        raw_receipt["promoted"] = promoted
        raw_receipt["promote_reason"] = promote_reason
        barbatos_install._atomic_write_json(final_receipt_path, raw_receipt)

        return EXIT_OK, {
            "step": "background_hillclimb",
            "ran": True,
            "promoted": promoted,
            "promote_reason": promote_reason,
            "scratch_bind": SCRATCH_BIND,
            "live_server_untouched": True,
            "receipt_path": str(final_receipt_path),
            "trials_run": raw_receipt.get("trials_run"),
        }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Opt-in idle background hillclimb runner around barbatos_tune.py (MOD-810)."
    )
    ap.add_argument(
        "--background-hillclimb",
        action="store_true",
        default=False,
        help=f"Explicitly opt in to background hillclimb (default OFF; or set {ENV_OPT_IN}=1).",
    )
    ap.add_argument("--bind", default=SCRATCH_BIND, help=f"Scratch bind address (must be {SCRATCH_BIND}).")
    ap.add_argument("--max-trials", type=int, default=MAX_TRIALS_CAP, help=f"Max trials per session (cap {MAX_TRIALS_CAP}).")
    ap.add_argument("--max-minutes", type=float, default=MAX_MINUTES_CAP, help=f"Max session wall time in minutes (cap {MAX_MINUTES_CAP}).")
    ap.add_argument("--min-gain-pct", type=float, default=MIN_GAIN_PCT_REQUIRED, help="Minimum composite score gain pct (>=1.0).")
    ap.add_argument("--idle-window-sec", type=float, default=DEFAULT_IDLE_WINDOW_SEC, help="Continuous idle window before starting (default 60s).")
    ap.add_argument("--idle-poll-sec", type=float, default=DEFAULT_IDLE_POLL_SEC, help="Idle poll interval in seconds (default 5s).")
    ap.add_argument("--preset", default="mixed", help="Workload preset passed to barbatos_tune.py.")
    ap.add_argument("--model-path", default=None, help="Path to .basalt pack (required unless --dry-run).")
    ap.add_argument("--barbatos-bin", default="barbatos", help="Barbatos binary path for scratch staging.")
    ap.add_argument("--dry-run", action="store_true", default=False, help="Run tuner in --dry-run mode.")
    ap.add_argument("--config-dir", default=str(barbatos_install.default_config_dir()), help="Barbatos config dir containing active-profile.json.")
    ap.add_argument("--receipts-dir", default=None, help="Directory to write background session receipts.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    rc, summary = run_background_session(args)
    print(json.dumps(summary, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
