#!/usr/bin/env python3
"""MOD-19 first-run store installer bootstrap + TurboFit ceiling handoff.

Contract: docs/INSTALLER-TURBOFIT-INTEGRATION.md (MOD-19). All tuning logic is
reused from tools/barbatos_tune.py (MOD-18); this module owns only the
installer-side file handoff:

  bootstrap   Probe hardware, match the highest-scoring initial prior (<2s),
              re-verify its canonical SHA-256, and atomically write
              ~/.config/barbatos/active-profile.json (drop-in for
              `barbatos serve --profile`) plus turbofit-ceiling.json (the
              MOD-19 TurboFit healing ceiling contract).

  idle-check  Report whether the GPU is idle and safe for optional background
              hillclimbing (nvidia-smi utilization/temperature + AC power).

  promote     Verify a hillclimb candidate profile + receipt (parity canary,
              canonical SHA-256 integrity, minimum composite-score gain) and
              atomically swap in the better active profile, regenerating the
              TurboFit ceiling so healing targets the new higher ceiling.

Stdlib-only, Python 3.10+. Exit codes: 0 = ok / idle-ready, 1 = validation or
IO failure, 3 = SHA-256 mismatch, 10 = idle-check not ready.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

# Cleanly reuse the MOD-18 tune library regardless of the caller's cwd.
_TOOLS_DIR = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _TOOLS_DIR.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from barbatos_tune import (  # noqa: E402
    _probe_macos_free_ram_gib,
    build_turbofit_ceiling,
    canonical_profile_sha256,
    probe_hardware,
    select_starting_prior,
)

DEFAULT_REGISTRY = _REPO_ROOT / "profiles" / "initial-priors.v1.json"
DEFAULT_CONFIG_DIR = pathlib.Path.home() / ".config" / "barbatos"
ACTIVE_PROFILE_NAME = "active-profile.json"
TURBOFIT_CEILING_NAME = "turbofit-ceiling.json"

# MOD-19 idle-check gates (docs/INSTALLER-TURBOFIT-INTEGRATION.md section 4).
IDLE_UTIL_MAX_PCT = 15.0
IDLE_TEMP_MAX_C = 60.0

EXIT_VALIDATION = 1
EXIT_SHA_MISMATCH = 3
EXIT_NOT_IDLE = 10

# MOD-807 VRAM rungs (free-VRAM GiB, label), highest first. A rung is only
# selectable when free VRAM clears it; the pack for a rung must fit alongside
# the safety envelope's min_free_vram_gib (checked in resolve_pack).
VRAM_RUNGS: Tuple[Tuple[float, str], ...] = (
    (48.0, "48gb"),
    (32.0, "32gb"),
    (24.0, "24gb"),
    (16.0, "16gb"),
    (10.0, "10gb"),
    (6.0, "6gb"),
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    """Durably write JSON: unique same-dir temp file -> fsync -> os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    data = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, data)
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.close(fd)
    os.replace(tmp, path)
    # fsync the containing directory so the rename itself is durable.
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _matched_via(hw: Dict[str, Any], prior: Dict[str, Any]) -> str:
    """Classify the registry match as `exact` or `nearest_neighbor`."""
    fp = prior.get("hardware_fingerprint", {})
    core_ok = all(
        fp.get(k) == hw.get(k) for k in ("vendor", "arch_tag", "mem_class", "gpu_count")
    )
    reg_model = str(fp.get("gpu_model", "")).strip().lower()
    det_model = str(hw.get("gpu_model", "")).strip().lower()
    if not reg_model or not det_model:
        return "nearest_neighbor"
    # Strip leading "nvidia " / "geforce " vendor prefixes for exact model match
    def _norm(m: str) -> str:
        for pfx in ("nvidia ", "geforce "):
            if m.startswith(pfx):
                m = m[len(pfx):]
        return " ".join(m.split())
    model_ok = _norm(reg_model) == _norm(det_model)
    return "exact" if (core_ok and model_ok) else "nearest_neighbor"


def _load_json_object(path: pathlib.Path, what: str) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(f"error: {what} not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise SystemExit(f"error: {what} is not valid JSON ({path}): {exc}") from None
    if not isinstance(payload, dict):
        raise SystemExit(f"error: {what} must be a JSON object: {path}")
    return payload


def _verify_candidate_profile(candidate: Dict[str, Any]) -> str:
    """Re-verify canonical SHA-256 integrity; return the computed hash.

    Exits 3 (EXIT_SHA_MISMATCH) on missing/mismatched SHA or structural failure,
    per the MOD-19 never-launch-on-unverified-profile rule.
    """
    try:
        computed = canonical_profile_sha256(candidate)
    except (KeyError, TypeError) as exc:
        print(
            f"error: candidate profile is missing required sections "
            f"(hardware_fingerprint/model_target/runtime_config): {exc}",
            file=sys.stderr,
        )
        raise SystemExit(EXIT_SHA_MISMATCH) from None
    recorded = candidate.get("provenance", {}).get("profile_sha256")
    if not recorded:
        print(
            "error: candidate profile is missing provenance.profile_sha256",
            file=sys.stderr,
        )
        raise SystemExit(EXIT_SHA_MISMATCH)
    if str(recorded).lower() != computed.lower():
        print(
            f"error: candidate profile SHA-256 mismatch: "
            f"provenance={recorded} computed={computed}",
            file=sys.stderr,
        )
        raise SystemExit(EXIT_SHA_MISMATCH)
    return computed


# ---------------------------------------------------------------------------
# MOD-807: .basalt pack by free-VRAM rung, SHA-256 verified before launch
# ---------------------------------------------------------------------------


def _free_vram_gib(hw: Dict[str, Any]) -> float:
    """Free VRAM for rung selection; fall back to total VRAM if probe gave none."""
    try:
        free = float(hw.get("free_vram_gib") or 0.0)
    except (TypeError, ValueError):
        free = 0.0
    if free > 0:
        return free
    try:
        return float(hw.get("vram_gib") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def select_vram_rung(free_vram_gib: float) -> Optional[str]:
    """Highest VRAM rung label whose minimum free VRAM fits, else None."""
    for minimum, label in VRAM_RUNGS:
        if free_vram_gib >= minimum:
            return label
    return None


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_pack(
    hw: Dict[str, Any], prior: Dict[str, Any], args: argparse.Namespace
) -> Optional[Dict[str, Any]]:
    """Resolve the .basalt pack for this hardware's free-VRAM rung.

    Source precedence: --pack-url/--pack-file, BARBATOS_PACK_URL/
    BARBATOS_PACK_FILE, then the registry row's model_target
    (primary_pack_url / primary_pack_file). Expected SHA-256 comes from
    --pack-sha256, BARBATOS_PACK_SHA256, or primary_pack_sha256.

    Returns None when no source is configured and packs are not required
    (registry rows without a pinned pack keep the MOD-19 behaviour). Raises
    ValueError when a source exists but is unpinned, below the smallest
    rung, or would leave less than safety_envelope.min_free_vram_gib free.
    """
    mt = prior.get("model_target", {}) or {}
    url = getattr(args, "pack_url", None) or os.environ.get("BARBATOS_PACK_URL") or mt.get("primary_pack_url")
    local = getattr(args, "pack_file", None) or os.environ.get("BARBATOS_PACK_FILE") or mt.get("primary_pack_file") or mt.get("primary_pack_path")
    expected = (
        getattr(args, "pack_sha256", None)
        or os.environ.get("BARBATOS_PACK_SHA256")
        or mt.get("primary_pack_sha256")
    )
    free = _free_vram_gib(hw)
    if getattr(args, "free_vram_gib", None) is not None:
        free = float(args.free_vram_gib)
    if not url and not local:
        if getattr(args, "require_pack", False):
            raise ValueError(
                f"no .basalt pack source for '{prior['profile_id']}': pass "
                "--pack-url/--pack-file or pin model_target.primary_pack_url"
            )
        return None
    rung = select_vram_rung(free)
    if rung is None:
        raise ValueError(f"free VRAM {free:g} GiB is below the smallest {VRAM_RUNGS[-1][1]} rung")
    if not expected or not isinstance(expected, str) or len(expected.strip()) != 64:
        raise ValueError(
            f"pack for '{prior['profile_id']}' has no pinned 64-hex SHA-256: "
            "pass --pack-sha256 or pin model_target.primary_pack_sha256 "
            "(never launch on an unverified pack)"
        )
    envelope = prior.get("safety_envelope", {}) or {}
    try:
        min_free = float(envelope.get("min_free_vram_gib", 0.0))
    except (TypeError, ValueError):
        min_free = 0.0
    if free < min_free:
        raise ValueError(
            f"free VRAM {free:g} GiB below safety envelope min_free_vram_gib "
            f"{min_free:g} for '{prior['profile_id']}'"
        )
    raw_name = pathlib.PurePosixPath(str(url or local)).name
    filename = raw_name if raw_name.endswith(".basalt") else f"{raw_name}.basalt"
    pack_dir = pathlib.Path(getattr(args, "pack_dir", None) or os.environ.get("BARBATOS_PACK_DIR") or "").expanduser() if getattr(args, "pack_dir", None) or os.environ.get("BARBATOS_PACK_DIR") else pathlib.Path(getattr(args, "config_dir")).expanduser() / "packs"
    return {
        "rung": rung,
        "url": str(url) if url else None,
        "local_source": str(local) if local else None,
        "expected_sha256": expected.strip().lower(),
        "filename": filename,
        "dest": str(pack_dir / filename),
        "profile_id": prior["profile_id"],
    }


def fetch_and_verify_pack(spec: Dict[str, Any]) -> pathlib.Path:
    """Download/copy the pack to spec['dest'] and verify SHA-256 before it lands.

    Bytes go to a same-dir temp file and are only os.replace()'d into place
    after the hash matches; a mismatch raises ValueError and leaves any
    previously verified dest untouched. A dest that already verifies is reused.
    """
    dest = pathlib.Path(spec["dest"])
    expected = str(spec["expected_sha256"]).lower()
    if dest.exists():
        try:
            if _sha256_file(dest).lower() == expected:
                return dest
        except OSError:
            pass
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{time.time_ns()}.tmp"
    digest = hashlib.sha256()
    try:
        if spec.get("local_source"):
            src = pathlib.Path(spec["local_source"]).expanduser()
            if not src.is_file():
                raise ValueError(f"pack source not found: {src}")
            with src.open("rb") as fh, open(tmp, "wb") as out:
                while chunk := fh.read(1024 * 1024):
                    digest.update(chunk)
                    out.write(chunk)
        elif spec.get("url"):
            req = urllib.request.Request(str(spec["url"]), headers={"User-Agent": "barbatos-install"})
            with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
                while chunk := resp.read(1024 * 1024):
                    digest.update(chunk)
                    out.write(chunk)
        else:  # pragma: no cover - resolve_pack guarantees one source
            raise ValueError("pack spec has neither url nor local_source")
    except (OSError, urllib.error.URLError) as exc:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"failed fetching pack from {spec.get('url') or spec.get('local_source')}: {exc}") from exc
    actual = digest.hexdigest().lower()
    if actual != expected:
        tmp.unlink(missing_ok=True)
        raise ValueError(
            f"pack SHA-256 mismatch for '{spec['profile_id']}': expected={expected} computed={actual}"
        )
    os.replace(tmp, dest)
    return dest


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------


def _build_mod19_ceiling(hw: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, Any]:
    """Build the MOD-19 TurboFit healing ceiling contract."""
    ceiling = build_turbofit_ceiling(hw, profile)
    ceiling["zero_kill_invariant"] = True
    ceiling["heal_target"] = "ceiling"
    ceiling["step_down_order"] = ["context", "slots", "model_class", "unload"]
    return ceiling


def cmd_bootstrap(args: argparse.Namespace) -> int:
    """Step 1: probe + match prior (<2s). Step 2: verify SHA + atomic writes."""
    registry = pathlib.Path(args.registry).expanduser()
    if not registry.exists():
        print(f"error: priors registry not found: {registry}", file=sys.stderr)
        return EXIT_VALIDATION

    started = time.perf_counter()
    try:
        hw = probe_hardware()
        prior = select_starting_prior(
            hw, registry, model=args.model, profile_id=args.profile_id
        )
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"error: hardware probe / prior selection failed: {exc}", file=sys.stderr)
        return EXIT_VALIDATION
    probe_ms = round((time.perf_counter() - started) * 1000.0, 1)
    if probe_ms > 2000.0:
        print(f"WARN: probe+match took {probe_ms}ms (>2s contract)", file=sys.stderr)

    # Step 2a: re-verify canonical SHA-256 before anything is written.
    sha256 = canonical_profile_sha256(prior)
    recorded_sha = prior.get("provenance", {}).get("profile_sha256")
    if recorded_sha and str(recorded_sha).lower() != sha256.lower():
        print(
            f"error: registry prior SHA-256 mismatch for '{prior['profile_id']}': "
            f"recorded={recorded_sha} computed={sha256}",
            file=sys.stderr,
        )
        return EXIT_SHA_MISMATCH

    # MOD-807 Step 2: pick the .basalt pack by free-VRAM rung and SHA-256
    # verify it BEFORE writing anything, so serve is never launched on an
    # unverified pack/profile. Dry-run resolves only (no download/write).
    try:
        pack_spec = resolve_pack(hw, prior, args)
    except ValueError as exc:
        print(f"error: pack selection failed: {exc}", file=sys.stderr)
        return EXIT_SHA_MISMATCH if "SHA-256" in str(exc) else EXIT_VALIDATION
    pack_info: Optional[Dict[str, Any]] = None
    if pack_spec is not None:
        pack_info = {
            "rung": pack_spec["rung"],
            "filename": pack_spec["filename"],
            "dest": pack_spec["dest"],
            "source": pack_spec.get("url") or pack_spec.get("local_source"),
            "expected_sha256": pack_spec["expected_sha256"],
            "verified": False,
        }
        if not args.dry_run:
            try:
                fetched = fetch_and_verify_pack(pack_spec)
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return EXIT_SHA_MISMATCH if "SHA-256" in str(exc) else EXIT_VALIDATION
            pack_info["verified"] = True
            pack_info["path"] = str(fetched)
            provenance = prior.setdefault("provenance", {})
            provenance["pack_path"] = str(fetched)
            provenance["pack_sha256"] = pack_spec["expected_sha256"]
            provenance["pack_rung"] = pack_spec["rung"]

    config_dir = pathlib.Path(args.config_dir).expanduser()
    active_path = config_dir / ACTIVE_PROFILE_NAME
    ceiling_path = config_dir / TURBOFIT_CEILING_NAME

    # The active profile is the schema v1.0.0 registry row itself, stamped with
    # installer provenance (doc section 3 step 1). Canonical SHA covers only
    # hardware_fingerprint/model_target/runtime_config, so stamping provenance
    # keeps the hash valid for `barbatos serve --profile` MOD-17 validation.
    active_profile = prior
    provenance = active_profile.setdefault("provenance", {})
    provenance["source"] = "installer:first-run"
    provenance["profile_sha256"] = sha256

    ceiling = _build_mod19_ceiling(hw, prior)

    written: List[str] = []
    if not args.dry_run:
        try:
            _atomic_write_json(active_path, active_profile)
            _atomic_write_json(ceiling_path, ceiling)
        except OSError as exc:
            print(f"error: failed writing config files: {exc}", file=sys.stderr)
            return EXIT_VALIDATION
        written = [str(active_path), str(ceiling_path)]

    next_command = f"barbatos serve --profile {active_path}"
    summary = {
        "step": "bootstrap",
        "dry_run": bool(args.dry_run),
        "detected_hardware": hw,
        "probe_ms": probe_ms,
        "profile_id": prior["profile_id"],
        "matched_via": _matched_via(hw, prior),
        "prior_status": prior.get("provenance", {}).get("status"),
        "sha256": sha256,
        "free_vram_gib": _free_vram_gib(hw),
        "vram_rung": pack_info["rung"] if pack_info else select_vram_rung(_free_vram_gib(hw)),
        "pack": pack_info,
        "config_dir": str(config_dir),
        "written": written,
        "paths": {
            "active_profile": str(active_path),
            "turbofit_ceiling": str(ceiling_path),
        },
        "next_command": next_command,
    }

    if args.json:
        print(json.dumps(summary))
    else:
        print(
            f"BARBATOS_INSTALL_MATCH profile_id={prior['profile_id']} "
            f"matched_via={summary['matched_via']}"
        )
        print(
            f"Detected hardware: {hw['vendor']} / {hw['arch_tag']} / {hw['gpu_model']} "
            f"({hw['gpu_count']} x {hw['vram_gib']} GiB, {hw['bandwidth_gbps']} GB/s, "
            f"probe {probe_ms}ms)"
        )
        print(
            f"Selected prior: {prior['profile_id']} "
            f"(status={summary['prior_status']}, sha256={sha256})"
        )
        verb = "Would write" if args.dry_run else "Wrote"
        print(f"{verb}: {active_path}")
        print(f"{verb}: {ceiling_path}")
        print(f"Next: {next_command}")
    return 0


# ---------------------------------------------------------------------------
# idle-check
# ---------------------------------------------------------------------------


def _on_ac_power() -> Tuple[bool, str]:
    """AC power state on Linux (/sys/class/power_supply) and macOS (pmset)."""
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["pmset", "-g", "batt"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
            if "'Battery Power'" in out:
                return False, "battery"
            if "'AC Power'" in out:
                return True, "ac"
        except (OSError, subprocess.SubprocessError):
            pass
        return True, "macos host: assumed on AC power"
    if sys.platform != "linux":
        return True, "non-linux host: assumed on AC power"
    batteries: List[pathlib.Path] = []
    for supply in sorted(glob.glob("/sys/class/power_supply/*")):
        supply_dir = pathlib.Path(supply)
        try:
            ptype = (supply_dir / "type").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if ptype == "Battery":
            batteries.append(supply_dir)
    if not batteries:
        return True, "no battery present (desktop): on_ac_power defaults to true"
    online = False
    for battery in batteries:
        try:
            online = online or (battery / "online").read_text(encoding="utf-8").strip() == "1"
        except OSError:
            continue
    return online, "battery" if not online else "ac"


def cmd_idle_check(_args: argparse.Namespace) -> int:
    """MOD-19 background-hillclimb readiness gate. Exit 0 ready, 10 not ready."""
    reasons: List[str] = []
    gpu_util_pct: Optional[float] = None
    gpu_temp_c: Optional[float] = None
    free_vram_gib: Optional[float] = None

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,temperature.gpu,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        out = ""

    if out:
        # First GPU line drives the gate, matching barbatos_tune.probe_hardware.
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        try:
            gpu_util_pct = float(parts[0])
            gpu_temp_c = float(parts[1])
            free_vram_gib = round(float(parts[2]) / 1024.0, 2)
        except (ValueError, IndexError):
            out = ""

    if not out:
        if sys.platform == "darwin" and os.uname().machine.lower() == "arm64":
            free_vram_gib = _probe_macos_free_ram_gib()
            if free_vram_gib <= 0.0:
                reasons.append("macos_memory_unavailable: unified memory telemetry could not be read")
        else:
            reasons.append("nvidia_smi_unavailable: GPU telemetry could not be read")

    on_ac, power_note = _on_ac_power()

    if gpu_util_pct is not None and gpu_util_pct >= IDLE_UTIL_MAX_PCT:
        reasons.append(f"gpu_busy: utilization {gpu_util_pct:.0f}% >= {IDLE_UTIL_MAX_PCT:.0f}%")
    if gpu_temp_c is not None and gpu_temp_c >= IDLE_TEMP_MAX_C:
        reasons.append(f"gpu_hot: temperature {gpu_temp_c:.0f}C >= {IDLE_TEMP_MAX_C:.0f}C")
    if not on_ac:
        reasons.append("on_battery: background hillclimb requires AC power")

    idle_ready = not reasons
    result = {
        "idle_ready": idle_ready,
        "gpu_util_pct": gpu_util_pct,
        "gpu_temp_c": gpu_temp_c,
        "free_vram_gib": free_vram_gib,
        "on_ac_power": on_ac,
        "reasons": reasons,
    }
    print(json.dumps(result))
    return 0 if idle_ready else EXIT_NOT_IDLE


# ---------------------------------------------------------------------------
# promote
# ---------------------------------------------------------------------------


def cmd_promote(args: argparse.Namespace) -> int:
    """Verify candidate + receipt, then atomically swap the active profile."""
    receipt = _load_json_object(pathlib.Path(args.candidate_receipt).expanduser(), "candidate receipt")
    candidate = _load_json_object(pathlib.Path(args.candidate_profile).expanduser(), "candidate profile")

    # Gate 1: parity canary must have passed on the live staging run.
    if receipt.get("parity_canary_passed") is not True:
        print(
            "error: receipt parity_canary_passed is not true; refusing to promote",
            file=sys.stderr,
        )
        return EXIT_VALIDATION

    # Gate 2: canonical SHA-256 integrity of the candidate profile.
    candidate_sha = _verify_candidate_profile(candidate)

    config_dir = pathlib.Path(args.config_dir).expanduser()
    active_path = config_dir / ACTIVE_PROFILE_NAME
    ceiling_path = config_dir / TURBOFIT_CEILING_NAME

    # Gate 3: minimum composite-score improvement over the incumbent, unless
    # --force. Only enforced when the incumbent actually carries a score.
    gain_pct: Optional[float] = None
    if active_path.exists():
        incumbent = _load_json_object(active_path, "existing active profile")
        incumbent_score = incumbent.get("scorecard", {}).get("composite_score")
        receipt_score = (
            receipt.get("winning_scorecard", {}).get("composite_score")
            if isinstance(receipt.get("winning_scorecard"), dict)
            else None
        )
        if receipt_score is None and isinstance(receipt.get("scorecard"), dict):
            receipt_score = receipt["scorecard"].get("composite_score")
        candidate_score = (
            receipt_score
            if isinstance(receipt_score, (int, float))
            else candidate.get("scorecard", {}).get("composite_score")
        )
        if isinstance(incumbent_score, (int, float)) and incumbent_score > 0:
            if not isinstance(candidate_score, (int, float)):
                if not args.force:
                    print(
                        "error: candidate profile has no composite_score; "
                        "cannot demonstrate the required improvement "
                        f"(>= {args.min_gain_pct}%). Pass --force to override.",
                        file=sys.stderr,
                    )
                    return EXIT_VALIDATION
            else:
                gain_pct = (float(candidate_score) - float(incumbent_score)) / float(
                    incumbent_score
                ) * 100.0
                if gain_pct < args.min_gain_pct and not args.force:
                    print(
                        f"error: candidate composite_score gain {gain_pct:+.2f}% is below "
                        f"the required minimum {args.min_gain_pct:.2f}% "
                        f"(incumbent={incumbent_score}, candidate={candidate_score}). "
                        "Pass --force to override.",
                        file=sys.stderr,
                    )
                    return EXIT_VALIDATION

    # Swap: stamp installer provenance, atomically replace the active profile,
    # and regenerate the TurboFit ceiling so healing targets the new ceiling.
    provenance = candidate.setdefault("provenance", {})
    provenance["source"] = "installer:promote"
    provenance["profile_sha256"] = candidate_sha

    try:
        hw = probe_hardware()
        _atomic_write_json(active_path, candidate)
        _atomic_write_json(ceiling_path, _build_mod19_ceiling(hw, candidate))
    except OSError as exc:
        print(f"error: failed writing config files: {exc}", file=sys.stderr)
        return EXIT_VALIDATION

    summary = {
        "step": "promote",
        "forced": bool(args.force),
        "profile_id": candidate.get("profile_id"),
        "sha256": candidate_sha,
        "parity_canary_passed": True,
        "gain_pct": round(gain_pct, 2) if gain_pct is not None else None,
        "min_gain_pct": args.min_gain_pct,
        "config_dir": str(config_dir),
        "written": [str(active_path), str(ceiling_path)],
        "next_command": f"barbatos serve --profile {active_path}",
    }
    print(json.dumps(summary))
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="barbatos_install.py",
        description="MOD-19 first-run store installer bootstrap + TurboFit ceiling handoff",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    boot = sub.add_parser("bootstrap", help="Probe hardware and write the initial active profile + TurboFit ceiling")
    boot.add_argument("--registry", default=str(DEFAULT_REGISTRY), help=f"Priors registry path (default: {DEFAULT_REGISTRY})")
    boot.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR), help=f"Config directory (default: {DEFAULT_CONFIG_DIR})")
    boot.add_argument("--model", default=None, help="Optional model affinity hint for prior selection")
    boot.add_argument("--profile-id", default=None, help="Explicit profile_id override from the registry")
    boot.add_argument("--dry-run", action="store_true", help="Match and report without writing config files")
    boot.add_argument("--json", action="store_true", help="Emit a single machine-readable JSON summary line")
    boot.add_argument("--pack-url", default=None, help="Download .basalt pack from this URL (overrides registry primary_pack_url)")
    boot.add_argument("--pack-file", default=None, help="Use this local .basalt file instead of downloading")
    boot.add_argument("--pack-sha256", default=None, help="Pinned SHA-256 for the pack (overrides registry primary_pack_sha256)")
    boot.add_argument("--pack-dir", default=None, help="Directory for verified packs (default: <config-dir>/packs)")
    boot.add_argument("--require-pack", action="store_true", help="Fail if no pack source is configured (registry or CLI)")
    boot.add_argument("--free-vram-gib", type=float, default=None, help="Override probed free VRAM for rung selection (testing/headless)")
    boot.set_defaults(func=cmd_bootstrap)

    idle = sub.add_parser("idle-check", help="Report whether the GPU is idle/safe for background hillclimbing")
    idle.set_defaults(func=cmd_idle_check)

    promo = sub.add_parser("promote", help="Verify a hillclimb candidate and atomically promote it")
    promo.add_argument("--candidate-profile", required=True, help="Path to candidate profile JSON")
    promo.add_argument("--candidate-receipt", required=True, help="Path to hillclimb/verify receipt JSON")
    promo.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR), help=f"Config directory (default: {DEFAULT_CONFIG_DIR})")
    promo.add_argument("--min-gain-pct", type=float, default=1.0, help="Minimum %% composite-score gain required over the incumbent")
    promo.add_argument("--force", action="store_true", help="Skip the minimum-gain gate")
    promo.set_defaults(func=cmd_promote)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())