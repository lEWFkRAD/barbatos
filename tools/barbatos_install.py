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
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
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

def default_config_dir(
    platform: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    home: Optional[pathlib.Path] = None,
) -> pathlib.Path:
    """Resolve Barbatos config/profile dir (MOD-808: %LOCALAPPDATA%\\Barbatos on Windows)."""
    plat = platform or sys.platform
    env_map = env if env is not None else os.environ
    override = (env_map.get("BARBATOS_CONFIG_DIR") or env_map.get("MODESTY_BARBATOS_CONFIG_DIR") or "").strip()
    if override:
        return pathlib.Path(override).expanduser()
    if plat == "win32":
        local_app_data = (env_map.get("LOCALAPPDATA") or "").strip()
        if local_app_data:
            return pathlib.Path(local_app_data) / "Barbatos"
        base = home or pathlib.Path.home()
        return base / "AppData" / "Local" / "Barbatos"
    xdg_cfg = (env_map.get("XDG_CONFIG_HOME") or "").strip()
    if xdg_cfg:
        return pathlib.Path(xdg_cfg).expanduser() / "barbatos"
    return (home or pathlib.Path.home()) / ".config" / "barbatos"


def default_packs_dir(
    platform: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    home: Optional[pathlib.Path] = None,
) -> pathlib.Path:
    """Resolve Barbatos packs dir (MOD-808: %LOCALAPPDATA%\\Barbatos\\packs on Windows)."""
    plat = platform or sys.platform
    env_map = env if env is not None else os.environ
    override = (env_map.get("BARBATOS_PACKS_DIR") or env_map.get("MODESTY_PACKS_DIR") or "").strip()
    if override:
        return pathlib.Path(override).expanduser()
    if plat == "win32":
        local_app_data = (env_map.get("LOCALAPPDATA") or "").strip()
        if local_app_data:
            return pathlib.Path(local_app_data) / "Barbatos" / "packs"
        base = home or pathlib.Path.home()
        return base / "AppData" / "Local" / "Barbatos" / "packs"
    xdg_data = (env_map.get("XDG_DATA_HOME") or "").strip()
    if xdg_data:
        return pathlib.Path(xdg_data).expanduser() / "barbatos" / "packs"
    return (home or pathlib.Path.home()) / ".local" / "share" / "barbatos" / "packs"


DEFAULT_REGISTRY = _REPO_ROOT / "profiles" / "initial-priors.v1.json"
DEFAULT_CONFIG_DIR = default_config_dir()
DEFAULT_PACKS_DIR = default_packs_dir()
DEFAULT_HF_BASE_URL = "https://huggingface.co"
DEFAULT_HF_REPO = "lEWFkRAD/Barbatos-Packs"
ACTIVE_PROFILE_NAME = "active-profile.json"
TURBOFIT_CEILING_NAME = "turbofit-ceiling.json"
HEX64_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")

# MOD-19 idle-check gates (docs/INSTALLER-TURBOFIT-INTEGRATION.md section 4).
IDLE_UTIL_MAX_PCT = 15.0
IDLE_TEMP_MAX_C = 60.0

EXIT_VALIDATION = 1
EXIT_SHA_MISMATCH = 3
EXIT_NOT_IDLE = 10

# MOD-807: Free-VRAM rung table mapping detected free VRAM (GiB) to the default
# Barbatos-native .basalt pack (ordered highest rung first).
VRAM_PACK_RUNGS: List[Dict[str, Any]] = [
    {
        "rung": "high-24g-plus",
        "min_free_vram_gib": 24.0,
        "pack_file": "Muse-Glimmer-1.5-30B-NVFP4.basalt",
        "model_family": "muse_glimmer",
    },
    {
        "rung": "mid-12g-plus",
        "min_free_vram_gib": 12.0,
        "pack_file": "Qwen4-35B-A3B-Compact-NVFP4.basalt",
        "model_family": "qwen4",
    },
    {
        "rung": "entry-8g-plus",
        "min_free_vram_gib": 8.0,
        "pack_file": "Qwen4-8B-Q4_K_M.basalt",
        "model_family": "qwen4",
    },
]


def select_pack_for_vram_rung(free_vram_gib: float) -> Optional[Dict[str, Any]]:
    """Select the highest Barbatos .basalt pack rung fitting `free_vram_gib`."""
    try:
        vram = float(free_vram_gib)
    except (TypeError, ValueError):
        return None
    for entry in VRAM_PACK_RUNGS:
        if vram >= entry["min_free_vram_gib"]:
            return dict(entry)
    return None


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
# fetch-pack (Public Hugging Face download + fail-closed SHA-256 verification)
# ---------------------------------------------------------------------------


def _sha256_file(path: pathlib.Path, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def _resolve_expected_sha256(
    explicit_sha: Optional[str],
    sha256_url: Optional[str],
    pack_url: str,
    timeout_sec: int,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve and validate expected 64-hex SHA-256, failing closed if absent."""
    if explicit_sha:
        cleaned = explicit_sha.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", cleaned):
            return None, f"invalid --expected-sha256 format: '{explicit_sha}'"
        return cleaned, None

    probe_url = sha256_url or f"{pack_url}.sha256"
    try:
        req = urllib.request.Request(
            probe_url,
            headers={"User-Agent": "barbatos-install/1.0"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            text = resp.read(4096).decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return None, f"failed to fetch expected SHA-256 from {probe_url}: {exc}"

    m = HEX64_RE.search(text)
    if not m:
        return None, f"no valid 64-hex SHA-256 found in {probe_url}"
    return m.group(1).lower(), None


def _download_and_hash_part(
    pack_url: str,
    part_path: pathlib.Path,
    timeout_sec: int,
    chunk_bytes: int = 1024 * 1024,
) -> Tuple[str, int]:
    """Stream download into part_path, fsync, and return (sha256_hex, size_bytes)."""
    h = hashlib.sha256()
    total_bytes = 0
    req = urllib.request.Request(
        pack_url,
        headers={"User-Agent": "barbatos-install/1.0"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        content_len = resp.headers.get("Content-Length")
        if content_len and content_len.isdigit():
            expected_len = int(content_len)
            free_bytes = shutil.disk_usage(part_path.parent).free
            if free_bytes < expected_len:
                raise OSError(
                    f"insufficient disk space in {part_path.parent}: "
                    f"need {expected_len} B, have {free_bytes} B"
                )
        fd = os.open(part_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            while True:
                buf = resp.read(chunk_bytes)
                if not buf:
                    break
                h.update(buf)
                view = memoryview(buf)
                written = 0
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError("short write during pack download")
                    written += n
                total_bytes += len(buf)
            os.fsync(fd)
        finally:
            os.close(fd)
    return h.hexdigest().lower(), total_bytes


def fetch_pack(
    *,
    pack_file: str,
    packs_dir: pathlib.Path,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_base_url: str = DEFAULT_HF_BASE_URL,
    pack_url: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    sha256_url: Optional[str] = None,
    out_name: Optional[str] = None,
    timeout_sec: int = 120,
    force: bool = False,
) -> Tuple[int, Dict[str, Any]]:
    """Download a Barbatos pack publicly from HF and verify SHA-256 fail-closed."""
    subpath = pack_file.lstrip("/")
    if not subpath or ".." in pathlib.PurePosixPath(subpath).parts:
        return EXIT_VALIDATION, {"error": f"invalid pack subpath: {pack_file}"}

    if out_name is not None:
        if out_name in ("", ".", "..") or "/" in out_name or "\\" in out_name:
            return EXIT_VALIDATION, {"error": f"invalid output filename: {out_name!r}"}
        filename = out_name
    else:
        filename = pathlib.PurePosixPath(subpath).name
        if filename in ("", ".", "..") or "/" in filename or "\\" in filename:
            return EXIT_VALIDATION, {"error": f"invalid output filename: {filename!r}"}

    resolved_url = pack_url or (
        f"{hf_base_url.rstrip('/')}/{hf_repo.strip('/')}/resolve/main/"
        f"{urllib.parse.quote(subpath, safe='/')}"
    )

    expected_sha, sha_err = _resolve_expected_sha256(
        expected_sha256, sha256_url, resolved_url, timeout_sec
    )
    if expected_sha is None:
        return EXIT_SHA_MISMATCH, {
            "step": "fetch-pack",
            "verified": False,
            "url": resolved_url,
            "error": sha_err or "missing expected SHA-256 (fail-closed)",
        }

    packs_dir.mkdir(parents=True, exist_ok=True)
    target_path = packs_dir / filename

    if target_path.exists() and not force:
        existing_sha = _sha256_file(target_path)
        if existing_sha == expected_sha:
            try:
                os.chmod(target_path, 0o444)
            except OSError:
                pass
            return 0, {
                "step": "fetch-pack",
                "verified": True,
                "cached": True,
                "url": resolved_url,
                "path": str(target_path),
                "sha256": existing_sha,
                "size_bytes": target_path.stat().st_size,
            }

    part_path = packs_dir / f".{filename}.{os.getpid()}.part"
    last_actual = ""
    attempts = 2
    for attempt in range(1, attempts + 1):
        try:
            actual_sha, size_bytes = _download_and_hash_part(
                resolved_url, part_path, timeout_sec
            )
        except (urllib.error.URLError, OSError, ValueError) as exc:
            try:
                part_path.unlink(missing_ok=True)
            except OSError:
                pass
            return EXIT_VALIDATION, {
                "step": "fetch-pack",
                "verified": False,
                "url": resolved_url,
                "attempt": attempt,
                "error": f"download failed: {exc}",
            }

        last_actual = actual_sha
        if actual_sha == expected_sha:
            if target_path.exists():
                try:
                    os.chmod(target_path, 0o644)
                except OSError:
                    pass
            os.replace(part_path, target_path)
            dir_fd = os.open(packs_dir, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
            os.chmod(target_path, 0o444)
            return 0, {
                "step": "fetch-pack",
                "verified": True,
                "cached": False,
                "attempt": attempt,
                "url": resolved_url,
                "path": str(target_path),
                "sha256": actual_sha,
                "size_bytes": size_bytes,
            }

        # Hash mismatch: remove tainted .part before retry or abort
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass

    return EXIT_SHA_MISMATCH, {
        "step": "fetch-pack",
        "verified": False,
        "url": resolved_url,
        "expected_sha256": expected_sha,
        "actual_sha256": last_actual,
        "error": f"BARBATOS_PACK_HASH_MISMATCH expected={expected_sha} got={last_actual}",
    }


def _wait_for_health(bind: str, timeout_sec: float = 15.0) -> Tuple[bool, str]:
    """Poll `http://<bind>/health` until HTTP 200 or timeout."""
    url = f"http://{bind}/health"
    deadline = time.monotonic() + max(0.5, float(timeout_sec))
    last_err = "health timeout"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return True, resp.read().decode("utf-8", errors="replace")
                last_err = f"HTTP {resp.status}"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
        time.sleep(0.1)
    return False, last_err


def run_first_run(
    args: argparse.Namespace,
    *,
    probe_fn: Any = None,
) -> Tuple[int, Dict[str, Any]]:
    """MOD-807/MOD-809: probe -> match prior -> pick pack by free VRAM -> download + SHA-256 verify -> atomic profile -> optional launch."""
    registry = pathlib.Path(args.registry).expanduser()
    if not registry.exists():
        return EXIT_VALIDATION, {"step": "first_run", "error": f"priors registry not found: {registry}"}

    try:
        hw = probe_fn() if probe_fn is not None else probe_hardware()
        prior = select_starting_prior(hw, registry, model=args.model, profile_id=args.profile_id)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        return EXIT_VALIDATION, {"step": "first_run", "error": f"hardware probe / prior selection failed: {exc}"}

    # Verify canonical profile SHA-256 before touching disk.
    profile_sha = canonical_profile_sha256(prior)
    recorded_sha = prior.get("provenance", {}).get("profile_sha256")
    if recorded_sha and str(recorded_sha).lower() != profile_sha.lower():
        return EXIT_SHA_MISMATCH, {
            "step": "first_run",
            "error": f"registry prior SHA-256 mismatch for '{prior['profile_id']}'",
        }

    # Pick .basalt pack by free-VRAM rung (fail-closed if below minimum rung).
    free_vram = hw.get("free_vram_gib", hw.get("vram_gib", 0.0))
    if args.pack_file:
        rung_info = {"rung": "explicit", "min_free_vram_gib": 0.0, "pack_file": args.pack_file}
    else:
        rung_info = select_pack_for_vram_rung(free_vram)
        if not rung_info:
            return EXIT_VALIDATION, {
                "step": "first_run",
                "error": f"insufficient free VRAM ({free_vram} GiB) for any Barbatos pack rung (min 8.0 GiB)",
                "detected_hardware": hw,
            }

    packs_dir = pathlib.Path(
        args.packs_dir
        or os.environ.get("BARBATOS_PACKS_DIR")
        or os.environ.get("MODESTY_PACKS_DIR")
        or str(default_packs_dir())
    ).expanduser()
    hf_base = (
        args.hf_base_url
        or os.environ.get("BARBATOS_HF_BASE_URL")
        or os.environ.get("MODESTY_HF_BASE_URL")
        or DEFAULT_HF_BASE_URL
    )

    # Download & SHA-256 verify pack BEFORE writing active-profile.json or launching barbatos.
    pack_rc, pack_summary = fetch_pack(
        pack_file=rung_info["pack_file"],
        packs_dir=packs_dir,
        hf_repo=args.hf_repo,
        hf_base_url=hf_base,
        pack_url=args.url,
        expected_sha256=args.expected_sha256,
        sha256_url=args.sha256_url,
        timeout_sec=args.timeout_sec,
        force=args.force,
    )
    if pack_rc != 0:
        return pack_rc, {
            "step": "first_run",
            "profile_written": False,
            "launched": False,
            "vram_rung": rung_info,
            "pack": pack_summary,
            "error": pack_summary.get("error", "pack download/verification failed"),
        }

    config_dir = pathlib.Path(args.config_dir).expanduser()
    active_path = config_dir / ACTIVE_PROFILE_NAME
    ceiling_path = config_dir / TURBOFIT_CEILING_NAME

    active_profile = dict(prior)
    provenance = dict(active_profile.get("provenance") or {})
    provenance["source"] = "installer:first-run"
    provenance["profile_sha256"] = profile_sha
    provenance["pack_file"] = rung_info["pack_file"]
    provenance["pack_sha256"] = pack_summary["sha256"]
    active_profile["provenance"] = provenance

    ceiling = _build_mod19_ceiling(hw, active_profile)
    _atomic_write_json(active_path, active_profile)
    _atomic_write_json(ceiling_path, ceiling)

    launch_cmd = [
        args.barbatos_bin,
        "serve",
        "--profile",
        str(active_path),
        "--model",
        str(pack_summary["path"]),
        "--bind",
        args.bind,
    ]

    launched = False
    pid = None
    if args.launch:
        proc = subprocess.Popen(
            launch_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ok_health, health_detail = _wait_for_health(args.bind, timeout_sec=args.health_timeout_sec)
        if not ok_health:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            return EXIT_VALIDATION, {
                "step": "first_run",
                "profile_written": True,
                "launched": False,
                "error": f"barbatos serve failed health check on {args.bind}: {health_detail}",
                "launch_cmd": launch_cmd,
            }
        launched = True
        pid = proc.pid

    return 0, {
        "step": "first_run",
        "detected_hardware": hw,
        "profile_id": active_profile["profile_id"],
        "profile_sha256": profile_sha,
        "vram_rung": rung_info,
        "pack": pack_summary,
        "profile_written": True,
        "paths": {
            "active_profile": str(active_path),
            "turbofit_ceiling": str(ceiling_path),
            "pack": str(pack_summary["path"]),
        },
        "launch_cmd": launch_cmd,
        "launched": launched,
        "pid": pid,
        "bind": args.bind,
    }


def cmd_first_run(args: argparse.Namespace) -> int:
    rc, summary = run_first_run(args)
    if args.json:
        print(json.dumps(summary))
    elif rc == 0:
        print(
            f"BARBATOS_FIRST_RUN_OK profile={summary['profile_id']} "
            f"rung={summary['vram_rung']['rung']} pack={summary['pack']['pack_file']} "
            f"sha256={summary['pack']['sha256']}"
        )
    else:
        print(summary.get("error", "first-run failed"), file=sys.stderr)
    return rc


def cmd_fetch_pack(args: argparse.Namespace) -> int:
    packs_dir = pathlib.Path(
        args.packs_dir
        or os.environ.get("BARBATOS_PACKS_DIR")
        or os.environ.get("MODESTY_PACKS_DIR")
        or str(DEFAULT_PACKS_DIR)
    ).expanduser()
    hf_base = (
        args.hf_base_url
        or os.environ.get("BARBATOS_HF_BASE_URL")
        or os.environ.get("MODESTY_HF_BASE_URL")
        or DEFAULT_HF_BASE_URL
    )
    rc, summary = fetch_pack(
        pack_file=args.pack_file,
        packs_dir=packs_dir,
        hf_repo=args.hf_repo,
        hf_base_url=hf_base,
        pack_url=args.url,
        expected_sha256=args.expected_sha256,
        sha256_url=args.sha256_url,
        out_name=args.out_name,
        timeout_sec=args.timeout_sec,
        force=args.force,
    )
    if args.json:
        print(json.dumps(summary))
    elif rc == 0:
        print(
            f"BARBATOS_PACK_VERIFIED path={summary['path']} "
            f"sha256={summary['sha256']} bytes={summary['size_bytes']}"
        )
    else:
        print(summary.get("error", "fetch-pack failed"), file=sys.stderr)
    return rc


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

    fetch = sub.add_parser(
        "fetch-pack",
        help="Publicly download a .basalt pack from Hugging Face (lEWFkRAD/Barbatos-Packs) with fail-closed SHA-256 verification",
    )
    fetch.add_argument("--pack-file", required=True, help="Relative pack subpath inside the HF repo (e.g. Muse-Glimmer-1.5-30B-NVFP4.basalt)")
    fetch.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help=f"Hugging Face repo ID (default: {DEFAULT_HF_REPO})")
    fetch.add_argument("--hf-base-url", default=None, help=f"HF base URL override (default: {DEFAULT_HF_BASE_URL})")
    fetch.add_argument("--url", default=None, help="Explicit pack download URL override")
    fetch.add_argument("--expected-sha256", default=None, help="Expected 64-hex SHA-256 digest (if omitted, fetches <url>.sha256 and fails closed if absent)")
    fetch.add_argument("--sha256-url", default=None, help="Explicit URL for companion .sha256 digest file")
    fetch.add_argument("--packs-dir", default=None, help=f"Destination packs directory (default: {DEFAULT_PACKS_DIR})")
    fetch.add_argument("--out-name", default=None, help="Optional output filename inside --packs-dir")
    fetch.add_argument("--timeout-sec", type=int, default=120, help="HTTP timeout seconds")
    fetch.add_argument("--force", action="store_true", help="Re-download even if verified pack already exists")
    fetch.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    fetch.set_defaults(func=cmd_fetch_pack)

    fr = sub.add_parser(
        "first-run",
        help="MOD-807/809 full fresh-install flow: probe -> match prior -> pick pack by free VRAM -> SHA-256 verify -> atomic profile -> optional serve",
    )
    fr.add_argument("--registry", default=str(DEFAULT_REGISTRY), help=f"Priors registry path (default: {DEFAULT_REGISTRY})")
    fr.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR), help=f"Config directory (default: {DEFAULT_CONFIG_DIR})")
    fr.add_argument("--packs-dir", default=None, help=f"Destination packs directory (default: {DEFAULT_PACKS_DIR})")
    fr.add_argument("--model", default=None, help="Optional model affinity hint for prior selection")
    fr.add_argument("--profile-id", default=None, help="Explicit profile_id override from the registry")
    fr.add_argument("--pack-file", default=None, help="Optional pack filename override (default: picked by free-VRAM rung)")
    fr.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help=f"Hugging Face repo ID (default: {DEFAULT_HF_REPO})")
    fr.add_argument("--hf-base-url", default=None, help=f"HF base URL override (default: {DEFAULT_HF_BASE_URL})")
    fr.add_argument("--url", default=None, help="Explicit pack download URL override")
    fr.add_argument("--expected-sha256", default=None, help="Expected 64-hex SHA-256 digest (if omitted, fetches <url>.sha256 and fails closed if absent)")
    fr.add_argument("--sha256-url", default=None, help="Explicit URL for companion .sha256 digest file")
    fr.add_argument("--timeout-sec", type=int, default=120, help="HTTP timeout seconds")
    fr.add_argument("--force", action="store_true", help="Re-download pack even if already verified on disk")
    fr.add_argument("--barbatos-bin", default="barbatos", help="Barbatos executable path for --launch")
    fr.add_argument("--bind", default="127.0.0.1:8019", help="Bind address for barbatos serve")
    fr.add_argument("--launch", action="store_true", default=False, help="Launch `barbatos serve --profile` after verified install")
    fr.add_argument("--health-timeout-sec", type=float, default=15.0, help="Seconds to wait for /health when --launch is set")
    fr.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    fr.set_defaults(func=cmd_first_run)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())