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
import tempfile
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
DEFAULT_MAX_PACK_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB safety cap

# MOD-19 idle-check gates (docs/INSTALLER-TURBOFIT-INTEGRATION.md section 4).
IDLE_UTIL_MAX_PCT = 15.0
IDLE_TEMP_MAX_C = 60.0

EXIT_VALIDATION = 1
EXIT_SHA_MISMATCH = 3
EXIT_NOT_IDLE = 10
EXIT_DISABLED = 2

# MOD-810 background hillclimb hard caps (per session).
BACKGROUND_MAX_TRIALS = 12
BACKGROUND_MAX_SECONDS = 600
BACKGROUND_IDLE_WINDOW_SEC = 60.0
BACKGROUND_POLL_SEC = 5.0
BACKGROUND_SCRATCH_BIND = "127.0.0.1:8123"
ENV_BACKGROUND_HILLCLIMB = "BARBATOS_BACKGROUND_HILLCLIMB"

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
    """Free VRAM for rung selection; fail closed (0.0) when probe gave none."""
    try:
        free = float(hw.get("free_vram_gib") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return free if free > 0 else 0.0


def select_vram_rung(free_vram_gib: float) -> Optional[str]:
    """Highest VRAM rung label whose minimum free VRAM fits, else None."""
    for minimum, label in VRAM_RUNGS:
        if free_vram_gib >= minimum:
            return label
    return None


def _sha256_file(path: pathlib.Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _validate_pack_url(url: str) -> None:
    """Allow https:// URLs or loopback http:// URLs (for local tests) only."""
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https":
        if not host:
            raise ValueError(f"pack URL missing host: {url}")
        return
    if scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
        return
    raise ValueError(
        f"unsupported pack URL scheme/host '{url}': require https:// (or loopback http:// for local tests)"
    )


class _SafePackRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        _validate_pack_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def resolve_pack(
    hw: Dict[str, Any], prior: Dict[str, Any], args: argparse.Namespace
) -> Optional[Dict[str, Any]]:
    """Resolve the .basalt pack for this hardware's free-VRAM rung.

    Source precedence: CLI (--pack-file / --pack-url, mutually exclusive),
    env (BARBATOS_PACK_FILE / BARBATOS_PACK_URL), then registry model_target
    (primary_pack_url / primary_pack_file). Expected SHA-256 comes from
    --pack-sha256, BARBATOS_PACK_SHA256, or primary_pack_sha256.

    Returns None when no source is configured and packs are not required
    (registry rows without a pinned pack keep the MOD-19 behaviour). Raises
    ValueError when a source exists but is unpinned/invalid, below the
    smallest rung, or would leave less than safety_envelope.min_free_vram_gib.
    """
    mt = prior.get("model_target", {}) or {}
    cli_url = getattr(args, "pack_url", None)
    cli_local = getattr(args, "pack_file", None)
    if cli_url and cli_local:
        raise ValueError("pass either --pack-url or --pack-file, not both")
    env_url = os.environ.get("BARBATOS_PACK_URL")
    env_local = os.environ.get("BARBATOS_PACK_FILE")

    url: Optional[str] = None
    local: Optional[str] = None
    if cli_local:
        local = str(cli_local)
    elif cli_url:
        url = str(cli_url)
    elif env_local:
        local = str(env_local)
    elif env_url:
        url = str(env_url)
    elif mt.get("primary_pack_url"):
        url = str(mt.get("primary_pack_url"))
    elif mt.get("primary_pack_file") or mt.get("primary_pack_path"):
        local = str(mt.get("primary_pack_file") or mt.get("primary_pack_path"))

    expected = (
        getattr(args, "pack_sha256", None)
        or os.environ.get("BARBATOS_PACK_SHA256")
        or mt.get("primary_pack_sha256")
    )
    free_override = getattr(args, "free_vram_gib", None)
    free = float(free_override) if free_override is not None else _free_vram_gib(hw)
    if not url and not local:
        if getattr(args, "require_pack", False):
            raise ValueError(
                f"no .basalt pack source for '{prior['profile_id']}': pass "
                "--pack-url/--pack-file or pin model_target.primary_pack_url"
            )
        return None
    if url:
        _validate_pack_url(url)
    if free <= 0:
        raise ValueError(
            f"free VRAM is {free:g} GiB (unavailable/zero); failing closed "
            "(pass --free-vram-gib to override)"
        )
    rung = select_vram_rung(free)
    if rung is None:
        raise ValueError(f"free VRAM {free:g} GiB is below the smallest {VRAM_RUNGS[-1][1]} rung")
    cleaned_expected = expected.strip().lower() if isinstance(expected, str) else ""
    if not re.fullmatch(r"[0-9a-f]{64}", cleaned_expected):
        raise ValueError(
            f"pack for '{prior['profile_id']}' has missing or invalid 64-hex SHA-256: "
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
    if url:
        raw_name = pathlib.PurePosixPath(urllib.parse.urlparse(url).path).name or "pack.basalt"
    else:
        raw_name = pathlib.Path(str(local)).name or "pack.basalt"
    if raw_name in ("", ".", "..") or "/" in raw_name or "\\" in raw_name:
        raise ValueError(f"invalid pack filename derived from source: {raw_name!r}")
    filename = raw_name if raw_name.endswith(".basalt") else f"{raw_name}.basalt"
    pack_dir = (
        pathlib.Path(getattr(args, "pack_dir", None) or os.environ.get("BARBATOS_PACK_DIR") or "").expanduser()
        if getattr(args, "pack_dir", None) or os.environ.get("BARBATOS_PACK_DIR")
        else pathlib.Path(getattr(args, "config_dir")).expanduser() / "packs"
    )
    raw_max_bytes = getattr(args, "max_pack_bytes", None)
    max_bytes = DEFAULT_MAX_PACK_BYTES if raw_max_bytes is None else int(raw_max_bytes)
    if max_bytes <= 0:
        raise ValueError("--max-pack-bytes must be positive")
    return {
        "rung": rung,
        "url": url,
        "local_source": local,
        "expected_sha256": cleaned_expected,
        "filename": filename,
        "dest": str(pack_dir / filename),
        "profile_id": prior["profile_id"],
        "max_bytes": max_bytes,
    }


def fetch_and_verify_pack(spec: Dict[str, Any]) -> pathlib.Path:
    """Download/copy the pack to spec['dest'] and verify SHA-256 before it lands.

    Bytes go to a same-dir temp file and are only os.replace()'d into place
    after the hash matches; a mismatch raises ValueError and leaves any
    previously verified dest untouched. A dest that already verifies is reused.
    """
    dest = pathlib.Path(spec["dest"])
    expected = str(spec["expected_sha256"]).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError(f"invalid 64-hex SHA-256 pin: {spec['expected_sha256']!r}")
    raw_max_bytes = spec.get("max_bytes")
    max_bytes = DEFAULT_MAX_PACK_BYTES if raw_max_bytes is None else int(raw_max_bytes)
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    if spec.get("url"):
        _validate_pack_url(str(spec["url"]))
    if dest.exists():
        try:
            if _sha256_file(dest).lower() == expected:
                return dest
        except OSError:
            pass
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{time.time_ns()}.tmp"
    digest = hashlib.sha256()
    total_bytes = 0
    try:
        if spec.get("local_source"):
            src = pathlib.Path(spec["local_source"]).expanduser()
            if not src.is_file():
                raise ValueError(f"pack source not found: {src}")
            with src.open("rb") as fh, open(tmp, "wb") as out:
                while chunk := fh.read(1024 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise ValueError(
                            f"pack exceeds max_bytes={max_bytes} (read {total_bytes} bytes)"
                        )
                    digest.update(chunk)
                    out.write(chunk)
        elif spec.get("url"):
            opener = urllib.request.build_opener(_SafePackRedirectHandler)
            req = urllib.request.Request(str(spec["url"]), headers={"User-Agent": "barbatos-install"})
            with opener.open(req, timeout=300) as resp, open(tmp, "wb") as out:
                _validate_pack_url(resp.geturl())
                content_len = resp.headers.get("Content-Length")
                if content_len and content_len.isdigit() and int(content_len) > max_bytes:
                    raise ValueError(
                        f"pack Content-Length {content_len} exceeds max_bytes={max_bytes}"
                    )
                while chunk := resp.read(1024 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise ValueError(
                            f"pack download exceeded max_bytes={max_bytes} (read {total_bytes} bytes)"
                        )
                    digest.update(chunk)
                    out.write(chunk)
        else:  # pragma: no cover - resolve_pack guarantees one source
            raise ValueError("pack spec has neither url nor local_source")
    except (OSError, urllib.error.URLError) as exc:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"failed fetching pack from {spec.get('url') or spec.get('local_source')}: {exc}") from exc
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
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
    effective_free = (
        float(getattr(args, "free_vram_gib"))
        if getattr(args, "free_vram_gib", None) is not None
        else _free_vram_gib(hw)
    )
    summary = {
        "step": "bootstrap",
        "dry_run": bool(args.dry_run),
        "detected_hardware": hw,
        "probe_ms": probe_ms,
        "profile_id": prior["profile_id"],
        "matched_via": _matched_via(hw, prior),
        "prior_status": prior.get("provenance", {}).get("status"),
        "sha256": sha256,
        "free_vram_gib": effective_free,
        "vram_rung": pack_info["rung"] if pack_info else select_vram_rung(effective_free),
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



def _sha256_file_optional(path: pathlib.Path) -> Optional[str]:
    try:
        if not path.is_file():
            return None
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _load_json_safe(path: pathlib.Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def cmd_idle_session(args: argparse.Namespace) -> int:
    """MOD-811: one idle-gated hillclimb session on a scratch bind only."""
    config_dir = pathlib.Path(args.config_dir).expanduser()
    active_path = config_dir / ACTIVE_PROFILE_NAME
    out_receipt = pathlib.Path(args.out_receipt).expanduser()
    scratch_bind = str(getattr(args, "scratch_bind", "127.0.0.1:8123"))
    # Never touch the live serving endpoint; scratch bind must be loopback-only.
    try:
        _host, _port_s = scratch_bind.rsplit(":", 1)
        assert _host == "127.0.0.1" and int(_port_s) == 8123, \
            f"scratch bind must be 127.0.0.1:8123, got {scratch_bind}"
    except Exception:
        assert False, f"invalid scratch bind {scratch_bind!r} (expected 127.0.0.1:8123)"
    min_gain_pct = float(args.min_gain_pct)
    # One-shot session: same hard caps as the background runner (PR #59).
    max_trials = min(int(args.max_trials), 12)
    timeout = min(int(getattr(args, "timeout", 600)), 600)
    requested_dry_run = bool(getattr(args, "dry_run", False)) and not bool(getattr(args, "live", False))
    before_sha = _sha256_file_optional(active_path)

    def _write_receipt(payload: Dict[str, Any]) -> None:
        _atomic_write_json(out_receipt, payload)

    def _base(reasons: List[str], **kw: Any) -> Dict[str, Any]:
        r: Dict[str, Any] = {
            "status": kw.pop("status", "completed"),
            "idle_ready": bool(kw.get("idle_ready")),
            "promoted": bool(kw.get("promoted", False)),
            "live_server_touched": False,
            "trials_run": int(kw.get("trials_run", 0)),
            "tune_exit": kw.get("tune_exit"),
            "promote_exit": kw.get("promote_exit"),
            "active_profile_before_sha256": before_sha,
            "active_profile_after_sha256": _sha256_file_optional(active_path),
            "before_sha256": before_sha,
            "after_sha256": _sha256_file_optional(active_path),
            "scratch_bind": scratch_bind,
            "max_trials": max_trials,
            "min_gain_pct": min_gain_pct,
            "dry_run": bool(kw.get("dry_run", requested_dry_run)),
            "config_dir": str(config_dir),
            "reasons": list(reasons),
        }
        r.update(kw)
        return r

    # Stage 1: idle gate via existing subcommand (JSON on stdout, 0/10).
    idle_result: Dict[str, Any] = {}
    idle_rc: Optional[int] = None
    try:
        proc = subprocess.run(
            [sys.executable, __file__, "idle-check"],
            capture_output=True, text=True, timeout=min(timeout, 60),
        )
        idle_rc = proc.returncode
        try:
            idle_result = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception:
            idle_result = {}
    except Exception as exc:  # OSError / TimeoutExpired
        idle_result = {"reasons": [f"idle_check_error: {exc}"]}
        idle_rc = 1
    idle_ready = bool(idle_result.get("idle_ready")) if idle_result else (idle_rc == 0)
    if not idle_ready:
        reasons = list(idle_result.get("reasons") or []) or ["not_idle"]
        _write_receipt(_base(reasons, status="skipped", idle_ready=False,
                            trials_run=0, tune_exit=None, promote_exit=None,
                            idle_check_exit=idle_rc))
        return EXIT_NOT_IDLE

    dry_run = bool(getattr(args, "dry_run", False)) and not bool(getattr(args, "live", False))
    tune_cmd_base = [sys.executable, str(_TOOLS_DIR / "barbatos_tune.py"), "run"]
    with tempfile.TemporaryDirectory(prefix="mod811-") as td:
        tmpdir = pathlib.Path(td)
        candidate_path = tmpdir / "candidate.json"
        tune_receipt_path = tmpdir / "tune-receipt.json"
        cmd = list(tune_cmd_base)
        if dry_run:
            cmd.append("--dry-run")
        # Leave the tuner time to write its profile and receipt before the subprocess cap.
        cmd += ["--bind", scratch_bind, "--max-trials", str(max_trials),
                "--max-seconds", str(max(1, int(timeout * 0.85))),
                "--min-gain-pct", str(min_gain_pct),
                "--out-profile", str(candidate_path),
                "--out-receipt", str(tune_receipt_path)]
        if getattr(args, "barbatos_bin", None):
            cmd += ["--barbatos-bin", str(args.barbatos_bin)]
        if getattr(args, "model_path", None):
            cmd += ["--model-path", str(args.model_path)]
        for extra in getattr(args, "extra_arg", []) or []:
            cmd += ["--extra-arg", str(extra)]
        try:
            tune_proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            tune_exit = tune_proc.returncode
        except Exception as exc:
            tune_exit = 1
            tune_receipt: Dict[str, Any] = {}
        else:
            tune_receipt = _load_json_safe(tune_receipt_path) if tune_receipt_path.is_file() else {}
        trials_run = int(tune_receipt.get("trials_run", 0)) if isinstance(tune_receipt.get("trials_run"), int) else 0
        if tune_exit != 0 or not candidate_path.is_file() or not tune_receipt_path.is_file():
            reasons = ["tune_failed"] if tune_exit != 0 else ["tune_output_missing"]
            _write_receipt(_base(reasons, status="tune_failed", idle_ready=True,
                                  trials_run=trials_run, tune_exit=tune_exit))
            return 1
        # Local parity + gain gate; fall back to promote's gate when scores absent.
        reasons: List[str] = []
        parity_ok = tune_receipt.get("parity_canary_passed") is True
        if not parity_ok:
            reasons.append("parity_canary_failed")
        gain_pct: Optional[float] = None
        win_sc = tune_receipt.get("winning_scorecard") if isinstance(tune_receipt.get("winning_scorecard"), dict) else None
        incumbent = _load_json_safe(active_path)
        inc_sc = incumbent.get("scorecard") if isinstance(incumbent.get("scorecard"), dict) else None
        win_score = win_sc.get("composite_score") if win_sc else None
        inc_score = inc_sc.get("composite_score") if inc_sc else None
        if isinstance(win_score, (int, float)) and isinstance(inc_score, (int, float)) and inc_score > 0:
            gain_pct = (float(win_score) - float(inc_score)) / float(inc_score) * 100.0
            if gain_pct < min_gain_pct:
                reasons.append(f"gain_below_min: {gain_pct:.2f}% < {min_gain_pct}%")
        if reasons:
            _write_receipt(_base(reasons, status="completed", idle_ready=True,
                                trials_run=trials_run, tune_exit=tune_exit,
                                gain_pct=gain_pct, parity_canary_passed=parity_ok))
            return 0
        promote_cmd = [sys.executable, __file__, "promote",
                       "--candidate-profile", str(candidate_path),
                       "--candidate-receipt", str(tune_receipt_path),
                       "--config-dir", str(config_dir),
                       "--min-gain-pct", str(min_gain_pct)]
        try:
            pproc = subprocess.run(promote_cmd, capture_output=True, text=True, timeout=timeout)
            promote_exit: Optional[int] = pproc.returncode
        except Exception:
            promote_exit = 1
        promoted = promote_exit == 0
        if not promoted:
            reasons.append("promote_failed")
        _write_receipt(_base(reasons, status="completed", idle_ready=True,
                            trials_run=trials_run, tune_exit=tune_exit,
                            promote_exit=promote_exit, promoted=promoted,
                            gain_pct=gain_pct, parity_canary_passed=parity_ok))
        return 0


# ---------------------------------------------------------------------------
# MOD-810 background hillclimb runner (opt-in wrapper around barbatos_tune.py)
# ---------------------------------------------------------------------------

def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def background_enabled(flag: bool = False) -> bool:
    """Opt-in only: --background-hillclimb flag or BARBATOS_BACKGROUND_HILLCLIMB=1."""
    return bool(flag) or _env_truthy(ENV_BACKGROUND_HILLCLIMB)


def is_idle_sample(util_pct: Optional[float], temp_c: Optional[float], on_ac: bool) -> bool:
    """Strict idle gate: util <15% AND temp <60C AND on AC. Missing telemetry fails closed."""
    return (
        util_pct is not None and temp_c is not None
        and util_pct < IDLE_UTIL_MAX_PCT
        and temp_c < IDLE_TEMP_MAX_C
        and bool(on_ac)
    )


def sample_gpu_idle() -> Tuple[Optional[float], Optional[float], bool]:
    """One (util_pct, temp_c, on_ac) sample via nvidia-smi + _on_ac_power()."""
    util_pct: Optional[float] = None
    temp_c: Optional[float] = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            util_pct, temp_c = float(parts[0]), float(parts[1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    on_ac, _note = _on_ac_power()
    return util_pct, temp_c, on_ac


def wait_for_sustained_idle(
    sample_fn: Callable[[], Tuple[Optional[float], Optional[float], bool]],
    *,
    window_sec: float = BACKGROUND_IDLE_WINDOW_SEC,
    poll_sec: float = BACKGROUND_POLL_SEC,
    max_wait_sec: float = 3600.0,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
) -> bool:
    """True once idle holds continuously for `window_sec`; any busy sample resets the streak."""
    deadline = now() + max_wait_sec
    streak_start: Optional[float] = None
    while now() < deadline:
        util_pct, temp_c, on_ac = sample_fn()
        if is_idle_sample(util_pct, temp_c, on_ac):
            if streak_start is None:
                streak_start = now()
            elif now() - streak_start >= window_sec:
                return True
        else:
            streak_start = None
        sleep(poll_sec)
    return False


def receipt_ready_for_promote(receipt: Dict[str, Any]) -> bool:
    """Parity canary must have passed (top-level or winning scorecard)."""
    if receipt.get("parity_canary_passed") is True:
        return True
    ws = receipt.get("winning_scorecard")
    return isinstance(ws, dict) and ws.get("parity_canary_passed") is True


def _valid_scratch_bind(bind: str) -> bool:
    host, _, port = bind.rpartition(":")
    return host == "127.0.0.1" and port.isdigit() and 1 <= int(port) <= 65535


def cmd_background_hillclimb(args: argparse.Namespace) -> int:
    """Wait for sustained idleness, run capped tune on scratch port, promote only via gates."""
    if not background_enabled(getattr(args, "background_hillclimb", False)):
        print(json.dumps({"enabled": False, "reason": "opt-in required: "
                        f"--background-hillclimb or {ENV_BACKGROUND_HILLCLIMB}=1"}))
        return EXIT_DISABLED
    if args.max_trials > BACKGROUND_MAX_TRIALS or args.max_seconds > BACKGROUND_MAX_SECONDS:
        print(f"error: hard caps exceeded (max_trials<={BACKGROUND_MAX_TRIALS}, "
              f"max_seconds<={BACKGROUND_MAX_SECONDS})", file=sys.stderr)
        return EXIT_VALIDATION
    if not _valid_scratch_bind(args.scratch_bind):
        print(f"error: --scratch-bind must be 127.0.0.1:<port>, got {args.scratch_bind!r} "
              "(live server must stay untouched)", file=sys.stderr)
        return EXIT_VALIDATION

    dry_run = bool(args.dry_run) or not bool(args.live)
    out_dir = pathlib.Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    profile_path = out_dir / "candidate-profile.json"
    tune_receipt_path = out_dir / "tune-receipt.json"
    session_receipt_path = out_dir / "session-receipt.json"

    def _write_session(status: str, **extra: Any) -> int:
        payload = {"step": "background-hillclimb", "status": status,
                   "dry_run": dry_run, "scratch_bind": args.scratch_bind,
                   "max_trials": args.max_trials, "max_seconds": args.max_seconds,
                   "idle_window_sec": args.idle_window_sec,
                   "candidate_profile": str(profile_path),
                   "tune_receipt": str(tune_receipt_path), **extra}
        _atomic_write_json(session_receipt_path, payload)
        print(json.dumps(payload))
        return extra.get("_rc", 0)

    if not getattr(args, "assume_idle", False):
        idle_ok = wait_for_sustained_idle(
            sample_gpu_idle,
            window_sec=args.idle_window_sec, poll_sec=args.poll_sec,
            max_wait_sec=args.idle_wait_timeout_sec)
        if not idle_ok:
            return _write_session("not_idle", _rc=EXIT_NOT_IDLE,
                                   reason="GPU not idle for full window before wait timeout")

    cmd = [sys.executable, str(_TOOLS_DIR / "barbatos_tune.py"), "run",
           "--bind", args.scratch_bind, "--max-trials", str(args.max_trials),
           "--max-seconds", str(max(1, int(args.max_seconds * 0.85))),
           "--min-gain-pct", str(args.min_gain_pct), "--preset", args.preset,
           "--model", args.model, "--out-profile", str(profile_path),
           "--out-receipt", str(tune_receipt_path)]
    if dry_run:
        cmd.append("--dry-run")
    else:
        if not args.model_path:
            print("error: live background hillclimb requires --model-path", file=sys.stderr)
            return EXIT_VALIDATION
        cmd += ["--model-path", args.model_path, "--barbatos-bin", args.barbatos_bin]
        for extra in args.extra_arg or []:
            cmd += ["--extra-arg", extra]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=max(1, int(args.max_seconds)))
    except subprocess.TimeoutExpired:
        return _write_session("timeout", _rc=EXIT_VALIDATION,
                              reason=f"tune exceeded {args.max_seconds}s session cap")
    if proc.returncode != 0:
        return _write_session("tune_failed", _rc=proc.returncode,
                              stderr=(proc.stderr or "")[-500:])
    try:
        tune_receipt = json.loads(tune_receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _write_session("receipt_unreadable", _rc=EXIT_VALIDATION, reason=str(exc))

    promoted = False
    promote_reason = "dry_run: promotion skipped"
    if not dry_run and getattr(args, "promote", True):
        # Atomic promotion itself enforces parity canary + >=min-gain vs incumbent.
        if not receipt_ready_for_promote(tune_receipt):
            promote_reason = "parity canary not passed; refusing to promote"
        else:
            try:
                promo = subprocess.run(
                    [sys.executable, str(_TOOLS_DIR / "barbatos_install.py"), "promote",
                     "--candidate-profile", str(profile_path),
                     "--candidate-receipt", str(tune_receipt_path),
                     "--config-dir", str(pathlib.Path(args.config_dir).expanduser()),
                     "--min-gain-pct", str(args.min_gain_pct)],
                    capture_output=True, text=True,
                    timeout=max(1, int(args.max_seconds)))
                promoted = promo.returncode == 0
                promote_reason = "promoted" if promoted else (promo.stderr or promo.stdout)[-300:]
            except subprocess.TimeoutExpired:
                return _write_session(
                    "promote_timeout", _rc=EXIT_VALIDATION,
                    promoted=False,
                    promote_reason=f"promote timed out after {args.max_seconds}s",
                    trials_run=tune_receipt.get("trials_run"),
                )
    return _write_session("promoted" if promoted else "done",
                           promoted=promoted, promote_reason=promote_reason,
                           trials_run=tune_receipt.get("trials_run"))


# ---------------------------------------------------------------------------
# fetch-pack (Public Hugging Face download + fail-closed SHA-256 verification)
# ---------------------------------------------------------------------------
def _resolve_expected_sha256(
    explicit_sha: Optional[str],
    sha256_url: Optional[str],
    pack_url: str,
    timeout_sec: int,
    *,
    allow_unauthenticated_sidecar: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve and validate expected 64-hex SHA-256, failing closed if absent.

    Same-origin ``.sha256`` sidecars are NOT trusted by default; callers must
    provide ``explicit_sha`` (or opt in explicitly via ``allow_unauthenticated_sidecar``).
    """
    if explicit_sha:
        cleaned = explicit_sha.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", cleaned):
            return None, f"invalid --expected-sha256 format: '{explicit_sha}'"
        return cleaned, None

    if not allow_unauthenticated_sidecar:
        return None, (
            "expected SHA-256 pin is required (pass --expected-sha256 or pin digest in profile; "
            "pass --allow-unauthenticated-sidecar only for unpinned testing)"
        )

    probe_url = sha256_url or f"{pack_url}.sha256"
    try:
        _validate_pack_url(probe_url)
        opener = urllib.request.build_opener(_SafePackRedirectHandler)
        req = urllib.request.Request(
            probe_url,
            headers={"User-Agent": "barbatos-install/1.0"},
            method="GET",
        )
        with opener.open(req, timeout=timeout_sec) as resp:
            _validate_pack_url(resp.geturl())
            text = resp.read(4096).decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return None, f"failed to fetch expected SHA-256 from {probe_url}: {exc}"

    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    first_token = first_line.split()[0].lower() if first_line else ""
    if not re.fullmatch(r"[0-9a-f]{64}", first_token):
        return None, f"no valid 64-hex SHA-256 token on first line of {probe_url}"
    return first_token, None


def _download_and_hash_part(
    pack_url: str,
    part_path: pathlib.Path,
    timeout_sec: int,
    chunk_bytes: int = 1024 * 1024,
    max_bytes: int = DEFAULT_MAX_PACK_BYTES,
) -> Tuple[str, int]:
    """Stream download into part_path, fsync, and return (sha256_hex, size_bytes)."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    _validate_pack_url(pack_url)
    h = hashlib.sha256()
    total_bytes = 0
    opener = urllib.request.build_opener(_SafePackRedirectHandler)
    req = urllib.request.Request(
        pack_url,
        headers={"User-Agent": "barbatos-install/1.0"},
        method="GET",
    )
    with opener.open(req, timeout=timeout_sec) as resp:
        _validate_pack_url(resp.geturl())
        content_len = resp.headers.get("Content-Length")
        if content_len and content_len.isdigit():
            expected_len = int(content_len)
            if expected_len > max_bytes:
                raise ValueError(
                    f"pack Content-Length {expected_len} exceeds max_bytes={max_bytes}"
                )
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
                total_bytes += len(buf)
                if total_bytes > max_bytes:
                    raise ValueError(
                        f"pack download exceeded max_bytes={max_bytes} (read {total_bytes} bytes)"
                    )
                h.update(buf)
                view = memoryview(buf)
                written = 0
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError("short write during pack download")
                    written += n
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
    allow_unauthenticated_sidecar: bool = False,
    out_name: Optional[str] = None,
    timeout_sec: int = 120,
    force: bool = False,
    max_bytes: int = DEFAULT_MAX_PACK_BYTES,
) -> Tuple[int, Dict[str, Any]]:
    """Download a Barbatos pack publicly from HF and verify SHA-256 fail-closed."""
    if "\\" in pack_file or ".." in re.split(r"[\\/]", pack_file):
        return EXIT_VALIDATION, {"error": f"invalid pack subpath: {pack_file}"}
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

    if max_bytes <= 0:
        return EXIT_VALIDATION, {"error": f"max_bytes must be positive, got {max_bytes}"}

    resolved_url = pack_url or (
        f"{hf_base_url.rstrip('/')}/{hf_repo.strip('/')}/resolve/main/"
        f"{urllib.parse.quote(subpath, safe='/')}"
    )
    try:
        _validate_pack_url(resolved_url)
    except ValueError as exc:
        return EXIT_VALIDATION, {
            "step": "fetch-pack",
            "verified": False,
            "url": resolved_url,
            "error": str(exc),
        }

    expected_sha, sha_err = _resolve_expected_sha256(
        expected_sha256,
        sha256_url,
        resolved_url,
        timeout_sec,
        allow_unauthenticated_sidecar=allow_unauthenticated_sidecar,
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
                resolved_url, part_path, timeout_sec, max_bytes=max_bytes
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
    raw_max_bytes = getattr(args, "max_pack_bytes", None)
    max_bytes = DEFAULT_MAX_PACK_BYTES if raw_max_bytes is None else int(raw_max_bytes)
    rc, summary = fetch_pack(
        pack_file=args.pack_file,
        packs_dir=packs_dir,
        hf_repo=args.hf_repo,
        hf_base_url=hf_base,
        pack_url=args.url,
        expected_sha256=args.expected_sha256,
        sha256_url=args.sha256_url,
        allow_unauthenticated_sidecar=bool(getattr(args, "allow_unauthenticated_sidecar", False)),
        out_name=args.out_name,
        timeout_sec=args.timeout_sec,
        force=args.force,
        max_bytes=max_bytes,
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


def cmd_hill_climb(args: argparse.Namespace) -> int:
    """MOD-1145: delegate to tools/barbatos_hill_climb_agent.py."""
    import barbatos_hill_climb_agent as hca  # local import avoids circular startup import

    return hca.main(["run", *list(args.agent_args or [])])


def cmd_rollback(args: argparse.Namespace) -> int:
    """MOD-1145: delegate explicit rollback to tools/barbatos_hill_climb_agent.py."""
    import barbatos_hill_climb_agent as hca

    argv = ["rollback", "--config-dir", str(args.config_dir), "--target", str(args.target)]
    if args.snapshot_id:
        argv += ["--snapshot-id", str(args.snapshot_id)]
    if args.json:
        argv.append("--json")
    return hca.main(argv)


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
    boot.add_argument("--max-pack-bytes", type=int, default=DEFAULT_MAX_PACK_BYTES, help=f"Maximum pack download/copy bytes (default: {DEFAULT_MAX_PACK_BYTES})")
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

    sess = sub.add_parser("idle-session", help="One idle-gated hillclimb session on a scratch bind; live server untouched")
    sess.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR), help=f"Config directory (default: {DEFAULT_CONFIG_DIR})")
    sess.add_argument("--out-receipt", required=True, help="Session receipt JSON path (written exactly once)")
    sess.add_argument("--scratch-bind", default="127.0.0.1:8123", help="Scratch host:port for staging (default: 127.0.0.1:8123)")
    sess.add_argument("--max-trials", type=int, default=12, help="Max hillclimb trials (default: 12)")
    sess.add_argument("--min-gain-pct", type=float, default=1.0, help="Minimum %% composite-score gain (default: 1.0)")
    sess.add_argument("--dry-run", action="store_true", help="Run tune with deterministic mock evaluator")
    sess.add_argument("--live", action="store_true", help="Run tune live instead of --dry-run")
    sess.add_argument("--timeout", type=int, default=600, help="Timeout seconds for subprocess stages (default: 600)")
    sess.add_argument("--barbatos-bin", default=None, help="Path to barbatos binary (passed to tune)")
    sess.add_argument("--model-path", default=None, help="Path to .basalt model pack (passed to tune)")
    sess.add_argument("--extra-arg", action="append", default=[], help="Extra flag forwarded to barbatos serve (repeatable)")
    sess.set_defaults(func=cmd_idle_session)

    bg = sub.add_parser("background-hillclimb",
                       help="Opt-in background hillclimb: sustained-idle gate, capped tune on scratch port, gated atomic promote")
    bg.add_argument("--background-hillclimb", action="store_true",
                   help=f"Opt in (also {ENV_BACKGROUND_HILLCLIMB}=1); default OFF")
    bg.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR),
                    help=f"Config directory for promotion (default: {DEFAULT_CONFIG_DIR})")
    bg.add_argument("--out-dir", default=str(DEFAULT_CONFIG_DIR / "background-hillclimb"),
                    help="Directory for candidate profile / receipts")
    bg.add_argument("--scratch-bind", default=BACKGROUND_SCRATCH_BIND,
                    help=f"Scratch host:port only (default: {BACKGROUND_SCRATCH_BIND})")
    bg.add_argument("--max-trials", type=int, default=BACKGROUND_MAX_TRIALS,
                    help=f"Hard cap: max trials per session (default/max: {BACKGROUND_MAX_TRIALS})")
    bg.add_argument("--max-seconds", type=int, default=BACKGROUND_MAX_SECONDS,
                    help=f"Hard cap: max seconds per session (default/max: {BACKGROUND_MAX_SECONDS})")
    bg.add_argument("--min-gain-pct", type=float, default=1.0,
                    help="Minimum %% composite-score gain required to promote")
    bg.add_argument("--idle-window-sec", type=float, default=BACKGROUND_IDLE_WINDOW_SEC,
                    help=f"Sustained-idle window required before starting (default: {BACKGROUND_IDLE_WINDOW_SEC:.0f}s)")
    bg.add_argument("--poll-sec", type=float, default=BACKGROUND_POLL_SEC,
                    help="Idle-gate poll interval seconds")
    bg.add_argument("--idle-wait-timeout-sec", type=float, default=3600.0,
                    help="Max seconds to wait for the idle window (default: 3600)")
    bg.add_argument("--preset", default="interactive", help="Workload preset for barbatos_tune.py run")
    bg.add_argument("--model", default="inkling2-mini", help="Model ID for barbatos_tune.py run")
    bg.add_argument("--dry-run", action="store_true", help="Deterministic mock evaluator; never promotes")
    bg.add_argument("--live", action="store_true", help="Run live instead of dry-run (requires --model-path)")
    bg.add_argument("--assume-idle", action="store_true",
                    help="Skip GPU/AC sampling (tests/headless); still enforces caps and scratch bind")
    bg.add_argument("--no-promote", dest="promote", action="store_false", default=True,
                    help="Skip promotion even when live and gates pass")
    bg.add_argument("--barbatos-bin", default="barbatos", help="Path to barbatos binary (live)")
    bg.add_argument("--model-path", default=None, help="Path to .basalt model pack (required live)")
    bg.add_argument("--extra-arg", action="append", default=[], help="Extra flag forwarded to barbatos serve (repeatable)")
    bg.set_defaults(func=cmd_background_hillclimb)

    fetch = sub.add_parser(
        "fetch-pack",
        help="Publicly download a .basalt pack from Hugging Face (lEWFkRAD/Barbatos-Packs) with fail-closed SHA-256 verification",
    )
    fetch.add_argument("--pack-file", required=True, help="Relative pack subpath inside the HF repo (e.g. Muse-Glimmer-1.5-30B-NVFP4.basalt)")
    fetch.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help=f"Hugging Face repo ID (default: {DEFAULT_HF_REPO})")
    fetch.add_argument("--hf-base-url", default=None, help=f"HF base URL override (default: {DEFAULT_HF_BASE_URL})")
    fetch.add_argument("--url", default=None, help="Explicit pack download URL override")
    fetch.add_argument("--expected-sha256", default=None, help="Expected 64-hex SHA-256 digest (required unless --allow-unauthenticated-sidecar is explicitly set)")
    fetch.add_argument("--sha256-url", default=None, help="Explicit URL for companion .sha256 digest file (requires --allow-unauthenticated-sidecar)")
    fetch.add_argument("--allow-unauthenticated-sidecar", action="store_true", help="Allow trusting a same-origin .sha256 sidecar when --expected-sha256 is omitted")
    fetch.add_argument("--packs-dir", default=None, help=f"Destination packs directory (default: {DEFAULT_PACKS_DIR})")
    fetch.add_argument("--out-name", default=None, help="Optional output filename inside --packs-dir")
    fetch.add_argument("--timeout-sec", type=int, default=120, help="HTTP timeout seconds")
    fetch.add_argument("--max-pack-bytes", type=int, default=DEFAULT_MAX_PACK_BYTES, help=f"Maximum pack download bytes (default: {DEFAULT_MAX_PACK_BYTES})")
    fetch.add_argument("--force", action="store_true", help="Re-download even if verified pack already exists")
    fetch.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    fetch.set_defaults(func=cmd_fetch_pack)

    hc = sub.add_parser(
        "hill-climb",
        help="MOD-1145: run AI-assisted hill climb tuning loop (forwards args to barbatos_hill_climb_agent.py run)",
    )
    hc.add_argument("agent_args", nargs=argparse.REMAINDER, help="Arguments forwarded to barbatos_hill_climb_agent.py run")
    hc.set_defaults(func=cmd_hill_climb)

    rb = sub.add_parser(
        "rollback",
        help="MOD-1145: explicitly restore byte-identical prior known-good profile",
    )
    rb.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR), help=f"Config directory (default: {DEFAULT_CONFIG_DIR})")
    rb.add_argument("--snapshot-id", default=None, help="Specific snapshot_id to restore")
    rb.add_argument("--target", choices=["prior", "pre-session", "last-known-good"], default="prior")
    rb.add_argument("--json", action="store_true", help="Emit JSON rollback event")
    rb.set_defaults(func=cmd_rollback)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "hill-climb" and not (len(raw_argv) >= 2 and raw_argv[1] in ("-h", "--help")):
        import barbatos_hill_climb_agent as hca

        return hca.main(["run", *raw_argv[1:]])
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())