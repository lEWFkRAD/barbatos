#!/usr/bin/env python3
"""
barbatos_receipt.py — MOD-19 Zero-PII Telemetry Receipt Sanitizer, Validator & Prior Promoter.

Subcommands:
  sanitize        Strip all PII/paths/prompts from a raw hillclimb or verify-live receipt
                  and emit a strict allowlisted v1.0.0 anonymized receipt JSON.
  validate        Verify a sanitized receipt contains zero forbidden keys/path-like strings,
                  strict parity_canary_passed == True, and valid numeric ranges.
  merge-receipt   Promote a verified sanitized receipt into a hardware priors registry
                  (e.g. profiles/initial-priors.v1.json) enforcing MOD-19 provenance rules.

Stdlib-only Python 3.10+.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

RECEIPT_VERSION = "1.0.0"

ALLOWED_TOP_KEYS = (
    "receipt_version",
    "recorded_at",
    "engine_commit",
    "hardware_fingerprint",
    "model_target",
    "runtime_config",
    "profile_sha256",
    "scorecard",
)

ALLOWED_HW_KEYS = (
    "vendor",
    "backend",
    "arch_tag",
    "gpu_model",
    "gpu_count",
    "mem_class",
    "vram_gib",
    "bandwidth_gbps",
    "interconnect",
    "driver_major",
)

ALLOWED_MODEL_TARGET_KEYS = (
    "mode",
    "primary_model",
    "primary_quant",
    "primary_pack_sha256",
)

ALLOWED_RUNTIME_CONFIG_KEYS = (
    "max_ctx",
    "slots",
    "kv_quant",
    "auto_residual_compact",
    "dflash2_enabled",
    "dflash2_draft_conf",
    "dflash2_batch_conf",
    "dflash2_verify_block",
    "qwen4_default_passes",
    "cuda_graphs",
    "prefill_chunk_rows",
    "qsa_split_k",
    "moe_m_tile",
    "tir_enabled",
    "nvme_kv_slab",
)

ALLOWED_SCORECARD_KEYS = (
    "workload_preset",
    "short_ttft_ms",
    "cold_6k_prefill_tok_s",
    "warm_prefix_reuse_tok_s",
    "c1_decode_tok_s",
    "barbatos_decode_tps",
    "parity_canary_passed",
    "composite_score",
)

# Forbidden substrings checked case-insensitively across the serialized JSON payload.
FORBIDDEN_SUBSTRINGS = (
    "/home/",
    "c:\\",
    "users",
    "@",
    "token",
    "key",
    "secret",
    "password",
    "/root/",
    "/tmp/",
    "/var/",
    "/etc/",
    "file://",
    "http://",
    "https://",
    "extra_env",
)

# Forbidden key names checked anywhere in the JSON tree.
FORBIDDEN_KEYS = {
    "extra_env",
    "hostname",
    "host",
    "username",
    "user",
    "path",
    "model_path",
    "prompt",
    "prompts",
    "completion",
    "completions",
    "serial",
    "uuid",
    "ip",
    "ip_address",
    "mac",
    "token",
    "api_key",
    "secret",
    "password",
    "trials",
    "source",
}

STATUS_RANK = {
    "estimated_prior": 0,
    "verified_community": 1,
    "verified_physical": 2,
}

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def canonical_profile_sha256(profile: Dict[str, Any]) -> str:
    """Compute canonical SHA-256 matching barbatos_tune.py."""
    canonical = json.dumps(
        {
            "hardware_fingerprint": profile["hardware_fingerprint"],
            "model_target": profile["model_target"],
            "runtime_config": profile["runtime_config"],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _normalize_utc_timestamp(raw: Any) -> str:
    """Normalize an ISO-8601 timestamp to UTC 'YYYY-MM-DDTHH:MM:SSZ' (strips local tz offset)."""
    if isinstance(raw, str) and raw.strip():
        s = raw.strip()
        # Handle trailing 'Z'
        if s.endswith("Z"):
            s_parse = s[:-1] + "+00:00"
        else:
            # Handle compact offset like -0500 -> -05:00
            m = re.search(r"([+-]\d{2})(\d{2})$", s)
            if m:
                s_parse = s[: m.start()] + f"{m.group(1)}:{m.group(2)}"
            else:
                s_parse = s
        try:
            parsed = dt.datetime.fromisoformat(s_parse)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)
            else:
                parsed = parsed.astimezone(dt.timezone.utc)
            return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_driver_major(hw: Dict[str, Any]) -> Optional[int]:
    """Extract integer major driver version from driver_major / driver / driver_min."""
    if isinstance(hw.get("driver_major"), int) and not isinstance(hw.get("driver_major"), bool):
        return hw["driver_major"]
    for key in ("driver_major", "driver", "driver_min"):
        val = hw.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return int(val)
        if isinstance(val, str):
            m = re.match(r"^\s*(\d+)", val)
            if m:
                return int(m.group(1))
    return None


def _detect_git_short_sha(repo_hint: Optional[pathlib.Path] = None) -> Optional[str]:
    """Best-effort short git SHA from repo_hint or this script's repo."""
    cwd = repo_hint if (repo_hint and repo_hint.exists()) else pathlib.Path(__file__).resolve().parent
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip().lower()
        if GIT_SHA_RE.match(out):
            return out
    except Exception:
        pass
    return None


def _clean_short_str(val: Any, max_len: int = 128) -> Optional[str]:
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    return s[:max_len]


def _default_registry_path() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent / "profiles" / "initial-priors.v1.json"


def _lookup_prior_by_id(profile_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not profile_id:
        return None
    reg_path = _default_registry_path()
    if not reg_path.exists():
        return None
    try:
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        for p in reg.get("profiles", []):
            if p.get("profile_id") == profile_id:
                return p
    except Exception:
        return None
    return None


def _sanitize_hardware_fingerprint(
    raw_receipt: Dict[str, Any],
    profile: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    hw_src: Dict[str, Any] = {}
    # Start with profile hardware_fingerprint as fallback, then overlay detected_hardware / hardware_fingerprint
    if profile and isinstance(profile.get("hardware_fingerprint"), dict):
        hw_src.update(profile["hardware_fingerprint"])
    for key in ("hardware_fingerprint", "detected_hardware"):
        if isinstance(raw_receipt.get(key), dict):
            hw_src.update(raw_receipt[key])

    vram_raw = hw_src.get("vram_gib")
    bw_raw = hw_src.get("bandwidth_gbps")
    gpu_count_raw = hw_src.get("gpu_count")

    return {
        "vendor": _clean_short_str(hw_src.get("vendor"), 32),
        "backend": _clean_short_str(hw_src.get("backend"), 32),
        "arch_tag": _clean_short_str(hw_src.get("arch_tag"), 32),
        "gpu_model": _clean_short_str(hw_src.get("gpu_model"), 96),
        "gpu_count": int(gpu_count_raw) if _is_finite_number(gpu_count_raw) else None,
        "mem_class": _clean_short_str(hw_src.get("mem_class"), 32),
        "vram_gib": round(float(vram_raw), 2) if _is_finite_number(vram_raw) else None,
        "bandwidth_gbps": round(float(bw_raw), 2) if _is_finite_number(bw_raw) else None,
        "interconnect": _clean_short_str(hw_src.get("interconnect"), 32),
        "driver_major": _parse_driver_major(hw_src),
    }


def _sanitize_model_target(
    raw_receipt: Dict[str, Any],
    profile: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    mt_src: Dict[str, Any] = {}
    if profile and isinstance(profile.get("model_target"), dict):
        mt_src.update(profile["model_target"])
    if isinstance(raw_receipt.get("model_target"), dict):
        mt_src.update(raw_receipt["model_target"])

    pack_sha = mt_src.get("primary_pack_sha256")
    if isinstance(pack_sha, str):
        pack_sha = pack_sha.strip().lower()
        if not HEX64_RE.match(pack_sha):
            pack_sha = None
    else:
        pack_sha = None

    return {
        "mode": _clean_short_str(mt_src.get("mode"), 48),
        "primary_model": _clean_short_str(mt_src.get("primary_model"), 96),
        "primary_quant": _clean_short_str(mt_src.get("primary_quant"), 48),
        "primary_pack_sha256": pack_sha,
    }


def _sanitize_runtime_config(
    raw_receipt: Dict[str, Any],
    profile: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    rc_src: Dict[str, Any] = {}
    if profile and isinstance(profile.get("runtime_config"), dict):
        rc_src.update(profile["runtime_config"])
    for key in ("runtime_config", "winning_runtime_config"):
        if isinstance(raw_receipt.get(key), dict):
            rc_src.update(raw_receipt[key])

    # Strictly allowlisted tuning knobs ONLY — extra_env is intentionally excluded.
    out: Dict[str, Any] = {}
    for k in ALLOWED_RUNTIME_CONFIG_KEYS:
        if k not in rc_src:
            continue
        v = rc_src[k]
        if v is None:
            out[k] = None
        elif isinstance(v, bool):
            out[k] = v
        elif isinstance(v, int):
            out[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            out[k] = round(v, 4)
        elif isinstance(v, str) and k == "kv_quant":
            out[k] = _clean_short_str(v, 16)
    return out


def _sanitize_scorecard(raw_receipt: Dict[str, Any]) -> Dict[str, Any]:
    sc_src: Dict[str, Any] = {}
    for key in ("scorecard", "winning_scorecard"):
        if isinstance(raw_receipt.get(key), dict):
            sc_src.update(raw_receipt[key])

    # Top-level parity_canary_passed (used by verify-live) if not inside scorecard
    parity = sc_src.get("parity_canary_passed")
    if parity is None and "parity_canary_passed" in raw_receipt:
        parity = raw_receipt.get("parity_canary_passed")

    workload_preset = sc_src.get("workload_preset") or raw_receipt.get("workload_preset")

    def _num(name: str) -> Optional[float]:
        v = sc_src.get(name)
        if _is_finite_number(v):
            return round(float(v), 4)
        return None

    return {
        "workload_preset": _clean_short_str(workload_preset, 48),
        "short_ttft_ms": _num("short_ttft_ms"),
        "cold_6k_prefill_tok_s": _num("cold_6k_prefill_tok_s"),
        "warm_prefix_reuse_tok_s": _num("warm_prefix_reuse_tok_s"),
        "c1_decode_tok_s": _num("c1_decode_tok_s"),
        "barbatos_decode_tps": _num("barbatos_decode_tps"),
        "parity_canary_passed": parity if isinstance(parity, bool) else False,
        "composite_score": _num("composite_score"),
    }


def sanitize_receipt(
    raw_receipt: Dict[str, Any],
    profile: Optional[Dict[str, Any]] = None,
    engine_commit: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build a strict allowlisted zero-PII receipt from a raw hillclimb or verify-live receipt.
    Raises ValueError if parity_canary_passed is not strictly True.
    """
    if not isinstance(raw_receipt, dict):
        raise ValueError("raw receipt must be a JSON object")

    # Resolve fallback profile from initial-priors.v1.json if --profile was not supplied
    resolved_profile = profile
    if resolved_profile is None:
        pid = (
            raw_receipt.get("winning_profile_id")
            or raw_receipt.get("profile_id")
            or raw_receipt.get("starting_prior")
        )
        resolved_profile = _lookup_prior_by_id(pid if isinstance(pid, str) else None)

    scorecard = _sanitize_scorecard(raw_receipt)
    # Fail closed if parity_canary_passed is not strictly True
    if scorecard.get("parity_canary_passed") is not True:
        raise ValueError("parity_canary_passed must be strictly True (fail-closed)")

    hw = _sanitize_hardware_fingerprint(raw_receipt, resolved_profile)
    mt = _sanitize_model_target(raw_receipt, resolved_profile)
    rc = _sanitize_runtime_config(raw_receipt, resolved_profile)

    # Engine commit: explicit arg > raw_receipt > profile provenance > local git short SHA > None
    commit_candidate = (
        engine_commit
        or raw_receipt.get("engine_commit")
        or (
            resolved_profile.get("provenance", {}).get("engine_commit")
            if isinstance(resolved_profile, dict)
            else None
        )
        or _detect_git_short_sha()
    )
    clean_commit: Optional[str] = None
    if isinstance(commit_candidate, str):
        c = commit_candidate.strip().lower()
        if GIT_SHA_RE.match(c):
            clean_commit = c

    # Profile SHA-256: prefer explicit valid 64-hex from raw receipt / profile, else compute canonically
    sha_candidate = (
        raw_receipt.get("winning_profile_sha256")
        or raw_receipt.get("profile_sha256")
        or (
            resolved_profile.get("provenance", {}).get("profile_sha256")
            if isinstance(resolved_profile, dict)
            else None
        )
    )
    if isinstance(sha_candidate, str) and HEX64_RE.match(sha_candidate.strip().lower()):
        profile_sha = sha_candidate.strip().lower()
    else:
        profile_sha = canonical_profile_sha256(
            {
                "hardware_fingerprint": hw,
                "model_target": mt,
                "runtime_config": rc,
            }
        )

    sanitized = {
        "receipt_version": RECEIPT_VERSION,
        "recorded_at": _normalize_utc_timestamp(raw_receipt.get("recorded_at")),
        "engine_commit": clean_commit,
        "hardware_fingerprint": hw,
        "model_target": mt,
        "runtime_config": rc,
        "profile_sha256": profile_sha,
        "scorecard": scorecard,
    }
    return sanitized


def _collect_all_keys(obj: Any, path: str = "") -> List[Tuple[str, str]]:
    found: List[Tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            full = f"{path}.{k}" if path else str(k)
            found.append((str(k), full))
            found.extend(_collect_all_keys(v, full))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            found.extend(_collect_all_keys(item, f"{path}[{i}]"))
    return found


def validate_receipt(receipt: Any) -> List[str]:
    """
    Validate a sanitized receipt. Returns a list of violation strings (empty == valid).
    """
    errors: List[str] = []

    if not isinstance(receipt, dict):
        return ["receipt root must be a JSON object"]

    # 1. Strict top-level key allowlist
    extra_top = set(receipt.keys()) - set(ALLOWED_TOP_KEYS)
    missing_top = set(ALLOWED_TOP_KEYS) - set(receipt.keys())
    if extra_top:
        errors.append(f"forbidden top-level keys: {sorted(extra_top)}")
    if missing_top:
        errors.append(f"missing required top-level keys: {sorted(missing_top)}")

    if receipt.get("receipt_version") != RECEIPT_VERSION:
        errors.append(f"receipt_version must be '{RECEIPT_VERSION}'")

    recorded_at = receipt.get("recorded_at")
    if not isinstance(recorded_at, str) or not ISO_UTC_RE.match(recorded_at):
        errors.append("recorded_at must be an ISO-8601 UTC timestamp (YYYY-MM-DDTHH:MM:SSZ)")

    engine_commit = receipt.get("engine_commit")
    if engine_commit is not None and (
        not isinstance(engine_commit, str) or not GIT_SHA_RE.match(engine_commit)
    ):
        errors.append("engine_commit must be a lowercase git hex SHA (7-40 chars) or null")

    profile_sha = receipt.get("profile_sha256")
    if not isinstance(profile_sha, str) or not HEX64_RE.match(profile_sha):
        errors.append("profile_sha256 must be a 64-char lowercase hex SHA-256")

    # 2. Check nested keys against strict allowlists & forbidden key names
    for k, full_path in _collect_all_keys(receipt):
        if k.lower() in FORBIDDEN_KEYS:
            errors.append(f"forbidden key '{k}' at {full_path}")

    hw = receipt.get("hardware_fingerprint")
    if not isinstance(hw, dict):
        errors.append("hardware_fingerprint must be an object")
    else:
        extra_hw = set(hw.keys()) - set(ALLOWED_HW_KEYS)
        if extra_hw:
            errors.append(f"forbidden hardware_fingerprint keys: {sorted(extra_hw)}")
        if not hw.get("vendor") or not isinstance(hw.get("vendor"), str):
            errors.append("hardware_fingerprint.vendor is required")
        if not hw.get("arch_tag") or not isinstance(hw.get("arch_tag"), str):
            errors.append("hardware_fingerprint.arch_tag is required")
        gc = hw.get("gpu_count")
        if gc is not None and (not isinstance(gc, int) or isinstance(gc, bool) or gc < 1 or gc > 64):
            errors.append("hardware_fingerprint.gpu_count must be an integer in [1, 64]")
        vram = hw.get("vram_gib")
        if vram is not None and (not _is_finite_number(vram) or vram <= 0 or vram > 4096):
            errors.append("hardware_fingerprint.vram_gib must be in (0, 4096]")
        bw = hw.get("bandwidth_gbps")
        if bw is not None and (not _is_finite_number(bw) or bw <= 0 or bw > 100000):
            errors.append("hardware_fingerprint.bandwidth_gbps must be in (0, 100000]")
        dm = hw.get("driver_major")
        if dm is not None and (not isinstance(dm, int) or isinstance(dm, bool) or dm < 1 or dm > 9999):
            errors.append("hardware_fingerprint.driver_major must be an integer in [1, 9999]")

    mt = receipt.get("model_target")
    if not isinstance(mt, dict):
        errors.append("model_target must be an object")
    else:
        extra_mt = set(mt.keys()) - set(ALLOWED_MODEL_TARGET_KEYS)
        if extra_mt:
            errors.append(f"forbidden model_target keys: {sorted(extra_mt)}")
        psha = mt.get("primary_pack_sha256")
        if psha is not None and (not isinstance(psha, str) or not HEX64_RE.match(psha)):
            errors.append("model_target.primary_pack_sha256 must be 64-char hex or null")

    rc = receipt.get("runtime_config")
    if not isinstance(rc, dict):
        errors.append("runtime_config must be an object")
    else:
        extra_rc = set(rc.keys()) - set(ALLOWED_RUNTIME_CONFIG_KEYS)
        if extra_rc:
            errors.append(f"forbidden runtime_config keys: {sorted(extra_rc)}")
        if "max_ctx" in rc and rc["max_ctx"] is not None:
            if not isinstance(rc["max_ctx"], int) or isinstance(rc["max_ctx"], bool) or not (256 <= rc["max_ctx"] <= 4_194_304):
                errors.append("runtime_config.max_ctx must be an integer in [256, 4194304]")
        if "slots" in rc and rc["slots"] is not None:
            if not isinstance(rc["slots"], int) or isinstance(rc["slots"], bool) or not (1 <= rc["slots"] <= 512):
                errors.append("runtime_config.slots must be an integer in [1, 512]")
        for conf_k in ("dflash2_draft_conf", "dflash2_batch_conf"):
            if conf_k in rc and rc[conf_k] is not None:
                if not _is_finite_number(rc[conf_k]) or not (0.0 <= rc[conf_k] <= 1.0):
                    errors.append(f"runtime_config.{conf_k} must be in [0.0, 1.0]")
        if "qsa_split_k" in rc and rc["qsa_split_k"] is not None:
            if not isinstance(rc["qsa_split_k"], int) or isinstance(rc["qsa_split_k"], bool) or not (1 <= rc["qsa_split_k"] <= 256):
                errors.append("runtime_config.qsa_split_k must be an integer in [1, 256]")

    sc = receipt.get("scorecard")
    if not isinstance(sc, dict):
        errors.append("scorecard must be an object")
    else:
        extra_sc = set(sc.keys()) - set(ALLOWED_SCORECARD_KEYS)
        if extra_sc:
            errors.append(f"forbidden scorecard keys: {sorted(extra_sc)}")
        if sc.get("parity_canary_passed") is not True:
            errors.append("scorecard.parity_canary_passed must be strictly True")
        numeric_bounds = {
            "short_ttft_ms": (0.0, 600_000.0),
            "cold_6k_prefill_tok_s": (0.0, 10_000_000.0),
            "warm_prefix_reuse_tok_s": (0.0, 100_000_000.0),
            "c1_decode_tok_s": (0.0, 100_000.0),
            "barbatos_decode_tps": (0.0, 100_000.0),
            "composite_score": (0.0, 1_000_000.0),
        }
        for field, (lo, hi) in numeric_bounds.items():
            val = sc.get(field)
            if val is not None:
                if not _is_finite_number(val) or not (lo < val <= hi):
                    errors.append(f"scorecard.{field} must be in ({lo}, {hi}]")

    # 3. Full serialized payload scan for forbidden PII / path-like strings
    serialized = json.dumps(receipt, sort_keys=True)
    lowered = serialized.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in lowered:
            errors.append(f"forbidden substring '{bad}' detected in serialized payload")

    # Check for Windows drive path pattern like D:\ or UNC paths
    if re.search(r"[a-zA-Z]:\\\\", serialized):
        errors.append("Windows drive path pattern detected in serialized payload")

    return errors


def _norm_gpu_model(name: Optional[str]) -> str:
    if not isinstance(name, str):
        return ""
    s = name.strip().lower()
    for prefix in ("nvidia ", "amd ", "apple ", "intel "):
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
    return s


def _find_matching_profile_index(
    profiles: List[Dict[str, Any]],
    receipt: Dict[str, Any],
) -> Optional[int]:
    """
    Match a sanitized receipt to an existing registry row by hardware_fingerprint
    (vendor, arch_tag, normalized gpu_model, gpu_count, mem_class) with model_target
    mode/primary_model as tie-breaker when multiple profiles share the same GPU.
    """
    rhw = receipt.get("hardware_fingerprint", {})
    rmt = receipt.get("model_target", {})
    r_vendor = (rhw.get("vendor") or "").lower()
    r_arch = (rhw.get("arch_tag") or "").lower()
    r_gpu = _norm_gpu_model(rhw.get("gpu_model"))
    r_count = rhw.get("gpu_count")
    r_mem = (rhw.get("mem_class") or "").lower()
    r_mode = (rmt.get("mode") or "").lower()
    r_model = (rmt.get("primary_model") or "").lower()

    candidates: List[Tuple[int, int]] = []
    for idx, prof in enumerate(profiles):
        phw = prof.get("hardware_fingerprint", {})
        if (phw.get("vendor") or "").lower() != r_vendor:
            continue
        if (phw.get("arch_tag") or "").lower() != r_arch:
            continue
        if (phw.get("mem_class") or "").lower() != r_mem:
            continue
        if r_count is not None and phw.get("gpu_count") != r_count:
            continue

        p_gpu = _norm_gpu_model(phw.get("gpu_model"))
        if r_gpu and p_gpu and r_gpu != p_gpu:
            # Allow substring match (e.g. "RTX 5080" in "RTX 5080 / RTX 5070 Ti (16GB class)")
            if r_gpu not in p_gpu and p_gpu not in r_gpu:
                continue

        # Tie-breaker score
        tie = 0
        pmt = prof.get("model_target", {})
        if r_mode and (pmt.get("mode") or "").lower() == r_mode:
            tie += 2
        if r_model and (pmt.get("primary_model") or "").lower() == r_model:
            tie += 2
        if r_gpu and p_gpu and r_gpu == p_gpu:
            tie += 1
        candidates.append((tie, idx))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def merge_receipt_into_registry(
    registry: Dict[str, Any],
    receipt: Dict[str, Any],
    source_tier: str = "community",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Apply MOD-19 registry promotion rules to a deep copy of `registry`.
    Returns (updated_registry, summary_dict).
    """
    if source_tier not in ("physical", "community"):
        raise ValueError(f"invalid source_tier: {source_tier}")

    violations = validate_receipt(receipt)
    if violations:
        raise ValueError("receipt failed validation: " + "; ".join(violations))

    updated = copy.deepcopy(registry)
    profiles = updated.get("profiles")
    if not isinstance(profiles, list):
        raise ValueError("registry JSON must contain a 'profiles' list")

    idx = _find_matching_profile_index(profiles, receipt)
    if idx is None:
        raise LookupError("no matching hardware_fingerprint row found in registry")

    row = profiles[idx]
    prov = row.setdefault("provenance", {})
    current_status = prov.get("status", "estimated_prior")
    if current_status not in STATUS_RANK:
        current_status = "estimated_prior"

    target_status = "verified_physical" if source_tier == "physical" else "verified_community"
    current_rank = STATUS_RANK[current_status]
    target_rank = STATUS_RANK[target_status]

    # Rule: verified_physical is NEVER downgraded by community or estimated_prior
    if target_rank < current_rank:
        return updated, {
            "action": "rejected_no_downgrade",
            "profile_id": row.get("profile_id"),
            "current_status": current_status,
            "incoming_status": target_status,
            "reason": f"cannot downgrade {current_status} with {target_status} receipt",
        }

    # Score check: only upgrade if composite_score improves (or prior had no composite_score yet)
    old_sc = row.get("scorecard") or {}
    old_score = old_sc.get("composite_score")
    new_sc = receipt.get("scorecard") or {}
    new_score = new_sc.get("composite_score")

    if _is_finite_number(old_score):
        if not _is_finite_number(new_score) or float(new_score) <= float(old_score):
            return updated, {
                "action": "skipped_no_improvement",
                "profile_id": row.get("profile_id"),
                "current_status": current_status,
                "old_composite_score": old_score,
                "new_composite_score": new_score,
                "reason": "receipt composite_score did not improve over existing verified/scored prior",
            }

    # Apply promotion & config/scorecard updates
    rc = row.setdefault("runtime_config", {})
    for k, v in receipt.get("runtime_config", {}).items():
        if k in ALLOWED_RUNTIME_CONFIG_KEYS:
            rc[k] = v

    sc = row.setdefault("scorecard", {})
    for k in ALLOWED_SCORECARD_KEYS:
        if k in new_sc and new_sc[k] is not None:
            sc[k] = new_sc[k]
    sc["parity_canary_passed"] = True

    new_status = target_status if target_rank >= current_rank else current_status
    prov["status"] = new_status
    prov["recorded_at"] = receipt["recorded_at"]
    if receipt.get("engine_commit"):
        prov["engine_commit"] = receipt["engine_commit"]
    prov["source"] = f"receipt:{source_tier}"
    prov["profile_sha256"] = canonical_profile_sha256(row)

    updated["generated_at"] = receipt["recorded_at"]

    return updated, {
        "action": "promoted",
        "profile_id": row.get("profile_id"),
        "previous_status": current_status,
        "new_status": new_status,
        "old_composite_score": old_score,
        "new_composite_score": new_score,
        "profile_sha256": prov["profile_sha256"],
    }


def _atomic_write_json(path: pathlib.Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".barbatos_receipt_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _load_json_file(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_sanitize(args: argparse.Namespace) -> int:
    in_path = args.input or args.in_file
    if not in_path:
        print("ERROR: input receipt path is required", file=sys.stderr)
        return 2

    try:
        raw = _load_json_file(in_path)
    except Exception as exc:
        print(f"ERROR: failed to read raw receipt {in_path}: {exc}", file=sys.stderr)
        return 2

    profile = None
    if args.profile:
        try:
            profile = _load_json_file(args.profile)
        except Exception as exc:
            print(f"ERROR: failed to read profile {args.profile}: {exc}", file=sys.stderr)
            return 2

    try:
        sanitized = sanitize_receipt(raw, profile=profile, engine_commit=args.engine_commit)
    except ValueError as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 2

    violations = validate_receipt(sanitized)
    if violations:
        print("REJECTED: sanitized receipt failed self-validation:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 2

    if args.out:
        _atomic_write_json(args.out, sanitized)
    else:
        print(json.dumps(sanitized, indent=2))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    in_path = args.input or args.in_file
    if not in_path:
        print("ERROR: receipt path is required", file=sys.stderr)
        return 2

    try:
        receipt = _load_json_file(in_path)
    except Exception as exc:
        print(f"REJECTED: failed to parse JSON {in_path}: {exc}", file=sys.stderr)
        return 2

    violations = validate_receipt(receipt)
    if violations:
        print(f"REJECTED ({len(violations)} violation(s)):", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 2

    print(f"VALID: {in_path} (receipt_version={receipt['receipt_version']}, profile_sha256={receipt['profile_sha256'][:12]}...)")
    return 0


def cmd_merge_receipt(args: argparse.Namespace) -> int:
    try:
        registry = _load_json_file(args.registry)
    except Exception as exc:
        print(f"ERROR: failed to read registry {args.registry}: {exc}", file=sys.stderr)
        return 2

    try:
        receipt = _load_json_file(args.receipt)
    except Exception as exc:
        print(f"ERROR: failed to read receipt {args.receipt}: {exc}", file=sys.stderr)
        return 2

    try:
        updated_registry, summary = merge_receipt_into_registry(
            registry=registry,
            receipt=receipt,
            source_tier=args.source_tier,
        )
    except (ValueError, LookupError) as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 2

    if args.out:
        _atomic_write_json(args.out, updated_registry)

    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Barbatos MOD-19 zero-PII telemetry receipt sanitizer, validator, and prior-registry promoter"
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_san = sub.add_parser("sanitize", help="Sanitize a raw hillclimb or verify-live receipt into zero-PII v1.0.0 JSON")
    p_san.add_argument("input", nargs="?", type=pathlib.Path, default=None, help="Raw receipt JSON path")
    p_san.add_argument("--in", "--receipt", dest="in_file", type=pathlib.Path, default=None, help="Raw receipt JSON path (alternative flag)")
    p_san.add_argument("--profile", type=pathlib.Path, default=None, help="Optional profile JSON path for model_target / hardware fallback")
    p_san.add_argument("--engine-commit", type=str, default=None, help="Optional git short SHA override")
    p_san.add_argument("--out", type=pathlib.Path, default=None, help="Output sanitized receipt JSON path (stdout if omitted)")
    p_san.set_defaults(func=cmd_sanitize)

    p_val = sub.add_parser("validate", help="Validate a sanitized receipt JSON (exit 0 clean, 2 rejected)")
    p_val.add_argument("input", nargs="?", type=pathlib.Path, default=None, help="Sanitized receipt JSON path")
    p_val.add_argument("--in", "--receipt", dest="in_file", type=pathlib.Path, default=None, help="Sanitized receipt JSON path (alternative flag)")
    p_val.set_defaults(func=cmd_validate)

    p_mrg = sub.add_parser("merge-receipt", help="Promote a validated receipt into a hardware priors registry")
    p_mrg.add_argument("--registry", type=pathlib.Path, required=True, help="Input priors registry JSON (e.g. profiles/initial-priors.v1.json)")
    p_mrg.add_argument("--receipt", type=pathlib.Path, required=True, help="Sanitized receipt JSON path")
    p_mrg.add_argument("--out", type=pathlib.Path, required=True, help="Output updated registry JSON path")
    p_mrg.add_argument("--source-tier", choices=("physical", "community"), default="community", help="Source trust tier (default: community)")
    p_mrg.set_defaults(func=cmd_merge_receipt)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
