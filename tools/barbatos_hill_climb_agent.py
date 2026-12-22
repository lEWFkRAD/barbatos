#!/usr/bin/env python3
"""MOD-1145: AI-assisted hill climb agent tuning loop for Barbatos on customer hardware.

Modeled on the Glimmer hill climb run on onyx:
  probe hardware -> assess hardware familiarity & idle/AC gate -> baseline measure
  -> propose candidate -> autonomy boundary & PendingApproval gate -> LKG snapshot
  -> measure vs incumbent (parity canary + scorecard + hard thermal/VRAM/stability bounds)
  -> keep ONLY when verified strictly better -> automatic rollback on violation/crash
  -> emit structured JSON report + customer-visible Markdown view + optional opt-in zero-PII receipt.

Design rulings (Dec 22, 2026):
  - Autonomous: runtime engine knob tuning inside the prior's thermal/VRAM/stability
    safety envelope when idle and on AC power (max_temp_c <= 85C default, VRAM headroom,
    parity canary pass, composite score gain >= 1.0%).
  - Approval required: anything outside the safety envelope (raising thermal/VRAM limits,
    driver/OS changes, model class or model pack changes, out-of-envelope knobs, or
    first run on an unknown hardware class). Emits a structured PendingApproval and
    refuses to apply until explicit approval is supplied.
  - Automatic + explicit rollback: snapshots byte-exact last known good config before
    every trial; automatically rolls back on thermal violation, VRAM violation, parity
    failure, crash/timeout, or post-promotion regression; explicit `rollback` CLI command
    restores byte-identical prior known-good config.
  - Telemetry is strictly opt-in and zero-PII (validated via barbatos_receipt.py).

Stdlib-only, Python 3.10+.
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
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_TOOLS_DIR = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _TOOLS_DIR.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import barbatos_install as bi  # noqa: E402
import barbatos_receipt as br  # noqa: E402
import barbatos_tune as bt  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Safety Envelope Defaults
# ---------------------------------------------------------------------------

REPORT_SCHEMA_VERSION = "1.0.0"
DEFAULT_MAX_TEMP_C = 85.0
DEFAULT_MIN_GAIN_PCT = 1.0
DEFAULT_MAX_TRIALS = bi.BACKGROUND_MAX_TRIALS  # 12
DEFAULT_MAX_SECONDS = bi.BACKGROUND_MAX_SECONDS  # 600
DEFAULT_SCRATCH_BIND = bi.BACKGROUND_SCRATCH_BIND  # 127.0.0.1:8123
STATE_SUBDIR = "hill-climb"
ENV_TELEMETRY_OPT_IN = "BARBATOS_TELEMETRY_OPT_IN"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_APPROVAL_REQUIRED = 4
EXIT_NOT_IDLE = bi.EXIT_NOT_IDLE  # 10

# Schema-validated runtime engine knobs permitted inside the autonomous safety envelope.
AUTONOMOUS_KNOB_VALIDATORS: Dict[str, Callable[[Any], bool]] = {
    "qsa_split_k": lambda v: isinstance(v, int) and not isinstance(v, bool) and v in (4, 8, 16, 32),
    "moe_m_tile": lambda v: isinstance(v, int) and not isinstance(v, bool) and v in (32, 64, 128),
    "prefill_chunk_rows": lambda v: isinstance(v, int) and not isinstance(v, bool) and 32 <= v <= 4096,
    "dflash2_enabled": lambda v: isinstance(v, bool),
    "dflash2_verify_block": lambda v: isinstance(v, int) and not isinstance(v, bool) and v in (4, 6, 8, 12, 16),
    "dflash2_draft_conf": lambda v: _is_finite_number(v) and 0.0 <= float(v) <= 1.0,
    "dflash2_batch_conf": lambda v: _is_finite_number(v) and 0.0 <= float(v) <= 1.0,
    "cuda_graphs": lambda v: isinstance(v, bool),
    "kv_quant": lambda v: isinstance(v, str) and v in ("fp16", "bf16", "fp8", "int8", "q8_0", "q4_0", "int2_res"),
    "auto_residual_compact": lambda v: isinstance(v, bool),
    "tir_enabled": lambda v: isinstance(v, bool),
    "nvme_kv_slab": lambda v: isinstance(v, bool),
    "qwen4_default_passes": lambda v: isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 3,
    # Ultra V2 Blackwell runtime knobs (barbatos_tune.ULTRA_V2_DISCRETE_SEARCH_SPACE)
    "ple_vram": lambda v: isinstance(v, bool),
    "gdn_state_fp16": lambda v: isinstance(v, bool),
    "nvfp4_dense": lambda v: isinstance(v, bool),
    "batch64": lambda v: isinstance(v, bool),
    "tree_spec": lambda v: isinstance(v, str) and v in ("off", "sampled"),
    "prewarm_graphs": lambda v: isinstance(v, bool),
    "prefix_pool_max": lambda v: isinstance(v, int) and not isinstance(v, bool) and v in (0, 16, 32),
    # VRAM-sensitive knobs: allowed autonomously ONLY when staying at or below prior ceiling
    "slots": lambda v: isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 512,
    "max_ctx": lambda v: isinstance(v, int) and not isinstance(v, bool) and 4096 <= v <= 4_194_304,
    "moe_expert_budget_gib": lambda v: _is_finite_number(v) and float(v) > 0.0,
}

# Knobs that cannot be raised above the prior ceiling without approval (VRAM envelope risk).
VRAM_BOUNDED_CEILING_KNOBS = ("slots", "max_ctx", "moe_expert_budget_gib")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def _sha256_file_bytes(path: pathlib.Path) -> Optional[str]:
    try:
        return _sha256_bytes(path.read_bytes())
    except OSError:
        return None


def _atomic_write_bytes(path: pathlib.Path, data: bytes) -> None:
    """Atomically write exact bytes: same-dir temp file -> fsync -> os.replace -> dir fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write during atomic byte write")
            written += n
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
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _atomic_write_text(path: pathlib.Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class SafetyEnvelopeBounds:
    max_temp_c: float
    min_free_vram_gib: float
    estimated_vram_gib: float
    min_gain_pct: float = DEFAULT_MIN_GAIN_PCT
    require_parity_canary: bool = True

    @classmethod
    def from_profile(
        cls,
        profile: Dict[str, Any],
        *,
        max_temp_cap_c: float = DEFAULT_MAX_TEMP_C,
        min_gain_pct: float = DEFAULT_MIN_GAIN_PCT,
    ) -> "SafetyEnvelopeBounds":
        se = profile.get("safety_envelope") or {}
        prior_temp = float(se.get("max_temp_c", DEFAULT_MAX_TEMP_C))
        effective_temp = min(prior_temp, float(max_temp_cap_c))
        min_free = float(se.get("min_free_vram_gib", 2.0))
        est_vram = float(se.get("estimated_vram_gib", 0.0))
        return cls(
            max_temp_c=effective_temp,
            min_free_vram_gib=min_free,
            estimated_vram_gib=est_vram,
            min_gain_pct=float(min_gain_pct),
            require_parity_canary=True,
        )


@dataclass
class CandidateProposal:
    proposal_id: str
    title: str
    category: str = "runtime_knob"
    runtime_changes: Dict[str, Any] = field(default_factory=dict)
    model_target_changes: Dict[str, Any] = field(default_factory=dict)
    safety_envelope_changes: Dict[str, Any] = field(default_factory=dict)
    system_changes: Dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    risk: str = "low"
    expected_impact: str = ""
    source: str = "agent_heuristic"

    def all_changes(self) -> Dict[str, Any]:
        changes: Dict[str, Any] = {}
        if self.runtime_changes:
            changes["runtime_config"] = copy.deepcopy(self.runtime_changes)
        if self.model_target_changes:
            changes["model_target"] = copy.deepcopy(self.model_target_changes)
        if self.safety_envelope_changes:
            changes["safety_envelope"] = copy.deepcopy(self.safety_envelope_changes)
        if self.system_changes:
            changes["system"] = copy.deepcopy(self.system_changes)
        return changes

    def approval_digest(self) -> str:
        payload = {
            "proposal_id": self.proposal_id,
            "category": self.category,
            "changes": self.all_changes(),
        }
        return _sha256_bytes(_canonical_json_bytes(payload))[:16]


@dataclass
class PendingApproval:
    proposal_id: str
    approval_digest: str
    category: str
    title: str
    changes: Dict[str, Any]
    rationale: str
    risk: str
    expected_impact: str
    current_bounds: Dict[str, Any]
    requested_bounds: Dict[str, Any]
    reasons: List[str]
    status: str = "pending"
    created_at: str = field(default_factory=_utc_now_iso)
    approved_at: Optional[str] = None
    approved_by: Optional[str] = None


@dataclass
class MeasurementResult:
    ok: bool
    reason: str
    parity_canary_passed: bool
    metrics: Dict[str, Any] = field(default_factory=dict)
    gpu_temp_c: Optional[float] = None
    free_vram_gib: Optional[float] = None
    failure_category: Optional[str] = None


@dataclass
class TrialRecord:
    trial_index: int
    proposal_id: str
    title: str
    category: str
    changes: Dict[str, Any]
    rationale: str
    autonomy: str
    decision: str  # accepted | rejected | rolled_back | pending_approval
    reason: str
    failure_category: Optional[str]
    incumbent_score: float
    candidate_score: Optional[float]
    gain_pct: Optional[float]
    parity_canary_passed: Optional[bool]
    gpu_temp_c: Optional[float]
    free_vram_gib: Optional[float]
    metrics: Dict[str, Any] = field(default_factory=dict)
    snapshot_id: Optional[str] = None
    rollback_triggered: bool = False
    timestamp: str = field(default_factory=_utc_now_iso)


@dataclass
class RollbackEvent:
    event_id: str
    mode: str  # automatic | explicit
    trigger: str
    proposal_id: Optional[str]
    snapshot_id: str
    restored_active_sha256: str
    expected_active_sha256: str
    byte_identical: bool
    ceiling_restored: bool
    reason: str
    timestamp: str = field(default_factory=_utc_now_iso)


# ---------------------------------------------------------------------------
# Hardware Familiarity Classification
# ---------------------------------------------------------------------------


def hardware_class_key(hw: Dict[str, Any]) -> str:
    """Stable anonymized key representing a hardware class (zero PII)."""
    vendor = str(hw.get("vendor") or "unknown").strip().lower()
    arch = str(hw.get("arch_tag") or "unknown").strip().lower()
    mem = str(hw.get("mem_class") or "unknown").strip().lower()
    gpu = str(hw.get("gpu_model") or "unknown").strip().lower()
    vram = int(round(float(hw.get("vram_gib") or 0.0)))
    return f"{vendor}:{arch}:{mem}:{gpu}:{vram}g"


def classify_hardware_match(
    hw: Dict[str, Any],
    prior: Dict[str, Any],
    registry_profiles: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, str]:
    """Classify whether detected hardware belongs to a known class or is unknown.

    Returns (match_class, note) where match_class is one of:
      - 'known_exact'            : exact match to a registered prior
      - 'known_family'           : same vendor + arch_tag + mem_class as a registered prior
      - 'unknown_hardware_class' : first run on unrecognized vendor/arch/mem class (requires approval)
    """
    matched_via = bi._matched_via(hw, prior)
    if matched_via == "exact":
        return "known_exact", f"exact match to prior '{prior.get('profile_id')}'"

    profiles = list(registry_profiles) if registry_profiles is not None else [prior]
    hw_vendor = str(hw.get("vendor") or "").strip().lower()
    hw_arch = str(hw.get("arch_tag") or "").strip().lower()
    hw_mem = str(hw.get("mem_class") or "").strip().lower()
    hw_vram = float(hw.get("vram_gib") or 0.0)

    if hw_vendor in ("", "unknown", "cpu") or hw_arch in ("", "unknown", "cpu"):
        return (
            "unknown_hardware_class",
            f"unrecognized or CPU-only hardware class ({hw_vendor}/{hw_arch}/{hw.get('gpu_model')})",
        )

    for p in profiles:
        fp = p.get("hardware_fingerprint") or {}
        if (
            str(fp.get("vendor") or "").strip().lower() == hw_vendor
            and str(fp.get("arch_tag") or "").strip().lower() == hw_arch
            and str(fp.get("mem_class") or "").strip().lower() == hw_mem
        ):
            # Same vendor/arch/mem_class; verify VRAM is at least within reasonable factor
            p_vram = float(fp.get("vram_gib") or 0.0)
            if p_vram > 0 and hw_vram >= 4.0:
                return (
                    "known_family",
                    f"matched registered hardware family ({hw_vendor}/{hw_arch}/{hw_mem}) via '{prior.get('profile_id')}'",
                )

    return (
        "unknown_hardware_class",
        f"no registered prior covers hardware class ({hw_vendor}/{hw_arch}/{hw_mem}, gpu='{hw.get('gpu_model')}')",
    )


# ---------------------------------------------------------------------------
# Autonomy Boundary Gate
# ---------------------------------------------------------------------------


def check_autonomy_boundary(
    proposal: CandidateProposal,
    incumbent_profile: Dict[str, Any],
    bounds: SafetyEnvelopeBounds,
    approved_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[bool, Optional[PendingApproval], SafetyEnvelopeBounds]:
    """Evaluate whether a proposal is within the autonomous boundary or needs approval.

    Returns (allowed, pending_approval_or_none, effective_bounds_for_trial).
    If allowed is False, caller MUST NOT apply the proposal and must surface the PendingApproval.
    """
    reasons: List[str] = []
    category = proposal.category
    inc_rc = incumbent_profile.get("runtime_config") or {}
    inc_se = incumbent_profile.get("safety_envelope") or {}
    requested_bounds = {
        "max_temp_c": bounds.max_temp_c,
        "min_free_vram_gib": bounds.min_free_vram_gib,
        "estimated_vram_gib": bounds.estimated_vram_gib,
    }
    current_bounds = dict(requested_bounds)

    # 1. Model class / model pack changes ALWAYS require explicit approval.
    if proposal.model_target_changes:
        category = "model_pack_change"
        keys = ", ".join(sorted(proposal.model_target_changes.keys()))
        reasons.append(f"model_target mutation ({keys}) changes model class/pack outside autonomous knob boundary")

    # 2. Driver / OS / system changes ALWAYS require explicit approval.
    if proposal.system_changes:
        category = "driver_change"
        keys = ", ".join(sorted(proposal.system_changes.keys()))
        reasons.append(f"system/driver change ({keys}) requires explicit customer approval")

    # 3. Safety envelope expansion (raising thermal cap or reducing VRAM headroom) requires approval.
    if proposal.safety_envelope_changes:
        for k, v in proposal.safety_envelope_changes.items():
            if k == "max_temp_c":
                if not _is_finite_number(v):
                    reasons.append(f"invalid safety_envelope.max_temp_c={v!r}")
                else:
                    req_temp = float(v)
                    requested_bounds["max_temp_c"] = req_temp
                    if req_temp > bounds.max_temp_c or req_temp > DEFAULT_MAX_TEMP_C:
                        category = "safety_envelope_expansion"
                        reasons.append(
                            f"raising thermal ceiling max_temp_c from {bounds.max_temp_c:.1f}C to {req_temp:.1f}C "
                            f"exceeds autonomous thermal envelope"
                        )
            elif k == "min_free_vram_gib":
                if not _is_finite_number(v):
                    reasons.append(f"invalid safety_envelope.min_free_vram_gib={v!r}")
                else:
                    req_vram = float(v)
                    requested_bounds["min_free_vram_gib"] = req_vram
                    if req_vram < bounds.min_free_vram_gib:
                        category = "safety_envelope_expansion"
                        reasons.append(
                            f"lowering VRAM reserve min_free_vram_gib from {bounds.min_free_vram_gib:.2f} GiB "
                            f"to {req_vram:.2f} GiB exceeds autonomous VRAM safety envelope"
                        )
            elif k == "estimated_vram_gib":
                if not _is_finite_number(v) or float(v) > bounds.estimated_vram_gib:
                    category = "safety_envelope_expansion"
                    requested_bounds["estimated_vram_gib"] = v
                    reasons.append(
                        f"raising estimated_vram_gib ({inc_se.get('estimated_vram_gib')} -> {v}) "
                        f"requires explicit approval"
                    )
            else:
                category = "safety_envelope_expansion"
                reasons.append(f"mutating safety_envelope.{k} requires explicit approval")

    # 4. Runtime config knobs must be allowlisted, schema-valid, and not expand VRAM ceiling.
    for knob, val in proposal.runtime_changes.items():
        validator = AUTONOMOUS_KNOB_VALIDATORS.get(knob)
        if validator is None:
            if category == "runtime_knob":
                category = "out_of_envelope_knob"
            reasons.append(f"knob '{knob}' is outside the autonomous runtime engine knob allowlist")
            continue
        if not validator(val):
            if category == "runtime_knob":
                category = "out_of_envelope_knob"
            reasons.append(f"knob '{knob}={val!r}' is outside valid schema/safety bounds")
            continue
        if knob in VRAM_BOUNDED_CEILING_KNOBS:
            inc_val = inc_rc.get(knob)
            if inc_val is not None and _is_finite_number(inc_val) and float(val) > float(inc_val):
                if category == "runtime_knob":
                    category = "safety_envelope_expansion"
                reasons.append(
                    f"increasing VRAM-sensitive knob '{knob}' above prior ceiling ({inc_val} -> {val}) "
                    f"requires explicit approval"
                )

    if not reasons:
        return True, None, copy.deepcopy(bounds)

    digest = proposal.approval_digest()
    approved_rec = (approved_map or {}).get(proposal.proposal_id)
    if approved_rec is not None and approved_rec.get("status") == "approved":
        rec_digest = approved_rec.get("approval_digest")
        if rec_digest is None or rec_digest == digest:
            effective = copy.deepcopy(bounds)
            if "max_temp_c" in proposal.safety_envelope_changes and _is_finite_number(
                proposal.safety_envelope_changes["max_temp_c"]
            ):
                effective.max_temp_c = float(proposal.safety_envelope_changes["max_temp_c"])
            if "min_free_vram_gib" in proposal.safety_envelope_changes and _is_finite_number(
                proposal.safety_envelope_changes["min_free_vram_gib"]
            ):
                effective.min_free_vram_gib = float(proposal.safety_envelope_changes["min_free_vram_gib"])
            if "estimated_vram_gib" in proposal.safety_envelope_changes and _is_finite_number(
                proposal.safety_envelope_changes["estimated_vram_gib"]
            ):
                effective.estimated_vram_gib = float(proposal.safety_envelope_changes["estimated_vram_gib"])
            return True, None, effective

    pending = PendingApproval(
        proposal_id=proposal.proposal_id,
        approval_digest=digest,
        category=category,
        title=proposal.title,
        changes=proposal.all_changes(),
        rationale=proposal.rationale or "; ".join(reasons),
        risk=proposal.risk or "medium: changes parameters outside default safety envelope",
        expected_impact=proposal.expected_impact or "requires customer review before measurement",
        current_bounds=current_bounds,
        requested_bounds=requested_bounds,
        reasons=reasons,
        status="pending",
    )
    return False, pending, copy.deepcopy(bounds)


# ---------------------------------------------------------------------------
# Snapshot Store & Byte-Identical Rollback
# ---------------------------------------------------------------------------


class SnapshotStore:
    """Manages byte-exact snapshots of active-profile.json and turbofit-ceiling.json."""

    def __init__(self, config_dir: pathlib.Path) -> None:
        self.config_dir = config_dir
        self.state_dir = config_dir / STATE_SUBDIR
        self.snap_dir = self.state_dir / "snapshots"
        self.index_path = self.snap_dir / "index.json"
        self.lkg_pointer_path = self.snap_dir / "last-known-good.json"
        self.rollback_log_path = self.state_dir / "rollback-history.json"
        self.active_path = config_dir / bi.ACTIVE_PROFILE_NAME
        self.ceiling_path = config_dir / bi.TURBOFIT_CEILING_NAME

    def _load_index(self) -> Dict[str, Any]:
        if not self.index_path.is_file():
            return {
                "snapshots": [],
                "pre_session_snapshot_id": None,
                "current_lkg_snapshot_id": None,
                "previous_lkg_snapshot_id": None,
            }
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("snapshots", [])
                return data
        except (OSError, ValueError):
            pass
        return {
            "snapshots": [],
            "pre_session_snapshot_id": None,
            "current_lkg_snapshot_id": None,
            "previous_lkg_snapshot_id": None,
        }

    def _save_index(self, idx: Dict[str, Any]) -> None:
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        bi._atomic_write_json(self.index_path, idx)
        pointer = {
            "pre_session_snapshot_id": idx.get("pre_session_snapshot_id"),
            "current_lkg_snapshot_id": idx.get("current_lkg_snapshot_id"),
            "previous_lkg_snapshot_id": idx.get("previous_lkg_snapshot_id"),
            "updated_at": _utc_now_iso(),
        }
        bi._atomic_write_json(self.lkg_pointer_path, pointer)

    def capture_snapshot(self, label: str, role: str = "pre_trial") -> Dict[str, Any]:
        """Capture exact raw bytes of active-profile.json (and turbofit-ceiling.json if present)."""
        if not self.active_path.is_file():
            raise FileNotFoundError(f"cannot snapshot missing active profile: {self.active_path}")

        self.snap_dir.mkdir(parents=True, exist_ok=True)
        active_bytes = self.active_path.read_bytes()
        active_raw_sha = _sha256_bytes(active_bytes)

        canonical_sha: Optional[str] = None
        profile_id: Optional[str] = None
        try:
            parsed = json.loads(active_bytes.decode("utf-8"))
            if isinstance(parsed, dict):
                profile_id = parsed.get("profile_id")
                canonical_sha = bt.canonical_profile_sha256(parsed)
        except Exception:
            pass

        idx = self._load_index()
        seq = len(idx["snapshots"]) + 1
        safe_label = "".join(c if c.isalnum() or c in "-_" else "-" for c in label)[:32]
        snap_id = f"snap-{seq:04d}-{safe_label}-{active_raw_sha[:8]}"

        active_copy = self.snap_dir / f"{snap_id}.active.json"
        _atomic_write_bytes(active_copy, active_bytes)

        ceiling_raw_sha: Optional[str] = None
        ceiling_copy_name: Optional[str] = None
        if self.ceiling_path.is_file():
            ceiling_bytes = self.ceiling_path.read_bytes()
            ceiling_raw_sha = _sha256_bytes(ceiling_bytes)
            ceiling_copy = self.snap_dir / f"{snap_id}.ceiling.json"
            _atomic_write_bytes(ceiling_copy, ceiling_bytes)
            ceiling_copy_name = ceiling_copy.name

        record = {
            "snapshot_id": snap_id,
            "label": label,
            "role": role,
            "profile_id": profile_id,
            "canonical_profile_sha256": canonical_sha,
            "active_raw_sha256": active_raw_sha,
            "active_bytes_len": len(active_bytes),
            "active_file": active_copy.name,
            "ceiling_raw_sha256": ceiling_raw_sha,
            "ceiling_file": ceiling_copy_name,
            "captured_at": _utc_now_iso(),
        }
        idx["snapshots"].append(record)

        prev_current = idx.get("current_lkg_snapshot_id")
        if role == "pre_session":
            idx["pre_session_snapshot_id"] = snap_id
            idx["current_lkg_snapshot_id"] = snap_id
        elif role == "post_promote":
            if prev_current and prev_current != snap_id:
                idx["previous_lkg_snapshot_id"] = prev_current
            idx["current_lkg_snapshot_id"] = snap_id
        elif role == "pre_trial":
            idx["current_lkg_snapshot_id"] = snap_id

        self._save_index(idx)
        return record

    def get_snapshot(self, snapshot_id: str) -> Optional[Dict[str, Any]]:
        idx = self._load_index()
        for snap in idx["snapshots"]:
            if snap.get("snapshot_id") == snapshot_id:
                return snap
        return None

    def pointer_summary(self) -> Dict[str, Optional[str]]:
        idx = self._load_index()
        return {
            "pre_session_snapshot_id": idx.get("pre_session_snapshot_id"),
            "current_lkg_snapshot_id": idx.get("current_lkg_snapshot_id"),
            "previous_lkg_snapshot_id": idx.get("previous_lkg_snapshot_id"),
        }

    def restore_snapshot(
        self,
        *,
        snapshot_id: Optional[str] = None,
        target: str = "prior",
        mode: str = "explicit",
        trigger: str = "user_rollback",
        proposal_id: Optional[str] = None,
        reason: str = "",
    ) -> RollbackEvent:
        """Atomically restore byte-identical active-profile.json (and ceiling if snapshotted)."""
        idx = self._load_index()
        chosen_id = snapshot_id

        if chosen_id is None:
            if mode == "automatic" or target == "last-known-good":
                chosen_id = idx.get("current_lkg_snapshot_id") or idx.get("pre_session_snapshot_id")
            elif target == "pre-session":
                chosen_id = idx.get("pre_session_snapshot_id") or idx.get("previous_lkg_snapshot_id")
            else:
                # target == "prior":
                # - If active-profile.json differs from current LKG (e.g., damaged/modified), restore current LKG.
                # - Otherwise restore the pre-session known-good profile (before the session's promotions),
                #   falling back to previous_lkg or current_lkg.
                cur_lkg_id = idx.get("current_lkg_snapshot_id")
                prev_lkg_id = idx.get("previous_lkg_snapshot_id")
                pre_sess_id = idx.get("pre_session_snapshot_id")
                cur_active_sha = _sha256_file_bytes(self.active_path)
                cur_lkg = self.get_snapshot(cur_lkg_id) if cur_lkg_id else None
                pre_sess = self.get_snapshot(pre_sess_id) if pre_sess_id else None
                if cur_lkg and cur_active_sha != cur_lkg.get("active_raw_sha256"):
                    chosen_id = cur_lkg_id
                elif pre_sess and cur_active_sha != pre_sess.get("active_raw_sha256"):
                    chosen_id = pre_sess_id
                else:
                    chosen_id = prev_lkg_id or pre_sess_id or cur_lkg_id

        if not chosen_id:
            raise FileNotFoundError("no saved known-good snapshot available to roll back to")

        snap = self.get_snapshot(chosen_id)
        if snap is None:
            raise FileNotFoundError(f"snapshot not found: {chosen_id}")

        snap_active_path = self.snap_dir / snap["active_file"]
        if not snap_active_path.is_file():
            raise FileNotFoundError(f"snapshot bytes missing: {snap_active_path}")

        expected_bytes = snap_active_path.read_bytes()
        expected_sha = str(snap["active_raw_sha256"]).lower()
        actual_snap_sha = _sha256_bytes(expected_bytes)
        if actual_snap_sha != expected_sha:
            raise RuntimeError(
                f"snapshot integrity failure for {chosen_id}: expected={expected_sha} got={actual_snap_sha}"
            )

        _atomic_write_bytes(self.active_path, expected_bytes)
        restored_sha = _sha256_file_bytes(self.active_path) or ""
        byte_identical = restored_sha == expected_sha
        if not byte_identical:
            raise RuntimeError(
                f"post-rollback byte verification failed: expected={expected_sha} got={restored_sha}"
            )

        ceiling_restored = False
        if snap.get("ceiling_file"):
            snap_ceiling_path = self.snap_dir / snap["ceiling_file"]
            if snap_ceiling_path.is_file():
                ceil_bytes = snap_ceiling_path.read_bytes()
                if snap.get("ceiling_raw_sha256") and _sha256_bytes(ceil_bytes) == snap["ceiling_raw_sha256"]:
                    _atomic_write_bytes(self.ceiling_path, ceil_bytes)
                    ceiling_restored = True

        # Update pointer so current LKG reflects restored state
        idx["current_lkg_snapshot_id"] = chosen_id
        self._save_index(idx)

        event = RollbackEvent(
            event_id=f"rb-{time.time_ns() % 1_000_000_000:09d}",
            mode=mode,
            trigger=trigger,
            proposal_id=proposal_id,
            snapshot_id=chosen_id,
            restored_active_sha256=restored_sha,
            expected_active_sha256=expected_sha,
            byte_identical=byte_identical,
            ceiling_restored=ceiling_restored,
            reason=reason or f"restored byte-identical snapshot {chosen_id}",
        )
        self._append_rollback_event(event)
        return event

    def _append_rollback_event(self, event: RollbackEvent) -> None:
        history: List[Dict[str, Any]] = []
        if self.rollback_log_path.is_file():
            try:
                loaded = json.loads(self.rollback_log_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    history = loaded
            except (OSError, ValueError):
                pass
        history.append(asdict(event))
        _atomic_write_json_any(self.rollback_log_path, history)


def _atomic_write_json_any(path: pathlib.Path, payload: Any) -> None:
    data = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(path, data)


# ---------------------------------------------------------------------------
# Approval Store (Persisted PendingApproval + Known Hardware Approvals)
# ---------------------------------------------------------------------------


class ApprovalStore:
    """Persists PendingApproval proposals and explicit customer approval decisions."""

    def __init__(self, config_dir: pathlib.Path) -> None:
        self.state_dir = config_dir / STATE_SUBDIR
        self.approvals_path = self.state_dir / "pending-approvals.json"
        self.known_hw_path = self.state_dir / "known-hardware.json"

    def load_all(self) -> Dict[str, Dict[str, Any]]:
        if not self.approvals_path.is_file():
            return {}
        try:
            raw = json.loads(self.approvals_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except (OSError, ValueError):
            pass
        return {}

    def save_all(self, data: Dict[str, Dict[str, Any]]) -> None:
        _atomic_write_json_any(self.approvals_path, data)

    def record_pending(self, pending: PendingApproval) -> Dict[str, Any]:
        all_recs = self.load_all()
        existing = all_recs.get(pending.proposal_id)
        rec = asdict(pending)
        if existing and existing.get("status") == "approved":
            if existing.get("approval_digest") == pending.approval_digest:
                rec["status"] = "approved"
                rec["approved_at"] = existing.get("approved_at")
                rec["approved_by"] = existing.get("approved_by")
            else:
                # Never allow a conflicting/tampered payload to overwrite an existing approved record.
                return rec
        all_recs[pending.proposal_id] = rec
        self.save_all(all_recs)
        return rec

    def approve(self, proposal_id: str, approved_by: str = "customer") -> Dict[str, Any]:
        all_recs = self.load_all()
        if proposal_id not in all_recs:
            raise KeyError(f"pending approval not found: {proposal_id}")
        rec = all_recs[proposal_id]
        rec["status"] = "approved"
        rec["approved_at"] = _utc_now_iso()
        rec["approved_by"] = approved_by
        all_recs[proposal_id] = rec
        self.save_all(all_recs)
        if rec.get("category") == "unknown_hardware_first_run":
            hw_key = (rec.get("changes") or {}).get("hardware_class_key")
            if hw_key:
                self.record_approved_hardware(hw_key, proposal_id, approved_by)
        return rec

    def reject(self, proposal_id: str) -> Dict[str, Any]:
        all_recs = self.load_all()
        if proposal_id not in all_recs:
            raise KeyError(f"pending approval not found: {proposal_id}")
        rec = all_recs[proposal_id]
        rec["status"] = "rejected"
        all_recs[proposal_id] = rec
        self.save_all(all_recs)
        return rec

    def mark_applied(self, proposal_id: str) -> None:
        all_recs = self.load_all()
        if proposal_id in all_recs:
            all_recs[proposal_id]["status"] = "applied"
            all_recs[proposal_id]["applied_at"] = _utc_now_iso()
            self.save_all(all_recs)

    def is_hardware_approved(self, hw_key: str) -> bool:
        if not self.known_hw_path.is_file():
            return False
        try:
            data = json.loads(self.known_hw_path.read_text(encoding="utf-8"))
            return isinstance(data, dict) and hw_key in data
        except (OSError, ValueError):
            return False

    def record_approved_hardware(self, hw_key: str, proposal_id: str, approved_by: str = "customer") -> None:
        data: Dict[str, Any] = {}
        if self.known_hw_path.is_file():
            try:
                loaded = json.loads(self.known_hw_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except (OSError, ValueError):
                pass
        data[hw_key] = {
            "proposal_id": proposal_id,
            "approved_by": approved_by,
            "approved_at": _utc_now_iso(),
        }
        _atomic_write_json_any(self.known_hw_path, data)


# ---------------------------------------------------------------------------
# AI-Assisted / Heuristic Candidate Proposer
# ---------------------------------------------------------------------------


class HeuristicAgentProposer:
    """Bottleneck-aware, Glimmer-style iterative agent proposer (zero external APIs).

    Inspects the hardware fingerprint, incumbent runtime_config, measured baseline
    bottlenecks, and trial history to emit structured CandidateProposals one step at a time.
    """

    def __init__(
        self,
        extra_proposals: Optional[Sequence[CandidateProposal]] = None,
    ) -> None:
        self._extra_proposals: List[CandidateProposal] = list(extra_proposals or [])
        self._emitted_extra: Set[str] = set()
        self._tried_fingerprints: Set[str] = set()
        self._step_counter = 0

    def _fingerprint(self, changes: Dict[str, Any]) -> str:
        return _sha256_bytes(_canonical_json_bytes(changes))[:12]

    def _make_id(self, prefix: str, changes: Dict[str, Any]) -> str:
        self._step_counter += 1
        return f"prop-{self._step_counter:02d}-{prefix}-{self._fingerprint(changes)[:6]}"

    def next_proposal(
        self,
        hw: Dict[str, Any],
        incumbent: Dict[str, Any],
        baseline_metrics: Dict[str, Any],
        current_metrics: Dict[str, Any],
        history: Sequence[TrialRecord],
    ) -> Optional[CandidateProposal]:
        # First, emit any explicitly queued proposals (e.g., approved out-of-envelope or custom proposals)
        for prop in self._extra_proposals:
            if prop.proposal_id not in self._emitted_extra:
                self._emitted_extra.add(prop.proposal_id)
                return prop

        rc = incumbent.get("runtime_config") or {}
        bw = float(hw.get("bandwidth_gbps") or 0.0)
        arch = str(hw.get("arch_tag") or "").lower()
        prefill_tps = float(current_metrics.get("cold_6k_prefill_tok_s") or 0.0)
        decode_tps = float(current_metrics.get("c1_decode_tok_s") or 0.0)

        # Seed baseline knob values once so we never waste a trial reverting to the starting value
        if not self._tried_fingerprints:
            for k, v in rc.items():
                if k in AUTONOMOUS_KNOB_VALIDATORS and v is not None:
                    self._tried_fingerprints.add(self._fingerprint({"runtime_config": {k: v}}))

        # Build prioritized candidate queue driven by measured bottlenecks & hardware class
        candidates: List[Tuple[str, Dict[str, Any], str, str]] = []

        # 1. CUDA graphs if disabled on NVIDIA GPU (high impact on decode & TTFT)
        if hw.get("vendor") == "nvidia" and rc.get("cuda_graphs") is False:
            candidates.append((
                "cuda_graphs",
                {"cuda_graphs": True},
                f"CUDA graphs are disabled while decode is {decode_tps:.1f} tok/s; enabling eliminates launch overhead.",
                "Lower TTFT and higher C1 decode throughput",
            ))

        # 2. QSA split-K tuning (ordered by GPU bandwidth affinity)
        cur_qsa = rc.get("qsa_split_k")
        qsa_order = [32, 16, 8] if bw >= 700 else [16, 32, 8]
        for val in qsa_order:
            if val != cur_qsa:
                candidates.append((
                    f"qsa_split_k_{val}",
                    {"qsa_split_k": val},
                    f"Tune qsa_split_k ({cur_qsa} -> {val}) to better saturate SM occupancy at {bw:.0f} GB/s.",
                    "Improved attention decode efficiency",
                ))

        # 3. MoE M-tile sizing (key lever in Glimmer/Qwen4 MoE hill climb)
        cur_moe = rc.get("moe_m_tile")
        moe_order = [128, 64, 32] if bw >= 700 else [64, 128, 32]
        for val in moe_order:
            if val != cur_moe:
                candidates.append((
                    f"moe_m_tile_{val}",
                    {"moe_m_tile": val},
                    f"Tune moe_m_tile ({cur_moe} -> {val}) for higher tensor-core utilization on MoE GEMMs.",
                    "Higher decode and prefill throughput",
                ))

        # 4. Prefill chunk rows (prioritized when prefill is a bottleneck)
        cur_chunk = rc.get("prefill_chunk_rows")
        chunk_order = [2048, 1024, 512] if prefill_tps < 10000 else [1024, 2048, 512]
        for val in chunk_order:
            if val != cur_chunk:
                candidates.append((
                    f"prefill_chunk_{val}",
                    {"prefill_chunk_rows": val},
                    f"Adjust prefill_chunk_rows ({cur_chunk} -> {val}) to optimize cold prefill throughput ({prefill_tps:.0f} tok/s).",
                    "Faster cold prefill without exceeding VRAM headroom",
                ))

        # 5. DFlash2 speculative decoding knobs when enabled
        if rc.get("dflash2_enabled"):
            cur_vb = rc.get("dflash2_verify_block")
            for val in (8, 6, 12, 4):
                if val != cur_vb:
                    candidates.append((
                        f"dflash2_vblock_{val}",
                        {"dflash2_verify_block": val},
                        f"Adjust dflash2_verify_block ({cur_vb} -> {val}) to maximize accepted draft tokens per verify step.",
                        "Higher effective decode tok/s",
                    ))
            cur_dconf = float(rc.get("dflash2_draft_conf") or 0.55)
            for delta in (-0.05, 0.05):
                nxt = round(cur_dconf + delta, 3)
                if 0.40 <= nxt <= 0.75:
                    candidates.append((
                        f"dflash2_dconf_{int(nxt * 100)}",
                        {"dflash2_draft_conf": nxt},
                        f"Refine dflash2_draft_conf ({cur_dconf:.2f} -> {nxt:.2f}) around incumbent acceptance curve.",
                        "Higher speculative acceptance rate",
                    ))
            cur_bconf = float(rc.get("dflash2_batch_conf") or 0.70)
            for delta in (-0.05, 0.05):
                nxt = round(cur_bconf + delta, 3)
                if 0.55 <= nxt <= 0.85:
                    candidates.append((
                        f"dflash2_bconf_{int(nxt * 100)}",
                        {"dflash2_batch_conf": nxt},
                        f"Refine dflash2_batch_conf ({cur_bconf:.2f} -> {nxt:.2f}) for draft batch verification.",
                        "Higher speculative decode throughput",
                    ))

        # 6. Blackwell Ultra V2 knobs when present on sm_120
        if arch == "sm_120":
            for knob, vals in bt.ULTRA_V2_DISCRETE_SEARCH_SPACE.items():
                if knob in rc:
                    cur = rc.get(knob)
                    for val in vals:
                        if val != cur:
                            candidates.append((
                                f"{knob}_{val}",
                                {knob: val},
                                f"Test Blackwell Ultra V2 knob {knob} ({cur} -> {val}) within safety envelope.",
                                "Blackwell kernel specialization speedup",
                            ))

        # Skip anything already tried in this session
        for prefix, rt_changes, rationale, impact in candidates:
            fp = self._fingerprint({"runtime_config": rt_changes})
            if fp in self._tried_fingerprints:
                continue
            self._tried_fingerprints.add(fp)
            k_name = next(iter(rt_changes.keys()))
            k_val = rt_changes[k_name]
            old_val = rc.get(k_name)
            return CandidateProposal(
                proposal_id=self._make_id(prefix, {"runtime_config": rt_changes}),
                title=f"Tune {k_name}: {old_val} -> {k_val}",
                category="runtime_knob",
                runtime_changes=rt_changes,
                rationale=rationale,
                risk="low: single bounded runtime engine knob inside safety envelope",
                expected_impact=impact,
                source="agent_heuristic",
            )

        return None


class LocalLlmAgentProposer:
    """Optional loopback-only local LLM proposer with fail-closed fallback to HeuristicAgentProposer.

    Privacy-first: refuses any non-loopback URL so nothing ever leaves the customer machine.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        fallback: Optional[HeuristicAgentProposer] = None,
        timeout_sec: int = 30,
    ) -> None:
        parsed = urllib.parse.urlparse(base_url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in ("http", "https") or host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(
                f"privacy guard: local LLM proposer requires loopback URL (127.0.0.1/localhost/::1), got {base_url!r}"
            )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec
        self.fallback = fallback or HeuristicAgentProposer()
        self._step = 0

    def next_proposal(
        self,
        hw: Dict[str, Any],
        incumbent: Dict[str, Any],
        baseline_metrics: Dict[str, Any],
        current_metrics: Dict[str, Any],
        history: Sequence[TrialRecord],
    ) -> Optional[CandidateProposal]:
        # Zero-PII context only: hardware specs, runtime_config knobs, aggregate metrics, trial summary.
        prompt_obj = {
            "hardware": {
                "vendor": hw.get("vendor"),
                "arch_tag": hw.get("arch_tag"),
                "gpu_model": hw.get("gpu_model"),
                "vram_gib": hw.get("vram_gib"),
                "bandwidth_gbps": hw.get("bandwidth_gbps"),
            },
            "runtime_config": {
                k: v for k, v in (incumbent.get("runtime_config") or {}).items() if k != "extra_env"
            },
            "current_metrics": current_metrics,
            "recent_trials": [
                {
                    "proposal_id": t.proposal_id,
                    "changes": t.changes,
                    "decision": t.decision,
                    "reason": t.reason,
                    "gain_pct": t.gain_pct,
                }
                for t in history[-6:]
            ],
            "allowed_knobs": sorted(AUTONOMOUS_KNOB_VALIDATORS.keys()),
        }
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 256,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are the Barbatos local hardware tuning agent. Reply ONLY with a JSON object "
                        '{"title": str, "runtime_changes": {knob: value}, "rationale": str, "expected_impact": str} '
                        'or {"done": true} if no further single-knob improvement is likely.'
                    ),
                },
                {"role": "user", "content": json.dumps(prompt_obj, sort_keys=True)},
            ],
        }
        try:
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = (data["choices"][0]["message"].get("content") or "").strip()
            parsed = json.loads(content)
            if isinstance(parsed, dict) and parsed.get("done"):
                return None
            if isinstance(parsed, dict) and isinstance(parsed.get("runtime_changes"), dict) and parsed["runtime_changes"]:
                self._step += 1
                rt_changes = parsed["runtime_changes"]
                fp = _sha256_bytes(_canonical_json_bytes(rt_changes))[:6]
                return CandidateProposal(
                    proposal_id=f"llm-{self._step:02d}-{fp}",
                    title=str(parsed.get("title") or f"LLM proposal {self._step}"),
                    category="runtime_knob",
                    runtime_changes=rt_changes,
                    rationale=str(parsed.get("rationale") or "Proposed by local Barbatos tuning agent"),
                    risk="low: single-step local agent proposal",
                    expected_impact=str(parsed.get("expected_impact") or "Improved composite throughput"),
                    source="agent_llm",
                )
        except Exception:
            pass
        return self.fallback.next_proposal(hw, incumbent, baseline_metrics, current_metrics, history)


# ---------------------------------------------------------------------------
# Candidate Mutation & Evaluators
# ---------------------------------------------------------------------------


def apply_proposal_to_profile(profile: Dict[str, Any], proposal: CandidateProposal) -> Dict[str, Any]:
    """Return a deep-copied, canonically re-signed candidate profile with proposal applied."""
    cand = copy.deepcopy(profile)
    if proposal.runtime_changes:
        rc = cand.setdefault("runtime_config", {})
        for k, v in proposal.runtime_changes.items():
            rc[k] = copy.deepcopy(v)
    if proposal.model_target_changes:
        mt = cand.setdefault("model_target", {})
        for k, v in proposal.model_target_changes.items():
            mt[k] = copy.deepcopy(v)
    if proposal.safety_envelope_changes:
        se = cand.setdefault("safety_envelope", {})
        for k, v in proposal.safety_envelope_changes.items():
            se[k] = copy.deepcopy(v)
    cand.setdefault("provenance", {})["profile_sha256"] = bt.canonical_profile_sha256(cand)
    return cand


def make_live_evaluator(
    *,
    barbatos_bin: str,
    model_path: str,
    bind: str,
    preset: str,
    fallback_model_id: str,
    extra_args: Sequence[str],
    ready_timeout: int = 180,
    vendor: str = "nvidia",
) -> Callable[[Dict[str, Any], SafetyEnvelopeBounds], MeasurementResult]:
    """Wrap barbatos_tune.make_staging_evaluator into a structured MeasurementResult evaluator."""
    staging_fn = bt.make_staging_evaluator(
        barbatos_bin=barbatos_bin,
        model_path=model_path,
        bind=bind,
        preset=preset,
        fallback_model_id=fallback_model_id,
        extra_args=list(extra_args),
        ready_timeout=ready_timeout,
        vendor=vendor,
    )

    def _eval(candidate: Dict[str, Any], bounds: SafetyEnvelopeBounds) -> MeasurementResult:
        try:
            ok, reason, metrics = staging_fn(candidate)
        except Exception as exc:
            return MeasurementResult(
                ok=False,
                reason=f"staging evaluator exception: {exc}",
                parity_canary_passed=False,
                failure_category="crash_or_timeout",
            )
        temp_c = metrics.get("gpu_temp_c") if isinstance(metrics, dict) else None
        free_gib = metrics.get("free_vram_gib") if isinstance(metrics, dict) else None
        if not ok:
            low = reason.lower()
            if "temp" in low:
                cat = "thermal_violation"
            elif "vram" in low or "oom" in low:
                cat = "vram_violation"
            elif "parity" in low or "canary" in low:
                cat = "parity_canary_failed"
            else:
                cat = "crash_or_timeout"
            return MeasurementResult(
                ok=False,
                reason=reason,
                parity_canary_passed=False if cat == "parity_canary_failed" else False,
                metrics=metrics or {},
                gpu_temp_c=float(temp_c) if _is_finite_number(temp_c) else None,
                free_vram_gib=float(free_gib) if _is_finite_number(free_gib) else None,
                failure_category=cat,
            )
        return MeasurementResult(
            ok=True,
            reason="ok",
            parity_canary_passed=True,
            metrics=metrics,
            gpu_temp_c=float(temp_c) if _is_finite_number(temp_c) else None,
            free_vram_gib=float(free_gib) if _is_finite_number(free_gib) else None,
            failure_category=None,
        )

    return _eval


def make_simulated_evaluator(
    preset: str = "interactive",
    *,
    base_temp_c: float = 64.0,
    base_free_vram_gib: float = 12.0,
) -> Callable[[Dict[str, Any], SafetyEnvelopeBounds], MeasurementResult]:
    """Deterministic simulated machine evaluator reusing barbatos_tune.make_dry_run_evaluator."""
    dry_fn = bt.make_dry_run_evaluator(preset)

    def _eval(candidate: Dict[str, Any], bounds: SafetyEnvelopeBounds) -> MeasurementResult:
        ok, reason, metrics = dry_fn(candidate)
        rc = candidate.get("runtime_config") or {}
        chunk = int(rc.get("prefill_chunk_rows") or 1024)
        moe = int(rc.get("moe_m_tile") or 64)
        # Small realistic deterministic thermal & VRAM response
        temp_c = round(base_temp_c + (2.0 if moe >= 128 else 0.0) + (1.5 if chunk >= 2048 else 0.0), 1)
        free_vram = round(base_free_vram_gib - (0.4 if chunk >= 2048 else 0.0), 2)
        metrics = dict(metrics)
        metrics["gpu_temp_c"] = temp_c
        metrics["free_vram_gib"] = free_vram
        metrics["parity_canary_passed"] = True
        return MeasurementResult(
            ok=ok,
            reason=reason,
            parity_canary_passed=True,
            metrics=metrics,
            gpu_temp_c=temp_c,
            free_vram_gib=free_vram,
            failure_category=None,
        )

    return _eval


def enforce_measurement_safety_gates(
    result: MeasurementResult,
    bounds: SafetyEnvelopeBounds,
) -> Tuple[bool, Optional[str], str]:
    """Hard post-measurement safety verification (cannot be bypassed by evaluator).

    Returns (safe, failure_category, reason).
    """
    if not result.ok:
        return False, result.failure_category or "crash_or_timeout", result.reason

    if result.gpu_temp_c is not None and result.gpu_temp_c > bounds.max_temp_c:
        return (
            False,
            "thermal_violation",
            f"GPU temperature {result.gpu_temp_c:.1f}C exceeded safety envelope max_temp_c={bounds.max_temp_c:.1f}C",
        )

    if result.free_vram_gib is not None and result.free_vram_gib < bounds.min_free_vram_gib:
        return (
            False,
            "vram_violation",
            f"free VRAM {result.free_vram_gib:.2f} GiB fell below min_free_vram_gib={bounds.min_free_vram_gib:.2f} GiB",
        )

    if bounds.require_parity_canary and result.parity_canary_passed is not True:
        return (
            False,
            "parity_canary_failed",
            "parity canary did not pass (fail-closed)",
        )

    score = result.metrics.get("composite_score")
    if not _is_finite_number(score) or float(score) <= 0.0:
        return (
            False,
            "crash_or_timeout",
            f"invalid composite_score in measurement: {score!r}",
        )

    return True, None, "ok"


# ---------------------------------------------------------------------------
# Core AI-Assisted Hill Climb Loop
# ---------------------------------------------------------------------------


def _metric_snapshot(metrics: Dict[str, Any], bounds: SafetyEnvelopeBounds, profile_sha256: str) -> Dict[str, Any]:
    temp_c = metrics.get("gpu_temp_c")
    free_vram = metrics.get("free_vram_gib")
    temp_headroom = round(bounds.max_temp_c - float(temp_c), 1) if _is_finite_number(temp_c) else None
    vram_headroom = round(float(free_vram) - bounds.min_free_vram_gib, 2) if _is_finite_number(free_vram) else None
    return {
        "profile_sha256": profile_sha256,
        "workload_preset": metrics.get("workload_preset"),
        "c1_decode_tok_s": metrics.get("c1_decode_tok_s"),
        "barbatos_decode_tps": metrics.get("barbatos_decode_tps"),
        "cold_6k_prefill_tok_s": metrics.get("cold_6k_prefill_tok_s"),
        "warm_prefix_reuse_tok_s": metrics.get("warm_prefix_reuse_tok_s"),
        "short_ttft_ms": metrics.get("short_ttft_ms"),
        "composite_score": metrics.get("composite_score"),
        "gpu_temp_c": temp_c,
        "max_temp_c": bounds.max_temp_c,
        "thermal_headroom_c": temp_headroom,
        "free_vram_gib": free_vram,
        "min_free_vram_gib": bounds.min_free_vram_gib,
        "vram_headroom_gib": vram_headroom,
        "parity_canary_passed": metrics.get("parity_canary_passed", True),
    }


def _pct_delta(before: Any, after: Any) -> Optional[float]:
    if not (_is_finite_number(before) and _is_finite_number(after)):
        return None
    b = float(before)
    a = float(after)
    if b == 0.0:
        return None
    return round(((a - b) / b) * 100.0, 2)


def run_hill_climb_session(
    *,
    config_dir: pathlib.Path,
    registry_path: pathlib.Path = bi.DEFAULT_REGISTRY,
    profile_id: Optional[str] = None,
    model: Optional[str] = None,
    preset: str = "interactive",
    max_trials: int = DEFAULT_MAX_TRIALS,
    max_seconds: int = DEFAULT_MAX_SECONDS,
    min_gain_pct: float = DEFAULT_MIN_GAIN_PCT,
    max_temp_cap_c: float = DEFAULT_MAX_TEMP_C,
    scratch_bind: str = DEFAULT_SCRATCH_BIND,
    assume_idle: bool = False,
    dry_run: bool = False,
    telemetry_opt_in: bool = False,
    approved_proposal_ids: Optional[Sequence[str]] = None,
    proposer: Optional[Any] = None,
    evaluator_fn: Optional[Callable[[Dict[str, Any], SafetyEnvelopeBounds], MeasurementResult]] = None,
    hw_probe_fn: Optional[Callable[[], Dict[str, Any]]] = None,
    idle_sample_fn: Optional[Callable[[], Tuple[Optional[float], Optional[float], bool]]] = None,
    post_promote_verify_fn: Optional[Callable[[Dict[str, Any], pathlib.Path], Tuple[bool, str]]] = None,
    barbatos_bin: str = "barbatos",
    model_path: Optional[str] = None,
    extra_args: Optional[Sequence[str]] = None,
    ready_timeout: int = 180,
) -> Tuple[int, Dict[str, Any]]:
    """Run one bounded AI-assisted hill climb session and return (exit_code, report_dict)."""
    started_monotonic = time.monotonic()
    started_at = _utc_now_iso()
    session_id = f"hc-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}"

    if not bi._valid_scratch_bind(scratch_bind):
        raise ValueError(f"scratch_bind must be 127.0.0.1:<port>, got {scratch_bind!r}")
    if max_trials < 1 or max_trials > DEFAULT_MAX_TRIALS:
        raise ValueError(f"max_trials must be in [1, {DEFAULT_MAX_TRIALS}], got {max_trials}")
    if max_seconds < 1 or max_seconds > DEFAULT_MAX_SECONDS:
        raise ValueError(f"max_seconds must be in [1, {DEFAULT_MAX_SECONDS}], got {max_seconds}")

    config_dir.mkdir(parents=True, exist_ok=True)
    state_dir = config_dir / STATE_SUBDIR
    state_dir.mkdir(parents=True, exist_ok=True)
    active_path = config_dir / bi.ACTIVE_PROFILE_NAME
    ceiling_path = config_dir / bi.TURBOFIT_CEILING_NAME

    snapshots = SnapshotStore(config_dir)
    approvals = ApprovalStore(config_dir)

    # Apply any inline --approve <id> passed on CLI for this session
    for pid in approved_proposal_ids or []:
        if pid in approvals.load_all():
            approvals.approve(pid, approved_by="customer_cli")

    # 1. Probe hardware & load registry
    hw = (hw_probe_fn or bt.probe_hardware)()
    reg_data = json.loads(registry_path.read_text(encoding="utf-8"))
    reg_profiles = reg_data.get("profiles") or []

    # Load active profile if present, else select starting prior and seed active-profile.json
    if active_path.is_file():
        incumbent = json.loads(active_path.read_text(encoding="utf-8"))
        matched_prior = incumbent
    else:
        matched_prior = bt.select_starting_prior(hw, registry_path, model=model, profile_id=profile_id)
        incumbent = copy.deepcopy(matched_prior)
        incumbent.setdefault("provenance", {})["profile_sha256"] = bt.canonical_profile_sha256(incumbent)
        incumbent["provenance"].setdefault("source", "ai-hill-climb:bootstrap")
        bi._atomic_write_json(active_path, incumbent)
        bi._atomic_write_json(ceiling_path, bi._build_mod19_ceiling(hw, incumbent))

    # Classify hardware familiarity against the registry
    hw_match_class, hw_match_note = classify_hardware_match(hw, matched_prior, reg_profiles)
    hw_key = hardware_class_key(hw)

    bounds = SafetyEnvelopeBounds.from_profile(
        incumbent,
        max_temp_cap_c=max_temp_cap_c,
        min_gain_pct=min_gain_pct,
    )

    # Helper to finalize & persist reports
    def _finish(
        rc: int,
        status: str,
        *,
        idle_gate: Dict[str, Any],
        baseline_snap: Optional[Dict[str, Any]] = None,
        final_snap: Optional[Dict[str, Any]] = None,
        trials: Optional[List[TrialRecord]] = None,
        trials_executed_count: Optional[int] = None,
        rollbacks: Optional[List[RollbackEvent]] = None,
        pending_list: Optional[List[PendingApproval]] = None,
        final_profile: Optional[Dict[str, Any]] = None,
        notes: Optional[List[str]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        trials = trials or []
        rollbacks = rollbacks or []
        pending_list = pending_list or []
        accepted = [asdict(t) for t in trials if t.decision == "accepted"]
        rejected = [asdict(t) for t in trials if t.decision in ("rejected", "rolled_back")]
        executed_count = (
            trials_executed_count
            if trials_executed_count is not None
            else sum(1 for t in trials if t.decision != "pending_approval")
        )

        delta: Dict[str, Any] = {}
        if baseline_snap and final_snap:
            delta = {
                "c1_decode_tok_s_pct": _pct_delta(baseline_snap.get("c1_decode_tok_s"), final_snap.get("c1_decode_tok_s")),
                "cold_6k_prefill_tok_s_pct": _pct_delta(
                    baseline_snap.get("cold_6k_prefill_tok_s"), final_snap.get("cold_6k_prefill_tok_s")
                ),
                "warm_prefix_reuse_tok_s_pct": _pct_delta(
                    baseline_snap.get("warm_prefix_reuse_tok_s"), final_snap.get("warm_prefix_reuse_tok_s")
                ),
                "short_ttft_ms_pct": _pct_delta(baseline_snap.get("short_ttft_ms"), final_snap.get("short_ttft_ms")),
                "composite_score_pct": _pct_delta(baseline_snap.get("composite_score"), final_snap.get("composite_score")),
            }

        # Opt-in zero-PII telemetry receipt
        telemetry_info: Dict[str, Any] = {
            "opt_in": bool(telemetry_opt_in),
            "emitted": False,
            "receipt_path": None,
            "validation_errors": [],
        }
        if telemetry_opt_in and final_snap and final_profile and final_snap.get("parity_canary_passed") is True:
            raw_for_receipt = {
                "detected_hardware": hw,
                "winning_profile_id": final_profile.get("profile_id"),
                "winning_profile_sha256": bt.canonical_profile_sha256(final_profile),
                "parity_canary_passed": True,
                "workload_preset": preset,
                "winning_runtime_config": final_profile.get("runtime_config"),
                "winning_scorecard": {
                    "workload_preset": preset,
                    "short_ttft_ms": final_snap.get("short_ttft_ms"),
                    "cold_6k_prefill_tok_s": final_snap.get("cold_6k_prefill_tok_s"),
                    "warm_prefix_reuse_tok_s": final_snap.get("warm_prefix_reuse_tok_s"),
                    "c1_decode_tok_s": final_snap.get("c1_decode_tok_s"),
                    "barbatos_decode_tps": final_snap.get("barbatos_decode_tps"),
                    "parity_canary_passed": True,
                    "composite_score": final_snap.get("composite_score"),
                },
                "recorded_at": _utc_now_iso(),
            }
            sanitized = br.sanitize_receipt(raw_for_receipt, profile=final_profile)
            errs = br.validate_receipt(sanitized)
            telemetry_info["validation_errors"] = errs
            if not errs:
                tel_path = state_dir / "telemetry-receipt.json"
                bi._atomic_write_json(tel_path, sanitized)
                telemetry_info["emitted"] = True
                telemetry_info["receipt_path"] = str(tel_path)

        report: Dict[str, Any] = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "session_id": session_id,
            "started_at": started_at,
            "finished_at": _utc_now_iso(),
            "duration_sec": round(time.monotonic() - started_monotonic, 2),
            "status": status,
            "dry_run": bool(dry_run),
            "hardware": {
                "vendor": hw.get("vendor"),
                "backend": hw.get("backend"),
                "arch_tag": hw.get("arch_tag"),
                "gpu_model": hw.get("gpu_model"),
                "gpu_count": hw.get("gpu_count"),
                "mem_class": hw.get("mem_class"),
                "vram_gib": hw.get("vram_gib"),
                "bandwidth_gbps": hw.get("bandwidth_gbps"),
                "match_class": hw_match_class,
                "match_note": hw_match_note,
                "profile_id": incumbent.get("profile_id"),
            },
            "autonomy_policy": {
                "max_temp_c": bounds.max_temp_c,
                "min_free_vram_gib": bounds.min_free_vram_gib,
                "min_gain_pct": bounds.min_gain_pct,
                "max_trials": max_trials,
                "max_seconds": max_seconds,
                "idle_required": not assume_idle,
                "ac_power_required": not assume_idle,
                "scratch_bind": scratch_bind,
                "telemetry_opt_in": bool(telemetry_opt_in),
            },
            "idle_gate": idle_gate,
            "baseline": baseline_snap,
            "final": final_snap,
            "delta": delta,
            "trials_run": executed_count,
            "accepted_changes": accepted,
            "rejected_proposals": rejected,
            "rollbacks": [asdict(r) for r in rollbacks],
            "pending_approvals": [asdict(p) for p in pending_list],
            "trials": [asdict(t) for t in trials],
            "snapshots": snapshots.pointer_summary(),
            "telemetry": telemetry_info,
            "notes": notes or [],
        }

        _atomic_write_json_any(state_dir / "last-report.json", report)
        md_text = render_customer_report_markdown(report)
        _atomic_write_text(state_dir / "last-report.md", md_text)
        return rc, report

    # 2. Idle & AC Power Gate (autonomous runs require idle GPU + AC power)
    if assume_idle:
        idle_gate = {
            "idle_ready": True,
            "assumed": True,
            "gpu_util_pct": None,
            "gpu_temp_c": None,
            "on_ac_power": True,
            "reasons": [],
        }
    else:
        sampler = idle_sample_fn or bi.sample_gpu_idle
        util_pct, temp_c, on_ac = sampler()
        reasons: List[str] = []
        if util_pct is None or temp_c is None:
            reasons.append("gpu_telemetry_unavailable")
        else:
            if util_pct >= bi.IDLE_UTIL_MAX_PCT:
                reasons.append(f"gpu_busy: {util_pct:.1f}% >= {bi.IDLE_UTIL_MAX_PCT:.0f}%")
            if temp_c >= bi.IDLE_TEMP_MAX_C:
                reasons.append(f"gpu_hot: {temp_c:.1f}C >= {bi.IDLE_TEMP_MAX_C:.0f}C")
        if not on_ac:
            reasons.append("on_battery: autonomous hill climb requires AC power")
        idle_ok = bi.is_idle_sample(util_pct, temp_c, on_ac)
        idle_gate = {
            "idle_ready": idle_ok,
            "assumed": False,
            "gpu_util_pct": util_pct,
            "gpu_temp_c": temp_c,
            "on_ac_power": on_ac,
            "reasons": reasons,
        }
        if not idle_ok:
            return _finish(
                EXIT_NOT_IDLE,
                "skipped_not_idle",
                idle_gate=idle_gate,
                notes=["Autonomous hill climb deferred until GPU is idle (<15% util, <60C) and host is on AC power."],
            )

    # 3. Unknown Hardware Class First-Run Approval Gate
    if hw_match_class == "unknown_hardware_class" and not approvals.is_hardware_approved(hw_key):
        hw_proposal_id = f"approve-hw-{_sha256_bytes(hw_key.encode('utf-8'))[:10]}"
        hw_changes = {
            "hardware_class_key": hw_key,
            "detected_hardware": {
                "vendor": hw.get("vendor"),
                "arch_tag": hw.get("arch_tag"),
                "gpu_model": hw.get("gpu_model"),
                "vram_gib": hw.get("vram_gib"),
                "mem_class": hw.get("mem_class"),
            },
            "fallback_prior": incumbent.get("profile_id"),
        }
        hw_digest = _sha256_bytes(
            _canonical_json_bytes({"proposal_id": hw_proposal_id, "category": "unknown_hardware_first_run", "changes": hw_changes})
        )[:16]
        all_approvals = approvals.load_all()
        approved_rec = all_approvals.get(hw_proposal_id)
        is_approved_now = (
            (hw_proposal_id in (approved_proposal_ids or []))
            or (approved_rec is not None and approved_rec.get("status") == "approved" and approved_rec.get("approval_digest") == hw_digest)
        )
        if is_approved_now:
            approvals.record_approved_hardware(hw_key, hw_proposal_id, approved_by="customer")
            if hw_proposal_id in all_approvals:
                approvals.mark_applied(hw_proposal_id)
        else:
            pending_hw = PendingApproval(
                proposal_id=hw_proposal_id,
                approval_digest=hw_digest,
                category="unknown_hardware_first_run",
                title=f"Approve first-run hill climb on unrecognized hardware ({hw.get('gpu_model')})",
                changes=hw_changes,
                rationale=f"First run on unknown hardware class: {hw_match_note}. Autonomous tuning is paused until approved.",
                risk="medium: hardware class has no verified prior thermal/VRAM envelope in registry",
                expected_impact="Allows bounded runtime knob tuning on this device using conservative fallback safety bounds",
                current_bounds={
                    "max_temp_c": bounds.max_temp_c,
                    "min_free_vram_gib": bounds.min_free_vram_gib,
                },
                requested_bounds={
                    "max_temp_c": bounds.max_temp_c,
                    "min_free_vram_gib": bounds.min_free_vram_gib,
                },
                reasons=[f"first run on unknown hardware class ({hw_key}) requires explicit customer approval"],
            )
            approvals.record_pending(pending_hw)
            return _finish(
                EXIT_APPROVAL_REQUIRED,
                "approval_required",
                idle_gate=idle_gate,
                pending_list=[pending_hw],
                notes=[
                    f"Refused autonomous run on unrecognized hardware class '{hw_key}'. "
                    f"Approve with: barbatos_hill_climb_agent.py approvals --config-dir {config_dir} --approve {hw_proposal_id}"
                ],
            )

    # 4. Snapshot Pre-Session Last Known Good Config (byte-exact)
    snapshots.capture_snapshot("pre-session", role="pre_session")

    # 5. Resolve Evaluator & Proposer
    if evaluator_fn is None:
        if dry_run:
            evaluator_fn = make_simulated_evaluator(preset)
        else:
            if not model_path:
                raise ValueError("--model-path is required for live hill climb (or pass --dry-run)")
            evaluator_fn = make_live_evaluator(
                barbatos_bin=barbatos_bin,
                model_path=model_path,
                bind=scratch_bind,
                preset=preset,
                fallback_model_id=model or str(incumbent.get("model_target", {}).get("primary_model") or "barbatos"),
                extra_args=extra_args or [],
                ready_timeout=ready_timeout,
                vendor=str(hw.get("vendor") or "nvidia"),
            )

    if proposer is None:
        proposer = HeuristicAgentProposer()

    # 6. Measure Baseline Incumbent
    baseline_res = evaluator_fn(copy.deepcopy(incumbent), bounds)
    base_safe, base_fail_cat, base_fail_reason = enforce_measurement_safety_gates(baseline_res, bounds)
    if not base_safe:
        return _finish(
            EXIT_ERROR,
            "baseline_failed",
            idle_gate=idle_gate,
            notes=[f"Baseline incumbent failed safety/parity gate ({base_fail_cat}): {base_fail_reason}"],
        )

    incumbent_metrics = copy.deepcopy(baseline_res.metrics)
    if baseline_res.gpu_temp_c is not None:
        incumbent_metrics["gpu_temp_c"] = baseline_res.gpu_temp_c
    if baseline_res.free_vram_gib is not None:
        incumbent_metrics["free_vram_gib"] = baseline_res.free_vram_gib
    incumbent_metrics["parity_canary_passed"] = True

    baseline_sha = bt.canonical_profile_sha256(incumbent)
    baseline_snapshot = _metric_snapshot(incumbent_metrics, bounds, baseline_sha)
    incumbent_score = float(incumbent_metrics["composite_score"])

    # 7. Iterative Agent Hill Climb Loop
    trials: List[TrialRecord] = []
    rollbacks: List[RollbackEvent] = []
    pending_approvals: List[PendingApproval] = []
    accepted_count = 0
    trials_executed = 0

    while trials_executed < max_trials:
        if (time.monotonic() - started_monotonic) >= max_seconds:
            break

        proposal = proposer.next_proposal(hw, incumbent, baseline_snapshot, incumbent_metrics, trials)
        if proposal is None:
            break

        # Refresh approvals map (includes CLI --approve and persisted approvals)
        approved_map = approvals.load_all()
        for pid in approved_proposal_ids or []:
            if pid not in approved_map:
                # Allow direct pre-approval by exact proposal_id supplied by caller
                approved_map[pid] = {
                    "proposal_id": pid,
                    "status": "approved",
                    "approval_digest": None,
                }

        allowed, pending, effective_bounds = check_autonomy_boundary(
            proposal, incumbent, bounds, approved_map=approved_map
        )

        if not allowed and pending is not None:
            approvals.record_pending(pending)
            pending_approvals.append(pending)
            trials.append(
                TrialRecord(
                    trial_index=len(trials) + 1,
                    proposal_id=proposal.proposal_id,
                    title=proposal.title,
                    category=pending.category,
                    changes=proposal.all_changes(),
                    rationale=proposal.rationale,
                    autonomy="approval_required",
                    decision="pending_approval",
                    reason="; ".join(pending.reasons),
                    failure_category="autonomy_boundary",
                    incumbent_score=incumbent_score,
                    candidate_score=None,
                    gain_pct=None,
                    parity_canary_passed=None,
                    gpu_temp_c=None,
                    free_vram_gib=None,
                    snapshot_id=None,
                    rollback_triggered=False,
                )
            )
            continue

        autonomy_label = "customer_approved" if (
            proposal.model_target_changes
            or proposal.safety_envelope_changes
            or proposal.system_changes
            or proposal.category != "runtime_knob"
        ) else "autonomous"

        # Snapshot last known good right before evaluating this trial
        pre_trial_snap = snapshots.capture_snapshot(f"trial-{trials_executed + 1}", role="pre_trial")
        snap_id = pre_trial_snap["snapshot_id"]
        trials_executed += 1

        candidate = apply_proposal_to_profile(incumbent, proposal)

        # Measure candidate (catch any unexpected crash/exception cleanly)
        try:
            res = evaluator_fn(candidate, effective_bounds)
        except Exception as exc:
            res = MeasurementResult(
                ok=False,
                reason=f"candidate trial crashed: {exc}",
                parity_canary_passed=False,
                failure_category="crash_or_timeout",
            )

        safe, fail_cat, fail_reason = enforce_measurement_safety_gates(res, effective_bounds)

        if not safe:
            # Safety, parity, or crash/timeout violation -> AUTOMATIC ROLLBACK to byte-identical LKG
            rb_event = snapshots.restore_snapshot(
                snapshot_id=snap_id,
                mode="automatic",
                trigger=fail_cat or "safety_violation",
                proposal_id=proposal.proposal_id,
                reason=f"Automatic rollback triggered by {fail_cat}: {fail_reason}",
            )
            rollbacks.append(rb_event)
            trials.append(
                TrialRecord(
                    trial_index=len(trials) + 1,
                    proposal_id=proposal.proposal_id,
                    title=proposal.title,
                    category=proposal.category,
                    changes=proposal.all_changes(),
                    rationale=proposal.rationale,
                    autonomy=autonomy_label,
                    decision="rolled_back",
                    reason=f"{fail_cat}: {fail_reason}",
                    failure_category=fail_cat,
                    incumbent_score=incumbent_score,
                    candidate_score=(
                        float(res.metrics["composite_score"])
                        if _is_finite_number(res.metrics.get("composite_score"))
                        else None
                    ),
                    gain_pct=None,
                    parity_canary_passed=res.parity_canary_passed,
                    gpu_temp_c=res.gpu_temp_c,
                    free_vram_gib=res.free_vram_gib,
                    metrics=res.metrics,
                    snapshot_id=snap_id,
                    rollback_triggered=True,
                )
            )
            continue

        cand_score = float(res.metrics["composite_score"])
        gain_pct = round(((cand_score - incumbent_score) / max(incumbent_score, 1e-6)) * 100.0, 2)

        if gain_pct < effective_bounds.min_gain_pct:
            # Insufficient gain or regression -> reject and guarantee active profile stays byte-identical to LKG
            cur_sha = _sha256_file_bytes(active_path)
            rb_triggered = False
            if cur_sha != pre_trial_snap["active_raw_sha256"]:
                rb_event = snapshots.restore_snapshot(
                    snapshot_id=snap_id,
                    mode="automatic",
                    trigger="regression" if gain_pct < 0 else "insufficient_gain",
                    proposal_id=proposal.proposal_id,
                    reason=f"Restored LKG after rejected trial ({gain_pct:+.2f}% < +{effective_bounds.min_gain_pct:.2f}%)",
                )
                rollbacks.append(rb_event)
                rb_triggered = True

            rej_kind = "regression" if gain_pct < 0 else "insufficient_gain"
            rej_reason = f"{rej_kind}: {gain_pct:+.2f}% < required +{effective_bounds.min_gain_pct:.2f}%"
            trials.append(
                TrialRecord(
                    trial_index=len(trials) + 1,
                    proposal_id=proposal.proposal_id,
                    title=proposal.title,
                    category=proposal.category,
                    changes=proposal.all_changes(),
                    rationale=proposal.rationale,
                    autonomy=autonomy_label,
                    decision="rejected",
                    reason=rej_reason,
                    failure_category=rej_kind,
                    incumbent_score=incumbent_score,
                    candidate_score=cand_score,
                    gain_pct=gain_pct,
                    parity_canary_passed=True,
                    gpu_temp_c=res.gpu_temp_c,
                    free_vram_gib=res.free_vram_gib,
                    metrics=res.metrics,
                    snapshot_id=snap_id,
                    rollback_triggered=rb_triggered,
                )
            )
            continue

        # Verified strictly better AND within all bounds -> promote atomically
        promoted_profile = copy.deepcopy(candidate)
        promoted_profile.setdefault("scorecard", {}).update(res.metrics)
        promoted_profile["scorecard"]["parity_canary_passed"] = True
        prov = promoted_profile.setdefault("provenance", {})
        if not dry_run:
            prov["status"] = "verified_physical"
        prov["source"] = f"ai-hill-climb:{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d')}"
        prov["recorded_at"] = _utc_now_iso()
        prov["profile_sha256"] = bt.canonical_profile_sha256(promoted_profile)

        bi._atomic_write_json(active_path, promoted_profile)
        bi._atomic_write_json(ceiling_path, bi._build_mod19_ceiling(hw, promoted_profile))

        # Optional post-promotion live verification hook; rolls back automatically on failure
        if post_promote_verify_fn is not None:
            ok_post, post_reason = post_promote_verify_fn(promoted_profile, active_path)
            if not ok_post:
                rb_event = snapshots.restore_snapshot(
                    snapshot_id=snap_id,
                    mode="automatic",
                    trigger="post_promotion_regression",
                    proposal_id=proposal.proposal_id,
                    reason=f"Post-promotion verification failed: {post_reason}",
                )
                rollbacks.append(rb_event)
                trials.append(
                    TrialRecord(
                        trial_index=len(trials) + 1,
                        proposal_id=proposal.proposal_id,
                        title=proposal.title,
                        category=proposal.category,
                        changes=proposal.all_changes(),
                        rationale=proposal.rationale,
                        autonomy=autonomy_label,
                        decision="rolled_back",
                        reason=f"post_promotion_regression: {post_reason}",
                        failure_category="post_promotion_regression",
                        incumbent_score=incumbent_score,
                        candidate_score=cand_score,
                        gain_pct=gain_pct,
                        parity_canary_passed=True,
                        gpu_temp_c=res.gpu_temp_c,
                        free_vram_gib=res.free_vram_gib,
                        metrics=res.metrics,
                        snapshot_id=snap_id,
                        rollback_triggered=True,
                    )
                )
                continue

        # Promotion succeeded: update incumbent, bounds (if approved expansion), and LKG snapshot
        prev_incumbent_score = incumbent_score
        incumbent = promoted_profile
        bounds = effective_bounds
        incumbent_score = cand_score
        incumbent_metrics = copy.deepcopy(res.metrics)
        if res.gpu_temp_c is not None:
            incumbent_metrics["gpu_temp_c"] = res.gpu_temp_c
        if res.free_vram_gib is not None:
            incumbent_metrics["free_vram_gib"] = res.free_vram_gib
        incumbent_metrics["parity_canary_passed"] = True
        accepted_count += 1

        if autonomy_label == "customer_approved":
            approvals.mark_applied(proposal.proposal_id)

        snapshots.capture_snapshot(f"promoted-{accepted_count}", role="post_promote")

        trials.append(
            TrialRecord(
                trial_index=len(trials) + 1,
                proposal_id=proposal.proposal_id,
                title=proposal.title,
                category=proposal.category,
                changes=proposal.all_changes(),
                rationale=proposal.rationale,
                autonomy=autonomy_label,
                decision="accepted",
                reason=f"verified gain +{gain_pct:.2f}% (parity=PASS, temp/VRAM within bounds)",
                failure_category=None,
                incumbent_score=prev_incumbent_score,
                candidate_score=cand_score,
                gain_pct=gain_pct,
                parity_canary_passed=True,
                gpu_temp_c=res.gpu_temp_c,
                free_vram_gib=res.free_vram_gib,
                metrics=res.metrics,
                snapshot_id=snap_id,
                rollback_triggered=False,
            )
        )

    final_sha = bt.canonical_profile_sha256(incumbent)
    final_snapshot = _metric_snapshot(incumbent_metrics, bounds, final_sha)

    if accepted_count > 0:
        final_status = "improved"
    elif pending_approvals and trials_executed == 0:
        final_status = "approval_required"
    else:
        final_status = "no_change"

    return _finish(
        EXIT_OK,
        final_status,
        idle_gate=idle_gate,
        baseline_snap=baseline_snapshot,
        final_snap=final_snapshot,
        trials=trials,
        trials_executed_count=trials_executed,
        rollbacks=rollbacks,
        pending_list=pending_approvals,
        final_profile=incumbent,
    )


# ---------------------------------------------------------------------------
# Customer-Visible Report Renderer (Markdown / Plain Text)
# ---------------------------------------------------------------------------


def _fmt_num(val: Any, suffix: str = "", decimals: int = 1) -> str:
    if not _is_finite_number(val):
        return "n/a"
    return f"{float(val):.{decimals}f}{suffix}"


def _fmt_delta(pct: Any, *, lower_is_better: bool = False) -> str:
    if not _is_finite_number(pct):
        return "—"
    v = float(pct)
    tag = ""
    if lower_is_better:
        tag = " (faster)" if v < 0 else (" (slower)" if v > 0 else "")
    else:
        tag = " (faster)" if v > 0 else (" (slower)" if v < 0 else "")
    return f"{v:+.2f}%{tag}"


def render_customer_report_markdown(report: Dict[str, Any]) -> str:
    """Render a clean, customer-visible Markdown report from a session report dict."""
    hw = report.get("hardware") or {}
    pol = report.get("autonomy_policy") or {}
    base = report.get("baseline") or {}
    fin = report.get("final") or {}
    delta = report.get("delta") or {}
    accepted = report.get("accepted_changes") or []
    rejected = report.get("rejected_proposals") or []
    rollbacks = report.get("rollbacks") or []
    pending = report.get("pending_approvals") or []
    tel = report.get("telemetry") or {}
    snaps = report.get("snapshots") or {}

    lines: List[str] = []
    lines.append("# Barbatos AI-Assisted Hill Climb Report")
    lines.append("")
    lines.append(f"- **Session:** `{report.get('session_id')}` ({report.get('status')})")
    lines.append(
        f"- **Hardware:** {hw.get('gpu_model')} ({hw.get('vendor')} / {hw.get('arch_tag')} / "
        f"{hw.get('vram_gib')} GiB / {hw.get('bandwidth_gbps')} GB/s)"
    )
    lines.append(f"- **Profile:** `{hw.get('profile_id')}` (match: `{hw.get('match_class')}`)")
    lines.append(
        f"- **Budget & Envelope:** {report.get('trials_run', 0)}/{pol.get('max_trials')} trials, "
        f"{report.get('duration_sec', 0)}s/{pol.get('max_seconds')}s, "
        f"max temp <= {pol.get('max_temp_c')}C, min free VRAM >= {pol.get('min_free_vram_gib')} GiB, "
        f"min gain >= {pol.get('min_gain_pct')}%"
    )
    lines.append("")

    if base and fin:
        lines.append("## Baseline vs Final Metrics")
        lines.append("")
        lines.append("| Metric | Baseline | Final | Change |")
        lines.append("|---|---:|---:|---:|")
        lines.append(
            f"| Decode throughput (C1) | {_fmt_num(base.get('c1_decode_tok_s'), ' tok/s')} | "
            f"{_fmt_num(fin.get('c1_decode_tok_s'), ' tok/s')} | {_fmt_delta(delta.get('c1_decode_tok_s_pct'))} |"
        )
        lines.append(
            f"| Cold prefill (~6K) | {_fmt_num(base.get('cold_6k_prefill_tok_s'), ' tok/s')} | "
            f"{_fmt_num(fin.get('cold_6k_prefill_tok_s'), ' tok/s')} | {_fmt_delta(delta.get('cold_6k_prefill_tok_s_pct'))} |"
        )
        lines.append(
            f"| Warm prefix reuse | {_fmt_num(base.get('warm_prefix_reuse_tok_s'), ' tok/s')} | "
            f"{_fmt_num(fin.get('warm_prefix_reuse_tok_s'), ' tok/s')} | {_fmt_delta(delta.get('warm_prefix_reuse_tok_s_pct'))} |"
        )
        lines.append(
            f"| Short TTFT | {_fmt_num(base.get('short_ttft_ms'), ' ms')} | "
            f"{_fmt_num(fin.get('short_ttft_ms'), ' ms')} | {_fmt_delta(delta.get('short_ttft_ms_pct'), lower_is_better=True)} |"
        )
        lines.append(
            f"| Composite score | {_fmt_num(base.get('composite_score'), '', 4)} | "
            f"{_fmt_num(fin.get('composite_score'), '', 4)} | {_fmt_delta(delta.get('composite_score_pct'))} |"
        )
        lines.append(
            f"| GPU temp (headroom to {fin.get('max_temp_c')}C) | "
            f"{_fmt_num(base.get('gpu_temp_c'), 'C')} (+{_fmt_num(base.get('thermal_headroom_c'), 'C')}) | "
            f"{_fmt_num(fin.get('gpu_temp_c'), 'C')} (+{_fmt_num(fin.get('thermal_headroom_c'), 'C')}) | within bounds |"
        )
        lines.append(
            f"| Free VRAM (headroom above {fin.get('min_free_vram_gib')} GiB) | "
            f"{_fmt_num(base.get('free_vram_gib'), ' GiB', 2)} (+{_fmt_num(base.get('vram_headroom_gib'), ' GiB', 2)}) | "
            f"{_fmt_num(fin.get('free_vram_gib'), ' GiB', 2)} (+{_fmt_num(fin.get('vram_headroom_gib'), ' GiB', 2)}) | within bounds |"
        )
        lines.append(
            f"| Parity canary | {'PASS' if base.get('parity_canary_passed') else 'FAIL'} | "
            f"{'PASS' if fin.get('parity_canary_passed') else 'FAIL'} | verified |"
        )
        lines.append("")

    lines.append(f"## Accepted Changes ({len(accepted)})")
    lines.append("")
    if not accepted:
        lines.append("None — active profile unchanged.")
    else:
        for item in accepted:
            gain = item.get("gain_pct")
            gain_str = f"{gain:+.2f}%" if _is_finite_number(gain) else "n/a"
            lines.append(
                f"- **`{item['proposal_id']}`** ({item['autonomy']}): {item['title']} — "
                f"**{gain_str}** (score -> `{item.get('candidate_score')}`). "
                f"Rationale: {item.get('rationale')}"
            )
    lines.append("")

    lines.append(f"## Rejected Proposals ({len(rejected)})")
    lines.append("")
    if not rejected:
        lines.append("None.")
    else:
        for item in rejected:
            rb_note = " [automatic rollback exercised]" if item.get("rollback_triggered") else ""
            lines.append(
                f"- **`{item['proposal_id']}`**: {item['title']} — "
                f"**rejected** (`{item.get('reason')}`){rb_note}"
            )
    lines.append("")

    lines.append(f"## Rollbacks Exercised ({len(rollbacks)})")
    lines.append("")
    if not rollbacks:
        lines.append("None exercised during this session.")
    else:
        for rb in rollbacks:
            lines.append(
                f"- **`{rb['event_id']}`** ({rb['mode']}): trigger=`{rb['trigger']}`, "
                f"proposal=`{rb.get('proposal_id')}`, snapshot=`{rb['snapshot_id']}`, "
                f"byte_identical=`{rb['byte_identical']}`, sha256=`{rb['restored_active_sha256'][:16]}...` "
                f"— {rb['reason']}"
            )
    lines.append("")

    lines.append(f"## Pending Approval Proposals ({len(pending)})")
    lines.append("")
    if not pending:
        lines.append("None.")
    else:
        for p in pending:
            lines.append(f"- **`{p['proposal_id']}`** (`{p['category']}`, status=`{p['status']}`): {p['title']}")
            lines.append(f"  - Rationale: {p['rationale']}")
            lines.append(f"  - Risk: {p['risk']}")
            lines.append(f"  - Changes: `{json.dumps(p['changes'], sort_keys=True)}`")
            lines.append(f"  - To approve: `barbatos_hill_climb_agent.py approvals --approve {p['proposal_id']}`")
    lines.append("")

    notes = report.get("notes") or []
    if notes:
        lines.append("## Notes")
        lines.append("")
        for n in notes:
            lines.append(f"- {n}")
        lines.append("")

    lines.append("## Safety, Rollback & Privacy")
    lines.append("")
    lines.append(f"- **Pre-session snapshot:** `{snaps.get('pre_session_snapshot_id')}`")
    lines.append(f"- **Current last-known-good snapshot:** `{snaps.get('current_lkg_snapshot_id')}`")
    lines.append("- **Manual rollback:** `barbatos_hill_climb_agent.py rollback --config-dir <config_dir>`")
    lines.append(
        f"- **Telemetry:** {'opted-in (zero-PII receipt emitted)' if tel.get('emitted') else ('opted-in (no receipt emitted)' if tel.get('opt_in') else 'OFF (opt-in only, zero-PII)')}"
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoints
# ---------------------------------------------------------------------------


def _telemetry_opt_in_enabled(flag: bool) -> bool:
    return bool(flag) or os.environ.get(ENV_TELEMETRY_OPT_IN, "").strip().lower() in ("1", "true", "yes", "on")


def cmd_run(args: argparse.Namespace) -> int:
    proposer: Any = HeuristicAgentProposer()
    if args.llm_url:
        proposer = LocalLlmAgentProposer(
            base_url=args.llm_url,
            model=args.llm_model or args.model or "barbatos",
            fallback=proposer,
        )

    rc, report = run_hill_climb_session(
        config_dir=pathlib.Path(args.config_dir).expanduser(),
        registry_path=pathlib.Path(args.registry).expanduser(),
        profile_id=args.profile_id,
        model=args.model,
        preset=args.preset,
        max_trials=args.max_trials,
        max_seconds=args.max_seconds,
        min_gain_pct=args.min_gain_pct,
        max_temp_cap_c=args.max_temp_c,
        scratch_bind=args.scratch_bind,
        assume_idle=bool(args.assume_idle),
        dry_run=bool(args.dry_run) or not bool(args.live),
        telemetry_opt_in=_telemetry_opt_in_enabled(args.telemetry_opt_in),
        approved_proposal_ids=args.approve or [],
        proposer=proposer,
        barbatos_bin=args.barbatos_bin,
        model_path=args.model_path,
        extra_args=args.extra_arg or [],
        ready_timeout=args.ready_timeout,
    )

    if args.out_json:
        _atomic_write_json_any(pathlib.Path(args.out_json).expanduser(), report)
    md = render_customer_report_markdown(report)
    if args.out_md:
        _atomic_write_text(pathlib.Path(args.out_md).expanduser(), md)

    if args.format == "json":
        print(json.dumps(report, indent=2))
    elif args.format == "markdown":
        print(md)
    else:
        print(md)
        print("--- JSON ---")
        print(json.dumps(report, indent=2))
    return rc


def cmd_rollback(args: argparse.Namespace) -> int:
    config_dir = pathlib.Path(args.config_dir).expanduser()
    store = SnapshotStore(config_dir)
    try:
        event = store.restore_snapshot(
            snapshot_id=args.snapshot_id,
            target=args.target,
            mode="explicit",
            trigger="user_rollback",
            reason=args.reason or "explicit customer rollback via CLI",
        )
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"error: rollback failed: {exc}", file=sys.stderr)
        return EXIT_ERROR

    payload = asdict(event)
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"BARBATOS_ROLLBACK_OK snapshot_id={event.snapshot_id} "
            f"byte_identical={event.byte_identical} sha256={event.restored_active_sha256}"
        )
    return EXIT_OK


def cmd_approvals(args: argparse.Namespace) -> int:
    config_dir = pathlib.Path(args.config_dir).expanduser()
    store = ApprovalStore(config_dir)

    if args.approve:
        try:
            rec = store.approve(args.approve, approved_by=args.approved_by)
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        print(json.dumps(rec, indent=2) if args.json else f"Approved {args.approve} (status={rec['status']})")
        return EXIT_OK

    if args.reject:
        try:
            rec = store.reject(args.reject)
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        print(json.dumps(rec, indent=2) if args.json else f"Rejected {args.reject} (status={rec['status']})")
        return EXIT_OK

    all_recs = store.load_all()
    if args.json:
        print(json.dumps(all_recs, indent=2))
    else:
        if not all_recs:
            print("No pending or recorded approval proposals.")
        else:
            for pid, rec in all_recs.items():
                print(
                    f"- {pid} [{rec.get('status')}] ({rec.get('category')}): {rec.get('title')} "
                    f"— {rec.get('rationale')}"
                )
    return EXIT_OK


def cmd_report(args: argparse.Namespace) -> int:
    config_dir = pathlib.Path(args.config_dir).expanduser()
    report_path = config_dir / STATE_SUBDIR / "last-report.json"
    if not report_path.is_file():
        print(f"error: no hill climb report found at {report_path}", file=sys.stderr)
        return EXIT_ERROR
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(render_customer_report_markdown(report))
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="barbatos_hill_climb_agent.py",
        description="MOD-1145: AI-assisted hill climb tuning loop for Barbatos on customer hardware",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a bounded AI-assisted hill climb session")
    run_p.add_argument("--config-dir", default=str(bi.DEFAULT_CONFIG_DIR), help="Barbatos config directory")
    run_p.add_argument("--registry", default=str(bi.DEFAULT_REGISTRY), help="Hardware priors registry JSON path")
    run_p.add_argument("--profile-id", default=None, help="Explicit starting profile_id override")
    run_p.add_argument("--model", default=None, help="Model affinity hint / fallback model ID")
    run_p.add_argument("--preset", choices=list(bt.WORKLOAD_WEIGHTS.keys()), default="interactive")
    run_p.add_argument("--max-trials", type=int, default=DEFAULT_MAX_TRIALS)
    run_p.add_argument("--max-seconds", type=int, default=DEFAULT_MAX_SECONDS)
    run_p.add_argument("--min-gain-pct", type=float, default=DEFAULT_MIN_GAIN_PCT)
    run_p.add_argument("--max-temp-c", type=float, default=DEFAULT_MAX_TEMP_C)
    run_p.add_argument("--scratch-bind", default=DEFAULT_SCRATCH_BIND)
    run_p.add_argument("--dry-run", action="store_true", help="Run against deterministic simulated evaluator")
    run_p.add_argument("--live", action="store_true", help="Run live against staging barbatos serve")
    run_p.add_argument("--assume-idle", action="store_true", help="Bypass idle/AC probe (for tests/manual runs)")
    run_p.add_argument("--approve", action="append", default=[], help="Explicitly approve a PendingApproval proposal_id (repeatable)")
    run_p.add_argument("--llm-url", default=None, help="Optional loopback-only OpenAI-compatible URL for local LLM proposer")
    run_p.add_argument("--llm-model", default=None, help="Model name for local LLM proposer")
    run_p.add_argument("--telemetry-opt-in", action="store_true", help="Opt in to emit a sanitized zero-PII telemetry receipt")
    run_p.add_argument("--barbatos-bin", default="barbatos", help="Path to barbatos binary (live mode)")
    run_p.add_argument("--model-path", default=None, help="Path to .basalt model pack (required for --live)")
    run_p.add_argument("--extra-arg", action="append", default=[], help="Extra flag forwarded to barbatos serve")
    run_p.add_argument("--ready-timeout", type=int, default=180, help="Staging server readiness timeout (seconds)")
    run_p.add_argument("--out-json", default=None, help="Write structured JSON report to this path")
    run_p.add_argument("--out-md", default=None, help="Write customer-visible Markdown report to this path")
    run_p.add_argument("--format", choices=["markdown", "json", "both"], default="markdown")
    run_p.set_defaults(func=cmd_run)

    rb_p = sub.add_parser("rollback", help="Explicitly restore byte-identical prior known-good profile")
    rb_p.add_argument("--config-dir", default=str(bi.DEFAULT_CONFIG_DIR), help="Barbatos config directory")
    rb_p.add_argument("--snapshot-id", default=None, help="Specific snapshot_id to restore")
    rb_p.add_argument(
        "--target",
        choices=["prior", "pre-session", "last-known-good"],
        default="prior",
        help="Snapshot target when --snapshot-id is omitted (default: prior)",
    )
    rb_p.add_argument("--reason", default="", help="Optional audit note for rollback history")
    rb_p.add_argument("--json", action="store_true", help="Emit JSON rollback event")
    rb_p.set_defaults(func=cmd_rollback)

    app_p = sub.add_parser("approvals", help="List, approve, or reject PendingApproval proposals")
    app_p.add_argument("--config-dir", default=str(bi.DEFAULT_CONFIG_DIR), help="Barbatos config directory")
    app_p.add_argument("--approve", default=None, help="Approve proposal_id")
    app_p.add_argument("--reject", default=None, help="Reject proposal_id")
    app_p.add_argument("--approved-by", default="customer", help="Approver label recorded locally")
    app_p.add_argument("--json", action="store_true", help="Emit JSON output")
    app_p.set_defaults(func=cmd_approvals)

    rep_p = sub.add_parser("report", help="Display the last hill climb session report")
    rep_p.add_argument("--config-dir", default=str(bi.DEFAULT_CONFIG_DIR), help="Barbatos config directory")
    rep_p.add_argument("--format", choices=["markdown", "json"], default="markdown")
    rep_p.set_defaults(func=cmd_report)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
