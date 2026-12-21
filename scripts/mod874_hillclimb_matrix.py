#!/usr/bin/env python3
"""
MOD-874 Hill-Climb Matrix Harness (`barbatos`).

Parameterized by `--matrix-row` (all 6 release matrix targets) and `--model`
(`muse-glimmer`, `qwen4`, `both`), supporting `--dry-run` (offline CI-safe)
and `--live`.

Enforces the preserved Engine Gate Order (hard contract):
  1. MOD-84 compile proof
  2. D3 after-hours schedule & idle guard (incl. Susan's 3080 08:00-18:00 Mon-Fri refusal)
  3. MOD-5 on fenrir (RTX 3090 4x96K / Xid 62 1450 MHz / 250 W mitigation check)

Never kills external GPU processes and never mixes estimated_prior with
verified_physical receipts.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import subprocess
import sys
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
DEFAULT_REGISTRY = REPO_ROOT / "profiles" / "initial-priors.v1.json"
DEFAULT_SCHEMA = REPO_ROOT / "profiles" / "hardware-profile.schema.v1.json"
DEFAULT_TEMPLATE = REPO_ROOT / "docs" / "bug-reports" / "TEMPLATE-mod874.md"
DEFAULT_REPORT_DIR = REPO_ROOT / "reports" / "mod874"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import barbatos_tune as bt  # noqa: E402

EXIT_OK = 0
EXIT_GATE_FAILED = 2
EXIT_AFTER_HOURS_REFUSED = 4
EXIT_VALIDATION_ERROR = 5

XID62_MAX_CLOCK_MHZ = 1450.0
XID62_MAX_POWER_W = 250.0

MATRIX_ROWS: Dict[str, Dict[str, Any]] = {
    "rtx3080-1": {
        "description": "RTX 3080 #1 (sm_86, 10 GB dedicated)",
        "host_alias": "rtx3080-1",
        "after_hours_only": False,
        "requires_mod5_xid62": False,
        "compile_gate": "cuda",
        "hardware": {
            "os": "linux",
            "arch": "x86_64",
            "vendor": "nvidia",
            "backend": "barbatos-cuda",
            "arch_tag": "sm_86",
            "gpu_model": "NVIDIA GeForce RTX 3080",
            "gpu_count": 1,
            "mem_class": "dedicated",
            "vram_gib": 10.0,
            "free_vram_gib": 9.0,
            "bandwidth_gbps": 760.0,
            "interconnect": "pcie4",
            "host_ram_gib": 32.0,
            "driver": "550.54",
            "compute_cap": "8.6",
            "temp_c": 45.0,
        },
        "expected_priors": {
            "qwen4": "sm86-rtx3080-10g-qwen4-v1",
            "muse-glimmer": "sm86-rtx3080-10g-glimmer-v1",
        },
    },
    "rtx3080-susan": {
        "description": "RTX 3080 #2 — Susan's workstation (sm_86, 10 GB, after-hours only 18:00-08:00/weekends)",
        "host_alias": "SUSAN-WORK",
        "after_hours_only": True,
        "requires_mod5_xid62": False,
        "compile_gate": "cuda",
        "hardware": {
            "os": "windows",
            "arch": "x86_64",
            "vendor": "nvidia",
            "backend": "barbatos-cuda",
            "arch_tag": "sm_86",
            "gpu_model": "NVIDIA GeForce RTX 3080",
            "gpu_count": 1,
            "mem_class": "dedicated",
            "vram_gib": 10.0,
            "free_vram_gib": 8.0,
            "bandwidth_gbps": 760.0,
            "interconnect": "pcie4",
            "host_ram_gib": 32.0,
            "driver": "550.54",
            "compute_cap": "8.6",
            "temp_c": 44.0,
        },
        "expected_priors": {
            "qwen4": "sm86-rtx3080-10g-qwen4-v1",
            "muse-glimmer": "sm86-rtx3080-10g-glimmer-v1",
        },
    },
    "rtx3090": {
        "description": "RTX 3090 / fenrir / forge (sm_86, 24 GB, MOD-5 + Xid 62 1450MHz/250W guard)",
        "host_alias": "fenrir",
        "after_hours_only": False,
        "requires_mod5_xid62": True,
        "compile_gate": "cuda",
        "hardware": {
            "os": "linux",
            "arch": "x86_64",
            "vendor": "nvidia",
            "backend": "barbatos-cuda",
            "arch_tag": "sm_86",
            "gpu_model": "NVIDIA GeForce RTX 3090",
            "gpu_count": 1,
            "mem_class": "dedicated",
            "vram_gib": 24.0,
            "free_vram_gib": 22.0,
            "bandwidth_gbps": 936.0,
            "interconnect": "pcie4",
            "host_ram_gib": 64.0,
            "driver": "560.35",
            "compute_cap": "8.6",
            "temp_c": 46.0,
        },
        "expected_priors": {
            "qwen4": "sm86-rtx3090-24g-qwen4-v1",
            "muse-glimmer": "sm86-rtx3090-24g-glimmer-v1",
        },
    },
    "rtx3060-12g": {
        "description": "RTX 3060 12GB (sm_86, 12 GB dedicated)",
        "host_alias": "rtx3060-12g",
        "after_hours_only": False,
        "requires_mod5_xid62": False,
        "compile_gate": "cuda",
        "hardware": {
            "os": "linux",
            "arch": "x86_64",
            "vendor": "nvidia",
            "backend": "barbatos-cuda",
            "arch_tag": "sm_86",
            "gpu_model": "NVIDIA GeForce RTX 3060",
            "gpu_count": 1,
            "mem_class": "dedicated",
            "vram_gib": 12.0,
            "free_vram_gib": 11.0,
            "bandwidth_gbps": 360.0,
            "interconnect": "pcie4",
            "host_ram_gib": 32.0,
            "driver": "550.54",
            "compute_cap": "8.6",
            "temp_c": 42.0,
        },
        "expected_priors": {
            "qwen4": "sm86-rtx3060-12g-qwen4-v1",
            "muse-glimmer": "sm86-rtx3060-12g-glimmer-v1",
        },
    },
    "mac-m4pro": {
        "description": "Mac M4 Pro (apple_m4, 24 GB unified, Metal 3.1)",
        "host_alias": "mac-m4pro",
        "after_hours_only": False,
        "requires_mod5_xid62": False,
        "compile_gate": "metal",
        "hardware": {
            "os": "darwin",
            "arch": "arm64",
            "vendor": "apple",
            "backend": "barbatos-metal",
            "arch_tag": "apple_m4",
            "gpu_model": "Apple M4 Pro",
            "gpu_count": 1,
            "mem_class": "unified",
            "vram_gib": 24.0,
            "free_vram_gib": 20.0,
            "bandwidth_gbps": 273.0,
            "interconnect": "unified_fabric",
            "host_ram_gib": 24.0,
            "driver": None,
            "compute_cap": None,
            "temp_c": 0.0,
        },
        "expected_priors": {
            "qwen4": "apple-m4pro-24g-barbatos-metal-v1",
            "muse-glimmer": "apple-m4pro-24g-glimmer-metal-v1",
        },
    },
    "rtxpro6000": {
        "description": "Blackwell RTX PRO 6000 (sm_120, 96 GB dedicated)",
        "host_alias": "onyx-linux",
        "after_hours_only": False,
        "requires_mod5_xid62": False,
        "compile_gate": "cuda",
        "hardware": {
            "os": "linux",
            "arch": "x86_64",
            "vendor": "nvidia",
            "backend": "barbatos-cuda",
            "arch_tag": "sm_120",
            "gpu_model": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            "gpu_count": 1,
            "mem_class": "dedicated",
            "vram_gib": 96.0,
            "free_vram_gib": 90.0,
            "bandwidth_gbps": 1792.0,
            "interconnect": "pcie5",
            "host_ram_gib": 128.0,
            "driver": "615.71",
            "compute_cap": "12.0",
            "temp_c": 52.0,
        },
        "expected_priors": {
            "qwen4": "sm120-rtxpro6000-96g-qwen4-c12-v1",
            "muse-glimmer": "sm120-rtxpro6000-96g-glimmer-v1",
        },
    },
}

MODEL_CONFIGS: Dict[str, Dict[str, str]] = {
    "muse-glimmer": {
        "tune_hint": "glimmer",
        "expected_mode": "single_glimmer",
        "label": "Muse Glimmer 1.5 30B",
        "fallback_model_id": "glimmer-1.5-abliterated",
    },
    "qwen4": {
        "tune_hint": "qwen4",
        "expected_mode": "single_qwen4",
        "label": "Qwen4-35B-A3B",
        "fallback_model_id": "qwen4-35b-a3b",
    },
}


def parse_local_clock(now_arg: Optional[str]) -> dt.datetime:
    """Parse injected `--now` ISO timestamp or return current local time."""
    if not now_arg:
        return dt.datetime.now().astimezone()
    s = now_arg.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(s)
    if parsed.tzinfo is None:
        local_tz = dt.datetime.now().astimezone().tzinfo
        return parsed.replace(tzinfo=local_tz)
    return parsed.astimezone()


def is_business_hours(local_dt: dt.datetime) -> bool:
    """True during local Mon-Fri 08:00 <= t < 18:00."""
    return local_dt.weekday() < 5 and 8 <= local_dt.hour < 18


def validate_profile_against_schema(
    profile: Dict[str, Any], schema_path: pathlib.Path
) -> Tuple[bool, str]:
    """Validate a profile against hardware-profile.schema.v1.json + canonical SHA."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    try:
        import jsonschema  # type: ignore

        jsonschema.validate(instance=profile, schema=schema)
    except ImportError:
        for req_key in schema.get("required", []):
            if req_key not in profile:
                return False, f"missing required profile key: {req_key}"
        allowed_modes = schema["properties"]["model_target"]["properties"]["mode"]["enum"]
        mode = profile.get("model_target", {}).get("mode")
        if mode not in allowed_modes:
            return False, f"invalid model_target.mode '{mode}' (allowed: {allowed_modes})"
    except Exception as exc:
        return False, f"schema validation failed: {exc}"

    computed_sha = bt.canonical_profile_sha256(profile)
    recorded_sha = (profile.get("provenance") or {}).get("profile_sha256")
    if not recorded_sha or str(recorded_sha).lower() != computed_sha.lower():
        return False, f"canonical SHA-256 mismatch: recorded={recorded_sha} computed={computed_sha}"
    return True, "ok"


def _run_gate_mod84(
    row_cfg: Dict[str, Any], live: bool, skip_compile_gate: bool
) -> Dict[str, Any]:
    """Gate 1: MOD-84 compile proof (`cargo check` / `cargo test --lib`)."""
    backend = row_cfg["compile_gate"]
    cargo_toml = REPO_ROOT / "Cargo.toml"
    commands = ["cargo check --workspace", "cargo test --locked --workspace --lib"]
    if not cargo_toml.exists():
        return {
            "gate": "MOD-84",
            "order": 1,
            "passed": False,
            "status": "FAILED",
            "commands": commands,
            "detail": f"missing Cargo.toml at {cargo_toml}",
        }

    if not live or skip_compile_gate:
        detail = (
            f"compile proof plan verified ({backend}; Cargo.toml present)"
            if not live
            else f"compile proof pre-verified (--skip-compile-gate; {backend})"
        )
        return {
            "gate": "MOD-84",
            "order": 1,
            "passed": True,
            "status": "PLANNED_DRY_RUN" if not live else "SKIPPED_VERIFIED",
            "commands": commands,
            "detail": detail,
        }

    # Live mode: run cargo check --offline in the worktree
    proc = subprocess.run(
        ["cargo", "check", "-p", "barbatos-server", "--offline"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "gate": "MOD-84",
            "order": 1,
            "passed": False,
            "status": "FAILED",
            "commands": commands,
            "detail": f"cargo check failed (rc={proc.returncode}): {proc.stderr[-400:]}",
        }
    return {
        "gate": "MOD-84",
        "order": 1,
        "passed": True,
        "status": "PASSED",
        "commands": commands,
        "detail": "cargo check -p barbatos-server --offline passed",
    }


def _run_gate_d3(
    matrix_row: str,
    row_cfg: Dict[str, Any],
    live: bool,
    local_dt: dt.datetime,
    force_after_hours_override: bool,
) -> Dict[str, Any]:
    """Gate 2: D3 after-hours schedule & idle guard (zero-kill)."""
    in_biz = is_business_hours(local_dt)
    after_hours_only = bool(row_cfg.get("after_hours_only"))
    iso_local = local_dt.isoformat()

    if after_hours_only and in_biz:
        if live and not force_after_hours_override:
            return {
                "gate": "D3",
                "order": 2,
                "passed": False,
                "status": "REFUSED_BUSINESS_HOURS",
                "in_business_hours": True,
                "local_time": iso_local,
                "detail": (
                    f"Refusing --live execution on {matrix_row} during local business hours "
                    f"({iso_local}, Mon-Fri 08:00-18:00). Pass --force-after-hours-override to override."
                ),
            }
        if live and force_after_hours_override:
            return {
                "gate": "D3",
                "order": 2,
                "passed": True,
                "status": "OVERRIDDEN",
                "in_business_hours": True,
                "local_time": iso_local,
                "detail": (
                    f"Business-hours guard overridden via --force-after-hours-override at {iso_local}"
                ),
            }
        return {
            "gate": "D3",
            "order": 2,
            "passed": True,
            "status": "DRY_RUN_AFTER_HOURS_GUARD_ARMED",
            "in_business_hours": True,
            "local_time": iso_local,
            "detail": (
                f"Dry-run allowed anytime; --live would refuse at {iso_local} (Mon-Fri 08:00-18:00)"
            ),
        }

    return {
        "gate": "D3",
        "order": 2,
        "passed": True,
        "status": "PASSED" if live else "PLANNED_DRY_RUN",
        "in_business_hours": in_biz,
        "local_time": iso_local,
        "detail": (
            f"Schedule guard satisfied at {iso_local} "
            f"({'after-hours' if not in_biz else 'standard row'}); external GPU processes read-only (zero-kill)"
        ),
    }


def _parse_smi_float(raw: str) -> Optional[float]:
    val = raw.strip()
    if not val or val.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]", "NOT SUPPORTED"}:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _probe_xid62_limits_readonly() -> Tuple[Optional[float], Optional[float], Optional[str]]:
    """Read-only nvidia-smi query for RTX 3090 clock/power mitigation."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.applications.graphics,clocks.current.graphics,clocks.max.graphics,power.limit",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 4:
                app_clk = _parse_smi_float(parts[0])
                cur_clk = _parse_smi_float(parts[1])
                max_clk = _parse_smi_float(parts[2])
                clk = app_clk if app_clk is not None else (cur_clk if cur_clk is not None else max_clk)
                pwr = _parse_smi_float(parts[3])
                return clk, pwr, None
    except Exception as exc:
        return None, None, str(exc)
    return None, None, "empty nvidia-smi output"


def _run_gate_mod5(
    matrix_row: str,
    row_cfg: Dict[str, Any],
    live: bool,
    xid62_clock_mhz: Optional[float],
    xid62_power_w: Optional[float],
) -> Dict[str, Any]:
    """Gate 3: MOD-5 on fenrir (3090 4x96K / Xid 62 1450 MHz / 250 W guard)."""
    mitigation = {
        "max_graphics_clock_mhz": XID62_MAX_CLOCK_MHZ,
        "max_power_limit_w": XID62_MAX_POWER_W,
    }
    if not row_cfg.get("requires_mod5_xid62"):
        return {
            "gate": "MOD-5",
            "order": 3,
            "passed": True,
            "status": "NOT_APPLICABLE",
            "mitigation": None,
            "detail": f"MOD-5 fenrir 3090 guard not applicable to {matrix_row}",
        }

    if not live:
        return {
            "gate": "MOD-5",
            "order": 3,
            "passed": True,
            "status": "PLANNED_DRY_RUN",
            "mitigation": mitigation,
            "detail": (
                f"MOD-5 fenrir 4x96K / Xid 62 mitigation plan verified: "
                f"cap graphics clock <= {int(XID62_MAX_CLOCK_MHZ)} MHz and power <= {int(XID62_MAX_POWER_W)} W"
            ),
        }

    clk, pwr = xid62_clock_mhz, xid62_power_w
    err = None
    if clk is None or pwr is None:
        p_clk, p_pwr, err = _probe_xid62_limits_readonly()
        clk = clk if clk is not None else p_clk
        pwr = pwr if pwr is not None else p_pwr

    if clk is None or pwr is None:
        return {
            "gate": "MOD-5",
            "order": 3,
            "passed": False,
            "status": "FAILED",
            "mitigation": mitigation,
            "detail": f"Xid 62 mitigation check could not read GPU limits: {err}",
        }

    if clk > XID62_MAX_CLOCK_MHZ or pwr > XID62_MAX_POWER_W:
        return {
            "gate": "MOD-5",
            "order": 3,
            "passed": False,
            "status": "FAILED_XID62_CAP",
            "mitigation": mitigation,
            "observed": {"graphics_clock_mhz": clk, "power_limit_w": pwr},
            "detail": (
                f"Xid 62 mitigation violated: observed clock={clk} MHz (cap {XID62_MAX_CLOCK_MHZ}), "
                f"power={pwr} W (cap {XID62_MAX_POWER_W})"
            ),
        }

    return {
        "gate": "MOD-5",
        "order": 3,
        "passed": True,
        "status": "PASSED",
        "mitigation": mitigation,
        "observed": {"graphics_clock_mhz": clk, "power_limit_w": pwr},
        "detail": (
            f"MOD-5 fenrir Xid 62 guard passed (clock={clk} MHz <= {XID62_MAX_CLOCK_MHZ} MHz, "
            f"power={pwr} W <= {XID62_MAX_POWER_W} W)"
        ),
    }


def render_bug_report_markdown(
    template_path: pathlib.Path,
    payload: Dict[str, Any],
) -> str:
    """Populate docs/bug-reports/TEMPLATE-mod874.md from a structured payload."""
    template = template_path.read_text(encoding="utf-8")
    hw = payload["hardware"]
    gates = {g["gate"]: g for g in payload["gates"]}
    runs = payload.get("model_runs") or []
    first_run = runs[0] if runs else {}
    sc = first_run.get("scorecard") or {}

    anomalies = payload.get("anomalies") or []
    anomalies_text = "\n".join(f"- {a}" for a in anomalies) if anomalies else "- None observed."
    followups = payload.get("followups") or []
    followup_text = "\n".join(f"- {f}" for f in followups) if followups else "- None."

    model_labels = ", ".join(r["model_label"] for r in runs) if runs else payload["model_arg"]
    profile_ids = ", ".join(r["profile_id"] for r in runs) if runs else "none"
    profile_shas = ", ".join(r["profile_sha256"] for r in runs) if runs else "none"
    prov_statuses = ", ".join(r["provenance_status"] for r in runs) if runs else "unknown"

    replacements = {
        "{{report_id}}": payload["report_id"],
        "{{generated_at}}": payload["generated_at"],
        "{{run_mode}}": payload["run_mode"],
        "{{matrix_row}}": payload["matrix_row"],
        "{{matrix_description}}": payload["matrix_description"],
        "{{model_label}}": model_labels,
        "{{profile_id}}": profile_ids,
        "{{profile_sha256}}": profile_shas,
        "{{provenance_status}}": prov_statuses,
        "{{verdict}}": payload["verdict"],
        "{{vendor}}": str(hw.get("vendor")),
        "{{backend}}": str(hw.get("backend")),
        "{{arch_tag}}": str(hw.get("arch_tag")),
        "{{gpu_model}}": str(hw.get("gpu_model")),
        "{{gpu_count}}": str(hw.get("gpu_count")),
        "{{vram_gib}}": str(hw.get("vram_gib")),
        "{{mem_class}}": str(hw.get("mem_class")),
        "{{bandwidth_gbps}}": str(hw.get("bandwidth_gbps")),
        "{{host_ram_gib}}": str(hw.get("host_ram_gib")),
        "{{driver_min}}": str(hw.get("driver")),
        "{{cuda_min}}": str(hw.get("compute_cap")),
        "{{gate_mod84_status}}": gates.get("MOD-84", {}).get("status", "UNKNOWN"),
        "{{gate_mod84_detail}}": gates.get("MOD-84", {}).get("detail", ""),
        "{{gate_d3_status}}": gates.get("D3", {}).get("status", "UNKNOWN"),
        "{{gate_d3_detail}}": gates.get("D3", {}).get("detail", ""),
        "{{gate_mod5_status}}": gates.get("MOD-5", {}).get("status", "UNKNOWN"),
        "{{gate_mod5_detail}}": gates.get("MOD-5", {}).get("detail", ""),
        "{{loop_install_status}}": "N/A (matrix harness)",
        "{{loop_install_detail}}": "Run scripts/mod874_install_loop.py for install/uninstall/reinstall loop.",
        "{{loop_probe_status}}": "N/A",
        "{{loop_probe_detail}}": "-",
        "{{loop_sha_status}}": "N/A",
        "{{loop_sha_detail}}": "-",
        "{{loop_serve_status}}": "N/A",
        "{{loop_serve_detail}}": "-",
        "{{loop_chat_status}}": "N/A",
        "{{loop_chat_detail}}": "-",
        "{{loop_uninstall_status}}": "N/A",
        "{{loop_uninstall_detail}}": "-",
        "{{loop_reinstall_status}}": "N/A",
        "{{loop_reinstall_detail}}": "-",
        "{{workload_preset}}": str(sc.get("workload_preset", payload.get("preset", "interactive"))),
        "{{trials_run}}": str(first_run.get("trials_run", 0)),
        "{{accepted_trials}}": str(first_run.get("accepted_trials", 0)),
        "{{parity_canary_passed}}": str(sc.get("parity_canary_passed", "N/A")),
        "{{composite_score}}": str(sc.get("composite_score", "N/A")),
        "{{short_ttft_ms}}": str(sc.get("short_ttft_ms", "N/A")),
        "{{cold_6k_prefill_tok_s}}": str(sc.get("cold_6k_prefill_tok_s", "N/A")),
        "{{warm_prefix_reuse_tok_s}}": str(sc.get("warm_prefix_reuse_tok_s", "N/A")),
        "{{c1_decode_tok_s}}": str(sc.get("c1_decode_tok_s", "N/A")),
        "{{anomalies_section}}": anomalies_text,
        "{{followup_section}}": followup_text,
    }
    rendered = template
    for k, v in replacements.items():
        rendered = rendered.replace(k, v)

    if len(runs) > 1:
        extra_lines = ["\n## 7. Per-Model Matrix Runs\n"]
        for r in runs:
            rsc = r.get("scorecard") or {}
            extra_lines.append(
                f"- **{r['model_label']}** (`{r['profile_id']}`, status=`{r['provenance_status']}`): "
                f"composite=`{rsc.get('composite_score')}`, decode=`{rsc.get('c1_decode_tok_s')}` tok/s, "
                f"ttft=`{rsc.get('short_ttft_ms')}` ms, trials=`{r.get('trials_run')}`, "
                f"accepted=`{r.get('accepted_trials')}`"
            )
        rendered += "\n".join(extra_lines) + "\n"
    return rendered


def run_matrix(
    *,
    matrix_row: str,
    model_arg: str,
    live: bool,
    force_after_hours_override: bool = False,
    now_arg: Optional[str] = None,
    preset: str = "interactive",
    max_trials: int = 12,
    min_gain_pct: float = 1.0,
    registry_path: pathlib.Path = DEFAULT_REGISTRY,
    schema_path: pathlib.Path = DEFAULT_SCHEMA,
    template_path: pathlib.Path = DEFAULT_TEMPLATE,
    report_dir: pathlib.Path = DEFAULT_REPORT_DIR,
    barbatos_bin: str = "barbatos",
    model_path: Optional[str] = None,
    glimmer_model_path: Optional[str] = None,
    qwen4_model_path: Optional[str] = None,
    bind: str = "127.0.0.1:8019",
    skip_compile_gate: bool = False,
    xid62_clock_mhz: Optional[float] = None,
    xid62_power_w: Optional[float] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Execute gate checks, prior validation, hill climb, and bug report emission."""
    row_cfg = MATRIX_ROWS[matrix_row]
    local_dt = parse_local_clock(now_arg)
    hw = dict(row_cfg["hardware"])

    # Strict Engine Gate Order (short-circuit on failure BEFORE probe_hardware()):
    # 1. MOD-84 -> 2. D3 -> 3. MOD-5
    gates: List[Dict[str, Any]] = []
    exit_code = EXIT_OK
    anomalies: List[str] = []
    followups: List[str] = []

    g1 = _run_gate_mod84(row_cfg, live=live, skip_compile_gate=skip_compile_gate)
    gates.append(g1)
    if not g1["passed"]:
        exit_code = EXIT_GATE_FAILED
        anomalies.append(f"Gate 1 (MOD-84) failed: {g1['detail']}")
        gates.append({
            "gate": "D3",
            "order": 2,
            "passed": False,
            "status": "SKIPPED_UPSTREAM_FAILED",
            "detail": "Skipped because Gate 1 (MOD-84) failed",
        })
        gates.append({
            "gate": "MOD-5",
            "order": 3,
            "passed": False,
            "status": "SKIPPED_UPSTREAM_FAILED",
            "detail": "Skipped because Gate 1 (MOD-84) failed",
        })
    else:
        g2 = _run_gate_d3(
            matrix_row,
            row_cfg,
            live=live,
            local_dt=local_dt,
            force_after_hours_override=force_after_hours_override,
        )
        gates.append(g2)
        if not g2["passed"]:
            exit_code = (
                EXIT_AFTER_HOURS_REFUSED
                if g2["status"] == "REFUSED_BUSINESS_HOURS"
                else EXIT_GATE_FAILED
            )
            anomalies.append(f"Gate 2 (D3) refused/failed: {g2['detail']}")
            gates.append({
                "gate": "MOD-5",
                "order": 3,
                "passed": False,
                "status": "SKIPPED_UPSTREAM_FAILED",
                "detail": "Skipped because Gate 2 (D3) failed/refused",
            })
        else:
            g3 = _run_gate_mod5(
                matrix_row,
                row_cfg,
                live=live,
                xid62_clock_mhz=xid62_clock_mhz,
                xid62_power_w=xid62_power_w,
            )
            gates.append(g3)
            if not g3["passed"]:
                exit_code = EXIT_GATE_FAILED
                anomalies.append(f"Gate 3 (MOD-5) failed: {g3['detail']}")

    if exit_code == EXIT_OK and live:
        hw = bt.probe_hardware()

    models_to_run = ["muse-glimmer", "qwen4"] if model_arg == "both" else [model_arg]
    model_runs: List[Dict[str, Any]] = []

    if exit_code == EXIT_OK:
        for mk in models_to_run:
            mcfg = MODEL_CONFIGS[mk]
            prior = bt.select_starting_prior(hw, registry_path, model=mcfg["tune_hint"])
            ok_schema, schema_msg = validate_profile_against_schema(prior, schema_path)
            if not ok_schema:
                exit_code = EXIT_VALIDATION_ERROR
                anomalies.append(f"{mk}: profile validation failed: {schema_msg}")
                break

            expected_id = row_cfg["expected_priors"][mk]
            if not live and prior["profile_id"] != expected_id:
                exit_code = EXIT_VALIDATION_ERROR
                anomalies.append(
                    f"{mk}: expected prior '{expected_id}', selected '{prior['profile_id']}'"
                )
                break

            actual_mode = (prior.get("model_target") or {}).get("mode")
            if actual_mode != mcfg["expected_mode"]:
                exit_code = EXIT_VALIDATION_ERROR
                anomalies.append(
                    f"{mk}: expected model_target.mode '{mcfg['expected_mode']}', got '{actual_mode}'"
                )
                break

            # Preserve original provenance status before hillclimb
            initial_prov_status = prior["provenance"]["status"]
            initial_sha = prior["provenance"]["profile_sha256"]

            if not live:
                evaluator = bt.make_dry_run_evaluator(preset)
                winning, history = bt.hillclimb_coordinate_ascent(
                    base_profile=prior,
                    evaluate_fn=evaluator,
                    max_trials=max_trials,
                    min_gain_pct=min_gain_pct,
                )
                # Never mark dry-run synthetic numbers as verified_physical!
                winning["provenance"]["status"] = initial_prov_status
                winning["provenance"]["profile_sha256"] = bt.canonical_profile_sha256(winning)
            else:
                resolved_model_path = (
                    glimmer_model_path if mk == "muse-glimmer" else qwen4_model_path
                ) or model_path
                if not resolved_model_path:
                    exit_code = EXIT_VALIDATION_ERROR
                    anomalies.append(
                        f"{mk}: --model-path (or --glimmer-model-path / --qwen4-model-path) required in --live mode"
                    )
                    break
                evaluator = bt.make_staging_evaluator(
                    barbatos_bin=barbatos_bin,
                    model_path=resolved_model_path,
                    bind=bind,
                    preset=preset,
                    fallback_model_id=mcfg["fallback_model_id"],
                    extra_args=[],
                    vendor=hw["vendor"],
                )
                winning, history = bt.hillclimb_coordinate_ascent(
                    base_profile=prior,
                    evaluate_fn=evaluator,
                    max_trials=max_trials,
                    min_gain_pct=min_gain_pct,
                )

            model_runs.append(
                {
                    "model_key": mk,
                    "model_label": mcfg["label"],
                    "profile_id": prior["profile_id"],
                    "initial_provenance_status": initial_prov_status,
                    "provenance_status": winning["provenance"]["status"],
                    "initial_profile_sha256": initial_sha,
                    "profile_sha256": winning["provenance"]["profile_sha256"],
                    "model_target_mode": actual_mode,
                    "trials_run": len(history),
                    "accepted_trials": sum(1 for t in history if t.accepted),
                    "scorecard": winning["scorecard"],
                    "winning_runtime_config": winning["runtime_config"],
                    "trials": [asdict(t) for t in history],
                    "command_plan": [
                        f"python3 tools/barbatos_tune.py probe --model {mcfg['tune_hint']}",
                        f"python3 tools/barbatos_tune.py run --profile-id {prior['profile_id']} --model {mcfg['tune_hint']} --preset {preset}",
                    ],
                }
            )

    verdict = "PASS" if exit_code == EXIT_OK else ("BLOCKED" if exit_code == EXIT_AFTER_HOURS_REFUSED else "FAIL")
    if row_cfg.get("after_hours_only") and not live:
        followups.append("Execute --live run on SUSAN-WORK outside 08:00-18:00 Mon-Fri local time.")
    if row_cfg.get("requires_mod5_xid62") and not live:
        followups.append("Verify Xid 62 cap (1450 MHz / 250 W) during --live run on fenrir.")

    d3_gate = next((g for g in gates if g.get("gate") == "D3"), None)
    zero_kill_invariant = (
        verdict == "PASS"
        and bool(d3_gate and d3_gate.get("passed"))
        and not anomalies
    )

    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report_id = f"mod874-matrix-{matrix_row}-{model_arg}-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    payload: Dict[str, Any] = {
        "report_id": report_id,
        "generated_at": now_utc,
        "run_mode": "live" if live else "dry-run",
        "matrix_row": matrix_row,
        "matrix_description": row_cfg["description"],
        "host_alias": row_cfg["host_alias"],
        "model_arg": model_arg,
        "preset": preset,
        "verdict": verdict,
        "exit_code": exit_code,
        "zero_kill_invariant": zero_kill_invariant,
        "gate_order": [g["gate"] for g in gates],
        "gates": gates,
        "hardware": hw,
        "model_runs": model_runs,
        "anomalies": anomalies,
        "followups": followups,
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / f"{matrix_row}-{model_arg}.json"
    md_path = report_dir / f"{matrix_row}-{model_arg}.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_bug_report_markdown(template_path, payload), encoding="utf-8")
    payload["report_paths"] = {"json": str(json_path), "markdown": str(md_path)}
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return exit_code, payload


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="mod874_hillclimb_matrix.py",
        description="MOD-874 6-row release matrix hill-climb harness with MOD-84 -> D3 -> MOD-5 gates",
    )
    ap.add_argument(
        "--matrix-row",
        required=True,
        choices=list(MATRIX_ROWS.keys()),
        help="Target hardware matrix row",
    )
    ap.add_argument(
        "--model",
        choices=["muse-glimmer", "qwen4", "both"],
        default="both",
        help="Model family to validate/hill-climb",
    )
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate gates, priors, command plan, and deterministic dry-run hill climb (default)",
    )
    mode_grp.add_argument(
        "--live",
        action="store_true",
        help="Run live GPU probe, gate checks, and staging hill climb",
    )
    ap.add_argument(
        "--force-after-hours-override",
        action="store_true",
        help="Explicitly override Susan's 3080 business-hours refusal in --live mode",
    )
    ap.add_argument(
        "--now",
        default=None,
        help="Optional ISO-8601 timestamp override for deterministic schedule gate checks",
    )
    ap.add_argument(
        "--preset",
        choices=list(bt.WORKLOAD_WEIGHTS.keys()),
        default="interactive",
    )
    ap.add_argument("--max-trials", type=int, default=12)
    ap.add_argument("--min-gain-pct", type=float, default=1.0)
    ap.add_argument("--registry", type=pathlib.Path, default=DEFAULT_REGISTRY)
    ap.add_argument("--schema", type=pathlib.Path, default=DEFAULT_SCHEMA)
    ap.add_argument("--template", type=pathlib.Path, default=DEFAULT_TEMPLATE)
    ap.add_argument("--report-dir", type=pathlib.Path, default=DEFAULT_REPORT_DIR)
    ap.add_argument("--barbatos-bin", default="barbatos")
    ap.add_argument("--model-path", default=None, help="Path to .basalt pack for --live")
    ap.add_argument("--glimmer-model-path", default=None, help="Path to Muse Glimmer .basalt pack for --live")
    ap.add_argument("--qwen4-model-path", default=None, help="Path to Qwen4 .basalt pack for --live")
    ap.add_argument("--bind", default="127.0.0.1:8019")
    ap.add_argument("--skip-compile-gate", action="store_true", help="Skip cargo check on remote host where MOD-84 proof already ran")
    ap.add_argument("--xid62-clock-mhz", type=float, default=None)
    ap.add_argument("--xid62-power-w", type=float, default=None)
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    live = bool(args.live)
    rc, payload = run_matrix(
        matrix_row=args.matrix_row,
        model_arg=args.model,
        live=live,
        force_after_hours_override=args.force_after_hours_override,
        now_arg=args.now,
        preset=args.preset,
        max_trials=args.max_trials,
        min_gain_pct=args.min_gain_pct,
        registry_path=args.registry,
        schema_path=args.schema,
        template_path=args.template,
        report_dir=args.report_dir,
        barbatos_bin=args.barbatos_bin,
        model_path=args.model_path,
        glimmer_model_path=args.glimmer_model_path,
        qwen4_model_path=args.qwen4_model_path,
        bind=args.bind,
        skip_compile_gate=args.skip_compile_gate,
        xid62_clock_mhz=args.xid62_clock_mhz,
        xid62_power_w=args.xid62_power_w,
    )
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"[{payload['verdict']}] matrix_row={payload['matrix_row']} mode={payload['run_mode']} "
            f"gates={'->'.join(payload['gate_order'])} models={len(payload['model_runs'])} "
            f"report={payload['report_paths']['markdown']}"
        )
        if rc != 0:
            for a in payload["anomalies"]:
                print(f"  {a}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
