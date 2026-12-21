#!/usr/bin/env python3
"""
barbatos-tune — Deterministic, model-free hardware hillclimber for Barbatos.

Layer 1: Probes local GPU / RAM / PCIe topology and picks the best starting prior
         from initial-priors.v1.json (exact match or nearest neighbor).
Layer 2: Runs bounded coordinate ascent (discrete knobs) + 1D local refinement
         (continuous DFlash2 thresholds) with hard safety gates (VRAM headroom,
         NVML temperature, and a 3-prompt greedy parity canary).
Layer 3: Emits a hash-pinned verified profile JSON, anonymized receipt JSON,
         and MOD-19 TurboFit ceiling contract JSON.

Zero LLM calls are made to guide the search. Pure deterministic measurement.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import platform
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. Hardware Probe (NVML via nvidia-smi + host RAM)
# ---------------------------------------------------------------------------

def probe_hardware() -> Dict[str, Any]:
    """Detect local GPU(s), VRAM, driver, PCIe gen, and host RAM."""
    hw: Dict[str, Any] = {
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
        "vendor": "cpu",
        "backend": "cpu",
        "arch_tag": "cpu",
        "gpu_model": "CPU",
        "gpu_count": 0,
        "mem_class": "cpu",
        "vram_gib": 0.0,
        "free_vram_gib": 0.0,
        "bandwidth_gbps": 50.0,
        "interconnect": "single",
        "host_ram_gib": _probe_host_ram_gib(),
        "driver": None,
        "compute_cap": None,
        "temp_c": 0.0,
    }

    # Try NVIDIA via nvidia-smi
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap,pcie.link.gen.current,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            parts = [p.strip() for p in lines[0].split(",")]
            name = parts[0]
            vram_mib = float(parts[1])
            free_mib = float(parts[2])
            driver = parts[3]
            cc = parts[4]
            pcie_gen = parts[5]
            temp_c = float(parts[6]) if parts[6].replace(".", "", 1).isdigit() else 0.0

            sm_tag = "sm_" + cc.replace(".", "")
            gpu_count = len(lines)
            total_vram_gib = round((vram_mib * gpu_count) / 1024.0, 1)
            free_vram_gib = round((free_mib * gpu_count) / 1024.0, 1)
            mem_class = "unified" if "GB10" in name.upper() or "SPARK" in name.upper() else "dedicated"
            bw = _estimate_nvidia_bw(name, sm_tag) * gpu_count

            hw.update({
                "vendor": "nvidia",
                "backend": "barbatos-cuda",
                "arch_tag": sm_tag,
                "gpu_model": name,
                "gpu_count": gpu_count,
                "mem_class": mem_class,
                "vram_gib": total_vram_gib,
                "free_vram_gib": free_vram_gib,
                "bandwidth_gbps": bw,
                "interconnect": "unified_fabric" if mem_class == "unified" else f"pcie{pcie_gen}",
                "driver": driver,
                "compute_cap": cc,
                "temp_c": temp_c,
            })
            return hw
    except Exception:
        pass

    # macOS Apple Silicon probe (sysctl + vm_stat)
    if hw["os"] == "darwin" and hw["arch"] == "arm64":
        chip_model = _probe_macos_chip_model()
        arch_tag = _infer_apple_arch_tag(chip_model)
        bw = _estimate_apple_bw(chip_model)
        total_ram = hw["host_ram_gib"]
        wired_limit = _probe_macos_wired_limit_gib()
        gpu_vram = round(min(total_ram, wired_limit), 1) if wired_limit else total_ram
        free_ram = _probe_macos_free_ram_gib()
        free_vram = round(min(free_ram, gpu_vram), 1) if free_ram > 0 else round(gpu_vram * 0.75, 1)
        hw.update({
            "vendor": "apple",
            "backend": "barbatos-metal",
            "arch_tag": arch_tag,
            "gpu_model": chip_model,
            "gpu_count": 1,
            "mem_class": "unified",
            "vram_gib": total_ram,
            "free_vram_gib": free_vram,
            "bandwidth_gbps": bw,
            "interconnect": "unified_fabric",
        })
    return hw


def _probe_host_ram_gib() -> float:
    if platform.system().lower() == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            if out.isdigit():
                return round(int(out) / (1024.0 ** 3), 1)
        except Exception:
            pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return 32.0


def _probe_macos_chip_model() -> str:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return "Apple Silicon Unified"


def _infer_apple_arch_tag(chip_model: str) -> str:
    n = chip_model.upper()
    for gen in ("M5", "M4", "M3", "M2", "M1"):
        if gen in n:
            return f"apple_{gen.lower()}"
    return "apple_m4"


def _estimate_apple_bw(chip_model: str) -> float:
    n = chip_model.upper()
    if "M4 ULTRA" in n:
        return 819.0
    if "M4 MAX" in n:
        return 546.0
    if "M4 PRO" in n:
        return 273.0
    if "M4" in n:
        return 120.0
    if "M3 ULTRA" in n:
        return 800.0
    if "M3 MAX" in n:
        return 400.0
    if "M3 PRO" in n:
        return 150.0
    if "M3" in n:
        return 100.0
    if "M2 ULTRA" in n or "M1 ULTRA" in n:
        return 800.0
    if "M2 MAX" in n or "M1 MAX" in n:
        return 400.0
    if "M2 PRO" in n or "M1 PRO" in n:
        return 200.0
    if "M2" in n:
        return 100.0
    if "M1" in n:
        return 68.0
    return 273.0


def _probe_macos_wired_limit_gib() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "iogpu.wired_limit_mb"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out.isdigit() and int(out) > 0:
            return round(int(out) / 1024.0, 2)
    except Exception:
        pass
    return None


def _probe_macos_free_ram_gib() -> float:
    """Return available (free + inactive + speculative + purgeable) unified RAM on macOS."""
    try:
        out = subprocess.check_output(
            ["vm_stat"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        page_size = 16384
        pages = 0
        for line in out.splitlines():
            if "page size of" in line:
                parts = line.split("page size of", 1)[1].split()
                if parts and parts[0].isdigit():
                    page_size = int(parts[0])
            elif line.startswith((
                "Pages free:",
                "Pages inactive:",
                "Pages speculative:",
                "Pages purgeable:",
            )):
                val = line.split(":", 1)[1].strip().rstrip(".")
                if val.isdigit():
                    pages += int(val)
        if pages > 0:
            return round((pages * page_size) / (1024.0 ** 3), 2)
    except Exception:
        pass
    return 0.0


def _estimate_nvidia_bw(name: str, sm_tag: str) -> float:
    n = name.upper()
    if "PRO 6000" in n or "5090" in n:
        return 1792.0
    if "5080" in n:
        return 960.0
    if "5070 TI" in n:
        return 896.0
    if "4090" in n:
        return 1008.0
    if "3090" in n:
        return 936.0
    if "3080" in n:
        return 760.0
    if "3060 TI" in n:
        return 448.0
    if "3060" in n:
        return 360.0
    if "GB10" in n or "SPARK" in n:
        return 273.0
    if sm_tag == "sm_120":
        return 1200.0
    if sm_tag == "sm_89":
        return 750.0
    return 600.0


def read_gpu_telemetry() -> Tuple[float, float]:
    """Return (free_vram_gib, max_temp_c) from nvidia-smi or macOS unified memory."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        frees, temps = [], []
        for ln in out.splitlines():
            a, b = [x.strip() for x in ln.split(",")]
            frees.append(float(a) / 1024.0)
            temps.append(float(b))
        return (sum(frees), max(temps))
    except Exception:
        if platform.system().lower() == "darwin" and platform.machine().lower() == "arm64":
            return (_probe_macos_free_ram_gib(), 0.0)
        return (0.0, 0.0)


# ---------------------------------------------------------------------------
# 2. Layer 1 Prior Lookup (Exact, Explicit Override, or Nearest Neighbor)
# ---------------------------------------------------------------------------

STATUS_RANK = {"verified_physical": 0, "verified_community": 1, "estimated_prior": 2}


def select_starting_prior(
    hw: Dict[str, Any],
    registry_path: pathlib.Path,
    model: Optional[str] = None,
    profile_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Select the best starting prior from initial-priors.v1.json.

    Selection order:
      1. If `profile_id` is explicitly provided, select that exact profile.
      2. Filter to vendor + mem_class + VRAM fit.
      3. Rank by model affinity (e.g. `qwen4` on >=80 GiB selects `single_qwen4` /
         `qwen4` profile cleanly), exact GPU model/count, arch_tag, bandwidth
         proximity, and provenance status.
    """
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    profiles: List[Dict[str, Any]] = reg["profiles"]

    if profile_id:
        for p in profiles:
            if p["profile_id"] == profile_id:
                return copy.deepcopy(p)
        available = ", ".join(p["profile_id"] for p in profiles)
        raise ValueError(f"Profile ID '{profile_id}' not found in {registry_path}. Available: {available}")

    model_l = (model or "").lower()
    wants_qwen4 = "qwen4" in model_l
    wants_inkling = "inkling" in model_l
    wants_glimmer = "glimmer" in model_l or "muse" in model_l

    # Filter by vendor + mem_class + VRAM fit
    fitting = []
    for p in profiles:
        fp = p["hardware_fingerprint"]
        se = p["safety_envelope"]
        if fp["vendor"] != hw["vendor"]:
            continue
        if fp["mem_class"] != hw["mem_class"]:
            continue
        needed = se["estimated_vram_gib"] + se["min_free_vram_gib"]
        if needed <= hw["vram_gib"] + 0.5:
            fitting.append(p)

    if not fitting:
        # Fallback to lowest-VRAM profile for the vendor
        fitting = [p for p in profiles if p["hardware_fingerprint"]["vendor"] == hw["vendor"]] or profiles

    def _model_affinity(p: Dict[str, Any]) -> int:
        pid_l = p["profile_id"].lower()
        mt = p.get("model_target", {})
        mode_l = str(mt.get("mode", "")).lower()
        primary_l = str(mt.get("primary_model", "")).lower()

        if wants_qwen4:
            if hw["vram_gib"] >= 80.0 and ("qwen4" in pid_l or mode_l == "single_qwen4"):
                return 0
            if "qwen4" in pid_l or mode_l == "single_qwen4" or "qwen4" in primary_l:
                return 0
            return 1
        if wants_glimmer:
            if "glimmer" in pid_l or mode_l == "single_glimmer" or "glimmer" in primary_l:
                return 0
            return 1
        if wants_inkling:
            if "inkling" in pid_l or "inkling" in primary_l or mode_l == "twin_reactor":
                return 0
            return 1
        return 0

    def rank_key(p: Dict[str, Any]) -> Tuple[int, int, int, float, int]:
        fp = p["hardware_fingerprint"]
        model_rank = _model_affinity(p)
        fp_m = fp["gpu_model"].lower()
        hw_m = hw["gpu_model"].lower()
        model_match = bool(hw_m) and (fp_m in hw_m or hw_m in fp_m)
        exact_model = 0 if model_match and fp["gpu_count"] == hw["gpu_count"] else 1
        exact_arch = 0 if fp["arch_tag"] == hw["arch_tag"] else 1
        bw_diff = abs(float(fp["bandwidth_gbps"]) - float(hw["bandwidth_gbps"]))
        prov_rank = STATUS_RANK.get(p["provenance"]["status"], 3)
        return (model_rank, exact_model, exact_arch, bw_diff, prov_rank)

    fitting.sort(key=rank_key)
    return copy.deepcopy(fitting[0])


# ---------------------------------------------------------------------------
# 3. Micro-Scorecard & 3-Prompt Deterministic Parity Canary
# ---------------------------------------------------------------------------

PARITY_CANARY_PROMPTS = [
    ("Compute 17 * 23 + 19. Reply with ONLY the integer.", "410"),
    ("What is the capital of France? Reply with ONE word.", "Paris"),
    ("In Python, what does len('barbatos') evaluate to? Reply with ONLY the integer.", "8"),
]

WORKLOAD_WEIGHTS = {
    "interactive": {"decode": 0.45, "prefill": 0.25, "ttft": 0.20, "c4": 0.10},
    "coding": {"decode": 0.35, "prefill": 0.40, "ttft": 0.15, "c4": 0.10},
    "office_multiuser": {"decode": 0.25, "prefill": 0.20, "ttft": 0.15, "c4": 0.40},
}


@dataclass
class CompletionResult:
    content: str
    reasoning_content: str
    finish_reason: str
    elapsed_sec: float
    completion_tokens: int
    prompt_tokens: int
    cached_tokens: int
    barbatos_decode_tps: Optional[float]


def _chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 64,
    timeout: int = 60,
    disable_thinking: bool = False,
) -> CompletionResult:
    """Send a greedy chat completion; capture content, reasoning_content, and server metrics."""
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_effort"] = "none"

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = max(time.perf_counter() - t0, 1e-6)

    choice = data["choices"][0]
    message = choice.get("message") or {}
    content = (message.get("content") or "").strip()
    reasoning = (message.get("reasoning_content") or "").strip()
    finish_reason = str(choice.get("finish_reason") or "")

    usage = data.get("usage") or {}
    toks = int(usage.get("completion_tokens", max(1, len(content.split()))))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    raw_tps = usage.get("barbatos_decode_tps")
    server_tps = float(raw_tps) if isinstance(raw_tps, (int, float)) and raw_tps > 0 else None

    return CompletionResult(
        content=content,
        reasoning_content=reasoning,
        finish_reason=finish_reason,
        elapsed_sec=dt,
        completion_tokens=toks,
        prompt_tokens=prompt_toks,
        cached_tokens=cached_toks,
        barbatos_decode_tps=server_tps,
    )


def run_parity_canary(base_url: str, model: str, max_tokens: int = 256) -> Tuple[bool, List[str]]:
    """Run 3 deterministic greedy parity prompts.

    Handles thinking/reasoning models (e.g. Qwen4) by requesting non-thinking
    mode (`chat_template_kwargs.enable_thinking=False`, `reasoning_effort='none'`)
    and allowing up to `max_tokens=256` if reasoning tokens are still emitted.
    Fails clearly if `content` is empty and `finish_reason == 'length'`.
    """
    errors: List[str] = []
    for prompt, expected in PARITY_CANARY_PROMPTS:
        try:
            res = _chat_completion(
                base_url,
                model,
                prompt,
                max_tokens=max_tokens,
                timeout=120,
                disable_thinking=True,
            )
            if not res.content and res.finish_reason == "length":
                errors.append(
                    f"prompt '{prompt[:36]}...' truncated before final answer "
                    f"(finish_reason=length, content empty, reasoning_chars={len(res.reasoning_content)})"
                )
            elif expected.lower() not in res.content.lower():
                errors.append(
                    f"expected '{expected}', got content='{res.content[:80]}' "
                    f"(finish_reason={res.finish_reason})"
                )
        except Exception as exc:
            errors.append(f"canary request failed: {exc}")
    return (len(errors) == 0, errors)


def run_micro_scorecard(base_url: str, model: str, preset: str) -> Dict[str, Any]:
    """Fast ~20-45s deterministic scorecard against a live Barbatos endpoint."""
    # 1. Short TTFT
    res_short = _chat_completion(
        base_url,
        model,
        "Say OK.",
        max_tokens=16,
        timeout=45,
        disable_thinking=True,
    )
    short_ttft_ms = round(res_short.elapsed_sec * 1000.0, 1)

    # 2. C1 Decode (capture both wall-clock tok/s and server-reported barbatos_decode_tps)
    res_dec = _chat_completion(
        base_url,
        model,
        "Write a concise 120-word technical explanation of paged KV caching in GPU inference.",
        max_tokens=160,
        timeout=180,
        disable_thinking=True,
    )
    c1_decode_wall_tok_s = round(res_dec.completion_tokens / res_dec.elapsed_sec, 1)
    c1_decode_server_tok_s = (
        round(res_dec.barbatos_decode_tps, 1) if res_dec.barbatos_decode_tps is not None else None
    )
    # Prefer server-reported barbatos_decode_tps when present; always report both
    c1_decode_tok_s = c1_decode_server_tok_s if c1_decode_server_tok_s is not None else c1_decode_wall_tok_s

    # 3. Cold ~3K-token prefill
    filler = " ".join(f"shard_{i:04d}: checksum=0x{i*2654435761 & 0xffffffff:08x} ok." for i in range(420))
    prefill_prompt = filler + "\nReply with ONLY the word DONE."
    res_pf = _chat_completion(
        base_url,
        model,
        prefill_prompt,
        max_tokens=16,
        timeout=420,
        disable_thinking=True,
    )
    prompt_toks = float(res_pf.prompt_tokens) if res_pf.prompt_tokens > 0 else 3000.0
    cold_prefill_tok_s = round(prompt_toks / max(res_pf.elapsed_sec, 1e-4), 1)

    # 4. Warm prefix reuse (repeat identical prompt)
    res_warm = _chat_completion(
        base_url,
        model,
        prefill_prompt,
        max_tokens=16,
        timeout=120,
        disable_thinking=True,
    )
    warm_prompt_toks = float(res_warm.prompt_tokens) if res_warm.prompt_tokens > 0 else prompt_toks
    warm_reuse_tok_s = round(warm_prompt_toks / max(res_warm.elapsed_sec, 1e-4), 1)

    # Scalar objective (higher is better)
    w = WORKLOAD_WEIGHTS[preset]
    score = (
        w["decode"] * (c1_decode_tok_s / 250.0)
        + w["prefill"] * (cold_prefill_tok_s / 5000.0)
        + w["ttft"] * (100.0 / max(short_ttft_ms, 10.0))
        + w["c4"] * (warm_reuse_tok_s / 50000.0)
    )
    return {
        "workload_preset": preset,
        "short_ttft_ms": short_ttft_ms,
        "cold_6k_prefill_tok_s": cold_prefill_tok_s,
        "warm_prefix_reuse_tok_s": warm_reuse_tok_s,
        "c1_decode_tok_s": c1_decode_tok_s,
        "c1_decode_wall_tok_s": c1_decode_wall_tok_s,
        "barbatos_decode_tps": c1_decode_server_tok_s,
        "prefill_prompt_tokens": int(prompt_toks),
        "warm_cached_tokens": res_warm.cached_tokens,
        "composite_score": round(score, 4),
    }


# ---------------------------------------------------------------------------
# 4. Deterministic Coordinate Ascent + Continuous Refinement
# ---------------------------------------------------------------------------

DISCRETE_SEARCH_SPACE: Dict[str, List[Any]] = {
    "qsa_split_k": [8, 16, 32],
    "moe_m_tile": [32, 64, 128],
    "prefill_chunk_rows": [512, 1024, 2048],
    "dflash2_verify_block": [4, 6, 8, 12],
    "dflash2_enabled": [True, False],
}

# Ultra V2 Blackwell knobs supported by `profile.rs` `RuntimeConfig` and `runtime_config.rs`.
ULTRA_V2_DISCRETE_SEARCH_SPACE: Dict[str, List[Any]] = {
    "ple_vram": [True, False],
    "gdn_state_fp16": [True, False],
    "nvfp4_dense": [False, True],
    "batch64": [False, True],
    "tree_spec": ["off", "sampled"],
    "prewarm_graphs": [True, False],
    "prefix_pool_max": [0, 16, 32],
}

CONTINUOUS_KNOBS: Dict[str, Tuple[float, float, float]] = {
    # knob: (min, max, step)
    "dflash2_draft_conf": (0.40, 0.75, 0.05),
    "dflash2_batch_conf": (0.55, 0.85, 0.05),
}


def canonical_profile_sha256(profile: Dict[str, Any]) -> str:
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


@dataclass
class TrialResult:
    knob: str
    value: Any
    accepted: bool
    reason: str
    score: float
    metrics: Dict[str, Any] = field(default_factory=dict)


def hillclimb_coordinate_ascent(
    base_profile: Dict[str, Any],
    evaluate_fn: Callable[[Dict[str, Any]], Tuple[bool, str, Dict[str, Any]]],
    max_trials: int = 12,
    min_gain_pct: float = 1.0,
) -> Tuple[Dict[str, Any], List[TrialResult]]:
    """
    Model-free coordinate ascent starting from the Layer 1 prior.
    Stops early if max_trials is reached or candidates fail safety/parity gates.
    """
    best = copy.deepcopy(base_profile)
    history: List[TrialResult] = []

    ok, reason, base_metrics = evaluate_fn(best)
    if not ok:
        raise RuntimeError(f"Starting prior failed safety/parity gate: {reason}")
    best_score = base_metrics["composite_score"]
    best["scorecard"].update(base_metrics)
    best["scorecard"]["parity_canary_passed"] = True
    history.append(TrialResult("baseline", "prior", True, "ok", best_score, base_metrics))

    trials_used = 1
    rc = best["runtime_config"]

    # Phase A: Discrete coordinate ascent
    for knob, candidates in DISCRETE_SEARCH_SPACE.items():
        if trials_used >= max_trials:
            break
        current_val = rc.get(knob)
        for val in candidates:
            if val == current_val or trials_used >= max_trials:
                continue
            cand = copy.deepcopy(best)
            cand["runtime_config"][knob] = val
            ok, reason, metrics = evaluate_fn(cand)
            trials_used += 1
            score = metrics.get("composite_score", 0.0) if ok else 0.0
            gain_pct = ((score - best_score) / max(best_score, 1e-6)) * 100.0
            if ok and gain_pct >= min_gain_pct:
                best = cand
                rc = best["runtime_config"]
                best_score = score
                best["scorecard"].update(metrics)
                best["scorecard"]["parity_canary_passed"] = True
                history.append(TrialResult(knob, val, True, f"+{gain_pct:.2f}%", score, metrics))
                current_val = val
            else:
                history.append(TrialResult(knob, val, False, reason if not ok else f"{gain_pct:+.2f}%", score, metrics))

    # Phase B: Local 1D refinement for continuous DFlash2 thresholds (if DFlash2 enabled)
    if rc.get("dflash2_enabled"):
        for knob, (lo, hi, step) in CONTINUOUS_KNOBS.items():
            if trials_used >= max_trials:
                break
            cur = float(rc.get(knob) or 0.55)
            for delta in (-step, step):
                nxt = round(cur + delta, 3)
                if nxt < lo or nxt > hi or trials_used >= max_trials:
                    continue
                cand = copy.deepcopy(best)
                cand["runtime_config"][knob] = nxt
                ok, reason, metrics = evaluate_fn(cand)
                trials_used += 1
                score = metrics.get("composite_score", 0.0) if ok else 0.0
                gain_pct = ((score - best_score) / max(best_score, 1e-6)) * 100.0
                if ok and gain_pct >= min_gain_pct:
                    best = cand
                    rc = best["runtime_config"]
                    best_score = score
                    best["scorecard"].update(metrics)
                    history.append(TrialResult(knob, nxt, True, f"+{gain_pct:.2f}%", score, metrics))
                    break
                else:
                    history.append(TrialResult(knob, nxt, False, reason if not ok else f"{gain_pct:+.2f}%", score, metrics))

    best["provenance"]["status"] = "verified_physical"
    best["provenance"]["recorded_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    best["provenance"]["profile_sha256"] = canonical_profile_sha256(best)
    return best, history


# ---------------------------------------------------------------------------
# 5. Staging Evaluator (Real Barbatos Lifecycle + Deterministic Dry-Run Mock)
# ---------------------------------------------------------------------------

def _wait_for_server_ready(
    base_url: str,
    proc: subprocess.Popen,
    timeout_sec: int = 180,
) -> Tuple[bool, str, Optional[str]]:
    """Poll /v1/models until the staging barbatos serve instance is ready."""
    deadline = time.monotonic() + timeout_sec
    url = f"{base_url.rstrip('/')}/v1/models"
    last_err = "timed out waiting for /v1/models"

    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            stderr_tail = ""
            if proc.stderr is not None:
                try:
                    stderr_tail = proc.stderr.read()[-800:]
                except Exception:
                    pass
            return False, f"staging server exited prematurely (rc={rc}): {stderr_tail.strip()}", None

        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    body = json.loads(resp.read().decode("utf-8"))
                    models = body.get("data") or []
                    served_id = models[0]["id"] if models and isinstance(models[0], dict) and "id" in models[0] else None
                    return True, "ok", served_id
        except Exception as exc:
            last_err = str(exc)

        time.sleep(1.0)

    return False, f"readiness timeout ({timeout_sec}s): {last_err}", None


def _terminate_process(proc: subprocess.Popen, grace_sec: float = 15.0) -> None:
    """Cleanly terminate a staging process: SIGTERM -> wait -> SIGKILL."""
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=grace_sec)
        return
    except subprocess.TimeoutExpired:
        pass
    except Exception:
        pass

    try:
        proc.kill()
        proc.wait(timeout=5.0)
    except Exception:
        pass


def make_staging_evaluator(
    barbatos_bin: str,
    model_path: str,
    bind: str,
    preset: str,
    fallback_model_id: str,
    extra_args: List[str],
    ready_timeout: int = 180,
    vendor: str = "nvidia",
) -> Callable[[Dict[str, Any]], Tuple[bool, str, Dict[str, Any]]]:
    """Create a real staging evaluator that spawns `barbatos serve --profile <tmp.json>`."""
    base_url = f"http://{bind}"

    def _evaluate(candidate: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
        tmp_path: Optional[pathlib.Path] = None
        proc: Optional[subprocess.Popen] = None
        try:
            # Re-sign candidate's canonical SHA-256 after mutating runtime_config
            # so `barbatos serve --profile` validates the mutated candidate cleanly.
            candidate_copy = copy.deepcopy(candidate)
            candidate_copy.setdefault("provenance", {})["profile_sha256"] = canonical_profile_sha256(candidate_copy)
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".json",
                prefix="barbatos-tune-profile-",
                delete=False,
                encoding="utf-8",
            ) as tf:
                json.dump(candidate_copy, tf, indent=2)
                tmp_path = pathlib.Path(tf.name)

            cmd = [
                barbatos_bin,
                "serve",
                "--model",
                model_path,
                "--bind",
                bind,
                "--profile",
                str(tmp_path),
                *extra_args,
            ]
            env = os.environ.copy()
            for k, v in (candidate.get("runtime_config", {}).get("extra_env") or {}).items():
                env[str(k)] = str(v)

            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )

            ready, reason, served_model = _wait_for_server_ready(base_url, proc, timeout_sec=ready_timeout)
            if not ready:
                return False, reason, {}

            # NVML safety gates (free VRAM & temperature)
            se = candidate.get("safety_envelope") or {}
            min_free_gib = float(se.get("min_free_vram_gib", 4.0))
            max_temp_c = float(se.get("max_temp_c", 85.0))
            free_gib, temp_c = read_gpu_telemetry()
            if vendor == "nvidia":
                if temp_c > max_temp_c:
                    return False, f"safety gate: GPU temp {temp_c:.1f}C > {max_temp_c:.1f}C", {}
                if free_gib > 0.0 and free_gib < min_free_gib:
                    return False, f"safety gate: free VRAM {free_gib:.2f} GiB < {min_free_gib:.2f} GiB", {}

            model_id = served_model or fallback_model_id
            ok_canary, errs = run_parity_canary(base_url, model_id)
            if not ok_canary:
                return False, f"parity canary failed: {'; '.join(errs)}", {}

            metrics = run_micro_scorecard(base_url, model_id, preset)
            metrics["free_vram_gib"] = round(free_gib, 2)
            metrics["gpu_temp_c"] = temp_c
            return True, "ok", metrics
        finally:
            if proc is not None:
                _terminate_process(proc)
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass

    return _evaluate


def make_dry_run_evaluator(preset: str) -> Callable[[Dict[str, Any]], Tuple[bool, str, Dict[str, Any]]]:
    """Deterministic mock evaluator for CI/unit testing without touching a live GPU."""

    def _evaluate(candidate: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
        rc = candidate.get("runtime_config") or {}
        qsa = int(rc.get("qsa_split_k") or 16)
        moe = int(rc.get("moe_m_tile") or 64)
        chunk = int(rc.get("prefill_chunk_rows") or 1024)
        dflash_on = bool(rc.get("dflash2_enabled", True))
        vblock = int(rc.get("dflash2_verify_block") or 8)
        dconf = float(rc.get("dflash2_draft_conf") or 0.55)
        bconf = float(rc.get("dflash2_batch_conf") or 0.70)

        # Deterministic synthetic response surface with a clear optimum
        qsa_bonus = {8: -6.0, 16: 4.0, 32: 12.0}.get(qsa, 0.0)
        moe_bonus = {32: -4.0, 64: 6.0, 128: 14.0}.get(moe, 0.0)
        chunk_pf = {512: 6400.0, 1024: 8800.0, 2048: 11200.0}.get(chunk, 8000.0)
        dflash_bonus = 48.0 if dflash_on else -35.0
        vblock_bonus = {4: -8.0, 6: 6.0, 8: 10.0, 12: 2.0}.get(vblock, 0.0) if dflash_on else 0.0
        conf_penalty = (abs(dconf - 0.50) * 60.0 + abs(bconf - 0.65) * 40.0) if dflash_on else 0.0

        c1_decode_server = round(max(40.0, 180.0 + qsa_bonus + moe_bonus + dflash_bonus + vblock_bonus - conf_penalty), 1)
        c1_decode_wall = round(c1_decode_server * 0.94, 1)
        short_ttft_ms = round(max(18.0, 58.0 - (0.3 * moe_bonus) - (6.0 if dflash_on else 0.0)), 1)
        cold_pf = round(chunk_pf + (moe * 3.0), 1)
        warm_pf = round(cold_pf * 8.5, 1)

        w = WORKLOAD_WEIGHTS[preset]
        score = (
            w["decode"] * (c1_decode_server / 250.0)
            + w["prefill"] * (cold_pf / 5000.0)
            + w["ttft"] * (100.0 / max(short_ttft_ms, 10.0))
            + w["c4"] * (warm_pf / 50000.0)
        )
        metrics = {
            "workload_preset": preset,
            "short_ttft_ms": short_ttft_ms,
            "cold_6k_prefill_tok_s": cold_pf,
            "warm_prefix_reuse_tok_s": warm_pf,
            "c1_decode_tok_s": c1_decode_server,
            "c1_decode_wall_tok_s": c1_decode_wall,
            "barbatos_decode_tps": c1_decode_server,
            "composite_score": round(score, 4),
            "dry_run": True,
        }
        return True, "ok", metrics

    return _evaluate


# ---------------------------------------------------------------------------
# 6. MOD-19 TurboFit Ceiling Contract
# ---------------------------------------------------------------------------

def build_turbofit_ceiling(hw: Dict[str, Any], prior: Dict[str, Any]) -> Dict[str, Any]:
    """Build the TurboFit-compatible ceiling JSON snippet for MOD-19 installer integration."""
    se = prior["safety_envelope"]
    rc = prior["runtime_config"]
    total_vram = float(hw.get("vram_gib", 0.0))
    est_vram = float(se.get("estimated_vram_gib", 0.0))
    min_free = float(se.get("min_free_vram_gib", 0.0))
    headroom = round(max(0.0, total_vram - est_vram), 2)

    return {
        "schema_version": "1.0.0",
        "contract": "mod-19/turbofit-ceiling",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "detected_hardware": {
            "vendor": hw["vendor"],
            "backend": hw["backend"],
            "arch_tag": hw["arch_tag"],
            "gpu_model": hw["gpu_model"],
            "gpu_count": hw["gpu_count"],
            "mem_class": hw["mem_class"],
            "vram_gib": total_vram,
            "host_ram_gib": hw["host_ram_gib"],
        },
        "ceiling_profile": {
            "profile_id": prior["profile_id"],
            "profile_sha256": canonical_profile_sha256(prior),
            "provenance_status": prior["provenance"]["status"],
            "turbofit_ceiling_tier": se.get("turbofit_ceiling_tier"),
            "model_target": prior["model_target"],
        },
        "vram_budget": {
            "detected_vram_gib": total_vram,
            "estimated_vram_gib": est_vram,
            "min_free_vram_gib": min_free,
            "headroom_gib": headroom,
            "host_ram_reserve_pct": se.get("host_ram_reserve_pct", 5.0),
            "max_temp_c": se.get("max_temp_c", 83),
            "fits_within_ceiling": (est_vram + min_free) <= (total_vram + 0.5),
        },
        "runtime_ceiling": {
            "max_ctx": rc.get("max_ctx"),
            "slots": rc.get("slots"),
            "kv_quant": rc.get("kv_quant"),
            "dflash2_enabled": rc.get("dflash2_enabled"),
            "cuda_graphs": rc.get("cuda_graphs"),
            "nvme_kv_slab": rc.get("nvme_kv_slab"),
        },
        "stepdown_ladder": list(se.get("stepdown_ladder") or ["turbofit:auto"]),
        "fallback_policy": "stepdown_ladder_then_turbofit_auto",
    }


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint (probe / plan / verify-live / run / turbofit-ceiling)
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Barbatos model-free hardware hillclimber (MOD-18 / MOD-19)")
    ap.add_argument(
        "command",
        choices=["probe", "plan", "verify-live", "run", "turbofit-ceiling"],
        help="Operation mode",
    )
    ap.add_argument(
        "--registry",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent / "profiles" / "initial-priors.v1.json",
        help="Path to initial-priors.v1.json",
    )
    ap.add_argument("--profile-id", default=None, help="Explicit profile_id override from registry")
    ap.add_argument("--preset", choices=list(WORKLOAD_WEIGHTS.keys()), default="interactive")
    ap.add_argument("--base-url", default="http://127.0.0.1:8012", help="Live Barbatos endpoint for verify-live")
    ap.add_argument("--model", default="inkling2-mini", help="Model ID for verify-live / prior affinity")
    ap.add_argument("--max-trials", type=int, default=12, help="Max hillclimb trials for run/plan")
    ap.add_argument("--min-gain-pct", type=float, default=1.0, help="Minimum %% composite score gain to accept a trial")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="Optional output JSON path (verify-live / turbofit-ceiling / receipt fallback)")

    # `run` subcommand staging options
    ap.add_argument("--barbatos-bin", default="barbatos", help="Path to barbatos binary (for run)")
    ap.add_argument("--model-path", default=None, help="Path to .basalt model pack (required for live run)")
    ap.add_argument("--bind", default="127.0.0.1:8019", help="Scratch host:port for staging barbatos serve")
    ap.add_argument("--ready-timeout", type=int, default=180, help="Seconds to wait for staging /v1/models readiness")
    ap.add_argument("--qwen4-dflash2", default=None, help="Optional --qwen4-dflash2 drafter directory passed to barbatos serve")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra flag(s) forwarded to `barbatos serve` (repeatable)")
    ap.add_argument("--out-profile", type=pathlib.Path, default=None, help="Output winning profile JSON path (for run)")
    ap.add_argument("--out-receipt", type=pathlib.Path, default=None, help="Output hillclimb receipt JSON path (for run)")
    ap.add_argument("--dry-run", action="store_true", help="Run full coordinate ascent loop with deterministic mock evaluator (CI-safe)")

    args = ap.parse_args()

    hw = probe_hardware()
    prior = select_starting_prior(hw, args.registry, model=args.model, profile_id=args.profile_id)

    if args.command == "probe":
        print(json.dumps({
            "detected_hardware": hw,
            "selected_prior": prior["profile_id"],
            "prior_status": prior["provenance"]["status"],
            "runtime_config": prior["runtime_config"],
        }, indent=2))
        return 0

    if args.command == "plan":
        plan = {
            "detected_hardware": hw,
            "starting_prior": prior["profile_id"],
            "workload_preset": args.preset,
            "max_trials": args.max_trials,
            "discrete_knobs": DISCRETE_SEARCH_SPACE,
            "continuous_knobs": CONTINUOUS_KNOBS,
            "safety_gates": {
                "min_free_vram_gib": prior["safety_envelope"]["min_free_vram_gib"],
                "max_temp_c": prior["safety_envelope"]["max_temp_c"],
                "parity_canary_prompts": len(PARITY_CANARY_PROMPTS),
            },
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.command == "turbofit-ceiling":
        ceiling = build_turbofit_ceiling(hw, prior)
        if args.out:
            args.out.write_text(json.dumps(ceiling, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(ceiling, indent=2))
        return 0

    if args.command == "verify-live":
        free_gib, temp_c = read_gpu_telemetry()
        max_temp = prior["safety_envelope"]["max_temp_c"]
        if temp_c > max_temp:
            print(f"SAFETY GATE FAILED: GPU temp {temp_c}C > {max_temp}C", file=sys.stderr)
            return 2
        ok, errs = run_parity_canary(args.base_url, args.model)
        if not ok:
            print(f"PARITY CANARY FAILED: {errs}", file=sys.stderr)
            return 3
        metrics = run_micro_scorecard(args.base_url, args.model, args.preset)
        receipt = {
            "detected_hardware": hw,
            "profile_id": prior["profile_id"],
            "profile_sha256": canonical_profile_sha256(prior),
            "free_vram_gib": round(free_gib, 2),
            "gpu_temp_c": temp_c,
            "parity_canary_passed": True,
            "scorecard": metrics,
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        if args.out:
            args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))
        return 0

    if args.command == "run":
        if args.dry_run:
            evaluator = make_dry_run_evaluator(args.preset)
        else:
            if not args.model_path:
                ap.error("--model-path is required for `run` unless --dry-run is set")
            extra_args = list(args.extra_arg or [])
            if args.qwen4_dflash2:
                extra_args.extend(["--qwen4-dflash2", args.qwen4_dflash2])
            evaluator = make_staging_evaluator(
                barbatos_bin=args.barbatos_bin,
                model_path=args.model_path,
                bind=args.bind,
                preset=args.preset,
                fallback_model_id=args.model,
                extra_args=extra_args,
                ready_timeout=args.ready_timeout,
                vendor=hw["vendor"],
            )

        winning_profile, history = hillclimb_coordinate_ascent(
            base_profile=prior,
            evaluate_fn=evaluator,
            max_trials=args.max_trials,
            min_gain_pct=args.min_gain_pct,
        )

        if args.out_profile:
            args.out_profile.write_text(json.dumps(winning_profile, indent=2) + "\n", encoding="utf-8")

        receipt = {
            "dry_run": args.dry_run,
            "detected_hardware": hw,
            "starting_prior": prior["profile_id"],
            "winning_profile_id": winning_profile["profile_id"],
            "winning_profile_sha256": winning_profile["provenance"]["profile_sha256"],
            # Top-level so barbatos_install.py promote's Gate 1 (and MOD-810)
            # can check it without digging into winning_scorecard.
            "parity_canary_passed": bool(winning_profile.get("scorecard", {}).get("parity_canary_passed")),
            "workload_preset": args.preset,
            "trials_run": len(history),
            "accepted_trials": sum(1 for t in history if t.accepted),
            "winning_runtime_config": winning_profile["runtime_config"],
            "winning_scorecard": winning_profile["scorecard"],
            "trials": [asdict(t) for t in history],
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        receipt_out = args.out_receipt or args.out
        if receipt_out:
            receipt_out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
