#!/usr/bin/env python3
"""Apples-to-apples Prefill (cold + warm) and Decode speed benchmark for Barbatos vs Basalt/llama.cpp."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.request
from typing import Any, Dict, List

_TOPICS = (
    "nvme_raid_controller",
    "scheduler_fairness_queue",
    "paged_kv_allocator",
    "rdma_ring_transport",
    "cuda_graph_capture",
    "telemetry_ring_buffer",
    "thermal_governor",
    "prefix_radix_index",
    "quantized_gemm_tiling",
    "watchdog_heartbeat",
)
_DAYS = ("Monday", "Wednesday", "Thursday", "Saturday", "Sunday")
_REGIONS = ("dalton-west", "north-rack", "east-annex", "south-bay", "core-vault", "edge-pod")
_VERBS = ("audited", "reindexed", "calibrated", "compacted", "checkpointed", "benchmarked")


def build_non_repetitive_context(repeats: int, nonce: str) -> str:
    """Generate distinct numbered prose & code paragraphs (~55 tokens each) without repeating identical blocks."""
    blocks: List[str] = [
        (
            f"[{nonce}] Section 0000 (Dalton Office Baseline Policy): "
            "All Dalton office workstations run the verified quarterly image. "
            "Routine image updates are staged on Tuesday nights, and the backup "
            "verification report is filed before Friday close of business. "
            "Exceptions require an incident ticket with an audit reason code."
        )
    ]
    for i in range(1, max(1, repeats)):
        topic = _TOPICS[i % len(_TOPICS)]
        region = _REGIONS[(i * 3) % len(_REGIONS)]
        verb = _VERBS[(i * 5) % len(_VERBS)]
        day = _DAYS[(i * 7) % len(_DAYS)]
        p50 = 1.25 + ((i * 37) % 190) / 10.0
        p99 = round(p50 * (1.4 + (i % 5) * 0.15), 2)
        crc = ((i * 2654435761) ^ 0xA5A55A5A) & 0xFFFFFFFF
        if i % 3 == 0:
            blocks.append(
                f"Section {i:04d} (Code Module {topic}_{i:04d} @ {region}):\n"
                f"```python\n"
                f"def check_{topic}_{i:04d}(samples: list[float], limit: float = {p99:.2f}) -> dict:\n"
                f"    acc = sum(x for x in samples if x >= {p50:.2f})\n"
                f"    return {{'id': {i}, 'crc': 0x{crc:08x}, 'over': acc > limit}}\n"
                f"```"
            )
        else:
            blocks.append(
                f"Section {i:04d} ({region} / {topic}): On {day}, operator #{100 + i} {verb} "
                f"shard-{i:04d} with checksum 0x{crc:08x}, observing p50={p50:.2f}ms and p99={p99:.2f}ms "
                f"across {16 + (i % 48)} workers while queue depth peaked at {3 + (i * 11) % 29} items."
            )
    return "\n\n".join(blocks)


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * p
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_trials(trials: List[Dict[str, Any]], key: str) -> Dict[str, float]:
    vals = sorted(float(t[key]) for t in trials)
    med = _percentile(vals, 0.50)
    p25 = _percentile(vals, 0.25)
    p75 = _percentile(vals, 0.75)
    p95 = _percentile(vals, 0.95)
    return {
        "median": round(med, 3),
        "p95": round(p95, 3),
        "iqr": round(p75 - p25, 3),
        "min": round(vals[0], 3) if vals else 0.0,
        "max": round(vals[-1], 3) if vals else 0.0,
    }


_KEY_PATH = os.environ.get("BASALT_API_KEY_FILE") or (
    os.path.expanduser("~/model-tests/basalt-inkling-20261121/.api_key")
    if os.path.exists(os.path.expanduser("~/model-tests/basalt-inkling-20261121/.api_key"))
    else os.path.expanduser("~/basalt/.api_key")
)
_BASALT_KEY = open(_KEY_PATH).read().strip() if os.path.exists(_KEY_PATH) else ""


def stream_bench(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    headers: Dict[str, str],
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        body.update(extra)
    hdrs = {"Content-Type": "application/json", **headers}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=hdrs, method="POST")
    t0 = time.perf_counter()
    ttft: float | None = None
    chunks = 0
    prompt_tok = 0
    comp_tok = 0
    out_chars = 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            u = obj.get("usage")
            if isinstance(u, dict):
                prompt_tok = int(u.get("prompt_tokens") or prompt_tok)
                comp_tok = int(u.get("completion_tokens") or comp_tok)
            ch = obj.get("choices") or []
            if not ch:
                continue
            delta = ch[0].get("delta") or {}
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks += 1
                out_chars += len(piece)
    tot = time.perf_counter() - t0
    ttft = ttft if ttft is not None else tot
    gen_s = max(tot - ttft, 1e-4)
    n_tok = comp_tok if comp_tok > 0 else chunks
    prefill_tps = (prompt_tok / ttft) if (prompt_tok > 0 and ttft > 0) else 0.0
    decode_tps = (max(n_tok - 1, 1) / gen_s) if n_tok > 1 else (n_tok / tot)
    buffered_sse_suspected = (
        (n_tok >= 16 and (gen_s < 0.02 or decode_tps > 2000.0))
        or (n_tok >= 32 and chunks <= 3)
    )
    return {
        "ttft_s": round(ttft, 4),
        "total_s": round(tot, 4),
        "prompt_tokens": prompt_tok,
        "comp_tokens": n_tok,
        "chunks": chunks,
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(decode_tps, 1),
        "chars": out_chars,
        "buffered_sse_suspected": buffered_sse_suspected,
    }


def run_suite(
    label: str,
    port: int,
    model: str,
    auth: bool,
    repeats: int = 120,
    trials: int = 5,
    reasoning_effort: str = "none",
) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {_BASALT_KEY}"} if (auth and _BASALT_KEY) else {}
    # Uniform reasoning_effort passed across ALL models for apples-to-apples comparison
    extra = {"reasoning_effort": reasoning_effort}

    # 1. Warmup short prompt
    _ = stream_bench(
        url, model,
        [{"role": "user", "content": "Reply with OK."}],
        max_tokens=8, headers=headers, extra=extra,
    )

    dec_trials: List[Dict[str, Any]] = []
    cold_trials: List[Dict[str, Any]] = []
    warm_trials: List[Dict[str, Any]] = []

    for trial_idx in range(max(1, trials)):
        # 2. Decode speed benchmark (256 tokens on short prompt)
        dec = stream_bench(
            url, model,
            [{"role": "user", "content": "Write a detailed 300-word explanation of how GPU tensor cores accelerate matrix multiplication. Do not stop early."}],
            max_tokens=256, headers=headers, extra=extra,
        )
        dec_trials.append(dec)

        # 3. Cold long-prompt prefill (non-repetitive distinct paragraphs + unique per-trial nonce!)
        nonce = f"RUN-NONCE-{int(time.time() * 1000)}-T{trial_idx}"
        long_sys = build_non_repetitive_context(repeats, nonce)
        long_msgs = [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "According to Section 0000 above, on which night are updates staged? Answer in one short sentence."},
        ]
        cold = stream_bench(url, model, long_msgs, max_tokens=40, headers=headers, extra=extra)
        cold_trials.append(cold)

        # 4. Warm repeat long-prompt prefill (identical prefix, slightly different user question)
        warm_msgs = [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "According to Section 0000 above, when is the backup verification report filed? Answer in one short sentence."},
        ]
        warm = stream_bench(url, model, warm_msgs, max_tokens=40, headers=headers, extra=extra)
        warm_trials.append(warm)

    dec_tps_s = summarize_trials(dec_trials, "decode_tps")
    dec_ttft_s = summarize_trials(dec_trials, "ttft_s")
    cold_pf_s = summarize_trials(cold_trials, "prefill_tps")
    cold_ttft_s = summarize_trials(cold_trials, "ttft_s")
    warm_pf_s = summarize_trials(warm_trials, "prefill_tps")
    warm_ttft_s = summarize_trials(warm_trials, "ttft_s")
    prompt_toks = cold_trials[-1]["prompt_tokens"]
    any_buffered = any(t["buffered_sse_suspected"] for t in dec_trials)

    print(
        f"[{label:18s}] (trials={trials}, effort={reasoning_effort}) "
        f"decode med={dec_tps_s['median']:6.1f} tok/s (p95={dec_tps_s['p95']:6.1f}, iqr={dec_tps_s['iqr']:5.1f}, ttft_med={dec_ttft_s['median']:.3f}s) | "
        f"cold_pf({prompt_toks}t) med={cold_ttft_s['median']:.3f}s ({cold_pf_s['median']:8.1f} tok/s, iqr={cold_pf_s['iqr']:6.1f}) | "
        f"warm_pf med={warm_ttft_s['median']:.3f}s ({warm_pf_s['median']:8.1f} tok/s, iqr={warm_pf_s['iqr']:6.1f})",
        flush=True,
    )
    if any_buffered:
        print(
            f"  WARNING [{label}]: buffered SSE response detected (chunks arrived in a burst after TTFT); "
            f"decode_tps is distorted and reflects flush speed rather than live token generation!",
            file=sys.stderr,
            flush=True,
        )
    return {
        "label": label,
        "model": model,
        "port": port,
        "trials": trials,
        "reasoning_effort": reasoning_effort,
        "buffered_sse_warning": any_buffered,
        "decode_summary": {"decode_tps": dec_tps_s, "ttft_s": dec_ttft_s},
        "cold_prefill_summary": {"prefill_tps": cold_pf_s, "ttft_s": cold_ttft_s},
        "warm_prefill_summary": {"prefill_tps": warm_pf_s, "ttft_s": warm_ttft_s},
        "decode_trials": dec_trials,
        "cold_prefill_trials": cold_trials,
        "warm_prefill_trials": warm_trials,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["current", "barbatos"], required=True)
    ap.add_argument("--repeats", type=int, default=120)
    ap.add_argument("--trials", type=int, default=5, help="Number of timed trials per measurement (default: 5)")
    ap.add_argument("--reasoning-effort", default="none", help="Uniform reasoning_effort passed to all models")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out: Dict[str, Any] = {
        "target": args.target,
        "trials": args.trials,
        "reasoning_effort": args.reasoning_effort,
        "suites": {},
    }
    if args.target == "current":
        out["suites"]["basalt_inkling"] = run_suite(
            "basalt:inkling", 8011, "inkling2-mini", True, args.repeats, args.trials, args.reasoning_effort
        )
        out["suites"]["llama_qwen4"] = run_suite(
            "llama:qwen4", 8013, "qwen4-35b-a3b", False, args.repeats, args.trials, args.reasoning_effort
        )
    else:
        out["suites"]["barbatos_inkling"] = run_suite(
            "barbatos:inkling", 8012, "inkling2-mini", False, args.repeats, args.trials, args.reasoning_effort
        )
        out["suites"]["barbatos_qwen4"] = run_suite(
            "barbatos:qwen4", 8012, "qwen4-35b-a3b", False, args.repeats, args.trials, args.reasoning_effort
        )
        out["suites"]["barbatos_barbatos"] = run_suite(
            "barbatos:dual", 8012, "barbatos", False, args.repeats, args.trials, args.reasoning_effort
        )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print("SAVED:", args.out, flush=True)


if __name__ == "__main__":
    main()
