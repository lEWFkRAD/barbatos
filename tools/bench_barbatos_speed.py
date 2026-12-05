#!/usr/bin/env python3
"""Apples-to-apples Prefill (cold + warm) and Decode speed benchmark for Barbatos vs Basalt/llama.cpp."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from typing import Any, Dict, Tuple

FILLER = (
    "The quarterly maintenance review covers the Dalton office systems. "
    "Each workstation runs the same baseline image, updates are staged on "
    "Tuesday nights, and the backup verification report is filed before "
    "Friday close of business. Exceptions are logged with a reason code. "
)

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
    return {
        "ttft_s": round(ttft, 4),
        "total_s": round(tot, 4),
        "prompt_tokens": prompt_tok,
        "comp_tokens": n_tok,
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(decode_tps, 1),
        "chars": out_chars,
    }


def run_suite(label: str, port: int, model: str, auth: bool, repeats: int = 120) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {_BASALT_KEY}"} if (auth and _BASALT_KEY) else {}
    extra = {"reasoning_effort": "none"} if "inkling" in model else {}

    # 1. Warmup short prompt
    _ = stream_bench(
        url, model,
        [{"role": "user", "content": "Reply with OK."}],
        max_tokens=8, headers=headers, extra=extra,
    )

    # 2. Decode speed benchmark (256 tokens on short prompt)
    dec = stream_bench(
        url, model,
        [{"role": "user", "content": "Write a detailed 300-word explanation of how GPU tensor cores accelerate matrix multiplication. Do not stop early."}],
        max_tokens=256, headers=headers, extra=extra,
    )

    # 3. Cold long-prompt prefill (~6.6K tokens with unique nonce so it's strictly cold!)
    nonce = f"RUN-NONCE-{int(time.time() * 1000)}"
    long_sys = f"[{nonce}] " + (FILLER * repeats)
    long_msgs = [
        {"role": "system", "content": long_sys},
        {"role": "user", "content": "According to the review notes above, on which night are updates staged? Answer in one short sentence."},
    ]
    cold = stream_bench(url, model, long_msgs, max_tokens=40, headers=headers, extra=extra)

    # 4. Warm repeat long-prompt prefill (identical prefix, slightly different user question)
    warm_msgs = [
        {"role": "system", "content": long_sys},
        {"role": "user", "content": "According to the review notes above, when is the backup verification report filed? Answer in one short sentence."},
    ]
    warm = stream_bench(url, model, warm_msgs, max_tokens=40, headers=headers, extra=extra)

    print(
        f"[{label:18s}] decode={dec['decode_tps']:6.1f} tok/s (ttft={dec['ttft_s']:.3f}s, n={dec['comp_tokens']}) | "
        f"cold_pf({cold['prompt_tokens']}t)={cold['ttft_s']:.3f}s ({cold['prefill_tps']:8.1f} tok/s) | "
        f"warm_pf={warm['ttft_s']:.3f}s ({warm['prefill_tps']:8.1f} tok/s)",
        flush=True,
    )
    return {"label": label, "model": model, "port": port, "decode": dec, "cold_prefill": cold, "warm_prefill": warm}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["current", "barbatos"], required=True)
    ap.add_argument("--repeats", type=int, default=120)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out: Dict[str, Any] = {"target": args.target, "suites": {}}
    if args.target == "current":
        out["suites"]["basalt_inkling"] = run_suite("basalt:inkling", 8011, "inkling2-mini", True, args.repeats)
        out["suites"]["llama_qwen4"] = run_suite("llama:qwen4", 8013, "qwen4-35b-a3b", False, args.repeats)
    else:
        out["suites"]["barbatos_inkling"] = run_suite("barbatos:inkling", 8012, "inkling2-mini", False, args.repeats)
        out["suites"]["barbatos_qwen4"] = run_suite("barbatos:qwen4", 8012, "qwen4-35b-a3b", False, args.repeats)
        out["suites"]["barbatos_barbatos"] = run_suite("barbatos:dual", 8012, "barbatos", False, args.repeats)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print("SAVED:", args.out, flush=True)


if __name__ == "__main__":
    main()
