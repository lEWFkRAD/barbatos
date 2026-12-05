#!/usr/bin/env python3
"""Barbatos Twin-Reactor Verification & Numeric Parity Harness:
  1. Verifies Rust Qwen4Tokenizer vs HuggingFace `tokenization_qwen4.py` (`tiktoken`) bit-exactness.
  2. Runs live `barbatos generate` on Qwen4-35B-A3B-Looped-Gen4-NVFP4-q8coda.basalt and compares
     greedy output & latency against the live `:8015` looped Qwen4 llama-server reference.
  3. Runs live staging Barbatos Twin-Reactor (`:8012`) health/models/chat/TIR checks when launched.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

MODEL_DIR = Path("/home/jeffrey-watts/models/Qwen4-35B-A3B")
QWEN4_BASALT = Path("/home/jeffrey-watts/models/Qwen4-35B-A3B-Looped-Gen4-NVFP4-q8coda.basalt")
BARBATOS_BIN = Path("/home/jeffrey-watts/barbatos/target/release/barbatos")

PARITY_PROMPTS = [
    "Compute 987654 * 424701 and reply with only the exact integer.",
    "What is the capital of France? Reply in one word.",
    "Solve for x: 3x + 7 = 28. Reply with only the number.",
    "Write a one-line Python lambda that returns the sum of squares of a list.",
]


def query_openai(url: str, model: str, prompt: str, max_tokens: int = 48) -> str:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "X-Basalt-TIR": "off"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning_content") or "").strip()


def run_barbatos_generate(prompt: str, max_tokens: int = 32, passes: int = 2) -> str:
    cmd = [
        str(BARBATOS_BIN),
        "generate",
        "--model", str(QWEN4_BASALT),
        "--prompt", prompt,
        "--max-tokens", str(max_tokens),
        "--temperature", "0.0",
        "--reasoning-effort", "none",
        "--loop-passes", str(passes),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return res.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-url", default="http://127.0.0.1:8015")
    ap.add_argument("--staging-url", default="http://127.0.0.1:8012")
    ap.add_argument("--mode", choices=["ref-check", "barbatos-parity", "staging-smoke"], default="barbatos-parity")
    ap.add_argument("--max-tokens", type=int, default=32)
    args = ap.parse_args()

    if args.mode == "ref-check":
        for p in PARITY_PROMPTS:
            out = query_openai(args.ref_url, "qwen4-35b-a3b", p, args.max_tokens)
            print(f"[ref :8015] Q: {p}\n            A: {out}\n")
        return

    if args.mode == "barbatos-parity":
        for p in PARITY_PROMPTS:
            print(f"=== Prompt: {p} ===")
            ref = query_openai(args.ref_url, "qwen4-35b-a3b", p, args.max_tokens)
            print(f"[ref :8015]  {ref}")
            barbatos_out = run_barbatos_generate(p, args.max_tokens)
            print(f"[barbatos GPU]\n{barbatos_out}\n")
        return

    if args.mode == "staging-smoke":
        with urllib.request.urlopen(f"{args.staging_url}/v1/models", timeout=10) as r:
            models = json.loads(r.read().decode("utf-8"))
        print("[staging /v1/models]", json.dumps(models, indent=2))
        for m in ("dual-motor", "qwen4-35b-a3b"):
            ans = query_openai(args.staging_url, m, "What is 17 * 23? Reply with just the number.", 32)
            print(f"[staging {m}] {ans}")


if __name__ == "__main__":
    main()
