#!/usr/bin/env python3
"""Basalt vs Barbatos scorecard harness (ship gate 2, barbatos-ship-readiness-2026-12-03.md).

Compares the production Basalt path against a Barbatos staging server under
Modesty-shaped load, using the same prompts against both OpenAI-compatible
endpoints, and writes a markdown scorecard plus raw JSON.

PRECONDITIONS (this script starts nothing):
  - Basalt door serving on http://127.0.0.1:8010 (production, as-is).
  - Barbatos serving the SAME production pack (RSI-v7) on http://127.0.0.1:8012,
    e.g. started by the climb's own staging flow. If Barbatos is not up, the
    script reports that and exits without touching Basalt.

MEASURES per engine:
  - TTFT (first streamed token), total latency, output tok/s, per prompt.
  - Long-prefix prompt run twice back to back: cold vs warm prefix cache.
  - A 4-concurrent burst on the reasoning prompt (multi-slot shape).
  - Parity: temperature-0 outputs on the deterministic prompts, compared
    between engines; reports exact match or first diverging character.

Usage:
  python3 barbatos-scorecard.py [--basalt-url URL] [--barbatos-url URL]
                            [--out PREFIX] [--max-tokens N]
Outputs: <PREFIX>.md and <PREFIX>.json (default prefix: scorecard-YYYYmmdd-HHMM).
"""

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.request
import urllib.error
from datetime import datetime

FILLER_PARAGRAPH = (
    "The quarterly maintenance review covers the Dalton office systems. "
    "Each workstation runs the same baseline image, updates are staged on "
    "Tuesday nights, and the backup verification report is filed before "
    "Friday close of business. Exceptions are logged with a reason code. "
)

PROMPTS = [
    {
        "id": "short-factual",
        "deterministic": True,
        "messages": [
            {"role": "user", "content": "What is the capital of Georgia, the US state? Answer with the city name only."}
        ],
    },
    {
        "id": "reasoning",
        "deterministic": True,
        "messages": [
            {"role": "user", "content": "Compute 17 * 23 + 19 step by step, then give the final number."}
        ],
    },
    {
        "id": "long-prefix",
        "deterministic": False,
        "repeat": 2,  # cold then warm prefix cache
        "messages": [
            {"role": "system", "content": FILLER_PARAGRAPH * 120},
            {"role": "user", "content": "According to the review notes above, on which night are updates staged? Answer in one short sentence."},
        ],
    },
]


def post_stream(url, payload, timeout=600):
    """Stream a chat completion; return (ttft_s, total_s, text, n_chunks)."""
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    ttft = None
    text_parts = []
    n_chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue  # usage-only chunk (OpenAI shape): no delta to read
            delta = choices[0].get("delta", {})
            piece = delta.get("content") or delta.get("reasoning_content") or ""
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - start
                text_parts.append(piece)
                n_chunks += 1
    total = time.perf_counter() - start
    return ttft, total, "".join(text_parts), n_chunks


def health(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/v1/health", timeout=5) as resp:
            return resp.status == 200
    except Exception:
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False


def run_engine(name, url, model, max_tokens):
    results = {"engine": name, "url": url, "runs": [], "errors": []}
    for spec in PROMPTS:
        repeats = spec.get("repeat", 1)
        for i in range(repeats):
            payload = {
                "model": model,
                "messages": spec["messages"],
                "temperature": 0 if spec["deterministic"] else 0.2,
                "max_tokens": max_tokens,
                "stream": True,
            }
            try:
                ttft, total, text, _ = post_stream(url, payload)
                out_tok_est = max(1, len(text) // 4)
                results["runs"].append({
                    "prompt": spec["id"],
                    "attempt": i + 1,
                    "ttft_s": round(ttft, 3) if ttft is not None else None,
                    "total_s": round(total, 3),
                    "tok_per_s_est": round(out_tok_est / total, 1) if total > 0 else None,
                    "output": text if spec["deterministic"] else text[:200],
                    "output_full": text,
                })
            except Exception as e:  # noqa: BLE001 - report, don't die
                results["errors"].append(f"{spec['id']} attempt {i+1}: {e}")
    # 4-concurrent burst on the reasoning prompt
    spec = PROMPTS[1]
    payload = {
        "model": model,
        "messages": spec["messages"],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
    }
    try:
        start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(post_stream, url, payload) for _ in range(4)]
            outs = [f.result() for f in futs]
        wall = time.perf_counter() - start
        results["burst4"] = {
            "wall_s": round(wall, 3),
            "ttfts_s": [round(o[0], 3) if o[0] is not None else None for o in outs],
        }
    except Exception as e:  # noqa: BLE001
        results["errors"].append(f"burst4: {e}")
    return results


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt-url", default="http://127.0.0.1:8010")
    ap.add_argument("--barbatos-url", default="http://127.0.0.1:8012")
    ap.add_argument("--model", default="inkling2-mini")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not health(args.barbatos_url):
        print(f"Barbatos is not answering at {args.barbatos_url} (/v1/health or /v1/models).")
        print("Start Barbatos on the staging port with the production RSI-v7 pack first;")
        print("Basalt was not touched.")
        return 2
    if not health(args.basalt_url):
        print(f"Basalt door is not answering at {args.basalt_url}. Aborting.")
        return 2

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    prefix = args.out or f"scorecard-{stamp}"

    basalt = run_engine("basalt-door-8010", args.basalt_url, args.model, args.max_tokens)
    barbatos = run_engine("barbatos-8012", args.barbatos_url, args.model, args.max_tokens)

    # Parity on deterministic prompts (first attempt of each)
    parity = []
    b_det = {r["prompt"]: r for r in basalt["runs"] if r["attempt"] == 1}
    k_det = {r["prompt"]: r for r in barbatos["runs"] if r["attempt"] == 1}
    for spec in PROMPTS:
        if not spec["deterministic"]:
            continue
        pid = spec["id"]
        if pid in b_det and pid in k_det:
            a, b = b_det[pid]["output_full"], k_det[pid]["output_full"]
            div = first_divergence(a, b)
            parity.append({
                "prompt": pid,
                "exact_match": div == -1,
                "first_divergence_char": None if div == -1 else div,
            })

    raw = {"when": stamp, "basalt": basalt, "barbatos": barbatos, "parity": parity}
    with open(f"{prefix}.json", "w") as f:
        json.dump(raw, f, indent=2)

    def fmt_runs(res):
        lines = []
        for r in res["runs"]:
            lines.append(
                f"| {r['prompt']} #{r['attempt']} | {r['ttft_s']} | {r['total_s']} | {r['tok_per_s_est']} |"
            )
        return lines

    md = [
        f"# Basalt vs Barbatos scorecard — {stamp}",
        "",
        "Same prompts, same settings, production Basalt door (:8010) vs Barbatos staging (:8012),",
        "both on the production RSI-v7 pack. tok/s is estimated from output length (chars/4).",
        "",
        "| Prompt | TTFT (s) | Total (s) | tok/s est |",
        "|---|---|---|---|",
        "## Basalt",
        *fmt_runs(basalt),
        f"| burst x4 wall | | {basalt.get('burst4', {}).get('wall_s')} | |",
        "",
        "## Barbatos",
        *fmt_runs(barbatos),
        f"| burst x4 wall | | {barbatos.get('burst4', {}).get('wall_s')} | |",
        "",
        "## Parity (temperature 0)",
    ]
    for p in parity:
        md.append(
            f"- {p['prompt']}: {'EXACT MATCH' if p['exact_match'] else 'diverges at char ' + str(p['first_divergence_char'])}"
        )
    for label, res in (("Basalt", basalt), ("Barbatos", barbatos)):
        for e in res["errors"]:
            md.append(f"- {label} error: {e}")
    md.append("")
    md.append("Long-prefix attempt 1 = cold prefix cache, attempt 2 = warm. Compare TTFT across attempts per engine.")
    with open(f"{prefix}.md", "w") as f:
        f.write("\n".join(md) + "\n")

    print(f"Wrote {prefix}.md and {prefix}.json")
    for p in parity:
        print(f"parity {p['prompt']}: {'EXACT MATCH' if p['exact_match'] else 'DIVERGES at char ' + str(p['first_divergence_char'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
