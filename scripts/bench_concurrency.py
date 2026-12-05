#!/usr/bin/env python3
"""Concurrency scaling benchmark (c=1, 2, 4, 8, 16) for Barbatos staging server."""

import argparse
import asyncio
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "Write a clean Python implementation of quicksort with type annotations and docstring.",
    "Compute 17 * 23 + 19 step by step and verify your arithmetic.",
    "Explain paged KV caching in detail with a concrete memory layout example.",
    "Write a Rust function that implements a lock-free ring buffer with unit tests.",
    "Solve 3x + 7 = 28 and check the solution, then solve 5y - 12 = 33.",
    "Write a Python binary search function with edge case handling and complexity analysis.",
    "Explain how Copy-on-Write works in virtual memory and why forks are O(1).",
    "Implement merge sort in C++20 with clean iterators and comments.",
]


def one_request(url: str, prompt: str, max_tokens: int, idx: int) -> dict:
    payload = {
        "model": "inkling2",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "stream": True,
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = 0
    comp_tokens = 0
    err = None
    text_parts = []
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if "error" in obj and obj["error"]:
                    err = str(obj["error"])
                    break
                if "usage" in obj and obj["usage"]:
                    comp_tokens = obj["usage"].get("completion_tokens", comp_tokens)
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or ""
                    if piece:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks += 1
                        if len(text_parts) < 24:
                            text_parts.append(piece)
    except Exception as e:
        err = str(e)
    elapsed = time.perf_counter() - t0
    toks = comp_tokens if comp_tokens > 0 else chunks
    if err is None and toks == 0:
        err = "0 tokens emitted (empty SSE stream)"
    return {
        "idx": idx,
        "ok": err is None and toks > 0,
        "err": err,
        "tokens": toks,
        "ttft_ms": ttft_ms if ttft_ms is not None else elapsed * 1000.0,
        "elapsed_s": elapsed,
        "tps": toks / max(elapsed, 1e-6),
        "sample": "".join(text_parts).replace("\n", " ")[:90],
    }


def get_status(url: str) -> dict:
    with urllib.request.urlopen(f"{url}/v1/status", timeout=10) as resp:
        return json.loads(resp.read())


def run_level(url: str, conc: int, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        futs = [
            pool.submit(one_request, url, PROMPTS[i % len(PROMPTS)], max_tokens, i)
            for i in range(conc)
        ]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    ok_res = [r for r in results if r["ok"]]
    err_res = [r for r in results if not r["ok"]]
    tot_toks = sum(r["tokens"] for r in ok_res)
    ttfts = sorted(r["ttft_ms"] for r in ok_res)
    tpss = [r["tps"] for r in ok_res]
    p50 = statistics.median(ttfts) if ttfts else 0.0
    p95 = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))] if ttfts else 0.0
    return {
        "c": conc,
        "ok": len(ok_res),
        "err": len(err_res),
        "sample_err": err_res[0]["err"] if err_res else None,
        "total_tokens": tot_toks,
        "wall_s": wall_s,
        "agg_tps": tot_toks / max(wall_s, 1e-6),
        "per_req_tps_mean": statistics.mean(tpss) if tpss else 0.0,
        "ttft_p50_ms": p50,
        "ttft_p95_ms": p95,
        "samples": [r["sample"] for r in ok_res[:2]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8012")
    ap.add_argument("--levels", default="1,2,4,8,16")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--show-samples", action="store_true")
    args = ap.parse_args()

    # Warmup 1 short request to capture single-stream CUDA graphs
    _ = one_request(args.url, "Say hi.", 24, -1)

    levels = [int(x) for x in args.levels.split(",")]
    print(f"{'Conc':>4} | {'OK/Tot':>7} | {'TotTok':>6} | {'Agg tok/s':>10} | {'Req tok/s':>10} | {'TTFT p50':>9} | {'TTFT p95':>9} | {'Wall s':>6} | Notes")
    print("-" * 114)
    for c in levels:
        st0 = get_status(args.url)["barbatos"]["perf"]
        r = run_level(args.url, c, args.max_tokens)
        st1 = get_status(args.url)["barbatos"]["perf"]
        d_blk = st1.get("dflash2_blocks", 0) - st0.get("dflash2_blocks", 0)
        d_acc = st1.get("dflash2_accepted_tokens", 0) - st0.get("dflash2_accepted_tokens", 0)
        d_bsteps = st1.get("continuous_batch_steps", 0) - st0.get("continuous_batch_steps", 0)
        d_btoks = st1.get("continuous_batch_tokens", 0) - st0.get("continuous_batch_tokens", 0)
        avg_b = (d_btoks / d_bsteps) if d_bsteps > 0 else 0.0
        mean_acc = (d_acc / d_blk) if d_blk > 0 else 0.0
        if d_bsteps > 0:
            note = f"batch_steps={d_bsteps} avg_B={avg_b:.2f} df2_blk={d_blk}"
        else:
            note = f"df2_blk={d_blk} acc=+{mean_acc:.2f}"
        if r["sample_err"]:
            note = f"ERR({r['err']}): {r['sample_err'][:45]}"
        print(
            f"{c:>4} | {r['ok']:>3}/{c:<3} | {r['total_tokens']:>6} | {r['agg_tps']:>10.1f} | {r['per_req_tps_mean']:>10.1f} | "
            f"{r['ttft_p50_ms']:>7.1f}ms | {r['ttft_p95_ms']:>7.1f}ms | {r['wall_s']:>5.2f}s | {note}"
        )
        if args.show_samples:
            for si, s in enumerate(r["samples"]):
                print(f"       sample[{si}]: {s}")


if __name__ == "__main__":
    main()
