#!/usr/bin/env python3
"""Standard Frontier 6-Benchmark 3-Way Harness for Dual-Motor Hill-Climbing.

Uses the EXACT official cached datasets & deterministic graders from
`recursive-self-improving-loopers/scripts/eval_public_benchmarks.py`:
  1. AIME 2025       (competition integer math)
  2. MATH-500        (SymPy-graded competition math)
  3. GPQA Diamond    (PhD science 4-way MCQ)
  4. MMLU-Pro        (10-way A-J expert reasoning)
  5. HumanEval       (sandboxed Python unit tests)
  6. LiveCodeBench6  (competitive coding, public + private tests)

Strictly separates `--split dev` (48 items) from `--split heldout` (48 unseen items)
with ZERO overlap so hill-climbing never overfits the locked test split!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_KEY_PATH = os.environ.get("BASALT_API_KEY_FILE") or (
    os.path.expanduser("~/model-tests/basalt-inkling-20261121/.api_key")
    if os.path.exists(os.path.expanduser("~/model-tests/basalt-inkling-20261121/.api_key"))
    else os.path.expanduser("~/basalt/.api_key")
)
_BASALT_KEY = open(_KEY_PATH).read().strip() if os.path.exists(_KEY_PATH) else ""

RSE_ROOT = Path("/home/jeffrey-watts/recursive-self-improving-loopers")
sys.path.insert(0, str(RSE_ROOT))
sys.path.insert(0, str(RSE_ROOT / "scripts"))

from eval_public_benchmarks import CACHE_DIR, grade_public_item

BENCH_SLICES: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    # benchmark -> (start_idx, end_idx, max_tokens)
    "dev": {
        "aime2025":      (0,  8,  3072),
        "math500":       (0,  8,  2048),
        "gpqa_diamond":  (20, 28, 2560),  # strictly disjoint from prior 0..19
        "mmlu_pro":      (0,  8,  2048),
        "humaneval":     (0,  8,  1536),
        "livecodebench": (0,  8,  2560),
    },
    "heldout": {
        "aime2025":      (8,  16, 3072),
        "math500":       (8,  16, 2048),
        "gpqa_diamond":  (28, 36, 2560),
        "mmlu_pro":      (8,  16, 2048),
        "humaneval":     (8,  16, 1536),
        "livecodebench": (8,  16, 2560),
    },
    "full": {
        "aime2025":      (0, 10000, 3072),
        "math500":       (0, 10000, 2048),
        "gpqa_diamond":  (0, 10000, 2560),
        "mmlu_pro":      (0, 10000, 2048),
        "humaneval":     (0, 10000, 1536),
        "livecodebench": (0, 10000, 2560),
    },
    "frontier16k": {
        "aime2025":      (0, 10000, 16384),
        "math500":       (0, 10000, 8192),
        "gpqa_diamond":  (0, 10000, 12288),
        "mmlu_pro":      (0, 10000, 8192),
        "humaneval":     (0, 10000, 4096),
        "livecodebench": (0, 10000, 12288),
    },
}


def load_split(split: str, only_benches: List[str] | None = None) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for bench, (lo, hi, max_tok) in BENCH_SLICES[split].items():
        if only_benches and bench not in only_benches:
            continue
        p = CACHE_DIR / f"{bench}.jsonl"
        rows: List[Dict[str, Any]] = []
        with open(p, encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if not ln.strip():
                    continue
                if lo <= i < hi:
                    row = json.loads(ln)
                    row["_max_tokens"] = max_tok
                    rows.append(row)
        items.extend(rows)
    return items


def call_endpoint(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    effort: str,
    temperature: float = 0.0,
    extra: Dict[str, Any] | None = None,
    headers: Dict[str, str] | None = None,
    retries: int = 2,
) -> Tuple[float, str, str, str, Dict[str, Any]]:
    body: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": 42,
        "reasoning_effort": effort,
        "stream": False,
    }
    if extra:
        body.update(extra)
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=req_headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
            ch = (d.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or "").strip()
            finish = str(ch.get("finish_reason") or "stop")
            usage = d.get("usage") or {}
            return dt, content, reasoning, finish, usage
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5)
    raise RuntimeError(f"endpoint failed after retries: {last_err}")


def query_gpu_temp_c() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def wait_for_gpu_thermal(max_temp_c: int, resume_temp_c: int) -> None:
    if max_temp_c <= 0:
        return
    temp = query_gpu_temp_c()
    if temp is None or temp < max_temp_c:
        return
    print(f"  [thermal-guard] GPU temp {temp}C >= {max_temp_c}C; cooling to <= {resume_temp_c}C...", flush=True)
    while True:
        time.sleep(5.0)
        temp = query_gpu_temp_c()
        if temp is None or temp <= resume_temp_c:
            print(f"  [thermal-guard] GPU temp {temp}C; resuming.", flush=True)
            return


def wilson_ci95(ok: int, total: int) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = ok / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]]) -> Dict[str, Any]:
    map_a = {r["id"]: bool(r["ok"]) for r in rows_a}
    map_b = {r["id"]: bool(r["ok"]) for r in rows_b}
    common = sorted(map_a.keys() & map_b.keys())
    n01 = sum(1 for k in common if (not map_a[k]) and map_b[k])
    n10 = sum(1 for k in common if map_a[k] and (not map_b[k]))
    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
    elif n_disc <= 400:
        k = min(n01, n10)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
    else:
        chi2 = ((abs(n01 - n10) - 1.0) ** 2) / n_disc
        p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "n_paired": len(common),
        "a_only": n10,
        "b_only": n01,
        "p_value": round(p_val, 6),
    }


def summarize_results(
    split: str,
    items: List[Dict[str, Any]],
    models_order: List[str],
    results: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    print(f"\n=== SUMMARY [{split}] ===", flush=True)
    benches_present = list(dict.fromkeys(it["benchmark"] for it in items))
    summary: Dict[str, Any] = {}
    present_models: List[str] = []
    for mname in models_order:
        rows = results.get(mname) or []
        if not rows:
            continue
        present_models.append(mname)
        ok_n = sum(1 for r in rows if r["ok"])
        tot_w = sum(r["wall_s"] for r in rows)
        b_calls = sum(1 for r in rows if r["motor_b_tok"] > 0)
        ci_lo, ci_hi = wilson_ci95(ok_n, len(rows))
        by_b = {}
        parts_b = []
        for b in benches_present:
            br = [r for r in rows if r["benchmark"] == b]
            bok = sum(1 for r in br if r["ok"])
            b_lo, b_hi = wilson_ci95(bok, len(br))
            by_b[b] = {
                "ok": bok,
                "total": len(br),
                "pct": round(100.0 * bok / max(1, len(br)), 1),
                "wilson95_pct": [round(100.0 * b_lo, 1), round(100.0 * b_hi, 1)],
            }
            parts_b.append(f"{b[:5]}={bok}/{len(br)}")
        summary[mname] = {
            "ok": ok_n,
            "total": len(rows),
            "pct": round(100.0 * ok_n / max(1, len(rows)), 1),
            "wilson95_pct": [round(100.0 * ci_lo, 1), round(100.0 * ci_hi, 1)],
            "wall_s": round(tot_w, 1),
            "avg_s": round(tot_w / max(1, len(rows)), 2),
            "b_calls": b_calls,
            "by_benchmark": by_b,
        }
        print(
            f"{mname:15s}: {ok_n:2d}/{len(rows)} ({100*ok_n/max(1,len(rows)):5.1f}% "
            f"95%CI [{100*ci_lo:4.1f}%, {100*ci_hi:4.1f}%]) | "
            + " ".join(parts_b)
            + f" | avg={tot_w/max(1,len(rows)):5.2f}s | B_calls={b_calls}/{len(rows)}",
            flush=True,
        )
    if len(present_models) >= 2:
        paired: Dict[str, Any] = {}
        print("--- Paired McNemar's Test (exact two-sided) ---", flush=True)
        for i in range(len(present_models)):
            for j in range(i + 1, len(present_models)):
                ma, mb = present_models[i], present_models[j]
                mc = mcnemar_exact(results[ma], results[mb])
                paired[f"{ma}_vs_{mb}"] = mc
                print(
                    f"  {ma} vs {mb} (N={mc['n_paired']}): {ma}_only={mc['a_only']}, "
                    f"{mb}_only={mc['b_only']}, p={mc['p_value']:.4f}",
                    flush=True,
                )
        summary["_paired_mcnemar"] = paired
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "heldout", "full", "frontier16k"], default="dev")
    ap.add_argument("--models", nargs="+", default=["inkling2-mini", "qwen4-35b-a3b", "barbatos"])
    ap.add_argument("--benches", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fresh", action="store_true", help="Ignore existing checkpoint file and start fresh")
    ap.add_argument("--baseline-json", default=None, help="Optional baseline JSON to display alongside current models")
    ap.add_argument("--temperature", type=float, default=0.0, help="Uniform sampling temperature across all arms")
    ap.add_argument("--concurrency", type=int, default=1, help="Parallel items to evaluate (1-4)")
    ap.add_argument("--sleep-between", type=float, default=0.5, help="Seconds to pause between items for GPU stability")
    ap.add_argument("--max-gpu-temp", type=int, default=80, help="Pause if GPU temp >= this C (0 disables)")
    ap.add_argument("--resume-gpu-temp", type=int, default=72, help="Resume once GPU temp <= this C")
    args = ap.parse_args()

    items = load_split(args.split, args.benches or None)
    basalt_hdr = {"Authorization": f"Bearer {_BASALT_KEY}"} if _BASALT_KEY else {}
    model_specs = {
        "inkling2-mini": ("http://127.0.0.1:8011/v1/chat/completions", {}, basalt_hdr),
        "qwen4-35b-a3b": ("http://127.0.0.1:8013/v1/chat/completions", {}, {}),
        "dual-motor":    ("http://127.0.0.1:8014/v1/chat/completions", {}, basalt_hdr),
        "barbatos":      ("http://127.0.0.1:8014/v1/chat/completions", {}, basalt_hdr),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ckpt_p = out_p.with_suffix(out_p.suffix + ".ckpt.jsonl")
    if args.fresh and ckpt_p.exists():
        ckpt_p.unlink()

    temp_key = round(float(args.temperature), 6)
    cached: Dict[Tuple[str, str, int, str, float], Dict[str, Any]] = {}
    if ckpt_p.exists():
        with open(ckpt_p, encoding="utf-8") as cf:
            for ln in cf:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                    ckey = (
                        str(obj["model"]),
                        str(obj["record"]["id"]),
                        int(obj["max_tokens"]),
                        str(obj["split"]),
                        round(float(obj["temp"]), 6),
                    )
                    cached[ckey] = obj["record"]
                except Exception:
                    continue

    results_map: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in args.models}
    resumed_n = sum(
        1
        for it in items
        for m in args.models
        if (m, str(it["id"]), int(it["_max_tokens"]), args.split, temp_key) in cached
    )
    conc = max(1, min(int(args.concurrency), 4))
    print(
        f"=== Standard Frontier Bench [{args.split}] n={len(items)} models={args.models} "
        f"(temp={temp_key}, resumed={resumed_n}, conc={conc}, sleep={args.sleep_between}s, max_temp={args.max_gpu_temp}C) ===",
        flush=True,
    )

    ckpt_lock = threading.Lock()
    thermal_lock = threading.Lock()
    done_counter = [0]

    def _eval_one(idx_item: Tuple[int, Dict[str, Any]]) -> None:
        idx, it = idx_item
        bench = it["benchmark"]
        max_tok = int(it["_max_tokens"])
        effort = str(it.get("effort") or "medium")
        parts = [f"[{idx:04d}/{len(items)}] {bench[:6]}:{it['id'][:18]}:"]
        ran_any_live = False
        for mname in args.models:
            key = (mname, str(it["id"]), max_tok, args.split, temp_key)
            with ckpt_lock:
                hit = cached.get(key)
            if hit is not None:
                rec = hit
                from_cache = True
            else:
                with thermal_lock:
                    wait_for_gpu_thermal(args.max_gpu_temp, args.resume_gpu_temp)
                url, extra, hdrs = model_specs[mname]
                ran_any_live = True
                from_cache = False
                try:
                    dt, content, reasoning, finish, usage = call_endpoint(
                        url, mname, it["prompt"], max_tok, effort,
                        temperature=args.temperature, extra=extra, headers=hdrs,
                    )
                    g = grade_public_item(it, content, reasoning)
                    dm = usage.get("dual_motor") or {}
                    comp_tok = int(usage.get("completion_tokens") or 0)
                    if dm:
                        motor_a_tok = int(dm.get("motor_a_tokens", 0))
                        motor_b_tok = int(dm.get("motor_b_tokens", 0))
                    elif mname == "qwen4-35b-a3b":
                        motor_a_tok = 0
                        motor_b_tok = comp_tok
                    else:
                        motor_a_tok = comp_tok
                        motor_b_tok = 0
                    rec = {
                        "id": it["id"],
                        "benchmark": bench,
                        "ok": bool(g["correct"]),
                        "pred": str(g.get("pred", ""))[:24],
                        "error": str(g.get("error", ""))[:60],
                        "finish": finish,
                        "wall_s": round(dt, 2),
                        "comp_tok": comp_tok,
                        "motor_a_tok": motor_a_tok,
                        "motor_b_tok": motor_b_tok,
                        "action": dm.get("action", "standalone"),
                        "trigger": dm.get("trigger_reason", ""),
                        "p90_u": dm.get("motor_a_p90_u", 0.0),
                        "burst4_u": dm.get("motor_a_burst4_u", 0.0),
                        "answer_u": dm.get("motor_a_answer_u", 0.0),
                        "bt": dm.get("motor_a_bt_count", 0),
                        "rc_len": dm.get("motor_a_rc_len", 0),
                        "agreement": dm.get("agreement", None),
                    }
                except Exception as exc:
                    rec = {
                        "id": it["id"], "benchmark": bench, "ok": False, "pred": "",
                        "error": f"EXC:{exc}"[:60], "finish": "error", "wall_s": 0.0,
                        "comp_tok": 0, "motor_a_tok": 0, "motor_b_tok": 0,
                        "action": "error", "trigger": "", "p90_u": 0.0,
                        "burst4_u": 0.0, "answer_u": 0.0, "bt": 0, "rc_len": 0, "agreement": None,
                    }
                if rec["finish"] != "error":
                    with ckpt_lock:
                        with open(ckpt_p, "a", encoding="utf-8") as cf:
                            cf.write(json.dumps({
                                "model": mname,
                                "split": args.split,
                                "max_tokens": max_tok,
                                "temp": temp_key,
                                "record": rec,
                            }, ensure_ascii=False) + "\n")
                            cf.flush()
                        cached[key] = rec
            with ckpt_lock:
                results_map[mname][it["id"]] = rec
            tag = "PASS" if rec["ok"] else "FAIL"
            ctag = "*" if from_cache else ""
            extra_s = f"({rec['action']},a={rec['motor_a_tok']},b={rec['motor_b_tok']})" if mname in ("dual-motor", "barbatos") else ""
            parts.append(f"{mname[:4]}={tag}{ctag}({rec['wall_s']}s{extra_s})")
        with ckpt_lock:
            done_counter[0] += 1
            print(" | ".join(parts), flush=True)
            if done_counter[0] % 50 == 0 and done_counter[0] < len(items):
                snap_res = {m: [results_map[m][x["id"]] for x in items if x["id"] in results_map[m]] for m in args.models}
                summarize_results(f"{args.split} @ {done_counter[0]}/{len(items)}", items, args.models, snap_res)
        if ran_any_live and args.sleep_between > 0:
            time.sleep(args.sleep_between)

    indexed = list(enumerate(items, 1))
    if conc == 1:
        for pair in indexed:
            _eval_one(pair)
    else:
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(_eval_one, pair) for pair in indexed]
            for f in as_completed(futs):
                f.result()

    results: Dict[str, List[Dict[str, Any]]] = {
        m: [results_map[m][it["id"]] for it in items] for m in args.models
    }

    display_results = dict(results)
    models_order = list(args.models)
    if args.baseline_json:
        base = json.loads(Path(args.baseline_json).read_text())
        item_ids = {it["id"] for it in items}
        for bm, brows in (base.get("results") or {}).items():
            if bm not in display_results:
                display_results[bm] = [r for r in brows if r["id"] in item_ids]
                models_order.insert(0, bm)

    summary = summarize_results(args.split, items, models_order, display_results)
    out_p.write_text(json.dumps({"split": args.split, "summary": summary, "results": display_results}, indent=2))
    print("SAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
