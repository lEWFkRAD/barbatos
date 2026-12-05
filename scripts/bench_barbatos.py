#!/usr/bin/env python3
"""Barbatos Live Inference, Prefix Cache, ResidualQuant KV & RSI Overlay Benchmark Harness.

Benchmarks a running Barbatos server (`--url http://127.0.0.1:8012`) across:
  1. Short & medium latency / TTFT & decode tok/s (64 tok, 256 tok) via SSE streaming.
  2. Multi-turn Radix prefix cache hit latency (Turn 1 cold vs Turn 2 warm prefix).
  3. Cross-Loop ResidualQuant INT2 compaction & 3-tier KV telemetry (`/v1/kv/telemetry`).
  4. Live zero-restart Surgical MoE RSI overlay mount + Shadow A/B + promote + rollback + unload (ms).
  5. Optional head-to-head comparison against a running Basalt server (`--compare-basalt http://127.0.0.1:8010`),
     emitting a crisp Markdown scorecard.
"""
from __future__ import annotations

import argparse
import json
import secrets
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import barbatos_rsi_bridge as rsi  # noqa: E402

DEFAULT_BASALT_PACK = (
    Path.home()
    / "model-tests/basalt-inkling-20261121/models/"
    / "Inkling-2-Mini-Uncensored-Onyx-RSI-v7-TIR-s5-DFlash2-NVFP4-q8coda.basalt"
)


# ---------------------------------------------------------------------------
# HTTP & Streaming SSE Helpers
# ---------------------------------------------------------------------------


def http_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict[str, Any], float]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs: dict[str, str] = {}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(f"{base_url.rstrip('/')}{path}", data=data, headers=hdrs, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return resp.status, (json.loads(raw) if raw.strip() else {}), elapsed_ms
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return e.code, parsed, elapsed_ms


def stream_chat_completion(
    base_url: str,
    *,
    messages: list[dict[str, Any]],
    model: str,
    max_tokens: int,
    temperature: float = 0.0,
    reasoning_effort: str = "none",
    headers: Mapping[str, str] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Send a streaming `/v1/chat/completions` request and measure exact TTFT + decode throughput."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
    }
    hdrs = {"Content-Type": "application/json", "X-Basalt-TIR": "off"}
    if headers:
        hdrs.update(headers)

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )

    t0 = time.perf_counter()
    t_first: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    token_chunks = 0
    usage: dict[str, Any] = {}
    finish_reason: str | None = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"streaming chat failed with HTTP {resp.status}")
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if ev.get("usage"):
                usage = ev["usage"]

            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning_content")
                if c or r:
                    if t_first is None:
                        t_first = time.perf_counter()
                    token_chunks += 1
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]

    t_end = time.perf_counter()
    total_ms = (t_end - t0) * 1000.0
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else total_ms
    decode_s = (t_end - t_first) if t_first is not None else (t_end - t0)

    comp_tokens = int(usage.get("completion_tokens") or token_chunks)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    server_tps = usage.get("barbatos_decode_tps")

    # Client-observed decode tok/s excludes TTFT (first token already generated at t_first)
    decode_tokens = max(comp_tokens - 1, 1) if comp_tokens > 1 else comp_tokens
    client_decode_tps = (decode_tokens / decode_s) if decode_s > 1e-6 else 0.0
    e2e_tps = (comp_tokens / (total_ms / 1000.0)) if total_ms > 1e-3 else 0.0

    return {
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": comp_tokens,
        "client_decode_tps": round(client_decode_tps, 2),
        "server_decode_tps": round(float(server_tps), 2) if server_tps is not None else None,
        "e2e_tps": round(e2e_tps, 2),
        "finish_reason": finish_reason,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


# ---------------------------------------------------------------------------
# Benchmark Building Blocks
# ---------------------------------------------------------------------------


def probe_server(base_url: str, *, timeout: float = 15.0) -> dict[str, Any]:
    info: dict[str, Any] = {"url": base_url, "engine": "unknown", "model": "inkling2-mini"}
    try:
        c_h, b_h, ms_h = http_json(base_url, "/v1/health", timeout=timeout)
        info["health_ok"] = c_h == 200
        info["health_ms"] = round(ms_h, 2)
        if isinstance(b_h, dict) and b_h.get("engine"):
            info["engine"] = str(b_h["engine"])
        if isinstance(b_h, dict) and b_h.get("model"):
            info["model"] = str(b_h["model"])
    except Exception as e:
        info["health_ok"] = False
        info["health_error"] = str(e)

    try:
        c_s, b_s, _ = http_json(base_url, "/v1/status", timeout=timeout)
        if c_s == 200 and isinstance(b_s, dict):
            info["status"] = b_s
            if b_s.get("engine"):
                info["engine"] = str(b_s["engine"])
            elif "barbatos" not in b_s and b_s.get("loaded") is not None:
                info["engine"] = "basalt"
            if b_s.get("model"):
                info["model"] = str(b_s["model"])
            info["vram_used_mib"] = b_s.get("vram_used_mib")
            info["vram_total_mib"] = b_s.get("vram_total_mib")
            barbatos_sec = b_s.get("barbatos") or {}
            info["dflash2_loaded"] = barbatos_sec.get("dflash2_loaded")
            info["tir_worker_configured"] = barbatos_sec.get("tir_worker_configured")
    except Exception:
        pass

    try:
        c_m, b_m, _ = http_json(base_url, "/v1/models", timeout=timeout)
        if c_m == 200 and isinstance(b_m, dict):
            data = b_m.get("data") or []
            if data and isinstance(data[0], dict):
                info["model"] = str(data[0].get("id") or info["model"])
                if data[0].get("owned_by") == "barbatos":
                    info["engine"] = "barbatos"
    except Exception:
        pass

    return info


def fetch_kv_telemetry(base_url: str, *, token: str | None, timeout: float = 15.0) -> dict[str, Any] | None:
    hdrs = {"X-Basalt-Kernel-Token": token} if token else {}
    try:
        code, body, _ = http_json(base_url, "/v1/kv/telemetry", headers=hdrs, timeout=timeout)
        if code == 200 and isinstance(body, dict):
            return body
    except Exception:
        pass
    return None


def bench_decode_lengths(
    base_url: str,
    *,
    model: str,
    token: str | None,
    lengths: tuple[int, ...] = (64, 256),
    runs: int = 1,
    timeout: float = 120.0,
) -> dict[int, dict[str, Any]]:
    hdrs = {"X-Basalt-Kernel-Token": token} if token else {}
    prompts = {
        64: (
            "Explain in clear technical prose how a paged KV cache reduces GPU memory "
            "fragmentation during variable-length LLM serving."
        ),
        256: (
            "Write a detailed engineering design note comparing sliding-window attention (SWA) "
            "and full-context paged attention in a looped Mixture-of-Experts Transformer. "
            "Cover KV cache sizing, prefix reuse with a radix tree, copy-on-write branching, "
            "and quantized KV compaction tradeoffs."
        ),
    }

    out: dict[int, dict[str, Any]] = {}
    for max_tok in lengths:
        prompt = prompts.get(max_tok, f"Write an approximately {max_tok}-token technical summary of GPU memory hierarchy.")
        samples: list[dict[str, Any]] = []
        for r_idx in range(runs):
            # Include a tiny run nonce so each decode length run measures fresh prefill + decode
            nonce = f"[bench-len-{max_tok}-r{r_idx}-{secrets.token_hex(3)}] "
            res = stream_chat_completion(
                base_url,
                messages=[{"role": "user", "content": nonce + prompt}],
                model=model,
                max_tokens=max_tok,
                temperature=0.0,
                reasoning_effort="none",
                headers=hdrs,
                timeout=timeout,
            )
            samples.append(res)

        avg_ttft = sum(s["ttft_ms"] for s in samples) / len(samples)
        avg_total = sum(s["total_ms"] for s in samples) / len(samples)
        avg_tok = sum(s["completion_tokens"] for s in samples) / len(samples)
        avg_client_tps = sum(s["client_decode_tps"] for s in samples) / len(samples)
        srv_tps_vals = [s["server_decode_tps"] for s in samples if s["server_decode_tps"] is not None]
        avg_srv_tps = (sum(srv_tps_vals) / len(srv_tps_vals)) if srv_tps_vals else None

        out[max_tok] = {
            "runs": runs,
            "ttft_ms": round(avg_ttft, 2),
            "total_ms": round(avg_total, 2),
            "completion_tokens": round(avg_tok, 1),
            "decode_tps": round(avg_srv_tps if avg_srv_tps is not None else avg_client_tps, 2),
            "client_decode_tps": round(avg_client_tps, 2),
            "server_decode_tps": round(avg_srv_tps, 2) if avg_srv_tps is not None else None,
        }
    return out


def _build_shared_prefix_document(nonce: str, repeat_blocks: int = 24) -> str:
    """Create a ~1,500-token realistic technical specification prefix unique to this benchmark run."""
    lines = [
        f"# Barbatos Architecture Specification (Session Nonce: {nonce})",
        "You are answering concise verification questions based ONLY on the technical notes below.",
        "",
    ]
    for i in range(repeat_blocks):
        lines.append(
            f"## Module {i:02d}: Subsystem-{i:02d} Specification\n"
            f"- Partition ID: BARBATOS-PART-{i:02d} (shard_factor={(i % 4) + 1}, page_tokens=16, "
            f"fp8_bytes=262144, res2_bytes=167936, anchor_bytes=131072).\n"
            f"- Invariant {i:02d}: Every full-attention page transitions monotonically from "
            f"Fp8Exact -> LoopResidualInt2 -> LoopAnchorShared; SWA micro-state rings remain "
            f"fixed-size per active slot with zero prefix-cache growth.\n"
            f"- Verification key for section {i:02d}: SIGMA-{(i * 37 + 19) % 997:03d}.\n"
        )
    return "\n".join(lines)


def bench_radix_prefix_cache(
    base_url: str,
    *,
    model: str,
    token: str | None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    hdrs = {"X-Basalt-Kernel-Token": token} if token else {}
    nonce = secrets.token_hex(4)
    sys_doc = _build_shared_prefix_document(nonce, repeat_blocks=24)

    turn1_msgs = [
        {"role": "system", "content": sys_doc},
        {"role": "user", "content": "What is the Verification key for section 05? Reply with just the key."},
    ]
    t1 = stream_chat_completion(
        base_url,
        messages=turn1_msgs,
        model=model,
        max_tokens=32,
        temperature=0.0,
        reasoning_effort="none",
        headers=hdrs,
        timeout=timeout,
    )

    turn2_msgs = [
        {"role": "system", "content": sys_doc},
        {"role": "user", "content": "What is the Verification key for section 05? Reply with just the key."},
        {"role": "assistant", "content": t1["content"].strip() or "SIGMA-204"},
        {"role": "user", "content": "Now what is the Verification key for section 17? Reply with just the key."},
    ]
    t2 = stream_chat_completion(
        base_url,
        messages=turn2_msgs,
        model=model,
        max_tokens=32,
        temperature=0.0,
        reasoning_effort="none",
        headers=hdrs,
        timeout=timeout,
    )

    speedup = round(t1["ttft_ms"] / max(t2["ttft_ms"], 0.01), 2)
    return {
        "turn1_cold": {
            "ttft_ms": t1["ttft_ms"],
            "total_ms": t1["total_ms"],
            "prompt_tokens": t1["prompt_tokens"],
            "cached_tokens": t1["cached_tokens"],
            "completion_tokens": t1["completion_tokens"],
        },
        "turn2_warm": {
            "ttft_ms": t2["ttft_ms"],
            "total_ms": t2["total_ms"],
            "prompt_tokens": t2["prompt_tokens"],
            "cached_tokens": t2["cached_tokens"],
            "completion_tokens": t2["completion_tokens"],
        },
        "ttft_speedup_x": speedup,
    }


def _build_bench_rsi_bundle(out_path: Path, tag: str, basalt_pack: Path | None) -> str:
    """Create a valid NVFP4 BARBRSI1 bundle (real L6E0 expert if pack readable, else synthetic NVFP4)."""
    if basalt_pack and basalt_pack.is_file():
        bundle = rsi.extract_basalt_experts(basalt_pack, [(6, 0)], tag=tag, output_format="nvfp4")
        bundle.save(out_path)
        return "real_basalt_L6E0_nvfp4"

    # Synthetic valid NVFP4 payload (exact 4,478,992 B)
    nv_body = b"\x00" * (rsi.NVFP4_EXPERT_BLOB_BYTES - rsi.NVFP4_TAIL_BYTES)
    nv_tail = struct.pack("<ffff", 1e-6, 1e-6, 1e-6, 0.0)
    bundle = rsi.DeltaBundle(
        tag=tag,
        patches=[rsi.ExpertPatch(layer=6, expert=0, fmt=rsi.FMT_NVFP4, payload=nv_body + nv_tail)],
        metadata={"source": "bench_barbatos_synthetic"},
    )
    bundle.save(out_path)
    return "synthetic_L6E0_nvfp4"


def bench_rsi_overlay_lifecycle(
    base_url: str,
    *,
    model: str,
    token: str | None,
    basalt_pack: Path | None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    client = rsi.BarbatosOverlayClient(base_url, token=token, timeout=timeout)
    tag = f"bench_rsi_{secrets.token_hex(3)}"
    ov_id: int | None = None

    with tempfile.TemporaryDirectory(prefix="barbatos-bench-rsi-") as td:
        bundle_path = Path(td) / f"{tag}.krsi"
        source_kind = _build_bench_rsi_bundle(bundle_path, tag, basalt_pack)

        try:
            ov_info, mount_ms = client.load_overlay(bundle_path)
            ov_id = int(ov_info["id"])

            ab_prompt = "What is the capital of France? One word."
            base_res = client.chat_completion(
                ab_prompt,
                overlay_tag=None,
                max_tokens=16,
                temperature=0.0,
                reasoning_effort="none",
                model=model,
            )
            shadow_res = client.chat_completion(
                ab_prompt,
                overlay_tag=tag,
                max_tokens=16,
                temperature=0.0,
                reasoning_effort="none",
                model=model,
            )

            _, promote_ms = client.promote_overlay(ov_id)
            _, rollback_ms = client.rollback_to_base()
            _, unload_ms = client.unload_overlay(ov_id)
            ov_id = None

            return {
                "ok": True,
                "bundle_source": source_kind,
                "tag": tag,
                "patched_experts": ov_info.get("patched_experts", 1),
                "vram_mib": round(ov_info.get("vram_bytes", 0) / (1024.0 * 1024.0), 2),
                "mount_ms": round(mount_ms, 2),
                "shadow_ab_base_ms": base_res["elapsed_ms"],
                "shadow_ab_overlay_ms": shadow_res["elapsed_ms"],
                "shadow_ab_match": base_res["content"] == shadow_res["content"],
                "promote_ms": round(promote_ms, 2),
                "rollback_ms": round(rollback_ms, 2),
                "unload_ms": round(unload_ms, 2),
            }
        finally:
            if ov_id is not None:
                try:
                    client.rollback_to_base()
                except Exception:
                    pass
                try:
                    client.unload_overlay(ov_id)
                except Exception:
                    pass


def run_suite_for_target(
    url: str,
    *,
    token: str | None,
    model_override: str | None,
    runs: int,
    run_rsi: bool,
    basalt_pack: Path | None,
    timeout: float,
) -> dict[str, Any]:
    info = probe_server(url, timeout=min(timeout, 15.0))
    if not info.get("health_ok"):
        raise RuntimeError(f"Target {url} failed health check: {info}")
    model = model_override or info["model"]

    kv_before = fetch_kv_telemetry(url, token=token, timeout=min(timeout, 15.0))
    decode = bench_decode_lengths(url, model=model, token=token, lengths=(64, 256), runs=runs, timeout=timeout)
    prefix = bench_radix_prefix_cache(url, model=model, token=token, timeout=timeout)
    kv_after = fetch_kv_telemetry(url, token=token, timeout=min(timeout, 15.0))

    rsi_res: dict[str, Any] | None = None
    if run_rsi and info.get("engine") == "barbatos":
        try:
            rsi_res = bench_rsi_overlay_lifecycle(
                url, model=model, token=token, basalt_pack=basalt_pack, timeout=timeout
            )
        except Exception as e:
            rsi_res = {"ok": False, "error": str(e)}

    kv_summary: dict[str, Any] | None = None
    if kv_after and isinstance(kv_after.get("kv"), dict):
        after = kv_after["kv"]
        before = (kv_before or {}).get("kv", {})
        kv_summary = {
            "gpu_fp8_pages": after.get("gpu_fp8_pages", 0),
            "gpu_res2_pages": after.get("gpu_res2_pages", 0),
            "gpu_shared_pages": after.get("gpu_shared_pages", 0),
            "ram_pages": after.get("ram_pages", 0),
            "nvme_pages": after.get("nvme_pages", 0),
            "radix_cached_pages": after.get("radix_cached_pages", 0),
            "radix_hits_delta": after.get("radix_hits", 0) - before.get("radix_hits", 0),
            "radix_misses_delta": after.get("radix_misses", 0) - before.get("radix_misses", 0),
            "compactions_total": after.get("compactions", 0),
            "compactions_delta": after.get("compactions", 0) - before.get("compactions", 0),
            "bytes_saved_kib": round(after.get("bytes_saved_by_compaction", 0) / 1024.0, 1),
            "gpu_kv_mib": round(after.get("gpu_bytes_used", 0) / (1024.0 * 1024.0), 2),
            "ram_kv_mib": round(after.get("ram_bytes_used", 0) / (1024.0 * 1024.0), 2),
            "nvme_kv_mib": round(after.get("nvme_bytes_used", 0) / (1024.0 * 1024.0), 2),
            "gpu_vram_mib": kv_after.get("gpu_vram_mib"),
        }

    return {
        "server": info,
        "model": model,
        "decode": decode,
        "prefix_cache": prefix,
        "kv_telemetry": kv_summary,
        "rsi_overlay": rsi_res,
    }


# ---------------------------------------------------------------------------
# Crisp Markdown Reporting
# ---------------------------------------------------------------------------


def _fmt_ratio(barbatos_val: float | None, basalt_val: float | None, *, lower_is_better: bool) -> str:
    if barbatos_val is None or basalt_val is None or barbatos_val <= 0 or basalt_val <= 0:
        return "—"
    if lower_is_better:
        ratio = basalt_val / barbatos_val
        return f"{ratio:.2f}x faster" if ratio >= 1.0 else f"{1.0 / ratio:.2f}x slower"
    ratio = barbatos_val / basalt_val
    return f"{ratio:.2f}x"


def render_markdown_report(barbatos_res: dict[str, Any], basalt_res: dict[str, Any] | None = None) -> str:
    lines: list[str] = []
    srv = barbatos_res["server"]
    lines.append(f"# Barbatos Benchmark Report (`{srv['url']}`)")
    lines.append("")
    vram_str = (
        f"{srv['vram_used_mib']:.0f} / {srv['vram_total_mib']:.0f} MiB"
        if srv.get("vram_used_mib") is not None and srv.get("vram_total_mib") is not None
        else "n/a"
    )
    lines.append(
        f"- **Engine**: `{srv['engine']}` | **Model**: `{barbatos_res['model']}` | "
        f"**VRAM**: {vram_str} | **DFlash2**: `{srv.get('dflash2_loaded')}` | "
        f"**TIR Worker**: `{srv.get('tir_worker_configured')}`"
    )
    lines.append("")

    # 1. Decode Latency & Throughput
    lines.append("## 1. Decode Latency & Throughput")
    lines.append("")
    lines.append("| Target Length | TTFT (ms) | Total (ms) | Tokens | Decode (tok/s) |")
    lines.append("|---|---:|---:|---:|---:|")
    for length, m in sorted(barbatos_res["decode"].items()):
        lines.append(
            f"| {length} tok | {m['ttft_ms']:.1f} | {m['total_ms']:.1f} | "
            f"{m['completion_tokens']:.0f} | **{m['decode_tps']:.1f}** |"
        )
    lines.append("")

    # 2. Multi-Turn Radix Prefix Cache
    pc = barbatos_res["prefix_cache"]
    c1, w2 = pc["turn1_cold"], pc["turn2_warm"]
    lines.append("## 2. Multi-Turn Radix Prefix Cache Hit Latency")
    lines.append("")
    lines.append("| Turn | Prompt Tokens | Cached Tokens | TTFT (ms) | Total (ms) |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(
        f"| Turn 1 (Cold) | {c1['prompt_tokens']} | {c1['cached_tokens']} | "
        f"{c1['ttft_ms']:.1f} | {c1['total_ms']:.1f} |"
    )
    lines.append(
        f"| Turn 2 (Warm Prefix) | {w2['prompt_tokens']} | {w2['cached_tokens']} | "
        f"**{w2['ttft_ms']:.1f}** | {w2['total_ms']:.1f} |"
    )
    lines.append("")
    lines.append(f"- **Prefix Cache TTFT Speedup**: **{pc['ttft_speedup_x']:.2f}x**")
    lines.append("")

    # 3. Cross-Loop ResidualQuant INT2 KV Telemetry
    kv = barbatos_res.get("kv_telemetry")
    lines.append("## 3. Cross-Loop ResidualQuant INT2 & 3-Tier KV Telemetry")
    lines.append("")
    if kv:
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        lines.append(f"| GPU Pages (`Fp8Exact` / `LoopResidualInt2` / `LoopAnchorShared`) | `{kv['gpu_fp8_pages']}` / **`{kv['gpu_res2_pages']}`** / `{kv['gpu_shared_pages']}` |")
        lines.append(f"| Tier Pages (RAM / NVMe) | `{kv['ram_pages']}` / `{kv['nvme_pages']}` |")
        lines.append(f"| Compactions (Δ this run / total) | `+{kv['compactions_delta']}` / `{kv['compactions_total']}` |")
        lines.append(f"| Bytes Saved by ResidualQuant | **{kv['bytes_saved_kib']:.1f} KiB** |")
        lines.append(f"| Radix Cached Pages (hits Δ / misses Δ) | `{kv['radix_cached_pages']}` (`+{kv['radix_hits_delta']}` / `+{kv['radix_misses_delta']}`) |")
        lines.append(f"| Tier Memory (GPU / RAM / NVMe) | `{kv['gpu_kv_mib']:.2f}` / `{kv['ram_kv_mib']:.2f}` / `{kv['nvme_kv_mib']:.2f}` MiB |")
    else:
        lines.append("_`/v1/kv/telemetry` unavailable (missing kernel token or non-Barbatos endpoint)._")
    lines.append("")

    # 4. Live Zero-Restart RSI Overlay Lifecycle
    ov = barbatos_res.get("rsi_overlay")
    lines.append("## 4. Live Zero-Restart Surgical MoE RSI Overlay Latency")
    lines.append("")
    if ov and ov.get("ok"):
        lines.append("| Operation | Latency (ms) | Notes |")
        lines.append("|---|---:|---|")
        lines.append(f"| Mount (`POST /v1/rsi/overlays/load`) | **{ov['mount_ms']:.2f}** | `{ov['bundle_source']}` ({ov['vram_mib']:.2f} MiB VRAM) |")
        lines.append(f"| Shadow A/B (`X-Barbatos-Overlay`) | {ov['shadow_ab_overlay_ms']:.1f} | base={ov['shadow_ab_base_ms']:.1f} ms, match=`{ov['shadow_ab_match']}` |")
        lines.append(f"| Promote (`POST .../promote`) | **{ov['promote_ms']:.2f}** | atomic pointer-table swap, zero restart |")
        lines.append(f"| Rollback (`POST .../rollback`) | **{ov['rollback_ms']:.2f}** | instant revert to `OverlayId(0)` |")
        lines.append(f"| Unload (`DELETE .../:id`) | {ov['unload_ms']:.2f} | refcounted VRAM reclamation |")
    elif ov:
        lines.append(f"_Skipped / failed: `{ov.get('error')}`_")
    else:
        lines.append("_Skipped (`--skip-rsi`)._")
    lines.append("")

    # 5. Head-to-Head Comparison Table (Barbatos vs Basalt)
    if basalt_res is not None:
        kd64, bd64 = barbatos_res["decode"][64], basalt_res["decode"][64]
        kd256, bd256 = barbatos_res["decode"][256], basalt_res["decode"][256]
        kp, bp = barbatos_res["prefix_cache"], basalt_res["prefix_cache"]
        lines.append(f"## 5. Head-to-Head: Barbatos (`{barbatos_res['server']['url']}`) vs Basalt (`{basalt_res['server']['url']}`)")
        lines.append("")
        lines.append("| Benchmark Metric | Barbatos | Basalt | Barbatos vs Basalt |")
        lines.append("|---|---:|---:|---:|")
        lines.append(f"| 64-tok TTFT (ms) | {kd64['ttft_ms']:.1f} | {bd64['ttft_ms']:.1f} | {_fmt_ratio(kd64['ttft_ms'], bd64['ttft_ms'], lower_is_better=True)} |")
        lines.append(f"| 64-tok Decode (tok/s) | {kd64['decode_tps']:.1f} | {bd64['decode_tps']:.1f} | {_fmt_ratio(kd64['decode_tps'], bd64['decode_tps'], lower_is_better=False)} |")
        lines.append(f"| 256-tok TTFT (ms) | {kd256['ttft_ms']:.1f} | {bd256['ttft_ms']:.1f} | {_fmt_ratio(kd256['ttft_ms'], bd256['ttft_ms'], lower_is_better=True)} |")
        lines.append(f"| 256-tok Decode (tok/s) | {kd256['decode_tps']:.1f} | {bd256['decode_tps']:.1f} | {_fmt_ratio(kd256['decode_tps'], bd256['decode_tps'], lower_is_better=False)} |")
        lines.append(f"| Multi-Turn Cold TTFT (ms) | {kp['turn1_cold']['ttft_ms']:.1f} | {bp['turn1_cold']['ttft_ms']:.1f} | {_fmt_ratio(kp['turn1_cold']['ttft_ms'], bp['turn1_cold']['ttft_ms'], lower_is_better=True)} |")
        lines.append(f"| Multi-Turn Warm Prefix TTFT (ms) | {kp['turn2_warm']['ttft_ms']:.1f} | {bp['turn2_warm']['ttft_ms']:.1f} | {_fmt_ratio(kp['turn2_warm']['ttft_ms'], bp['turn2_warm']['ttft_ms'], lower_is_better=True)} |")
        lines.append(f"| Prefix Cache Speedup | {kp['ttft_speedup_x']:.2f}x | {bp['ttft_speedup_x']:.2f}x | — |")
        if ov and ov.get("ok"):
            lines.append(f"| Live RSI Overlay Mount (ms) | **{ov['mount_ms']:.2f}** | N/A (repatch + restart) | Zero-restart |")
            lines.append(f"| Live RSI Promote / Rollback (ms) | **{ov['promote_ms']:.2f} / {ov['rollback_ms']:.2f}** | N/A | Atomic swap |")
        if kv:
            lines.append(f"| ResidualQuant INT2 Pages / Saved | `{kv['gpu_res2_pages']}` ({kv['bytes_saved_kib']:.1f} KiB) | N/A (FP8 only) | Native INT2 |")
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Barbatos Benchmark Harness (Latency, Radix Prefix, ResidualQuant KV, Live RSI)")
    ap.add_argument("--url", default="http://127.0.0.1:8012", help="Running Barbatos server URL (default: http://127.0.0.1:8012)")
    ap.add_argument("--token-file", type=Path, default=None, help="Kernel HMAC token file for /v1/kv/telemetry & /v1/rsi/*")
    ap.add_argument("--compare-basalt", type=str, default=None, help="Optional Basalt server URL (e.g. http://127.0.0.1:8010) for head-to-head table")
    ap.add_argument("--model", type=str, default=None, help="Override model ID sent in chat requests")
    ap.add_argument("--basalt-pack", type=Path, default=DEFAULT_BASALT_PACK, help="Optional .basalt pack for real L6E0 RSI bundle extraction")
    ap.add_argument("--runs", type=int, default=1, help="Repetitions per decode length benchmark (default: 1)")
    ap.add_argument("--skip-rsi", action="store_true", help="Skip live RSI overlay mount/promote/rollback benchmark")
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout in seconds")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to save full JSON results")
    args = ap.parse_args(argv)

    token = rsi.read_kernel_token(args.token_file)
    pack = args.basalt_pack if (args.basalt_pack and args.basalt_pack.is_file()) else None

    barbatos_res = run_suite_for_target(
        args.url,
        token=token,
        model_override=args.model,
        runs=max(1, args.runs),
        run_rsi=not args.skip_rsi,
        basalt_pack=pack,
        timeout=args.timeout,
    )

    basalt_res: dict[str, Any] | None = None
    if args.compare_basalt:
        basalt_res = run_suite_for_target(
            args.compare_basalt,
            token=token,
            model_override=args.model,
            runs=max(1, args.runs),
            run_rsi=False,
            basalt_pack=None,
            timeout=args.timeout,
        )

    md = render_markdown_report(barbatos_res, basalt_res)
    print(md)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"barbatos": barbatos_res, "basalt": basalt_res}
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON report -> {args.json_out}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
