#!/usr/bin/env python3
"""Comprehensive live Modesty + 4-Tab LRU Warm Cache + Chunked Prefill + TIR + RSI Soak Test (:8012)."""

from __future__ import annotations

import json
import os
import secrets
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL_PATH = Path(
    "/home/jeffrey-watts/model-tests/basalt-inkling-20261121/models/"
    "Inkling-2-Mini-Uncensored-Onyx-RSI-v7-TIR-s5-DFlash2-NVFP4-q8coda.basalt"
)
BARBATOS_BIN = Path("/home/jeffrey-watts/barbatos/target/release/barbatos")
BIND = "127.0.0.1:8012"
BASE_URL = f"http://{BIND}"


def http_json(path: str, *, method: str = "GET", headers: dict | None = None, body: dict | None = None, timeout: float = 120.0):
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {"Content-Type": "application/json"} if data is not None else {}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(BASE_URL + path, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def stream_chat(messages: list[dict], *, session_id: str | None = None, max_tokens: int = 64, headers_extra: dict | None = None):
    payload = {
        "model": "inkling2",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "stream": True,
    }
    hdrs = {"Content-Type": "application/json"}
    if session_id:
        hdrs["X-Basalt-Session"] = session_id
    if headers_extra:
        hdrs.update(headers_extra)
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers=hdrs,
    )
    t0 = time.perf_counter()
    ttft_ms = None
    max_gap_ms = 0.0
    prev_t = None
    text = []
    usage = {}
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d == "[DONE]":
                break
            obj = json.loads(d)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    now = time.perf_counter()
                    if ttft_ms is None:
                        ttft_ms = (now - t0) * 1000.0
                    if prev_t is not None:
                        gap = (now - prev_t) * 1000.0
                        if gap > max_gap_ms:
                            max_gap_ms = gap
                    prev_t = now
                    text.append(piece)
    return {
        "text": "".join(text),
        "usage": usage,
        "ttft_ms": ttft_ms or 0.0,
        "max_gap_ms": max_gap_ms,
        "elapsed_s": time.perf_counter() - t0,
    }


def build_live_rsi_bundle(out_path: Path, tag: str = "soak_l6e0") -> None:
    with open(MODEL_PATH, "rb") as f:
        hdr = f.read(64)
        _, _, nsec, _ = struct.unpack("<8sIIQ", hdr[:24])
        secs = {}
        for _ in range(nsec):
            ent = f.read(128)
            name = ent[:64].split(b"\0", 1)[0].decode()
            off, sz = struct.unpack("<QQ", ent[64:80])
            secs[name] = (off, sz)
        f.seek(secs["experts.layout"][0])
        layout = f.read(secs["experts.layout"][1]).decode()
        exp_off = exp_sz = None
        for line in layout.splitlines():
            t = line.strip()
            if not t or t.startswith("#"):
                continue
            parts = t.split()
            if int(parts[0]) == 6:
                exp_off, exp_sz = int(parts[3]), int(parts[4])
                break
        assert exp_off is not None and exp_sz == 4478992
        f.seek(secs["experts"][0] + exp_off)
        blob = f.read(exp_sz)

    tag_b = tag.encode("utf-8")
    with open(out_path, "wb") as out:
        out.write(b"BARBRSI1")
        out.write(struct.pack("<IIIII", 1, 0, len(tag_b), 0, 1))
        out.write(tag_b)
        out.write(struct.pack("<HHB3xQ", 6, 0, 1, len(blob)))
        out.write(blob)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="barbatos_soak_") as td:
        td_path = Path(td)
        tok_path = td_path / "tir.token"
        token = secrets.token_hex(32)
        tok_path.write_text(token)
        os.chmod(tok_path, 0o600)

        bundle_path = td_path / "soak.barbatosrsi"
        build_live_rsi_bundle(bundle_path)

        cmd = [
            str(BARBATOS_BIN),
            "serve",
            "--model", str(MODEL_PATH),
            "--bind", BIND,
            "--load-dflash2",
            "--tir-kernel-token-file", str(tok_path),
            "--auto-spawn-tir-worker",
        ]
        log_path = td_path / "barbatos_soak.log"
        with open(log_path, "wb") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            t0 = time.perf_counter()
            ready = False
            for _ in range(90):
                try:
                    code, st = http_json("/v1/status", timeout=5.0)
                    if code == 200 and st.get("loaded"):
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            assert ready, f"server failed to start:\n{log_path.read_text(errors='replace')}"
            print(f"[SOAK 1/5] Ready in {time.perf_counter() - t0:.2f}s | dflash2={st['barbatos']['dflash2_loaded']} tir_worker={st['barbatos']['tir_worker_configured']}")

            # 1. Test 4-Slot LRU Warm Multi-Tab Session Cache!
            tabs = [
                ("modesty-tab-A", "You are helping with Rust systems programming. Remember the codeword ALPHA-771. Confirm briefly."),
                ("modesty-tab-B", "You are helping with CUDA Blackwell kernels. Remember the codeword BETA-882. Confirm briefly."),
                ("modesty-tab-C", "You are helping with paged KV caches. Remember the codeword GAMMA-993. Confirm briefly."),
                ("modesty-tab-D", "You are helping with speculative decoding. Remember the codeword DELTA-444. Confirm briefly."),
            ]
            histories: dict[str, list[dict]] = {}
            for sid, prompt in tabs:
                msgs = [{"role": "user", "content": prompt}]
                r = stream_chat(msgs, session_id=sid, max_tokens=24)
                assert len(r["text"]) > 0, f"empty reply for {sid}"
                msgs.append({"role": "assistant", "content": r["text"]})
                histories[sid] = msgs

            _, st_mid = http_json("/v1/status")
            warm_n = st_mid["barbatos"]["perf"]["warm_sessions_cached"]
            assert warm_n == 4, f"expected 4 warm sessions cached, got {warm_n}"

            # Now hit ALL 4 tabs on Turn 2 in reverse order and verify EVERY ONE gets a warm prefix cache hit!
            hit_summary = []
            for sid, _ in reversed(tabs):
                msgs = list(histories[sid])
                msgs.append({"role": "user", "content": "What was the exact codeword I asked you to remember?"})
                r2 = stream_chat(msgs, session_id=sid, max_tokens=24)
                cached = (r2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                assert cached > 10, f"expected warm cache hit on {sid}, got cached_tokens={cached}, usage={r2['usage']}"
                hit_summary.append(f"{sid}:cached={cached},ttft={r2['ttft_ms']:.1f}ms")
            print(f"[SOAK 2/5] 4-Slot LRU Warm Cache 4/4 HITS: {' | '.join(hit_summary)}")

            # 2. Test Chunked Prefill Interleaving (1,400-token prompt while 2 decoders stream concurrently!)
            long_doc = ("In looped transformer KV caching, split-state pages separate sliding-window rings from full-attention pages. " * 75)
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_dec1 = pool.submit(
                    stream_chat,
                    [{"role": "user", "content": "Write a detailed Python binary search tree class with insert, search, and inorder traversal."}],
                    max_tokens=128,
                )
                f_dec2 = pool.submit(
                    stream_chat,
                    [{"role": "user", "content": "Write a detailed Rust LRU cache struct with get and put methods."}],
                    max_tokens=128,
                )
                time.sleep(0.12)
                f_long = pool.submit(
                    stream_chat,
                    [{"role": "user", "content": f"Summarize this architecture document in 2 sentences:\n\n{long_doc}"}],
                    max_tokens=48,
                )
                r_d1 = f_dec1.result()
                r_d2 = f_dec2.result()
                r_lg = f_long.result()
            assert len(r_d1["text"]) > 20 and len(r_d2["text"]) > 20 and len(r_lg["text"]) > 10
            print(
                f"[SOAK 3/5] Chunked Prefill Interleaving OK: long_prompt={r_lg['usage'].get('prompt_tokens')} tok "
                f"(ttft={r_lg['ttft_ms']:.0f}ms) | dec1 max_gap={r_d1['max_gap_ms']:.0f}ms, dec2 max_gap={r_d2['max_gap_ms']:.0f}ms"
            )

            # 3. Test Live RSI Overlay Mount + Promote + Concurrent c=4 + Rollback + Unload
            auth_h = {"X-Basalt-Kernel-Token": token}
            code, m_res = http_json("/v1/rsi/overlays/load", method="POST", headers=auth_h, body={"path": str(bundle_path)})
            assert code == 200
            ov_id = m_res["overlay"]["id"]
            code, _ = http_json(f"/v1/rsi/overlays/{ov_id}/promote", method="POST", headers=auth_h)
            assert code == 200

            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(
                        stream_chat,
                        [{"role": "user", "content": f"Compute {10 + i} * {20 + i} step by step."}],
                        max_tokens=48,
                        headers_extra={"X-Barbatos-Overlay": "soak_l6e0"},
                    )
                    for i in range(4)
                ]
                c4_res = [f.result() for f in futs]
            assert all(len(r["text"]) > 5 for r in c4_res)
            code, _ = http_json("/v1/rsi/overlays/rollback", method="POST", headers=auth_h)
            assert code == 200
            code, _ = http_json(f"/v1/rsi/overlays/{ov_id}", method="DELETE", headers=auth_h)
            assert code == 200
            print(f"[SOAK 4/5] Live RSI Overlay + Concurrent c=4 Routed + Rollback + Unload PASS (ov_id={ov_id})")

            # 4. Verify zero slot leaks & healthy perf telemetry
            _, st_end = http_json("/v1/status")
            kv = st_end["barbatos"]["kv"]
            perf = st_end["barbatos"]["perf"]
            assert perf["active_turns"] == 0, f"leaked active_turns: {perf}"
            assert kv["active_slots"] <= 4, f"unexpected active_slots (only <=4 warm allowed): {kv['active_slots']}"
            print(
                f"[SOAK 5/5] Telemetry Clean: active_turns=0, active_slots={kv['active_slots']} "
                f"(warm={perf['warm_sessions_cached']}), graph_replays={perf['cuda_graph_replays']}, "
                f"batched_spec_steps={perf['batched_spec_steps']}, df2_blocks={perf['dflash2_blocks']}"
            )
            return 0
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
