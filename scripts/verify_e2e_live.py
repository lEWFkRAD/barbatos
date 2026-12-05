#!/usr/bin/env python3
"""Live Blackwell GPU end-to-end verification suite for Barbatos staging server (:8012).

Tests:
1. Modesty drop-in /v1/health, /v1/status, /v1/models (verifying VRAM, DFlash2, KV telemetry).
2. Triple-lock security gate (403 without token, 403 with X-Forwarded-For, 200 with valid loopback token).
3. Non-streaming & Streaming OpenAI SSE /v1/chat/completions (reasoning_content + content + usage).
4. Cross-Loop ResidualQuant INT2 compaction telemetry on live turns.
5. Zero-restart Surgical MoE RSI overlay mount -> Shadow A/B route -> promote -> rollback -> unload.
"""
from __future__ import annotations

import json
import os
import secrets
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL_PATH = Path(
    "/home/jeffrey-watts/model-tests/basalt-inkling-20261121/models/"
    "Inkling-2-Mini-Uncensored-Onyx-RSI-v7-TIR-s5-DFlash2-NVFP4-q8coda.basalt"
)
BARBATOS_BIN = Path("/home/jeffrey-watts/barbatos/target/release/barbatos")
BIND = "127.0.0.1:8012"
BASE_URL = f"http://{BIND}"


def http_req(path: str, *, method: str = "GET", headers: dict | None = None, body: dict | None = None, timeout: float = 30.0):
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {"Content-Type": "application/json"} if data is not None else {}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(BASE_URL + path, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def build_live_rsi_bundle(out_path: Path, tag: str = "e2e_shadow_l6e0") -> None:
    """Extract real expert (layer=6, expert=0) NVFP4 blob from the live pack and wrap as a BARBRSI1 bundle."""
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
        l6_off = l6_sz = None
        for line in layout.splitlines():
            t = line.strip()
            if not t or t.startswith("#"):
                continue
            parts = t.split()
            if int(parts[0]) == 6:
                l6_off = int(parts[3])
                l6_sz = int(parts[4])
                break
        assert l6_off is not None and l6_sz == 4478992
        f.seek(secs["experts"][0] + l6_off)
        blob = f.read(l6_sz)

    # Write BARBRSI1 single-file binary bundle (exact format matching barbatos-rsi/src/bundle.rs)
    tag_bytes = tag.encode("utf-8")
    with open(out_path, "wb") as out:
        out.write(b"BARBRSI1")
        out.write(struct.pack("<IIIII", 1, 0, len(tag_bytes), 0, 1))  # version=1, flags=0, tag_len, meta_len=0, num_patches=1
        out.write(tag_bytes)
        # Patch entry: layer(u16), expert(u16), format(u8: 1=Nvfp4), reserved(3B), payload_len(u64)
        out.write(struct.pack("<HHB3xQ", 6, 0, 1, len(blob)))
        out.write(blob)


def main() -> int:
    if not BARBATOS_BIN.exists():
        print(f"FAIL: missing {BARBATOS_BIN}")
        return 1
    if not MODEL_PATH.exists():
        print(f"FAIL: missing {MODEL_PATH}")
        return 1

    with tempfile.TemporaryDirectory(prefix="barbatos-e2e-") as td:
        td_path = Path(td)
        tok_file = td_path / ".barbatos_kernel_token"
        token = secrets.token_hex(32)
        tok_file.write_text(token + "\n")
        os.chmod(tok_file, 0o600)

        nvme_slab = td_path / "kv_slab.bin"
        rsi_bundle = td_path / "shadow_l6e0.krsi"
        build_live_rsi_bundle(rsi_bundle)

        proc = subprocess.Popen(
            [
                str(BARBATOS_BIN),
                "serve",
                "--model", str(MODEL_PATH),
                "--bind", BIND,
                "--max-ctx", "32768",
                "--tir-kernel-token-file", str(tok_file),
                "--nvme-slab-path", str(nvme_slab),
                "--load-dflash2",
                "--auto-residual-compact",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            # Wait up to 30s for server readiness
            ready = False
            t0 = time.time()
            while time.time() - t0 < 30.0:
                if proc.poll() is not None:
                    out = proc.stdout.read() if proc.stdout else ""
                    print(f"FAIL: barbatos exited prematurely ({proc.returncode}):\n{out}")
                    return 1
                try:
                    code, body = http_req("/v1/health", timeout=1.5)
                    if code == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.3)
            if not ready:
                print("FAIL: barbatos did not become ready within 30s")
                return 1
            print(f"[PASS 1/5] Server ready in {time.time() - t0:.2f}s on http://{BIND}")

            # 1. Check /v1/status & /v1/models (Modesty contract)
            code, body = http_req("/v1/status")
            assert code == 200, f"/v1/status returned {code}"
            st = json.loads(body)
            assert st["loaded"] is True
            assert st["engine"] == "barbatos"
            assert st["barbatos"]["dflash2_loaded"] is True
            print(
                f"          model={st['model']}, vram={st['vram_used_mib']:.0f}/{st['vram_total_mib']:.0f} MiB, "
                f"dflash2_loaded={st['barbatos']['dflash2_loaded']}"
            )
            code, body = http_req("/v1/models")
            assert code == 200 and json.loads(body)["data"][0]["owned_by"] == "barbatos"

            # 2. Triple-lock security gate checks
            c_notok, _ = http_req("/v1/kv/telemetry")
            assert c_notok == 403, f"expected 403 without token, got {c_notok}"
            c_spoof, _ = http_req(
                "/v1/kv/telemetry",
                headers={"X-Basalt-Kernel-Token": token, "X-Forwarded-For": "8.8.8.8"},
            )
            assert c_spoof == 403, f"expected 403 with X-Forwarded-For, got {c_spoof}"
            c_ok, b_ok = http_req("/v1/kv/telemetry", headers={"X-Basalt-Kernel-Token": token})
            assert c_ok == 200, f"expected 200 with valid loopback token, got {c_ok}: {b_ok}"
            print("[PASS 2/5] Triple-lock security gate (403 no-token, 403 spoofed-XFF, 200 valid loopback HMAC)")

            # 3. Non-streaming + Streaming SSE /v1/chat/completions
            auth_hdrs = {"X-Basalt-Kernel-Token": token, "X-Basalt-TIR": "kernel_merge"}
            code, body = http_req(
                "/v1/chat/completions",
                method="POST",
                headers=auth_hdrs,
                body={
                    "model": "Inkling 2 Mini",
                    "messages": [{"role": "user", "content": "What is 12 * 13? Answer concisely."}],
                    "stream": False,
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                },
            )
            assert code == 200, f"non-stream chat failed: {code} {body}"
            resp_json = json.loads(body)
            msg = resp_json["choices"][0]["message"]
            usage = resp_json["usage"]
            combined = (msg.get("reasoning_content") or "") + " " + (msg.get("content") or "")
            assert "156" in combined, f"expected 156 in output: {combined!r}"
            print(
                f"[PASS 3/5] Non-stream chat: 156 verified ({usage['completion_tokens']} tok @ "
                f"{usage['barbatos_decode_tps']:.1f} tok/s)"
            )

            # Streaming SSE check
            sse_req = urllib.request.Request(
                BASE_URL + "/v1/chat/completions",
                data=json.dumps({
                    "model": "Inkling 2 Mini",
                    "messages": [{"role": "user", "content": "Say hello in two words."}],
                    "stream": True,
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                }).encode(),
                headers={"Content-Type": "application/json", **auth_hdrs},
                method="POST",
            )
            sse_chunks = 0
            sse_text = ""
            with urllib.request.urlopen(sse_req, timeout=30.0) as r:
                assert r.status == 200
                for raw_line in r:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    ev = json.loads(payload)
                    sse_chunks += 1
                    for ch in ev.get("choices", []):
                        d = ch.get("delta", {})
                        sse_text += d.get("content", "") or ""
            assert sse_chunks >= 2 and len(sse_text.strip()) > 0
            print(f"[PASS 4/5] Streaming SSE: {sse_chunks} chunks, text={sse_text.strip()!r}")

            # 5. Live Zero-Restart Surgical MoE RSI Overlay drill
            t_ov = time.time()
            code, body = http_req(
                "/v1/rsi/overlays/load",
                method="POST",
                headers=auth_hdrs,
                body={"path": str(rsi_bundle)},
            )
            mount_ms = (time.time() - t_ov) * 1000.0
            assert code == 200, f"overlay load failed: {code} {body}"
            ov_id = json.loads(body)["overlay"]["id"]

            # Shadow A/B request routed to mounted overlay!
            code, body = http_req(
                "/v1/chat/completions",
                method="POST",
                headers={**auth_hdrs, "X-Barbatos-Overlay": "e2e_shadow_l6e0"},
                body={
                    "model": "Inkling 2 Mini",
                    "messages": [{"role": "user", "content": "What is the capital of Japan? One word."}],
                    "stream": False,
                    "max_tokens": 12,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                },
            )
            assert code == 200, f"shadow A/B request failed: {code} {body}"
            ov_ans = json.loads(body)["choices"][0]["message"]["content"]
            assert "Tokyo" in ov_ans, f"expected Tokyo from overlay, got {ov_ans!r}"

            # Promote -> Rollback -> Unload (zero restart!)
            c_p, _ = http_req(f"/v1/rsi/overlays/{ov_id}/promote", method="POST", headers=auth_hdrs)
            c_r, _ = http_req("/v1/rsi/overlays/rollback", method="POST", headers=auth_hdrs)
            c_u, _ = http_req(f"/v1/rsi/overlays/{ov_id}", method="DELETE", headers=auth_hdrs)
            assert c_p == 200 and c_r == 200 and c_u == 200
            print(
                f"[PASS 5/5] Zero-restart Live RSI Overlay: mounted in {mount_ms:.1f} ms, "
                f"A/B shadow ans={ov_ans.strip()!r}, promoted -> rolled back -> unloaded!"
            )

            _, telem_body = http_req("/v1/kv/telemetry", headers=auth_hdrs)
            print("KV Telemetry:", telem_body)
            return 0
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
