"""End-to-end verification tests for MOD-807 (pack download by VRAM rung + SHA-256 verify)
and MOD-809 (fresh-install E2E: no prior config -> probe -> match prior -> download + verify ->
atomic profile -> barbatos serve --profile -> working chat).
"""
from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import pathlib
import signal
import socket
import stat
import sys
import tempfile
import threading
import unittest
import urllib.request

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import barbatos_install  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_mock_barbatos_bin(path: pathlib.Path, invoked_log: pathlib.Path) -> None:
    """Create a runnable mock `barbatos` executable that validates `--profile` & `--model`,
    binds to `--bind`, serves `/health` and `/v1/chat/completions`, and logs its argv.
    """
    script = f"""#!{sys.executable}
import http.server, json, pathlib, sys

args = sys.argv[1:]
pathlib.Path({str(invoked_log)!r}).write_text(json.dumps(args), encoding="utf-8")
if not args or args[0] != "serve":
    sys.exit(2)

def get_arg(flag, default=None):
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            return args[idx + 1]
    return default

profile_path = pathlib.Path(get_arg("--profile", ""))
model_path = pathlib.Path(get_arg("--model", ""))
bind = get_arg("--bind", "127.0.0.1:8019")
host, port_s = bind.rsplit(":", 1)
port = int(port_s)

# Strict contract: refuse to serve unless both verified profile and verified pack exist.
profile = json.loads(profile_path.read_text(encoding="utf-8"))
assert profile.get("profile_id"), "missing profile_id"
assert profile.get("provenance", {{}}).get("pack_sha256"), "missing verified pack_sha256"
assert model_path.is_file() and model_path.stat().st_size > 0, "missing verified pack file"

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({{"status": "ok", "profile_id": profile["profile_id"]}}).encode())
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.path == "/v1/chat/completions":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {{}}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            reply = {{
                "id": "chatcmpl-mod809",
                "object": "chat.completion",
                "model": profile["profile_id"],
                "choices": [{{
                    "index": 0,
                    "message": {{
                        "role": "assistant",
                        "content": f"Verified fresh-install reply from {{profile['profile_id']}} using {{model_path.name}}."
                    }},
                    "finish_reason": "stop",
                }}],
            }}
            self.wfile.write(json.dumps(reply).encode())
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, *a):
        pass

http.server.ThreadingHTTPServer((host, port), Handler).serve_forever()
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class TestMod807And809FirstRunE2E(unittest.TestCase):
    def test_vram_rung_selection(self) -> None:
        self.assertEqual(barbatos_install.select_pack_for_vram_rung(96.0)["pack_file"], "Muse-Glimmer-1.5-30B-NVFP4.basalt")
        self.assertEqual(barbatos_install.select_pack_for_vram_rung(24.0)["pack_file"], "Muse-Glimmer-1.5-30B-NVFP4.basalt")
        self.assertEqual(barbatos_install.select_pack_for_vram_rung(12.0)["pack_file"], "Qwen4-35B-A3B-Compact-NVFP4.basalt")
        self.assertEqual(barbatos_install.select_pack_for_vram_rung(8.0)["pack_file"], "Qwen4-8B-Q4_K_M.basalt")
        self.assertIsNone(barbatos_install.select_pack_for_vram_rung(4.0))

    def test_tampered_pack_fails_closed_and_never_writes_profile_or_launches(self) -> None:
        good_bytes = b"BASALT-PACK-PAYLOAD-GOOD" * 64
        bad_bytes = b"BASALT-PACK-PAYLOAD-TAMPERED" * 64
        good_sha = hashlib.sha256(good_bytes).hexdigest()

        class TamperHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.endswith(".sha256"):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(f"{good_sha}  pack.basalt\n".encode())
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(bad_bytes)

            def log_message(self, *a):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TamperHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                cfg_dir = root / "empty-cfg"
                packs_dir = root / "empty-packs"
                invoked_log = root / "invoked.json"
                mock_bin = root / "mock-barbatos"
                _write_mock_barbatos_bin(mock_bin, invoked_log)

                args = argparse.Namespace(
                    registry=str(barbatos_install.DEFAULT_REGISTRY),
                    config_dir=str(cfg_dir),
                    packs_dir=str(packs_dir),
                    model=None,
                    profile_id=None,
                    pack_file=None,
                    hf_repo="lEWFkRAD/Barbatos-Packs",
                    hf_base_url=f"http://127.0.0.1:{srv.server_port}",
                    url=None,
                    expected_sha256=None,
                    sha256_url=None,
                    timeout_sec=10,
                    force=False,
                    barbatos_bin=str(mock_bin),
                    bind=f"127.0.0.1:{_free_port()}",
                    launch=True,
                    health_timeout_sec=5.0,
                    json=True,
                )
                hw_96g = {
                    "vendor": "nvidia",
                    "backend": "cuda",
                    "mem_class": "discrete",
                    "arch_tag": "sm_120",
                    "gpu_model": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
                    "gpu_count": 1,
                    "vram_gib": 96.0,
                    "free_vram_gib": 92.0,
                    "host_ram_gib": 128.0,
                    "bandwidth_gbps": 1792.0,
                }
                rc, summary = barbatos_install.run_first_run(args, probe_fn=lambda: hw_96g)
                self.assertEqual(rc, barbatos_install.EXIT_SHA_MISMATCH)
                self.assertFalse(summary["profile_written"])
                self.assertFalse(summary["launched"])
                self.assertFalse((cfg_dir / barbatos_install.ACTIVE_PROFILE_NAME).exists())
                self.assertFalse(invoked_log.exists(), "barbatos serve must NEVER be launched on tampered pack")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_mod809_fresh_install_e2e_no_prior_config_to_working_chat(self) -> None:
        packs = {
            "Muse-Glimmer-1.5-30B-NVFP4.basalt": b"BASALT-GLIMMER-96G" * 128,
            "Qwen4-35B-A3B-Compact-NVFP4.basalt": b"BASALT-QWEN4-12G" * 128,
        }
        shas = {k: hashlib.sha256(v).hexdigest() for k, v in packs.items()}

        class MockHFHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                name = self.path.rsplit("/", 1)[-1]
                if name.endswith(".sha256"):
                    base = name[:-7]
                    if base in shas:
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(f"{shas[base]}  {base}\n".encode())
                        return
                elif name in packs:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(packs[name])
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, *a):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHFHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            cases = [
                (
                    "blackwell-96g",
                    {
                        "vendor": "nvidia",
                        "backend": "cuda",
                        "mem_class": "discrete",
                        "arch_tag": "sm_120",
                        "gpu_model": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
                        "gpu_count": 1,
                        "vram_gib": 96.0,
                        "free_vram_gib": 90.0,
                        "host_ram_gib": 128.0,
                        "bandwidth_gbps": 1792.0,
                    },
                    "Muse-Glimmer-1.5-30B-NVFP4.basalt",
                ),
                (
                    "rtx3060-12g",
                    {
                        "vendor": "nvidia",
                        "backend": "cuda",
                        "mem_class": "discrete",
                        "arch_tag": "sm_86",
                        "gpu_model": "NVIDIA GeForce RTX 3060",
                        "gpu_count": 1,
                        "vram_gib": 12.0,
                        "free_vram_gib": 12.0,
                        "host_ram_gib": 64.0,
                        "bandwidth_gbps": 360.0,
                    },
                    "Qwen4-35B-A3B-Compact-NVFP4.basalt",
                ),
            ]

            for label, hw_probe, expected_pack in cases:
                with tempfile.TemporaryDirectory(prefix=f"mod809-{label}-") as td:
                    root = pathlib.Path(td)
                    cfg_dir = root / "fresh-config"
                    packs_dir = root / "fresh-packs"
                    invoked_log = root / "invoked.json"
                    mock_bin = root / "mock-barbatos"
                    _write_mock_barbatos_bin(mock_bin, invoked_log)
                    bind = f"127.0.0.1:{_free_port()}"

                    # Fresh profile: zero prior config or packs on disk.
                    self.assertFalse(cfg_dir.exists())
                    self.assertFalse(packs_dir.exists())

                    args = argparse.Namespace(
                        registry=str(barbatos_install.DEFAULT_REGISTRY),
                        config_dir=str(cfg_dir),
                        packs_dir=str(packs_dir),
                        model=None,
                        profile_id=None,
                        pack_file=None,
                        hf_repo="lEWFkRAD/Barbatos-Packs",
                        hf_base_url=f"http://127.0.0.1:{srv.server_port}",
                        url=None,
                        expected_sha256=None,
                        sha256_url=None,
                        timeout_sec=10,
                        force=False,
                        barbatos_bin=str(mock_bin),
                        bind=bind,
                        launch=True,
                        health_timeout_sec=10.0,
                        json=True,
                    )
                    rc, summary = barbatos_install.run_first_run(args, probe_fn=lambda hw=hw_probe: hw)
                    pid = summary.get("pid")
                    try:
                        self.assertEqual(rc, 0, msg=f"{label}: {summary}")
                        self.assertTrue(summary["profile_written"])
                        self.assertTrue(summary["launched"])
                        self.assertEqual(summary["vram_rung"]["pack_file"], expected_pack)
                        self.assertEqual(summary["pack"]["sha256"], shas[expected_pack])
                        self.assertTrue((cfg_dir / barbatos_install.ACTIVE_PROFILE_NAME).is_file())
                        self.assertTrue((cfg_dir / barbatos_install.TURBOFIT_CEILING_NAME).is_file())

                        # Verify live chat completion against the freshly launched server.
                        req = urllib.request.Request(
                            f"http://{bind}/v1/chat/completions",
                            data=json.dumps({
                                "model": summary["profile_id"],
                                "messages": [{"role": "user", "content": "Say hello"}],
                            }).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=5) as resp:
                            self.assertEqual(resp.status, 200)
                            chat_data = json.loads(resp.read().decode("utf-8"))
                        reply_text = chat_data["choices"][0]["message"]["content"]
                        self.assertIn(expected_pack, reply_text)
                        self.assertIn(summary["profile_id"], reply_text)
                    finally:
                        if pid:
                            try:
                                os.kill(pid, signal.SIGTERM)
                                os.waitpid(pid, 0)
                            except (ProcessLookupError, ChildProcessError):
                                pass
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
