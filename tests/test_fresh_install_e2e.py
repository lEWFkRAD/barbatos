#!/usr/bin/env python3
"""MOD-809 fresh-install E2E tests (GPU-less, offline).

Drives scripts/fresh_install_e2e.py against a real local HTTP pack server
and a fake ``barbatos`` binary that records its argv and serves the same
/health, /v1/models, /v1/chat/completions surface ``barbatos serve`` does.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "fresh_install_e2e.py"

FAKE_BARBATOS = r'''#!/usr/bin/env python3
import json, os, sys
import pathlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

argv = sys.argv[1:]
record = {"argv": argv}
for i, a in enumerate(argv):
    if a in ("--bind", "--profile", "--model") and i + 1 < len(argv):
        record[a.strip("-")] = argv[i + 1]
if os.environ.get("FAKE_BARBATOS_RECORD"):
    with open(os.environ["FAKE_BARBATOS_RECORD"], "w") as fh:
        json.dump(record, fh)
host, _, port = record["bind"].rpartition(":")
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path in ("/health", "/v1/health"): self._json({"status": "ok"})
        elif self.path == "/v1/models": self._json({"data": [{"id": "barbatos"}]})
        else: self.send_error(404)
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0")); self.rfile.read(n)
        self._json({"choices": [{"message": {"role": "assistant",
                        "content": "hello from fresh install"}}]})
if os.environ.get("FAKE_BARBATOS_NOISY_BYTES"):
    sys.stdout.write("x" * int(os.environ["FAKE_BARBATOS_NOISY_BYTES"]) + "\n")
    sys.stdout.flush()
ThreadingHTTPServer((host, int(port)), H).serve_forever()
'''
import pathlib as _p  # noqa: E402


class _PackHandler(BaseHTTPRequestHandler):
    pack_bytes = b"fake-pack-bytes-mod809"
    def log_message(self, *a): pass
    def do_GET(self):
        body = self.pack_bytes
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)


class TestFreshInstallE2E(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.config_dir = self.root / "config"
        self.fake_bin = self.root / "barbatos"
        self.fake_bin.write_text(FAKE_BARBATOS, encoding="utf-8")
        self.fake_bin.chmod(0o755)
        self.record = self.root / "record.json"
        self.pack_sha = hashlib.sha256(_PackHandler.pack_bytes).hexdigest()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _PackHandler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.pack_url = f"http://127.0.0.1:{self.server.server_address[1]}/pack.basalt"

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.tmp.cleanup()

    def _run(self, *extra):
        env = dict(__import__("os").environ,
                   FAKE_BARBATOS_RECORD=str(self.record))
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--config-dir", str(self.config_dir),
             "--barbatos-bin", str(self.fake_bin), *extra],
            capture_output=True, text=True, env=env, timeout=120)

    def test_full_chain_no_prior_config_to_chat(self):
        proc = self._run("--pack-url", self.pack_url,
                         "--pack-sha256", self.pack_sha)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        report = json.JSONDecoder().raw_decode(proc.stdout[proc.stdout.index("{"):])[0]
        steps = [s["step"] for s in report["steps"]]
        self.assertEqual(steps[:4], ["fresh-config", "probe-match-profile",
                                     "pack-download-verify", "serve-health"])
        self.assertIn("chat", steps)
        active = json.loads((self.config_dir / "active-profile.json").read_text())
        self.assertTrue(active["provenance"]["profile_sha256"])
        rec = json.loads(self.record.read_text())
        self.assertEqual(rec["profile"], str(self.config_dir / "active-profile.json"))
        pack_dest = self.config_dir / "packs" / "pack.basalt"
        self.assertTrue(pack_dest.exists())
        self.assertFalse(pathlib.Path(str(pack_dest) + ".part").exists())
        self.assertEqual(hashlib.sha256(pack_dest.read_bytes()).hexdigest(),
                         self.pack_sha)

    def test_tampered_pack_fails_closed_no_serve(self):
        proc = self._run("--pack-url", self.pack_url,
                         "--pack-sha256", "0" * 64)
        self.assertEqual(proc.returncode, 1, msg=proc.stdout)
        self.assertFalse((self.config_dir / "packs" / "pack.basalt").exists())
        self.assertFalse((self.config_dir / "packs" / "pack.basalt.part").exists())
        self.assertFalse(self.record.exists(), "serve must not launch on bad pack")

    def test_skip_serve_proves_profile_only(self):
        proc = self._run("--skip-serve")
        self.assertEqual(proc.returncode, 2, msg=proc.stderr + proc.stdout)
        self.assertTrue((self.config_dir / "active-profile.json").exists())

    def test_serve_without_pack_url_refused_no_model_none(self):
        proc = self._run()
        self.assertEqual(proc.returncode, 1, msg=proc.stdout)
        self.assertIn("--pack-url is required", proc.stderr)
        self.assertFalse(self.record.exists(), "serve must not launch without --pack-url")

    def test_max_pack_bytes_fails_closed_before_serve(self):
        proc = self._run("--pack-url", self.pack_url,
                         "--pack-sha256", self.pack_sha,
                         "--max-pack-bytes", "5")
        self.assertEqual(proc.returncode, 1, msg=proc.stdout)
        self.assertIn("--max-pack-bytes", proc.stderr)
        self.assertFalse((self.config_dir / "packs" / "pack.basalt").exists())
        self.assertFalse((self.config_dir / "packs" / "pack.basalt.part").exists())
        self.assertFalse(self.record.exists())

    def test_noisy_server_stdout_does_not_deadlock(self):
        env = dict(__import__("os").environ,
                   FAKE_BARBATOS_RECORD=str(self.record),
                   FAKE_BARBATOS_NOISY_BYTES=str(256 * 1024))
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--config-dir", str(self.config_dir),
             "--barbatos-bin", str(self.fake_bin),
             "--pack-url", self.pack_url, "--pack-sha256", self.pack_sha],
            capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)

    def test_disallowed_schemes_and_redirects_rejected(self):
        for bad_url in (
            "http://example.com/pack.basalt",
            "ftp://example.com/pack.basalt",
        ):
            cfg = self.root / f"cfg_{abs(hash(bad_url))}"
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--config-dir", str(cfg),
                 "--barbatos-bin", str(self.fake_bin),
                 "--pack-url", bad_url, "--pack-sha256", self.pack_sha],
                capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 1, msg=proc.stdout)
            self.assertIn("unsupported pack URL scheme/host", proc.stderr)
            self.assertFalse(self.record.exists())

        for target in ("http://example.com/evil.basalt", "file:///etc/passwd"):
            class RedirectHandler(BaseHTTPRequestHandler):
                def log_message(self, *a): pass
                def do_GET(self):
                    self.send_response(302)
                    self.send_header("Location", target)
                    self.end_headers()

            srv = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                cfg = self.root / f"cfg_redir_{abs(hash(target))}"
                proc = subprocess.run(
                    [sys.executable, str(SCRIPT), "--config-dir", str(cfg),
                     "--barbatos-bin", str(self.fake_bin),
                     "--pack-url", f"http://127.0.0.1:{srv.server_address[1]}/pack.basalt",
                     "--pack-sha256", self.pack_sha],
                    capture_output=True, text=True, timeout=30)
                self.assertEqual(proc.returncode, 1, msg=proc.stdout)
                self.assertTrue(
                    "unsupported pack URL scheme/host" in proc.stderr
                    or "is not allowed" in proc.stderr,
                    msg=proc.stderr,
                )
                self.assertFalse(self.record.exists())
            finally:
                srv.shutdown()
                srv.server_close()

    def test_url_path_traversal_rejected(self):
        for bad_url in (
            "https://example.com/a/..",
            "https://example.com/a/.",
            "https://example.com/a/foo%5cbar.basalt",
        ):
            cfg = self.root / f"cfg_trav_{abs(hash(bad_url))}"
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--config-dir", str(cfg),
                 "--barbatos-bin", str(self.fake_bin),
                 "--pack-url", bad_url, "--pack-sha256", self.pack_sha],
                capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 1, msg=proc.stdout)
            self.assertIn("invalid pack filename", proc.stderr)
            self.assertFalse(self.record.exists())

    def test_file_url_local_pack_still_supported(self):
        local_pack = self.root / "local.basalt"
        local_pack.write_bytes(_PackHandler.pack_bytes)
        proc = self._run("--pack-url", local_pack.as_uri(),
                         "--pack-sha256", self.pack_sha)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)


if __name__ == "__main__":
    unittest.main()
