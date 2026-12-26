#!/usr/bin/env python3
"""MOD-807: VRAM-rung .basalt pack download + SHA-256 verify in bootstrap."""
from __future__ import annotations

import hashlib
import http.server
import json
import pathlib
import socketserver
import subprocess
import sys
import tempfile
import threading
import types
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
REGISTRY_PATH = REPO_ROOT / "profiles" / "initial-priors.v1.json"
sys.path.insert(0, str(TOOLS_DIR))
import barbatos_install as bi  # noqa: E402


def run_cli(args):
    return subprocess.run([sys.executable, str(TOOLS_DIR / "barbatos_install.py"), *args],
                           capture_output=True, text=True, check=False)


class TestMod807Pack(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.cfg = self.root / "cfg"
        self.pack_bytes = b"fake-basalt-pack-v1"
        self.pack_sha = hashlib.sha256(self.pack_bytes).hexdigest()
        (self.root / "src.basalt").write_bytes(self.pack_bytes)

    def tearDown(self):
        self.tmp.cleanup()

    def test_rung_selection(self):
        self.assertEqual(bi.select_vram_rung(96.0), "48gb")
        self.assertEqual(bi.select_vram_rung(32.0), "32gb")
        self.assertEqual(bi.select_vram_rung(25.9), "24gb")
        self.assertEqual(bi.select_vram_rung(6.0), "6gb")
        self.assertIsNone(bi.select_vram_rung(5.9))

    def _bootstrap(self, extra):
        return run_cli(["bootstrap", "--registry", str(REGISTRY_PATH),
                        "--config-dir", str(self.cfg),
                        "--profile-id", "sm120-rtxpro6000-96g-qwen4-c12-v1",
                        "--pack-file", str(self.root / "src.basalt"),
                        "--pack-sha256", self.pack_sha, "--free-vram-gib", "96", "--json", *extra])

    def test_verified_local_pack_writes_profile_and_provenance(self):
        proc = self._bootstrap([])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertTrue(summary["pack"]["verified"])
        self.assertTrue(pathlib.Path(summary["pack"]["path"]).exists())
        active = json.loads((self.cfg / "active-profile.json").read_text())
        self.assertEqual(active["provenance"]["pack_sha256"], self.pack_sha)

    def test_mismatched_pack_sha_blocks_writes_exit_3(self):
        proc = run_cli(["bootstrap", "--registry", str(REGISTRY_PATH),
                        "--config-dir", str(self.cfg),
                        "--profile-id", "sm120-rtxpro6000-96g-qwen4-c12-v1",
                        "--pack-file", str(self.root / "src.basalt"),
                        "--pack-sha256", "0" * 64, "--free-vram-gib", "96", "--json"])
        self.assertEqual(proc.returncode, 3, msg=proc.stderr)
        self.assertFalse((self.cfg / "active-profile.json").exists())

    def test_unpinned_pack_source_fails_closed(self):
        proc = run_cli(["bootstrap", "--registry", str(REGISTRY_PATH),
                        "--config-dir", str(self.cfg),
                        "--profile-id", "sm120-rtxpro6000-96g-qwen4-c12-v1",
                        "--pack-file", str(self.root / "src.basalt"), "--free-vram-gib", "96", "--json"])
        self.assertEqual(proc.returncode, 3, msg=proc.stderr)
        self.assertFalse((self.cfg / "active-profile.json").exists())

    def test_no_pack_source_preserves_mod19_behaviour(self):
        proc = run_cli(["bootstrap", "--registry", str(REGISTRY_PATH),
                        "--config-dir", str(self.cfg),
                        "--profile-id", "sm120-rtxpro6000-96g-qwen4-c12-v1", "--json"])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIsNone(json.loads(proc.stdout)["pack"])

    def test_fetch_and_verify_from_url_rejects_bad_hash(self):
        pack_bytes = self.pack_bytes

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(pack_bytes)))
                self.end_headers()
                self.wfile.write(pack_bytes)

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        srv = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/src.basalt"
            spec = {"rung": "48gb", "url": url,
                    "local_source": None, "expected_sha256": "0" * 64,
                    "filename": "src.basalt", "dest": str(self.root / "dl" / "src.basalt"),
                    "profile_id": "test"}
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                bi.fetch_and_verify_pack(spec)
            self.assertFalse((self.root / "dl" / "src.basalt").exists())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_zero_or_missing_free_vram_fails_closed(self):
        self.assertEqual(bi._free_vram_gib({"vram_gib": 96.0, "free_vram_gib": 0.0}), 0.0)
        self.assertEqual(bi._free_vram_gib({"vram_gib": 96.0}), 0.0)
        self.assertEqual(bi._free_vram_gib({"vram_gib": 96.0, "free_vram_gib": 14.5}), 14.5)
        prior = {"profile_id": "p1", "model_target": {}, "safety_envelope": {"min_free_vram_gib": 8.0}}
        args = types.SimpleNamespace(
            pack_url=None,
            pack_file=str(self.root / "src.basalt"),
            pack_sha256=self.pack_sha,
            pack_dir=None,
            config_dir=str(self.cfg),
            free_vram_gib=None,
            require_pack=False,
            max_pack_bytes=None,
        )
        with self.assertRaisesRegex(ValueError, "free VRAM"):
            bi.resolve_pack({"vram_gib": 96.0, "free_vram_gib": 0.0}, prior, args)
        args.free_vram_gib = 24.0
        spec = bi.resolve_pack({"vram_gib": 96.0, "free_vram_gib": 0.0}, prior, args)
        self.assertIsNotNone(spec)
        self.assertEqual(spec["rung"], "24gb")

    def test_fetch_and_verify_rejects_disallowed_schemes_and_redirects(self):
        for bad_url in (
            (self.root / "src.basalt").as_uri(),
            "http://example.com/pack.basalt",
            "ftp://example.com/pack.basalt",
        ):
            spec = {"rung": "48gb", "url": bad_url, "local_source": None,
                    "expected_sha256": self.pack_sha, "filename": "pack.basalt",
                    "dest": str(self.root / "dl" / "pack.basalt"), "profile_id": "test"}
            with self.assertRaisesRegex(ValueError, "unsupported pack URL scheme/host"):
                bi.fetch_and_verify_pack(spec)

        class RedirectHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", "http://example.com/evil.basalt")
                self.end_headers()

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        srv = Server(("127.0.0.1", 0), RedirectHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            spec = {"rung": "48gb", "url": f"http://127.0.0.1:{srv.server_address[1]}/pack.basalt",
                    "local_source": None, "expected_sha256": self.pack_sha,
                    "filename": "pack.basalt", "dest": str(self.root / "dl" / "pack.basalt"),
                    "profile_id": "test"}
            with self.assertRaisesRegex(ValueError, "unsupported pack URL scheme/host"):
                bi.fetch_and_verify_pack(spec)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_fetch_and_verify_enforces_max_bytes_cap(self):
        pack_bytes = b"A" * 1024

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(pack_bytes)))
                self.end_headers()
                self.wfile.write(pack_bytes)

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        srv = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            dest = self.root / "dl" / "capped.basalt"
            spec = {"rung": "48gb", "url": f"http://127.0.0.1:{srv.server_address[1]}/capped.basalt",
                    "local_source": None,
                    "expected_sha256": hashlib.sha256(pack_bytes).hexdigest(),
                    "filename": "capped.basalt", "dest": str(dest),
                    "profile_id": "test", "max_bytes": 128}
            with self.assertRaisesRegex(ValueError, "max_bytes"):
                bi.fetch_and_verify_pack(spec)
            self.assertFalse(dest.exists())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_non_hex_64_char_pin_rejected(self):
        prior = {"profile_id": "p1", "model_target": {}, "safety_envelope": {"min_free_vram_gib": 8.0}}
        args = types.SimpleNamespace(
            pack_url=None,
            pack_file=str(self.root / "src.basalt"),
            pack_sha256="z" * 64,
            pack_dir=None,
            config_dir=str(self.cfg),
            free_vram_gib=24.0,
            require_pack=False,
            max_pack_bytes=None,
        )
        with self.assertRaisesRegex(ValueError, "64-hex SHA-256"):
            bi.resolve_pack({"free_vram_gib": 24.0}, prior, args)

    def test_url_query_string_stripped_and_cli_url_file_ambiguity_resolved(self):
        prior = {
            "profile_id": "p1",
            "model_target": {"primary_pack_file": "/registry/old.basalt"},
            "safety_envelope": {"min_free_vram_gib": 8.0},
        }
        # Both --pack-url and --pack-file rejected cleanly
        both_args = types.SimpleNamespace(
            pack_url="https://huggingface.co/a/b/pack.basalt?token=xyz",
            pack_file=str(self.root / "src.basalt"),
            pack_sha256=self.pack_sha,
            pack_dir=None,
            config_dir=str(self.cfg),
            free_vram_gib=24.0,
            require_pack=False,
            max_pack_bytes=None,
        )
        with self.assertRaisesRegex(ValueError, "not both"):
            bi.resolve_pack({"free_vram_gib": 24.0}, prior, both_args)

        # --pack-url overrides registry primary_pack_file cleanly and strips query string
        url_args = types.SimpleNamespace(
            pack_url="https://huggingface.co/a/b/pack.basalt?token=xyz",
            pack_file=None,
            pack_sha256=self.pack_sha,
            pack_dir=None,
            config_dir=str(self.cfg),
            free_vram_gib=24.0,
            require_pack=False,
            max_pack_bytes=None,
        )
        spec = bi.resolve_pack({"free_vram_gib": 24.0}, prior, url_args)
        self.assertEqual(spec["filename"], "pack.basalt")
        self.assertIsNone(spec["local_source"])
        self.assertEqual(spec["url"], "https://huggingface.co/a/b/pack.basalt?token=xyz")

    def test_default_dirs_windows_localappdata(self):
        env = {"LOCALAPPDATA": r"C:\Users\bob\AppData\Local"}
        self.assertEqual(bi.default_config_dir(platform="win32", env=env).parts[-1], "Barbatos")
        self.assertEqual(bi.default_packs_dir(platform="win32", env=env).parts[-2:], ("Barbatos", "packs"))

    def test_max_pack_bytes_zero_rejected(self):
        prior = {"profile_id": "p1", "model_target": {}, "safety_envelope": {"min_free_vram_gib": 8.0}}
        args = types.SimpleNamespace(
            pack_url=None,
            pack_file=str(self.root / "src.basalt"),
            pack_sha256=self.pack_sha,
            pack_dir=None,
            config_dir=str(self.cfg),
            free_vram_gib=24.0,
            require_pack=False,
            max_pack_bytes=0,
        )
        with self.assertRaisesRegex(ValueError, "must be positive"):
            bi.resolve_pack({"free_vram_gib": 24.0}, prior, args)

        spec = {"rung": "48gb", "url": None, "local_source": str(self.root / "src.basalt"),
                "expected_sha256": self.pack_sha, "filename": "src.basalt",
                "dest": str(self.root / "dl" / "src.basalt"), "profile_id": "test", "max_bytes": 0}
        with self.assertRaisesRegex(ValueError, "must be positive"):
            bi.fetch_and_verify_pack(spec)

        proc = self._bootstrap(["--max-pack-bytes", "0"])
        self.assertEqual(proc.returncode, bi.EXIT_VALIDATION)
        self.assertIn("must be positive", proc.stderr)


if __name__ == "__main__":
    unittest.main()
