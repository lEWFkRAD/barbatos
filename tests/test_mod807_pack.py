#!/usr/bin/env python3
"""MOD-807: VRAM-rung .basalt pack download + SHA-256 verify in bootstrap."""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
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
        spec = {"rung": "48gb", "url": (self.root / "src.basalt").as_uri(),
                "local_source": None, "expected_sha256": "0" * 64,
                "filename": "src.basalt", "dest": str(self.root / "dl" / "src.basalt"),
                "profile_id": "test"}
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            bi.fetch_and_verify_pack(spec)
        self.assertFalse((self.root / "dl" / "src.basalt").exists())


if __name__ == "__main__":
    unittest.main()
