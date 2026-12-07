#!/usr/bin/env python3
"""Offline CI-safe unit tests for MOD-19 installer, TurboFit ceiling, and receipt pipeline."""

from __future__ import annotations

import copy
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
import barbatos_tune as bt  # noqa: E402


def run_cli(script: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOLS_DIR / script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


class TestMod19InstallerAndReceipts(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = pathlib.Path(self.tmp.name)
        self.registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _find_profile(self, profile_id: str) -> dict:
        for p in self.registry["profiles"]:
            if p["profile_id"] == profile_id:
                return copy.deepcopy(p)
        raise KeyError(profile_id)

    def test_bootstrap_writes_valid_profile_and_turbofit_ceiling(self) -> None:
        cfg_dir = self.tmp_path / "cfg"
        proc = run_cli(
            "barbatos_install.py",
            [
                "bootstrap",
                "--registry",
                str(REGISTRY_PATH),
                "--config-dir",
                str(cfg_dir),
                "--profile-id",
                "sm120-rtxpro6000-96g-qwen4-c12-v1",
                "--json",
            ],
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        active_path = cfg_dir / "active-profile.json"
        ceiling_path = cfg_dir / "turbofit-ceiling.json"
        self.assertTrue(active_path.exists())
        self.assertTrue(ceiling_path.exists())

        active = json.loads(active_path.read_text(encoding="utf-8"))
        self.assertEqual(active["profile_id"], "sm120-rtxpro6000-96g-qwen4-c12-v1")
        self.assertEqual(
            active["provenance"]["profile_sha256"],
            bt.canonical_profile_sha256(active),
        )

        ceiling = json.loads(ceiling_path.read_text(encoding="utf-8"))
        self.assertTrue(ceiling.get("zero_kill_invariant"))
        self.assertEqual(ceiling.get("heal_target"), "ceiling")
        self.assertEqual(
            ceiling.get("step_down_order"),
            ["context", "slots", "model_class", "unload"],
        )

    def test_promote_gates_and_atomic_swap(self) -> None:
        cfg_dir = self.tmp_path / "cfg"
        proc = run_cli(
            "barbatos_install.py",
            [
                "bootstrap",
                "--registry",
                str(REGISTRY_PATH),
                "--config-dir",
                str(cfg_dir),
                "--profile-id",
                "sm120-rtxpro6000-96g-qwen4-c12-v1",
                "--json",
            ],
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

        # Seed incumbent score = 3.0
        active_path = cfg_dir / "active-profile.json"
        incumbent = json.loads(active_path.read_text(encoding="utf-8"))
        incumbent["scorecard"]["composite_score"] = 3.0
        active_path.write_text(json.dumps(incumbent, indent=2), encoding="utf-8")

        # Prepare a mutated candidate (qsa_split_k=8)
        cand = copy.deepcopy(incumbent)
        cand["runtime_config"]["qsa_split_k"] = 8
        cand["scorecard"]["composite_score"] = 3.25
        cand["scorecard"]["parity_canary_passed"] = True
        good_sha = bt.canonical_profile_sha256(cand)
        cand["provenance"]["profile_sha256"] = good_sha

        cand_path = self.tmp_path / "cand.json"
        cand_path.write_text(json.dumps(cand, indent=2), encoding="utf-8")

        # 1) Reject when parity_canary_passed is False
        bad_parity = {
            "profile_id": cand["profile_id"],
            "parity_canary_passed": False,
            "scorecard": {"composite_score": 3.5, "parity_canary_passed": False},
        }
        bad_parity_path = self.tmp_path / "bad_parity.json"
        bad_parity_path.write_text(json.dumps(bad_parity), encoding="utf-8")
        r1 = run_cli(
            "barbatos_install.py",
            [
                "promote",
                "--candidate-profile",
                str(cand_path),
                "--candidate-receipt",
                str(bad_parity_path),
                "--config-dir",
                str(cfg_dir),
            ],
        )
        self.assertNotEqual(r1.returncode, 0)

        # 2) Reject tampered SHA-256 with exact EXIT_SHA_MISMATCH (3)
        tampered = copy.deepcopy(cand)
        tampered["runtime_config"]["qsa_split_k"] = 16  # SHA now mismatched
        tampered_path = self.tmp_path / "tampered.json"
        tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
        good_receipt = {
            "profile_id": cand["profile_id"],
            "parity_canary_passed": True,
            "scorecard": {"composite_score": 3.25, "parity_canary_passed": True},
        }
        good_receipt_path = self.tmp_path / "good_receipt.json"
        good_receipt_path.write_text(json.dumps(good_receipt), encoding="utf-8")
        r2 = run_cli(
            "barbatos_install.py",
            [
                "promote",
                "--candidate-profile",
                str(tampered_path),
                "--candidate-receipt",
                str(good_receipt_path),
                "--config-dir",
                str(cfg_dir),
            ],
        )
        self.assertEqual(r2.returncode, 3)

        # 2b) Reject missing SHA-256 with EXIT_SHA_MISMATCH (3)
        missing_sha = copy.deepcopy(cand)
        missing_sha["provenance"]["profile_sha256"] = None
        missing_sha_path = self.tmp_path / "missing_sha.json"
        missing_sha_path.write_text(json.dumps(missing_sha), encoding="utf-8")
        r2b = run_cli(
            "barbatos_install.py",
            [
                "promote",
                "--candidate-profile",
                str(missing_sha_path),
                "--candidate-receipt",
                str(good_receipt_path),
                "--config-dir",
                str(cfg_dir),
            ],
        )
        self.assertEqual(r2b.returncode, 3)

        # 3) Reject <1.0% score gain (3.01 vs 3.00 = +0.33%)
        weak_receipt = {
            "profile_id": cand["profile_id"],
            "parity_canary_passed": True,
            "scorecard": {"composite_score": 3.01, "parity_canary_passed": True},
        }
        weak_receipt_path = self.tmp_path / "weak_receipt.json"
        weak_receipt_path.write_text(json.dumps(weak_receipt), encoding="utf-8")
        r3 = run_cli(
            "barbatos_install.py",
            [
                "promote",
                "--candidate-profile",
                str(cand_path),
                "--candidate-receipt",
                str(weak_receipt_path),
                "--config-dir",
                str(cfg_dir),
            ],
        )
        self.assertNotEqual(r3.returncode, 0)

        # 4) Accept >=1.0% gain (3.25 vs 3.00 = +8.33%)
        r4 = run_cli(
            "barbatos_install.py",
            [
                "promote",
                "--candidate-profile",
                str(cand_path),
                "--candidate-receipt",
                str(good_receipt_path),
                "--config-dir",
                str(cfg_dir),
            ],
        )
        self.assertEqual(r4.returncode, 0, msg=r4.stderr)
        promoted = json.loads(active_path.read_text(encoding="utf-8"))
        self.assertEqual(promoted["runtime_config"]["qsa_split_k"], 8)
        self.assertEqual(promoted["provenance"]["profile_sha256"], good_sha)

    def test_receipt_sanitize_validate_and_merge_rules(self) -> None:
        rtx3090 = self._find_profile("sm86-rtx3090-24g-inkling-v1")
        rtx3090_path = self.tmp_path / "rtx3090.json"
        rtx3090_path.write_text(json.dumps(rtx3090, indent=2), encoding="utf-8")

        raw_receipt = {
            "recorded_at": "2026-12-06T21:00:00-0500",
            "winning_profile_id": "sm86-rtx3090-24g-inkling-v1",
            "detected_hardware": {
                "vendor": "nvidia",
                "backend": "barbatos-cuda",
                "arch_tag": "sm_86",
                "gpu_model": "RTX 3090",
                "gpu_count": 1,
                "mem_class": "dedicated",
                "vram_gib": 24,
                "bandwidth_gbps": 936,
                "interconnect": "pcie4",
                "driver": "560.35.03",
                "hostname": "fenrir-secret-host",
            },
            "winning_runtime_config": {
                **rtx3090["runtime_config"],
                "qsa_split_k": 16,
                "extra_env": {
                    "HOME_PATH": "/home/jeffrey-watts/secret-token",
                    "API_KEY": "should-never-survive",
                },
            },
            "winning_scorecard": {
                "workload_preset": "interactive",
                "short_ttft_ms": 62.5,
                "cold_6k_prefill_tok_s": 4200.0,
                "warm_prefix_reuse_tok_s": 91000.0,
                "c1_decode_tok_s": 135.0,
                "barbatos_decode_tps": 135.0,
                "parity_canary_passed": True,
                "composite_score": 2.15,
            },
        }
        raw_path = self.tmp_path / "raw_receipt.json"
        raw_path.write_text(json.dumps(raw_receipt), encoding="utf-8")

        sanitized_path = self.tmp_path / "sanitized.json"
        s_proc = run_cli(
            "barbatos_receipt.py",
            [
                "sanitize",
                str(raw_path),
                "--profile",
                str(rtx3090_path),
                "--out",
                str(sanitized_path),
            ],
        )
        self.assertEqual(s_proc.returncode, 0, msg=s_proc.stderr)
        san_text = sanitized_path.read_text(encoding="utf-8")
        self.assertNotIn("/home/", san_text)
        self.assertNotIn("secret", san_text.lower())
        self.assertNotIn("extra_env", san_text)

        # Clean receipt passes validate (exit 0)
        v_ok = run_cli("barbatos_receipt.py", ["validate", str(sanitized_path)])
        self.assertEqual(v_ok.returncode, 0, msg=v_ok.stderr)

        # Poisoned receipt fails validate (exit 2)
        poisoned = json.loads(san_text)
        poisoned["model_target"]["primary_model"] = "/home/jeffrey-watts/secret-model"
        poisoned_path = self.tmp_path / "poisoned.json"
        poisoned_path.write_text(json.dumps(poisoned), encoding="utf-8")
        v_bad = run_cli("barbatos_receipt.py", ["validate", str(poisoned_path)])
        self.assertEqual(v_bad.returncode, 2)

        # Merge promotes estimated_prior -> verified_community
        merged_reg_path = self.tmp_path / "merged_reg.json"
        m_proc = run_cli(
            "barbatos_receipt.py",
            [
                "merge-receipt",
                "--registry",
                str(REGISTRY_PATH),
                "--receipt",
                str(sanitized_path),
                "--out",
                str(merged_reg_path),
                "--source-tier",
                "community",
            ],
        )
        self.assertEqual(m_proc.returncode, 0, msg=m_proc.stderr)
        merged = json.loads(merged_reg_path.read_text(encoding="utf-8"))
        promoted_3090 = next(
            p for p in merged["profiles"] if p["profile_id"] == "sm86-rtx3090-24g-inkling-v1"
        )
        self.assertEqual(promoted_3090["provenance"]["status"], "verified_community")
        self.assertEqual(promoted_3090["scorecard"]["composite_score"], 2.15)
        self.assertEqual(
            promoted_3090["provenance"]["profile_sha256"],
            bt.canonical_profile_sha256(promoted_3090),
        )

        # Never downgrade a verified_physical row via community tier
        pro6000 = self._find_profile("sm120-rtxpro6000-96g-qwen4-c12-v1")
        pro6000_receipt = json.loads(san_text)
        pro6000_receipt["hardware_fingerprint"] = {
            "vendor": "nvidia",
            "backend": "barbatos-cuda",
            "arch_tag": "sm_120",
            "gpu_model": "RTX PRO 6000 Blackwell Workstation Edition",
            "gpu_count": 1,
            "mem_class": "dedicated",
            "vram_gib": 96,
            "bandwidth_gbps": 1792,
            "interconnect": "pcie5",
            "driver_major": 615,
        }
        pro6000_receipt["model_target"]["mode"] = pro6000["model_target"]["mode"]
        pro6000_receipt["scorecard"]["composite_score"] = 9.99
        pro6000_rec_path = self.tmp_path / "pro6000_comm.json"
        pro6000_rec_path.write_text(json.dumps(pro6000_receipt), encoding="utf-8")

        no_downgrade_out = self.tmp_path / "no_downgrade_reg.json"
        nd_proc = run_cli(
            "barbatos_receipt.py",
            [
                "merge-receipt",
                "--registry",
                str(REGISTRY_PATH),
                "--receipt",
                str(pro6000_rec_path),
                "--out",
                str(no_downgrade_out),
                "--source-tier",
                "community",
            ],
        )
        self.assertEqual(nd_proc.returncode, 0, msg=nd_proc.stderr)
        self.assertTrue(no_downgrade_out.exists())
        nd = json.loads(no_downgrade_out.read_text(encoding="utf-8"))
        row = next(
            p for p in nd["profiles"] if p["profile_id"] == "sm120-rtxpro6000-96g-qwen4-c12-v1"
        )
        self.assertEqual(row["provenance"]["status"], "verified_physical")


if __name__ == "__main__":
    unittest.main()
