#!/usr/bin/env python3
"""Comprehensive offline CI-safe test suite for MOD-1145 AI-assisted hill climb agent."""

from __future__ import annotations

import copy
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
REGISTRY_PATH = REPO_ROOT / "profiles" / "initial-priors.v1.json"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import barbatos_hill_climb_agent as hca  # noqa: E402
import barbatos_install as bi  # noqa: E402
import barbatos_receipt as br  # noqa: E402
import barbatos_tune as bt  # noqa: E402


def _fake_rtx3090_hw() -> Dict[str, Any]:
    return {
        "os": "linux",
        "arch": "x86_64",
        "vendor": "nvidia",
        "backend": "barbatos-cuda",
        "arch_tag": "sm_86",
        "gpu_model": "RTX 3090",
        "gpu_count": 1,
        "mem_class": "dedicated",
        "vram_gib": 24.0,
        "free_vram_gib": 14.0,
        "bandwidth_gbps": 936.0,
        "interconnect": "pcie4",
        "host_ram_gib": 64.0,
        "driver": "565.57",
        "compute_cap": "8.6",
        "temp_c": 44.0,
    }


def _fake_unknown_hw() -> Dict[str, Any]:
    return {
        "os": "linux",
        "arch": "x86_64",
        "vendor": "amd",
        "backend": "llama-cpp-rocm",
        "arch_tag": "rdna4_custom",
        "gpu_model": "Radeon RX 9900 Experimental",
        "gpu_count": 1,
        "mem_class": "dedicated",
        "vram_gib": 32.0,
        "free_vram_gib": 28.0,
        "bandwidth_gbps": 860.0,
        "interconnect": "pcie5",
        "host_ram_gib": 64.0,
        "driver": "25.1",
        "compute_cap": None,
        "temp_c": 42.0,
    }


class _ScriptedProposer:
    """Deterministic proposer for targeted test scenarios."""

    def __init__(self, proposals: Sequence[hca.CandidateProposal]) -> None:
        self._queue = list(proposals)

    def next_proposal(
        self,
        hw: Dict[str, Any],
        incumbent: Dict[str, Any],
        baseline_metrics: Dict[str, Any],
        current_metrics: Dict[str, Any],
        history: Sequence[hca.TrialRecord],
    ) -> Optional[hca.CandidateProposal]:
        if not self._queue:
            return None
        return self._queue.pop(0)


def _run_cli(script: str, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOLS_DIR / script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


class TestBarbatosHillClimbAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg_dir = pathlib.Path(self.tmp.name) / "barbatos-cfg"
        self.cfg_dir.mkdir(parents=True, exist_ok=True)
        self.registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _seed_active_profile(self, profile_id: str = "sm86-rtx3090-24g-glimmer-v1") -> Tuple[pathlib.Path, pathlib.Path, Dict[str, Any]]:
        prior = bt.select_starting_prior(_fake_rtx3090_hw(), REGISTRY_PATH, profile_id=profile_id)
        prior.setdefault("provenance", {})["profile_sha256"] = bt.canonical_profile_sha256(prior)
        active_path = self.cfg_dir / bi.ACTIVE_PROFILE_NAME
        ceiling_path = self.cfg_dir / bi.TURBOFIT_CEILING_NAME
        bi._atomic_write_json(active_path, prior)
        bi._atomic_write_json(ceiling_path, bi._build_mod19_ceiling(_fake_rtx3090_hw(), prior))
        return active_path, ceiling_path, prior

    # -----------------------------------------------------------------------
    # 1. End-to-end simulated hill climb ends strictly faster with verified metrics
    # -----------------------------------------------------------------------

    def test_e2e_simulated_hill_climb_ends_strictly_faster(self) -> None:
        active_path, ceiling_path, prior = self._seed_active_profile("sm86-rtx3090-24g-glimmer-v1")
        initial_bytes = active_path.read_bytes()

        rc, report = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            preset="interactive",
            max_trials=8,
            min_gain_pct=1.0,
            assume_idle=True,
            dry_run=True,
            hw_probe_fn=_fake_rtx3090_hw,
        )
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertEqual(report["status"], "improved")
        self.assertGreater(len(report["accepted_changes"]), 0)
        self.assertGreater(len(report["rejected_proposals"]), 0)

        base = report["baseline"]
        fin = report["final"]
        self.assertGreater(fin["composite_score"], base["composite_score"])
        self.assertGreater(fin["c1_decode_tok_s"], base["c1_decode_tok_s"])
        self.assertGreater(fin["cold_6k_prefill_tok_s"], base["cold_6k_prefill_tok_s"])
        self.assertGreaterEqual(report["delta"]["composite_score_pct"], 1.0)
        self.assertTrue(fin["parity_canary_passed"])
        self.assertLessEqual(fin["gpu_temp_c"], fin["max_temp_c"])
        self.assertGreaterEqual(fin["free_vram_gib"], fin["min_free_vram_gib"])

        # Active profile & TurboFit ceiling were atomically updated and remain hash-valid
        self.assertNotEqual(active_path.read_bytes(), initial_bytes)
        updated = json.loads(active_path.read_text(encoding="utf-8"))
        self.assertEqual(updated["provenance"]["profile_sha256"], bt.canonical_profile_sha256(updated))
        ceiling = json.loads(ceiling_path.read_text(encoding="utf-8"))
        self.assertEqual(ceiling["ceiling_profile"]["profile_sha256"], updated["provenance"]["profile_sha256"])

        # Persisted JSON and Markdown customer reports exist
        self.assertTrue((self.cfg_dir / hca.STATE_SUBDIR / "last-report.json").is_file())
        self.assertTrue((self.cfg_dir / hca.STATE_SUBDIR / "last-report.md").is_file())

    # -----------------------------------------------------------------------
    # 2. Rejected changes (insufficient gain and regression) preserve active profile
    # -----------------------------------------------------------------------

    def test_rejects_insufficient_gain_and_regression_preserving_active_profile(self) -> None:
        active_path, _ceiling_path, _prior = self._seed_active_profile("sm86-rtx3090-24g-glimmer-v1")
        original_bytes = active_path.read_bytes()

        proposer = _ScriptedProposer([
            hca.CandidateProposal(
                proposal_id="prop-tiny-gain",
                title="Try qsa_split_k=32 (tiny gain)",
                runtime_changes={"qsa_split_k": 32},
                rationale="Test marginal speedup below 1% threshold",
            ),
            hca.CandidateProposal(
                proposal_id="prop-regression",
                title="Try moe_m_tile=32 (regression)",
                runtime_changes={"moe_m_tile": 32},
                rationale="Test smaller tile that regresses decode",
            ),
        ])

        def fake_eval(cand: Dict[str, Any], bounds: hca.SafetyEnvelopeBounds) -> hca.MeasurementResult:
            rc = cand["runtime_config"]
            score = 1.0000
            decode = 200.0
            if rc.get("qsa_split_k") == 32:
                score = 1.0040  # +0.40% (< 1.0% threshold)
                decode = 200.8
            elif rc.get("moe_m_tile") == 32:
                score = 0.9450  # -5.50% regression
                decode = 186.0
            return hca.MeasurementResult(
                ok=True,
                reason="ok",
                parity_canary_passed=True,
                gpu_temp_c=66.0,
                free_vram_gib=11.0,
                metrics={
                    "workload_preset": "interactive",
                    "c1_decode_tok_s": decode,
                    "barbatos_decode_tps": decode,
                    "cold_6k_prefill_tok_s": 8000.0,
                    "warm_prefix_reuse_tok_s": 68000.0,
                    "short_ttft_ms": 48.0,
                    "composite_score": score,
                    "parity_canary_passed": True,
                },
            )

        rc, report = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=True,
            dry_run=True,
            min_gain_pct=1.0,
            proposer=proposer,
            evaluator_fn=fake_eval,
            hw_probe_fn=_fake_rtx3090_hw,
        )
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertEqual(report["status"], "no_change")
        self.assertEqual(len(report["accepted_changes"]), 0)
        self.assertEqual(len(report["rejected_proposals"]), 2)
        self.assertIn("insufficient_gain", report["rejected_proposals"][0]["reason"])
        self.assertIn("regression", report["rejected_proposals"][1]["reason"])
        # Active profile preserved byte-identically
        self.assertEqual(active_path.read_bytes(), original_bytes)

    # -----------------------------------------------------------------------
    # 3. Thermal / VRAM / parity / crash violations trigger automatic byte-exact rollback
    # -----------------------------------------------------------------------

    def test_safety_and_parity_violations_trigger_automatic_byte_identical_rollback(self) -> None:
        active_path, _ceiling_path, _prior = self._seed_active_profile("sm86-rtx3090-24g-glimmer-v1")
        original_bytes = active_path.read_bytes()
        original_sha = hca._sha256_bytes(original_bytes)

        proposer = _ScriptedProposer([
            hca.CandidateProposal(
                proposal_id="prop-thermal-overheat",
                title="Aggressive tile causing thermal spike",
                runtime_changes={"moe_m_tile": 128},
                rationale="Test thermal ceiling gate",
            ),
            hca.CandidateProposal(
                proposal_id="prop-vram-breach",
                title="Large prefill chunk breaching VRAM reserve",
                runtime_changes={"prefill_chunk_rows": 2048},
                rationale="Test VRAM headroom gate",
            ),
            hca.CandidateProposal(
                proposal_id="prop-parity-fail",
                title="Split-K causing parity canary drift",
                runtime_changes={"qsa_split_k": 8},
                rationale="Test parity canary fail-closed rollback",
            ),
            hca.CandidateProposal(
                proposal_id="prop-crash",
                title="Trial crashing staging runtime",
                runtime_changes={"cuda_graphs": False},
                rationale="Test crash/timeout automatic rollback",
            ),
        ])

        def fault_injecting_eval(cand: Dict[str, Any], bounds: hca.SafetyEnvelopeBounds) -> hca.MeasurementResult:
            rc = cand["runtime_config"]
            # Baseline
            if (
                rc.get("moe_m_tile") == 64
                and rc.get("prefill_chunk_rows") == 512
                and rc.get("qsa_split_k") == 16
                and rc.get("cuda_graphs") is True
            ):
                return hca.MeasurementResult(
                    ok=True,
                    reason="ok",
                    parity_canary_passed=True,
                    gpu_temp_c=65.0,
                    free_vram_gib=10.0,
                    metrics={
                        "workload_preset": "interactive",
                        "c1_decode_tok_s": 190.0,
                        "barbatos_decode_tps": 190.0,
                        "cold_6k_prefill_tok_s": 7200.0,
                        "warm_prefix_reuse_tok_s": 60000.0,
                        "short_ttft_ms": 50.0,
                        "composite_score": 1.0,
                        "parity_canary_passed": True,
                    },
                )

            # Simulate a partial/tainted write to active-profile.json right before the failure
            # so we prove automatic rollback actually restores the exact LKG bytes on disk!
            active_path.write_text('{"corrupted_during_trial": true}\n', encoding="utf-8")

            if rc.get("moe_m_tile") == 128:
                return hca.MeasurementResult(
                    ok=True,
                    reason="ok",
                    parity_canary_passed=True,
                    gpu_temp_c=89.5,  # > 83C safety envelope
                    free_vram_gib=10.0,
                    metrics={"composite_score": 1.25, "c1_decode_tok_s": 240.0},
                )
            if rc.get("prefill_chunk_rows") == 2048:
                return hca.MeasurementResult(
                    ok=True,
                    reason="ok",
                    parity_canary_passed=True,
                    gpu_temp_c=72.0,
                    free_vram_gib=0.8,  # < 2.0 GiB min_free_vram_gib
                    metrics={"composite_score": 1.20, "c1_decode_tok_s": 230.0},
                )
            if rc.get("qsa_split_k") == 8:
                return hca.MeasurementResult(
                    ok=True,
                    reason="ok",
                    parity_canary_passed=False,  # parity failure
                    gpu_temp_c=70.0,
                    free_vram_gib=10.0,
                    metrics={"composite_score": 1.30, "c1_decode_tok_s": 250.0},
                )
            raise RuntimeError("simulated CUDA illegal memory access / timeout")

        rc, report = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=True,
            dry_run=True,
            proposer=proposer,
            evaluator_fn=fault_injecting_eval,
            hw_probe_fn=_fake_rtx3090_hw,
        )
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertEqual(len(report["accepted_changes"]), 0)
        self.assertEqual(len(report["rollbacks"]), 4)
        triggers = [rb["trigger"] for rb in report["rollbacks"]]
        self.assertEqual(
            triggers,
            ["thermal_violation", "vram_violation", "parity_canary_failed", "crash_or_timeout"],
        )
        for rb in report["rollbacks"]:
            self.assertEqual(rb["mode"], "automatic")
            self.assertTrue(rb["byte_identical"])
            self.assertEqual(rb["restored_active_sha256"], original_sha)

        # On-disk active profile is byte-identical to last known good
        self.assertEqual(active_path.read_bytes(), original_bytes)

    def test_post_promotion_verification_failure_auto_rolls_back(self) -> None:
        active_path, _ceiling_path, _prior = self._seed_active_profile("sm86-rtx3090-24g-glimmer-v1")
        original_bytes = active_path.read_bytes()

        proposer = _ScriptedProposer([
            hca.CandidateProposal(
                proposal_id="prop-post-verify-fail",
                title="Tune moe_m_tile -> 128",
                runtime_changes={"moe_m_tile": 128},
                rationale="Should pass staging then fail live post-promote verify",
            ),
        ])

        rc, report = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=True,
            dry_run=True,
            proposer=proposer,
            post_promote_verify_fn=lambda prof, path: (False, "live health probe failed"),
            hw_probe_fn=_fake_rtx3090_hw,
        )
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertEqual(len(report["accepted_changes"]), 0)
        self.assertEqual(len(report["rollbacks"]), 1)
        self.assertEqual(report["rollbacks"][0]["trigger"], "post_promotion_regression")
        self.assertTrue(report["rollbacks"][0]["byte_identical"])
        self.assertEqual(active_path.read_bytes(), original_bytes)

    # -----------------------------------------------------------------------
    # 4. Out-of-envelope / model-pack / thermal / unknown-HW blocked behind PendingApproval
    # -----------------------------------------------------------------------

    def test_out_of_envelope_and_model_pack_blocked_until_explicit_approval(self) -> None:
        active_path, _ceiling_path, _prior = self._seed_active_profile("sm86-rtx3090-24g-glimmer-v1")
        original_bytes = active_path.read_bytes()

        model_pack_prop = hca.CandidateProposal(
            proposal_id="prop-switch-pack-qwen4",
            title="Switch model pack to Qwen4-35B-A3B",
            category="model_pack_change",
            model_target_changes={
                "mode": "single_qwen4",
                "primary_model": "Qwen4-35B-A3B-Obliterated",
            },
            rationale="Higher coding throughput available on Qwen4 pack",
            risk="high: swaps customer model class and weight pack",
            expected_impact="+18% coding composite score",
        )
        thermal_expand_prop = hca.CandidateProposal(
            proposal_id="prop-raise-temp-90c",
            title="Raise thermal cap to 90C with moe_m_tile=128",
            category="safety_envelope_expansion",
            runtime_changes={"moe_m_tile": 128},
            safety_envelope_changes={"max_temp_c": 90},
            rationale="Allow sustained 87C boost clocks during long prefill",
            risk="medium: increases GPU operating temperature above 85C default envelope",
            expected_impact="+6% sustained prefill throughput",
        )
        driver_prop = hca.CandidateProposal(
            proposal_id="prop-driver-upgrade",
            title="Upgrade NVIDIA driver to 580.x",
            category="driver_change",
            system_changes={"nvidia_driver": "580.0"},
            rationale="Enable newer CUDA graph capture path",
            risk="high: modifies host kernel driver",
            expected_impact="Lower launch jitter",
        )

        # Pass 1: NO approvals supplied -> all 3 MUST be blocked, active profile untouched
        rc1, rep1 = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=True,
            dry_run=True,
            proposer=_ScriptedProposer([model_pack_prop, thermal_expand_prop, driver_prop]),
            hw_probe_fn=_fake_rtx3090_hw,
        )
        self.assertEqual(rc1, hca.EXIT_OK)
        self.assertEqual(rep1["status"], "approval_required")
        self.assertEqual(len(rep1["accepted_changes"]), 0)
        self.assertEqual(len(rep1["pending_approvals"]), 3)
        cats = {p["proposal_id"]: p["category"] for p in rep1["pending_approvals"]}
        self.assertEqual(cats["prop-switch-pack-qwen4"], "model_pack_change")
        self.assertEqual(cats["prop-raise-temp-90c"], "safety_envelope_expansion")
        self.assertEqual(cats["prop-driver-upgrade"], "driver_change")
        self.assertEqual(active_path.read_bytes(), original_bytes)

        # Verify tampering with proposal payload invalidates digest even if ID is approved
        app_store = hca.ApprovalStore(self.cfg_dir)
        app_store.approve("prop-switch-pack-qwen4", approved_by="jeff")
        tampered_prop = copy.deepcopy(model_pack_prop)
        tampered_prop.model_target_changes["primary_model"] = "Untrusted-Model-Evil"
        rc_tamper, rep_tamper = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=True,
            dry_run=True,
            proposer=_ScriptedProposer([tampered_prop]),
            hw_probe_fn=_fake_rtx3090_hw,
        )
        self.assertEqual(rc_tamper, hca.EXIT_OK)
        self.assertEqual(len(rep_tamper["accepted_changes"]), 0)
        self.assertEqual(len(rep_tamper["pending_approvals"]), 1)

        # Pass 2: Explicitly approve the exact model pack & thermal proposals via CLI `approvals --approve`
        r_app1 = _run_cli(
            "barbatos_hill_climb_agent.py",
            ["approvals", "--config-dir", str(self.cfg_dir), "--approve", "prop-switch-pack-qwen4", "--json"],
        )
        self.assertEqual(r_app1.returncode, 0, msg=r_app1.stderr)
        r_app2 = _run_cli(
            "barbatos_hill_climb_agent.py",
            ["approvals", "--config-dir", str(self.cfg_dir), "--approve", "prop-raise-temp-90c", "--json"],
        )
        self.assertEqual(r_app2.returncode, 0, msg=r_app2.stderr)

        def eval_for_approved(cand: Dict[str, Any], bounds: hca.SafetyEnvelopeBounds) -> hca.MeasurementResult:
            mt = cand["model_target"]
            rc = cand["runtime_config"]
            score = 1.0
            temp = 66.0
            decode = 195.0
            if mt.get("primary_model") == "Qwen4-35B-A3B-Obliterated":
                score += 0.15
                decode += 25.0
            if rc.get("moe_m_tile") == 128:
                score += 0.08
                decode += 14.0
                temp = 87.0  # > 83C default, but <= 90C customer-approved ceiling!
            return hca.MeasurementResult(
                ok=True,
                reason="ok",
                parity_canary_passed=True,
                gpu_temp_c=temp,
                free_vram_gib=10.5,
                metrics={
                    "workload_preset": "interactive",
                    "c1_decode_tok_s": decode,
                    "barbatos_decode_tps": decode,
                    "cold_6k_prefill_tok_s": 8400.0,
                    "warm_prefix_reuse_tok_s": 70000.0,
                    "short_ttft_ms": 46.0,
                    "composite_score": round(score, 4),
                    "parity_canary_passed": True,
                },
            )

        rc2, rep2 = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=True,
            dry_run=True,
            proposer=_ScriptedProposer([model_pack_prop, thermal_expand_prop, driver_prop]),
            evaluator_fn=eval_for_approved,
            hw_probe_fn=_fake_rtx3090_hw,
        )
        self.assertEqual(rc2, hca.EXIT_OK)
        self.assertEqual(rep2["status"], "improved")
        self.assertEqual(len(rep2["accepted_changes"]), 2)
        self.assertEqual(rep2["accepted_changes"][0]["autonomy"], "customer_approved")
        self.assertEqual(rep2["accepted_changes"][1]["autonomy"], "customer_approved")
        # Driver change remained unapproved and still blocked!
        self.assertEqual(len(rep2["pending_approvals"]), 1)
        self.assertEqual(rep2["pending_approvals"][0]["proposal_id"], "prop-driver-upgrade")

        updated = json.loads(active_path.read_text(encoding="utf-8"))
        self.assertEqual(updated["model_target"]["primary_model"], "Qwen4-35B-A3B-Obliterated")
        self.assertEqual(updated["safety_envelope"]["max_temp_c"], 90)
        self.assertEqual(updated["runtime_config"]["moe_m_tile"], 128)

    def test_unknown_hardware_first_run_requires_approval_then_succeeds(self) -> None:
        # First run on unknown AMD RDNA4 hardware class MUST stop with EXIT_APPROVAL_REQUIRED
        rc1, rep1 = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=True,
            dry_run=True,
            hw_probe_fn=_fake_unknown_hw,
        )
        self.assertEqual(rc1, hca.EXIT_APPROVAL_REQUIRED)
        self.assertEqual(rep1["status"], "approval_required")
        self.assertEqual(rep1["hardware"]["match_class"], "unknown_hardware_class")
        self.assertEqual(len(rep1["pending_approvals"]), 1)
        hw_pid = rep1["pending_approvals"][0]["proposal_id"]
        self.assertEqual(rep1["pending_approvals"][0]["category"], "unknown_hardware_first_run")

        # Approve unknown hardware class, then re-run -> proceeds autonomously!
        hca.ApprovalStore(self.cfg_dir).approve(hw_pid, approved_by="jeff")
        rc2, rep2 = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=True,
            dry_run=True,
            max_trials=6,
            hw_probe_fn=_fake_unknown_hw,
        )
        self.assertEqual(rc2, hca.EXIT_OK)
        self.assertIn(rep2["status"], ("improved", "no_change"))
        self.assertGreater(rep2["trials_run"], 0)

    # -----------------------------------------------------------------------
    # 5. Explicit rollback CLI restores byte-identical prior known-good profile
    # -----------------------------------------------------------------------

    def test_explicit_rollback_cli_restores_byte_identical_prior_profile(self) -> None:
        active_path, ceiling_path, _prior = self._seed_active_profile("sm86-rtx3090-24g-glimmer-v1")
        orig_active_bytes = active_path.read_bytes()
        orig_ceiling_bytes = ceiling_path.read_bytes()
        orig_active_sha = hca._sha256_bytes(orig_active_bytes)

        rc, report = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=True,
            dry_run=True,
            max_trials=6,
            hw_probe_fn=_fake_rtx3090_hw,
        )
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertEqual(report["status"], "improved")
        self.assertNotEqual(active_path.read_bytes(), orig_active_bytes)

        # Invoke explicit `rollback` CLI
        rb_proc = _run_cli(
            "barbatos_hill_climb_agent.py",
            ["rollback", "--config-dir", str(self.cfg_dir), "--json"],
        )
        self.assertEqual(rb_proc.returncode, 0, msg=rb_proc.stderr)
        rb_event = json.loads(rb_proc.stdout)
        self.assertEqual(rb_event["mode"], "explicit")
        self.assertEqual(rb_event["trigger"], "user_rollback")
        self.assertTrue(rb_event["byte_identical"])
        self.assertTrue(rb_event["ceiling_restored"])
        self.assertEqual(rb_event["restored_active_sha256"], orig_active_sha)
        self.assertEqual(active_path.read_bytes(), orig_active_bytes)
        self.assertEqual(ceiling_path.read_bytes(), orig_ceiling_bytes)

        # Also test `barbatos_install.py rollback` wrapper after tampering active-profile.json
        active_path.write_text('{"tampered": true}\n', encoding="utf-8")
        rb2_proc = _run_cli(
            "barbatos_install.py",
            ["rollback", "--config-dir", str(self.cfg_dir), "--json"],
        )
        self.assertEqual(rb2_proc.returncode, 0, msg=rb2_proc.stderr)
        self.assertEqual(active_path.read_bytes(), orig_active_bytes)

    # -----------------------------------------------------------------------
    # 6. Idle & AC power gate blocks non-idle or battery runs
    # -----------------------------------------------------------------------

    def test_idle_and_ac_power_gate_blocks_unsafe_autonomous_runs(self) -> None:
        active_path, _ceiling_path, _prior = self._seed_active_profile("sm86-rtx3090-24g-glimmer-v1")
        orig_bytes = active_path.read_bytes()

        # On battery
        rc_batt, rep_batt = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=False,
            dry_run=True,
            hw_probe_fn=_fake_rtx3090_hw,
            idle_sample_fn=lambda: (4.0, 42.0, False),
        )
        self.assertEqual(rc_batt, hca.EXIT_NOT_IDLE)
        self.assertEqual(rep_batt["status"], "skipped_not_idle")
        self.assertFalse(rep_batt["idle_gate"]["on_ac_power"])
        self.assertEqual(active_path.read_bytes(), orig_bytes)

        # GPU busy
        rc_busy, rep_busy = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=False,
            dry_run=True,
            hw_probe_fn=_fake_rtx3090_hw,
            idle_sample_fn=lambda: (48.0, 45.0, True),
        )
        self.assertEqual(rc_busy, hca.EXIT_NOT_IDLE)
        self.assertEqual(rep_busy["status"], "skipped_not_idle")

    # -----------------------------------------------------------------------
    # 7. Customer report accurately reflects gains, rejections, rollbacks & pending approvals
    # -----------------------------------------------------------------------

    def test_customer_report_reflects_gains_rejections_rollbacks_and_pending_approvals(self) -> None:
        self._seed_active_profile("sm86-rtx3090-24g-glimmer-v1")

        proposer = _ScriptedProposer([
            hca.CandidateProposal(
                proposal_id="prop-accept-moe128",
                title="Tune moe_m_tile: 64 -> 128",
                runtime_changes={"moe_m_tile": 128},
                rationale="Higher MoE GEMM occupancy on RTX 3090",
            ),
            hca.CandidateProposal(
                proposal_id="prop-reject-qsa8",
                title="Tune qsa_split_k: 16 -> 8",
                runtime_changes={"qsa_split_k": 8},
                rationale="Test lower split-K",
            ),
            hca.CandidateProposal(
                proposal_id="prop-rollback-thermal",
                title="Tune prefill_chunk_rows: 512 -> 2048",
                runtime_changes={"prefill_chunk_rows": 2048},
                rationale="Push prefill chunk size",
            ),
            hca.CandidateProposal(
                proposal_id="prop-pending-pack",
                title="Upgrade model pack to Qwen4-35B-A3B",
                category="model_pack_change",
                model_target_changes={"mode": "single_qwen4", "primary_model": "Qwen4-35B-A3B-Obliterated"},
                rationale="Alternative model class for coding workloads",
                risk="high: changes model class",
            ),
        ])

        def mixed_eval(cand: Dict[str, Any], bounds: hca.SafetyEnvelopeBounds) -> hca.MeasurementResult:
            rc = cand["runtime_config"]
            if rc.get("prefill_chunk_rows") == 2048:
                return hca.MeasurementResult(
                    ok=True,
                    reason="ok",
                    parity_canary_passed=True,
                    gpu_temp_c=88.0,  # exceeds 83C ceiling -> automatic rollback
                    free_vram_gib=9.5,
                    metrics={"composite_score": 1.30, "c1_decode_tok_s": 240.0},
                )
            if rc.get("qsa_split_k") == 8:
                return hca.MeasurementResult(
                    ok=True,
                    reason="ok",
                    parity_canary_passed=True,
                    gpu_temp_c=68.0,
                    free_vram_gib=11.0,
                    metrics={
                        "workload_preset": "interactive",
                        "c1_decode_tok_s": 202.0,
                        "barbatos_decode_tps": 202.0,
                        "cold_6k_prefill_tok_s": 7400.0,
                        "warm_prefix_reuse_tok_s": 62000.0,
                        "short_ttft_ms": 48.0,
                        "composite_score": 1.05,  # regression vs 1.12 after moe_m_tile=128
                        "parity_canary_passed": True,
                    },
                )
            if rc.get("moe_m_tile") == 128:
                return hca.MeasurementResult(
                    ok=True,
                    reason="ok",
                    parity_canary_passed=True,
                    gpu_temp_c=71.0,
                    free_vram_gib=10.8,
                    metrics={
                        "workload_preset": "interactive",
                        "c1_decode_tok_s": 224.0,
                        "barbatos_decode_tps": 224.0,
                        "cold_6k_prefill_tok_s": 8600.0,
                        "warm_prefix_reuse_tok_s": 73100.0,
                        "short_ttft_ms": 42.0,
                        "composite_score": 1.12,
                        "parity_canary_passed": True,
                    },
                )
            return hca.MeasurementResult(
                ok=True,
                reason="ok",
                parity_canary_passed=True,
                gpu_temp_c=66.0,
                free_vram_gib=11.2,
                metrics={
                    "workload_preset": "interactive",
                    "c1_decode_tok_s": 196.0,
                    "barbatos_decode_tps": 196.0,
                    "cold_6k_prefill_tok_s": 7400.0,
                    "warm_prefix_reuse_tok_s": 62900.0,
                    "short_ttft_ms": 49.0,
                    "composite_score": 1.00,
                    "parity_canary_passed": True,
                },
            )

        rc, report = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=True,
            dry_run=True,
            proposer=proposer,
            evaluator_fn=mixed_eval,
            hw_probe_fn=_fake_rtx3090_hw,
        )
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertEqual(report["status"], "improved")
        self.assertEqual(len(report["accepted_changes"]), 1)
        self.assertEqual(len(report["rejected_proposals"]), 2)
        self.assertEqual(len(report["rollbacks"]), 1)
        self.assertEqual(len(report["pending_approvals"]), 1)

        md = hca.render_customer_report_markdown(report)
        self.assertIn("Baseline vs Final Metrics", md)
        self.assertIn("196.0 tok/s", md)
        self.assertIn("224.0 tok/s", md)
        self.assertIn("+12.00%", md)
        self.assertIn("prop-accept-moe128", md)
        self.assertIn("prop-reject-qsa8", md)
        self.assertIn("regression:", md)
        self.assertIn("prop-rollback-thermal", md)
        self.assertIn("thermal_violation", md)
        self.assertIn("byte_identical=`True`", md)
        self.assertIn("prop-pending-pack", md)
        self.assertIn("model_pack_change", md)
        self.assertIn("OFF (opt-in only, zero-PII)", md)

        # CLI `report` reproduces the persisted Markdown & JSON cleanly
        rep_cli = _run_cli("barbatos_hill_climb_agent.py", ["report", "--config-dir", str(self.cfg_dir)])
        self.assertEqual(rep_cli.returncode, 0, msg=rep_cli.stderr)
        self.assertIn("prop-accept-moe128", rep_cli.stdout)

    # -----------------------------------------------------------------------
    # 8. Telemetry opt-in zero-PII & local-only privacy guards
    # -----------------------------------------------------------------------

    def test_telemetry_opt_in_zero_pii_and_llm_loopback_guard(self) -> None:
        self._seed_active_profile("sm86-rtx3090-24g-glimmer-v1")

        # Default: telemetry OFF -> no receipt file emitted
        rc_off, rep_off = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=True,
            dry_run=True,
            max_trials=3,
            telemetry_opt_in=False,
            hw_probe_fn=_fake_rtx3090_hw,
        )
        self.assertEqual(rc_off, hca.EXIT_OK)
        self.assertFalse(rep_off["telemetry"]["opt_in"])
        self.assertFalse(rep_off["telemetry"]["emitted"])
        self.assertFalse((self.cfg_dir / hca.STATE_SUBDIR / "telemetry-receipt.json").exists())

        # Opt-in: telemetry emitted AND passes barbatos_receipt.validate_receipt() with zero errors
        rc_on, rep_on = hca.run_hill_climb_session(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            assume_idle=True,
            dry_run=True,
            max_trials=3,
            telemetry_opt_in=True,
            hw_probe_fn=_fake_rtx3090_hw,
        )
        self.assertEqual(rc_on, hca.EXIT_OK)
        self.assertTrue(rep_on["telemetry"]["emitted"])
        self.assertEqual(rep_on["telemetry"]["validation_errors"], [])
        tel_path = pathlib.Path(rep_on["telemetry"]["receipt_path"])
        self.assertTrue(tel_path.is_file())
        tel_data = json.loads(tel_path.read_text(encoding="utf-8"))
        self.assertEqual(br.validate_receipt(tel_data), [])

        # Privacy guard: LocalLlmAgentProposer refuses non-loopback cloud URLs
        with self.assertRaises(ValueError):
            hca.LocalLlmAgentProposer("https://api.example.com/v1", "gpt-test")

    # -----------------------------------------------------------------------
    # 9. CLI smoke tests for barbatos_hill_climb_agent.py and barbatos_install.py
    # -----------------------------------------------------------------------

    def test_cli_run_and_installer_hill_climb_delegation(self) -> None:
        self._seed_active_profile("sm86-rtx3090-24g-glimmer-v1")
        out_json = pathlib.Path(self.tmp.name) / "acceptance-report.json"
        out_md = pathlib.Path(self.tmp.name) / "acceptance-report.md"

        proc = _run_cli(
            "barbatos_install.py",
            [
                "hill-climb",
                "--config-dir",
                str(self.cfg_dir),
                "--registry",
                str(REGISTRY_PATH),
                "--profile-id",
                "sm86-rtx3090-24g-glimmer-v1",
                "--dry-run",
                "--assume-idle",
                "--max-trials",
                "6",
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
                "--format",
                "markdown",
            ],
        )
        # Note: on hosts without NVIDIA GPU, probe_hardware() returns CPU (unknown_hardware_class)
        # which correctly returns EXIT_APPROVAL_REQUIRED (4), OR EXIT_OK (0) on known NVIDIA/Apple hosts.
        self.assertIn(proc.returncode, (hca.EXIT_OK, hca.EXIT_APPROVAL_REQUIRED), msg=proc.stderr)
        self.assertTrue(out_json.is_file())
        self.assertTrue(out_md.is_file())
        data = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(data["schema_version"], hca.REPORT_SCHEMA_VERSION)


if __name__ == "__main__":
    unittest.main(verbosity=2)
