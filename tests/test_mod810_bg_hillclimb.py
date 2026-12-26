"""Tests for MOD-808 (Windows LocalApplicationData paths) and MOD-810 / MOD-811 (background hillclimb runner)."""
from __future__ import annotations

import argparse
import http.server
import json
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import barbatos_bg_hillclimb as bg  # noqa: E402
import barbatos_install  # noqa: E402
from barbatos_tune import canonical_profile_sha256  # noqa: E402


def _make_profile(profile_id: str, composite_score: float) -> dict:
    hw = {"vendor": "nvidia", "arch": "sm_120", "vram_gib": 96}
    model_target = {"family": "muse_glimmer", "quant": "nvfp4"}
    runtime_cfg = {"max_slots": 32, "batch_size": 64, "ctx_len": 262144}
    return {
        "schema_version": "1.0.0",
        "profile_id": profile_id,
        "hardware_fingerprint": hw,
        "model_target": model_target,
        "runtime_config": runtime_cfg,
        "safety_envelope": {
            "estimated_vram_gib": 28.0,
            "min_free_vram_gib": 4.0,
            "turbofit_ceiling_tier": "blackwell-96g",
            "max_temp_c": 88,
        },
        "scorecard": {"composite_score": composite_score},
        "provenance": {
            "source": "test",
            "status": "verified",
            "profile_sha256": canonical_profile_sha256(
                {
                    "hardware_fingerprint": hw,
                    "model_target": model_target,
                    "runtime_config": runtime_cfg,
                }
            ),
        },
    }


class TestMod808WindowsLocalAppData(unittest.TestCase):
    def test_windows_paths_resolve_identically_in_host_and_msix_sandbox(self) -> None:
        host_local = r"C:\Users\Jeff\AppData\Local"
        msix_local = r"C:\Users\Jeff\AppData\Local\Packages\OnyxIntelligenceSystemsLLC.Modesty_xyz\LocalCache\Local"
        for root in (host_local, msix_local):
            env = {
                "LOCALAPPDATA": root,
                "XDG_CONFIG_HOME": "/should/be/ignored",
                "XDG_DATA_HOME": "/should/be/ignored",
            }
            cfg = barbatos_install.default_config_dir(platform="win32", env=env)
            packs = barbatos_install.default_packs_dir(platform="win32", env=env)
            self.assertEqual(cfg, pathlib.Path(root) / "Barbatos")
            self.assertEqual(packs, pathlib.Path(root) / "Barbatos" / "packs")
            self.assertNotIn(".config", str(cfg))
            self.assertNotIn(".local", str(packs))


class TestMod810And811BackgroundHillclimb(unittest.TestCase):
    def _base_args(self, config_dir: pathlib.Path, receipts_dir: pathlib.Path, **overrides) -> argparse.Namespace:
        defaults = dict(
            background_hillclimb=True,
            bind=bg.SCRATCH_BIND,
            max_trials=12,
            max_minutes=10.0,
            min_gain_pct=1.0,
            idle_window_sec=60.0,
            idle_poll_sec=20.0,
            preset="mixed",
            model_path="/tmp/fake.basalt",
            barbatos_bin="barbatos",
            dry_run=False,
            config_dir=str(config_dir),
            receipts_dir=str(receipts_dir),
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def test_opt_in_default_off_and_env_enable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            args = self._base_args(p / "cfg", p / "rcpt", background_hillclimb=False)
            rc, summary = bg.run_background_session(args, env={})
            self.assertEqual(rc, bg.EXIT_NOT_ENABLED)
            self.assertFalse(summary["ran"])
            self.assertEqual(summary["reason"], "opt_in_disabled")
            self.assertTrue(bg.is_opt_in_enabled(False, env={bg.ENV_OPT_IN: "1"}))

    def test_hard_caps_enforced_for_trials_minutes_and_scratch_port(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            # Non-scratch bind rejected
            rc, s = bg.run_background_session(self._base_args(p / "cfg", p / "rcpt", bind="127.0.0.1:8019"), env={})
            self.assertEqual(rc, bg.EXIT_VALIDATION)
            self.assertEqual(s["reason"], "cap_violation")
            # >12 trials rejected
            rc, s = bg.run_background_session(self._base_args(p / "cfg", p / "rcpt", max_trials=13), env={})
            self.assertEqual(rc, bg.EXIT_VALIDATION)
            # >10 minutes rejected
            rc, s = bg.run_background_session(self._base_args(p / "cfg", p / "rcpt", max_minutes=10.5), env={})
            self.assertEqual(rc, bg.EXIT_VALIDATION)
            # zero idle poll with positive idle window rejected (fail-closed)
            rc, s = bg.run_background_session(
                self._base_args(p / "cfg", p / "rcpt", idle_window_sec=60.0, idle_poll_sec=0.0), env={}
            )
            self.assertEqual(rc, bg.EXIT_VALIDATION)
            ok, samples = bg.wait_for_sustained_idle(
                window_sec=60.0, poll_sec=0.0, probe_fn=lambda: (True, {"idle_ready": True})
            )
            self.assertFalse(ok)
            self.assertEqual(len(samples), 1)

    def test_dry_run_never_promotes_even_with_passing_parity_and_large_gain(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            cfg_dir = root / "cfg"
            rcpt_dir = root / "receipts"
            cfg_dir.mkdir()
            incumbent = _make_profile("incumbent-v1", composite_score=100.0)
            active_path = cfg_dir / barbatos_install.ACTIVE_PROFILE_NAME
            active_path.write_text(json.dumps(incumbent, indent=2), encoding="utf-8")
            incumbent_before = active_path.read_text(encoding="utf-8")

            now_box = [0.0]

            def fake_tuner_big_win(**kw):
                cand = _make_profile("cand-dry-win", composite_score=125.0)
                kw["out_profile"].write_text(json.dumps(cand), encoding="utf-8")
                kw["out_receipt"].write_text(
                    json.dumps({
                        "parity_canary_passed": True,
                        "trials_run": 3,
                        "winning_scorecard": {"composite_score": 125.0},
                    }),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

            args = self._base_args(cfg_dir, rcpt_dir, dry_run=True)
            rc, summary = bg.run_background_session(
                args,
                env={},
                probe_fn=lambda: (True, {"idle_ready": True}),
                sleep_fn=lambda dt: now_box.__setitem__(0, now_box[0] + dt),
                monotonic_fn=lambda: now_box[0],
                tuner_runner=fake_tuner_big_win,
            )
            self.assertEqual(rc, 0)
            self.assertTrue(summary["ran"])
            self.assertFalse(summary["promoted"])
            self.assertEqual(summary["promote_reason"], "dry_run")
            self.assertEqual(active_path.read_text(encoding="utf-8"), incumbent_before)

    def test_idle_gate_blocks_when_busy_hot_or_battery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            args = self._base_args(p / "cfg", p / "rcpt")
            busy_probe = lambda: (False, {"idle_ready": False, "gpu_util_pct": 42.0, "gpu_temp_c": 65.0, "on_ac_power": False, "reasons": ["gpu_busy", "gpu_hot", "on_battery"]})
            rc, summary = bg.run_background_session(args, env={}, probe_fn=busy_probe)
            self.assertEqual(rc, bg.EXIT_NOT_IDLE)
            self.assertFalse(summary["ran"])
            self.assertEqual(summary["reason"], "not_idle")

    def test_mod811_idle_session_emits_receipt_leaves_live_untouched_and_gates_promotion(self) -> None:
        # Spin up a mock live server to prove zero requests ever touch the live instance.
        live_hits: list[str] = []

        class LiveHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                live_hits.append(self.path)
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        live_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), LiveHandler)
        srv_thread = threading.Thread(target=live_srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                cfg_dir = root / "cfg"
                rcpt_dir = root / "receipts"
                cfg_dir.mkdir()
                incumbent = _make_profile("incumbent-v1", composite_score=100.0)
                active_path = cfg_dir / barbatos_install.ACTIVE_PROFILE_NAME
                active_path.write_text(json.dumps(incumbent, indent=2), encoding="utf-8")
                incumbent_before = active_path.read_text(encoding="utf-8")

                # Simulated monotonic clock advancing 20s per sleep over a 60s continuous idle window.
                now_box = [0.0]

                def fake_mono() -> float:
                    return now_box[0]

                def fake_sleep(dt: float) -> None:
                    now_box[0] += dt

                idle_probe = lambda: (True, {"idle_ready": True, "gpu_util_pct": 3.0, "gpu_temp_c": 41.0, "on_ac_power": True, "reasons": []})

                # Case A: Gain < 1% (100.5 vs 100.0 = +0.5%) -> receipt emitted, active-profile.json UNCHANGED.
                def fake_tuner_small_gain(**kw):
                    cand = _make_profile("cand-small", composite_score=100.5)
                    kw["out_profile"].write_text(json.dumps(cand), encoding="utf-8")
                    kw["out_receipt"].write_text(
                        json.dumps({
                            "parity_canary_passed": True,
                            "trials_run": 4,
                            "winning_scorecard": {"composite_score": 100.5},
                        }),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

                args = self._base_args(cfg_dir, rcpt_dir)
                rc, s_small = bg.run_background_session(
                    args, env={}, probe_fn=idle_probe, sleep_fn=fake_sleep, monotonic_fn=fake_mono, tuner_runner=fake_tuner_small_gain
                )
                self.assertEqual(rc, 0)
                self.assertTrue(s_small["ran"])
                self.assertFalse(s_small["promoted"])
                self.assertTrue(pathlib.Path(s_small["receipt_path"]).is_file())
                self.assertEqual(active_path.read_text(encoding="utf-8"), incumbent_before)

                # Case B: Gain >= 1% (+3.0%) but parity canary FAILED -> active-profile.json UNCHANGED.
                now_box[0] = 0.0

                def fake_tuner_bad_parity(**kw):
                    cand = _make_profile("cand-bad-parity", composite_score=103.0)
                    kw["out_profile"].write_text(json.dumps(cand), encoding="utf-8")
                    kw["out_receipt"].write_text(
                        json.dumps({
                            "parity_canary_passed": False,
                            "trials_run": 5,
                            "winning_scorecard": {"composite_score": 103.0},
                        }),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

                rc, s_bad = bg.run_background_session(
                    args, env={}, probe_fn=idle_probe, sleep_fn=fake_sleep, monotonic_fn=fake_mono, tuner_runner=fake_tuner_bad_parity
                )
                self.assertEqual(rc, 0)
                self.assertFalse(s_bad["promoted"])
                self.assertEqual(active_path.read_text(encoding="utf-8"), incumbent_before)

                # Case C: Parity PASSED + real >= 1% gain (102.5 vs 100.0 = +2.5%) -> atomically promoted!
                now_box[0] = 0.0

                def fake_tuner_real_win(**kw):
                    cand = _make_profile("cand-real-win", composite_score=102.5)
                    kw["out_profile"].write_text(json.dumps(cand), encoding="utf-8")
                    kw["out_receipt"].write_text(
                        json.dumps({
                            "parity_canary_passed": True,
                            "trials_run": 6,
                            "winning_scorecard": {"composite_score": 102.5},
                        }),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

                rc, s_win = bg.run_background_session(
                    args, env={}, probe_fn=idle_probe, sleep_fn=fake_sleep, monotonic_fn=fake_mono, tuner_runner=fake_tuner_real_win
                )
                self.assertEqual(rc, 0)
                self.assertTrue(s_win["ran"])
                self.assertTrue(s_win["promoted"])
                self.assertEqual(s_win["scratch_bind"], bg.SCRATCH_BIND)
                promoted_profile = json.loads(active_path.read_text(encoding="utf-8"))
                self.assertEqual(promoted_profile["profile_id"], "cand-real-win")
                self.assertEqual(live_hits, [], "Live server must never be touched during background hillclimb")
        finally:
            live_srv.shutdown()
            live_srv.server_close()


if __name__ == "__main__":
    unittest.main()
