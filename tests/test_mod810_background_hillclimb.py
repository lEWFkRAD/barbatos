#!/usr/bin/env python3
"""Offline CI-safe tests for MOD-810 background hillclimb runner."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
sys.path.insert(0, str(TOOLS_DIR))
import barbatos_install as bi  # noqa: E402


def run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOLS_DIR / "barbatos_install.py"), *args],
        capture_output=True, text=True, check=False,
    )


class TestIdleGate(unittest.TestCase):
    def test_boundaries_strict(self) -> None:
        self.assertTrue(bi.is_idle_sample(14.9, 59.9, True))
        self.assertFalse(bi.is_idle_sample(15.0, 50.0, True))   # util must be <15
        self.assertFalse(bi.is_idle_sample(5.0, 60.0, True))    # temp must be <60
        self.assertFalse(bi.is_idle_sample(5.0, 50.0, False))   # AC required
        self.assertFalse(bi.is_idle_sample(None, 50.0, True))  # missing telemetry fails closed
        self.assertFalse(bi.is_idle_sample(5.0, None, True))

    def test_sustained_window_resets_on_busy(self) -> None:
        clock = [0.0]
        samples = iter([(10.0, 40.0, True)] * 2 + [(90.0, 40.0, True)]
                       + [(10.0, 40.0, True)] * 20)

        def fake_now() -> float:
            return clock[0]

        def fake_sleep(sec: float) -> None:
            clock[0] += sec

        ok = bi.wait_for_sustained_idle(
            lambda: next(samples), window_sec=60.0, poll_sec=5.0,
            max_wait_sec=1000.0, sleep=fake_sleep, now=fake_now)
        self.assertTrue(ok)
        # Busy sample at t=10 reset the streak; success needs a fresh full 60s.
        self.assertGreaterEqual(clock[0], 70.0)

    def test_never_idle_times_out(self) -> None:
        clock = [0.0]
        ok = bi.wait_for_sustained_idle(
            lambda: (99.0, 40.0, True), window_sec=60.0, poll_sec=5.0,
            max_wait_sec=30.0, sleep=lambda s: clock.__setitem__(0, clock[0] + s),
            now=lambda: clock[0])
        self.assertFalse(ok)

    def test_opt_in_env_and_flag(self) -> None:
        import os
        old = os.environ.pop("BARBATOS_BACKGROUND_HILLCLIMB", None)
        try:
            self.assertFalse(bi.background_enabled(False))
            self.assertTrue(bi.background_enabled(True))
            os.environ["BARBATOS_BACKGROUND_HILLCLIMB"] = "1"
            self.assertTrue(bi.background_enabled(False))
            os.environ["BARBATOS_BACKGROUND_HILLCLIMB"] = "0"
            self.assertFalse(bi.background_enabled(False))
        finally:
            if old is None:
                os.environ.pop("BARBATOS_BACKGROUND_HILLCLIMB", None)
            else:
                os.environ["BARBATOS_BACKGROUND_HILLCLIMB"] = old

    def test_receipt_ready_for_promote(self) -> None:
        self.assertTrue(bi.receipt_ready_for_promote({"parity_canary_passed": True}))
        self.assertTrue(bi.receipt_ready_for_promote(
            {"winning_scorecard": {"parity_canary_passed": True}}))
        self.assertFalse(bi.receipt_ready_for_promote({}))
        self.assertFalse(bi.receipt_ready_for_promote(
            {"winning_scorecard": {"parity_canary_passed": False}}))


class TestBackgroundCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out_dir = pathlib.Path(self.tmp.name) / "bg"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, extra: list[str]) -> subprocess.CompletedProcess[str]:
        return run_cli(["background-hillclimb", "--out-dir", str(self.out_dir),
                        "--assume-idle", "--dry-run", *extra])

    def test_disabled_by_default(self) -> None:
        r = run_cli(["background-hillclimb", "--out-dir", str(self.out_dir),
                     "--assume-idle", "--dry-run"])
        self.assertEqual(r.returncode, bi.EXIT_DISABLED)
        self.assertIn('"enabled": false', r.stdout)

    def test_dry_run_session_capped_and_not_promoted(self) -> None:
        r = self._run(["--background-hillclimb"])
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        session = json.loads((self.out_dir / "session-receipt.json").read_text())
        self.assertEqual(session["status"], "done")
        self.assertFalse(session["promoted"])  # dry-run never touches config dir
        self.assertEqual(session["scratch_bind"], "127.0.0.1:8123")
        tune = json.loads((self.out_dir / "tune-receipt.json").read_text())
        self.assertTrue(tune["parity_canary_passed"])  # promote Gate 1 can see it
        self.assertLessEqual(tune["trials_run"], 12)

    def test_caps_enforced(self) -> None:
        self.assertEqual(self._run(["--background-hillclimb", "--max-trials", "13"]).returncode, 1)
        self.assertEqual(self._run(["--background-hillclimb", "--max-seconds", "601"]).returncode, 1)

    def test_scratch_bind_must_be_loopback_8123_family(self) -> None:
        self.assertEqual(self._run(["--background-hillclimb", "--scratch-bind", "0.0.0.0:8123"]).returncode, 1)
        self.assertEqual(self._run(["--background-hillclimb", "--scratch-bind", "127.0.0.1:8012"]).returncode, 0)

    def test_promote_timeout_handled_gracefully(self) -> None:
        import unittest.mock as mock

        calls: list[dict] = []

        def fake_run(cmd, **kwargs):
            calls.append({"cmd": cmd, "timeout": kwargs.get("timeout")})
            if "barbatos_tune.py" in cmd[1]:
                out_p = pathlib.Path(cmd[cmd.index("--out-profile") + 1])
                out_r = pathlib.Path(cmd[cmd.index("--out-receipt") + 1])
                out_p.write_text("{}", encoding="utf-8")
                out_r.write_text(json.dumps({"parity_canary_passed": True, "trials_run": 2}), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, "", "")
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])

        args = bi.build_parser().parse_args([
            "background-hillclimb", "--background-hillclimb",
            "--out-dir", str(self.out_dir), "--config-dir", str(self.out_dir / "cfg"),
            "--assume-idle", "--live", "--model-path", "/tmp/fake.basalt",
            "--max-seconds", "42",
        ])
        with mock.patch.object(bi.subprocess, "run", side_effect=fake_run):
            rc = bi.cmd_background_hillclimb(args)
        self.assertEqual(rc, bi.EXIT_VALIDATION)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["timeout"], 42)
        session = json.loads((self.out_dir / "session-receipt.json").read_text())
        self.assertEqual(session["status"], "promote_timeout")
        self.assertFalse(session["promoted"])
        self.assertIn("timed out", session["promote_reason"])


if __name__ == "__main__":
    unittest.main()
