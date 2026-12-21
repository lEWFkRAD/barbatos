#!/usr/bin/env python3
"""Offline CI-safe tests for MOD-874 profiles, HF pack fetch, install loop, and 6-row matrix."""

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
import time
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
SCRIPTS_DIR = REPO_ROOT / "scripts"
PROFILES_DIR = REPO_ROOT / "profiles"
SCHEMA_PATH = PROFILES_DIR / "hardware-profile.schema.v1.json"
REGISTRY_PATH = PROFILES_DIR / "initial-priors.v1.json"
RTX3060_PATH = PROFILES_DIR / "sm86-rtx3060-12g-qwen4-v1.json"
TEMPLATE_PATH = REPO_ROOT / "docs" / "bug-reports" / "TEMPLATE-mod874.md"

for p in (TOOLS_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import barbatos_install as bi  # noqa: E402
import barbatos_tune as bt  # noqa: E402
import mod874_hillclimb_matrix as m874  # noqa: E402
import mod874_install_loop as il  # noqa: E402


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _start_test_hf_server(routes: dict[str, tuple[int, bytes]]) -> tuple[_ThreadingHTTPServer, str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path not in routes:
                self.send_response(404)
                self.end_headers()
                return
            code, body = routes[path]
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = _ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class TestMod874ProfilesAndMatrix(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = pathlib.Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_all_priors_match_schema_and_canonical_sha256(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        self.assertIn(
            "single_glimmer",
            schema["properties"]["model_target"]["properties"]["mode"]["enum"],
        )

        registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        profiles = registry["profiles"]
        self.assertGreaterEqual(len(profiles), 18)

        seen_ids: set[str] = set()
        for profile in profiles:
            pid = profile["profile_id"]
            self.assertNotIn(pid, seen_ids)
            seen_ids.add(pid)
            ok, msg = m874.validate_profile_against_schema(profile, SCHEMA_PATH)
            self.assertTrue(ok, msg=f"{pid}: {msg}")

        # Standalone sm86-rtx3060-12g-qwen4-v1.json exists and matches registry entry
        self.assertTrue(RTX3060_PATH.exists())
        rtx3060 = json.loads(RTX3060_PATH.read_text(encoding="utf-8"))
        ok_3060, msg_3060 = m874.validate_profile_against_schema(rtx3060, SCHEMA_PATH)
        self.assertTrue(ok_3060, msg=msg_3060)
        reg_3060 = next(p for p in profiles if p["profile_id"] == "sm86-rtx3060-12g-qwen4-v1")
        self.assertEqual(rtx3060, reg_3060)

        # Verify Muse Glimmer entries exist
        glimmer_ids = [
            p["profile_id"]
            for p in profiles
            if p.get("model_target", {}).get("mode") == "single_glimmer"
        ]
        self.assertIn("sm120-rtxpro6000-96g-glimmer-v1", glimmer_ids)
        self.assertIn("sm86-rtx3060-12g-glimmer-v1", glimmer_ids)
        self.assertIn("apple-m4pro-24g-glimmer-metal-v1", glimmer_ids)

    def test_tune_bandwidth_and_glimmer_affinity(self) -> None:
        self.assertEqual(bt._estimate_nvidia_bw("NVIDIA GeForce RTX 3080", "sm_86"), 760.0)
        self.assertEqual(bt._estimate_nvidia_bw("NVIDIA GeForce RTX 3060", "sm_86"), 360.0)

        for row_name, row_cfg in m874.MATRIX_ROWS.items():
            hw = row_cfg["hardware"]
            glimmer_prior = bt.select_starting_prior(hw, REGISTRY_PATH, model="muse-glimmer")
            self.assertEqual(
                glimmer_prior["profile_id"],
                row_cfg["expected_priors"]["muse-glimmer"],
                msg=f"row={row_name}",
            )
            qwen4_prior = bt.select_starting_prior(hw, REGISTRY_PATH, model="qwen4")
            self.assertEqual(
                qwen4_prior["profile_id"],
                row_cfg["expected_priors"]["qwen4"],
                msg=f"row={row_name}",
            )

    def test_fetch_pack_sha256_verify_and_fail_closed(self) -> None:
        pack_bytes = b"BASALTMF\x02\x00TEST_PACK_DATA_MOD874" * 8
        good_sha = hashlib.sha256(pack_bytes).hexdigest()
        bad_sha = "0" * 64
        pack_name = "Muse-Glimmer-1.5-30B-NVFP4.basalt"
        bad_name = "Tampered-Pack.basalt"
        missing_sha_name = "No-Sha-Pack.basalt"
        line2_sha_name = "Line2-Sha-Pack.basalt"

        srv, base_url = _start_test_hf_server({
            f"/lEWFkRAD/Barbatos-Packs/resolve/main/{pack_name}": (200, pack_bytes),
            f"/lEWFkRAD/Barbatos-Packs/resolve/main/{pack_name}.sha256": (
                200,
                f"{good_sha}  {pack_name}\n".encode("utf-8"),
            ),
            f"/lEWFkRAD/Barbatos-Packs/resolve/main/{bad_name}": (200, pack_bytes),
            f"/lEWFkRAD/Barbatos-Packs/resolve/main/{bad_name}.sha256": (
                200,
                f"{bad_sha}  {bad_name}\n".encode("utf-8"),
            ),
            f"/lEWFkRAD/Barbatos-Packs/resolve/main/{missing_sha_name}": (200, pack_bytes),
            f"/lEWFkRAD/Barbatos-Packs/resolve/main/{line2_sha_name}": (200, pack_bytes),
            f"/lEWFkRAD/Barbatos-Packs/resolve/main/{line2_sha_name}.sha256": (
                200,
                f"# comment first line\n{good_sha}  {line2_sha_name}\n".encode("utf-8"),
            ),
        })
        try:
            packs_dir = self.tmp_path / "packs"
            # 0. Omitting --expected-sha256 fails closed by default (never silently trusts same-origin sidecar)
            unpinned_proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "barbatos_install.py"),
                    "fetch-pack",
                    "--pack-file",
                    pack_name,
                    "--hf-base-url",
                    base_url,
                    "--packs-dir",
                    str(packs_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(unpinned_proc.returncode, bi.EXIT_SHA_MISMATCH)
            self.assertIn("expected SHA-256 pin is required", unpinned_proc.stderr)
            self.assertFalse((packs_dir / pack_name).exists())

            # 1. Valid fetch-pack with explicit --expected-sha256
            ok_proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "barbatos_install.py"),
                    "fetch-pack",
                    "--pack-file",
                    pack_name,
                    "--hf-base-url",
                    base_url,
                    "--packs-dir",
                    str(packs_dir),
                    "--expected-sha256",
                    good_sha,
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stderr)
            ok_json = json.loads(ok_proc.stdout)
            self.assertTrue(ok_json["verified"])
            self.assertEqual(ok_json["sha256"], good_sha)
            installed_path = packs_dir / pack_name
            self.assertTrue(installed_path.exists())
            self.assertEqual(installed_path.stat().st_mode & 0o777, 0o444)

            # 2. Tampered SHA-256 fails closed with exit code 3 and leaves no target or .part
            bad_proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "barbatos_install.py"),
                    "fetch-pack",
                    "--pack-file",
                    bad_name,
                    "--hf-base-url",
                    base_url,
                    "--packs-dir",
                    str(packs_dir),
                    "--expected-sha256",
                    bad_sha,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad_proc.returncode, bi.EXIT_SHA_MISMATCH)
            self.assertIn("BARBATOS_PACK_HASH_MISMATCH", bad_proc.stderr)
            self.assertFalse((packs_dir / bad_name).exists())
            self.assertEqual(list(packs_dir.glob("*.part")), [])

            # 3. Explicit --allow-unauthenticated-sidecar accepts valid first-token hash, rejects missing or line-2 hash
            sidecar_ok = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "barbatos_install.py"),
                    "fetch-pack",
                    "--pack-file",
                    pack_name,
                    "--hf-base-url",
                    base_url,
                    "--packs-dir",
                    str(packs_dir),
                    "--allow-unauthenticated-sidecar",
                    "--force",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(sidecar_ok.returncode, 0, msg=sidecar_ok.stderr)

            miss_proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "barbatos_install.py"),
                    "fetch-pack",
                    "--pack-file",
                    missing_sha_name,
                    "--hf-base-url",
                    base_url,
                    "--packs-dir",
                    str(packs_dir),
                    "--allow-unauthenticated-sidecar",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(miss_proc.returncode, bi.EXIT_SHA_MISMATCH)
            self.assertFalse((packs_dir / missing_sha_name).exists())

            line2_proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "barbatos_install.py"),
                    "fetch-pack",
                    "--pack-file",
                    line2_sha_name,
                    "--hf-base-url",
                    base_url,
                    "--packs-dir",
                    str(packs_dir),
                    "--allow-unauthenticated-sidecar",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(line2_proc.returncode, bi.EXIT_SHA_MISMATCH)
            self.assertFalse((packs_dir / line2_sha_name).exists())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_all_six_matrix_rows_dry_run_and_bug_reports(self) -> None:
        report_dir = self.tmp_path / "matrix_reports"
        expected_rows = [
            "rtx3080-1",
            "rtx3080-susan",
            "rtx3090",
            "rtx3060-12g",
            "mac-m4pro",
            "rtxpro6000",
        ]
        for row in expected_rows:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "mod874_hillclimb_matrix.py"),
                    "--matrix-row",
                    row,
                    "--model",
                    "both",
                    "--dry-run",
                    "--report-dir",
                    str(report_dir),
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"row={row} stderr={proc.stderr}")
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["verdict"], "PASS")
            self.assertEqual(payload["gate_order"], ["MOD-84", "D3", "MOD-5"])
            self.assertTrue(payload["zero_kill_invariant"])
            self.assertEqual(len(payload["model_runs"]), 2)

            # Never mix estimated_prior with verified_physical in dry-run
            for run in payload["model_runs"]:
                self.assertEqual(
                    run["provenance_status"],
                    run["initial_provenance_status"],
                )

            if row == "rtx3090":
                mod5 = next(g for g in payload["gates"] if g["gate"] == "MOD-5")
                self.assertEqual(mod5["mitigation"]["max_graphics_clock_mhz"], 1450.0)
                self.assertEqual(mod5["mitigation"]["max_power_limit_w"], 250.0)

            md_path = pathlib.Path(payload["report_paths"]["markdown"])
            json_path = pathlib.Path(payload["report_paths"]["json"])
            self.assertTrue(md_path.exists())
            self.assertTrue(json_path.exists())
            md_text = md_path.read_text(encoding="utf-8")
            self.assertNotIn("{{", md_text)
            self.assertIn(row, md_text)

    def test_susan_3080_after_hours_gate_and_override(self) -> None:
        report_dir = self.tmp_path / "susan_reports"
        # Monday 14:30 local -> business hours
        biz_proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "mod874_hillclimb_matrix.py"),
                "--matrix-row",
                "rtx3080-susan",
                "--model",
                "qwen4",
                "--live",
                "--now",
                "2026-12-21T14:30:00",
                "--skip-compile-gate",
                "--report-dir",
                str(report_dir),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(biz_proc.returncode, m874.EXIT_AFTER_HOURS_REFUSED)
        biz_payload = json.loads(biz_proc.stdout)
        self.assertEqual(biz_payload["verdict"], "BLOCKED")
        self.assertEqual(biz_payload["gate_order"], ["MOD-84", "D3", "MOD-5"])
        d3 = next(g for g in biz_payload["gates"] if g["gate"] == "D3")
        self.assertEqual(d3["status"], "REFUSED_BUSINESS_HOURS")
        self.assertFalse(d3["passed"])

        # Dry-run succeeds even during business hours
        dry_proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "mod874_hillclimb_matrix.py"),
                "--matrix-row",
                "rtx3080-susan",
                "--model",
                "qwen4",
                "--dry-run",
                "--now",
                "2026-12-21T14:30:00",
                "--report-dir",
                str(report_dir),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(dry_proc.returncode, 0, msg=dry_proc.stderr)

        # After-hours (21:30) and explicit override pass Gate 2 D3 cleanly
        after_dt = m874.parse_local_clock("2026-12-21T21:30:00")
        g_after = m874._run_gate_d3(
            "rtx3080-susan",
            m874.MATRIX_ROWS["rtx3080-susan"],
            live=True,
            local_dt=after_dt,
            force_after_hours_override=False,
        )
        self.assertTrue(g_after["passed"])

        biz_dt = m874.parse_local_clock("2026-12-21T14:30:00")
        g_override = m874._run_gate_d3(
            "rtx3080-susan",
            m874.MATRIX_ROWS["rtx3080-susan"],
            live=True,
            local_dt=biz_dt,
            force_after_hours_override=True,
        )
        self.assertTrue(g_override["passed"])
        self.assertEqual(g_override["status"], "OVERRIDDEN")

    def test_rtx3090_mod5_xid62_gate_enforcement(self) -> None:
        cfg_3090 = m874.MATRIX_ROWS["rtx3090"]
        bad = m874._run_gate_mod5(
            "rtx3090", cfg_3090, live=True, xid62_clock_mhz=1800.0, xid62_power_w=350.0
        )
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["status"], "FAILED_XID62_CAP")

        good = m874._run_gate_mod5(
            "rtx3090", cfg_3090, live=True, xid62_clock_mhz=1450.0, xid62_power_w=250.0
        )
        self.assertTrue(good["passed"])
        self.assertEqual(good["status"], "PASSED")

    def test_isolated_install_uninstall_reinstall_loop_both_models(self) -> None:
        report_dir = self.tmp_path / "loop_reports"
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "mod874_install_loop.py"),
                "--isolated",
                "--model",
                "both",
                "--report-dir",
                str(report_dir),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(summary["run_mode"], "isolated")
        self.assertEqual(len(summary["model_runs"]), 2)

        for mr in summary["model_runs"]:
            self.assertEqual(mr["verdict"], "PASS")
            self.assertEqual(mr["round1_sha256"], mr["reinstall_sha256"])
            for phase in ("install", "probe", "sha256", "serve", "chat", "uninstall", "reinstall"):
                self.assertEqual(mr["phases"][phase]["status"], "PASS", msg=f"{mr['model_key']}:{phase}")

        md_path = pathlib.Path(summary["report_paths"]["markdown"])
        self.assertTrue(md_path.exists())
        md_text = md_path.read_text(encoding="utf-8")
        self.assertNotIn("{{", md_text)
        self.assertIn("Muse Glimmer", md_text)
        self.assertIn("Qwen4", md_text)

    def test_mod84_failure_short_circuits_downstream_gates_and_probe_hardware(self) -> None:
        report_dir = self.tmp_path / "short_circuit_mod84"
        failed_g1 = {
            "gate": "MOD-84",
            "order": 1,
            "passed": False,
            "status": "FAILED",
            "commands": ["cargo check --workspace"],
            "detail": "simulated compile gate failure",
        }
        with (
            mock.patch.object(m874, "_run_gate_mod84", return_value=failed_g1) as m_g1,
            mock.patch.object(m874, "_run_gate_d3") as m_g2,
            mock.patch.object(m874, "_run_gate_mod5") as m_g3,
            mock.patch.object(m874, "_probe_xid62_limits_readonly") as m_xid,
            mock.patch.object(bt, "probe_hardware") as m_probe,
        ):
            rc, payload = m874.run_matrix(
                matrix_row="rtx3090",
                model_arg="qwen4",
                live=True,
                report_dir=report_dir,
            )
        self.assertEqual(rc, m874.EXIT_GATE_FAILED)
        m_g1.assert_called_once()
        m_g2.assert_not_called()
        m_g3.assert_not_called()
        m_xid.assert_not_called()
        m_probe.assert_not_called()
        self.assertEqual(payload["gate_order"], ["MOD-84", "D3", "MOD-5"])
        self.assertEqual(payload["gates"][1]["status"], "SKIPPED_UPSTREAM_FAILED")
        self.assertFalse(payload["gates"][1]["passed"])
        self.assertEqual(payload["gates"][2]["status"], "SKIPPED_UPSTREAM_FAILED")
        self.assertFalse(payload["gates"][2]["passed"])
        self.assertFalse(payload["zero_kill_invariant"])

    def test_d3_refusal_short_circuits_mod5_and_probe_hardware(self) -> None:
        report_dir = self.tmp_path / "short_circuit_d3"
        with (
            mock.patch.object(m874, "_run_gate_mod5") as m_g3,
            mock.patch.object(m874, "_probe_xid62_limits_readonly") as m_xid,
            mock.patch.object(bt, "probe_hardware") as m_probe,
        ):
            rc, payload = m874.run_matrix(
                matrix_row="rtx3080-susan",
                model_arg="qwen4",
                live=True,
                now_arg="2026-12-21T14:30:00",
                skip_compile_gate=True,
                report_dir=report_dir,
            )
        self.assertEqual(rc, m874.EXIT_AFTER_HOURS_REFUSED)
        m_g3.assert_not_called()
        m_xid.assert_not_called()
        m_probe.assert_not_called()
        self.assertEqual(payload["gate_order"], ["MOD-84", "D3", "MOD-5"])
        self.assertEqual(payload["gates"][1]["status"], "REFUSED_BUSINESS_HOURS")
        self.assertEqual(payload["gates"][2]["status"], "SKIPPED_UPSTREAM_FAILED")
        self.assertFalse(payload["gates"][2]["passed"])
        self.assertFalse(payload["zero_kill_invariant"])

        # Also verify D3 failure on rtx3090 short-circuits MOD-5 and _probe_xid62_limits_readonly
        failed_d3 = {
            "gate": "D3",
            "order": 2,
            "passed": False,
            "status": "FAILED",
            "detail": "simulated D3 failure",
        }
        with (
            mock.patch.object(m874, "_run_gate_d3", return_value=failed_d3),
            mock.patch.object(m874, "_probe_xid62_limits_readonly") as m_xid_3090,
            mock.patch.object(bt, "probe_hardware") as m_probe_3090,
        ):
            rc2, payload2 = m874.run_matrix(
                matrix_row="rtx3090",
                model_arg="qwen4",
                live=True,
                skip_compile_gate=True,
                report_dir=report_dir,
            )
        self.assertEqual(rc2, m874.EXIT_GATE_FAILED)
        m_xid_3090.assert_not_called()
        m_probe_3090.assert_not_called()
        self.assertEqual(payload2["gates"][2]["status"], "SKIPPED_UPSTREAM_FAILED")

    def test_live_install_loop_both_models_cleans_up_and_preserves_unrelated_packs(self) -> None:
        packs_dir = self.tmp_path / "live_packs"
        config_dir = self.tmp_path / "live_cfg"
        report_dir = self.tmp_path / "live_reports"
        packs_dir.mkdir(parents=True, exist_ok=True)
        config_dir.mkdir(parents=True, exist_ok=True)

        unrelated_pack = packs_dir / "user-unrelated.basalt"
        unrelated_pack.write_bytes(b"KEEP_ME")
        unrelated_cfg = config_dir / "user-settings.json"
        unrelated_cfg.write_text('{"keep": true}\n', encoding="utf-8")

        mock_bin = self.tmp_path / "bin" / "barbatos"
        il._write_mock_barbatos_bin(mock_bin)

        blobs = {
            il.MODEL_PACK_SPECS["muse-glimmer"]["pack_file"]: b"BASALTMF\x02GLIMMER_LIVE_TEST" * 16,
            il.MODEL_PACK_SPECS["qwen4"]["pack_file"]: b"BASALTMF\x02QWEN4_LIVE_TEST" * 16,
        }
        expected_shas = {
            mk: hashlib.sha256(blobs[il.MODEL_PACK_SPECS[mk]["pack_file"]]).hexdigest()
            for mk in ("muse-glimmer", "qwen4")
        }
        srv, _thread, mock_hf_url = il._start_mock_hf_server(blobs)
        try:
            t0 = time.monotonic()
            rc, summary = il.run_install_loop(
                isolated=False,
                model_arg="both",
                report_dir=report_dir,
                packs_dir=packs_dir,
                config_dir=config_dir,
                barbatos_bin=str(mock_bin),
                hf_base_url=mock_hf_url,
                expected_shas=expected_shas,
            )
            elapsed = time.monotonic() - t0
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(rc, 0, msg=summary.get("anomalies"))
        self.assertEqual(summary["verdict"], "PASS")
        self.assertEqual(len(summary["model_runs"]), 2)
        # Mock SIGTERM shutdown should be sub-second (no 10s deadlock)
        self.assertLess(elapsed, 8.0, msg=f"mock shutdown took too long: {elapsed:.2f}s")
        # Unrelated user files must remain untouched, loop files cleaned up
        self.assertTrue(unrelated_pack.exists())
        self.assertTrue(unrelated_cfg.exists())
        self.assertFalse((config_dir / bi.ACTIVE_PROFILE_NAME).exists())
        self.assertFalse((config_dir / bi.TURBOFIT_CEILING_NAME).exists())
        for spec in il.MODEL_PACK_SPECS.values():
            self.assertFalse((packs_dir / spec["pack_file"]).exists())

    def test_fetch_pack_rejects_invalid_out_names_without_traceback(self) -> None:
        packs_dir = self.tmp_path / "out_name_packs"
        for bad_name in ("..", ".", ""):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "barbatos_install.py"),
                    "fetch-pack",
                    "--pack-file",
                    "Muse-Glimmer-1.5-30B-NVFP4.basalt",
                    "--out-name",
                    bad_name,
                    "--packs-dir",
                    str(packs_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, bi.EXIT_VALIDATION, msg=f"out_name={bad_name!r}")
            self.assertNotIn("Traceback", proc.stderr)
            self.assertFalse(packs_dir.exists())

    def test_xid62_probe_prefers_applications_clock_and_mac_mod84_commands(self) -> None:
        with mock.patch("subprocess.check_output", return_value="1410, 1410, 1950, 250.00\n"):
            clk, pwr, err = m874._probe_xid62_limits_readonly()
        self.assertIsNone(err)
        self.assertEqual(clk, 1410.0)
        self.assertEqual(pwr, 250.0)

        g1_mac = m874._run_gate_mod84(m874.MATRIX_ROWS["mac-m4pro"], live=False, skip_compile_gate=False)
        for cmd in g1_mac["commands"]:
            self.assertNotIn("--features metal", cmd)

    def test_install_loop_failure_sets_zero_kill_invariant_false(self) -> None:
        report_dir = self.tmp_path / "loop_fail_reports"
        rc, summary = il.run_install_loop(
            isolated=False,
            model_arg="qwen4",
            report_dir=report_dir,
            packs_dir=self.tmp_path / "p",
            config_dir=self.tmp_path / "c",
            hf_base_url="http://127.0.0.1:1",
        )
        self.assertNotEqual(rc, 0)
        self.assertEqual(summary["verdict"], "FAIL")
        self.assertFalse(summary["zero_kill_invariant"])

    def test_windows_localappdata_default_dirs(self) -> None:
        env = {"LOCALAPPDATA": r"C:\Users\alice\AppData\Local"}
        cfg = bi.default_config_dir(platform="win32", env=env)
        packs = bi.default_packs_dir(platform="win32", env=env)
        self.assertEqual(cfg.parts[-1], "Barbatos")
        self.assertEqual(packs.parts[-2:], ("Barbatos", "packs"))

    def test_fetch_pack_rejects_disallowed_schemes_redirects_max_bytes_and_backslash(self) -> None:
        pack_bytes = b"BASALTMF\x02" * 64
        good_sha = hashlib.sha256(pack_bytes).hexdigest()
        packs_dir = self.tmp_path / "sec_packs"

        # 1. Backslash traversal rejected even when --out-name is provided
        rc_bs, sum_bs = bi.fetch_pack(
            pack_file=r"foo\..\bar.basalt",
            packs_dir=packs_dir,
            expected_sha256=good_sha,
            out_name="safe.basalt",
        )
        self.assertEqual(rc_bs, bi.EXIT_VALIDATION)
        self.assertIn("invalid pack subpath", sum_bs["error"])

        # 2. Disallowed URL schemes (file:// and non-loopback http://)
        for bad_url in (
            (self.tmp_path / "local.basalt").as_uri(),
            "http://example.com/pack.basalt",
            "ftp://example.com/pack.basalt",
        ):
            rc_u, sum_u = bi.fetch_pack(
                pack_file="pack.basalt",
                packs_dir=packs_dir,
                pack_url=bad_url,
                expected_sha256=good_sha,
            )
            self.assertEqual(rc_u, bi.EXIT_VALIDATION, msg=bad_url)
            self.assertIn("unsupported pack URL scheme/host", sum_u["error"])

        # 3. Redirect to non-loopback http:// rejected and oversized download capped
        srv, base_url = _start_test_hf_server({
            "/lEWFkRAD/Barbatos-Packs/resolve/main/big.basalt": (200, pack_bytes),
        })
        try:
            rc_big, sum_big = bi.fetch_pack(
                pack_file="big.basalt",
                packs_dir=packs_dir,
                hf_base_url=base_url,
                expected_sha256=good_sha,
                max_bytes=16,
            )
            self.assertEqual(rc_big, bi.EXIT_VALIDATION)
            self.assertIn("max_bytes", sum_big["error"])
            self.assertFalse((packs_dir / "big.basalt").exists())
            self.assertEqual(list(packs_dir.glob("*.part")), [])
        finally:
            srv.shutdown()
            srv.server_close()

        class RedirectHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", "http://example.com/evil.basalt")
                self.end_headers()

        redir_srv = _ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
        threading.Thread(target=redir_srv.serve_forever, daemon=True).start()
        try:
            rc_r, sum_r = bi.fetch_pack(
                pack_file="redir.basalt",
                packs_dir=packs_dir,
                pack_url=f"http://127.0.0.1:{redir_srv.server_address[1]}/redir.basalt",
                expected_sha256=good_sha,
            )
            self.assertEqual(rc_r, bi.EXIT_VALIDATION)
            self.assertIn("unsupported pack URL scheme/host", sum_r["error"])
        finally:
            redir_srv.shutdown()
            redir_srv.server_close()


if __name__ == "__main__":
    unittest.main()
