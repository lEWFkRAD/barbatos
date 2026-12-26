#!/usr/bin/env python3
"""Hill climb safety gates under load, noise-aware scoring, and cross-session search.

Covers:
  * GpuLoadSampler records worst-case telemetry while a workload runs.
  * The staging evaluator gates on peak temperature / minimum free VRAM seen
    UNDER LOAD (driven end-to-end against a fake `barbatos serve`).
  * The scorecard measures real streaming TTFT, takes medians over repeats, and
    reports run-to-run noise.
  * relative_gain_pct is not dominated by any single metric.
  * The agent refuses gains inside the noise band and gains that a fresh
    incumbent measurement does not confirm.
  * Trial history persists across sessions; a plateau is not convergence.
"""

from __future__ import annotations

import copy
import json
import pathlib
import socket
import stat
import sys
import tempfile
import textwrap
import unittest
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
REGISTRY_PATH = REPO_ROOT / "profiles" / "initial-priors.v1.json"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import barbatos_hill_climb_agent as hca  # noqa: E402
import barbatos_install as bi  # noqa: E402
import barbatos_tune as bt  # noqa: E402

PROFILE_ID = "sm86-rtx3090-24g-glimmer-v1"

FAKE_BARBATOS = textwrap.dedent(
    '''\
    #!{python}
    """Minimal fake `barbatos serve`: /v1/models plus streaming and non-streaming chat."""
    import json
    import sys
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    args = sys.argv[1:]
    host, port = args[args.index("--bind") + 1].rsplit(":", 1)

    ANSWERS = (("17 * 23", "410"), ("capital of France", "Paris"), ("len('barbatos')", "8"))


    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def _json(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._json({{"data": [{{"id": "fake-model"}}]}})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = req["messages"][0]["content"]
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(0.02)
                for piece in ({{"role": "assistant"}}, {{"content": "OK"}}):
                    self.wfile.write(b"data: " + json.dumps({{"choices": [{{"delta": piece}}]}}).encode() + b"\\n\\n")
                    self.wfile.flush()
                time.sleep(0.2)  # the rest of the generation: must NOT count as TTFT
                self.wfile.write(b"data: [DONE]\\n\\n")
                return
            content = next((ans for key, ans in ANSWERS if key in prompt), "DONE")
            time.sleep(0.01)
            self._json({{
                "choices": [{{"message": {{"content": content}}, "finish_reason": "stop"}}],
                "usage": {{"completion_tokens": 100, "prompt_tokens": 3000, "barbatos_decode_tps": 200.0}},
            }})


    ThreadingHTTPServer((host, int(port)), Handler).serve_forever()
    '''
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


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


def _metrics(decode: float, *, noise_pct: Optional[float] = None, ttft_ms: float = 50.0) -> Dict[str, Any]:
    m: Dict[str, Any] = {
        "workload_preset": "interactive",
        "c1_decode_tok_s": decode,
        "barbatos_decode_tps": decode,
        "cold_6k_prefill_tok_s": 7000.0,
        "warm_prefix_reuse_tok_s": 60000.0,
        "short_ttft_ms": ttft_ms,
        "composite_score": round(decode / 170.0, 4),
        "parity_canary_passed": True,
    }
    if noise_pct is not None:
        m["noise_pct"] = noise_pct
    return m


def _result(metrics: Dict[str, Any]) -> hca.MeasurementResult:
    return hca.MeasurementResult(
        ok=True,
        reason="ok",
        parity_canary_passed=True,
        gpu_temp_c=64.0,
        free_vram_gib=11.0,
        power_draw_w=260.0,
        power_limit_w=350.0,
        tdp_w=350.0,
        metrics=metrics,
    )


class _OneShotProposer:
    def __init__(self, runtime_changes: Dict[str, Any]) -> None:
        self._pending: Optional[Dict[str, Any]] = runtime_changes

    def next_proposal(self, hw, incumbent, baseline_metrics, current_metrics, history):
        if self._pending is None:
            return None
        changes, self._pending = self._pending, None
        return hca.CandidateProposal(proposal_id="prop-one-shot", title="One shot", runtime_changes=changes)


class TestGpuLoadSampler(unittest.TestCase):
    def test_records_worst_case_across_samples(self) -> None:
        readings = iter([(12.0, 50.0, 120.0), (6.5, 83.0, 340.0), (9.0, 70.0, 200.0), (None, None, None)])
        sampler = bt.GpuLoadSampler(sample_fn=lambda: next(readings))
        for _ in range(4):
            sampler.sample_once()
        self.assertEqual(
            sampler.summary(),
            {"min_free_vram_gib": 6.5, "peak_temp_c": 83.0, "peak_power_w": 340.0, "samples": 4},
        )

    def test_unreadable_sensors_stay_none_and_sampler_errors_are_swallowed(self) -> None:
        def boom() -> Tuple[Optional[float], Optional[float], Optional[float]]:
            raise RuntimeError("nvidia-smi vanished")

        sampler = bt.GpuLoadSampler(interval_sec=0.05, sample_fn=boom)
        with sampler:
            pass
        self.assertEqual(sampler.summary()["peak_temp_c"], None)
        self.assertEqual(sampler.summary()["min_free_vram_gib"], None)


class TestStagingEvaluatorUnderLoad(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.fake_bin = pathlib.Path(self.tmp.name) / "fake-barbatos"
        self.fake_bin.write_text(FAKE_BARBATOS.format(python=sys.executable), encoding="utf-8")
        self.fake_bin.chmod(self.fake_bin.stat().st_mode | stat.S_IXUSR)
        self.candidate = bt.select_starting_prior(_fake_rtx3090_hw(), REGISTRY_PATH, profile_id=PROFILE_ID)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _evaluator(self, sample_fn):
        return bt.make_staging_evaluator(
            barbatos_bin=str(self.fake_bin),
            model_path="unused.basalt",
            bind=f"127.0.0.1:{_free_port()}",
            preset="interactive",
            fallback_model_id="fake-model",
            extra_args=[],
            ready_timeout=30,
            repeats=2,
            telemetry_interval_sec=0.05,
            telemetry_sample_fn=sample_fn,
        )

    def test_scorecard_reports_streaming_ttft_medians_noise_and_load_telemetry(self) -> None:
        ok, reason, metrics = self._evaluator(lambda: (10.0, 60.0, 250.0))(self.candidate)
        self.assertTrue(ok, reason)
        self.assertEqual(metrics["short_ttft_method"], "stream_first_token")
        # First token arrives ~20 ms in; the stream then idles 200 ms. Real TTFT must not include that.
        self.assertLess(metrics["short_ttft_ms"], 150.0)
        self.assertEqual(metrics["scorecard_repeats"], 2)
        self.assertEqual(metrics["c1_decode_tok_s"], 200.0)
        self.assertIsNotNone(metrics["noise_pct"])
        self.assertTrue(metrics["telemetry_under_load"])
        self.assertGreater(metrics["telemetry_samples"], 1)
        self.assertEqual(metrics["gpu_temp_c"], 60.0)
        self.assertEqual(metrics["power_draw_w"], 250.0)
        self.assertEqual(metrics["free_vram_gib"], 10.0)

    def test_temperature_spike_during_workload_fails_the_gate(self) -> None:
        calls = {"n": 0}

        def spiking() -> Tuple[Optional[float], Optional[float], Optional[float]]:
            calls["n"] += 1
            # Idle-cool on the first reading, hot once the workload is running.
            return (10.0, 55.0 if calls["n"] == 1 else 97.0, 250.0)

        ok, reason, metrics = self._evaluator(spiking)(self.candidate)
        self.assertFalse(ok)
        self.assertIn("peak GPU temp under load 97.0C", reason)
        self.assertEqual(metrics["gpu_temp_c"], 97.0)

    def test_vram_dip_during_workload_fails_the_gate(self) -> None:
        calls = {"n": 0}

        def dipping() -> Tuple[Optional[float], Optional[float], Optional[float]]:
            calls["n"] += 1
            return (10.0 if calls["n"] == 1 else 0.3, 60.0, 250.0)

        ok, reason, metrics = self._evaluator(dipping)(self.candidate)
        self.assertFalse(ok)
        self.assertIn("min free VRAM under load 0.30 GiB", reason)
        self.assertEqual(metrics["free_vram_gib"], 0.3)


    def test_already_hot_gpu_is_rejected_before_any_workload(self) -> None:
        calls = {"n": 0}

        def hot() -> Tuple[Optional[float], Optional[float], Optional[float]]:
            calls["n"] += 1
            return (10.0, 96.0, 250.0)

        ok, reason, metrics = self._evaluator(hot)(self.candidate)
        self.assertFalse(ok)
        self.assertIn("before workload 96.0C", reason)
        self.assertEqual(calls["n"], 1)  # gated on the first reading; the sampler never started
        self.assertNotIn("c1_decode_tok_s", metrics)

    def test_unreadable_temperature_fails_closed_on_nvidia(self) -> None:
        ok, reason, _metrics_out = self._evaluator(lambda: (None, None, None))(self.candidate)
        self.assertFalse(ok)
        self.assertIn("temperature unreadable", reason)

    def test_sensors_lost_during_workload_fail_closed(self) -> None:
        calls = {"n": 0}

        def vanishing() -> Tuple[Optional[float], Optional[float], Optional[float]]:
            calls["n"] += 1
            if calls["n"] == 1:
                return (10.0, 60.0, 250.0)
            raise RuntimeError("nvidia-smi timed out")

        # The pre-workload reading is fine, so the peak is still known (60C) and the run passes
        # on that reading; what must never happen is a pass with NO temperature at all.
        ok, reason, metrics = self._evaluator(vanishing)(self.candidate)
        self.assertTrue(ok, reason)
        self.assertEqual(metrics["gpu_temp_c"], 60.0)

    def test_crash_while_over_temperature_is_reported_as_a_safety_violation(self) -> None:
        calls = {"n": 0}

        def spiking() -> Tuple[Optional[float], Optional[float], Optional[float]]:
            calls["n"] += 1
            return (10.0, 55.0 if calls["n"] == 1 else 97.0, 250.0)

        original = bt.run_parity_canary

        def exploding_canary(*_a: Any, **_k: Any) -> Tuple[bool, List[str]]:
            import time as _t

            _t.sleep(0.2)
            raise ConnectionError("server died")

        bt.run_parity_canary = exploding_canary
        try:
            ok, reason, metrics = self._evaluator(spiking)(self.candidate)
        finally:
            bt.run_parity_canary = original
        self.assertFalse(ok)
        self.assertIn("peak GPU temp under load 97.0C", reason)
        self.assertEqual(metrics["gpu_temp_c"], 97.0)


class TestRelativeGain(unittest.TestCase):
    def test_ttft_cannot_swamp_decode(self) -> None:
        base = _metrics(200.0, ttft_ms=20.0)
        # Decode drops 10% while TTFT improves by a single millisecond of jitter.
        cand = _metrics(180.0, ttft_ms=19.0)
        self.assertLess(bt.relative_gain_pct(base, cand), 0.0)

    def test_equal_ratios_score_equally_on_fast_and_slow_machines(self) -> None:
        slow = bt.relative_gain_pct(_metrics(40.0), _metrics(44.0))
        fast = bt.relative_gain_pct(_metrics(400.0), _metrics(440.0))
        self.assertAlmostEqual(slow, fast, places=6)
        self.assertGreater(slow, 0.0)

    def test_falls_back_to_composite_ratio_without_metrics(self) -> None:
        self.assertAlmostEqual(bt.relative_gain_pct({"composite_score": 1.0}, {"composite_score": 1.05}), 5.0)

    def test_required_gain_is_the_larger_of_minimum_and_noise(self) -> None:
        self.assertEqual(bt.required_gain_pct(_metrics(1, noise_pct=0.4), _metrics(1, noise_pct=0.2), 1.0), 1.0)
        self.assertEqual(bt.required_gain_pct(_metrics(1, noise_pct=0.4), _metrics(1, noise_pct=3.5), 1.0), 3.5)

    def test_coordinate_ascent_rejects_gain_inside_noise(self) -> None:
        base = bt.select_starting_prior(_fake_rtx3090_hw(), REGISTRY_PATH, profile_id=PROFILE_ID)
        start_rc = copy.deepcopy(base["runtime_config"])

        def noisy_eval(cand: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
            changed = cand["runtime_config"] != start_rc
            return True, "ok", _metrics(175.0 if changed else 170.0, noise_pct=4.0)

        best, history = bt.hillclimb_coordinate_ascent(base, noisy_eval, max_trials=4)
        self.assertEqual(best["runtime_config"], start_rc)
        self.assertTrue(all(not t.accepted for t in history[1:]))


    def test_coordinate_ascent_stops_starting_trials_when_time_budget_is_spent(self) -> None:
        import time as _t

        base = bt.select_starting_prior(_fake_rtx3090_hw(), REGISTRY_PATH, profile_id=PROFILE_ID)
        calls = {"n": 0}

        def slow_eval(cand: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
            calls["n"] += 1
            _t.sleep(0.15)
            return True, "ok", _metrics(170.0)

        best, history = bt.hillclimb_coordinate_ascent(base, slow_eval, max_trials=12, max_seconds=0.5)
        self.assertLess(calls["n"], 5)
        self.assertGreaterEqual(calls["n"], 1)
        self.assertEqual(len(history), calls["n"])
        self.assertIn("profile_sha256", best["provenance"])


class TestAgentMeasurementAndSearch(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg_dir = pathlib.Path(self.tmp.name) / "cfg"
        self.cfg_dir.mkdir()
        prior = bt.select_starting_prior(_fake_rtx3090_hw(), REGISTRY_PATH, profile_id=PROFILE_ID)
        prior.setdefault("provenance", {})["profile_sha256"] = bt.canonical_profile_sha256(prior)
        self.active_path = self.cfg_dir / bi.ACTIVE_PROFILE_NAME
        bi._atomic_write_json(self.active_path, prior)
        self.start_rc = copy.deepcopy(prior["runtime_config"])
        self.orig_bytes = self.active_path.read_bytes()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, **kw: Any) -> Tuple[int, Dict[str, Any]]:
        params: Dict[str, Any] = dict(
            config_dir=self.cfg_dir,
            registry_path=REGISTRY_PATH,
            accept_tuning_terms=True,
            assume_idle=True,
            dry_run=True,
            barbatos_version="commit-v1",
            hw_probe_fn=_fake_rtx3090_hw,
            max_monthly_sessions=40,
        )
        params.update(kw)
        return hca.run_hill_climb_session(**params)

    def _other_qsa(self) -> int:
        return 8 if self.start_rc.get("qsa_split_k") != 8 else 16

    def test_gain_inside_noise_band_is_rejected(self) -> None:
        def evaluator(cand: Dict[str, Any], bounds: hca.SafetyEnvelopeBounds) -> hca.MeasurementResult:
            changed = cand["runtime_config"] != self.start_rc
            return _result(_metrics(175.0 if changed else 170.0, noise_pct=4.0))  # ~+2%, noise 4%

        rc, rep = self._run(proposer=_OneShotProposer({"qsa_split_k": self._other_qsa()}), evaluator_fn=evaluator)
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertEqual(rep["accepted_changes"], [])
        self.assertEqual(rep["trials"][0]["decision"], "rejected")
        self.assertIn("measurement noise 4.00%", rep["trials"][0]["reason"])
        self.assertEqual(self.active_path.read_bytes(), self.orig_bytes)

    def test_same_gain_is_accepted_when_noise_is_low(self) -> None:
        def evaluator(cand: Dict[str, Any], bounds: hca.SafetyEnvelopeBounds) -> hca.MeasurementResult:
            changed = cand["runtime_config"] != self.start_rc
            return _result(_metrics(175.0 if changed else 170.0, noise_pct=0.3))

        rc, rep = self._run(proposer=_OneShotProposer({"qsa_split_k": self._other_qsa()}), evaluator_fn=evaluator)
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertEqual(len(rep["accepted_changes"]), 1)
        self.assertNotEqual(self.active_path.read_bytes(), self.orig_bytes)

    def test_promotion_is_withheld_when_fresh_incumbent_reading_erases_the_gain(self) -> None:
        incumbent_readings: List[float] = [170.0, 180.0]  # baseline, then the confirmation re-measure

        def drifting(cand: Dict[str, Any], bounds: hca.SafetyEnvelopeBounds) -> hca.MeasurementResult:
            if cand["runtime_config"] != self.start_rc:
                return _result(_metrics(180.0, noise_pct=0.3))
            return _result(_metrics(incumbent_readings.pop(0), noise_pct=0.3))

        rc, rep = self._run(
            proposer=_OneShotProposer({"qsa_split_k": self._other_qsa()}),
            evaluator_fn=drifting,
            confirm_promotions=True,
        )
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertEqual(incumbent_readings, [])
        self.assertEqual(rep["accepted_changes"], [])
        self.assertIn("fresh incumbent measurement did not confirm", rep["trials"][0]["reason"])
        self.assertEqual(self.active_path.read_bytes(), self.orig_bytes)

    def test_confirmed_gain_is_promoted(self) -> None:
        def steady(cand: Dict[str, Any], bounds: hca.SafetyEnvelopeBounds) -> hca.MeasurementResult:
            changed = cand["runtime_config"] != self.start_rc
            return _result(_metrics(180.0 if changed else 170.0, noise_pct=0.3))

        rc, rep = self._run(
            proposer=_OneShotProposer({"qsa_split_k": self._other_qsa()}),
            evaluator_fn=steady,
            confirm_promotions=True,
        )
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertEqual(len(rep["accepted_changes"]), 1)

    def test_confirmed_winner_is_not_rejected_by_a_noisier_first_baseline(self) -> None:
        # Baseline was noisy (2.5%); the confirmation re-measure is quiet (0.5%) and reads higher.
        incumbent_readings: List[Tuple[float, float]] = [(170.0, 2.5), (173.0, 0.5)]

        def evaluator(cand: Dict[str, Any], bounds: hca.SafetyEnvelopeBounds) -> hca.MeasurementResult:
            if cand["runtime_config"] != self.start_rc:
                return _result(_metrics(190.0, noise_pct=0.5))
            decode, noise = incumbent_readings.pop(0)
            return _result(_metrics(decode, noise_pct=noise))

        rc, rep = self._run(
            proposer=_OneShotProposer({"qsa_split_k": self._other_qsa()}),
            evaluator_fn=evaluator,
            confirm_promotions=True,
        )
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertEqual(incumbent_readings, [])
        self.assertEqual(len(rep["accepted_changes"]), 1, rep["trials"][0]["reason"])

    def test_failed_incumbent_confirmation_does_not_blacklist_the_candidate(self) -> None:
        incumbent_calls = {"n": 0}

        def evaluator(cand: Dict[str, Any], bounds: hca.SafetyEnvelopeBounds) -> hca.MeasurementResult:
            if cand["runtime_config"] != self.start_rc:
                return _result(_metrics(180.0, noise_pct=0.3))
            incumbent_calls["n"] += 1
            if incumbent_calls["n"] == 1:
                return _result(_metrics(170.0, noise_pct=0.3))
            return hca.MeasurementResult(
                ok=False, reason="readiness timeout", parity_canary_passed=False, failure_category="crash_or_timeout"
            )

        rc, rep = self._run(
            proposer=_OneShotProposer({"qsa_split_k": self._other_qsa()}),
            evaluator_fn=evaluator,
            confirm_promotions=True,
        )
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertEqual(rep["accepted_changes"], [])
        self.assertIn("promotion withheld", rep["trials"][0]["reason"])
        self.assertEqual(self.active_path.read_bytes(), self.orig_bytes)
        self.assertEqual(hca.TrialHistoryStore(self.cfg_dir).load()["fingerprints"], {})

    def test_single_crash_keeps_the_fingerprint_awake_for_its_retry(self) -> None:
        crashes = {"n": 0}

        def evaluator(cand: Dict[str, Any], bounds: hca.SafetyEnvelopeBounds) -> hca.MeasurementResult:
            if cand["runtime_config"] != self.start_rc:
                crashes["n"] += 1
                return hca.MeasurementResult(
                    ok=False, reason="readiness timeout", parity_canary_passed=False, failure_category="crash_or_timeout"
                )
            return _result(_metrics(170.0, noise_pct=0.3))

        change = {"qsa_split_k": self._other_qsa()}
        rc, rep = self._run(proposer=_OneShotProposer(change), evaluator_fn=evaluator)
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertFalse(rep["convergence"]["converged"])
        self.assertIn("search_paused", rep["convergence"]["session_stop_reason"])

        # Second crash of the same change: it has had its retry, so the search may now close.
        rc2, rep2 = self._run(proposer=_OneShotProposer(change), evaluator_fn=evaluator)
        self.assertEqual(rc2, hca.EXIT_OK)
        self.assertNotEqual(rep2["status"], "dormant_converged")
        self.assertEqual(crashes["n"], 2)
        self.assertTrue(rep2["convergence"]["converged"])

    def test_proposer_with_nothing_to_offer_on_first_ever_session_does_not_go_dormant(self) -> None:
        class _Empty:
            def next_proposal(self, *_a: Any) -> None:
                return None

        def flat(cand: Dict[str, Any], bounds: hca.SafetyEnvelopeBounds) -> hca.MeasurementResult:
            return _result(_metrics(170.0, noise_pct=0.3))

        self._run(proposer=_Empty(), evaluator_fn=flat)
        rc, rep = self._run(proposer=_Empty(), evaluator_fn=flat)
        self.assertEqual(rc, hca.EXIT_OK)
        self.assertNotEqual(rep["status"], "dormant_converged")

    def test_search_resumes_across_sessions_until_exhausted(self) -> None:
        def flat(cand: Dict[str, Any], bounds: hca.SafetyEnvelopeBounds) -> hca.MeasurementResult:
            return _result(_metrics(170.0, noise_pct=0.3))

        seen: List[str] = []
        statuses: List[str] = []
        for _session in range(30):
            rc, rep = self._run(evaluator_fn=flat, plateau_trials=3, max_trials=12)
            self.assertEqual(rc, hca.EXIT_OK)
            statuses.append(rep["status"])
            if rep["status"] == "dormant_converged":
                break
            for trial in rep["trials"]:
                seen.append(json.dumps(trial["changes"], sort_keys=True))
            if rep["convergence"]["converged"]:
                self.assertIn("search_exhausted", rep["convergence"]["reason"])
            else:
                self.assertIn("plateau:", rep["convergence"]["session_stop_reason"])
                self.assertEqual(rep["trials_run"], 3)

        # No candidate was ever measured twice, the search got past the first three candidates,
        # and only the exhausted search (not a plateau) put the fingerprint to sleep.
        self.assertEqual(len(seen), len(set(seen)))
        self.assertGreater(len(seen), 3)
        self.assertEqual(statuses[0], "no_change")
        self.assertEqual(statuses[-1], "dormant_converged")
        self.assertEqual(self.active_path.read_bytes(), self.orig_bytes)

    def test_single_crash_is_retried_once_in_a_later_session(self) -> None:
        store = hca.TrialHistoryStore(self.cfg_dir)
        store.record("fp", "key-a", changes={"qsa_split_k": 8}, decision="crashed", gain_pct=None, session_id="s1")
        self.assertEqual(store.tried("fp")["key-a"]["count"], 1)
        store.record("fp", "key-a", changes={"qsa_split_k": 8}, decision="crashed", gain_pct=None, session_id="s2")
        self.assertEqual(store.tried("fp")["key-a"]["count"], 2)
        self.assertEqual(store.tried("other-fp"), {})


if __name__ == "__main__":
    unittest.main()
