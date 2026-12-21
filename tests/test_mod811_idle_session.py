import hashlib, json, pathlib, subprocess, sys
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
import barbatos_install as bi

def _cp(returncode=0, stdout=""):
    class R: pass
    r=R(); r.returncode=returncode; r.stdout=stdout; r.stderr=""; return r

def _args(tmp, **kw):
    d={"config_dir":str(tmp/"cfg"), "out_receipt":str(tmp/"receipt.json"),
       "scratch_bind":"127.0.0.1:8123","max_trials":12,"min_gain_pct":1.0,
       "dry_run":True,"live":False,"timeout":600,"barbatos_bin":None,
       "model_path":None,"extra_arg":[]}
    d.update(kw); return type("A",(),d)()

def _seed_active(tmp):
    cfg=tmp/"cfg"; cfg.mkdir(parents=True, exist_ok=True)
    (cfg/"active-profile.json").write_text(json.dumps({"scorecard":{"composite_score":100.0}}))
    return cfg

def test_parser_defaults():
    a=bi.build_parser().parse_args(["idle-session","--out-receipt","/tmp/x.json"])
    assert a.func is bi.cmd_idle_session and a.max_trials==12 and a.min_gain_pct==1.0
    assert a.scratch_bind=="127.0.0.1:8123" and a.timeout==600

def test_not_idle(monkeypatch, tmp_path):
    cfg=_seed_active(tmp_path); before=(cfg/"active-profile.json").read_bytes()
    calls=[]
    def fake(cmd, **kw):
        calls.append(cmd)
        return _cp(10, json.dumps({"idle_ready":False,"reasons":["gpu_busy"]}))
    monkeypatch.setattr(bi.subprocess, "run", fake)
    assert bi.cmd_idle_session(_args(tmp_path))==10
    assert len(calls)==1 and "idle-check" in calls[0]
    rec=json.loads((tmp_path/"receipt.json").read_text())
    assert rec["status"]=="skipped" and rec["idle_ready"] is False and rec["promoted"] is False
    assert rec["dry_run"] is True  # --dry-run must be reported even on idle-skip
    assert rec["live_server_touched"] is False and rec["trials_run"]==0
    assert (cfg/"active-profile.json").read_bytes()==before
    assert rec["active_profile_before_sha256"]==rec["active_profile_after_sha256"]

def test_scratch_bind_must_be_loopback(tmp_path):
    _seed_active(tmp_path)
    with pytest.raises(AssertionError):
        bi.cmd_idle_session(_args(tmp_path, scratch_bind="0.0.0.0:8123"))

def test_caps_clamped(monkeypatch, tmp_path):
    cfg=_seed_active(tmp_path); before=(cfg/"active-profile.json").read_bytes()
    def fake(cmd, **kw):
        return _cp(10, json.dumps({"idle_ready":False,"reasons":["gpu_busy"]}))
    monkeypatch.setattr(bi.subprocess, "run", fake)
    assert bi.cmd_idle_session(_args(tmp_path, max_trials=100000, timeout=86400))==10
    rec=json.loads((tmp_path/"receipt.json").read_text())
    assert rec["max_trials"]==12 and (cfg/"active-profile.json").read_bytes()==before

def _run_idle_win(monkeypatch, tmp_path, tune_receipt, expect_promote):
    cfg=_seed_active(tmp_path); before=(cfg/"active-profile.json").read_bytes()
    calls=[]
    def fake(cmd, **kw):
        calls.append(list(cmd))
        if "idle-check" in cmd: return _cp(0, json.dumps({"idle_ready":True,"reasons":[]}))
        if "barbatos_tune.py" in cmd[1]:
            # write candidate + receipt from --out-profile / --out-receipt
            for i,a in enumerate(cmd):
                if a=="--out-profile": pathlib.Path(cmd[i+1]).write_text(json.dumps({"scorecard":{"composite_score":110.0}}))
                if a=="--out-receipt": pathlib.Path(cmd[i+1]).write_text(json.dumps(tune_receipt))
            return _cp(0)
        if "promote" in cmd:
            if expect_promote: (cfg/"active-profile.json").write_text(json.dumps({"scorecard":{"composite_score":110.0}}))
            return _cp(0)
        raise AssertionError(cmd)
    monkeypatch.setattr(bi.subprocess, "run", fake)
    rc=bi.cmd_idle_session(_args(tmp_path))
    return rc, calls, cfg, before

def test_idle_parity_fail_no_promote(monkeypatch, tmp_path):
    rc,calls,cfg,before=_run_idle_win(monkeypatch, tmp_path,
        {"parity_canary_passed":False,"winning_scorecard":{"composite_score":110.0},"trials_run":3}, False)
    assert rc==0 and not any("promote" in c for c in calls)
    assert (cfg/"active-profile.json").read_bytes()==before
    rec=json.loads((tmp_path/"receipt.json").read_text())
    assert rec["promoted"] is False and rec["trials_run"]==3 and rec["live_server_touched"] is False

def test_idle_no_gain_no_promote(monkeypatch, tmp_path):
    rc,calls,cfg,before=_run_idle_win(monkeypatch, tmp_path,
        {"parity_canary_passed":True,"winning_scorecard":{"composite_score":100.5},"trials_run":2}, False)
    assert rc==0 and not any("promote" in c for c in calls)
    assert (cfg/"active-profile.json").read_bytes()==before

def test_idle_win_promotes_once(monkeypatch, tmp_path):
    rc,calls,cfg,before=_run_idle_win(monkeypatch, tmp_path,
        {"parity_canary_passed":True,"winning_scorecard":{"composite_score":110.0},"trials_run":4}, True)
    assert rc==0
    prom=[c for c in calls if "promote" in c]; assert len(prom)==1
    assert "--min-gain-pct" in prom[0] and "1.0" in prom[0]
    assert (cfg/"active-profile.json").read_bytes()!=before
    tune=[c for c in calls if "barbatos_tune.py" in c[1]][0]
    assert "127.0.0.1:8123" in tune and "--dry-run" in tune and "8012" not in str(tune) and "8019" not in str(tune)
    rec=json.loads((tmp_path/"receipt.json").read_text())
    assert rec["promoted"] is True and rec["active_profile_before_sha256"]!=rec["active_profile_after_sha256"]
