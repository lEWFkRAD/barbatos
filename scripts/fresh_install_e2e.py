#!/usr/bin/env python3
"""MOD-809 fresh-install E2E: no prior config -> working chat.

Chain proven end-to-end (no manual profile editing):

  1. assert the config dir is empty (fresh profile, no prior config)
  2. probe hardware + match a prior via ``tools/barbatos_install.py bootstrap``
     (atomic ``active-profile.json`` write, canonical SHA-256 re-verified)
  3. download the model pack and verify its SHA-256 fail-closed
     (stream to ``*.part``; on mismatch the ``.part`` is deleted and the
     run stops *before* any server is launched)
  4. launch ``barbatos serve --model <pack> --profile <active> --bind ...``
  5. poll ``/health``, then POST ``/v1/chat/completions`` and require a
     non-empty assistant reply.

Stdlib-only, Python 3.10+. Exit codes: 0 = chat OK, 1 = failure,
2 = serve step skipped (no binary / ``--skip-serve``; profile+pack only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
DEFAULT_REGISTRY = REPO_ROOT / "profiles" / "initial-priors.v1.json"
ACTIVE_PROFILE_NAME = "active-profile.json"

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_SKIP_SERVE = 2


class FreshInstallError(RuntimeError):
    """A named E2E step failed; the report names the step that broke."""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def fetch_pack(url: str, dest: pathlib.Path, expected_sha256: str,
               timeout: float = 120.0) -> str:
    """Stream ``url`` to ``dest`` via ``*.part``, verifying SHA-256.

    Fail-closed: on hash mismatch (or any error) the ``.part`` file is
    removed and ``dest`` is never created/replaced.
    """
    if not expected_sha256 or len(expected_sha256) != 64:
        raise FreshInstallError("pack-sha256 must be a 64-hex SHA-256 digest")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, \
                open(part, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)
    except Exception:
        part.unlink(missing_ok=True)
        raise
    actual = digest.hexdigest()
    if actual.lower() != expected_sha256.lower():
        part.unlink(missing_ok=True)
        raise FreshInstallError(
            f"pack SHA-256 mismatch: expected {expected_sha256} got {actual}; "
            "refusing to install (fail-closed)")
    os.replace(part, dest)
    return actual


def _http_json(method: str, url: str, payload: dict | None = None,
               timeout: float = 30.0) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _wait_health(base_url: str, proc: subprocess.Popen,
                 timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise FreshInstallError(
                f"barbatos exited early rc={proc.returncode} before /health")
        try:
            body = _http_json("GET", f"{base_url}/health", timeout=5)
            if isinstance(body, dict):
                return
        except Exception:
            time.sleep(0.25)
    raise FreshInstallError(f"barbatos did not answer /health in {timeout}s")


def run(args: argparse.Namespace) -> tuple[int, dict]:
    report: dict = {"steps": [], "config_dir": str(args.config_dir)}

    def step(name: str, detail: str = "") -> None:
        report["steps"].append({"step": name, "ok": True, "detail": detail})
        print(f"[fresh-install] {name}: {detail}", flush=True)

    config_dir = pathlib.Path(args.config_dir)
    if config_dir.exists() and any(config_dir.iterdir()):
        raise FreshInstallError(
            f"config dir {config_dir} is not fresh (prior config present); "
            "use a new empty directory")
    config_dir.mkdir(parents=True, exist_ok=True)
    step("fresh-config", f"empty config dir {config_dir}")

    # 1+2. Probe + match prior + atomic profile (real installer code path).
    boot = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "barbatos_install.py"), "bootstrap",
         "--config-dir", str(config_dir),
         "--registry", str(args.registry)],
        capture_output=True, text=True)
    if boot.returncode != 0:
        raise FreshInstallError(
            f"bootstrap failed rc={boot.returncode}: {boot.stderr.strip()}")
    active_profile = config_dir / ACTIVE_PROFILE_NAME
    if not active_profile.exists():
        raise FreshInstallError("bootstrap succeeded but no active-profile.json written")
    profile = json.loads(active_profile.read_text(encoding="utf-8"))
    step("probe-match-profile",
         f"profile_id={profile.get('profile_id')} sha="
         f"{str(profile.get('provenance', {}).get('profile_sha256', ''))[:16]}...")

    # 3. Download + verify pack (fail-closed, before any serve).
    if not args.pack_url:
        step("pack", "no --pack-url given; skipping download (profile-only run)")
        pack_dest = None
    else:
        pack_dest = pathlib.Path(args.pack_dest) if args.pack_dest else \
            config_dir / "packs" / pathlib.Path(args.pack_url).name
        if not args.pack_sha256:
            raise FreshInstallError("--pack-sha256 is required with --pack-url")
        actual = fetch_pack(args.pack_url, pack_dest, args.pack_sha256)
        step("pack-download-verify", f"{pack_dest} sha256={actual[:16]}...")

    if args.skip_serve:
        report["chat"] = "skipped (--skip-serve)"
        return EXIT_SKIP_SERVE, report

    bind = args.bind or f"127.0.0.1:{_free_port()}"
    cmd = [args.barbatos_bin, "serve", "--model", str(pack_dest),
           "--profile", str(active_profile), "--bind", bind]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    try:
        base_url = f"http://{bind}"
        _wait_health(base_url, proc, args.serve_timeout)
        step("serve-health", base_url)
        reply = _http_json("POST", f"{base_url}/v1/chat/completions", {
            "model": args.model_name,
            "messages": [{"role": "user", "content": args.chat_prompt}],
            "max_tokens": args.max_tokens,
            "stream": False,
        }, timeout=args.serve_timeout)
        choices = reply.get("choices") or []
        content = ""
        if choices:
            content = str(choices[0].get("message", {}).get("content", "")).strip()
        if not content:
            raise FreshInstallError(f"chat returned no assistant content: {reply!r}")
        step("chat", f"assistant replied ({len(content)} chars): {content[:80]!r}")
        report["chat_reply"] = content
        return EXIT_OK, report
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config-dir", default=None,
                   help="Fresh (empty) config dir; defaults to a new temp dir")
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--pack-url", default=None,
                    help="file:// or http(s):// URL of the model pack")
    ap.add_argument("--pack-sha256", default=None)
    ap.add_argument("--pack-dest", default=None)
    ap.add_argument("--barbatos-bin", default=os.environ.get("BARBATOS_BIN", "barbatos"))
    ap.add_argument("--bind", default=None, help="default: free 127.0.0.1 port")
    ap.add_argument("--model-name", default="barbatos")
    ap.add_argument("--chat-prompt", default="Reply with the word: hello")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--serve-timeout", type=float, default=60.0)
    ap.add_argument("--skip-serve", action="store_true",
                   help="Prove probe->match->pack->atomic profile only (exit 2)")
    args = ap.parse_args(argv)
    if not args.config_dir:
        tmp = tempfile.TemporaryDirectory(prefix="mod809-fresh-")
        args.config_dir = str(pathlib.Path(tmp.name) / "config")
        # Keep the temp dir alive for the whole run via atexit cleanup.
        import atexit
        atexit.register(tmp.cleanup)
    try:
        code, report = run(args)
    except FreshInstallError as exc:
        print(f"[fresh-install] FAIL: {exc}", file=sys.stderr)
        return EXIT_FAIL
    print(json.dumps(report, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
