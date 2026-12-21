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
import collections
import hashlib
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
DEFAULT_REGISTRY = REPO_ROOT / "profiles" / "initial-priors.v1.json"
ACTIVE_PROFILE_NAME = "active-profile.json"
DEFAULT_MAX_PACK_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB safety cap

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_SKIP_SERVE = 2


class FreshInstallError(RuntimeError):
    """A named E2E step failed; the report names the step that broke."""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _validate_pack_url(url: str, *, allow_file: bool = False) -> bool:
    """Validate pack URL scheme/host; return True if URL is a local file:// URI."""
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https":
        if not host:
            raise FreshInstallError(f"pack URL missing host: {url}")
        return False
    if scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
        return False
    if scheme == "file" and allow_file and host in ("", "localhost") and parsed.path:
        return True
    raise FreshInstallError(
        f"unsupported pack URL scheme/host '{url}': require https://, loopback http://, or local file://"
    )


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        _validate_pack_url(newurl, allow_file=False)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_pack(url: str, dest: pathlib.Path, expected_sha256: str,
               timeout: float = 120.0,
               max_bytes: int = DEFAULT_MAX_PACK_BYTES) -> str:
    """Stream ``url`` to ``dest`` via ``*.part``, verifying SHA-256.

    Fail-closed: on hash mismatch, disallowed scheme/redirect, size cap breach,
    or any error the ``.part`` file is removed and ``dest`` is never created/replaced.
    """
    is_file = _validate_pack_url(url, allow_file=True)
    if not expected_sha256 or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise FreshInstallError("pack-sha256 must be a 64-hex SHA-256 digest")
    if max_bytes <= 0:
        raise FreshInstallError("--max-pack-bytes must be positive")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    total_bytes = 0
    try:
        opener = urllib.request.build_opener(_SafeRedirectHandler)
        with opener.open(url, timeout=timeout) as resp, \
                open(part, "wb") as out:
            _validate_pack_url(resp.geturl(), allow_file=is_file)
            content_len = resp.headers.get("Content-Length")
            if content_len and content_len.isdigit() and int(content_len) > max_bytes:
                raise FreshInstallError(
                    f"pack Content-Length {content_len} exceeds --max-pack-bytes={max_bytes}")
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise FreshInstallError(
                        f"pack download exceeded --max-pack-bytes={max_bytes} "
                        f"(read {total_bytes} bytes)")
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


def _drain_pipe(pipe, tail: collections.deque[str]) -> threading.Thread:
    def _reader() -> None:
        try:
            for line in pipe:
                tail.append(line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    return t


def _wait_health(base_url: str, proc: subprocess.Popen,
                 timeout: float,
                 log_tail: collections.deque[str] | None = None) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = "\n".join(log_tail) if log_tail else ""
            suffix = f"\n--- barbatos output ---\n{tail}" if tail else ""
            raise FreshInstallError(
                f"barbatos exited early rc={proc.returncode} before /health{suffix}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            body = _http_json("GET", f"{base_url}/health", timeout=min(5.0, max(0.2, remaining)))
            if isinstance(body, dict):
                return
        except Exception:
            time.sleep(min(0.25, max(0.05, deadline - time.monotonic())))
    tail = "\n".join(log_tail) if log_tail else ""
    suffix = f"\n--- barbatos output ---\n{tail}" if tail else ""
    raise FreshInstallError(f"barbatos did not answer /health in {timeout}s{suffix}")


def run(args: argparse.Namespace) -> tuple[int, dict]:
    report: dict = {"steps": [], "config_dir": str(args.config_dir)}

    def step(name: str, detail: str = "") -> None:
        report["steps"].append({"step": name, "ok": True, "detail": detail})
        print(f"[fresh-install] {name}: {detail}", flush=True)

    if not args.pack_url and not args.skip_serve:
        raise FreshInstallError(
            "--pack-url is required unless --skip-serve is set (refusing to launch with --model None)")

    config_dir = pathlib.Path(args.config_dir)
    if config_dir.exists() and not config_dir.is_dir():
        raise FreshInstallError(f"config dir path is not a directory: {config_dir}")
    if config_dir.exists() and any(config_dir.iterdir()):
        raise FreshInstallError(
            f"config dir {config_dir} is not fresh (prior config present); "
            "use a new empty directory")
    config_dir.mkdir(parents=True, exist_ok=True)
    step("fresh-config", f"empty config dir {config_dir}")

    # 1+2. Probe + match prior + atomic profile (real installer code path).
    try:
        boot = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "barbatos_install.py"), "bootstrap",
             "--config-dir", str(config_dir),
             "--registry", str(args.registry)],
            capture_output=True, text=True,
            timeout=getattr(args, "bootstrap_timeout", 120.0))
    except subprocess.TimeoutExpired as exc:
        raise FreshInstallError(f"bootstrap timed out after {exc.timeout}s") from exc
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
        if args.pack_dest:
            pack_dest = pathlib.Path(args.pack_dest)
        else:
            raw_path = urllib.parse.unquote(urllib.parse.urlparse(args.pack_url).path)
            leaf = raw_path.rstrip("/").rsplit("/", 1)[-1] if raw_path else ""
            if leaf in ("", ".", "..") or "/" in leaf or "\\" in leaf:
                raise FreshInstallError(
                    f"invalid pack filename derived from URL {args.pack_url!r}: {leaf!r}")
            packs_dir = config_dir / "packs"
            pack_dest = packs_dir / leaf
            if not pack_dest.resolve().is_relative_to(packs_dir.resolve()):
                raise FreshInstallError(
                    f"derived pack destination escapes packs_dir: {pack_dest}")
        if not args.pack_sha256:
            raise FreshInstallError("--pack-sha256 is required with --pack-url")
        actual = fetch_pack(
            args.pack_url,
            pack_dest,
            args.pack_sha256,
            max_bytes=getattr(args, "max_pack_bytes", DEFAULT_MAX_PACK_BYTES),
        )
        step("pack-download-verify", f"{pack_dest} sha256={actual[:16]}...")

    if args.skip_serve:
        report["chat"] = "skipped (--skip-serve)"
        return EXIT_SKIP_SERVE, report

    bind = args.bind or f"127.0.0.1:{_free_port()}"
    cmd = [args.barbatos_bin, "serve", "--model", str(pack_dest),
           "--profile", str(active_profile), "--bind", bind]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    log_tail: collections.deque[str] = collections.deque(maxlen=200)
    drain_thread = _drain_pipe(proc.stdout, log_tail) if proc.stdout is not None else None
    try:
        base_url = f"http://{bind}"
        _wait_health(base_url, proc, args.serve_timeout, log_tail=log_tail)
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
        if drain_thread is not None:
            drain_thread.join(timeout=2.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config-dir", default=None,
                   help="Fresh (empty) config dir; defaults to a new temp dir")
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--pack-url", default=None,
                    help="file:// or http(s):// URL of the model pack")
    ap.add_argument("--pack-sha256", default=None)
    ap.add_argument("--pack-dest", default=None)
    ap.add_argument("--max-pack-bytes", type=int, default=DEFAULT_MAX_PACK_BYTES,
                    help=f"Maximum pack download bytes (default: {DEFAULT_MAX_PACK_BYTES})")
    ap.add_argument("--bootstrap-timeout", type=float, default=120.0,
                    help="Timeout seconds for barbatos_install.py bootstrap")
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
    except (FreshInstallError, OSError, ValueError) as exc:
        print(f"[fresh-install] FAIL: {exc}", file=sys.stderr)
        return EXIT_FAIL
    print(json.dumps(report, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
