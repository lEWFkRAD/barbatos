#!/usr/bin/env python3
"""Barbatos Twin-Reactor Owner-Only Loopback Coordinator (127.0.0.1:8014).

Zero extra VRAM, zero impact to production (:8011 Inkling 2 Mini + :8015 Looped Qwen4-35B-A3B).
Exposes two mathematical dual-motor models strictly on loopback for Jeff's Modesty & Hermes:

  - `dual-motor`: Single-voice EVOI Optimal Stopping coordinator.
      Motor A (Inkling 2 Mini) drives by default with live per-token logprobs.
      Confident turns cost ZERO Motor B tokens (zero brute-force double decoding).
      When EVOI uncertainty crosses theta_hi (0.42), Motor B (Looped Qwen4-35B-A3B)
      performs a bounded depth-1 consult/verify pass; agreement commits directly,
      disagreement synthesizes one clean unified voice. Tool calls pass straight through.

  - `dual-barycenter`: True EVOI-gated Precision-Weighted UTF-8 Byte-Trie KL-Barycenter
      across mismatched tokenizers (Inkling 201K <-> Qwen4 248K).
      On uncertain prefixes (`u_t >= theta_hi`), queries Motor B conditioned on the exact
      UTF-8 prefix, builds the shared UTF-8 Byte-Trie, computes precision weights
      w_m = (1 / (H_m + eps))^gamma, and fuses p*(b) propto p_A(b)^w_A * p_B(b)^w_B.
      Records version-pinned paired rows to dual_motor_journal.jsonl.
"""

from __future__ import annotations

import argparse
import hmac
import http.client
import http.server
import json
import math
import os
import re
import socketserver
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


INKLING_ADDR = ("127.0.0.1", 8011)
QWEN4_ADDR = ("127.0.0.1", 8015)
QWEN4_TIR_ADDR = ("127.0.0.1", 8013)

_KEY_PATH = os.environ.get("BASALT_API_KEY_FILE") or (
    os.path.expanduser("~/model-tests/basalt-inkling-20261121/.api_key")
    if os.path.exists(os.path.expanduser("~/model-tests/basalt-inkling-20261121/.api_key"))
    else os.path.expanduser("~/basalt/.api_key")
)
BASALT_KEY = open(_KEY_PATH).read().strip() if os.path.exists(_KEY_PATH) else ""
JOURNAL_PATH = os.environ.get(
    "BARBATOS_DUAL_JOURNAL",
    os.path.expanduser("~/barbatos/dual_motor_journal.jsonl"),
)
_JOURNAL_LOCK = threading.Lock()
_GPU_SEM = threading.Semaphore(2)
MAX_REQUEST_BYTES = 32 * 1024 * 1024  # 32 MiB hard request body cap
ALLOW_UNAUTH_PROXY = os.environ.get("BARBATOS_ALLOW_UNAUTH_PROXY") == "1"
ENABLE_HEURISTIC_PREROUTER = os.environ.get("BARBATOS_ENABLE_HEURISTIC_PREROUTER") == "1"
_ALLOWED_BASALT_HEADERS = frozenset({
    "x-basalt-session",
    "x-basalt-request-id",
    "x-basalt-priority",
    "x-basalt-overlay",
    "x-basalt-trace-id",
})

# Calibrated EVOI constants matching barbatos-core/src/coupling/evoi.rs & byte_barycenter.rs
THETA_HI = 0.42
THETA_LO = 0.26
BARY_GAMMA = 1.0
BARY_EPS = 0.05
BARY_MIN_WEIGHT = 0.20
BARY_MAX_WEIGHT = 0.80

_MCQ_OPTION_RE = re.compile(r"(?:^|\n)\s*(?:\(?[A-D]\)|[A-D]\.)\s+\S")
_SCIENCE_TERMS_RE = re.compile(
    r"\b("
    r"hamiltonian|eigenvalue|eigenstate|quantum|photon|orbital|stereochem\w*|enantiomer\w*|diastereomer\w*|"
    r"molar|enthalpy|entropy|spectroscop\w*|isotope\w*|redshift|luminosity|parsec|supernova|"
    r"transcription|translation|enzyme|plasmid|chromosom\w*|allele\w*|nucleotide\w*|amino\s+acid|"
    r"catalyst|ligand|nmr|relativistic|lorentz|fermion\w*|boson\w*|quark\w*|superconduct\w*|"
    r"bandgap|polymer\w*|isomer\w*|reagent\w*|compound\w*|molecule\w*|wavelength|cross-section|"
    r"electrophil\w*|nucleophil\w*|oxidation|reduction|alkene|alkyne|aromatic|benzene|carbonyl|"
    r"mitochondri\w*|ribosom\w*|kinetic\w*|thermodynamic\w*|schrodinger|dirac|maxwell|boltzmann|"
    r"planck|electron|proton|neutron|spin-orbit|magnetic\s+field|electric\s+field|diffraction"
    r")\b",
    re.IGNORECASE,
)

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}")
_FINAL_ANS_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|=|:)\s*([^\n.]+)",
    re.IGNORECASE,
)
_BACKTRACK_RE = re.compile(
    r"\b(wait|actually|hold on|recheck|let me check|oops|mistake|wrong|hmm|not sure|alternatively)\b",
    re.IGNORECASE,
)


@dataclass
class EvoiMetrics:
    token_count: int = 0
    mean_entropy: float = 0.0
    mean_h_norm: float = 0.0
    mean_u: float = 0.0
    p90_u: float = 0.0
    max_u: float = 0.0
    burst4_u: float = 0.0
    answer_u: float = 0.0
    high_u_count: int = 0
    high_u_fraction: float = 0.0
    first_high_u_idx: int = -1
    per_token_u: list[float] = field(default_factory=list)


def compute_evoi_from_logprobs(lp_items: list[dict[str, Any]] | None) -> EvoiMetrics:
    """Compute exact Shannon entropy, normalized entropy, top-2 margin, and EVOI uncertainty u_t per token."""
    m = EvoiMetrics()
    if not lp_items:
        return m
    entropies: list[float] = []
    h_norms: list[float] = []
    us: list[float] = []
    for idx, item in enumerate(lp_items):
        tops = item.get("top_logprobs") or []
        if not tops:
            lp = float(item.get("logprob", 0.0))
            p1 = math.exp(max(min(lp, 0.0), -30.0))
            ent = -p1 * math.log(max(p1, 1e-12)) - (1.0 - p1) * math.log(max(1.0 - p1, 1e-12)) if p1 < 0.999999 else 0.0
            margin = max(0.0, 2.0 * p1 - 1.0)
            k = 2
        else:
            probs = [math.exp(max(min(float(t.get("logprob", -30.0)), 0.0), -30.0)) for t in tops]
            probs.sort(reverse=True)
            s = sum(probs)
            if s > 1.0:
                probs = [p / s for p in probs]
                r = 0.0
            else:
                r = max(0.0, 1.0 - s)
            k = max(len(probs), 2)
            ent = -sum(p * math.log(max(p, 1e-12)) for p in probs if p > 1e-12)
            if r > 1e-12:
                # Exact lower bound on missing tail entropy: every excluded token has p_j <= probs[-1],
                # and the aggregate tail mass is r, so H_tail >= -r * log(min(r, p_min_topk)).
                tail_cap = min(r, probs[-1]) if probs else r
                ent += -r * math.log(max(tail_cap, 1e-12))
            margin = (probs[0] - probs[1]) if len(probs) >= 2 else probs[0]
            denom_k = k + (1 if r > 1e-12 else 0)
        h_norm = min(1.0, ent / math.log(max(denom_k if tops else k, 2)))
        u = 0.50 * h_norm + 0.50 * (1.0 - max(0.0, min(1.0, margin)))
        entropies.append(ent)
        h_norms.append(h_norm)
        us.append(u)
        if u >= THETA_HI:
            m.high_u_count += 1
            if m.first_high_u_idx < 0:
                m.first_high_u_idx = idx

    n = len(us)
    m.token_count = n
    m.mean_entropy = sum(entropies) / n
    m.mean_h_norm = sum(h_norms) / n
    m.mean_u = sum(us) / n
    us_sorted = sorted(us)
    m.p90_u = us_sorted[min(n - 1, int(0.90 * n))]
    m.max_u = us_sorted[-1]
    m.burst4_u = max(
        (sum(us[i : i + 4]) / min(4, n - i) for i in range(max(1, n - 3))),
        default=0.0,
    )
    m.answer_u = max(us[-10:]) if n > 0 else 0.0
    m.high_u_fraction = m.high_u_count / n
    m.per_token_u = us
    return m


def _item_bytes(t: dict[str, Any]) -> bytes:
    b = t.get("bytes")
    if isinstance(b, list) and b:
        return bytes(int(x) & 0xFF for x in b)
    tok = str(t.get("token") or "")
    return tok.encode("utf-8", "ignore")


def _top_logprobs_to_dist(tops: list[dict[str, Any]]) -> tuple[list[tuple[bytes, float]], float]:
    """Convert OpenAI top_logprobs list into ([(utf8_bytes, prob)], shannon_entropy)."""
    raw: list[tuple[bytes, float]] = []
    for t in tops:
        b = _item_bytes(t)
        if not b:
            continue
        p = math.exp(max(min(float(t.get("logprob", -30.0)), 0.0), -30.0))
        raw.append((b, p))
    if not raw:
        return [], 0.0
    total = sum(p for _, p in raw)
    if total > 1.0:
        raw_probs = [p / total for _, p in raw]
        r = 0.0
    else:
        raw_probs = [p for _, p in raw]
        r = max(0.0, 1.0 - total)
    ent = -sum(p * math.log(max(p, 1e-12)) for p in raw_probs if p > 1e-12)
    if r > 1e-12:
        p_min = min(raw_probs) if raw_probs else r
        ent += -r * math.log(max(min(r, p_min), 1e-12))
    if total > 0:
        raw = [(b, p / total) for b, p in raw]
    return raw, ent


def fuse_utf8_byte_trie_barycenter(
    dist_a: list[tuple[bytes, float]],
    ent_a: float,
    dist_b: list[tuple[bytes, float]],
    ent_b: float,
    gamma: float = BARY_GAMMA,
    eps: float = BARY_EPS,
) -> tuple[str, float, float, float]:
    """Exact Precision-Weighted UTF-8 Byte-Trie KL-Barycenter (matches barbatos-core byte_barycenter.rs).

    Builds a shared byte-level trie over both motors' candidate byte strings, aggregates
    prefix mass at every byte node, computes precision weights w_m = (1 / (H_m + eps))^gamma,
    and walks the geometric-mean barycenter p*(b) propto p_A(b)^w_A * p_B(b)^w_B down to a
    valid UTF-8 character boundary.
    Returns: (committed_utf8_str, w_a_norm, w_b_norm, bary_confidence).
    """
    prec_a = (1.0 / (max(ent_a, 0.0) + eps)) ** gamma
    prec_b = (1.0 / (max(ent_b, 0.0) + eps)) ** gamma
    w_sum = prec_a + prec_b
    wa = max(BARY_MIN_WEIGHT, min(BARY_MAX_WEIGHT, prec_a / w_sum))
    wb = 1.0 - wa

    if not dist_a and not dist_b:
        return "", wa, wb, 0.0
    if not dist_b:
        return dist_a[0][0].decode("utf-8", "replace"), 1.0, 0.0, dist_a[0][1]
    if not dist_a:
        return dist_b[0][0].decode("utf-8", "replace"), 0.0, 1.0, dist_b[0][1]

    # Node format: {"a": float, "b": float, "stop_a": float, "stop_b": float, "ch": dict[int, node]}
    def new_node():
        return {"a": 0.0, "b": 0.0, "stop_a": 0.0, "stop_b": 0.0, "ch": {}}

    root = new_node()
    for seq, prob in dist_a:
        cur = root
        cur["a"] += prob
        for byte_val in seq:
            nxt = cur["ch"].get(byte_val)
            if nxt is None:
                nxt = new_node()
                cur["ch"][byte_val] = nxt
            cur = nxt
            cur["a"] += prob
        cur["stop_a"] += prob

    for seq, prob in dist_b:
        cur = root
        cur["b"] += prob
        for byte_val in seq:
            nxt = cur["ch"].get(byte_val)
            if nxt is None:
                nxt = new_node()
                cur["ch"][byte_val] = nxt
            cur = nxt
            cur["b"] += prob
        cur["stop_b"] += prob

    out = bytearray()
    cur = root
    conf = 1.0
    smooth = 1e-6
    for _depth in range(24):
        ch = cur["ch"]
        if not ch:
            break
        parent_a = max(cur["a"], smooth)
        parent_b = max(cur["b"], smooth)

        # Conditional byte KL-barycenter: q*(b | prefix) propto (mass_a / parent_a)^wa * (mass_b / parent_b)^wb
        best_byte = -1
        best_score = -1.0
        total_score = 0.0
        can_stop = False
        if out:
            try:
                out.decode("utf-8")
                can_stop = True
            except UnicodeDecodeError:
                can_stop = False

        scores: list[tuple[int, float, dict[str, Any]]] = []
        for bval, child in ch.items():
            qa = max(child["a"] / parent_a, smooth)
            qb = max(child["b"] / parent_b, smooth)
            sc = (qa ** wa) * (qb ** wb)
            scores.append((bval, sc, child))
            total_score += sc
        best_child_node: dict[str, Any] | None = None
        for bval, sc, child in scores:
            if sc > best_score:
                best_score = sc
                best_byte = bval
                best_child_node = child
        if best_byte < 0 or best_child_node is None:
            break

        if can_stop:
            stop_a_raw = cur["stop_a"] / parent_a
            stop_b_raw = cur["stop_b"] / parent_b
            sa = max(stop_a_raw, smooth)
            sb = max(stop_b_raw, smooth)
            stop_sc = (sa ** wa) * (sb ** wb)
            # Stop cleanly if joint termination dominates OR one motor predominantly terminated
            # and continuing would force it onto the Laplace floor (cross-tokenizer chunk boundary).
            one_sided_boundary = (
                (stop_a_raw >= 0.50 and best_child_node["a"] <= 0.0)
                or (stop_b_raw >= 0.50 and best_child_node["b"] <= 0.0)
            )
            if stop_sc >= best_score * 0.85 or one_sided_boundary:
                break

        out.append(best_byte)
        if total_score > 0:
            conf *= best_score / total_score
        cur = best_child_node

    text = out.decode("utf-8", "ignore")
    if not text:
        fallback = dist_a[0][0] if wa >= wb else dist_b[0][0]
        text = fallback.decode("utf-8", "replace")
    return text, wa, wb, conf


def _extract_boxed_answers(text: str) -> list[str]:
    """Extract all \\boxed{...} spans with arbitrary nested brace depth."""
    results: list[str] = []
    marker = "\\boxed{"
    i = 0
    n = len(text)
    while True:
        pos = text.find(marker, i)
        if pos < 0:
            break
        start = pos + len(marker)
        depth = 1
        j = start
        while j < n and depth > 0:
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            j += 1
        if depth == 0:
            results.append(text[start : j - 1])
            i = j
        else:
            break
    return results


def extract_normalized_answer(text: str) -> str:
    if not text or not text.strip():
        return ""
    boxes = _extract_boxed_answers(text)
    if boxes:
        ans = boxes[-1]
    else:
        m = _FINAL_ANS_RE.search(text)
        if m:
            ans = m.group(1)
        else:
            non_empty = [ln for ln in text.splitlines() if ln.strip()]
            if not non_empty:
                return ""
            ans = non_empty[-1]
    ans = ans.strip().strip("$").strip(".")
    ans = re.sub(r"\\text\{([^}]*)\}", r"\1", ans)
    ans = re.sub(r"\s+", "", ans).lower()
    return ans


def _post_json(addr: tuple[str, int], path: str, payload: dict[str, Any], headers: dict[str, str] | None = None, timeout: float = 480.0) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "Content-Length": str(len(body))}
    if headers:
        hdrs.update(headers)
    conn = http.client.HTTPConnection(addr[0], addr[1], timeout=timeout)
    try:
        conn.request("POST", path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status >= 300:
            raise RuntimeError(f"upstream {addr[0]}:{addr[1]} HTTP {resp.status}: {raw.decode('utf-8', 'replace')[:300]}")
        return json.loads(raw.decode("utf-8"))
    finally:
        conn.close()


def _append_journal(row: dict[str, Any]) -> None:
    try:
        os.makedirs(os.path.dirname(JOURNAL_PATH), exist_ok=True)
        with _JOURNAL_LOCK:
            with open(JOURNAL_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _copy_safe_params(req: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in (
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "max_tokens",
        "max_completion_tokens",
        "reasoning_effort",
        "reasoning_budget_tokens",
        "response_format",
    ):
        if k in req and req[k] is not None:
            out[k] = req[k]
    return out


def _forward_basalt_headers(in_headers: dict[str, str]) -> dict[str, str]:
    hd = {"Authorization": "Bearer " + BASALT_KEY} if BASALT_KEY else {}
    for k, v in in_headers.items():
        kl = k.lower()
        if kl in _ALLOWED_BASALT_HEADERS and "\r" not in v and "\n" not in v:
            hd[kl] = v
    return hd


def _inspect_turn_context(messages: list[dict[str, Any]], has_tools: bool) -> tuple[str, bool, bool, str]:
    """Return `(last_user_text, has_recent_tool_results, is_short_casual, preroute_reason)`."""
    last_user_idx = -1
    last_user_text = ""
    for idx_m, m in enumerate(messages):
        if m.get("role") == "user":
            last_user_idx = idx_m
            c = m.get("content")
            last_user_text = c if isinstance(c, str) else json.dumps(c)
    has_recent_tool_results = (
        any(m.get("role") == "tool" for m in messages[last_user_idx + 1 :])
        if last_user_idx >= 0
        else False
    )
    is_short_casual = len(last_user_text.strip()) < 24 and not any(ch.isdigit() for ch in last_user_text)

    # Optional Token-0 Domain Pre-Router (disabled by default; opt-in via BARBATOS_ENABLE_HEURISTIC_PREROUTER=1).
    preroute_reason = ""
    if ENABLE_HEURISTIC_PREROUTER and not has_tools and not has_recent_tool_results and not is_short_casual:
        mcq_hits = len(_MCQ_OPTION_RE.findall(last_user_text))
        sci_hits = len({m.group(0).lower() for m in _SCIENCE_TERMS_RE.finditer(last_user_text)})
        if mcq_hits >= 3 and sci_hits >= 2:
            preroute_reason = "preroute_phd_science_mcq"
    return last_user_text, has_recent_tool_results, is_short_casual, preroute_reason


def _extract_caller_system(messages: list[dict[str, Any]]) -> str:
    parts = []
    for m in messages:
        if m.get("role") == "system":
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                parts.append(c.strip())
    return "\n\n".join(parts)


def _attach_passthrough_fields(dst: dict[str, Any], req: dict[str, Any]) -> None:
    for k in ("response_format", "stop", "seed"):
        if k in req and req[k] is not None:
            dst[k] = req[k]


def _stream_upstream_sse(
    handler: http.server.BaseHTTPRequestHandler,
    addr: tuple[str, int],
    payload: dict[str, Any],
    headers: dict[str, str],
    canonical_model: str,
    cid: str,
    created: int,
    route_label: str,
) -> bool:
    """SSE passthrough for fast-path turns that releases `_GPU_SEM` BEFORE writing bytes to the client."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "Content-Length": str(len(body))}
    hdrs.update(headers)
    frames: list[bytes] = []
    saw_done = False

    # Hold _GPU_SEM strictly during localhost upstream GPU generation, never while flushing to a slow client.
    with _GPU_SEM:
        conn = http.client.HTTPConnection(addr[0], addr[1], timeout=180.0)
        try:
            conn.request("POST", "/v1/chat/completions", body=body, headers=hdrs)
            resp = conn.getresponse()
            if resp.status >= 300:
                return False
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    saw_done = True
                    frames.append(b"data: [DONE]\n\n")
                    break
                try:
                    obj = json.loads(data)
                    obj["id"] = cid
                    obj["created"] = created
                    obj["model"] = canonical_model
                    if obj.get("usage") is not None:
                        obj["usage"]["dual_motor"] = {
                            "mode": canonical_model,
                            "action": f"live_stream_{route_label}",
                            "streamed_token1": False,
                        }
                    frames.append(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
                except Exception:
                    frames.append((line + "\n\n").encode("utf-8"))
        finally:
            conn.close()

    if not saw_done:
        frames.append(b"data: [DONE]\n\n")

    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "close")
    handler.end_headers()
    for frame in frames:
        handler.wfile.write(frame)
        handler.wfile.flush()
    return True


_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _recover_content_from_reasoning(content: str, reasoning: str) -> str:
    if content or not reasoning:
        return content
    m_box = _extract_boxed_answers(reasoning)
    if m_box:
        return f"\\boxed{{{m_box[-1]}}}"
    m_code = _CODE_BLOCK_RE.findall(reasoning)
    if m_code:
        return f"```python\n{m_code[-1].strip()}\n```"
    return ""


def _build_motor_b_messages(messages: list[dict[str, Any]], use_unified_sys: bool = True) -> list[dict[str, Any]]:
    """Build strictly template-compliant messages (single leading system message, full conversation history)."""
    if not use_unified_sys:
        return list(messages)
    caller_sys = _extract_caller_system(messages)
    ctx_msgs = [m for m in messages if m.get("role") in ("user", "assistant", "tool")]
    unified_sys = (
        "You are Barbatos, a unified AI assistant. Solve the user's latest request directly, accurately, "
        "and from first principles (verify arithmetic with `python_calc` if available). "
        "Match any requested output format (such as \\boxed{}, runnable ```python``` code, or JSON schema). "
        "NEVER mention drafts, other models, peer models, or internal verification steps."
    )
    if caller_sys:
        unified_sys = f"{caller_sys}\n\n{unified_sys}"
    return [{"role": "system", "content": unified_sys}, *ctx_msgs]


def run_dual_motor(req: dict[str, Any], in_headers: dict[str, str], canonical_model: str = "barbatos") -> dict[str, Any]:
    """Barbatos Unified Single-Voice EVOI-Gated Twin-Reactor Coordinator (zero brute-force double decoding)."""
    t0 = time.perf_counter()
    messages = req.get("messages") or []
    tools = req.get("tools")
    max_tok = int(req.get("max_tokens") or req.get("max_completion_tokens") or 1024)
    has_tools = bool(tools)

    last_user_text, has_recent_tool_results, is_short_casual, preroute_reason = _inspect_turn_context(
        messages, has_tools
    )

    # Token-0 Pre-Route fast-path (only active if BARBATOS_ENABLE_HEURISTIC_PREROUTER=1):
    if preroute_reason:
        b_budget = max(1, min(max_tok, 16384))
        payload_b0: dict[str, Any] = {
            "model": "qwen4-35b-a3b",
            "messages": list(messages),
            "stream": False,
            "max_tokens": b_budget,
        }
        if req.get("temperature") is not None:
            payload_b0["temperature"] = req["temperature"]
        if req.get("top_p") is not None:
            payload_b0["top_p"] = req["top_p"]
        _attach_passthrough_fields(payload_b0, req)
        try:
            with _GPU_SEM:
                resp_b0 = _post_json(
                    QWEN4_TIR_ADDR,
                    "/v1/chat/completions",
                    payload_b0,
                    headers={"X-Peer-Depth": "1"},
                    timeout=480.0,
                )
            ch_b0 = (resp_b0.get("choices") or [{}])[0]
            msg_b0 = ch_b0.get("message") or {}
            content_b0 = _recover_content_from_reasoning(
                (msg_b0.get("content") or "").strip(),
                (msg_b0.get("reasoning_content") or "").strip(),
            )
            reasoning_b0 = (msg_b0.get("reasoning_content") or "").strip()
            if content_b0:
                usage_b0 = resp_b0.get("usage") or {}
                tok_b0 = int(usage_b0.get("completion_tokens") or 0)
                prompt_b0 = int(usage_b0.get("prompt_tokens") or 0)
                dt = time.perf_counter() - t0
                ledger = {
                    "mode": canonical_model,
                    "action": preroute_reason,
                    "trigger_reason": preroute_reason,
                    "motor_a_tokens": 0,
                    "motor_b_tokens": tok_b0,
                    "consult_triggered": True,
                    "prerouted_motor_b": True,
                    "agreement": None,
                    "wall_s": round(dt, 3),
                }
                _append_journal({
                    "ts_ms": int(time.time() * 1000),
                    "mode": canonical_model,
                    "action": preroute_reason,
                    "prompt_preview": last_user_text[:160],
                    "ledger": ledger,
                })
                out_msg0: dict[str, Any] = {"role": "assistant", "content": content_b0}
                if reasoning_b0:
                    out_msg0["reasoning_content"] = reasoning_b0
                return {
                    "id": f"chatcmpl-barb-{uuid.uuid4().hex[:16]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": canonical_model,
                    "choices": [{
                        "index": 0,
                        "message": out_msg0,
                        "finish_reason": ch_b0.get("finish_reason") or "stop",
                    }],
                    "usage": {
                        "prompt_tokens": prompt_b0,
                        "completion_tokens": tok_b0,
                        "total_tokens": prompt_b0 + tok_b0,
                        "dual_motor": ledger,
                    },
                }
        except Exception:
            pass  # Fall through safely to Motor A driver

    # Step 1: Motor A (Inkling 2 Mini) drafts with live logprobs + full TIR/tools passthrough
    eff_a = req.get("reasoning_effort")
    if eff_a is None:
        eff_a = "none" if max_tok <= 128 else "low"
    eff_a_low = str(eff_a).strip().lower()
    payload_a: dict[str, Any] = {
        "model": "inkling2-mini",
        "messages": messages,
        "stream": False,
        "logprobs": True,
        "top_logprobs": 8,
        "max_tokens": max_tok,
        "reasoning_effort": eff_a,
    }
    payload_a.update(_copy_safe_params(req))
    if "reasoning_effort" not in req or req["reasoning_effort"] is None:
        payload_a["reasoning_effort"] = eff_a
    if has_tools:
        payload_a["tools"] = tools
        if req.get("tool_choice") is not None:
            payload_a["tool_choice"] = req["tool_choice"]

    motor_a_err: Exception | None = None
    resp_a: dict[str, Any] = {}
    try:
        with _GPU_SEM:
            resp_a = _post_json(INKLING_ADDR, "/v1/chat/completions", payload_a, _forward_basalt_headers(in_headers))
    except Exception as exc:
        motor_a_err = exc

    if motor_a_err is not None:
        # Seamless Motor A -> Motor B failover so transient/prompt-specific Motor A errors never return 502!
        b_failover_budget = max(1, min(max_tok, 16384))
        payload_bf: dict[str, Any] = {
            "model": "qwen4-35b-a3b",
            "messages": list(messages),
            "stream": False,
            "max_tokens": b_failover_budget,
        }
        if req.get("temperature") is not None:
            payload_bf["temperature"] = req["temperature"]
        if req.get("top_p") is not None:
            payload_bf["top_p"] = req["top_p"]
        _attach_passthrough_fields(payload_bf, req)
        with _GPU_SEM:
            resp_bf = _post_json(
                QWEN4_TIR_ADDR,
                "/v1/chat/completions",
                payload_bf,
                headers={"X-Peer-Depth": "1"},
                timeout=480.0,
            )
        ch_bf = (resp_bf.get("choices") or [{}])[0]
        msg_bf = ch_bf.get("message") or {}
        reasoning_bf = (msg_bf.get("reasoning_content") or "").strip()
        content_bf = _recover_content_from_reasoning((msg_bf.get("content") or "").strip(), reasoning_bf)
        usage_bf = resp_bf.get("usage") or {}
        tok_bf = int(usage_bf.get("completion_tokens") or 0)
        prompt_bf = int(usage_bf.get("prompt_tokens") or 0)
        dt = time.perf_counter() - t0
        ledger = {
            "mode": canonical_model,
            "action": "motor_a_error_failover_b",
            "trigger_reason": f"motor_a_error:{str(motor_a_err)[:48]}",
            "motor_a_tokens": 0,
            "motor_b_tokens": tok_bf,
            "consult_triggered": True,
            "agreement": None,
            "wall_s": round(dt, 3),
        }
        _append_journal({
            "ts_ms": int(time.time() * 1000),
            "mode": canonical_model,
            "action": "motor_a_error_failover_b",
            "prompt_preview": last_user_text[:160],
            "ledger": ledger,
        })
        out_msgf: dict[str, Any] = {"role": "assistant", "content": content_bf}
        if reasoning_bf:
            out_msgf["reasoning_content"] = reasoning_bf
        return {
            "id": f"chatcmpl-barb-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": canonical_model,
            "choices": [{
                "index": 0,
                "message": out_msgf,
                "finish_reason": ch_bf.get("finish_reason") or "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_bf,
                "completion_tokens": tok_bf,
                "total_tokens": prompt_bf + tok_bf,
                "dual_motor": ledger,
            },
        }

    ch_a = (resp_a.get("choices") or [{}])[0]
    msg_a = ch_a.get("message") or {}
    content_a = msg_a.get("content") or ""
    reasoning_a = msg_a.get("reasoning_content") or ""
    tool_calls_a = msg_a.get("tool_calls")
    usage_a = resp_a.get("usage") or {}
    tok_a = int(usage_a.get("completion_tokens") or 0)
    prompt_a = int(usage_a.get("prompt_tokens") or 0)
    finish_a = ch_a.get("finish_reason") or "stop"

    # Tool-call turns return immediately with zero Motor B overhead
    if tool_calls_a:
        dt = time.perf_counter() - t0
        resp_a["model"] = canonical_model
        resp_a.setdefault("usage", {})["dual_motor"] = {
            "mode": canonical_model,
            "action": "tool_passthrough",
            "motor_a_tokens": tok_a,
            "motor_b_tokens": 0,
            "consult_triggered": False,
            "wall_s": round(dt, 3),
        }
        return resp_a

    lp_a = (ch_a.get("logprobs") or {}).get("content") or []
    evoi = compute_evoi_from_logprobs(lp_a)
    bt_count = len(_BACKTRACK_RE.findall(reasoning_a)) if reasoning_a else 0
    rc_len = len(reasoning_a)

    # EVOI v3 Optimal Stopping Gate (Effort-Aware Token + Metacognitive Gate):
    evoi_trigger_reason = "none"
    if not content_a.strip():
        evoi_trigger_reason = "empty_content_after_think"
    elif finish_a == "length" and max_tok >= 512:
        evoi_trigger_reason = "motor_a_truncated"
    elif has_recent_tool_results:
        evoi_trigger_reason = "none"
    elif is_short_casual:
        evoi_trigger_reason = "none"
    elif evoi.p90_u >= THETA_HI or evoi.high_u_fraction >= 0.08:
        evoi_trigger_reason = "token_evoi_p90"
    elif evoi.burst4_u >= 0.35 or evoi.answer_u >= 0.32:
        evoi_trigger_reason = "critical_span_evoi"
    elif eff_a_low == "low":
        if bt_count >= 3 and rc_len >= 1800:
            evoi_trigger_reason = "metacog_backtrack_burst"
        elif rc_len >= 2400 and tok_a >= 850 and (bt_count >= 1 or evoi.max_u >= 0.004):
            evoi_trigger_reason = "metacog_deep_doubt"
    else:
        # Medium/high effort naturally generates 2.5K-6K thinking chars with healthy self-checks;
        # only escalate on severe backtracking coupled with real token uncertainty!
        if bt_count >= 8 and rc_len >= 6000 and (evoi.burst4_u >= 0.15 or evoi.max_u >= 0.20):
            evoi_trigger_reason = "metacog_high_effort_doubt"

    need_motor_b = evoi_trigger_reason != "none"

    motor_b_tokens = 0
    action = "grounded_tool_summary" if (has_recent_tool_results and not need_motor_b) else "motor_a_confident"
    final_content = content_a
    final_reasoning = reasoning_a
    final_finish = finish_a
    agreement = None

    if need_motor_b:
        # Bounded depth-1 Motor B independent verify/rescue pass (Looped Qwen4-35B-A3B via :8013 TIR, X-Peer-Depth=1)
        # Honor caller's exact max_tokens budget (capped at 16,384) and sampling parameters!
        is_empty_rescue = evoi_trigger_reason in ("empty_content_after_think", "motor_a_truncated")
        b_budget = max(1, min(max_tok, 16384))

        tight_cap_rescue = is_empty_rescue and b_budget < 6144
        if is_empty_rescue and not tight_cap_rescue:
            consult_msgs = list(messages)
        elif tight_cap_rescue:
            caller_sys = _extract_caller_system(messages)
            ctx_msgs = [m for m in messages if m.get("role") in ("user", "assistant", "tool")]
            rescue_sys = (
                "Solve the user's request directly and accurately. Keep internal reasoning concise and "
                "ALWAYS output the complete final answer (runnable ```python``` code block or \\boxed{}) "
                "well before the token limit."
            )
            if caller_sys:
                rescue_sys = f"{caller_sys}\n\n{rescue_sys}"
            consult_msgs = [{"role": "system", "content": rescue_sys}, *ctx_msgs]
        else:
            consult_msgs = _build_motor_b_messages(messages, use_unified_sys=True)

        payload_b: dict[str, Any] = {
            "model": "qwen4-35b-a3b",
            "messages": consult_msgs,
            "stream": False,
            "max_tokens": b_budget,
        }
        if req.get("temperature") is not None:
            payload_b["temperature"] = req["temperature"]
        if req.get("top_p") is not None:
            payload_b["top_p"] = req["top_p"]
        if req.get("presence_penalty") is not None:
            payload_b["presence_penalty"] = req["presence_penalty"]
        if not is_empty_rescue:
            payload_b["logprobs"] = True
            payload_b["top_logprobs"] = 8
        _attach_passthrough_fields(payload_b, req)
        try:
            with _GPU_SEM:
                resp_b = _post_json(
                    QWEN4_TIR_ADDR,
                    "/v1/chat/completions",
                    payload_b,
                    headers={"X-Peer-Depth": "1"},
                    timeout=480.0,
                )
            ch_b = (resp_b.get("choices") or [{}])[0]
            msg_b = ch_b.get("message") or {}
            reasoning_b = (msg_b.get("reasoning_content") or "").strip()
            content_b = _recover_content_from_reasoning((msg_b.get("content") or "").strip(), reasoning_b)
            usage_b = resp_b.get("usage") or {}
            motor_b_tokens = int(usage_b.get("completion_tokens") or 0)
            lp_b = (ch_b.get("logprobs") or {}).get("content") or []
            evoi_b = compute_evoi_from_logprobs(lp_b)

            ans_a = extract_normalized_answer(content_a)
            ans_b = extract_normalized_answer(content_b)
            agreement = bool(ans_a and ans_b and ans_a == ans_b)
            if not content_b:
                action = "motor_b_empty_keep_a"
            elif agreement:
                action = "evoi_consult_agreed"
                if evoi_b.token_count > 0 and evoi_b.mean_h_norm < evoi.mean_h_norm:
                    final_content = content_b
                    final_reasoning = reasoning_b
                    final_finish = ch_b.get("finish_reason") or "stop"
            else:
                # Calibrated normalized-entropy arbitration: prefer Motor B unless Motor B itself
                # is substantially more uncertain than Motor A!
                if (
                    evoi_b.token_count > 0
                    and evoi.token_count > 0
                    and evoi_b.mean_h_norm > evoi.mean_h_norm + 0.18
                    and content_a.strip()
                ):
                    action = "evoi_consult_keep_sharper_a"
                else:
                    action = "evoi_consult_refined_by_b"
                    final_content = content_b
                    final_reasoning = reasoning_b
                    final_finish = ch_b.get("finish_reason") or "stop"
        except Exception as exc:
            action = f"motor_b_fallback_a:{str(exc)[:60]}"

    dt = time.perf_counter() - t0
    ledger = {
        "mode": canonical_model,
        "action": action,
        "trigger_reason": evoi_trigger_reason,
        "motor_a_tokens": tok_a,
        "motor_b_tokens": motor_b_tokens,
        "motor_a_mean_u": round(evoi.mean_u, 4),
        "motor_a_p90_u": round(evoi.p90_u, 4),
        "motor_a_burst4_u": round(evoi.burst4_u, 4),
        "motor_a_answer_u": round(evoi.answer_u, 4),
        "motor_a_bt_count": bt_count,
        "motor_a_rc_len": rc_len,
        "motor_a_high_u_frac": round(evoi.high_u_fraction, 4),
        "consult_triggered": need_motor_b,
        "agreement": agreement,
        "wall_s": round(dt, 3),
    }
    _append_journal({
        "ts_ms": int(time.time() * 1000),
        "mode": canonical_model,
        "action": action,
        "prompt_preview": str(messages[-1].get("content", ""))[:160] if messages else "",
        "ledger": ledger,
    })

    out_msg: dict[str, Any] = {"role": "assistant", "content": final_content}
    if final_reasoning:
        out_msg["reasoning_content"] = final_reasoning
    return {
        "id": f"chatcmpl-barb-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": canonical_model,
        "choices": [{
            "index": 0,
            "message": out_msg,
            "finish_reason": final_finish,
        }],
        "usage": {
            "prompt_tokens": prompt_a,
            "completion_tokens": tok_a + motor_b_tokens,
            "total_tokens": prompt_a + tok_a + motor_b_tokens,
            "dual_motor": ledger,
        },
    }


def run_dual_barycenter(req: dict[str, Any], in_headers: dict[str, str]) -> dict[str, Any]:
    """True EVOI-Gated Precision-Weighted UTF-8 Byte-Trie KL-Barycenter over live :8011 + :8015."""
    t0 = time.perf_counter()
    messages = req.get("messages") or []
    max_tok = int(req.get("max_tokens") or req.get("max_completion_tokens") or 512)

    # Step 1: Motor A generates with top_logprobs=16 and reasoning_effort="none" so visible tokens
    # carry exact per-token UTF-8 byte logprobs for EVOI + Byte-Trie KL-Barycenter fusion.
    payload_a: dict[str, Any] = {
        "model": "inkling2-mini",
        "messages": messages,
        "stream": False,
        "logprobs": True,
        "top_logprobs": 16,
        "max_tokens": max_tok,
        "temperature": 0.0,
        "reasoning_effort": "none",
    }
    payload_a.update(_copy_safe_params(req))
    payload_a["reasoning_effort"] = "none"
    with _GPU_SEM:
        resp_a = _post_json(INKLING_ADDR, "/v1/chat/completions", payload_a, _forward_basalt_headers(in_headers))
    ch_a = (resp_a.get("choices") or [{}])[0]
    msg_a = ch_a.get("message") or {}
    content_a = msg_a.get("content") or ""
    reasoning_a = msg_a.get("reasoning_content") or ""
    usage_a = resp_a.get("usage") or {}
    tok_a = int(usage_a.get("completion_tokens") or 0)
    prompt_a = int(usage_a.get("prompt_tokens") or 0)
    lp_a = (ch_a.get("logprobs") or {}).get("content") or []
    evoi = compute_evoi_from_logprobs(lp_a)

    # Confident fast-path: ZERO Motor B compute!
    if evoi.first_high_u_idx < 0 and content_a.strip():
        dt = time.perf_counter() - t0
        ledger = {
            "mode": "dual-barycenter",
            "action": "motor_a_confident",
            "motor_a_tokens": tok_a,
            "motor_b_tokens": 0,
            "barycenter_steps": 0,
            "motor_a_p90_u": round(evoi.p90_u, 4),
            "wall_s": round(dt, 3),
        }
        return {
            "id": f"chatcmpl-bary-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "dual-barycenter",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content_a, **({"reasoning_content": reasoning_a} if reasoning_a else {})},
                "finish_reason": ch_a.get("finish_reason") or "stop",
            }],
            "usage": {
                "prompt_tokens": prompt_a,
                "completion_tokens": tok_a,
                "total_tokens": prompt_a + tok_a,
                "dual_motor": ledger,
            },
        }

    # Multi-span EVOI UTF-8 Byte-Trie KL-Barycenter (up to 3 distinct high-uncertainty divergence points)
    bary_steps = 0
    motor_b_tokens = 0
    wa = 1.0
    wb = 0.0
    bary_committed = ""
    final_content = content_a
    final_reasoning = reasoning_a
    final_finish = ch_a.get("finish_reason") or "stop"
    action = "barycenter_keep_a"
    idx = max(0, evoi.first_high_u_idx)
    prefix_text = ""

    # Identify up to 3 well-separated high-uncertainty token indices (cooldown >= 8 tokens)
    div_indices: list[int] = []
    last_div = -999
    for ti, u_val in enumerate(evoi.per_token_u):
        if u_val >= THETA_HI and (ti - last_div) >= 8:
            div_indices.append(ti)
            last_div = ti
            if len(div_indices) >= 3:
                break
    if not div_indices:
        div_indices = [idx]

    span_logs: list[dict[str, Any]] = []
    steered = False
    for div_idx in div_indices:
        if div_idx >= len(lp_a):
            break
        prefix_bytes = b"".join(_item_bytes(x) for x in lp_a[:div_idx])
        prefix_text = prefix_bytes.decode("utf-8", "ignore")
        dist_a, ent_a = _top_logprobs_to_dist(lp_a[div_idx].get("top_logprobs") or [])
        b_msgs = list(messages)
        if prefix_text:
            b_msgs.append({"role": "assistant", "content": prefix_text})
        # Lightweight 1-token probe on Motor B (continue_final_message=True avoids closing assistant turn!)
        # Only decode a full continuation if the UTF-8 Byte-Trie actually steers away from Motor A!
        probe_b: dict[str, Any] = {
            "model": "qwen4-35b-a3b",
            "messages": b_msgs,
            "stream": False,
            "temperature": 0.0,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if prefix_text:
            probe_b["continue_final_message"] = True
            probe_b["add_generation_prompt"] = False
        try:
            with _GPU_SEM:
                resp_b = _post_json(QWEN4_ADDR, "/v1/chat/completions", probe_b, timeout=60.0)
            ch_b = (resp_b.get("choices") or [{}])[0]
            usage_b = resp_b.get("usage") or {}
            motor_b_tokens += int(usage_b.get("completion_tokens") or 0)
            lp_b = (ch_b.get("logprobs") or {}).get("content") or []
            if lp_b:
                dist_b, ent_b = _top_logprobs_to_dist(lp_b[0].get("top_logprobs") or [])
                bary_committed, wa, wb, conf = fuse_utf8_byte_trie_barycenter(dist_a, ent_a, dist_b, ent_b)
                bary_steps += 1
                orig_tok = _item_bytes(lp_a[div_idx]).decode("utf-8", "ignore")
                span_logs.append({
                    "idx": div_idx,
                    "orig": orig_tok,
                    "bary": bary_committed,
                    "w_a": round(wa, 4),
                    "w_b": round(wb, 4),
                    "conf": round(conf, 4),
                })
                if bary_committed and bary_committed != orig_tok:
                    cont_prefix = prefix_text + bary_committed
                    rem_tok = max(1, max_tok - div_idx - 1)
                    if wb > wa:
                        cont_b: dict[str, Any] = {
                            "model": "qwen4-35b-a3b",
                            "messages": list(messages) + [{"role": "assistant", "content": cont_prefix}],
                            "stream": False,
                            "temperature": 0.0,
                            "max_tokens": rem_tok,
                            "continue_final_message": True,
                            "add_generation_prompt": False,
                            "chat_template_kwargs": {"enable_thinking": False},
                        }
                        with _GPU_SEM:
                            resp_cb = _post_json(QWEN4_ADDR, "/v1/chat/completions", cont_b, timeout=120.0)
                        ch_cb = (resp_cb.get("choices") or [{}])[0]
                        msg_cb = ch_cb.get("message") or {}
                        cont_txt = msg_cb.get("content") or ""
                        motor_b_tokens += int((resp_cb.get("usage") or {}).get("completion_tokens") or 0)
                        final_content = cont_prefix + cont_txt
                        final_reasoning = (msg_cb.get("reasoning_content") or "").strip()
                        final_finish = ch_cb.get("finish_reason") or "stop"
                        action = "barycenter_steered_b_cont"
                    else:
                        cont_msgs = list(messages) + [{"role": "assistant", "content": cont_prefix}]
                        cont_payload = {
                            "model": "inkling2-mini",
                            "messages": cont_msgs,
                            "stream": False,
                            "temperature": 0.0,
                            "max_tokens": rem_tok,
                            "reasoning_effort": "none",
                            "continue_final_message": True,
                            "add_generation_prompt": False,
                        }
                        with _GPU_SEM:
                            resp_cont = _post_json(INKLING_ADDR, "/v1/chat/completions", cont_payload, _forward_basalt_headers(in_headers))
                        ch_ca = (resp_cont.get("choices") or [{}])[0]
                        msg_ca = ch_ca.get("message") or {}
                        cont_txt = msg_ca.get("content") or ""
                        tok_a += int((resp_cont.get("usage") or {}).get("completion_tokens") or 0)
                        final_content = cont_prefix + cont_txt
                        final_reasoning = (msg_ca.get("reasoning_content") or "").strip()
                        final_finish = ch_ca.get("finish_reason") or "stop"
                        action = "barycenter_steered_a_cont"
                    idx = div_idx
                    steered = True
                    break
                else:
                    action = "barycenter_confirmed_a"
        except Exception as exc:
            action = f"barycenter_fallback:{str(exc)[:60]}"
            break
    if not steered and bary_steps > 0 and action == "barycenter_keep_a":
        action = "barycenter_confirmed_a"

    dt = time.perf_counter() - t0
    ledger = {
        "mode": "dual-barycenter",
        "action": action,
        "motor_a_tokens": tok_a,
        "motor_b_tokens": motor_b_tokens,
        "barycenter_steps": bary_steps,
        "w_a": round(wa, 4),
        "w_b": round(wb, 4),
        "trigger_token_idx": idx,
        "bary_committed": bary_committed,
        "spans_checked": len(span_logs),
        "motor_a_p90_u": round(evoi.p90_u, 4),
        "wall_s": round(dt, 3),
    }
    _append_journal({
        "ts_ms": int(time.time() * 1000),
        "mode": "dual-barycenter",
        "action": action,
        "prefix": prefix_text[-120:],
        "bary_committed": bary_committed,
        "w_a": round(wa, 4),
        "w_b": round(wb, 4),
        "ledger": ledger,
    })

    out_msg = {"role": "assistant", "content": final_content}
    if final_reasoning:
        out_msg["reasoning_content"] = final_reasoning
    return {
        "id": f"chatcmpl-bary-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "dual-barycenter",
        "choices": [{
            "index": 0,
            "message": out_msg,
            "finish_reason": final_finish,
        }],
        "usage": {
            "prompt_tokens": prompt_a,
            "completion_tokens": tok_a + motor_b_tokens,
            "total_tokens": prompt_a + tok_a + motor_b_tokens,
            "dual_motor": ledger,
        },
    }


def _send_sse_body(
    handler: http.server.BaseHTTPRequestHandler,
    comp: dict[str, Any],
    cid: str,
    created: int,
    model_name: str,
    already_opened: bool = False,
) -> None:
    """Emit standard OpenAI SSE chunks from a completed dual-motor response."""
    if not already_opened:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        handler.end_headers()

    ch = (comp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}

    def emit(delta: dict[str, Any], finish: str | None = None, usage: dict[str, Any] | None = None):
        chunk: dict[str, Any] = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if usage is not None:
            chunk["usage"] = usage
        handler.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
        handler.wfile.flush()

    if not already_opened:
        emit({"role": "assistant"})
    if msg.get("reasoning_content"):
        rc = msg["reasoning_content"]
        for i in range(0, len(rc), 128):
            emit({"reasoning_content": rc[i : i + 128]})
    if msg.get("tool_calls"):
        emit({"tool_calls": msg["tool_calls"]})
    content = msg.get("content") or ""
    if content:
        for i in range(0, len(content), 96):
            emit({"content": content[i : i + 96]})
    emit({}, finish=ch.get("finish_reason") or "stop", usage=comp.get("usage"))
    handler.wfile.write(b"data: [DONE]\n\n")
    handler.wfile.flush()


class DualMotorHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _is_strict_loopback(self) -> bool:
        ip = self.client_address[0]
        if ip not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            return False
        for h in ("X-Forwarded-For", "Forwarded", "X-Real-IP"):
            if self.headers.get(h):
                return False
        # Strict Host header validation to prevent DNS rebinding attacks
        host = (self.headers.get("Host") or "").strip().lower()
        port = getattr(self.server, "server_port", 8014)
        allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
        if host not in allowed_hosts:
            return False
        return True

    def _check_auth(self) -> bool:
        if BASALT_KEY:
            auth = (self.headers.get("Authorization") or "").strip()
            if not auth.startswith("Bearer "):
                return False
            token = auth[7:].strip()
            return hmac.compare_digest(token, BASALT_KEY)
        return ALLOW_UNAUTH_PROXY

    def _send_json(self, code: int, obj: Any) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if not self._is_strict_loopback():
            return self._send_json(403, {"error": {"message": "barbatos is restricted to local owner", "type": "permission_error"}})
        if not self._check_auth():
            return self._send_json(401, {"error": {"message": "missing or invalid Bearer token", "type": "authentication_error"}})
        path = self.path.split("?")[0]
        if path in ("/health", "/v1/health"):
            return self._send_json(200, {
                "ok": True,
                "engine": "barbatos-twin-reactor",
                "models": ["barbatos", "barbatos-barycenter", "dual-motor", "dual-barycenter"],
            })
        if path in ("/v1/models", "/models"):
            now = int(time.time())
            return self._send_json(200, {
                "object": "list",
                "data": [
                    {"id": "barbatos", "object": "model", "created": now, "owned_by": "barbatos-twin-reactor", "max_model_len": 262144},
                    {"id": "barbatos-barycenter", "object": "model", "created": now, "owned_by": "barbatos-evoi-barycenter", "max_model_len": 262144},
                    {"id": "dual-motor", "object": "model", "created": now, "owned_by": "barbatos-twin-reactor", "max_model_len": 262144},
                    {"id": "dual-barycenter", "object": "model", "created": now, "owned_by": "barbatos-evoi-barycenter", "max_model_len": 262144},
                ],
            })
        return self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if not self._is_strict_loopback():
            return self._send_json(403, {"error": {"message": "barbatos is restricted to local owner", "type": "permission_error"}})
        if not self._check_auth():
            return self._send_json(401, {"error": {"message": "missing or invalid Bearer token", "type": "authentication_error"}})
        peer_depth_raw = self.headers.get("X-Peer-Depth")
        if peer_depth_raw is not None:
            try:
                peer_depth = int(peer_depth_raw.strip())
            except ValueError:
                return self._send_json(400, {"error": {"message": "invalid X-Peer-Depth header", "type": "invalid_request_error"}})
            if peer_depth >= 1:
                return self._send_json(400, {"error": {"message": "recursive peer calls (X-Peer-Depth >= 1) are rejected", "type": "invalid_request_error"}})
        path = self.path.split("?")[0]
        if path != "/v1/chat/completions":
            return self._send_json(404, {"error": "not found"})
        cl_raw = self.headers.get("Content-Length")
        if cl_raw is None:
            n = 0
        else:
            try:
                n = int(cl_raw.strip())
            except ValueError:
                return self._send_json(400, {"error": {"message": "invalid Content-Length header", "type": "invalid_request_error"}})
            if n < 0:
                return self._send_json(400, {"error": {"message": "negative Content-Length", "type": "invalid_request_error"}})
            if n > MAX_REQUEST_BYTES:
                return self._send_json(413, {"error": {"message": f"request body exceeds {MAX_REQUEST_BYTES} bytes", "type": "invalid_request_error"}})
        raw = self.rfile.read(n) if n > 0 else b"{}"
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            return self._send_json(400, {"error": f"invalid json: {exc}"})
        if not isinstance(req, dict):
            return self._send_json(400, {"error": "request body must be a JSON object"})

        model = str(req.get("model") or "barbatos").strip().lower()
        is_bary = "barycenter" in model
        canonical_model = "barbatos-barycenter" if is_bary else "barbatos"
        is_stream = bool(req.get("stream"))
        in_headers = dict(self.headers.items())

        if is_stream:
            cid = f"chatcmpl-barb-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            # Fast-path turns (casual pings, fresh tool summaries, optional opt-in pre-routes).
            # _stream_upstream_sse releases _GPU_SEM BEFORE flushing SSE bytes to clients!
            if not is_bary:
                msgs_in = req.get("messages") or []
                has_tools_in = bool(req.get("tools"))
                _utxt, has_recent_tools, is_casual, preroute = _inspect_turn_context(msgs_in, has_tools_in)
                if preroute:
                    max_t = int(req.get("max_tokens") or req.get("max_completion_tokens") or 2048)
                    stream_b: dict[str, Any] = {
                        "model": "qwen4-35b-a3b",
                        "messages": msgs_in,
                        "stream": True,
                        "max_tokens": max(1, min(max_t, 16384)),
                    }
                    if req.get("temperature") is not None:
                        stream_b["temperature"] = req["temperature"]
                    if req.get("top_p") is not None:
                        stream_b["top_p"] = req["top_p"]
                    _attach_passthrough_fields(stream_b, req)
                    if _stream_upstream_sse(
                        self, QWEN4_TIR_ADDR, stream_b, {"X-Peer-Depth": "1"},
                        canonical_model, cid, created, preroute,
                    ):
                        return
                elif has_recent_tools or is_casual:
                    max_t = int(req.get("max_tokens") or req.get("max_completion_tokens") or 1024)
                    eff_a = req.get("reasoning_effort") or ("none" if (is_casual or max_t <= 128) else "low")
                    stream_a: dict[str, Any] = {
                        "model": "inkling2-mini",
                        "messages": msgs_in,
                        "stream": True,
                        "max_tokens": max_t,
                        "reasoning_effort": eff_a,
                    }
                    stream_a.update(_copy_safe_params(req))
                    if "reasoning_effort" not in req or req["reasoning_effort"] is None:
                        stream_a["reasoning_effort"] = eff_a
                    if has_tools_in:
                        stream_a["tools"] = req["tools"]
                        if req.get("tool_choice") is not None:
                            stream_a["tool_choice"] = req["tool_choice"]
                    route_lbl = "tool_summary" if has_recent_tools else "casual_fast"
                    if _stream_upstream_sse(
                        self, INKLING_ADDR, stream_a, _forward_basalt_headers(in_headers),
                        canonical_model, cid, created, route_lbl,
                    ):
                        return

            # General EVOI-gated turns: open SSE stream immediately and emit one clean unified voice
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            first = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": canonical_model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(first)}\n\n".encode("utf-8"))
            self.wfile.flush()
            try:
                comp = run_dual_barycenter(req, in_headers) if is_bary else run_dual_motor(req, in_headers, canonical_model)
                _send_sse_body(self, comp, cid, created, canonical_model, already_opened=True)
            except Exception as exc:
                err_chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": canonical_model,
                    "choices": [{"index": 0, "delta": {"content": f"\n[barbatos error: {exc}]"}, "finish_reason": "stop"}],
                }
                self.wfile.write(f"data: {json.dumps(err_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            return

        try:
            comp = run_dual_barycenter(req, in_headers) if is_bary else run_dual_motor(req, in_headers, canonical_model)
        except Exception as exc:
            return self._send_json(502, {"error": {"message": f"barbatos error: {exc}", "type": "barbatos_error"}})
        self._send_json(200, comp)


class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8014)
    args = ap.parse_args()
    if args.host not in ("127.0.0.1", "::1", "localhost"):
        raise SystemExit("Refusing to bind dual-motor coordinator on non-loopback address!")
    srv = ThreadedServer((args.host, args.port), DualMotorHandler)
    print(f"Barbatos Twin-Reactor owner-only coordinator listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
