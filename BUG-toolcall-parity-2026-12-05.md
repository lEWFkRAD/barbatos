# BUG: Barbatos does not parse native tool calls — and the door routes production inkling traffic to it

**Filed:** 2026-12-05 ~04:15 EST by Joi (Jeff's main-chat agent), at Jeff's request.
**Severity:** production-breaking for Modesty tool use on inkling2-mini.
**Standing decision this violates:** Jeff, Dec 3 — Basalt stays production; the Barbatos
production switch is BLOCKED until Barbatos passes the independent scorecard
(Gate A: cold 6.6K TTFT ≤ 0.65s, prefix cache hit, decode ~300 tok/s; Gate B held-out
benchmarks, approved Dec 4). Tool-call parsing parity belongs on that gate list.

## What is happening

Whenever a Barbatos process is serving on 127.0.0.1:8012, the :8010 door routes
ALL `inkling2-mini` traffic to it (and `qwen4-35b-a3b` too, when the kiln health
check reports dual). Basalt (inkling-basalt-pinned, :8011) has been stopped since
**2026-12-05 03:35:52 EST** (clean exit, status 0 — if you stopped it for GPU room,
that is the moment production broke).

Barbatos returns the model's native tool-call format as plain content text instead
of OpenAI `tool_calls`, so the Modesty harness has nothing to execute. Symptoms in
the app, all on inkling2-mini, all tonight:

1. Raw call rendered as the assistant message:
   `read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"path":"/home/jeffrey-watts/.modesty/uploads/20261205-38e99ff9-kvstore-fleet-2026-12-05_2.md"}}`
2. Narration-only turns: the model reasons correctly (names the exact file path and
   plan in its reasoning), then answers "I'll inspect the attached file..." and ends
   the turn. Sessions.db: session 1662492d, messages 19605/19607 — reasoning present,
   `tool_calls` NULL, zero tool messages in the session.
3. Earlier variant (03:31 EST): the call came out as Hermes XML text
   (`<tool_call><function=terminal>...`) — sessions.db session 675c0402, message 19585.

For contrast, at 02:03–02:06 EST tonight (session e9c95d81, "Hi") the same gateway
recorded textbook structured tool turns (assistant `tool_calls` set, empty content,
tool results following). The difference is which engine served the request.

## Reproduction (verified live 2026-12-05 ~04:11 EST)

Non-streaming POST to the door with a standard OpenAI tools array
(script kept at `/tmp/probe_toolparse.py` on onyx):

    POST http://127.0.0.1:8010/v1/chat/completions
    {"model": "inkling2-mini",
     "messages": [{"role": "user", "content": "Read the file /home/jeffrey-watts/.modesty/config.toml using the read_file tool. Do not answer from memory."}],
     "tools": [{"type": "function", "function": {"name": "read_file", "description": "Read a file by path",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}],
     "stream": false, "max_tokens": 300}

Result:

    tool_calls = null
    content    = 'read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"path":"/home/jeffrey-watts/.modesty/config.toml"}}'
    finish     = stop

Expected (Basalt behavior): `tool_calls` populated with name `read_file` and the
arguments JSON, `finish_reason` = `tool_calls`, no marker text in content.

## Root cause

Two parts:

1. **Barbatos chat-completions does not parse the native call format.**
   The model emits `NAME<|content_invoke_tool_json|>{"name": NAME, "args": {...}}`.
   Basalt's serving layer converts this into OpenAI `tool_calls`; Barbatos passes the
   raw generation through as content, in both streaming and non-streaming paths.

2. **The door silently prefers the dev engine for production model IDs.**
   `door8010.py` (`_kiln_status()`, routing ~line 427): if GET :8012/v1/models
   returns 200, inkling requests go to "kiln"; qwen4 requests go to "kiln-qwen4"
   when dual is present. A climb engine left running on :8012 therefore captures
   production traffic with no explicit switch. Current Barbatos process also serves
   with `--max-ctx 65536` vs production's 262144, so context silently shrinks too.
   (Current process: pid 2095153, started 2026-12-05 04:06:10 EST, from this tree,
   RSI-v7 pack, peer Qwen4-Obliterated + qwen4-loop-v4-t3 adapter.)

## What a fix needs

- Parse the native format in Barbatos's chat-completions path (stream + non-stream):
  on the invoke marker, emit proper OpenAI `tool_calls` (name + `args` serialized as
  the arguments JSON), set `finish_reason` = `tool_calls`, and keep the marker and
  payload out of `content`. Partial markers split across streamed deltas must not
  leak either.
- Make the door's kiln preference for production IDs explicit/opt-in (e.g. an env
  flag or config switch), not health-based — or, until that lands, do not leave a
  :8012 server running while Basalt is down, and do not stop Basalt for climb GPU
  room without telling Jeff first.
- Add tool-call parsing parity to the Gate A scorecard: the probe above against
  :8012 directly must return structured `tool_calls`.

## Gateway-side safety nets already shipped (not a substitute)

The gateway now converts the Hermes XML text form into real calls at end-of-turn
(modesty commit 3a7eaf5) and suppresses `<tool_call>` markup mid-stream (5b13882).
These catch one fallback format; they do not cover the native
`<|content_invoke_tool_json|>` form and cannot recover narration-only turns.
Engine-side parsing is the real fix.

## Current production state (as of filing)

- Basalt: stopped since 2026-12-05 03:35:52 EST. Jeff has been offered the restore
  (restart Basalt, stop Barbatos, pin the door) and had not decided when this was
  filed — do not assume production is restored; check :8011/:8012 state live.
- Modesty gateway itself is healthy (rev 7ce54d4) and unchanged in the request path;
  qwen4 via llama.cpp parses tool calls normally.
