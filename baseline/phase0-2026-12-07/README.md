# Phase 0 golden baseline — DFlash2 ON, live production (2026-12-07)

Captured 2026-12-07 ~13:12 EST from the LIVE production engine on onyx
`127.0.0.1:8012` (PID 782393, user jeffrey-watts), without stopping or
reconfiguring it.

Configuration at capture time (authoritative live cmdline):

- standalone Qwen4, pack `Qwen4-35B-A3B-Obliterated-NVFP4-q8coda.basalt`
  (HEAD `975d0ce` build), `--max-ctx 327680`
- DFlash2 ON: `--load-dflash2` + `--qwen4-dflash2 /home/jeffrey-watts/models/Qwen4-35B-A3B-Dflash2`
- Requests: `POST /v1/chat/completions`, model `qwen4-35b-a3b`,
  `temperature: 0` (greedy), `stream: false`

Files:

- `baseline.json` — prompts, exact `content` and `reasoning_content`,
  finish reasons, usage (incl. `barbatos_decode_tps`), elapsed times,
  and the minimal `/v1/status` + `/v1/models` snapshots.
- `01-short-factual.txt` … `04-long-form.txt` — exact visible content
  per prompt (reasoning lives in `baseline.json`).

Notes:

- Prompts 02 and 03 finished with `finish_reason: length` (the token
  budget was consumed largely by reasoning content). That is the
  recorded oracle behavior for this pack/config, not an error.
- DFlash2 block/acceptance counters (`dflash2_blocks`,
  `dflash2_accepted_tokens`) sit behind the `/v1/status` control-auth
  gate and were not readable from the unauthenticated capture; the
  per-request decode TPS in `baseline.json` is the recorded perf signal.

## Deferred: spec-off oracle

The scope report suggested also capturing a spec-off (`barbatos
generate`) baseline. That was NOT done here: production must not be
stopped, and a second model load does not fit in the ~20 GiB of free
VRAM next to the running engine (~77.4 GiB used of 97.9 GiB).

How it will be captured at the first staging window (Phase 2/3):

1. In a window where production is stopped (or on a second GPU host),
   run the clone build: `barbatos generate --model <production pack>
   --spec none` (and `--spec dflash2`) over the same 4 prompts at
   temperature 0 with the same max_tokens.
2. Save outputs beside this directory as `phase0-spec-off/` and diff
   against `baseline.json`: speculative greedy output must be
   bit-identical to spec-off greedy output (the engine's existing
   DFlash2 contract), for both DFlash2 and, later, MTP.
