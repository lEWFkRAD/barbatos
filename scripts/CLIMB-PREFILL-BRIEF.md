# Kiln prefill climb — brief (2026-12-03)

## Mission

Make Kiln's long-prompt prefill competitive with Basalt so the production
switch (scorecard → soak → rehearsal → switch) can proceed. Decode is
already good. Prefill is the whole problem.

## Measured baselines (2026-12-03, production RSI-v7 pack, Kiln staging :8012)

Prefill cost is linear at **~1.15 ms/token** with near-zero fixed overhead:

| Prompt size | Kiln TTFT | Basalt TTFT (door :8010) |
|---|---|---|
| ~825 tokens (filler x15) | 0.93s | — |
| ~1,650 tokens (x30) | 1.87s | — |
| ~3,300 tokens (x60) | 3.80s | — |
| ~6,600 tokens (x120) | 8.15s | 0.128s |

- Basalt's effective prefill is ~0.02 ms/token on the same prompt: ~60x faster.
- Repeat of the identical long prompt is NOT faster (scorecard warm run was
  slower, 10.8s): the radix prefix cache produced no observable hit.
- Decode: ~270-300 tok/s single stream (server-reported). Short-prompt TTFT
  0.049s. Burst x4 wall 1.33s (Basalt 0.85s). Do not regress any of these.

## Targets (all must hold to re-run the scorecard)

1. 6,600-token prompt TTFT ≤ 0.65s (10x improvement). Stretch: ≤ 0.3s.
2. Exact-repeat long prompt: second run materially faster than the first
   (prefix reuse demonstrably working).
3. Decode ≥ 270 tok/s, short-prompt TTFT ≤ 0.06s, burst x4 ≤ 1.33s.
4. `cargo test --release --workspace`: 76/76. E2E suite: 5/5.
5. Parity stays semantic (answers correct; token-identical with Basalt is
   not required and never was achievable across engines).

## What is already known (do not re-derive)

- A batched prefill path EXISTS: `crates/kiln-core/src/executor.rs`
  `forward_chunk` processes MAX_EXEC_ROWS (32) tokens per chunk and has
  CUDA-graph capture/replay for full chunks ("eliminates ~580 CPU
  launches/chunk"). Throughput is nevertheless token-serial, so per-chunk
  costs dominate somewhere. Prime suspects, in order:
  1. Graph replay missing (capture per chunk) — the GraphKey includes
     micro/arena/tap addresses; check the hit rate across chunks of one
     prefill.
  2. DFlash2 tap capture/commit runs for EVERY prefilled chunk (see the
     forward_chunk doc comment) — check its per-chunk cost and whether
     staging even needs taps during pure prefill.
  3. Scheduler slicing in `crates/kiln-core/src/runtime.rs` (forward_chunk
     call sites near lines 988, 1322, 1560) — check what slice sizes and
     sync points a single long prefill actually goes through.
  4. Per-chunk host work: upload_step_meta_ring, page allocation, radix
     insertion.
- There is a built-in profiler switch: env `KILN_PROFILE_PREFILL`.
- Ruled out by A/B: `--auto-residual-compact` OFF is WORSE (11.8s TTFT at
  x120). The Q8_0 GEMM kernel (commit b8571ff) HELPS ~20% (3.8s vs 4.6s at
  x60 without it). Keep both.
- Parity divergence vs Basalt is numerics-level wording from the first
  sentence; both engines' answers are correct. Not a climb concern.

## Guardrails

- Production is Basalt: door :8010, engine :8011, and the Modesty gateway
  config are NOT to be touched. All work runs on staging :8012 via the
  `kiln.service` user unit (installed; launcher `~/.local/bin/kiln-start.sh`).
- Staging and production coexist on the GPU (~40 GB + ~32 GB of 98 GB).
- Commit per milestone with the bench numbers in the commit message. The
  repo is public (github.com/lEWFkRAD/kiln, MIT): no secrets, no client
  data, no internal hostnames beyond what is already there.
- The production pack and the TIR token file are read-only inputs.

## Harness (staged in ~/kiln/scripts/ on onyx, untracked)

- `python3 scripts/kiln_prefill_probe.py <port> <filler_repeats>` — TTFT and
  total for a long system prompt (repeats x ~55 tokens each).
- `python3 scripts/kiln-scorecard.py --out /tmp/scorecard` — the full
  Basalt-vs-Kiln card. The gate is the card, not a single probe.

## Definition of done

Targets met on the scorecard, tests and E2E green, commits pushed. Then
Joi re-runs the independent verification and the switch sequence resumes
at the soak step.
