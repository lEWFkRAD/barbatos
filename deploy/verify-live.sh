#!/bin/bash
# Read-only health and deployment drift check for live standalone Barbatos Qwen4.
set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin

pid=$(systemctl --user show barbatos -p MainPID --value)
active=$(systemctl --user is-active barbatos || true)
restarts=$(systemctl --user show barbatos -p NRestarts --value)
door=$(systemctl --user is-active basalt-door-8010 || true)

if [[ "$active" != "active" || "$pid" == "0" ]]; then
  echo "LIVE_INACTIVE barbatos=$active pid=$pid door=$door" >&2
  exit 1
fi

health=$(curl -fsS --noproxy '*' -m4 http://127.0.0.1:8012/health)
sha=$(jq -r '.build_git_sha' <<<"$health")
jq -e '.ok and .standalone_qwen4 and .model=="qwen4-35b-a3b"' <<<"$health" >/dev/null

rel="$HOME/.local/share/barbatos/releases/$sha/barbatos"
if [[ ! -x "$rel" ]]; then
  echo "DRIFT: pinned release missing at $rel" >&2
  exit 2
fi
cmp -s "/proc/$pid/exe" "$rel" || { echo "DRIFT: /proc/$pid/exe differs from $rel" >&2; exit 2; }

if [[ "$door" == "active" ]]; then
  telem=$(curl -fsS --noproxy '*' -m4 http://127.0.0.1:8010/v1/telemetry)
  jq -e '.ok and (.sessions.total_lanes==32 or .sessions.total_lanes==64) and .tokens.max_ctx_per_lane==262144' <<<"$telem" >/dev/null
fi

journalctl --user _PID="$pid" -o cat -g 'df2_max_batch=|Standalone Qwen4 ready:|Speculative method:|slot pool initialized|Tier-1 TIR worker attached' \
  | awk '
      /df2_max_batch=(16|24)[, ]/{cap=1}
      /(32|64) chat lanes x 262144 ctx, passes=1/{geom=1}
      /Speculative method: dflash2/{df=1}
      /kv_quant=nvfp4/ && /vmm_paged=true/{kv=1}
      /Tier-1 TIR worker attached/{tir=1}
      END{exit !(cap && geom && df && kv && tir)}
    '

exe_hash=$(sha256sum "$rel" | cut -d' ' -f1)
if [[ "${1:-}" == "--smoke" ]]; then
  # Verify unauthenticated admin endpoint is denied (401/403).
  code=$(curl -sS --noproxy '*' -m4 -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:8012/v1/hidden -H 'content-type: application/json' -d '{"prompt":"hi"}')
  if [[ "$code" != "401" && "$code" != "403" ]]; then
    echo "SMOKE_FAIL: unauthenticated /v1/hidden returned HTTP $code (expected 401/403)" >&2
    exit 3
  fi
fi
echo "LIVE_OK sha=$sha pid=$pid active=$active door=$door restarts=$restarts exe_hash=$exe_hash"
