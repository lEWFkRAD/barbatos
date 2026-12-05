#!/usr/bin/env bash
# Barbatos launcher for the systemd unit.
#
# The unit used to inline this logic in ExecStart via `bash -c '...'`, but
# systemd performs its own variable expansion on the ExecStart line and
# mangles "${EXTRA_ARGS[@]}" (empty-array case), which made the unit fail
# instantly with status 2/INVALIDARGUMENT. Keeping the logic in a real
# script file avoids systemd's expansion entirely.
set -euo pipefail
args=()
if [[ -n "${BARBATOS_TOKEN_FILE:-}" && -f "$BARBATOS_TOKEN_FILE" ]]; then
  args+=(--tir-kernel-token-file "$BARBATOS_TOKEN_FILE")
fi
if [[ -n "${BARBATOS_TIR_WORKER:-}" && -f "$BARBATOS_TIR_WORKER" ]]; then
  args+=(--auto-spawn-tir-worker --tir-worker-script "$BARBATOS_TIR_WORKER" --tir-worker-socket "$BARBATOS_TIR_SOCKET")
fi
exec "$BARBATOS_BIN" serve \
  --model "$BARBATOS_MODEL" \
  --bind "$BARBATOS_BIND" \
  --max-ctx "$BARBATOS_MAX_CTX" \
  --nvme-slab-path "$BARBATOS_NVME_SLAB" \
  --load-dflash2 \
  --auto-residual-compact \
  "${args[@]}"
