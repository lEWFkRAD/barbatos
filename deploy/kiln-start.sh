#!/usr/bin/env bash
# Kiln launcher for the systemd unit.
#
# The unit used to inline this logic in ExecStart via `bash -c '...'`, but
# systemd performs its own variable expansion on the ExecStart line and
# mangles "${EXTRA_ARGS[@]}" (empty-array case), which made the unit fail
# instantly with status 2/INVALIDARGUMENT. Keeping the logic in a real
# script file avoids systemd's expansion entirely.
set -euo pipefail
args=()
if [[ -n "${KILN_TOKEN_FILE:-}" && -f "$KILN_TOKEN_FILE" ]]; then
  args+=(--tir-kernel-token-file "$KILN_TOKEN_FILE")
fi
if [[ -n "${KILN_TIR_WORKER:-}" && -f "$KILN_TIR_WORKER" ]]; then
  args+=(--auto-spawn-tir-worker --tir-worker-script "$KILN_TIR_WORKER" --tir-worker-socket "$KILN_TIR_SOCKET")
fi
exec "$KILN_BIN" serve \
  --model "$KILN_MODEL" \
  --bind "$KILN_BIND" \
  --max-ctx "$KILN_MAX_CTX" \
  --nvme-slab-path "$KILN_NVME_SLAB" \
  --load-dflash2 \
  --auto-residual-compact \
  "${args[@]}"
