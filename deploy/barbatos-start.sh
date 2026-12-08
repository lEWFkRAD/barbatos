#!/usr/bin/env bash
# Barbatos launcher for the systemd unit.
#
# The unit used to inline this logic in ExecStart via `bash -c '...'`, but
# systemd performs its own variable expansion on the ExecStart line and
# mangles "${EXTRA_ARGS[@]}" (empty-array case), which made the unit fail
# instantly with status 2/INVALIDARGUMENT. Keeping the logic in a real
# script file avoids systemd's expansion entirely.
set -euo pipefail
umask 0077

args=()

if [[ -n "${BARBATOS_TOKEN_FILE:-}" ]]; then
  if [[ ! -f "$BARBATOS_TOKEN_FILE" ]]; then
    echo "ERROR: BARBATOS_TOKEN_FILE='$BARBATOS_TOKEN_FILE' does not exist" >&2
    exit 1
  fi
  token_mode="$(stat -L -c '%a' "$BARBATOS_TOKEN_FILE" 2>/dev/null || true)"
  if [[ ! "$token_mode" =~ ^[0-7]{3,4}$ ]]; then
    echo "ERROR: unable to inspect permissions on BARBATOS_TOKEN_FILE='$BARBATOS_TOKEN_FILE'" >&2
    exit 1
  fi
  if (( (8#$token_mode & 8#7177) != 0 )); then
    echo "ERROR: BARBATOS_TOKEN_FILE='$BARBATOS_TOKEN_FILE' has unsafe mode $token_mode (must be <= 0600)" >&2
    exit 1
  fi
  args+=(--tir-kernel-token-file "$BARBATOS_TOKEN_FILE")
fi

if [[ -n "${BARBATOS_TIR_WORKER:-}" ]]; then
  if [[ -f "$BARBATOS_TIR_WORKER" ]]; then
    args+=(--auto-spawn-tir-worker --tir-worker-script "$BARBATOS_TIR_WORKER")
    if [[ -n "${BARBATOS_TIR_SOCKET:-}" ]]; then
      args+=(--tir-worker-socket "$BARBATOS_TIR_SOCKET")
    fi
  else
    echo "WARN: BARBATOS_TIR_WORKER='$BARBATOS_TIR_WORKER' does not exist; skipping auto-spawn TIR worker" >&2
  fi
fi

if [[ -n "${BARBATOS_PEER_MODEL:-}" ]]; then
  if [[ -f "$BARBATOS_PEER_MODEL" ]]; then
    args+=(--peer-model "$BARBATOS_PEER_MODEL")
  else
    echo "WARN: BARBATOS_PEER_MODEL='$BARBATOS_PEER_MODEL' does not exist; skipping Motor B" >&2
  fi
fi

if [[ -n "${BARBATOS_QWEN4_LOOP_ADAPTER:-}" ]]; then
  if [[ -d "$BARBATOS_QWEN4_LOOP_ADAPTER" ]]; then
    args+=(--qwen4-loop-adapter "$BARBATOS_QWEN4_LOOP_ADAPTER")
  else
    echo "WARN: BARBATOS_QWEN4_LOOP_ADAPTER='$BARBATOS_QWEN4_LOOP_ADAPTER' does not exist; skipping loop adapter" >&2
  fi
fi

if [[ -n "${BARBATOS_QWEN4_DFLASH2:-}" ]]; then
  if [[ -d "$BARBATOS_QWEN4_DFLASH2" ]]; then
    args+=(--qwen4-dflash2 "$BARBATOS_QWEN4_DFLASH2")
  else
    echo "WARN: BARBATOS_QWEN4_DFLASH2='$BARBATOS_QWEN4_DFLASH2' does not exist; skipping Qwen4 DFlash2" >&2
  fi
fi

# Speculative decoding selector (dflash2 | mtp | none). Default UNSET:
# barbatos derives the method from the legacy flags exactly as before
# (DFlash2 when the drafter above is supplied), so existing units are
# unchanged. Setting BARBATOS_SPEC=none disables speculation even with
# a drafter configured; =mtp requires a pack carrying a complete MTP head
# (and no conflicting DFlash2 drafter; never silently falls back).
if [[ -n "${BARBATOS_SPEC:-}" ]]; then
  case "$BARBATOS_SPEC" in
    dflash2|mtp|none) args+=(--spec "$BARBATOS_SPEC") ;;
    *) echo "ERROR: BARBATOS_SPEC='$BARBATOS_SPEC' is invalid (expected dflash2|mtp|none)" >&2; exit 1 ;;
  esac
fi

if [[ -n "${BARBATOS_DUAL_JOURNAL:-}" ]]; then
  args+=(--dual-journal "$BARBATOS_DUAL_JOURNAL")
fi

if [[ -n "${BARBATOS_PLATOS_KEY:-}" ]]; then
  if [[ -f "$BARBATOS_PLATOS_KEY" ]]; then
    args+=(--platos-key "$BARBATOS_PLATOS_KEY")
  else
    echo "WARN: BARBATOS_PLATOS_KEY='$BARBATOS_PLATOS_KEY' does not exist; skipping Plato's Key" >&2
  fi
fi

if [[ -n "${BARBATOS_PROFILE:-}" ]]; then
  # Supports plain paths and `path.json#profile_id` fragments (parsed by barbatos serve).
  profile_path="${BARBATOS_PROFILE%#*}"
  if [[ -f "$profile_path" ]]; then
    args+=(--profile "$BARBATOS_PROFILE")
    if [[ -n "${BARBATOS_PROFILE_ID:-}" ]]; then
      args+=(--profile-id "$BARBATOS_PROFILE_ID")
    fi
  else
    echo "WARN: BARBATOS_PROFILE='$BARBATOS_PROFILE' does not exist; skipping hardware profile" >&2
  fi
fi

exec "$BARBATOS_BIN" serve \
  --model "$BARBATOS_MODEL" \
  --bind "$BARBATOS_BIND" \
  --max-ctx "$BARBATOS_MAX_CTX" \
  --nvme-slab-path "$BARBATOS_NVME_SLAB" \
  --load-dflash2 \
  --auto-residual-compact \
  "${args[@]}"
