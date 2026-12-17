#!/usr/bin/env bash
# Barbatos standalone Qwen4 launcher for the systemd unit.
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

if [[ -n "${BARBATOS_QWEN4_DFLASH2:-}" ]]; then
  if [[ -d "$BARBATOS_QWEN4_DFLASH2" ]]; then
    args+=(--qwen4-dflash2 "$BARBATOS_QWEN4_DFLASH2")
  else
    echo "WARN: BARBATOS_QWEN4_DFLASH2='$BARBATOS_QWEN4_DFLASH2' does not exist; skipping Qwen4 DFlash2" >&2
  fi
fi

# Speculative decoding selector (dflash2 | none). Default UNSET:
# barbatos derives the method from BARBATOS_QWEN4_DFLASH2 / --qwen4-dflash2.
# Setting BARBATOS_SPEC=none disables speculation even with a drafter configured.
if [[ -n "${BARBATOS_SPEC:-}" ]]; then
  case "$BARBATOS_SPEC" in
    dflash2|none) args+=(--spec "$BARBATOS_SPEC") ;;
    *) echo "ERROR: BARBATOS_SPEC='$BARBATOS_SPEC' is invalid (expected dflash2|none)" >&2; exit 1 ;;
  esac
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
  "${args[@]}"
