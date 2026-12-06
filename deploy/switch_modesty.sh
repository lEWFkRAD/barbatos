#!/usr/bin/env bash
# Safe Modesty <-> Barbatos/Basalt backend cutover & rollback helper.
#
# Safety invariants:
#   - `--dry-run` is the DEFAULT. Nothing is ever modified unless `--apply` is passed.
#   - Every config edit creates a timestamped backup (`config.toml.bak.<UTC>`).
#   - Always prints the exact unified diff of `~/.modesty/config.toml` and every planned command.
#
# Usage:
#   ./deploy/switch_modesty.sh --status
#   ./deploy/switch_modesty.sh --mode barbatos-staging                 # dry-run (default)
#   ./deploy/switch_modesty.sh --mode barbatos-staging --apply         # point Modesty to Barbatos :8012
#   ./deploy/switch_modesty.sh --mode barbatos-prod --apply            # cutover :8010 to Barbatos + restart Modesty
#   ./deploy/switch_modesty.sh --mode basalt-rollback --apply      # restore Basalt :8010 + restart Modesty
set -euo pipefail
umask 077

TMP_CFG=""
TMP_INPLACE=""
cleanup() {
  [[ -n "$TMP_CFG" ]] && rm -f "$TMP_CFG"
  [[ -n "$TMP_INPLACE" ]] && rm -f "$TMP_INPLACE"
}
trap cleanup EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT_TEMPLATE="${SCRIPT_DIR}/barbatos.service"

MODESTY_CONFIG="${MODESTY_CONFIG:-$HOME/.modesty/config.toml}"
SYSTEMD_USER_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
BARBATOS_UNIT_DEST="${SYSTEMD_USER_DIR}/barbatos.service"
BARBATOS_DROPIN_DIR="${SYSTEMD_USER_DIR}/barbatos.service.d"
BARBATOS_DROPIN_FILE="${BARBATOS_DROPIN_DIR}/10-bind.conf"

STAGING_URL="http://127.0.0.1:8012/v1"
PROD_URL="http://127.0.0.1:8010/v1"
MODESTY_HEALTH_URL="http://127.0.0.1:8790/api/health"

MODE=""
DRY_RUN=1
DO_STATUS=0
NO_RESTART=0
SKIP_HEALTH=0

usage() {
  cat <<'EOF'
Usage: switch_modesty.sh [OPTIONS]

Modes (choose one, or --status):
  --mode barbatos-staging      Point Modesty base_url to Barbatos staging (http://127.0.0.1:8012/v1).
                           Leaves Basalt :8010 untouched.
  --mode barbatos-prod         Stop Basalt (:8010), bind barbatos.service to 127.0.0.1:8010 via systemd
                           drop-in, start Barbatos, verify /v1/health, and point Modesty to :8010/v1.
  --mode basalt-rollback   Stop barbatos.service, remove :8010 drop-in (returning Barbatos to :8012),
                           restart Basalt (:8010), verify /v1/status, and point Modesty to :8010/v1.
  --status                 Read-only status check of Modesty config, ports :8010/:8012, and units.

Safety & Options:
  --dry-run                Preview diff and planned commands only (DEFAULT).
  --apply                  Actually apply config backup/update and service transitions.
  --config <path>          Path to Modesty config.toml (default: ~/.modesty/config.toml).
  --staging-url <url>      Staging base_url (default: http://127.0.0.1:8012/v1).
  --prod-url <url>         Production base_url (default: http://127.0.0.1:8010/v1).
  --no-restart             Modify config.toml only; do not run systemctl service transitions.
  --skip-health-check      Skip HTTP health probing before/after switching.
  -h, --help               Show this help text.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      [[ $# -ge 2 ]] || { echo "ERROR: --mode requires an argument" >&2; exit 2; }
      MODE="$2"
      shift 2
      ;;
    --status)
      DO_STATUS=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --apply)
      DRY_RUN=0
      shift
      ;;
    --config)
      [[ $# -ge 2 ]] || { echo "ERROR: --config requires a path" >&2; exit 2; }
      MODESTY_CONFIG="$2"
      shift 2
      ;;
    --staging-url)
      [[ $# -ge 2 ]] || { echo "ERROR: --staging-url requires a URL" >&2; exit 2; }
      STAGING_URL="$2"
      shift 2
      ;;
    --prod-url)
      [[ $# -ge 2 ]] || { echo "ERROR: --prod-url requires a URL" >&2; exit 2; }
      PROD_URL="$2"
      shift 2
      ;;
    --no-restart)
      NO_RESTART=1
      shift
      ;;
    --skip-health-check)
      SKIP_HEALTH=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

ensure_dbus_env() {
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${XDG_RUNTIME_DIR}/bus}"
}

read_current_base_url() {
  python3 - "$1" <<'PY'
import re, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.is_file():
    print("<missing>")
    sys.exit(0)
for line in p.read_text(encoding="utf-8").splitlines():
    s = line.strip()
    if s.startswith("["):
        break
    m = re.match(r'^base_url\s*=\s*"([^"]*)"', s)
    if m:
        print(m.group(1))
        sys.exit(0)
print("<unset>")
PY
}

probe_endpoint() {
  local base_v1="$1"
  local base="${base_v1%/v1}"
  python3 - "$base" <<'PY'
import json, sys, urllib.request
base = sys.argv[1].rstrip("/")
for path in ("/v1/health", "/v1/status"):
    try:
        with urllib.request.urlopen(base + path, timeout=2.5) as r:
            body = json.loads(r.read().decode("utf-8", errors="replace"))
            eng = body.get("engine") or ("basalt" if "loaded" in body else "unknown")
            model = body.get("model", "?")
            print(f"UP ({path} -> engine={eng}, model={model})")
            sys.exit(0)
    except Exception:
        pass
print("DOWN")
PY
}

wait_for_engine() {
  local base_v1="$1"
  local expect_engine="$2"
  local timeout_s="${3:-60}"
  local base="${base_v1%/v1}"
  python3 - "$base" "$expect_engine" "$timeout_s" <<'PY'
import json, sys, time, urllib.request
base = sys.argv[1].rstrip("/")
expect = sys.argv[2]
deadline = time.time() + float(sys.argv[3])
while time.time() < deadline:
    try:
        if expect == "barbatos":
            with urllib.request.urlopen(base + "/v1/health", timeout=2.5) as r:
                d = json.loads(r.read().decode("utf-8"))
                if d.get("ok") and d.get("engine") == "barbatos":
                    print(f"[health] OK: {base}/v1/health (engine=barbatos, model={d.get('model')})")
                    sys.exit(0)
        else:
            with urllib.request.urlopen(base + "/v1/status", timeout=2.5) as r:
                d = json.loads(r.read().decode("utf-8"))
                if d.get("loaded") and not d.get("loading"):
                    print(f"[health] OK: {base}/v1/status (loaded=true, model={d.get('model')})")
                    sys.exit(0)
    except Exception:
        pass
    time.sleep(1.5)
print(f"ERROR: timed out waiting for {expect} on {base} after {sys.argv[3]}s", file=sys.stderr)
sys.exit(1)
PY
}

validate_http_url() {
  python3 - "$1" <<'PY'
import sys
from urllib.parse import urlparse

raw = sys.argv[1]
u = urlparse(raw)
if u.scheme not in ("http", "https") or not u.hostname:
    print(f"ERROR: URL must use http:// or https:// with a valid host: {raw!r}", file=sys.stderr)
    sys.exit(2)
if any(ord(c) < 0x20 or ord(c) == 0x7f for c in raw):
    print(f"ERROR: URL must not contain control characters: {raw!r}", file=sys.stderr)
    sys.exit(2)
PY
}

extract_bind_addr() {
  python3 - "$1" <<'PY'
import sys
from urllib.parse import urlparse

raw = sys.argv[1]
u = urlparse(raw)
if u.scheme not in ("http", "https") or not u.hostname:
    print(f"ERROR: invalid URL for bind extraction: {raw!r}", file=sys.stderr)
    sys.exit(2)
host = u.hostname
port = u.port or (443 if u.scheme == "https" else 80)
if ":" in host:
    print(f"[{host}]:{port}")
else:
    print(f"{host}:{port}")
PY
}

render_updated_config() {
  local src="$1"
  local dst="$2"
  local new_url="$3"
  python3 - "$src" "$dst" "$new_url" <<'PY'
import json, re, sys
from pathlib import Path
from urllib.parse import urlparse

src, dst, new_url = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
parsed = urlparse(new_url)
if parsed.scheme not in ("http", "https") or not parsed.hostname:
    print(f"ERROR: URL must use http:// or https:// with a valid host: {new_url!r}", file=sys.stderr)
    sys.exit(2)
if any(ord(c) < 0x20 or ord(c) == 0x7f for c in new_url):
    print(f"ERROR: URL must not contain control characters: {new_url!r}", file=sys.stderr)
    sys.exit(2)

escaped_url = json.dumps(new_url)
lines = src.read_text(encoding="utf-8").splitlines(keepends=True)
out = []
replaced = False
in_section = False
pat = re.compile(r'^(\s*base_url\s*=\s*)"([^"]*)"(.*)$')

for line in lines:
    stripped = line.strip()
    if stripped.startswith("["):
        in_section = True
    if not in_section and not replaced:
        m = pat.match(line.rstrip("\r\n"))
        if m:
            nl = "\n" if line.endswith("\n") else ""
            out.append(f'{m.group(1)}{escaped_url}{m.group(3)}{nl}')
            replaced = True
            continue
    out.append(line)

if not replaced:
    out.insert(0, f'base_url = {escaped_url}\n')

dst.write_text("".join(out), encoding="utf-8")
PY
}

run_or_plan() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  [DRY-RUN] %s\n' "$*"
  else
    printf '  [EXEC] %s\n' "$*"
    "$@"
  fi
}

if [[ "$DO_STATUS" -eq 1 ]]; then
  ensure_dbus_env
  echo "=== Modesty / Barbatos / Basalt Cutover Status ==="
  echo "Modesty config : ${MODESTY_CONFIG}"
  echo "Current base_url: $(read_current_base_url "$MODESTY_CONFIG")"
  echo "Staging (:8012) : $(probe_endpoint "$STAGING_URL")"
  echo "Prod    (:8010) : $(probe_endpoint "$PROD_URL")"
  echo "Barbatos drop-in    : $( [[ -f "$BARBATOS_DROPIN_FILE" ]] && echo "PRESENT ($BARBATOS_DROPIN_FILE)" || echo "none (default :8012)" )"
  if command -v systemctl >/dev/null 2>&1; then
    for unit in barbatos.service inkling-basalt-pinned.service basalt-door-8010.service modesty.service; do
      st="$(systemctl --user is-active "$unit" 2>/dev/null || true)"
      st="${st:-inactive/unavailable}"
      printf 'Unit %-30s: %s\n' "$unit" "$st"
    done
  fi
  exit 0
fi

case "$MODE" in
  barbatos-staging)
    TARGET_URL="$STAGING_URL"
    EXPECT_ENGINE="barbatos"
    ;;
  barbatos-prod)
    TARGET_URL="$PROD_URL"
    EXPECT_ENGINE="barbatos"
    ;;
  basalt-rollback)
    TARGET_URL="$PROD_URL"
    EXPECT_ENGINE="basalt"
    ;;
  *)
    echo "ERROR: specify --mode barbatos-staging|barbatos-prod|basalt-rollback (or --status)" >&2
    usage >&2
    exit 2
    ;;
esac

validate_http_url "$TARGET_URL"

if [[ ! -f "$MODESTY_CONFIG" ]]; then
  echo "ERROR: Modesty config not found at ${MODESTY_CONFIG}" >&2
  exit 1
fi

CURRENT_URL="$(read_current_base_url "$MODESTY_CONFIG")"
TARGET_DIR="$(dirname "$MODESTY_CONFIG")"
TMP_CFG="$(umask 077 && mktemp "${TMPDIR:-/tmp}/modesty-config.XXXXXX")"
render_updated_config "$MODESTY_CONFIG" "$TMP_CFG" "$TARGET_URL"

echo "================================================================"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "MODE: ${MODE}  [DRY-RUN — NO FILES OR SERVICES WILL BE MODIFIED]"
else
  echo "MODE: ${MODE}  [APPLYING CHANGES]"
fi
echo "================================================================"
echo "Config file  : ${MODESTY_CONFIG}"
echo "Current URL  : ${CURRENT_URL}"
echo "Target URL   : ${TARGET_URL}"
echo ""
echo "--- Planned config.toml diff ---"
if diff -u "$MODESTY_CONFIG" "$TMP_CFG"; then
  echo "(no change to base_url in ${MODESTY_CONFIG})"
fi
echo ""

ensure_dbus_env

# Step 1: Service transitions (unless --no-restart)
if [[ "$NO_RESTART" -eq 0 ]]; then
  echo "--- Planned service steps ---"
  if [[ "$MODE" == "barbatos-staging" ]]; then
    if [[ "$SKIP_HEALTH" -eq 0 ]]; then
      echo "  [CHECK] Barbatos staging endpoint ${TARGET_URL}: $(probe_endpoint "$TARGET_URL")"
      if [[ "$DRY_RUN" -eq 0 ]]; then
        wait_for_engine "$TARGET_URL" "barbatos" 10
      fi
    fi
  elif [[ "$MODE" == "barbatos-prod" ]]; then
    PROD_BIND="$(extract_bind_addr "$PROD_URL")"
    if [[ ! -f "$BARBATOS_UNIT_DEST" ]]; then
      run_or_plan mkdir -p "$SYSTEMD_USER_DIR"
      run_or_plan cp "$UNIT_TEMPLATE" "$BARBATOS_UNIT_DEST"
    fi
    run_or_plan mkdir -p "$BARBATOS_DROPIN_DIR"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      printf '  [DRY-RUN] write %s -> [Service]\\nEnvironment=BARBATOS_BIND=%s\\n\n' "$BARBATOS_DROPIN_FILE" "$PROD_BIND"
    else
      printf '[Service]\nEnvironment=BARBATOS_BIND=%s\n' "$PROD_BIND" > "$BARBATOS_DROPIN_FILE"
      echo "  [EXEC] wrote $BARBATOS_DROPIN_FILE (BARBATOS_BIND=${PROD_BIND})"
    fi
    run_or_plan systemctl --user stop basalt-door-8010.service inkling-basalt-pinned.service
    run_or_plan systemctl --user daemon-reload
    run_or_plan systemctl --user restart barbatos.service
    if [[ "$DRY_RUN" -eq 0 && "$SKIP_HEALTH" -eq 0 ]]; then
      if ! wait_for_engine "$TARGET_URL" "barbatos" 60; then
        echo "ERROR: Barbatos failed health check on ${TARGET_URL}; rolling back to Basalt!" >&2
        systemctl --user stop barbatos.service || true
        rm -f "$BARBATOS_DROPIN_FILE"
        systemctl --user daemon-reload || true
        systemctl --user start inkling-basalt-pinned.service basalt-door-8010.service || true
        exit 1
      fi
    else
      echo "  [DRY-RUN] wait for ${TARGET_URL%/v1}/v1/health (engine=barbatos; rollback to Basalt on failure)"
    fi
  elif [[ "$MODE" == "basalt-rollback" ]]; then
    run_or_plan systemctl --user stop barbatos.service
    if [[ -f "$BARBATOS_DROPIN_FILE" || "$DRY_RUN" -eq 1 ]]; then
      run_or_plan rm -f "$BARBATOS_DROPIN_FILE"
    fi
    run_or_plan systemctl --user daemon-reload
    run_or_plan systemctl --user start inkling-basalt-pinned.service basalt-door-8010.service
    if [[ "$DRY_RUN" -eq 0 && "$SKIP_HEALTH" -eq 0 ]]; then
      wait_for_engine "$TARGET_URL" "basalt" 90
    else
      echo "  [DRY-RUN] wait for ${TARGET_URL%/v1}/v1/status (loaded=true)"
    fi
  fi
fi

# Step 2: Atomic config update with timestamped backup
echo ""
echo "--- Planned config update ---"
BACKUP_PATH="${MODESTY_CONFIG}.bak.$(date -u +%Y%m%d-%H%M%S)"
if cmp -s "$MODESTY_CONFIG" "$TMP_CFG"; then
  echo "  [SKIP] ${MODESTY_CONFIG} already uses base_url = \"${TARGET_URL}\""
else
  run_or_plan cp -p "$MODESTY_CONFIG" "$BACKUP_PATH"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [DRY-RUN] atomically install updated ${MODESTY_CONFIG}"
  else
    TMP_INPLACE="$(umask 077 && mktemp "${TARGET_DIR}/.modesty-config.new.XXXXXX")"
    cp "$TMP_CFG" "$TMP_INPLACE"
    chmod --reference="$MODESTY_CONFIG" "$TMP_INPLACE" 2>/dev/null || true
    mv -f "$TMP_INPLACE" "$MODESTY_CONFIG"
    TMP_INPLACE=""
    echo "  [EXEC] updated ${MODESTY_CONFIG} (backup: ${BACKUP_PATH})"
  fi
fi

# Step 3: Restart Modesty to pick up the new base_url
if [[ "$NO_RESTART" -eq 0 ]]; then
  echo ""
  echo "--- Planned Modesty reload ---"
  run_or_plan systemctl --user restart modesty.service
  if [[ "$DRY_RUN" -eq 0 && "$SKIP_HEALTH" -eq 0 ]]; then
    sleep 2
    if curl -sf "$MODESTY_HEALTH_URL" >/dev/null 2>&1; then
      echo "  [health] OK: Modesty healthy at ${MODESTY_HEALTH_URL}"
    else
      echo "  [WARN] Modesty health probe did not respond at ${MODESTY_HEALTH_URL} yet" >&2
    fi
  else
    echo "  [DRY-RUN] probe ${MODESTY_HEALTH_URL}"
  fi
fi

echo ""
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Dry-run complete — zero changes made. Re-run with --apply to execute."
else
  echo "Cutover complete: mode=${MODE}, base_url=${TARGET_URL}."
fi
