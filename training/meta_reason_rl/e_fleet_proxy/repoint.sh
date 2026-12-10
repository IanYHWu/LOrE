#!/usr/bin/env bash
# Repoint ONE E-fleet slot at a new upstream, or drop it — with NO run/proxy restart
# (proxy.py re-reads the file per request). Use this to add/swap a node into a slot, or
# to drop a flapping one by black-holing it (503 -> fleet breaker trips + KEEPS it out).
#
# Usage:
#   ./repoint.sh <slot_index> https://<host>/v1/chat/completions   # point slot at a node
#   ./repoint.sh <slot_index> BLACKHOLE                            # drop the slot
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_PORT="${BASE_PORT:-8020}"
SLOT="${1:?usage: repoint.sh <slot_index> <url|BLACKHOLE>}"
NEW="${2:?usage: repoint.sh <slot_index> <url|BLACKHOLE>}"
ufile="$HERE/upstream_${SLOT}.txt"
port=$((BASE_PORT + SLOT))

if [ "$NEW" != "BLACKHOLE" ]; then
  case "$NEW" in
    http://*|https://*) ;;
    *) echo "ERROR: url must start with http(s):// or be the literal BLACKHOLE" >&2; exit 1 ;;
  esac
  # Sanity-check the new upstream answers BEFORE cutting the slot over (non-fatal).
  E_MODEL="${E_MODEL_NAME:-LOrE-MidT-9B}"
  code=$(curl -sS -m30 -o /dev/null -w '%{http_code}' -X POST "$NEW" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"${E_MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"max_tokens\":1}" 2>/dev/null || echo 000)
  echo "new upstream probe: HTTP $code"
  [ "$code" = "200" ] || echo "WARNING: upstream not 200 (got $code) — writing anyway; verify the tunnel is up."
fi

printf '%s\n' "$NEW" > "$ufile"
echo "slot $SLOT upstream now: $(cat "$ufile")"
echo "slot $SLOT (:$port) healthz: $(curl -sS -m5 http://127.0.0.1:${port}/healthz 2>/dev/null || echo '(proxy not responding!)')"
