#!/usr/bin/env bash
# Start the E-FLEET proxy layer: NUM_SLOTS streaming proxies on ports
# BASE_PORT .. BASE_PORT+N-1, one per NODE, each forwarding to the URL in its
# upstream_<i>.txt (or returning 503 if that file says BLACKHOLE). Idempotent per
# slot — skips a port already listening, so re-running it after a proxy dies
# restarts only that one.
#
# The proxy is pure hot-swap plumbing: engine-level balancing is the router's job
# (MultiEndpointEClient least-connections; see docs/multi_endpoint_external_e.md).
# Point the fleet's endpoints at these slots with dp_size = the node's DP degree.
#
# Seed a slot's upstream either by pre-writing upstream_<i>.txt (repoint.sh) or via
# a SLOT<i>_UPSTREAM env var on first start; unset slots default to BLACKHOLE (spare).
#
# Env: NUM_SLOTS(4) BASE_PORT(8020) PROXY_PYTHON(python3)
#      PROXY_TIMEOUT_S(3600) PROXY_SOCK_READ_S(240)  SLOT0_UPSTREAM ... SLOT3_UPSTREAM
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PROXY_PYTHON:-python3}"
NUM_SLOTS="${NUM_SLOTS:-4}"
BASE_PORT="${BASE_PORT:-8020}"

for i in $(seq 0 $((NUM_SLOTS - 1))); do
  port=$((BASE_PORT + i))
  ufile="$HERE/upstream_${i}.txt"
  if [ ! -f "$ufile" ]; then
    varname="SLOT${i}_UPSTREAM"
    printf '%s\n' "${!varname:-BLACKHOLE}" > "$ufile"
  fi
  if ss -ltn 2>/dev/null | grep -q ":${port} "; then
    echo "slot $i: port $port already listening — skipping"
    continue
  fi
  PROXY_PORT="$port" UPSTREAM_FILE="$ufile" \
    PROXY_TIMEOUT_S="${PROXY_TIMEOUT_S:-3600}" PROXY_SOCK_READ_S="${PROXY_SOCK_READ_S:-240}" \
    setsid nohup "$PY" "$HERE/proxy.py" >>"$HERE/proxy_${i}.log" 2>&1 < /dev/null &
  echo "slot $i: started proxy (pid $!) on 127.0.0.1:${port} -> $(cat "$ufile")"
done
sleep 2
echo "--- health ---"
for i in $(seq 0 $((NUM_SLOTS - 1))); do
  port=$((BASE_PORT + i))
  echo "slot $i (:$port): $(curl -sS -m5 http://127.0.0.1:${port}/healthz 2>/dev/null || echo 'NOT UP')"
done
