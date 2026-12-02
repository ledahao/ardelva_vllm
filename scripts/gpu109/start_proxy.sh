#!/usr/bin/env bash
# start_proxy.sh — Mooncake PD proxy on gpu-107 :9002
# Default PROXY_MODE=one  -> native DP2 Prefill, single --prefill URL (port 9001 / boot 9998)
#          PROXY_MODE=two -> fallback two Prefill processes (:9001 9998 and :9003 9999)
# IPs stay 10.230.0.109 / 127.0.0.1:9000. This is not vllm-router (not installed).
# Refuses if :9002 is already listening. Never kills the live proxy (pid 816815 as of 2026-12-01).
set -euo pipefail

# ====== edit if needed ======
REPO="${REPO:-/home/aaron/src/vllm}"
PROXY_HOST="${PROXY_HOST:-127.0.0.1}"
PROXY_PORT="${PROXY_PORT:-9002}"
PREFILL_IP="${PREFILL_IP:-10.230.0.109}"
PREFILL_PORT="${PREFILL_PORT:-9001}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-9998}"
# Fallback second replica only when PROXY_MODE=two
PREFILL_PORT_B="${PREFILL_PORT_B:-9003}"
BOOTSTRAP_PORT_B="${BOOTSTRAP_PORT_B:-9999}"
DECODE_URL="${DECODE_URL:-http://127.0.0.1:9000}"
PROXY_MODE="${PROXY_MODE:-one}"   # one | two
LOG_DIR="${LOG_DIR:-/home/aaron/pd/logs}"
PROXY_PY="${PROXY_PY:-$REPO/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py}"
# Do not use examples/disaggregated/dsv41_encoder_prefill/launch_pd_proxy.sh
# (that wrapper points at a single local prefill and decode 10.230.0.103).
# ============================

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Usage: PROXY_MODE=one|two bash start_proxy.sh
  Run on gpu-107. Default PROXY_MODE=one (native DP2 Prefill).
  Exits if :9002 is already listening. Never kills the live proxy.
USAGE
  exit 0
fi

port_in_use() {
  local p="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -ltn 2>/dev/null | awk -v p=":${p}" '$4 ~ p"$" {found=1} END{exit !found}'
  else
    python3 -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); rc=s.connect_ex(('127.0.0.1', int(sys.argv[1]))); s.close(); sys.exit(0 if rc==0 else 1)" "$p"
  fi
}

if port_in_use "$PROXY_PORT"; then
  echo "ERROR: :$PROXY_PORT is already listening (likely the live Mooncake proxy)." >&2
  echo "This script will not stop it. After Prefill topology is up and Aaron confirms, stop the live proxy first." >&2
  exit 3
fi

if [[ ! -f "$PROXY_PY" ]]; then
  echo "ERROR: proxy script not found: $PROXY_PY" >&2
  exit 2
fi

mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/vllm-pd-proxy-$(date +%Y%m%d-%H%M%S).log"
echo "$LOG" > /tmp/vllm-pd-proxy.logpath

export OPENAI_API_KEY_FILE="${OPENAI_API_KEY_FILE:-$HOME/.config/vllm/openai_api_keys}"
cd "$REPO"

prefill_args=( --prefill "http://${PREFILL_IP}:${PREFILL_PORT}" "$BOOTSTRAP_PORT" )
if [[ "$PROXY_MODE" == "two" ]]; then
  prefill_args+=( --prefill "http://${PREFILL_IP}:${PREFILL_PORT_B}" "$BOOTSTRAP_PORT_B" )
fi

{
  echo "=== start_proxy.sh $(date +%Y-%m-%dT%H:%M:%S%z) mode=$PROXY_MODE ==="
  echo "prefill_args=${prefill_args[*]}"
} >> "$LOG"

# Proxy has no /health route (404 is expected). Check /v1/models instead.
exec numactl --cpunodebind=0 --membind=0 "$REPO/.venv/bin/python" "$PROXY_PY" \
  --host "$PROXY_HOST" \
  --port "$PROXY_PORT" \
  "${prefill_args[@]}" \
  --decode "$DECODE_URL" \
  >> "$LOG" 2>&1
