#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "$0")/../../.." && pwd)"
prefill_port="${PREFILL_PORT:-9001}"
bootstrap_port="${VLLM_MOONCAKE_BOOTSTRAP_PORT:-9998}"
prefill_bootstrap_host="${PREFILL_BOOTSTRAP_HOST:-10.230.0.107}"
decode_host="${DECODE_HOST:-10.230.0.103}"
decode_port="${DECODE_PORT:-9000}"

cd "$repo_dir"
export OPENAI_API_KEY_FILE=/home/aaron/.config/vllm/openai_api_keys
exec .venv/bin/python \
  examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py \
  --host "${PROXY_HOST:-0.0.0.0}" \
  --port "${PROXY_PORT:-9002}" \
  --prefill "http://127.0.0.1:${prefill_port}" "$bootstrap_port" \
  --prefill-bootstrap-host "$prefill_bootstrap_host" \
  --decode "http://${decode_host}:${decode_port}"
