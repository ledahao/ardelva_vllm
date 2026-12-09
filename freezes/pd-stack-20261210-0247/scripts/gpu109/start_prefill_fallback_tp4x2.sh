#!/usr/bin/env bash
# start_prefill_fallback_tp4x2.sh — only if native DP2xTP4+EP8 cannot start
# Two independent TP4xDP1 processes (today's proven Prefill shape).
# This is NOT EP8: each replica has no --enable-expert-parallel, EP group is not 8.
# Engram: cpu_offload=true, dp_shared_memory=false (explicit, same as last Prefill).
# Starts nothing if :9001 or :9003 is already listening. Never kills a process.
set -euo pipefail

REPO="${REPO:-/home/aaron/src/vllm}"
MODEL="${MODEL:-/data/models/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4}"
LAUNCH="${LAUNCH:-/home/aaron/pd/launch_prefill_tp4_numa.sh}"

echo "FALLBACK: two TP4 processes, not native TP4DP2EP8."
echo "Confirm tree at $REPO (109 may have extra dirty diffs vs 107)."
echo "Expected helper script: $LAUNCH"

if [[ ! -x "$LAUNCH" ]]; then
  echo "ERROR: $LAUNCH is not executable. Last known usage:" >&2
  echo "  tmux new-session -d -s prefill-tp4-numa0 \"bash $LAUNCH 0 0,1,2,3 9001 9998 numa0\"" >&2
  echo "  tmux new-session -d -s prefill-tp4-numa1 \"bash $LAUNCH 1 4,5,6,7 9003 9999 numa1\"" >&2
  exit 2
fi

port_in_use() {
  local p="$1"
  ss -ltn 2>/dev/null | awk -v p=":${p}" '$4 ~ p"$" {found=1} END{exit !found}'
}
for p in 9001 9003; do
  if port_in_use "$p"; then
    echo "ERROR: port :$p is already listening. Refusing to start." >&2
    exit 3
  fi
done

tmux new-session -d -s prefill-tp4-numa0 "bash $LAUNCH 0 0,1,2,3 9001 9998 numa0"
tmux new-session -d -s prefill-tp4-numa1 "bash $LAUNCH 1 4,5,6,7 9003 9999 numa1"
echo "Started tmux prefill-tp4-numa0 (:9001 / boot 9998) and prefill-tp4-numa1 (:9003 / boot 9999)."
echo "Proxy must use TWO --prefill URLs. See start_proxy.sh PROXY_MODE=two."
