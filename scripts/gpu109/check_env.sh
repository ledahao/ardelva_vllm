#!/usr/bin/env bash
# check_env.sh — read-only environment check for the TP4DP2EP8 landing.
# Run on gpu-107 and gpu-109 (109 hostname may be "user"; detect by IP).
# Never starts, stops, or writes to a running service.
set -u

echo "================ 0. Host / time (Asia/Shanghai) ================"
date '+%Y-%m-%d %H:%M:%S %Z'
echo "hostname=$(hostname) user=$(id -un)"
ip -4 -o addr show 2>/dev/null | awk '{print $2,$4}'
echo

# Identify role by management IP
ROLE="unknown"
if ip -4 -o addr show 2>/dev/null | grep -q '10.230.0.107/'; then
  ROLE="decode-107"
  EXPECT_MODEL="/data/aaron/models/nvidia--DeepSeek-V4.1-Flash-1017-NVFP4"
elif ip -4 -o addr show 2>/dev/null | grep -q '10.230.0.109/'; then
  ROLE="prefill-109"
  EXPECT_MODEL="/data/models/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4"
else
  EXPECT_MODEL=""
  echo "[WARN] management IP is neither 10.230.0.107 nor 10.230.0.109"
fi
echo "detected role: $ROLE"
echo

echo "================ 1. GPU & NUMA ================"
nvidia-smi -L 2>/dev/null || echo "[WARN] nvidia-smi not available"
echo
nvidia-smi topo -m 2>/dev/null || true
echo
if command -v numactl >/dev/null 2>&1; then
  numactl --hardware | grep -E "available|node [01] (cpus|size|free)" || numactl --hardware
else
  echo "[WARN] numactl not installed"
fi
echo

echo "================ 2. Host memory ================"
free -h
echo
if command -v numastat >/dev/null 2>&1; then
  numastat -m 2>/dev/null | grep -E 'Node|MemFree|MemUsed|Swap' || true
fi
echo

echo "================ 3. NICs (RDMA / RoCE) ================"
ibdev2netdev 2>/dev/null || true
for dev in /sys/class/infiniband/*; do
  [ -d "$dev" ] || continue
  name=$(basename "$dev")
  numa=$(cat "$dev/device/numa_node" 2>/dev/null || echo NA)
  link=$(cat "$dev/ports/1/state" 2>/dev/null || echo NA)
  rate=$(cat "$dev/ports/1/rate" 2>/dev/null || echo NA)
  echo "  $name -> NUMA=$numa | State=$link | Rate=$rate"
done
echo "Expected: 107 mlx5_0/mlx5_1 200Gb NUMA0; 109 rocep37s0f0/rocep37s0f1 200Gb NUMA0."
echo "Landing keeps the proven first port (mlx5_0 / rocep37s0f0). GPU4-7 are SYS to both NICs."
echo

echo "================ 4. ACS / Relaxed Ordering (informational) ================"
# 2026-12-01 inventory: lspci -vv without root returned 0 matching rows — inconclusive.
if command -v lspci >/dev/null 2>&1; then
  acs=$(lspci -vv 2>/dev/null | grep -c -E 'ACSCtl|Access Control Services' || true)
  ro=$(lspci -vv 2>/dev/null | grep -c -E 'RlxdOrd|Relaxed Ordering' || true)
  echo "  ACS-related lines: $acs ; Relaxed-Ordering-related lines: $ro"
  echo "  0 rows is inconclusive (same as 2026-12-01 inventory), not a confirmed ACS-off or RlxdOrd+."
else
  echo "  lspci not available"
fi
echo

echo "================ 5. Listening ports (read-only) ================"
ss -ltnp 2>/dev/null | grep -E ':9000|:9001|:9002|:9003|:9998|:9999' || ss -ltn 2>/dev/null | grep -E ':9000|:9001|:9002|:9003|:9998|:9999' || echo "  (no 9000-9003 / 9998-9999 listeners, or ss failed)"
echo "  Decode/proxy health (local only; 404 on proxy /health is expected):"
for url in http://127.0.0.1:9000/health http://127.0.0.1:9002/health http://127.0.0.1:9002/v1/models http://127.0.0.1:9001/health http://127.0.0.1:9003/health; do
  code=$(curl -sS -m 3 -o /dev/null -w '%{http_code}' "$url" 2>/dev/null || echo err)
  echo "    $url -> $code"
done
echo

echo "================ 6. Model path ================"
if [[ -n "$EXPECT_MODEL" ]]; then
  if [[ -e "$EXPECT_MODEL" ]]; then
    echo "  [OK] $EXPECT_MODEL"
    ls -ld "$EXPECT_MODEL"
  else
    echo "  [MISSING] $EXPECT_MODEL"
  fi
  # Cross-check the other host's path must not be assumed
  other=""
  if [[ "$ROLE" == "decode-107" ]]; then
    other="/data/models/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4"
  elif [[ "$ROLE" == "prefill-109" ]]; then
    other="/data/aaron/models/nvidia--DeepSeek-V4.1-Flash-1017-NVFP4"
  fi
  if [[ -n "$other" ]]; then
    if [[ -e "$other" ]]; then
      echo "  [INFO] the other host's path also exists here: $other"
    else
      echo "  [INFO] the other host's path does not exist here (expected on 109 for the 107 path): $other"
    fi
  fi
else
  echo "  [WARN] unknown host, not checking a default model path"
fi
echo

echo "================ 7. vLLM tree / version / flags (read-only) ================"
REPO="${REPO:-/home/aaron/src/vllm}"
if [[ -d "$REPO" ]]; then
  echo "REPO=$REPO"
  git -C "$REPO" rev-parse --short HEAD 2>/dev/null || true
  git -C "$REPO" branch --show-current 2>/dev/null || true
  git -C "$REPO" status -sb --untracked-files=no 2>/dev/null || true
  echo "--- dirty files (no more than 40) ---"
  git -C "$REPO" status --porcelain --untracked-files=no 2>/dev/null | head -40
  if [[ "$ROLE" == "prefill-109" ]]; then
    echo "[RISK] last Prefill used this 109 tree. Inventory 2026-12-01: extra uncommitted diffs vs 107 running tree in kv_transfer.py, parallel_state.py, distributed/utils.py."
    echo "       Do not silently pick a tree. Confirm with Aaron before the first Prefill start."
  fi
  if [[ "$ROLE" == "decode-107" ]]; then
    echo "[INFO] 107 running tree was dirty in engram.py, mooncake_connector.py, mooncake_connector_proxy.py, plus a live uncommitted phase-timer patch. New scripts do not carry the phase-timer/profiler."
  fi
  VENV_PY="$REPO/.venv/bin/python"
  if [[ -x "$VENV_PY" ]]; then
    "$VENV_PY" - <<'PY'
import importlib, inspect, sys
try:
    import vllm
    print("vLLM version:", getattr(vllm, "__version__", "unknown"))
except Exception as e:
    print("[WARN] cannot import vllm:", e)
    sys.exit(0)
# MXFP4 Engram: local commit 81483a299, not upstream merge 3ec1b24 / #61530
try:
    from vllm.model_executor.layers import engram
    src = inspect.getsource(engram)
    print("Engram mxfp4 in source:", "mxfp4" in src.lower())
except Exception as e:
    print("[WARN] engram module:", e)
PY
    echo "--- CLI flags (existence only) ---"
    "$REPO/.venv/bin/vllm" serve --help 2>/dev/null | grep -E -- '--data-parallel-size|--tensor-parallel-size|--enable-expert-parallel|--numa-bind|--engram-config|--language-model-only|--kv-transfer-config|--max-cudagraph-capture-size' || echo "[WARN] could not grep vllm serve --help"
  else
    echo "[WARN] $VENV_PY not found"
  fi
else
  echo "[WARN] REPO not found: $REPO"
fi
echo

echo "================ 8. vllm-router / Nixl (not the landing path) ================"
if command -v vllm-router >/dev/null 2>&1; then
  echo "  vllm-router is on PATH: $(command -v vllm-router)"
else
  echo "  vllm-router: not on PATH (inventory 2026-12-01: not installed on 107 or 109)"
fi
if [[ -x "$REPO/.venv/bin/vllm-router" ]]; then
  echo "  found $REPO/.venv/bin/vllm-router"
else
  echo "  not in $REPO/.venv/bin"
fi
echo "  Landing KV path stays MooncakeConnector + mooncake_connector_proxy.py."
echo

echo "================ done (read-only, no service changed) ================"
