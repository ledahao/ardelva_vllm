#!/usr/bin/env bash
# start_prefill.sh — Prefill on gpu-109 (10.230.0.109)
# Native landing: one process, --data-parallel-size 2 --tensor-parallel-size 4 --enable-expert-parallel
# Engram: CPU offload, dp_shared_memory=true (explicit; otherwise auto-true when DP>1).
# Do not start this until Aaron confirms. Refuses if :9001 or :9003 is already listening.
# Does not kill or restart any process.
set -euo pipefail

# ====== edit if needed ======
REPO="${REPO:-/home/aaron/src/vllm}"
# 109 path is NOT the same as 107. The 107 path does not exist on this host.
MODEL="${MODEL:-/data/models/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash-1017-NVFP4}"
PREFILL_IP="${PREFILL_IP:-10.230.0.109}"
PREFILL_HOST="${PREFILL_HOST:-0.0.0.0}"
PREFILL_PORT="${PREFILL_PORT:-9001}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-9998}"
LOG_DIR="${LOG_DIR:-/home/aaron/pd/logs}"
# Mooncake device: proven first port (200Gb, NUMA0). Dual-port is later tuning.
MOONCAKE_DEVICE="${MOONCAKE_DEVICE:-rocep37s0f0}"
# Tree risk: last Prefill used this REPO, which has extra uncommitted diffs
# (kv_transfer.py, parallel_state.py, distributed/utils.py) vs the 107 running tree.
# Confirm the tree with Aaron before the first start. Do not silently switch.
# ============================

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Usage: bash start_prefill.sh
  Run on gpu-109 (management IP 10.230.0.109). Hostname may be "user", not s109.
  Starts one native DP2xTP4+EP8 Prefill on :9001 (bootstrap :9998).
  Exits without starting if :9001 or :9003 is already in use.
  Two-process fallback: start_prefill_fallback_tp4x2.sh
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

# Refuse to start if either historical Prefill port is live.
for p in "$PREFILL_PORT" 9003; do
  if port_in_use "$p"; then
    echo "ERROR: port :$p is already listening. Refusing to start. This script never kills a process." >&2
    exit 3
  fi
done

if [[ ! -d "$REPO" ]]; then
  echo "ERROR: REPO not found: $REPO" >&2
  exit 2
fi
if [[ ! -e "$MODEL" ]]; then
  echo "ERROR: MODEL not found: $MODEL" >&2
  echo "On 109 the path is /data/models/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4 (the 107 path does not exist here)." >&2
  exit 2
fi

cd "$REPO"
export PATH="$REPO/.venv/bin:$HOME/.local/bin:/usr/local/cuda/bin:${PATH:-}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [[ -d "$REPO/.venv/lib/python3.12/site-packages/nvidia/cu13/include" ]]; then
  export CPLUS_INCLUDE_PATH="$REPO/.venv/lib/python3.12/site-packages/nvidia/cu13/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
fi
export LD_LIBRARY_PATH="$REPO/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}"
export MAX_JOBS="${MAX_JOBS:-2}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
# Let same-user nsys inject CUDA tracing. Must be set before process start.
export CUDA_INJECTION_SHM_ALLOWED=TRUE
export VLLM_HOST_IP="$PREFILL_IP"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_SERVER_DEV_MODE="${VLLM_SERVER_DEV_MODE:-1}"
export VLLM_MOONCAKE_BOOTSTRAP_PORT="$BOOTSTRAP_PORT"
export MC_GID_INDEX="${MC_GID_INDEX:-3}"
export VLLM_ENABLE_GEMM_RS=0
# EP owns each expert fully (MoE tp_size=1). Do not also cut it by attention TP.
export VLLM_EXPERT_TP_SLICE=0
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0
export NCCL_PROTO=Simple
export NCCL_ALGO=Ring,Tree
export NCCL_P2P_LEVEL=SYS
export NCCL_BUFFSIZE=8388608
export NCCL_CUMEM_HOST_ENABLE=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:False,pinned_max_round_threshold_mb:128,pinned_max_cached_size_mb:128}"
export PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_ALLOC_CONF"

# Keep last Prefill practice: no disk Engram, no leftover PP/TCP overrides.
unset VLLM_PP_LAYER_PARTITION
unset VLLM_DSV41_ENCODER_PP_PARTITION
unset VLLM_ENGRAM_DISK_OFFLOAD_DIR
unset VLLM_ENGRAM_DISK_PREFETCH
unset MC_FORCE_TCP
# Do not carry diagnostic phase-timer / profiler into this topology.
unset VLLM_PHASE_TIMER_DIR

# Engram CPU offload for native DP2. Be explicit:
# if dp_shared_memory is left unset, this tree auto-sets it true when DP>1
# and there is no disk/thp. Current two-process Prefill forced false (cannot share).
# embedding_across_dp stays false (tree default; reference true is later tuning).
ENGRAM_CFG='{"cpu_offload":true,"dp_shared_memory":true,"embedding_across_dp":false,"use_thp":false}'

mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/vllm-prefill-dp2tp4ep8-$(date +%Y%m%d-%H%M%S).log"
echo "$LOG" > /tmp/vllm-prefill-dp2tp4ep8.logpath
{
  echo "=== start_prefill.sh $(date +%Y-%m-%dT%H:%M:%S%z) ==="
  echo "REPO=$REPO"
  echo "MODEL=$MODEL"
  echo "git=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown) (dirty status below)"
  git -C "$REPO" status -sb --untracked-files=no 2>/dev/null || true
  echo "ENGRAM_CFG=$ENGRAM_CFG"
} >> "$LOG"

# One process spans GPU0-7 / both NUMA nodes: do NOT numactl-membind the whole process.
# --numa-bind exists in this tree (unrun on this cluster with DP2xTP4).
# Flags exist; EP group size is TPxPCPxDP = 8 by config arithmetic (unrun).
# Encoder boundary is hardcoded to L20; no layer-range CLI.
exec .venv/bin/vllm serve "$MODEL" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host "$PREFILL_HOST" --port "$PREFILL_PORT" \
  --data-parallel-size 2 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --pipeline-parallel-size 1 \
  --numa-bind \
  --numa-bind-nodes 0 0 0 0 1 1 1 1 \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --language-model-only \
  --engram-config "$ENGRAM_CFG" \
  --compilation-config '{"cudagraph_mode":"PIECEWISE"}' \
  --attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' \
  --max-model-len 1048576 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 12288 \
  --gpu-memory-utilization 0.90 \
  --kv-cache-dtype fp8 --block-size 64 \
  --swa-bounded-replay --enable-prefix-caching \
  --disable-custom-all-reduce --no-async-scheduling \
  --kernel-config '{"enable_flashinfer_autotune":false}' \
  --kv-transfer-config "{\"kv_connector\":\"MooncakeConnector\",\"kv_role\":\"kv_producer\",\"kv_load_failure_policy\":\"fail\",\"kv_buffer_device\":\"cuda\",\"kv_connector_extra_config\":{\"mooncake_protocol\":\"rdma\",\"device_name\":\"${MOONCAKE_DEVICE}\"},\"dsv41_encoder_only_prefill\":true}" \
  >> "$LOG" 2>&1
