#!/usr/bin/env bash
# start_decode.sh — Decode on gpu-107 (10.230.0.107)
# Landing: --data-parallel-size 2 --tensor-parallel-size 4 --enable-expert-parallel
# Engram: GPU-resident (cpu_offload=false). No disk_offload_dir.
# Starts from current proven Decode flags (seqs/util/Mooncake/FI-AR=0).
# Does NOT carry phase-timer or profiler.
# Refuses if :9000 is already listening (live Decode was pid 1069024 as of 2026-12-01).
# This script never kills or restarts a process. Aaron must stop the live Decode first.
set -euo pipefail

# ====== edit if needed ======
REPO="${REPO:-/home/aaron/src/vllm}"
# 107 path is NOT the same as 109.
MODEL="${MODEL:-/data/aaron/models/nvidia--DeepSeek-V4.1-Flash-1017-NVFP4}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash-1017-NVFP4}"
DECODE_IP="${DECODE_IP:-10.230.0.107}"
DECODE_HOST="${DECODE_HOST:-127.0.0.1}"
DECODE_PORT="${DECODE_PORT:-9000}"
LOG_DIR="${LOG_DIR:-/home/aaron/pd/logs}"
MOONCAKE_DEVICE="${MOONCAKE_DEVICE:-mlx5_0}"
# VLLM_USE_V2_MODEL_RUNNER stays unset.
# VLLM_SERVER_DEV_MODE enables /reset_prefix_cache. Authorized 2026-12-01.
export VLLM_SERVER_DEV_MODE=1
# Torch profiler output. /start_profile cannot choose the directory.
export VLLM_TORCH_PROFILER_DIR=/home/aaron/pd/bench/official-ardelva-bench-20261201/results/custom-3k1k-c32-realtext-noshare-profile-20261201-142755/profiler
mkdir -p "$VLLM_TORCH_PROFILER_DIR"
PROFILER_CFG='{"profiler":"torch","torch_profiler_dir":"/home/aaron/pd/bench/official-ardelva-bench-20261201/results/custom-3k1k-c32-realtext-noshare-profile-20261201-142755/profiler","torch_profiler_with_stack":false,"torch_profiler_activities":["CUDA"],"ignore_frontend":true,"torch_profiler_record_shapes":false,"torch_profiler_with_memory":false}'
# ============================

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Usage: bash start_decode.sh
  Run on gpu-107 (10.230.0.107). Starts DP2xTP4+EP8 Decode on 127.0.0.1:9000.
  Exits if :9000 is already listening. Never kills the live Decode.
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

if port_in_use "$DECODE_PORT"; then
  echo "ERROR: :$DECODE_PORT is already listening (likely the live Decode)." >&2
  echo "This script will not stop it. After Aaron confirms, stop the live process first, then rerun." >&2
  exit 3
fi

if [[ ! -d "$REPO" ]]; then
  echo "ERROR: REPO not found: $REPO" >&2
  exit 2
fi
if [[ ! -e "$MODEL" ]]; then
  echo "ERROR: MODEL not found: $MODEL" >&2
  echo "On 107 the path is /data/aaron/models/nvidia--DeepSeek-V4.1-Flash-1017-NVFP4" >&2
  exit 2
fi

cd "$REPO"
export PATH="$REPO/.venv/bin:$HOME/.local/bin:/usr/local/cuda/bin:${PATH:-}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export LD_LIBRARY_PATH="$REPO/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export VLLM_HOST_IP="$DECODE_IP"
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0
export NCCL_PROTO=Simple
export NCCL_ALGO=Ring,Tree
export NCCL_P2P_LEVEL=SYS
export NCCL_BUFFSIZE=8388608
export VLLM_ALLREDUCE_USE_FLASHINFER=0
# EP owns each expert fully (MoE tp_size=1). Do not also cut it by attention TP.
export VLLM_EXPERT_TP_SLICE=0

# GPU-resident Engram: cpu_offload defaults to true in this tree — must set false.
# Omit disk_offload_dir and unset any leftover env.
unset VLLM_ENGRAM_DISK_OFFLOAD_DIR
unset VLLM_ENGRAM_DISK_PREFETCH
unset VLLM_PHASE_TIMER_DIR
unset MC_FORCE_TCP
ENGRAM_CFG='{"cpu_offload":false}'

mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/vllm-decode-dp2tp4ep8-$(date +%Y%m%d-%H%M%S).log"
echo "$LOG" > /tmp/vllm-decode-dp2tp4ep8.logpath
{
  echo "=== start_decode.sh $(date +%Y-%m-%dT%H:%M:%S%z) ==="
  echo "REPO=$REPO MODEL=$MODEL"
  git -C "$REPO" status -sb --untracked-files=no 2>/dev/null || true
  echo "ENGRAM_CFG=$ENGRAM_CFG"
} >> "$LOG"

# --language-model-only stays. dsv41_encoder_only_prefill=false on both Prefill and Decode.
# --numa-bind exists (unrun here with DP2xTP4). Do not process-wide membind: ranks span both NUMA nodes.
# Memory fit of NVFP4 weights + GPU Engram + KV at util 0.90 / max-num-seqs 64 is unrun.
exec .venv/bin/python .venv/bin/vllm serve "$MODEL" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host "$DECODE_HOST" --port "$DECODE_PORT" \
  --data-parallel-size 2 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --numa-bind \
  --numa-bind-nodes 0 0 0 0 1 1 1 1 \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --language-model-only \
  --engram-config "$ENGRAM_CFG" \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --max-cudagraph-capture-size 1536 \
  --attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' \
  --max-model-len 131072 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.95 \
  --kv-cache-dtype fp8 --block-size 64 \
  --swa-bounded-replay \
  --disable-custom-all-reduce \
  --kernel-config '{"enable_flashinfer_autotune":true}' \
  --kv-transfer-config "{\"kv_connector\":\"MooncakeConnector\",\"kv_role\":\"kv_consumer\",\"kv_load_failure_policy\":\"fail\",\"kv_buffer_device\":\"cuda\",\"kv_connector_extra_config\":{\"mooncake_protocol\":\"rdma\",\"device_name\":\"${MOONCAKE_DEVICE}\"},\"dsv41_encoder_only_prefill\":true}" \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
  --override-generation-config '{"temperature":0.0}' \
  --profiler-config "$PROFILER_CFG" \
  >> "$LOG" 2>&1
