#!/bin/bash
# One resume of the same formal outdir. Only the Python script is the cohort wrapper.
# Official ardelva_bench.py is loaded by the wrapper and is not modified.
set -euo pipefail
STAMP=${1:?stamp}
OFFICIAL=/home/aaron/pd/bench/tp4dp2ep8/ardelva_bench.py
WRAPPER=/home/aaron/pd/bench/tp4dp2ep8/cohort_full_budget.py
EXPECTED=e4600622d96f277b7d1effc51f5fce4cb8437d9b0373cc9507c9078c5ad88612
OUT=/home/aaron/pd/bench/tp4dp2ep8/results/formal-t414u-20261208-093035
LOG=/home/aaron/pd/logs/bench-formal-t414u-resume-${STAMP}.log
mkdir -p /home/aaron/pd/logs
exec > >(tee -a "$LOG") 2>&1
echo "START $(date "+%F %T %Z")"
echo "OUT $OUT"
echo "LOG $LOG"
echo "RESUME 1"
echo "WRAPPER $WRAPPER"
OFF=$(sha256sum "$OFFICIAL" | awk "{print \$1}")
echo "official_sha $OFF"
test "$OFF" = "$EXPECTED"
test -f "$WRAPPER"
test -d "$OUT"
test -f "$OUT/report.json"
D=$(curl -s -o /dev/null -w "%{http_code}" --max-time 8 http://127.0.0.1:9000/health)
P=$(curl -s -o /dev/null -w "%{http_code}" --max-time 8 http://10.230.0.109:9001/health)
X=$(curl -s -o /dev/null -w "%{http_code}" --max-time 8 http://127.0.0.1:9002/openapi.json)
echo "DECODE_HEALTH $D"
echo "PREFILL_HEALTH $P"
echo "PROXY_OPENAPI $X"
test "$D" = "200"
test "$P" = "200"
test "$X" = "200"
cd /home/aaron/pd/bench/tp4dp2ep8
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
export OPENAI_API_KEY="$(head -n 1 /home/aaron/.config/vllm/openai_api_keys)"
exec /home/aaron/pd/.venv-sglang/bin/python3 -u "$WRAPPER" \
  --profile formal \
  --resume \
  --base-url http://127.0.0.1:9002 \
  --model DeepSeek-V4.1-Flash-1017-NVFP4 \
  --tokenizer /data/aaron/models/nvidia--DeepSeek-V4.1-Flash-1017-NVFP4 \
  --realtext /home/aaron/pd/bench/official-ardelva-bench-20261201/data/realtext-official \
  --coding-dataset hf:/home/aaron/pd/bench/official-ardelva-bench-20261201/data/snapshots/InstructCoder \
  --edit-dataset hf:/home/aaron/pd/bench/official-ardelva-bench-20261201/data/snapshots/edit_10k_char \
  --sharegpt-path /home/aaron/pd/bench/official-ardelva-bench-20261201/data/ShareGPT_V3_nonempty_prompt.json \
  --custom-path /home/aaron/bench/fixtures/custom/agent_traces.jsonl \
  --code-model-preset deepseek-v41 \
  --code-output-tokens 32768 \
  --vllm /home/aaron/src/vllm/.venv/bin/vllm \
  --request-timeout 600 \
  --max-concurrency 192 \
  --server-config "t414u official ardelva-capacity-v3 formal after Prefill BMC reboot and same-stack restart; live DP2xTP4+EP8; reset-retry client e4600622 480s; max-concurrency 192; no post; not a baseline" \
  --out "$OUT"
