# Launch parameters (live at 2026-12-10 02:47 Asia/Shanghai)

Exact argv, one argument per NUL from `/proc/<pid>/cmdline`, is in:

- `live/cmdline-prefill.txt` (PID 18323)
- `live/cmdline-decode.txt` (PID 2617983)
- `live/cmdline-proxy.txt` (PID 3052953)

Allowlisted environ is `live/env-prefill.txt`, `live/env-decode.txt`,
`live/env-proxy.txt`.

Do not start Prefill from the gpu-107 copy of `start_prefill.sh`, and do not
start Decode from the gpu-109 copy of `start_decode.sh`. See
`scripts/WHICH-IS-LIVE.txt`.

## Roles

| Role | Where | Bind | Model path |
| --- | --- | --- | --- |
| Prefill | gpu-109 / 10.230.0.109 | 0.0.0.0:9001 | `/data/models/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` |
| Decode | gpu-107 | 127.0.0.1:9000 | `/data/aaron/models/nvidia--DeepSeek-V4.1-Flash-1017-NVFP4` |
| Proxy | gpu-107 | 127.0.0.1:9002 | none (HTTP router) |

Served model name on both engines: `DeepSeek-V4.1-Flash-1017-NVFP4`.
Working directory of all three processes: `/home/aaron/src/vllm`.
Python: `/home/aaron/src/vllm/.venv/bin/python`.

## Prefill

Start with the live script on gpu-109:

```bash
tmux new-session -d -s prefill bash /home/aaron/pd/deploy-tp4dp2ep8/start_prefill.sh
```

That script is `scripts/gpu109/start_prefill.sh`. The running process matches
this landing (same as 2026-12-02):

- DP2 x TP4 + EP, PP 1, numa-bind nodes `0 0 0 0 1 1 1 1`
- `--max-num-seqs 4 --max-num-batched-tokens 12288 --gpu-memory-utilization 0.90`
- `--max-model-len 1048576`
- `--compilation-config '{"cudagraph_mode":"PIECEWISE"}'`
- no `--speculative-config` (no DSpark)
- `--kernel-config '{"enable_flashinfer_autotune":false}'`
- Engram CPU / side=host:
  `{"cpu_offload":true,"dp_shared_memory":true,"embedding_across_dp":false,"use_thp":false}`
- encoder-only producer: `dsv41_encoder_only_prefill: true`, Mooncake device
  `rocep37s0f0`, kv role `kv_producer`
- `--language-model-only`, mxfp4 indexer, kv fp8, block-size 64, swa-bounded-replay,
  `--enable-prefix-caching`, `--disable-custom-all-reduce`, `--no-async-scheduling`
- env (allowlisted capture): see `live/env-prefill.txt` — includes
  `VLLM_USE_V2_MODEL_RUNNER=1`, `VLLM_ENABLE_GEMM_RS=0`, `VLLM_EXPERT_TP_SLICE=0`,
  `VLLM_MOONCAKE_BOOTSTRAP_PORT=9998`, `VLLM_SERVER_DEV_MODE=1`,
  `VLLM_HOST_IP=10.230.0.109`, `MC_GID_INDEX=3`, NCCL IB-disabled / P2P-enabled
  transport knobs

## Decode

Start with the live script on gpu-107:

```bash
tmux new-session -d -s decode bash /home/aaron/pd/deploy-tp4dp2ep8/start_decode.sh
```

That script is `scripts/gpu107/start_decode.sh`. The running process matches
this landing (same as 2026-12-02):

- DP2 x TP4 + EP, numa-bind nodes `0 0 0 0 1 1 1 1`
- `--max-num-seqs 256 --max-cudagraph-capture-size 1536 --max-num-batched-tokens 4096`
- `--gpu-memory-utilization 0.95 --max-model-len 131072`
- `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`
- greedy DSpark: `--speculative-config '{"method":"dspark","num_speculative_tokens":5}'`
- `--override-generation-config '{"temperature":0.0}'`
- `--kernel-config '{"enable_flashinfer_autotune":true}'`
- Engram GPU / side=gpu: `--engram-config '{"cpu_offload":false}'`
- encoder-only consumer: `dsv41_encoder_only_prefill: true`, Mooncake device
  `mlx5_0`, kv role `kv_consumer`
- `--profiler-config` still points at the 2026-12-01 noshare profile directory
  (exact JSON in `live/cmdline-decode.txt`). Do not POST `/start_profile` as
  part of bringing the server up.
- env: see `live/env-decode.txt`

## Proxy

Live argv:

```bash
cd /home/aaron/src/vllm
/home/aaron/src/vllm/.venv/bin/python -u \
  /home/aaron/src/vllm/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py \
  --host 127.0.0.1 --port 9002 \
  --prefill http://10.230.0.109:9001 9998 \
  --decode http://127.0.0.1:9000
```

`GET /health` on :9002 returns 404. That is expected.
`start_proxy.sh` is the on-disk helper with the same python landing; the live
t414u log name shows this process was started for the 2026-12-08 formal path.
