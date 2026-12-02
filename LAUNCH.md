# Launch parameters (live at 2026-12-02 15:15 Asia/Shanghai)

Exact argv, one argument per NUL from `/proc/<pid>/cmdline`, is in:

- `live/cmdline-prefill.txt` (PID 372587)
- `live/cmdline-decode.txt` (PID 1662628)
- `live/cmdline-proxy.txt` (PID 1667468)

Allowlisted environ is `live/env-prefill.txt`, `live/env-decode.txt`,
`live/env-proxy.txt` (proxy file is empty: no NCCL/VLLM/CUDA/Mooncake vars).

Do not start Prefill from the gpu-107 copy of `start_prefill.sh`, and do not
start Decode from the gpu-109 copy of `start_decode.sh`. See
`scripts/WHICH-IS-LIVE.txt`.

## Roles

| Role | Where | Bind | Model path |
| --- | --- | --- | --- |
| Prefill | gpu-109 / 10.230.0.109 | 0.0.0.0:9001 | `/data/models/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` |
| Decode | gpu-107 / 10.230.0.107 | 127.0.0.1:9000 | `/data/aaron/models/nvidia--DeepSeek-V4.1-Flash-1017-NVFP4` |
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
this landing:

- DP2 x TP4 + EP, PP 1, numa-bind nodes `0 0 0 0 1 1 1 1`
- `--max-num-seqs 4 --max-num-batched-tokens 12288 --gpu-memory-utilization 0.90`
- `--max-model-len 1048576`
- `--compilation-config '{"cudagraph_mode":"PIECEWISE"}'`
- no `--speculative-config` (no DSpark)
- `--kernel-config '{"enable_flashinfer_autotune":false}'`
- Engram CPU: `{"cpu_offload":true,"dp_shared_memory":true,"embedding_across_dp":false,"use_thp":false}`
- encoder-only producer: `dsv41_encoder_only_prefill: true`, Mooncake device `rocep37s0f0`, kv role `kv_producer`
- `--language-model-only`, mxfp4 indexer, kv fp8, block-size 64, swa-bounded-replay,
  `--enable-prefix-caching`, `--disable-custom-all-reduce`, `--no-async-scheduling`
- env: `VLLM_USE_V2_MODEL_RUNNER=1`, `VLLM_ENABLE_GEMM_RS=0`, `VLLM_EXPERT_TP_SLICE=0`,
  `VLLM_MOONCAKE_BOOTSTRAP_PORT=9998`, `VLLM_SERVER_DEV_MODE=1`, `VLLM_HOST_IP=10.230.0.109`,
  `MC_GID_INDEX=3`, `CUDA_INJECTION_SHM_ALLOWED=TRUE`,
  `NCCL_IB_DISABLE=1`, `NCCL_P2P_DISABLE=0`, `NCCL_PROTO=Simple`, `NCCL_ALGO=Ring,Tree`,
  `NCCL_P2P_LEVEL=SYS`, `NCCL_BUFFSIZE=8388608`, `NCCL_CUMEM_HOST_ENABLE=0`

## Decode

Start with the live script on gpu-107:

```bash
tmux new-session -d -s decode bash /home/aaron/pd/deploy-tp4dp2ep8/start_decode.sh
```

That script is `scripts/gpu107/start_decode.sh`. The running process matches
this landing:

- DP2 x TP4 + EP, numa-bind nodes `0 0 0 0 1 1 1 1`
- `--max-num-seqs 256 --max-cudagraph-capture-size 1536 --max-num-batched-tokens 4096`
- `--gpu-memory-utilization 0.95 --max-model-len 131072`
- `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`
- greedy DSpark: `--speculative-config '{"method":"dspark","num_speculative_tokens":5}'`
  (no `draft_sample_method`, no `rejection_sample_method`)
- `--override-generation-config '{"temperature":0.0}'`
- FlashInfer autotune is only inside kernel-config:
  `--kernel-config '{"enable_flashinfer_autotune":true}'`
- Engram GPU: `--engram-config '{"cpu_offload":false}'`
- encoder-only consumer: `dsv41_encoder_only_prefill: true`, Mooncake device `mlx5_0`, kv role `kv_consumer`
- `--language-model-only`, mxfp4 indexer, kv fp8, block-size 64, swa-bounded-replay,
  `--disable-custom-all-reduce`
- env: `VLLM_EXPERT_TP_SLICE=0`, `VLLM_ALLREDUCE_USE_FLASHINFER=0`, `VLLM_SERVER_DEV_MODE=1`,
  `VLLM_HOST_IP=10.230.0.107`, `VLLM_USE_V2_MODEL_RUNNER` unset,
  same four NCCL transport vars as Prefill plus `NCCL_BUFFSIZE=8388608`,
  `NCCL_IB_DISABLE=1`, `NCCL_P2P_DISABLE=0`. No `NCCL_CUMEM_HOST_ENABLE` on Decode.
- `--profiler-config` points at the existing torch profiler directory from the
  2026-12-01 noshare profile run. The exact JSON is in `live/cmdline-decode.txt`.
  Do not POST `/start_profile` as part of bringing the server up.

## Proxy

The live process is one Python process, not `start_proxy.sh`:

```bash
cd /home/aaron/src/vllm
/home/aaron/src/vllm/.venv/bin/python -u \
  /home/aaron/src/vllm/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py \
  --host 127.0.0.1 --port 9002 \
  --prefill http://10.230.0.109:9001 9998 \
  --decode http://127.0.0.1:9000
```

`GET /health` on :9002 returns 404. That is expected.
`start_proxy.sh` references `OPENAI_API_KEY_FILE` defaulting to
`$HOME/.config/vllm/openai_api_keys`. That file is not in this package, and the
live proxy process was not started with that variable set.
