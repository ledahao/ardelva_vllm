# Omitted from this freeze

- Model weights under `/data/models/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` (Prefill)
  and `/data/aaron/models/nvidia--DeepSeek-V4.1-Flash-1017-NVFP4` (Decode).
- `/home/aaron/src/vllm/.venv` and the rest of the vLLM checkout. Only the six
  dirty tracked files, their `git diff`, and one small untracked launcher were copied.
- Bench `results/`, `__pycache__`, `*.orig-*`, formal driver logs, and
  `run_formal_*.sh` (those are older formal-suite drivers, not the C32/C64/C128
  protocol in `BENCH.md`).
- `code_context.json` (258901 bytes, not a launch or client script).
- Dataset bodies. Inventory with size and sha256 is `bench/dataset-inventory.txt`.
  Files stay at
  `/home/aaron/pd/bench/official-ardelva-bench-20261201/data/realtext-official/`.
  They came from the official shared-prefix set used with https://ardelva.ai/tests/bench/.
- `examples/disaggregated/dsv41_encoder_prefill/launch_pd_proxy.sh.pre-apikey-backup`
  and `examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py.pre-apikey-backup`
  on gpu-107 only. Not opened and not copied. Their names are the only reason
  `git status` differs between the hosts.
- About 39 `launch_prefill.sh.bak-*` untracked experiment backups under
  `examples/disaggregated/dsv41_encoder_prefill/`. Listed in `git/*-status.txt`,
  not copied. They are not the live start scripts.
- The OpenAI key file referenced by `start_proxy.sh` as
  `$HOME/.config/vllm/openai_api_keys`. The script line is a path default.
  The file itself was not read and is not in this package.
- Full process environ. Only `NCCL_*`, `VLLM_*`, `CUDA_*`, `MOONCAKE_*`,
  `MC_*`, `UCX_*`, and `NVSHMEM_*` were kept. The live proxy had none of those.
- Result JSON from the 12:27 C32, 14:00 C64, and 14:23/14:57 C128 runs.
  `BENCH.md` records the commands. Numbers are not restated here as a baseline.
