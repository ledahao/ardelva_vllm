# Changes since freeze pd-stack-20261202-1513

## Processes

- Prefill PID changed 372587 → 18323 (restarted 2026-12-08 09:26 after BMC
  reboot / same-stack restart for formal-t414u). Cmdline landing unchanged.
- Decode PID changed 1662628 → 2617983 (restarted 2026-12-06 07:40, log stamp
  t401u-08c). Cmdline landing unchanged, including the old profiler-config path.
- Proxy PID changed 1667468 → 3052953 (restarted 2026-12-08 09:30 for t414u).
  Argv unchanged.

## Start scripts

All five `deploy-tp4dp2ep8` scripts on both hosts are byte-identical to the
2026-12-02 freeze copies for the same host. No script content change to freeze.

## vLLM git HEAD

Unchanged: `208c5837d803cfc2d4e39f41423faee7acc9e837` on branch
`deploy/dsv41-encoder-prefill-tp2`, version
`0.32.1.dev1+g81483a299.d20261029`.

## Tracked dirty tree (grew)

2026-12-02: 6 shared dirty files, identical diff on both hosts
(sha256 `b9069664...`).

2026-12-10:

- Shared (still byte-identical across hosts): the original six DSV41 / indexer
  files, plus new `flashinfer_fp4_moe.py`.
- gpu-107 only: dirty `mooncake_connector_proxy.py` (large),
  `vllm/v1/sample/logits_processor/builtin.py`,
  `vllm/v1/worker/gpu/sample/logit_bias.py`.
- gpu-109 only: dirty
  `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py`,
  `vllm/v1/core/block_pool.py`, `vllm/v1/core/sched/scheduler.py`.
- Full tracked diffs no longer match across hosts
  (107 sha256 `5ceff832...`, 109 sha256 `521aef67...`).

## Bench / formal

- Official client moved/used from
  `/home/aaron/pd/bench/tp4dp2ep8/ardelva_bench.py` at sha256 `e4600622...`
  (reset-retry / capacity-v3 formal client).
- Completed formal run `formal-t414u-20261208-093035`
  (protocol `ardelva-capacity-v3`, profile `formal`, max-concurrency 192).
- Added durable cohort wrapper `cohort_full_budget.py` for later resumes.
- Website submission identity documented in `SUBMISSION.md` (records #33/#34).

## Unchanged intentionally

Live Prefill/Decode flag landing, Engram side split (P host / D gpu), Mooncake
RDMA devices (`rocep37s0f0` / `mlx5_0`), and deploy script paths.
