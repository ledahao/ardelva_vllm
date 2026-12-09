# Formal capacity bench (formal-t414u-20261208-093035)

## Client

Official client (copied as `bench/ardelva_bench.py`):

`/home/aaron/pd/bench/tp4dp2ep8/ardelva_bench.py`

sha256
`e4600622d96f277b7d1effc51f5fce4cb8437d9b0373cc9507c9078c5ad88612`
(matches the expected official formal client).

Cohort wrapper used on some resumes (copied as `bench/cohort_full_budget.py`):

`/home/aaron/pd/bench/tp4dp2ep8/cohort_full_budget.py`

Python used for the formal runs: `/home/aaron/pd/.venv-sglang/bin/python3`
(not the vLLM venv). Datasets stay on disk and are not copied into this freeze.

## Reset-prefix-cache protocol

The client posts `reset_prefix_cache` to Prefill and Decode (not the proxy)
and requires JSON `{"success": true}`. The formal log shows retries with a
480s remaining budget. Manual equivalent:

```bash
curl -sS -m 60 -X POST http://10.230.0.109:9001/reset_prefix_cache \
  -H 'Content-Type: application/json' -d '{}'
curl -sS -m 60 -X POST http://127.0.0.1:9000/reset_prefix_cache \
  -H 'Content-Type: application/json' -d '{}'
# proxy: HTTP 404 expected
```

## Exact formal command (initial start)

Durable wrapper on gpu-107 at capture time: `/tmp/t414u-formal.sh`
(also copied under `bench/launch/t414u-formal.sh`). Invoked as
`bash /tmp/t414u-formal.sh 20261208-093035`.

```bash
cd /home/aaron/pd/bench/tp4dp2ep8
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
# OPENAI_API_KEY is read from $HOME/.config/vllm/openai_api_keys (not in this package)

OUT=/home/aaron/pd/bench/tp4dp2ep8/results/formal-t414u-20261208-093035

/home/aaron/pd/.venv-sglang/bin/python3 -u ardelva_bench.py \
  --profile formal \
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
  --server-config 't414u official ardelva-capacity-v3 formal after Prefill BMC reboot and same-stack restart; live DP2xTP4+EP8; reset-retry client e4600622 480s; max-concurrency 192; no post; not a baseline' \
  --out "$OUT"
```

Protocol: `ardelva-capacity-v3`. Profile: `formal`. Max concurrency: 192.
Result status in `report.json` at capture: `complete`. Fingerprint
`b330f9e650cfff516ae9b849275c9032288eac202bfda3469a23f84872ee1103`.
Engine field inside the on-disk report was `unspecified` / null; website
submit later set engine to `Ardelva-Infer` for record #34 (see
`SUBMISSION.md`).

## Resumes

Same `--out` directory was resumed many times. Early resumes called
`ardelva_bench.py --resume` directly (`bench/launch/t414u-formal-resume.sh`).
Later resumes used `cohort_full_budget.py` as the entrypoint while still
loading the same official client
(`bench/launch/t414u-formal-resume-wrapper.sh`).

`/tmp/ardelva_bench_submit.py` was a temporary copy used only to post results
to the website; it is not part of the durable lab tree and is not copied here.
