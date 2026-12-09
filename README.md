# ardelva_vllm

Freeze of the live Ardelva DeepSeek-V4.1 disaggregated Prefill/Decode stack, taken **2026-12-02 15:15 Asia/Shanghai** (verified 15:15:50–15:15:53). Copy-paste start parameters are in [LAUNCH.md](LAUNCH.md). Official-shared 3K bench commands are in [BENCH.md](BENCH.md).

A later freeze, taken 2026-12-10 02:47 Asia/Shanghai, is at [freezes/pd-stack-20261210-0247/](freezes/pd-stack-20261210-0247/).

The archive this tree was taken from is `pd-stack-20261202-1513.tar.gz`, sha256 `f9774c47e7f495d1cb116671be20235b957a9c4be39fb9b1fc2180771b2f725c`. The package's own notes are kept verbatim as [snapshot-readme.md](snapshot-readme.md). `SHA256SUMS` checks every freeze file; its original `README.md` line now names `snapshot-readme.md`.

## What was running

| Role | Host | Bind | PID | Started |
| --- | --- | --- | --- | --- |
| Prefill | gpu-109 (ssh s109, 10.230.0.109, hostname `user`) | 0.0.0.0:9001 | 372587 | 00:34:37 |
| Decode | gpu-107 (10.230.0.107) | 127.0.0.1:9000 | 1662628 | 14:52:21 |
| Proxy | gpu-107 | 127.0.0.1:9002 | 1667468 | 14:57:24 |

Health at snapshot: Prefill 200, Decode 200, proxy `GET /health` 404 (the proxy's normal response).

Both engines report vLLM `0.32.1.dev1+g81483a299.d20261029`. Git branch `deploy/dsv41-encoder-prefill-tp2`, HEAD `208c5837d803cfc2d4e39f41423faee7acc9e837`, `git describe --always --dirty` = `208c583-dirty`. The checkout remote on both hosts is `https://github.com/vllm-project/vllm.git`.

Live landing, DP2×TP4+EP8 on both sides (exact argv in `live/`):

- Prefill: seqs=4, batched tokens=12288, gpu memory utilization=0.90, encoder-only, no DSpark, piecewise cudagraph, FlashInfer autotune off.
- Decode: seqs=256, cudagraph capture=1536, batched tokens=4096, gpu memory utilization=0.95, max model len=131072, `FULL_DECODE_ONLY`, greedy DSpark 5, temperature 0.0, FlashInfer autotune on.

Tracked uncommitted diffs on gpu-107 and gpu-109 are byte-identical (sha256 `b9069664124a13f52ec0bdc517be63dfd32326b243d037abf48350a00d0941c0`).

## How to start

Read [scripts/WHICH-IS-LIVE.txt](scripts/WHICH-IS-LIVE.txt) first. Live Prefill is `scripts/gpu109/start_prefill.sh`. Live Decode is `scripts/gpu107/start_decode.sh`. `scripts/gpu107/start_prefill.sh` and `scripts/gpu109/start_decode.sh` are the stale copies kept so the two disks can be compared. The fallback script is not the process that was running. Live proxy argv is [live/cmdline-proxy.txt](live/cmdline-proxy.txt), not `start_proxy.sh`.

On the lab machines:

```bash
# Prefill on gpu-109
tmux new-session -d -s prefill bash /home/aaron/pd/deploy-tp4dp2ep8/start_prefill.sh

# Decode on gpu-107
tmux new-session -d -s decode bash /home/aaron/pd/deploy-tp4dp2ep8/start_decode.sh
```

Proxy (the process that was listening):

```bash
cd /home/aaron/src/vllm
/home/aaron/src/vllm/.venv/bin/python -u \
  /home/aaron/src/vllm/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py \
  --host 127.0.0.1 --port 9002 \
  --prefill http://10.230.0.109:9001 9998 \
  --decode http://127.0.0.1:9000
```

All three processes had cwd `/home/aaron/src/vllm` and Python `/home/aaron/src/vllm/.venv/bin/python`. Served model name: `DeepSeek-V4.1-Flash-1017-NVFP4`. Flag-level detail, env, and Engram/Mooncake settings are in [LAUNCH.md](LAUNCH.md).

## How to run the official-shared benches

On gpu-107, with `/home/aaron/src/vllm/.venv/bin/python` and the client at `/home/aaron/pd/bench/official-ardelva-bench-20261201/ardelva_bench.py` (copied here as `bench/ardelva_bench.py`). Dataset path (body not in this repo):

`/home/aaron/pd/bench/official-ardelva-bench-20261201/data/realtext-official/realtext_3k.jsonl`

sha256 `a1c55fba3d42f4e28051c015e1f7b2fc82b7e218f6e3a3b770cfc25be100f60c` (18279610 bytes). Use that official shared-prefix file. `data/realtext-noshare/` is a different set.

POST `/reset_prefix_cache` to both engines and wait for `{"success": true}` before the client. The proxy reset returns 404. Then run C32, C64, and C128 (`--req-per-conc 4`, so 128 / 256 / 512 requests) against `http://127.0.0.1:9002`. Full commands, timeouts, and the reset curls are in [BENCH.md](BENCH.md).

These commands reproduce the protocol. This freeze does not claim a formal baseline.

## On-lab paths left out of the repo

Model weights, `.venv`, datasets, and API keys are not in this repository. Paths recorded at snapshot time:

| Item | On-lab path |
| --- | --- |
| Prefill weights | `/data/models/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` (gpu-109) |
| Decode weights and tokenizer | `/data/aaron/models/nvidia--DeepSeek-V4.1-Flash-1017-NVFP4` (gpu-107) |
| vLLM tree and virtualenv | `/home/aaron/src/vllm` and `/home/aaron/src/vllm/.venv` |
| Bench tree and datasets | `/home/aaron/pd/bench/official-ardelva-bench-20261201/` (`data/realtext-official/`) |
| API key file | `$HOME/.config/vllm/openai_api_keys` (path default in `start_proxy.sh`; the file was not read and is not here) |

Also omitted: bench result JSON from the 12:27 C32, 14:00 C64, and 14:23/14:57 C128 runs, formal driver logs, and the rest of the vLLM checkout. The full list is [OMITTED.md](OMITTED.md).

## Layout

- [LAUNCH.md](LAUNCH.md) — roles, env, and the live flag landing
- [BENCH.md](BENCH.md) — official-client C32/C64/C128 3K commands and the `/reset_prefix_cache` protocol
- `scripts/` — on-disk start scripts for gpu-107 and gpu-109. See [scripts/WHICH-IS-LIVE.txt](scripts/WHICH-IS-LIVE.txt)
- `live/` — `/proc` cmdlines and the allowlisted environ
- `git/` — remotes, status, HEAD, and diffs from both hosts
- `patches/` — `tracked-tree.patch` (write_global_cache / encoder-only dirty tree; both hosts identical), the six dirty source files from each host, `dsv41-encoder-only.patch`, and the untracked `launch_pd_proxy.sh` (not the live proxy)
- `bench/` — `ardelva_bench.py` and the small docs. Dataset bodies and result JSON are not included
