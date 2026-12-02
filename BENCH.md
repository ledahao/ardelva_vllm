# Official-shared 3K benches

Client (copied here as `bench/ardelva_bench.py`):

`/home/aaron/pd/bench/official-ardelva-bench-20261201/ardelva_bench.py`

Run it on gpu-107 with `/home/aaron/src/vllm/.venv/bin/python`.
Dataset (not copied; sha256 in `bench/dataset-inventory.txt`):

`/home/aaron/pd/bench/official-ardelva-bench-20261201/data/realtext-official/realtext_3k.jsonl`

18279610 bytes, sha256
`a1c55fba3d42f4e28051c015e1f7b2fc82b7e218f6e3a3b770cfc25be100f60c`.

Sibling files in that directory, also not copied:

- `realtext_10k.jsonl` (39708343 bytes)
- `realtext_32k.jsonl` (74235324 bytes)

These are the official shared-prefix realtext files used with
https://ardelva.ai/tests/bench/ (`data/realtext-official/`). Do not substitute
`data/realtext-noshare/`.

## Reset before the client

POST both engines and require JSON `success` true. Proxy reset returns 404.
The client's `ardelva.cache_reset` stays false on this custom dataset when the
reset was done with curl. That is expected.

```bash
curl -sS -m 60 -X POST http://10.230.0.109:9001/reset_prefix_cache \
  -H 'Content-Type: application/json' -d '{}'
curl -sS -m 60 -X POST http://127.0.0.1:9000/reset_prefix_cache \
  -H 'Content-Type: application/json' -d '{}'
# proxy: HTTP 404 {"detail":"Not Found"}
curl -sS -m 10 -o /dev/null -w '%{http_code}\n' \
  -X POST http://127.0.0.1:9002/reset_prefix_cache \
  -H 'Content-Type: application/json' -d '{}'
```

Do not start the client until both engine bodies parse as `{"success": true}`.
Do not send a completion probe before the bench.

## Client

`--req-per-conc 4` makes nreq = 4 * concurrency (C32 → 128, C64 → 256, C128 → 512).
`--request-timeout` is accepted by the CLI and is not forwarded into `vllm bench serve`
on the custom path. `--point-timeout` is the subprocess wall clock.
Pick a new `--out` directory every time.

```bash
cd /home/aaron/pd/bench/official-ardelva-bench-20261201
OUT=/home/aaron/pd/bench/official-ardelva-bench-20261201/results/<new-dir>
/home/aaron/src/vllm/.venv/bin/python -u ardelva_bench.py \
  --profile custom --no-default-suite \
  --dataset custom:/home/aaron/pd/bench/official-ardelva-bench-20261201/data/realtext-official/realtext_3k.jsonl \
  --skip-chat-template \
  --output-len 1000 \
  --conc CONC \
  --req-per-conc 4 \
  --base-url http://127.0.0.1:9002 \
  --model DeepSeek-V4.1-Flash-1017-NVFP4 \
  --tokenizer /data/aaron/models/nvidia--DeepSeek-V4.1-Flash-1017-NVFP4 \
  --vllm /home/aaron/src/vllm/.venv/bin/vllm \
  --request-timeout 600 \
  --point-timeout POINT_TIMEOUT \
  --out "$OUT"
```

| Point | CONC | nreq | POINT_TIMEOUT used on 2026-12-02 |
| --- | --- | --- | --- |
| 3K C32 | 32 | 128 | 600 |
| 3K C64 | 64 | 256 | 900 |
| 3K C128 | 128 | 512 | 1800 |

Trust the result JSON and `ardelva_points.csv` in `--out`. The client's printed
"用时" includes warmup. JSON `duration` is the measurement window.
`ttfts` in the JSON are seconds. Count TTFT misses as values `> 3.0`.
CSV `slo_pct` also counts TPOT `> 50` ms.

These commands reproduce the protocol. They are not a claim that any one run
beat the official record.
