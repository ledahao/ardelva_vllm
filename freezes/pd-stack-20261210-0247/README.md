# PD stack freeze 2026-12-10 02:47 Asia/Shanghai

Read-only snapshot of the live disaggregated DeepSeek-V4.1 Prefill/Decode stack
and the lab changes since the 2026-12-02 freeze. This package is source material
for a later pull request to https://github.com/ledahao/ardelva_vllm. This run
did not open that PR, did not commit or push, and did not restart Prefill,
Decode, or the proxy.

## What was live

Verified 2026-12-10 02:47:41–02:48:00 Asia/Shanghai.

| Role | Host | Port | PID | Started (Asia/Shanghai) | Health |
| --- | --- | --- | --- | --- | --- |
| Prefill | gpu-109 (ssh 10.230.0.109, hostname user) | 0.0.0.0:9001 + bootstrap :9998 | 18323 | 2026-12-08 09:26:49 | 200 |
| Decode | gpu-107 (s107 / Tailscale 100.99.173.9) | 127.0.0.1:9000 | 2617983 | 2026-12-06 07:40:36 | 200 |
| Proxy | gpu-107 | 127.0.0.1:9002 | 3052953 | 2026-12-08 09:30:10 | GET /health 404 (normal) |

vLLM on both machines: `0.32.1.dev1+g81483a299.d20261029`.
Git: branch `deploy/dsv41-encoder-prefill-tp2`, HEAD
`208c5837d803cfc2d4e39f41423faee7acc9e837`, `git describe --always --dirty` =
`208c583-dirty`. Remote on both trees is `https://github.com/vllm-project/vllm.git`.

Tracked uncommitted diffs on gpu-107 and gpu-109 are **not** identical (unlike
2026-12-02). Shared DSV41 / indexer / flashinfer_fp4_moe dirty files match
byte-for-byte across hosts; each host also has host-specific dirty files
(proxy + logit bias on 107; mooncake_connector + block_pool + scheduler on 109).
See `CHANGES-SINCE-20261202.md` and `git/`.

`model.py` sha256 on both hosts is still
`935dcdcfc07059c67b12f126510cd90a3be92765f51aa2193057e4ec99d31846`
(unchanged from 2026-12-02).

On-disk `deploy-tp4dp2ep8/*.sh` scripts are unchanged since 2026-12-02 for each
host. Live Prefill and Decode processes were restarted after that freeze
(Prefill 2026-12-08 after BMC reboot; Decode 2026-12-06) with the same script
landing. Live cmdlines match the 2026-12-02 freeze cmdlines (profiler path on
Decode unchanged).

## Layout

- `LAUNCH.md` — copy-paste roles, env, and the live flag landing
- `BENCH.md` — formal-t414u-20261208-093035 official client command
- `CHANGES-SINCE-20261202.md` — plain-language delta vs the previous freeze
- `SUBMISSION.md` — website records #33/#34 identity (no keys)
- `scripts/` — exact on-disk start scripts. Read `scripts/WHICH-IS-LIVE.txt` first.
- `live/` — `/proc` cmdline and the allowlisted environ
- `git/` — remote, status, HEAD, `git diff` and `diff --stat` from both hosts
- `patches/` — dirty tracked files from both hosts + per-host tracked patches
- `bench/` — official `ardelva_bench.py`, `cohort_full_budget.py`, small docs,
  and durable formal launch wrappers (secrets redacted / not copied)
- `OMITTED.md` — what was left out, and why

## Deliberately excluded

Model weights, `.venv`, the full vLLM checkout, bench result JSON/logs, the
realtext jsonl files, website upload, and any file whose name marks it as an
API-key backup. No new baseline claim is made by this snapshot.
