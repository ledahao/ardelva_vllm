# PD stack freeze 2026-12-02 15:15 Asia/Shanghai

Read-only snapshot of the live disaggregated DeepSeek-V4.1 Prefill/Decode stack.
This package is source material for a later pull request to
https://github.com/ledahao/ardelva_vllm. This run did not open that PR, did not
commit or push, and did not restart Prefill, Decode, or the proxy.

## What was live

Verified 2026-12-02 15:15:50–15:15:53 Asia/Shanghai, and again after the package
was written (see the report). Nothing in this package was written back into
the start scripts or the vLLM trees.

| Role | Host | Port | PID | Started |
| --- | --- | --- | --- | --- |
| Prefill | gpu-109 (ssh s109, 10.230.0.109, hostname user) | 0.0.0.0:9001 | 372587 | 00:34:37 |
| Decode | gpu-107 (10.230.0.107) | 127.0.0.1:9000 | 1662628 | 14:52:21 |
| Proxy | gpu-107 | 127.0.0.1:9002 | 1667468 | 14:57:24 |

Health at snapshot: Prefill 200, Decode 200, proxy GET /health 404 (that 404 is
the proxy's normal response). 192.168.105.1 was left alone on :9100.

vLLM on both machines: `0.32.1.dev1+g81483a299.d20261029`.
Git: branch `deploy/dsv41-encoder-prefill-tp2`, HEAD `208c5837d803cfc2d4e39f41423faee7acc9e837`,
`git describe --always --dirty` = `208c583-dirty`.
Remote on both trees is `https://github.com/vllm-project/vllm.git`, not the
submission repo.

Tracked uncommitted diffs on gpu-107 and gpu-109 are byte-identical
(sha256 `b9069664124a13f52ec0bdc517be63dfd32326b243d037abf48350a00d0941c0`).
`model.py` sha256 on both is
`935dcdcfc07059c67b12f126510cd90a3be92765f51aa2193057e4ec99d31846`.

## Layout

- `LAUNCH.md` — copy-paste roles, env, and the live flag landing
- `BENCH.md` — official-client commands for shared-prefix 3K at C32, C64, C128
- `scripts/` — exact on-disk start scripts. Read `scripts/WHICH-IS-LIVE.txt` first.
- `live/` — `/proc` cmdline and the allowlisted environ
- `git/` — remote, status, HEAD, `git diff` and `diff --stat` from both hosts
- `patches/` — the six dirty tracked files from both hosts, `tracked-tree.patch`,
  and the pre-existing `dsv41-encoder-only.patch`
- `bench/` — `ardelva_bench.py` and small docs. Datasets were not copied.
- `OMITTED.md` — what was left out, and why

## Deliberately excluded

Model weights, `.venv`, the full vLLM checkout, bench result JSON/logs, the
realtext jsonl files, website upload, and any file whose name marks it as an
API-key backup. No formal baseline is claimed by this snapshot.
