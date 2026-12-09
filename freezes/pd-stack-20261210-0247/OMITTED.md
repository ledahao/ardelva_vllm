# Omitted from this freeze

Deliberately left out:

- Model weights under `/data/.../DeepSeek-V4.1-Flash-1017-NVFP4` and siblings
- Full vLLM checkouts and `.venv` trees on both hosts
- Bulky datasets (`realtext-*.jsonl`, ShareGPT, InstructCoder / edit snapshots,
  agent traces, code_context.json)
- Large result JSON/logs (`report.json` ~8MB, `requests/`, preflight dumps,
  multi-GB decode/prefill/proxy logs, resume logs)
- API keys and key-bearing files, including
  `/home/aaron/pd/bench/.ardelva-official.key` and
  `$HOME/.config/vllm/openai_api_keys` (launch wrappers reference the path;
  the secret itself is not copied)
- Temporary submission client `/tmp/ardelva_bench_submit.py` (used only to post
  website results; not a durable lab change)
- Website upload / POST artifacts under `/tmp/t447u-submit/`
- Recovery and backup trees under `/home/aaron/pd/backups/` and
  `/home/aaron/pd/recovery/` (not the live process)

Copied instead: start scripts, allowlisted environ, `/proc` cmdlines, dirty
tracked source files + diffs, official bench client + cohort wrapper + small
docs, and the durable formal launch wrappers (without secrets).
