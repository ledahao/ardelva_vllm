# Pure-model coding conversations / 纯模型编程多轮 v1

Default v3 formal/smoke now use this workload in the `agent_60k` slot.
Standalone entry: `ardelva_bench.py --profile code-multiturn` (or `--multiturn`).
Protocol: **`ardelva-code-text-multiturn-v1`**.

This profile measures inference during coherent programming conversations. It sends
source code and successive requirements, receives text, and carries the actual
visible answer into the next turn. It never exposes tools, executes generated
code, compiles, or fabricates execution feedback. Response integrity and latency
are evaluated; semantic correctness of generated programs is left to a separate
quality evaluation.

## Frozen workload

The five tasks review and revise `requests.utils.parse_header_links`: delimiter
handling, escaped quotes/backslashes, malformed parameters, then static examples
and complexity. The complete task text is embedded in the script and hashed.

`code_context.json` contains excerpts from [Requests](https://github.com/psf/requests)
at commit `3c7baaa05ab4aa49cc819ce3a819d260de19c157`. Excerpts are grouped from
100-line blocks, starting with `src/requests/utils.py` and `tests/test_utils.py`,
then the remaining source/tests/docs in stable path order. No random padding is
added. The imported corpus's legacy `protocol` string describes its origin,
not this measurement protocol. Preserve `REQUESTS-LICENSE` and `REQUESTS-NOTICE`
when redistributing the corpus.

Frozen file SHA256:
`f9419d901b1d7df18a60ef496c67cfcb43f40b027189bdfd8449a87c2167a98a`.
Each excerpt hash is verified before inference. The report records the file hash,
source revision, task hash, script hash and current tokenizer counts. Original
Inkling counts were 59364 tokens followed by 4167/4348/4423/4177 tokens; other
models' counts differ. Request `usage.prompt_tokens` records the actual cumulative
input including system text, template and preceding visible answers.

A custom `--code-context` must retain the five-excerpt structure and matching
hashes/source metadata, and must supply context appropriate to these Requests
tasks. A changed corpus hash identifies a different workload.

## Running

From the repository:

```sh
python3 scripts/bench/ardelva_bench.py --profile code-multiturn --plan
python3 scripts/bench/ardelva_bench.py --profile code-multiturn \
  --base-url http://127.0.0.1:8000 --model MODEL --tokenizer /path/to/tokenizer \
  --conc 1,8,16,32 --code-windows 3 --out new-code-run
```

For a standalone download, place `ardelva_bench.py`, `code_context.json`,
`REQUESTS-LICENSE` and `REQUESTS-NOTICE` together. Build publishes those assets
under `/bench/`. Tokenization uses `transformers` locally. Inference uses stdlib
HTTP/SSE, one persistent connection per conversation. `OPENAI_API_KEY` or
`--api-key` supplies authentication; credentials are not written into evidence.
The base URL is the API origin (without `/v1`).

Default generation: temperature 0, max_tokens 32768, natural EOS. Neither
`ignore_eos` nor tool settings are sent. The output ceiling includes reasoning.
Template and thinking options are omitted by default, allowing server defaults.
Explicit Inkling example:

```sh
--code-chat-template-kwargs '{"reasoning_effort":0.9}' \
--code-thinking-budget 24576 --code-output-tokens 32768
```

For DeepSeek V4.1 served by vLLM with `thinking_token_budget` support:

```sh
--code-model-preset deepseek-v41 --code-output-tokens 32768
```

The preset applies only to coding conversations in formal, smoke or standalone
runs: `chat_template_kwargs={"thinking":true,"reasoning_effort":"high"}` and
`thinking_token_budget=24576`. Explicit template keys and `--code-thinking-budget`
override preset values. Generic runs retain their previous server-default behavior.
DeepSeek's native effort (high=75 on its 1–100 scale) controls reasoning intensity;
the separate vLLM budget forces the reasoning-end marker and then allows answer
text within the total ceiling. It leaves approximately 8192 tokens for the answer
and transition markers; it does not guarantee a complete or correct answer.
Unsupported servers must not silently ignore this budget: verify support first.
Changing the budget changes workload identity and resume fingerprints. Preserve
old results; continue remaining workloads in a new output directory with
`--workloads`, retaining each source script hash and generation settings.

The script records the exact request, including explicit reasoning configuration.
Use `--request-timeout 600` for longer individual responses; `--point-timeout 3600`
is a hard deadline for a whole concurrent cohort, including all five turns.

## Timing, concurrency and cache

Each window runs C independent, sequential five-turn conversations. Workers start
at a barrier and complete whole conversations. There is no request-count cutoff
halfway through a valid conversation. No warmup requests are mixed into a cohort.
Every window/session gets a unique system prefix; it can reuse its own growing
history. No global prefix-cache reset is performed. Run on an otherwise idle
endpoint for controlled comparisons.

Measured wall time spans cohort start through completion of all conversations,
including normal client request preparation, transmission and evidence writes.
No external tool runtime is present. Visible-output tokenization happens only
**after all conversations finish**, so it does not insert work between turns.
Choose a separate client host to minimize resource contention.

C is client concurrency. This profile does not infer scheduler running/waiting
counts from C. Server-side metrics may be collected separately for those counts.

## Report and verdicts

`report.json` contains identity, run ID, completion status and one exploratory
point per C/window. Each point has first-turn, continuation and per-turn groups:

- Actual input token range, complete/empty/truncated/error/tool-call counts.
- TTFT: first content or reasoning delta; visible TTFT: first nonempty content
  delta. Missing visible output remains null.
- TPOT: time from first to last generated delta divided by completion_tokens−1;
  null when unavailable (including single-token responses).
- Generated throughput: successful server completion tokens divided by cohort
  wall time, including reasoning. Visible throughput uses local retokenization
  of content, with its counting source recorded.
- Reasoning tokens: summed server usage detail when all responses provide it;
  otherwise null. This is not inferred by subtracting two different token counts.
- HTTP 200 counts are separate from complete text counts.

A complete text response requires a complete stream with valid server usage,
`finish_reason=stop`, nonempty visible content and no tool call. Truncation,
empty body, unexpected tool calls and transport/protocol errors stop subsequent
cohorts; already running conversations drain. Raw request JSON, SSE and per-turn
result JSON are retained. Any such interruption makes the run `incomplete` and
returns exit code 3. A run with latency misses can still finish normally and
retains point SLO failures.

First-turn TTFT is informational unless `--code-first-ttft-ms` is set.
Continuation TTFT and all TPOT use `--slo` (default 3000/50 ms). The report's
`raw_slo_pct` keeps those targets; `slo_pct` applies the established C1 TTFT
exemption. Both require complete text and TPOT. Incomplete conversations fail the
point. `--slo-min` defaults to 90%; integrity requires all conversations complete.
C>1 receives no TTFT exemption. Percentages use all requests in the group as the
denominator, including failures. An omitted first-turn target is recorded as null.

Standalone cohorts are exploratory, including when `--code-windows` repeats them.
For formal/smoke v3, this workload **replaces** synthetic `agent_60k`: seven adaptive
concurrency points in formal and one in smoke, within the unchanged 57/6 budgets.
The dataset label is `code-multiturn:requests-v1`; `identity.dataset_revision`
and `code_protocol` carry this workload protocol. Root report protocol remains
`ardelva-capacity-v3`, identifying the existing staged sampler.

Formal preflight runs one complete five-turn conversation. Exploration and
confirmation repeat complete cohorts until all request/time/token evidence
thresholds are met. C1 may therefore run several full conversations in one
window. An incomplete response stops the window and subsequent search. Each
cohort has a fresh session prefix, reusing only its own history; the code workload
does not reset shared server caches or run synthetic warmup. Other workloads
retain their existing cache/warmup policy. Capacity/ speed confirmation uses the
same independent-window requirements as v3. Metrics aggregate individual requests
across completed cohorts; first-turn and continuation targets remain separate.

Formal reports preserve this identity through CSV-associated report export,
website ingestion, resume fingerprints and baseline comparison. The website
labels new records as coding conversations; historical synthetic records retain
their old label. `--protocol v2` and an explicitly specified legacy
`--multiturn multiturn:...` retain the old method for reproducibility.

Use `--workloads agent_60k` to run just the replacement through formal preflight,
search and confirmation. `--code-output-tokens`, `--code-thinking-budget`,
`--code-chat-template-kwargs`, `--code-first-ttft-ms` and `--code-context` also
configure this workload inside formal/smoke. They do not alter other workloads.
`--code-windows` controls only the standalone runner; formal uses v3 sampling
flags. Standalone `--post`, `--resume` and `--baseline` are still rejected; use
the formal entry for those workflows.
