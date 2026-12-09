"""Run the pinned official client with full budgets for coding cohorts."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
import uuid

DEFAULT_CLIENT = "/home/aaron/pd/bench/tp4dp2ep8/ardelva_bench.py"
CLIENT_SHA256 = "e4600622d96f277b7d1effc51f5fce4cb8437d9b0373cc9507c9078c5ad88612"
STREAM_DEADLINE = "TimeoutError: point deadline reached during stream"


def load_client():
    path = Path(os.environ.get("ARDELVA_BENCH_PATH", DEFAULT_CLIENT)).resolve()
    spec = importlib.util.spec_from_file_location("ardelva_bench_official", path)
    if spec is None:
        raise SystemExit(f"Cannot load official client at {path}")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != CLIENT_SHA256:
        raise SystemExit(f"Unsupported official client SHA256 at {path}")
    client = importlib.util.module_from_spec(spec)
    # Execute the verified source directly to avoid reading or writing a bytecode cache.
    exec(compile(source, str(path), "exec"), client.__dict__)
    return client


def patch_client(client):
    original_cohort = client.code_cohort

    def code_cohort(a, tok, corpus, c, window, directory, run_id, return_rows=False):
        cohort = original_cohort(a, tok, corpus, c, window, directory, run_id, return_rows=True)
        failures = [r for r in cohort["_rows"] if r["classification"] != "complete_text"]
        if cohort["complete_conversations"] != c and failures and all(
            r["classification"] == "transport_or_protocol_error"
            and r["error"] == STREAM_DEADLINE
            and r["http_status"] == 200
            for r in failures
        ):
            retry_dir = directory / f"retry-c{c}-w{window}"
            print(f"code-multiturn C{c} window {window}: retrying cohort after HTTP 200 stream deadline", flush=True)
            cohort = original_cohort(
                a, tok, corpus, c, window, retry_dir, uuid.uuid4().hex, return_rows=True
            )
        if not return_rows:
            cohort.pop("_rows")
        return cohort

    def code_capacity_window(a, load, c, path, stage, index, count, seconds, tokens, point_deadline):
        # The official v3 dispatcher passes a point deadline. Coding budgets start
        # inside code_cohort, independently for every cohort in every window.
        begin = time.monotonic()
        folder = path.with_suffix("")
        folder.mkdir(parents=True, exist_ok=False)
        batches = []
        cohorts = []
        error = None
        while True:
            cohort = client.code_cohort(
                a, load.tok, load.corpus, c, len(cohorts), folder, uuid.uuid4().hex,
                return_rows=True,
            )
            rows = cohort.pop("_rows")
            cohorts.append(cohort)
            batches.append(dict(
                duration=cohort["duration"],
                completed=sum(r["classification"] == "complete_text" for r in rows),
                ttfts=[r["ttft"] for r in rows],
                latencies=[r["latency"] for r in rows],
                input_lens=[r["input"] for r in rows],
                output_lens=[r["output"] for r in rows],
                errors=["" if r["classification"] == "complete_text" else r["classification"] for r in rows],
                code_rows=rows,
            ))
            if cohort["complete_conversations"] != c:
                error = "incomplete coding conversation"
                break
            if (sum(b["completed"] for b in batches) >= count
                    and sum(b["duration"] for b in batches) >= seconds
                    and sum(p["generated_tokens"] for p in cohorts) >= tokens):
                break

        # Preserve the official window report and evidence schema (2176–2195).
        all_rows = [
            dict(row, session=row["session"] + batch_index * c)
            for batch_index, batch in enumerate(batches)
            for row in batch["code_rows"]
        ]
        raw = dict(
            duration=sum(b["duration"] for b in batches),
            num_prompts=len(all_rows),
            completed=sum(b["completed"] for b in batches),
            code_rows=all_rows,
            conversations=len(batches) * c,
        )
        for key in ("ttfts", "latencies", "input_lens", "output_lens", "errors"):
            raw[key] = [value for batch in batches for value in batch[key]]
        metrics = client.code_capacity_metrics([raw], a, c) if raw["completed"] else None
        for row in all_rows:
            row["content"] = "present" if row["content"].strip() else ""
            row.pop("reasoning", None)
        result = dict(
            raw=raw, metrics=metrics, error=error, cohorts=cohorts,
            timing=dict(
                reset=0, warmup=0, measurement=raw["duration"],
                issuance=sum(max(r["start"] for r in b["code_rows"])
                             - min(r["start"] for r in b["code_rows"]) for b in batches),
                drain=sum(max(r["end"] for r in b["code_rows"])
                          - max(r["start"] for r in b["code_rows"]) for b in batches),
                wall=time.monotonic() - begin,
            ),
            turns=[
                dict(turn=r["turn"], conversation=r["session"], input=r["input"],
                     generated=r["output"], visible=r["visible_tokens"])
                for r in all_rows
            ],
        )
        path.write_text(json.dumps(dict(stage=stage, index=index, **result), ensure_ascii=False) + "\n")
        return result

    client.code_cohort = code_cohort
    client.code_capacity_window = code_capacity_window


if __name__ == "__main__":
    official = load_client()
    patch_client(official)
    official.main()
