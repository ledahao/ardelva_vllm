# Interface edits for the 2026-12-02 formal run

Downloaded official files live under this directory. Only `ardelva_bench.py` was edited after backup `ardelva_bench.py.orig-5ea9f934ac11` (sha256 5ea9f934ac117aa2022493c4f99071cc3667cad934c8276d9498f995737e5f23).

- `reset_prefix_cache` posts to Prefill `http://10.230.0.109:9001/reset_prefix_cache` and Decode `http://127.0.0.1:9000/reset_prefix_cache`. Both must return JSON `{"success": true}`. The Mooncake proxy route is not used.
- `scrape` reads `/metrics` from those same two engines and sums matching series. The proxy has no `/metrics`.
- No formal matrix, SLO, concurrency, or workload change. No `--post`.
