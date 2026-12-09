# Official website submission identity (documentation only)

This records what was submitted to the Ardelva site for the completed
formal-t414u-20261208-093035 run. It is not a claim that overwrite of an
existing verified record succeeded.

## Records observed after submit

| Record | Engine field used at submit | Notes |
| --- | --- | --- |
| #33 | `vLLM 0.32.1.dev1+g81483a299.d20261029` | earlier verified record, 53 points |
| #34 | `Ardelva-Infer` | new verified record after resubmit with engine rename, 53 points |

Public APIs do not return an engine field, so #34's displayed engine cannot be
re-checked from the public JSON alone.

## Deploy key / identity used in submission packaging

```
split=pd-asym|P=tp4.dp2[L0-19]:prefill|D=tp4.dp2[L0-39]:decode|side=host|kv=fp8@hbm|spec=dspark
```

Notes string:

```
P.side=host|D.side=gpu； P→D=eth-200g with RoCE On
```

Meaning in this lab:

- Prefill Engram `cpu_offload=true` → side=host
- Decode Engram `cpu_offload=false` → side=gpu
- Speculative decode: dspark, `num_speculative_tokens=5`
- KV: fp8

No API keys, report JSON dumps, or result CSVs are included in this freeze.
