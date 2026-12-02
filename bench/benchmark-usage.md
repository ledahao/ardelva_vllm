# 当前默认：测量协议 v3

默认 formal/smoke 多轮项现为真实源码编程会话（自然输出、五轮、无工具执行），随脚本下载 `code_context.json`、`REQUESTS-LICENSE`、`REQUESTS-NOTICE`。完整 formal 预算仍为57点。

默认脚本已切换到 `ardelva-capacity-v3`：预检、冷缓存/稳定运行分离、探索与确认、服务端token计量、逐请求日志及恢复。

完整设计、默认门槛、安装和使用命令见 [测量协议 v3](benchmark-protocol-v3.md)。页面版本仍为v2，POST接口不变。当前v3容量确认默认每窗32成功请求、至少60秒，SLO达标率90%，请求成功率99%；默认3窗，临界最多5窗。历史章节中的128请求/95%需显式指定才能复现。

---

# 历史协议参考：以下章节适用于 `--protocol v2`

# 性能测试脚本使用指南

脚本：`scripts/bench/ardelva_bench.py`。完整参数：`python3 ardelva_bench.py --help`。

## 1. 选择模式

| 模式 | 用途 | 性能点数上限 |
|---|---|---:|
| 默认 / `--profile formal` | 五类业务负载容量搜索 + 校准/内容检查 + 自然 Chat/Code | 57 |
| `--profile smoke` | 新引擎版本快速检查、同点比较 | 6 |
| smoke + `--smoke-extra-points 2/3` | 有匹配收益时继续探索 | 8 / 9 |
| `--profile custom` | 自定义数据集、矩阵、请求速率 | 用户指定 |

显式使用 `--dataset`、`--matrix`、`--conc`、`--rate`、`--only-rate`、`--no-default-suite`、`--hf-coding`、`--multiturn`、`--think`、`--output-len` 会自动选择 custom（除非显式选择其他 profile，此时冲突会报错）。`--realtext` 本身不会切换档位。

只看计划，无需推理服务或数据文件：

```bash
python3 ardelva_bench.py --plan
python3 ardelva_bench.py --profile smoke --plan
```

## 2. 环境与数据准备

客户端需要 Python 3.8+、提供 `vllm bench serve` 的 vLLM。真实文本生成器还需 `datasets transformers`；多轮工具需其固定版本要求的依赖（常见 `pandas aiohttp transformers`）。客户端最好位于独立机器，避免抢占被测 GPU/CPU。

服务必须提供推理接口、`/metrics` 和可调用的 `/reset_prefix_cache`，在独占测试时段运行。部分 vLLM 版本需要 `VLLM_SERVER_DEV_MODE=1` 才开放缓存清理；按实际服务版本配置。`--api-key` 或 `OPENAI_API_KEY` 用于推理与缓存接口，和官网核验密钥 `ARDELVA_KEY` 不同。

准备这些文件：

```text
/data/realtext/realtext_3k.jsonl
/data/realtext/realtext_10k.jsonl
/data/realtext/realtext_32k.jsonl
/data/ShareGPT_V3_unfiltered_cleaned_split.json
/data/agent_traces.jsonl
```

custom JSONL 每行必须有非空 `prompt`。Agent traces 和 realtext 视为已经准备好模板的文本，直接发出。正式档最低每个 custom 文件 128 行；建议准备更多，供补足测量时长。smoke 最低 16 行。缺文件或格式错误会在性能测试开始前失败。

真实文本可由仓库工具生成：

```bash
python3 scripts/bench/tools/build_realtext.py \
  --tokenizer /models/your-model \
  --prefix-src /data/source-code \
  --spec 3k:1500:1500:1500 \
  --spec 10k:5000:5000:1000 \
  --spec 32k:16000:16000:600 \
  --out-dir /data/realtext
```

这些生成文本含共享前缀，属于受控前缀复用负载。生成后固定文件，不在版本对比之间重新生成。对于 HF 内容检查，默认从远程标识加载 InstructCoder/edit_10k_char；严谨对比用 `--coding-dataset 'hf:/data/snapshots/InstructCoder'`、`--edit-dataset 'hf:/data/snapshots/edit_10k_char'` 指向固定可被 vLLM 加载的快照。脚本记录本地内容哈希，远程名称本身不能证明版本一致。

## 3. 跑正式 57 点档

```bash
python3 ardelva_bench.py \
  --base-url http://10.0.0.10:8000 \
  --model your-served-model \
  --tokenizer /models/your-model \
  --profile formal \
  --realtext /data/realtext \
  --sharegpt-path /data/ShareGPT_V3_unfiltered_cleaned_split.json \
  --custom-path /data/agent_traces.jsonl \
  --engine 'engine-v1' \
  --spec on \
  --model-revision 'actual-weight-revision' \
  --tokenizer-revision 'actual-tokenizer-revision' \
  --server-config '实际硬件、驱动、服务端启动参数；不要填写密钥' \
  --out results/engine-v1-formal
```

默认先做 40 题正确性检查，正确率不足 90% 就停止。可用 `--accuracy-min` 改门槛；`--skip-accuracy` 明确跳过，报告会记录该选择。

每点默认至少 128 个成功请求、累计测量 60 秒，总时限 1800 秒。C1 长输出可能非常慢：达不到门槛会标样本不足，不能把缩短超时当成已验证成功。

服务目标和搜索上限可调：

```text
--slo ttft:3000,tpot:50
--success-min 99
--slo-min 95
--max-concurrency 128
--min-requests 128
--min-seconds 60
--point-timeout 1800
```

`formal` 不接受 `--extra` 或手工并发矩阵覆盖协议。需要修改任意底层 vLLM 参数时选择 custom。

## 4. 最快检查新优化版本

先保留旧引擎完整结果目录，再切换新引擎；使用同一模型/tokenizer revision、数据文件、硬件配置、投机开关和 seed。

```bash
python3 ardelva_bench.py \
  --base-url http://10.0.0.10:8000 \
  --model your-served-model \
  --tokenizer /models/your-model \
  --profile smoke \
  --baseline results/engine-v1-formal \
  --realtext /data/realtext \
  --engine 'engine-v2-optimized' \
  --spec on \
  --model-revision 'actual-weight-revision' \
  --tokenizer-revision 'actual-tokenizer-revision' \
  --out results/engine-v2-smoke
```

如基线带 `--hw-key` / `--deploy-key`，新测试也必须带相同值才能匹配。旧版只有 CSV 的结果不具备完整身份信息，不能直接当新协议基线；先用旧引擎跑一次新 smoke/formal。

默认先跑分散选取的 8 道确定性正确性题，要求全部通过；性能点至少 16 个成功请求、25 秒累计测量，每点最长 180 秒。长输入和多轮仍可能超过预算而标不足，不保证几分钟全部完成。

按优化目标调整：

```text
--smoke-focus spec          # 用编程内容替换 32K 点
--smoke-focus long-output   # 用 10K→4K 替换 32K 点
--smoke-extra-points 2      # 可比的 good_tps 有正收益后，最多再探索 2 点
```

没有 `--baseline` 也可运行，负载点默认 C8；只输出新引擎自身观察值，不编造提升百分比。修改 SLO、数据、模型或部署身份后会标 `not_comparable`。

## 5. 阅读结果

输出目录必须为空，防止覆盖：

```text
report.json             # 完整协议、配置、每点状态、边界、基线比较
report.md               # 可读摘要
ardelva_points.csv       # 指标导出，不是完整实验凭证
ardelva_accuracy.json    # 正确性检查（未跳过时）
p01-.../                # 每个点独立目录
  *.json                # 原始逐请求结果、多轮统计/汇总
  *.log                 # 子进程日志
  input-*.jsonl         # custom 测量使用的数据切片
```

`pass/fail` 都是完成测量后的结论；`fail` 是未满足 SLO，不等于脚本执行错误。`unknown/insufficient/error/invalid_output` 不能建立产能边界，正式报告标不完整。smoke 任何点不达标也返回非零退出码。

重点看：最大已验证达标并发、首次不达标并发、最高 good_tps、单点成功率和 SLO。吞吐提高但成功率下降不能解释成优化收益。`lower_bound_only` 表示还没测到上界，不是已找到极限。

多窗口是独立窗口之和，不是连续稳定性测试。P99 小样本仅观察。公开比较前核查报告中的 revision、数据哈希、客户端版本和硬件说明。

## 6. 发布到官网

默认不上传。需要显式 `--post`，并提供原有三把 key 和 `--engine`；身份仍用 `ARDELVA_KEY` 或 `ARDELVA_TOKEN` 环境变量。formal/smoke 每次新建独立记录，自动附带公开版 report.json，保留 profile/protocol、配置门槛、每点状态、指标和基线比较。原始提示词、回答、批次文件、日志和 server_config 不上传。

```text
--post --model-key '从官网复制' --deploy-key '从官网复制' --hw-key '从官网复制'
```

只有完整有效的结果才提交；缺实测 hit 时本地仍有报告，但当前官网要求 hit，因此脚本停止上传并说明原因。应修复服务 `/metrics`，不要把理论命中率当实测填入。

稍后导入同目录 CSV：

```bash
python3 ardelva_bench.py \
  --from-csv results/engine-v1-formal/ardelva_points.csv \
  --model-key '从官网复制' --deploy-key '从官网复制' --hw-key '从官网复制' \
  --engine 'engine-v1' --spec on --date 2026-11-27
```

保持旁边的 `report.json`，脚本校验 CSV 哈希后将报告一并上传，并拒绝不完整实验。带 capacity_ok 的 v2 CSV 缺少配套 report.json 时会拒绝补交。不要脱离报告手工混合 smoke/formal CSV。超过 96 点会拒绝，不再静默截断。HTTP 500/403 等返回非零码，自动化必须检查退出码。

## 7. 保留自定义和速率测试

```bash
python3 ardelva_bench.py \
  --profile custom --no-default-suite \
  --base-url http://10.0.0.10:8000 --model your-served-model \
  --matrix '3000:1000:cold:1,8;60000:1000:95:1,8' \
  --out results/custom

python3 ardelva_bench.py \
  --profile custom --no-default-suite \
  --base-url http://10.0.0.10:8000 --model your-served-model \
  --matrix '3000:1000:0:1' --only-rate --rate 0.5,1,2,4 \
  --rate-seconds 120 --rate-cap 256 \
  --out results/rate
```

custom 不受 57 点预算约束，也不使用正式档的自适应采样/边界认证。其 `--rate-seconds` 是请求数估计，不保证实际持续恰好该时长。`--profile custom` 不加 `--no-default-suite` 时保留上一版 random + 五组辅助测试行为。

## 8. 验证与限制

```bash
npm test
python3 -m unittest discover -s tests -p '*_test.py'
```

上述回归使用模拟子进程/服务数据，不会发送模型请求。正式使用前先执行 smoke 并检查每个原始 JSON；目标 vLLM 版本的 CLI、数据格式、缓存接口及多轮依赖仍需在实际环境验证。

## 官网容量标记

导出的 `capacity_ok` 仅在 formal 点满足全部门槛时为 1，其他情况及 smoke 为 0。官网不把标记为 0 的点用于容量选择；对 v2 达标点选择最高 good_tps 的实测并发，并停止在达标/不达标之间插值宣称未测并发。旧记录缺少该字段时维持旧算法。完整边界、样本状态仍以 report.json 为准。

子进程超时会保留部分日志并停止后续测试；再次运行前确认服务端遗留请求已排空。导入本档 CSV 时会校验与相邻 report.json 的内容哈希，避免附加错误的实验身份。

正式/冒烟单窗口原始 JSON 不能直接重新发布为独立点；请使用同实验的聚合 CSV 和报告，避免丢失失败统计、窗口聚合与协议标记。

### 报告保存与兼容

报告与兼容测量点摘要在同一次 POST 中保存，后端校验协议、三把 key、引擎、门槛及逐点数值一致性。带报告的提交强制新建记录；不带报告的旧式合并也不会修改已有报告的记录。无需数据库迁移。

官网保存公开报告字段，容量边界由已保存的测量点重新计算。v1 继续使用摘要；v2 自动展示报告中的状态、达标吞吐和基线比较，并支持导出。旧记录不会凭空补出报告，可通过原 CSV 和匹配的 report.json 重新提交为一条独立实验。

默认不带 `--post` 时仍仅保存在本地。正式／冒烟输出目录非空时拒绝覆盖。当前仅上传已完成实验；中断、样本不足或未通过的冒烟保留在本地。公开报告上限 256 KiB，请求上限 512 KiB；上传失败不会删除本地文件。


## 默认新增：自然 Chat / Code（最多12点）

默认 formal 保留原有最多 45 点，追加 Chat、Code 各最多6点：从 C1/C8/C32 起步，达标继续翻倍，失败后二分边界，总上限 57。
smoke 仍为 6 点，custom 行为不变。max-concurrency 会限制实际并发；低于 32 时可能少于六点。

```bash
# 查看默认 57 点计划，不连接推理服务
python3 ardelva_bench.py --plan

# 单独跑自然生成自适应搜索，最多12点；无需安装 vLLM 客户端
python3 ardelva_bench.py --profile natural --base-url http://localhost:8000 --model MODEL --out results/natural-001

# 仅跑 Chat/Code C1 两点
python3 ardelva_bench.py --profile natural --conc 1 --base-url http://localhost:8000 --model MODEL --out results/natural-c1-001
```

自然组使用脚本内置的每类 128 道固定英文题库（32 个主题/任务 × 4 种写作形式/编程语言），
按 seed 打乱，相同并发测试使用相同顺序。该题库是可复现的合成基准，不是 Pico 三题或外部质量评测集。
每个测量窗口清理前缀缓存，必要时重复题库直到满足样本和时长；不能据此声称每个请求都是冷缓存。
需要服务支持 `/reset_prefix_cache`、流式 `/v1/chat/completions` 和 `stream_options.include_usage`。
自然组显式发送 temperature=0、max_tokens=512、ignore_eos=false，以及 chat_template_kwargs 的
thinking=false / enable_thinking=false；服务端必须支持此开关，启动配置应同步关闭思考。
收到 reasoning 内容/计数时标记失败；没有 reasoning 字段不等于脚本能证明服务内部完全未思考。

输出允许自然结束，不按原有固定长度规则判为 invalid_output。缺少 usage、流未完整结束、出现不支持的
结束原因或思考输出时记录请求失败。脚本不按 SSE chunk 估算 token。

报告记录题库 SHA256、自然协议 `ardelva-natural-v1`、显式请求参数、实际平均输入/输出、输出 P50/P95、
stop/length 数量、端到端耗时 P50/P99、生成速度中位数及 token 计数来源。
原始请求计量保存到每点 batch JSON；本地 report/CSV 仍每点保存，上传仍需显式 `--post`。
自然组缓存命中无实测时保留未知，不填 0。

`peak_ok=1` 要求测量状态完整、样本和时长达标、请求成功率达到门槛。
仅 SLO 未达标的点也能竞争峰值；样本不足、错误和成功率不足的点不能竞争。
C1 和聚合峰值继续使用 out_tps（总输出 token / 测量时长），不与 decode_tps_p50 混算。
自然组不进入原有 3K/10K/32K/多轮加权计算；官网按自然负载单独标注。


## 纯模型编程多轮（code-multiturn）

`--profile code-multiturn` 使用固定 Requests 源码和五轮连续编程需求，
测试模型阅读、修改和静态审查时的吞吐。请求不携带工具，不运行代码或编译器；
输出自然结束，下一轮回放实际正文。独立协议为 `ardelva-code-text-multiturn-v1`。

```bash
python3 scripts/bench/ardelva_bench.py --profile code-multiturn \
  --base-url http://127.0.0.1:8000 --model Inkling-2-Small \
  --tokenizer /path/to/tokenizer --conc 1,8,16,32 --code-windows 3 \
  --code-output-tokens 32768 --code-thinking-budget 24576 \
  --code-chat-template-kwargs '{"reasoning_effort":0.9}' \
  --request-timeout 600 --point-timeout 3600 --out code-multiturn-run
```

思考参数在这里显式选择；其他模型可省略两个思考选项或指定自己的模板设置。
先用 `--plan` 检查协议、语料哈希和参数；仅试运行可用 `--conc 1 --code-windows 1`。
客户端只需 Python 与 `transformers` tokenizer，无需 vLLM、Docker 或编译环境。

报告分别展示首轮/续轮 TTFT、正文 TTFT、TPOT、总生成和正文吞吐，保存逐请求 SSE。
首轮 TTFT 默认单列，可用 `--code-first-ttft-ms` 指定门槛；续轮使用 `--slo`。
C1 豁免 TTFT，并同时保留未豁免比例。空正文、截断或协议错误会停止后续并发档。

详细字段、语料与判定见 [编程多轮协议](benchmark-code-multiturn.md)。
默认 v3 formal/smoke 的 `agent_60k` 已替换为本编程负载；formal 的多轮预算仍为7点，总预算57点。
`--workloads agent_60k` 可单独执行完整预检、探索与确认；`--multiturn` 是独立编程多轮入口的简写。
旧合成负载仅在显式 `--protocol v2` 或 `--multiturn multiturn:...` 下复现，历史结果不改写。
