#!/usr/bin/env python3
"""
Ardelva 性能测试：默认 v3 分阶段采样，最多 57 个不同负载/并发点（确认窗口另计）；smoke 6 点；--protocol v2 保留旧批次协议。

只看计划：
  python3 ardelva_bench.py --plan
  python3 ardelva_bench.py --profile smoke --plan

正式测试（先准备 realtext_3k/10k/32k.jsonl、ShareGPT 和 Agent traces）：
  python3 ardelva_bench.py --base-url http://10.0.0.10:8000 --model served-model \
      --realtext /data/realtext --engine engine-v1 --out results/v1

冒烟与基线比较：
  python3 ardelva_bench.py --base-url http://10.0.0.10:8000 --model served-model \
      --profile smoke --realtext /data/realtext --baseline results/v1 \
      --engine engine-v2 --out results/v2-smoke

显式 --dataset / --matrix / --rate 等选择 custom；不使用正式档的预算/采样协议：
  python3 ardelva_bench.py --base-url http://10.0.0.10:8000 --model served-model \
      --profile custom --no-default-suite --matrix '3000:1000:cold:1,8' --out results/custom

默认仅写本地报告，显式 --post 才上传（需三把 key、--engine、ARDELVA_KEY 或 ARDELVA_TOKEN）。
--from-csv / --from-json 只导入提交，不跑测量；保留原始报告及实测缓存指标。

设计与使用文档：
  docs/benchmark-design.md / docs/benchmark-usage.md
  https://ardelva.ai/bench/benchmark-design.md
  https://ardelva.ai/bench/benchmark-usage.md
"""
import argparse, csv, hashlib, json, math, os, random, re, shlex, statistics, subprocess, sys, time, urllib.parse, urllib.request, uuid
from datetime import date
from pathlib import Path

# 默认扫描矩阵：(平均输入, 输出, 目标命中率, 并发列表)
# random 只做物理标定（部署测算逐点对照、跨平台对比）：三种物理情形各取几个并发即可；
# 产能与成本按真实文本（--realtext）与多轮（--multiturn）的完整并发扫描计算
DEFAULT_MATRIX = [
    (3000, 1000, 0.0, [1, 8, 32]),        # 短上下文：解码、MoE、通信
    (60000, 1000, 0.95, [1, 8, 32]),      # 长上下文解码 + 前缀缓存命中路径
    (100000, 1000, 0.0, [1, 8]),          # 长输入 Prefill 吞吐与 TTFT（与前面各点共用种子，会有部分前缀命中，接近真实使用）
    (3000, 1000, None, [1, 8, 32]),       # 完全冷启动：每个点独立种子、预热换种子、先清前缀缓存，命中 ≈ 0
    (100000, 1000, None, [1, 8]),         # 完全冷启动的长输入 Prefill
]
COLD = None   # 矩阵里命中写 cold（或 None）= 完全冷启动；结果的数据集记为 random:cold
CSV_COLS = ['isl', 'osl', 'hit', 'c', 'nreq', 'out_tps', 'ttft_p50', 'tpot_p50',
            'ttft_p99', 'tpot_p99', 'total_tps', 'success', 'accept', 'ttft_t1', 'ttft_tn', 'ds',
            'rate', 'slo_ttft', 'slo_tpot', 'slo_pct', 'good_tps', 'goodput', 'capacity_ok', 'peak_ok', 'slo_ttft_ignored', 'reasoning_tokens', 'visible_ttft_p50_ms', 'visible_ttft_p99_ms', 'no_visible_response']   # 扩展列为可选，旧 CSV 照常导入
HF_CODING = 'hf:likaixin/InstructCoder'   # --hf-coding 默认的真实编程数据集
MULTITURN = 'multiturn:60000:5000:5'       # --multiturn 默认：起始 60K，每轮 +5K，共 5 轮（模拟编码 Agent）
MT_COMMIT = '5d55ef1590c92213e3893dc8e8712f7f2e0bc508'   # vLLM benchmarks/multi_turn 固定版本
MT_FILES = ['benchmark_serving_multi_turn.py', 'bench_dataset.py', 'bench_utils.py']
UA = 'Mozilla/5.0 (compatible; ardelva_bench/1.3; +https://ardelva.ai/tests/bench/)'
MAX_POINTS = 96


def default_suite(a):
    """默认附加负载；返回与主扫描相同的 (dataset, matrix) 格式。"""
    if a.no_default_suite or a.dataset != 'random' or a.accuracy_only or a.from_csv or a.from_json:
        return []
    for flag, filename in [('--sharegpt-path', a.sharegpt_path), ('--custom-path', a.custom_path)]:
        if not Path(filename).is_file():
            raise ValueError(f'默认测试数据不存在：{filename}；请用 {flag} 指定文件，或用 --no-default-suite 关闭默认附加测试')
    specs = [
        (a.hf_coding or HF_CODING, 512, '1,4,8,16,32,64'),
        ('hf:vdaita/edit_10k_char', 0, '4,16,32'),
        ('sharegpt:' + a.sharegpt_path, 0, '1,4,8,16,32,64'),
        ('custom:' + a.custom_path, 0, '1,4,8,16,32,64'),
        ('prefix:57000:3000:8', 1000, '1,4,8,16,32,64'),
    ]
    return [(ds, [(0, a.output_len or length, 0.0, [int(c) for c in (a.conc or cs).split(',')])])
            for ds, length, cs in specs]


def parse_matrix(s):
    """--matrix '3000:1000:50:1,4,8;60000:1000:95:8,16,32' → 列表"""
    out = []
    for part in s.split(';'):
        isl, osl, hit, cs = part.split(':')
        out.append((int(isl), int(osl), COLD if hit.strip().lower() == 'cold' else float(hit) / 100, [int(c) for c in cs.split(',')]))
    return out


# Mooncake proxy :9002 has no /reset_prefix_cache. Both real engines must
# return HTTP 200 and JSON {"success": true}. A proxy 404 is not a clear.
_RESET_URLS = (
    'http://10.230.0.109:9001/reset_prefix_cache',
    'http://127.0.0.1:9000/reset_prefix_cache',
)


_RESET_DEADLINE_S = 480.0
_RESET_RETRY_S = 2.0


def _reset_one(url, deadline):
    '''POST one engine until JSON success is true, or the shared deadline passes.'''
    attempt = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(
                f'reset_prefix_cache deadline url={url} remaining=0.0s',
                flush=True,
            )
            return False
        attempt += 1
        status, body, ok = None, '', False
        try:
            req = urllib.request.Request(url, method='POST', data=b'')
            if os.environ.get('OPENAI_API_KEY'):
                req.add_header(
                    'authorization', 'Bearer ' + os.environ['OPENAI_API_KEY']
                )
            with urllib.request.urlopen(req, timeout=min(30, remaining)) as resp:
                status = resp.status
                body = resp.read().decode()
            payload = json.loads(body)
            ok = isinstance(payload, dict) and payload.get('success') is True
        except Exception as exc:
            status = getattr(exc, 'code', status)
            if hasattr(exc, 'read'):
                try:
                    body = exc.read().decode(errors='replace')
                except Exception:
                    body = f'{type(exc).__name__}: {exc}'
            if not body:
                body = f'{type(exc).__name__}: {exc}'
        elapsed = _RESET_DEADLINE_S - (deadline - time.monotonic())
        left = max(0.0, deadline - time.monotonic())
        print(
            f'reset_prefix_cache attempt {attempt} url={url} http={status} '
            f'elapsed={elapsed:.1f}s remaining={left:.1f}s body={body[:300]}',
            flush=True,
        )
        if ok:
            return True
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        time.sleep(min(_RESET_RETRY_S, left))


def reset_prefix_cache(base_url):
    del base_url
    deadline = time.monotonic() + _RESET_DEADLINE_S
    for url in _RESET_URLS:
        if not _reset_one(url, deadline):
            return False
    return True


def scrape(base_url):
    """读 Prometheus /metrics。Proxy 没有 /metrics；读 Prefill 和 Decode 并相加。"""
    del base_url
    chunks = []
    for url in (
        'http://10.230.0.109:9001/metrics',
        'http://127.0.0.1:9000/metrics',
    ):
        try:
            req = urllib.request.Request(url)
            if os.environ.get('OPENAI_API_KEY'):
                req.add_header('authorization', 'Bearer ' + os.environ['OPENAI_API_KEY'])
            with urllib.request.urlopen(req, timeout=10) as r:
                chunks.append(r.read().decode())
        except Exception:
            continue
    text = '\n'.join(chunks)
    if not text:
        return {}
    m = {}
    for line in text.splitlines():
        if line.startswith('#'):
            continue
        mm = re.match(r'^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN)$', line.strip())
        if mm and mm.group(3) != 'NaN':
            m[mm.group(1)] = m.get(mm.group(1), 0.0) + float(mm.group(3))
    return m


def delta(after, before, *names):
    for n in names:
        if n in after and n in before and math.isfinite(after[n]) and math.isfinite(before[n]) and after[n] >= before[n]:
            return after[n] - before[n]
    return None


def dataset_args(a, isl, osl, hit):
    """返回 (vllm bench 的数据集参数, 结果文件名前缀)。random 按矩阵造数据；其余数据集长度由数据决定，
    这里只控制输出长度（--output-len，配合 --ignore-eos）。"""
    kind, _, rest = a.dataset.partition(':')
    if kind == 'random':
        if hit is COLD:                       # 完全冷启动：没有共享前缀，全部随机
            return (['--dataset-name', 'random', '--random-input-len', str(isl), '--random-output-len', str(osl),
                     '--random-range-ratio', '0', '--random-prefix-len', '0'], f'isl{isl}_osl{osl}_cold')
        prefix = int(round(isl * hit))
        rand_in = max(1, isl - prefix)        # vLLM random 数据集：总长度 = 共享前缀 + 随机部分
        return (['--dataset-name', 'random', '--random-input-len', str(rand_in), '--random-output-len', str(osl),
                 '--random-range-ratio', '0', '--random-prefix-len', str(prefix)],
                f'isl{isl}_osl{osl}_hit{int(hit * 100)}')
    ol = [str(a.output_len)] if a.output_len else []
    if kind == 'hf':                          # hf:<repo 或本地路径>[:split[:subset]]
        parts = rest.split(':')
        x = ['--dataset-name', 'hf', '--dataset-path', parts[0], '--hf-split', parts[1] if len(parts) > 1 and parts[1] else 'train']
        if len(parts) > 2 and parts[2]:
            x += ['--hf-subset', parts[2]]
        if a.hf_name:
            x += ['--hf-name', a.hf_name]
        if ol:
            x += ['--hf-output-len'] + ol
        if a.skip_chat_template:
            x.append('--skip-chat-template')
        return x, 'hf_' + re.sub(r'\W+', '_', parts[0])[-40:]
    if kind == 'sharegpt':                    # sharegpt:<json 路径>
        return ['--dataset-name', 'sharegpt', '--dataset-path', rest] + (['--sharegpt-output-len'] + ol if ol else []), 'sharegpt'
    if kind == 'custom':                      # custom:<jsonl 路径>，每行 {"prompt": "..."}
        x = ['--dataset-name', 'custom', '--dataset-path', rest] + (['--custom-output-len'] + ol if ol else [])
        if a.skip_chat_template:
            x.append('--skip-chat-template')
        return x, 'custom'
    if kind == 'prefix':                      # prefix:<共享前缀长>:<后缀长>:<前缀个数>，模拟同一份系统提示 / 代码库上下文
        pl, sl, npf = (rest.split(':') + ['', '', ''])[:3]
        return (['--dataset-name', 'prefix_repetition', '--prefix-repetition-prefix-len', pl or '8000',
                 '--prefix-repetition-suffix-len', sl or '1000', '--prefix-repetition-num-prefixes', npf or '4',
                 '--prefix-repetition-output-len', str(a.output_len or osl)],
                f'prefix{pl}_{sl}_{npf}')
    raise SystemExit(f'不认识的 --dataset：{a.dataset}')


def ds_label(ds):
    """提交用的数据集名：custom:<…/realtext_3k.jsonl> 记为 realtext:3k（tools/build_realtext.py 生成的真实文本），其余原样"""
    m = re.match(r'^custom:.*?realtext_([\w.-]+)\.jsonl$', ds or '')
    return f'realtext:{m.group(1)}' if m else ds


def nominal_hit(a):
    """读不到服务端命中率时的预设值：prefix 数据集按前缀占比，其他真实数据集按 0"""
    if a.dataset.startswith('prefix:'):
        pl, sl = (a.dataset.split(':')[1:] + ['8000', '1000'])[:2]
        return round(100 * float(pl or 8000) / (float(pl or 8000) + float(sl or 1000)), 1)
    return 0


def parse_slo(s):
    """--slo 'ttft:3000,tpot:50' → (3000.0, 50.0)，单位 ms"""
    d = dict(x.split(':') for x in s.split(',') if ':' in x)
    return float(d.get('ttft', 3000)), float(d.get('tpot', 50))


def slo_fields(reqs, total, duration, slo, c=None):
    """reqs：[(ttft_ms, tpot_ms 或 None, 输出 token 数)]，只含成功的请求；total：发出的请求数（失败算不达标）"""
    t_ms, p_ms = slo
    good = [(f, t, o) for f, t, o in reqs if (c == 1 or f <= t_ms) and ((o == 1 and t is None) or (t is not None and 0 <= t <= p_ms))]
    if not total or not duration:
        return {}
    return {**({'slo_ttft_ignored': 1} if c == 1 else {}), 'slo_ttft': t_ms, 'slo_tpot': p_ms, 'slo_pct': round(100 * len(good) / total, 1),
            'good_tps': round(sum(o for _, _, o in good) / duration, 2), 'goodput': round(len(good) / duration, 3)}


def slo_from_detailed(res, total, slo, c=None):
    """从 vllm bench serve --save-detailed 的逐请求数据统计达标；ttfts / itls 的单位按中位数与 median_ttft_ms 对比判断"""
    ttfts, itls, outs = res.get('ttfts'), res.get('itls'), res.get('output_lens')
    if not ttfts or not outs:
        return {}
    errs = res.get('errors') or [''] * len(ttfts)
    med = statistics.median([x for x in ttfts if x and x > 0] or [0])
    k = 1000.0 if med and res.get('median_ttft_ms') and abs(med * 1000 - res['median_ttft_ms']) < abs(med - res['median_ttft_ms']) else 1.0
    reqs = []
    for i, f in enumerate(ttfts):
        o = outs[i] if i < len(outs) else 0
        if not f or f <= 0 or not o or (i < len(errs) and errs[i]):
            continue
        it = itls[i] if itls and i < len(itls) else None
        # MTP 一个 chunk 多个 token，不能用 mean(ITL)；按逐 token TPOT = (e2el-ttft)/(o-1)
        tp = (sum(it) * k / (o - 1)) if it and o > 1 else None
        latencies = res.get('latencies') or []
        if tp is None and o > 1 and i < len(latencies) and latencies[i] >= f:
            tp = (latencies[i] - f) * k / (o - 1)
        reqs.append((f * k, tp, o))
    return slo_fields(reqs, total, res.get('duration'), slo, c)


# ---------- 精度检查：固定题集 ardelva-qc-v1（由种子确定性生成，答案由脚本直接算出）----------
QC_SET = 'ardelva-qc-v1'
QC_TAIL = '\n\nThink as needed, then give only the final answer on the last line in the form: ANSWER: <answer>'


def qc_items():
    rnd = random.Random(20261103); items = []
    for _ in range(12):
        x, y, z = rnd.randint(1000, 9999), rnd.randint(12, 98), rnd.randint(100, 9999)
        items.append(('num', f'Compute {x} * {y} + {z}.', str(x * y + z)))
    for _ in range(8):
        b, n, out = rnd.randint(40, 400), rnd.randint(6, 48), rnd.randint(50, 900)
        items.append(('num', f'A warehouse has {b} boxes and each box holds {n} parts. {out} parts are shipped out. How many parts remain in the warehouse?', str(b * n - out)))
    for _ in range(4):
        xs = [rnd.randint(1, 30) for _ in range(8)]
        items.append(('num', f'What does this Python code print?\n```python\nxs = {xs}\nprint(sum(x * x for x in xs if x % 2 == 0))\n```', str(sum(x * x for x in xs if x % 2 == 0))))
    for _ in range(4):
        n = rnd.randint(8, 20); r = 1
        for i in range(1, n + 1):
            r = r * i % 1000
        items.append(('num', f'What does this Python code print?\n```python\nr = 1\nfor i in range(1, {n} + 1):\n    r = r * i % 1000\nprint(r)\n```', str(r)))
    for _ in range(6):
        xs = rnd.sample(range(-60, 200), 9)
        items.append(('list', 'Sort these integers in ascending order and give them comma-separated: ' + ', '.join(map(str, xs)) + '.', ','.join(map(str, sorted(xs)))))
    syl = ['ra', 'ten', 'mo', 'lis', 'ver', 'qua', 'dor', 'sel']
    for _ in range(6):
        w = ''.join(rnd.choice(syl) for _ in range(rnd.randint(3, 5))); ch = rnd.choice(sorted(set(w)))
        items.append(('num', f'How many times does the letter "{ch}" appear in the string "{w}"?', str(w.count(ch))))
    return items


def qc_parse(text):
    text = re.sub(r'<think>.*?</think>', '', text or '', flags=re.S)
    m = re.findall(r'ANSWER:\s*(.+)', text)
    return m[-1].strip().strip('`*. ') if m else None


def qc_norm(kind, v):
    if v is None:
        return None
    if kind == 'num':
        m = re.findall(r'-?\d[\d,]*', v)
        return m[-1].replace(',', '') if m else v
    if kind == 'list':
        return ','.join(re.findall(r'-?\d+', v))
    return v


def qc_ask(a, prompt):
    body = json.dumps({'model': a.served_model_name or a.model, 'messages': [{'role': 'user', 'content': prompt}],
                       'temperature': 0, 'max_tokens': a.accuracy_max_tokens}).encode()
    req = urllib.request.Request(a.base_url.rstrip('/') + '/v1/chat/completions', data=body, method='POST',
                                 headers={'content-type': 'application/json'})
    if os.environ.get('OPENAI_API_KEY'):
        req.add_header('authorization', 'Bearer ' + os.environ['OPENAI_API_KEY'])
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            msg = json.loads(r.read().decode())['choices'][0]['message']
        return msg.get('content') or msg.get('reasoning_content') or msg.get('reasoning') or ''
    except Exception as e:
        return f'ERROR {e}'


def run_accuracy(a, outdir):
    from concurrent.futures import ThreadPoolExecutor
    items = qc_items()
    if getattr(a, 'profile', None) == 'smoke':
        items = [items[i] for i in [0, 5, 12, 18, 20, 25, 30, 37]]
    print(f'== 精度检查 {QC_SET}：{len(items)} 题，temperature 0，{a.accuracy_par} 路并行', flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.accuracy_par) as ex:
        texts = list(ex.map(lambda it: qc_ask(a, it[1] + QC_TAIL), items))
    answers = [qc_norm(k, qc_parse(t)) for (k, _, _), t in zip(items, texts)]
    ok = [ans == qc_norm(k, gold) for (k, _, gold), ans in zip(items, answers)]
    qc_set = QC_SET + ('-smoke8' if len(items) == 8 else '')
    res = {'acc_set': qc_set, 'acc_n': len(items), 'acc_pct': round(100 * sum(ok) / len(items), 1)}
    if a.accuracy_ref:
        ref = json.loads(Path(a.accuracy_ref).read_text())
        if ref.get('set') == qc_set and len(ref.get('answers', [])) == len(items):
            res['acc_ref_pct'] = round(100 * sum(x == y for x, y in zip(answers, ref['answers'])) / len(items), 1)
        else:
            print('  参考答案文件的题集版本不符，跳过逐题比对', file=sys.stderr)
    if a.accuracy_save:
        Path(a.accuracy_save).write_text(json.dumps({'set': qc_set, 'model': a.model, 'date': date.today().isoformat(), 'answers': answers}, ensure_ascii=False, indent=1))
    (outdir / 'ardelva_accuracy.json').write_text(json.dumps({**res, 'detail': [
        {'q': q[:120], 'gold': g, 'got': ans, 'ok': o} for (_, q, g), ans, o in zip(items, answers, ok)]}, ensure_ascii=False, indent=1))
    wrong = [i + 1 for i, o in enumerate(ok) if not o]
    print(f"    → 答对 {res['acc_pct']}%" + (f"，与参考答案一致 {res['acc_ref_pct']}%" if 'acc_ref_pct' in res else '') +
          (f"；错题 {wrong}" if wrong else '') + f' · 用时 {time.time() - t0:.0f}s（明细 {outdir / "ardelva_accuracy.json"}）', flush=True)
    return res


def run_logged(cmd, path, a, cwd=None):
    timeout = max(0.1, getattr(a, '_deadline', time.monotonic() + a.point_timeout) - time.monotonic())
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        def text(v):
            return v.decode(errors='replace') if isinstance(v, bytes) else v or ''
        path.write_text(text(e.stdout) + '\n' + text(e.stderr) + '\nTIMEOUT: stop suite; ensure outstanding server requests have drained before retry.\n')
        raise
    path.write_text((result.stdout or '') + '\n' + (result.stderr or ''))
    return result


def run_point(a, isl, osl, hit, c, outdir, rate=None):
    dargs, tag = dataset_args(a, isl, osl, hit)
    if rate:   # 按速率：请求数 = 速率 × 时长，c 为并发上限
        nreq = max(a.min_requests, int(round(rate * a.rate_seconds)))
        name = f'{tag}_r{rate:g}.json'
    else:
        nreq = max(a.min_requests, a.req_per_conc * c)
        name = f'{tag}_c{c}.json'

    nreq = getattr(a, '_num_requests', nreq)
    identity = json.dumps([a.dataset, isl, osl, a.output_len, hit, c, rate, a.seed], sort_keys=True)
    name = f'{tag}_{hashlib.sha256(identity.encode()).hexdigest()[:12]}_{uuid.uuid4().hex[:8]}.json'
    cold = a.dataset == 'random' and hit is COLD
    if cold and not getattr(a, '_strict_cache', False):   # 独立种子：不与前面任何点、也不与自己的预热生成同样的提示词
        a._cold_n = getattr(a, '_cold_n', 0) + 1
        seed_m, seed_w = a.seed + 100003 * a._cold_n, a.seed + 100003 * a._cold_n + 7
    else:
        seed_m, seed_w = a.seed, a.seed + 7919

    def cmd(n, save):
        x = [a.vllm, 'bench', 'serve', '--backend', a.backend, '--base-url', a.base_url, '--endpoint', a.endpoint,
             '--model', a.model] + dargs + (['--ignore-eos'] if a.dataset == 'random' or a.output_len else []) + [
             '--num-prompts', str(n), '--max-concurrency', str(c), '--request-rate', f'{rate:g}' if rate and save else 'inf',
             '--percentile-metrics', 'ttft,tpot,itl,e2el', '--metric-percentiles', '50,99', '--seed', str(seed_m if save else seed_w)]
        if rate and save and a.burstiness != 1.0:
            x += ['--burstiness', str(a.burstiness)]
        if a.tokenizer:
            x += ['--tokenizer', a.tokenizer]
        if a.served_model_name:
            x += ['--served-model-name', a.served_model_name]
        if a.extra:
            x += shlex.split(a.extra)
        if save:
            x += ['--save-result', '--save-detailed', '--result-dir', str(outdir), '--result-filename', name]
        return x

    # 预热：同样的负载跑少量请求，不计入结果（也让共享前缀进入缓存）
    if cold:
        reset_prefix_cache(a.base_url)   # vLLM 以 VLLM_SERVER_DEV_MODE=1 启动才开放；不可用时靠独立种子
    if a.warmup > 0:
        print(f'  预热 C{c if not rate else min(c, 8)} …', flush=True)
        warm = subprocess.run(cmd(max(c if not rate else min(c, 8), a.warmup), False), capture_output=True, text=True, timeout=max(0.1, getattr(a, '_deadline', time.monotonic() + a.point_timeout) - time.monotonic()))
        if warm.returncode:
            raise RuntimeError('预热失败：' + warm.stderr[-1000:])
    reset_ok = reset_prefix_cache(a.base_url) if getattr(a, '_strict_cache', False) or cold else False
    if getattr(a, '_strict_cache', False) and not reset_ok:
        raise RuntimeError('无法清理前缀缓存；不能验证本档缓存协议')
    before = scrape(a.base_url)
    print(f'  测量 {tag} ' + (f'速率={rate:g}/s（并发上限 {c}）' if rate else f'C={c}') + f' 请求数={nreq}', flush=True)
    t0 = time.time()
    p = run_logged(cmd(nreq, True), outdir / (name + '.log'), a)
    if p.returncode != 0 or not (outdir / name).exists():
        err = (p.stdout or '')[-2000:] + '\n' + (p.stderr or '')[-2000:]
        print(err, file=sys.stderr)
        if 'chat_template' in err or 'chat template' in err:
            a._tmpl_err = True
            print('  ✗ tokenizer 没有 chat_template：用 --tokenizer 指向带对话模板的 tokenizer 目录（原厂 HF 仓库即可），'
                  '或加 --skip-chat-template 直接发原文（接受长度会与正式对话略有差异）', file=sys.stderr, flush=True)
        else:
            print(f'  ✗ 测量失败（rc={p.returncode}）', file=sys.stderr, flush=True)
        return None
    after = scrape(a.base_url)
    res = json.loads((outdir / name).read_text())
    done = res.get('completed') or 0
    a._last_raw = res
    a._last_raw_file = str(outdir / name)
    if not done:
        raise RuntimeError('测量没有成功请求')
    row = {
        'isl': round(res['total_input_tokens'] / done) if done else isl,
        'osl': round(res['total_output_tokens'] / done) if done else osl,
        'hit': '',
        'c': c, 'nreq': res.get('num_prompts', nreq),
        'out_tps': round(res['output_throughput'], 2),
        'ttft_p50': round(res['median_ttft_ms'], 2), 'tpot_p50': round(res['median_tpot_ms'], 3),
        'ttft_p99': round(res.get('p99_ttft_ms', 0), 2) or '', 'tpot_p99': round(res.get('p99_tpot_ms', 0), 3) or '',
        'total_tps': round(res.get('total_token_throughput', 0), 2) or '',
        'success': round(100 * done / res.get('num_prompts', nreq), 2) if res.get('num_prompts') else '',
        'accept': '',
        'ds': getattr(a, '_dataset_label', ds_label(a.dataset) if a.dataset != 'random' else ('random:cold' if cold else 'random')),
    }
    if rate:
        row['rate'] = rate
    row.update(slo_from_detailed(res, res.get('num_prompts', nreq), a.slo, c))
    # 服务端实测命中率（vLLM V1 指标名；不同版本名字略有差别，取到哪个用哪个）
    hits = delta(after, before, 'vllm:prefix_cache_hits_total', 'vllm:prefix_cache_hits', 'vllm:gpu_prefix_cache_hits_total')
    qs = delta(after, before, 'vllm:prefix_cache_queries_total', 'vllm:prefix_cache_queries', 'vllm:gpu_prefix_cache_queries_total')
    if hits is not None and qs and 0 <= hits <= qs:
        row['hit'] = round(100 * hits / qs, 1)
    row['hit_source'] = 'measured' if row['hit'] != '' else 'unknown'
    row['cache_reset'] = reset_ok
    res['ardelva'] = {'dataset': row['ds'], 'hit': row['hit'], 'hit_source': row['hit_source'], 'cache_reset': reset_ok, 'seed': seed_m, 'rate': rate, 'concurrency': c, 'cache_hits': hits, 'cache_queries': qs}
    if getattr(a, 'profile', 'custom') in ('formal', 'smoke'):
        res['ardelva'].update(profile=a.profile, protocol=PROFILE_PROTOCOL)
    (outdir / name).write_text(json.dumps(res, ensure_ascii=False))
    # 投机解码平均接受长度 = 1 + 接受 token 数 / 草稿次数
    acc = delta(after, before, 'vllm:spec_decode_num_accepted_tokens_total', 'vllm:spec_decode_num_accepted_tokens')
    drafts = delta(after, before, 'vllm:spec_decode_num_drafts_total', 'vllm:spec_decode_num_drafts')
    if acc is not None and drafts:
        row['accept'] = round(1 + acc / drafts, 2)
    print(f'    → {row["out_tps"]} tok/s · TTFT p50 {row["ttft_p50"]} ms · TPOT p50 {row["tpot_p50"]} ms · '
          f'命中 {row["hit"]}%' + (f' · 达标 {row["slo_pct"]}%（达标产能 {row["good_tps"]} tok/s）' if 'slo_pct' in row else '') +
          f' · 用时 {time.time() - t0:.0f}s', flush=True)
    return row


def mt_spec(ds):
    """multiturn:<起始>:<每轮新增>:<轮数>[:<每轮输出>[:<共享前缀>]]"""
    v = [int(x) for x in ds.split(':')[1:] if x != '']
    start, step, rounds = (v + [60000, 5000, 5])[:3] if len(v) < 3 else v[:3]
    out = v[3] if len(v) > 3 else 500
    common = v[4] if len(v) > 4 else min(15000, start // 4)
    user = step - out
    prefix = start - max(common, user)   # vLLM 工具的首轮：共享前缀算在首轮用户消息的长度里，独有前缀另加
    if user <= 0 or prefix <= 0:
        raise SystemExit(f'multiturn 参数不合理：每轮新增 {step} 要大于输出 {out}，起始 {start} 要大于共享前缀 {common} 和每轮用户消息 {user}')
    return dict(start=start, step=step, rounds=rounds, out=out, common=common, user=user, prefix=prefix,
                label=f'multiturn:{start}+{step}x{rounds}')


def mt_nominal_hit(sp):
    """读不到服务端命中率时的理论值（按 token 加权）：首轮只命中共享前缀，之后每轮命中上一轮的全部上下文"""
    inp = [sp['start'] + k * sp['step'] for k in range(sp['rounds'])]
    hit = [sp['common']] + [x - sp['user'] for x in inp[1:]]
    return round(100 * sum(hit) / sum(inp), 1)


MT_PATCHES = [   # 对 vLLM 多轮工具的两处修补（幂等，带标记）
    ('        payload["max_tokens"] = max_tokens\n',
     '        payload["max_tokens"] = max_tokens\n        payload["ignore_eos"] = True  # ardelva patch: fixed output length, like --ignore-eos\n'),
    ('                    delta = data["choices"][0]["delta"]\n',
     '                    delta = data["choices"][0]["delta"]\n'
     '                    # ardelva patch: reasoning-parser servers stream thinking as delta.reasoning(_content); count it as output\n'
     '                    _txt = delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content")\n'
     '                    if _txt:\n                        delta = {"content": _txt}\n'),
]


def mt_tool(a):
    """vLLM 的多轮压测工具：下载固定版本（或从 --mt-dir 拷贝）到缓存目录，再打两处补丁：
    固定输出长度（ignore_eos）、开了 reasoning parser 时把 reasoning 增量也算作输出"""
    d = Path.home() / '.cache' / 'ardelva' / ('vllm_multi_turn_' + MT_COMMIT[:12] + ('_local' if a.mt_dir else ''))
    d.mkdir(parents=True, exist_ok=True)
    for f in MT_FILES:
        if (d / f).exists():
            continue
        if a.mt_dir:
            (d / f).write_bytes((Path(a.mt_dir) / f).read_bytes())
        else:
            url = f'https://raw.githubusercontent.com/vllm-project/vllm/{MT_COMMIT}/benchmarks/multi_turn/{f}'
            print(f'  下载 {url}', flush=True)
            (d / f).write_bytes(urllib.request.urlopen(url, timeout=60).read())
    main = d / MT_FILES[0]
    src = main.read_text()
    if 'ardelva patch' not in src:
        for old, new in MT_PATCHES:
            if old not in src:
                raise SystemExit(f'多轮工具版本不符，找不到需要修补的位置：{old.strip()[:60]}（用固定版本或更新本脚本）')
            src = src.replace(old, new, 1)
        main.write_text(src)
    return main


def mt_corpus(path, tokens, seed):
    """生成足够长的语料（伪词）。多轮工具从语料里切片拼出每段上下文，内容由语料决定；
    每个测量点用不同的种子，否则同样的会话会命中上一个点（或冒烟测试）留在服务端的前缀缓存"""
    rnd = random.Random(seed); syl = ['ka', 'lo', 'mi', 'ten', 'ra', 'sul', 've', 'dor', 'an', 'qui', 'pe', 'zo', 'ri', 'mon', 'tal', 'es', 'vin', 'cor', 'ul', 'ba']
    words = [''.join(rnd.choice(syl) for _ in range(rnd.randint(1, 3))) for _ in range(4000)]
    with open(path, 'w') as f:
        written = 0
        while written < tokens * 9:   # 按每 token 至多约 9 个字符估，任何分词器都够用
            line = ' '.join(rnd.choice(words) for _ in range(40)) + '.\n'
            f.write(line); written += len(line)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))] if xs else None


def run_mt_point(a, c, outdir):
    sp = mt_spec(a.dataset)
    tool = mt_tool(a)
    nconv = max(8, math.ceil(getattr(a, '_num_requests', 2 * c * sp['rounds']) / sp['rounds']))
    tag = f'mt_c{c}_{uuid.uuid4().hex[:12]}'
    corpus = outdir / f'{tag}_corpus.txt'
    mt_corpus(corpus, sp['common'] + nconv * (sp['prefix'] + 50) + sp['rounds'] * 2 * sp['user'] + 20000, f'{a.seed}-{c}')
    conf = outdir / f'{tag}_config.json'
    d = lambda v: {'distribution': 'constant', 'value': v}
    conf.write_text(json.dumps({'filetype': 'generate_conversations', 'num_conversations': nconv, 'text_files': [str(corpus)],
        'prompt_input': {'num_turns': d(2 * sp['rounds']), 'common_prefix_num_tokens': d(sp['common']),
                         'prefix_num_tokens': d(sp['prefix']), 'num_tokens': d(sp['user'])},
        'prompt_output': {'num_tokens': d(sp['out'])}}, indent=2))
    stats = outdir / f'{tag}_stats.json'
    cmd = [sys.executable, str(tool), '-m', a.tokenizer or a.model, '--served-model-name', a.served_model_name or a.model,
           '-u', a.base_url, '-i', str(conf), '-p', str(c), '-k', str(c), '--seed', str(a.seed),
           '--limit-min-tokens', str(sp['out']), '--limit-max-tokens', str(sp['out']), '--request-timeout-sec', '1800',
           '--stats-json-output', str(stats), '--max-retries', '0']
    if os.environ.get('OPENAI_API_KEY'):   # vLLM 用 --api-key 启动时
        cmd += ['--api-key', os.environ['OPENAI_API_KEY']]
    reset_ok = reset_prefix_cache(a.base_url)
    if getattr(a, '_strict_cache', False) and not reset_ok:
        raise RuntimeError('多轮测量无法清理前缀缓存')
    before = scrape(a.base_url)
    print(f"  测量 {sp['label']} C={c} 会话={nconv}", flush=True)
    t0 = time.time()
    started = time.monotonic()
    p = run_logged(cmd, outdir / f'{tag}.log', a, cwd=str(tool.parent))
    wall_seconds = time.monotonic() - started
    if p.returncode != 0 or not stats.exists():
        print(p.stdout[-2000:], p.stderr[-3000:], sep='\n', file=sys.stderr)
        return None
    after = scrape(a.base_url)
    reqs = [r for r in json.loads(stats.read_text()) if r.get('ttft_ms', -1) > 0]
    if not reqs:
        return None
    span = wall_seconds  # 包括初始化、失败等待及收尾；不能只用成功请求的时间窗口
    planned = nconv * sp['rounds']
    outs = sum(r['output_num_tokens'] for r in reqs); ins = sum(r['input_num_tokens'] for r in reqs)
    tpot = [(r['latency_ms'] - r['ttft_ms']) / max(1, r['output_num_tokens'] - 1) for r in reqs]
    ttft = [r['ttft_ms'] for r in reqs]
    first = [r['ttft_ms'] for r in reqs if r['input_num_turns'] <= 1]
    later = [r['ttft_ms'] for r in reqs if r['input_num_turns'] > 1]
    row = {'isl': round(ins / len(reqs)), 'osl': round(outs / len(reqs)),
           'hit': '',
           'c': c, 'nreq': planned, 'out_tps': round(outs / span, 2),
           'ttft_p50': round(pct(ttft, 50), 2), 'tpot_p50': round(pct(tpot, 50), 3),
           'ttft_p99': round(pct(ttft, 99), 2), 'tpot_p99': round(pct(tpot, 99), 3),
           'total_tps': round((ins + outs) / span, 2), 'success': round(100 * len(reqs) / planned, 2), 'accept': '',
           'ttft_t1': round(statistics.median(first), 1) if first else '', 'ttft_tn': round(statistics.median(later), 1) if later else '',
           'ds': sp['label']}
    row.update(slo_fields([(r['ttft_ms'], t, r['output_num_tokens']) for r, t in zip(reqs, tpot)], planned, span, a.slo, c))
    hits = delta(after, before, 'vllm:prefix_cache_hits_total', 'vllm:prefix_cache_hits', 'vllm:gpu_prefix_cache_hits_total')
    qs = delta(after, before, 'vllm:prefix_cache_queries_total', 'vllm:prefix_cache_queries', 'vllm:gpu_prefix_cache_queries_total')
    if hits is not None and qs and 0 <= hits <= qs:
        row['hit'] = round(100 * hits / qs, 1)
    acc = delta(after, before, 'vllm:spec_decode_num_accepted_tokens_total', 'vllm:spec_decode_num_accepted_tokens')
    drafts = delta(after, before, 'vllm:spec_decode_num_drafts_total', 'vllm:spec_decode_num_drafts')
    if acc is not None and drafts:
        row['accept'] = round(1 + acc / drafts, 2)
    row['hit_source'] = 'measured' if row['hit'] != '' else 'unknown'
    row['cache_reset'] = reset_ok
    by_conv = {}
    for r in reqs:
        by_conv[r['conversation_id']] = by_conv.get(r['conversation_id'], 0) + 1
    row['conversation_success'] = round(100 * sum(n >= sp['rounds'] for n in by_conv.values()) / nconv, 2)
    a._last_raw = {'duration': span, 'num_prompts': planned, 'completed': len(reqs), 'ttfts': [r['ttft_ms'] / 1000 for r in reqs], 'latencies': [r['latency_ms'] / 1000 for r in reqs], 'output_lens': [r['output_num_tokens'] for r in reqs], 'input_lens': [r['input_num_tokens'] for r in reqs], 'median_ttft_ms': statistics.median(ttft)}
    a._last_raw['ardelva'] = {'cache_hits': hits, 'cache_queries': qs}
    summary_file = outdir / f'{tag}_summary.json'
    summary_file.write_text(json.dumps(a._last_raw))
    a._last_raw_file = str(summary_file)
    print(f"    → {row['out_tps']} tok/s · 平均输入 {row['isl']} · 命中 {row['hit']}% · TTFT 首轮 {row['ttft_t1']} ms / 后续 {row['ttft_tn']} ms · "
          f"TPOT p50 {row['tpot_p50']} ms · 用时 {time.time() - t0:.0f}s", flush=True)
    return row


def rows_from_csv(path):
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            row = {}
            for k in CSV_COLS:
                v = (r.get(k) or '').strip()
                if v == '':
                    continue
                row[k] = v if k == 'ds' else (float(v) if '.' in v or 'e' in v.lower() else int(v))
            if row:
                rows.append(row)
    return rows


def rows_from_json(paths, a):
    """把 `vllm bench serve --save-result` 的结果 JSON 转成测量点。并发取 max_concurrency；
    命中率只保留本脚本记录的实测值；原始 vLLM 结果无缓存观测时记未知"""
    files = []
    for p in paths:
        p = Path(p)
        files += sorted(p.glob('*.json')) if p.is_dir() else [p]
    rows = []
    for fp in files:
        try:
            res = json.loads(fp.read_text())
        except Exception:
            continue
        if 'output_throughput' not in res:
            continue
        done = res.get('completed') or 0
        meta = res.get('ardelva') or {}
        if meta.get('protocol') == PROFILE_PROTOCOL:
            raise SystemExit(f'{fp}: 这是正式/冒烟的单窗口原始文件；请导入同实验的 ardelva_points.csv，保留完整聚合与身份')
        c = res.get('max_concurrency') or meta.get('concurrency') or (int(re.search(r'_c(\d+)', fp.name).group(1)) if re.search(r'_c(\d+)', fp.name) else None)
        if not c or not done:
            print(f'  跳过 {fp.name}：缺少并发或完成数', file=sys.stderr); continue
        rows.append({
            'isl': round(res['total_input_tokens'] / done), 'osl': round(res['total_output_tokens'] / done),
            'hit': meta.get('hit', ''), 'c': int(c), 'nreq': res.get('num_prompts', done),
            'out_tps': round(res['output_throughput'], 2), 'ds': a.ds or meta.get('dataset') or ('random:cold' if 'cold' in fp.name else 'random'),
            'ttft_p50': round(res['median_ttft_ms'], 2), 'tpot_p50': round(res['median_tpot_ms'], 3),
            **({'ttft_p99': round(res['p99_ttft_ms'], 2)} if res.get('p99_ttft_ms') else {}),
            **({'tpot_p99': round(res['p99_tpot_ms'], 3)} if res.get('p99_tpot_ms') else {}),
            **({'total_tps': round(res['total_token_throughput'], 2)} if res.get('total_token_throughput') else {}),
            **({'success': round(100 * done / res['num_prompts'], 2)} if res.get('num_prompts') else {}),
        })
        row = rows[-1]
        rate = res.get('request_rate', meta.get('rate'))
        if rate not in (None, 'inf') and math.isfinite(float(rate)):
            row['rate'] = float(rate)
        row.update(slo_from_detailed(res, row['nreq'], getattr(a, 'slo', (3000, 50))))
    rows.sort(key=lambda r: (r['isl'], r['c']))
    return rows


def check_keys(a):
    """提交前校验三把 key：必须从部署测算「方案标识」复制（网络不通时跳过，提交时服务器还会再查）"""
    q = urllib.parse.urlencode({'m': a.model_key, 'd': a.deploy_key, 'h': a.hw_key})
    try:
        req = urllib.request.Request(a.site.rstrip('/') + '/api/keycheck?' + q, headers={'user-agent': UA})
        with urllib.request.urlopen(req, timeout=15) as r:
            j = json.loads(r.read().decode())
    except Exception as e:
        print(f'（未能预检 key：{e}；提交时再校验）', file=sys.stderr)
        return
    if not j.get('ok'):
        print('三把 key 不是部署测算的格式，部署测算匹配不到这条实测：', file=sys.stderr)
        for p in j.get('problems', []):
            print('  - ' + p, file=sys.stderr)
        print(j.get('hint', ''), file=sys.stderr)
        sys.exit(2)


def is_v3_protocol(protocol):
    return protocol in ('ardelva-capacity-v3', 'ardelva-capacity-v3-inkling-native-reasoning-v4')


def public_report(report, keys):
    """Publish structured evidence; keep batch files, server configuration and raw text local."""
    def pick(value, fields):
        return {k: value[k] for k in fields.split() if k in (value or {})}
    result = pick(report, 'protocol profile engine status script_sha256 client_version csv_sha256 budget')
    if report.get('keys') and report['keys'] != keys:
        raise SystemExit('报告中的三把 key 与提交配置不一致')
    result['keys'] = keys
    result['configuration'] = pick(report.get('configuration'), 'seed min_requests min_seconds point_timeout max_concurrency model_revision tokenizer_revision skip_accuracy text_32k_ttft_ms slo slo_min slo_target slo_relative_tolerance success_min settle_seconds explore_requests explore_seconds confirm_windows max_confirm_windows speed_requests speed_seconds speed_tokens boundary_margin stability_tolerance early_fail_margin confirmation_policy capacity_confirmation continuation_extra_points')
    if report.get('continuation'):result['continuation']=pick(report['continuation'],'report_sha256 script_sha256 fingerprint')
    result['accuracy'] = pick(report.get('accuracy'), 'acc_set acc_n acc_pct acc_ref_pct')
    metric_fields = 'isl osl hit nreq completed duration windows success out_tps total_tps ttft_p50 ttft_p99 tpot_p50 tpot_p99 slo_known slo_ttft_ignored slo_ttft slo_tpot slo_pct good_tps goodput accept ttft_t1 ttft_tn conversation_success peak_ok decode_tps_p50 e2e_p50_ms e2e_p99_ms output_p50 output_p95 finish_stop finish_length token_count_source capacity_ok generated_tokens visible_tokens reasoning_tokens visible_ttft_p50_ms visible_ttft_p99_ms no_visible_response raw_slo_pct first_slo_pct continuation_slo_pct visible_tps'
    result['points'] = []
    for point in report.get('points', []):
        p = pick(point, 'id workload c dataset_label status metrics p99_note comparison stage purpose measurement_script_sha256 source_exploration')
        p['metrics'] = pick(point.get('metrics'), metric_fields)
        if is_v3_protocol(report.get('protocol')):
            p['evidence'] = [dict(status=e['status'], metrics=pick(e.get('metrics'), metric_fields if report.get('protocol') == 'ardelva-capacity-v3-inkling-native-reasoning-v4' or point.get('identity',{}).get('dataset_revision')==CODE_PROTOCOL else 'completed duration success slo_known slo_ttft_ignored slo_pct generated_tokens decode_tps_p50 nreq visible_tokens reasoning_tokens visible_ttft_p50_ms visible_ttft_p99_ms no_visible_response'), timing=pick(e.get('timing'), 'reset warmup measurement issuance drain wall'), **pick(e, 'measurement_script_sha256 source_report_sha256')) for e in point.get('evidence', [])]
        if point.get('comparison'):
            p['comparison'] = pick(point['comparison'], 'state baseline_point')
            p['comparison']['percent_change'] = pick(point['comparison'].get('percent_change'), 'out_tps good_tps ttft_p50 tpot_p50')
        p['identity'] = pick(point.get('identity'), 'protocol model tokenizer model_revision tokenizer_revision backend endpoint source workload input output seed spec cache slo slo_policy success_min slo_min slo_target slo_relative_tolerance capacity_confirmation skip_template hw_key deploy_key dataset_revision template_mode temperature thinking max_tokens ignore_eos token_count_source output_policy sampling purpose sampling_config reasoning_effort thinking_token_budget_ceiling answer_reserve_fraction thinking_budget_scope empty_text_timing ttft_channel code_protocol corpus_sha256 task_sha256 chat_template_kwargs thinking_token_budget code_first_ttft_ms')
        result['points'].append(p)
    return result


def post(a, rows):
    if len(rows) > MAX_POINTS:
        raise SystemExit(f'提交有 {len(rows)} 点，超过 {MAX_POINTS}；请明确拆分，未提交任何点')
    if any(r.get('hit', '') == '' and not str(r.get('ds', '')).startswith('natural:') and not is_v3_protocol(getattr(a, '_publication_report', {}).get('protocol')) for r in rows):
        raise SystemExit('提交已停止：部分点没有实测缓存命中率，当前官网字段要求该数据；本地结果已保存')
    data = {'date': a.date or date.today().isoformat(), 'submitter': a.submitter, 'engine': a.engine,
            'tool': a.tool or f'vllm bench serve (ardelva_bench.py, {a.dataset}{" + " + a.hf_coding if a.hf_coding else ""}, --max-concurrency C)'[:120],
            'points': [{k: v for k, v in r.items() if v != ''} for r in rows]}
    if getattr(a, '_publication_profile', None):
        data['profile'] = a._publication_profile
        data['protocol'] = getattr(a, '_publication_report', {}).get('protocol', PROFILE_PROTOCOL)
    if a.spec:
        data['spec'] = a.spec
    if a.link:
        data['link'] = a.link
    skipped = getattr(a, '_skipped', [])
    if a.notes or skipped:
        data['notes'] = '; '.join(([a.notes] if a.notes else []) + skipped)
    if getattr(a, 'acc', None):
        data.update({k: v for k, v in a.acc.items() if k in ('acc_set', 'acc_n', 'acc_pct', 'acc_ref_pct')})
    payload = {'keys': {'modelKey': a.model_key, 'deployKey': a.deploy_key, 'hwKey': a.hw_key}, 'data': data}
    if getattr(a, '_publication_report', None):
        data['report'] = public_report(a._publication_report, payload['keys'])
    if a.new_record or 'report' in data:
        payload['mode'] = 'new'
    body = json.dumps(payload).encode()
    req = urllib.request.Request(a.site.rstrip('/') + '/api/results', data=body, method='POST',
                                 headers={'content-type': 'application/json', 'user-agent': UA})
    if os.environ.get('ARDELVA_KEY'):
        req.add_header('x-ardelva-key', os.environ['ARDELVA_KEY'])
    tok = a.token or os.environ.get('ARDELVA_TOKEN')
    if tok:   # 个人令牌（ardelva.ai/me 生成）：记录归在你的账号下
        req.add_header('x-ardelva-token', tok)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            j = json.loads(r.read().decode())
            if j.get('merged'):
                print(f"已合并进记录 #{j['id']}：覆盖 {j['replaced']} 个点，新增 {j['added']} 个点，现共 {j['points']} 个点")
            else:
                print(f"已提交：记录 #{j.get('id')}{'（已核验）' if j.get('verified') else '（读者提交）'}")
    except urllib.error.HTTPError as e:
        print('提交失败：', e.code, e.read().decode(), file=sys.stderr)
        if e.code == 401:
            print('提交需要登录：在 https://ardelva.ai/zh/me/ 生成个人令牌，用 --token ardl_… 或环境变量 ARDELVA_TOKEN 提交', file=sys.stderr)
        raise SystemExit(4)
    except urllib.error.URLError as e:
        raise SystemExit(f'提交失败：{e}')


# ---------- 有界正式 / 冒烟方案 ----------
PROFILE_PROTOCOL = 'ardelva-capacity-v2'


def file_digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


# Natural generation is a separate protocol: no fixed-length/EOS override.
NATURAL_VERSION = 'ardelva-natural-v1'


def natural_prompts(kind):
    """Versioned 128-prompt bank per category, interleaved rather than topic-blocked."""
    if kind == 'chat':
        topics = ['refrigerators', 'solar panels', 'rainbows', 'ocean tides', 'volcanoes', 'vaccines',
                  'sleep', 'photosynthesis', 'batteries', 'heat pumps', 'bridges', 'satellites',
                  'composting', 'water filtration', 'public libraries', 'urban parks', 'public transport',
                  'remote work', 'team meetings', 'learning a language', 'budgeting', 'time management',
                  'food preservation', 'biodiversity', 'recycling', 'weather forecasts', 'digital privacy',
                  'maps', 'museums', 'music practice', 'community gardens', 'electric bicycles']
        styles = ['Explain {topic} to a curious beginner with concrete examples.',
                  'Write a short story in which {topic} plays an important role.',
                  'What are three common misconceptions about {topic}? Explain the corrections.',
                  'Write a concise practical guide to understanding {topic}, with benefits and limitations.']
    else:
        topics = ['an LRU cache', 'a quoted CSV line parser', 'Dijkstra shortest paths', 'a binary heap',
                  'a trie with prefix search', 'a token bucket rate limiter', 'a bounded queue',
                  'a topological sort with cycle detection', 'a JSON tree walker', 'a log level filter',
                  'run length encoding and decoding', 'a sliding window average', 'an interval merger',
                  'a URL query parser', 'a pagination helper', 'an exponential backoff calculator',
                  'a fixed size ring buffer', 'a path normalizer', 'a dependency resolver',
                  'a matrix multiplication function', 'a duplicate file content detector', 'a word frequency counter',
                  'a markdown heading extractor', 'an edit distance function', 'a transaction ledger',
                  'a date range overlap checker', 'a configuration validator', 'an event subscription registry',
                  'a bounded worker pool', 'a retry wrapper', 'a streaming checksum utility', 'an A star path finder']
        styles = ['Implement {topic} in Python. Include edge cases and unit tests.',
                  'Implement {topic} in TypeScript with types and a usage example.',
                  'Implement {topic} in Rust with error handling and tests.',
                  'Implement {topic} in Go with comments and table-driven tests.']
    return [style.format(topic=topic) for topic in topics for style in styles]


def natural_request(a, prompt, deadline):
    """Count usage tokens, never SSE chunks. Missing usage is a failed measurement."""
    body = dict(model=a.served_model_name or a.model, messages=[dict(role='user', content=prompt)],
                temperature=0, max_tokens=512, ignore_eos=False, stream=True,
                stream_options={'include_usage': True}, chat_template_kwargs={'thinking': False, 'enable_thinking': False})
    headers = {'Content-Type': 'application/json'}
    key = getattr(a, 'api_key', None) or os.environ.get('OPENAI_API_KEY')
    if key:
        headers['Authorization'] = 'Bearer ' + key
    req = urllib.request.Request(a.base_url.rstrip('/') + '/v1/chat/completions',
                                 data=json.dumps(body).encode(), headers=headers)
    start = time.monotonic()
    first = last = usage = finish = None
    done = False
    try:
        if start >= deadline:
            raise TimeoutError('natural point deadline exceeded before request')
        with urllib.request.urlopen(req, timeout=max(.01, min(60, deadline-start))) as response:
            for line in response:
                if time.monotonic() >= deadline:
                    raise TimeoutError('natural point deadline exceeded')
                if not line.startswith(b'data:'):
                    continue
                payload = line[5:].strip()
                if payload == b'[DONE]':
                    done = True
                    break
                event = json.loads(payload)
                if event.get('error'):
                    raise ValueError('stream returned an error')
                usage = event.get('usage') or usage
                for choice in event.get('choices', []):
                    delta = choice.get('delta') or {}
                    if delta.get('reasoning_content') or delta.get('reasoning'):
                        raise ValueError('server returned reasoning with thinking disabled')
                    if delta.get('content'):
                        last = time.monotonic()
                        first = first or last
                    finish = choice.get('finish_reason') or finish
        elapsed = time.monotonic() - start
        if not done or finish not in ('stop', 'length') or first is None:
            raise ValueError('incomplete or unsupported natural response')
        inp, out = (usage or {}).get('prompt_tokens'), (usage or {}).get('completion_tokens')
        if any(type(v) is not int or v < 1 for v in (inp, out)) or out > 512:
            raise ValueError('missing/invalid server token usage')
        if ((usage or {}).get('completion_tokens_details') or {}).get('reasoning_tokens', 0):
            raise ValueError('server reported reasoning tokens with thinking disabled')
        return dict(input=inp, output=out, ttft=first-start, latency=elapsed,
                    decode_seconds=last-first, finish=finish, error='')
    except Exception as e:
        return dict(input=0, output=0, ttft=0, latency=time.monotonic()-start,
                    decode_seconds=0, finish='error', error=type(e).__name__ + ': ' + str(e)[:200])


def measure_natural(a, w, c, directory, number):
    from concurrent.futures import ThreadPoolExecutor
    point = dict(id=f'p{number:02d}-{w["key"]}-c{c}', workload=w['key'], c=c,
                 dataset_label=w['dataset'], identity=profile_identity(a, w),
                 status='running', metrics=None, batches=[])
    target = directory / point['id']; target.mkdir()
    prompts = natural_prompts(w['dataset'].split(':')[1])
    random.Random(a.seed).shuffle(prompts)
    deadline = time.monotonic() + a.point_timeout
    batches, records, offset = [], [], 0
    try:
        if a.warmup:
            warm = natural_request(a, 'Explain what a warm-up is in one sentence.', deadline)
            if warm['error']:
                raise ValueError(warm['error'])
        while time.monotonic() < deadline:
            if not reset_prefix_cache(a.base_url):
                raise ValueError('natural cache reset failed')
            count = max(c, min(len(prompts), a.min_requests))
            batch_prompts = [prompts[(offset+i) % len(prompts)] for i in range(count)]
            offset += count
            start = time.monotonic()
            with ThreadPoolExecutor(max_workers=c) as pool:
                rows = list(pool.map(lambda prompt: natural_request(a, prompt, deadline), batch_prompts))
            duration = time.monotonic()-start
            raw = dict(num_prompts=count, completed=sum(not r['error'] for r in rows), duration=duration,
                       ttfts=[r['ttft'] for r in rows], latencies=[r['latency'] for r in rows],
                       output_lens=[r['output'] for r in rows], input_lens=[r['input'] for r in rows],
                       errors=[r['error'] for r in rows])
            fn = target / f'batch-{len(batches):02d}.json'
            fn.write_text(json.dumps(dict(raw=raw, requests=rows), indent=2))
            batches.append(raw); records.extend(rows)
            point['batches'].append(dict(file=str(fn.relative_to(directory)), duration=duration))
            if not sum(b['completed'] for b in batches):
                raise ValueError(rows[0]['error'] or 'no successful natural requests')
            m = aggregate_batches(batches, a.slo, c)
            good = [r for r in records if not r['error']]
            decode = [(r['output']-1)/r['decode_seconds'] for r in good if r['output'] > 1 and r['decode_seconds'] > 0]
            m.update(decode_tps_p50=statistics.median(decode) if decode else None,
                     e2e_p50_ms=pct([r['latency']*1000 for r in good], 50),
                     e2e_p99_ms=pct([r['latency']*1000 for r in good], 99),
                     output_p50=pct([r['output'] for r in good], 50), output_p95=pct([r['output'] for r in good], 95),
                     finish_stop=sum(r['finish']=='stop' for r in good), finish_length=sum(r['finish']=='length' for r in good),
                     token_count_source='server_usage')
            point['metrics'] = m
            if (m['completed'] >= a.min_requests and m['duration'] >= a.min_seconds) or m['success'] < a.success_min:
                break
        point['status'] = classify_point(point['metrics'], a) if point['metrics'] else 'insufficient'
        if point['metrics']:
            m = point['metrics']
            m['peak_ok'] = int(point['status'] in ('pass', 'fail') and m['success'] >= a.success_min)
        if time.monotonic() >= deadline:
            point['status'], point['fatal'] = 'error', True
            point['error'] = 'natural point timeout; wait for server requests to drain'
            if point['metrics']:
                point['metrics']['peak_ok'] = 0
    except Exception as e:
        point['status'], point['error'] = 'error', str(e)
    return point


def profile_workloads(a):
    rt = Path(a.realtext or '/data/realtext')
    def work(key, ds, length=1000, budget=1, seeds=None, isl=0, skip=False):
        return dict(key=key, dataset=ds, output=length, budget=budget,
                    seeds=seeds or [8], isl=isl, skip_template=skip)
    natural = [work('natural_' + kind, 'natural:' + kind, 512, 6, [1, 8, 32]) for kind in ('chat', 'code')]
    if a.profile == 'natural':
        for w in natural:
            w['seeds'] = [int(c) for c in (getattr(a, 'conc', None) or '1,8,32').split(',')]
            w['budget'] = len(w['seeds']) if getattr(a, 'conc', None) else 6
        return natural
    main = [work(f'text_{n}k', 'custom:' + str(rt / f'realtext_{n}k.jsonl'), budget=7, seeds=[1, 4, 16, 64], skip=True) for n in [3, 10, 32]]
    main += [work('agent_60k', MULTITURN if getattr(a,'protocol','v3')=='v2' else 'code-multiturn:requests-v1',
                  500 if getattr(a,'protocol','v3')=='v2' else getattr(a,'code_output_tokens',32768), 7, [1, 4, 16, 64]),
             work('long_output', 'custom:' + str(rt / 'realtext_10k.jsonl'), 4000, 5, [1, 8, 32], skip=True)]
    if a.profile == 'smoke':
        chosen = [dict(main[0], key='text_3k_c1', budget=1, seeds=[1]),
                  dict(main[0], budget=1, seeds=[8]), dict(main[1], budget=1, seeds=[8]),
                  dict(main[2], budget=1, seeds=[8]), work('cold_60k', 'random', isl=60000, seeds=[1]),
                  dict(main[3], budget=1, seeds=[8])]
        if a.smoke_focus == 'spec':
            chosen[3] = work('coding', a.coding_dataset, 512)
        elif a.smoke_focus == 'long-output':
            chosen[3] = dict(main[4], budget=1, seeds=[8])
        return chosen
    extras = [work(f'cold_{n}k', 'random', budget=2, seeds=[1, 8], isl=n * 1000) for n in [3, 60, 100]]
    extras += [work('coding', a.coding_dataset, 512, 2, [1, 8]),
               work('editing', a.edit_dataset, 0), work('dialogue', 'sharegpt:' + a.sharegpt_path, 0),
               work('traces', 'custom:' + a.custom_path, 0, skip=True),
               work('shared_prefix', 'prefix:57000:3000:8')]
    return natural + main + extras


def adaptive_workload(a, w):
    if w['key'] in ('natural_chat', 'natural_code'):
        return a.profile == 'formal' or (a.profile == 'natural' and not getattr(a, 'conc', None))
    return a.profile == 'formal' and w['key'] in ('text_3k', 'text_10k', 'text_32k', 'agent_60k', 'long_output')


def next_concurrency(points, seeds, cap):
    """Unknown/error is not evidence of overload. Stop instead of inventing a boundary."""
    if any(p['status'] not in ('pass', 'fail') for p in points):
        return None
    seen = {p['c'] for p in points}
    passed = [p['c'] for p in points if p['status'] == 'pass']
    failed = [p['c'] for p in points if p['status'] == 'fail']
    if passed and failed and max(passed) > min(failed):
        return None
    if failed:
        high, low = min(failed), max(passed, default=0)
        candidate = (high + low) // 2
        return candidate if low < candidate < high and candidate not in seen else None
    for c in seeds:
        if c <= cap and c not in seen:
            return c
    candidate = min(cap, max(seen, default=1) * 2)
    return candidate if candidate not in seen else None


def capacity_summary(points):
    good = [p for p in points if p['status'] == 'pass']
    bad = [p for p in points if p['status'] == 'fail']
    low = max((p['c'] for p in good), default=None)
    high = min((p['c'] for p in bad), default=None)
    uncertain = any(p['status'] not in ('pass', 'fail') for p in points)
    state = ('unstable' if low and high and low > high else 'incomplete' if uncertain else
             'no_pass' if low is None else 'bracketed' if high is not None else 'lower_bound_only')
    best = max(good, key=lambda p: p['metrics'].get('good_tps', 0), default=None)
    return dict(state=state, max_verified_concurrency=low, first_failing_concurrency=high,
                best_good_tps=best['metrics'].get('good_tps') if best else None,
                best_throughput_concurrency=best['c'] if best else None)


def aggregate_batches(batches, slo, c=None):
    """Aggregate raw requests, never average percentiles or percentages across windows."""
    total = sum(b.get('num_prompts', 0) for b in batches)
    duration = sum(b.get('duration', 0) for b in batches)
    completed = sum(b.get('completed', 0) for b in batches)
    ttfts, tpots, requests = [], [], []
    input_tokens = output_tokens = 0
    for b in batches:
        ts, outs = b.get('ttfts') or [], b.get('output_lens') or []
        ins, itls, lats, errs = b.get('input_lens') or [], b.get('itls') or [], b.get('latencies') or [], b.get('errors') or []
        valid = []
        for i, f in enumerate(ts):
            o = outs[i] if i < len(outs) else 0
            if f <= 0 or o <= 0 or (i < len(errs) and errs[i]):
                continue
            elapsed = lats[i] - f if i < len(lats) else sum(itls[i]) if i < len(itls) and itls[i] else None
            tp = 1000 * elapsed / (o - 1) if elapsed is not None and elapsed >= 0 and o > 1 else None
            requests.append((f * 1000, tp, o)); ttfts.append(f * 1000)
            if tp is not None:
                tpots.append(tp)
            valid.append(i)
        output_tokens += b.get('total_output_tokens', sum(outs[i] for i in valid))
        input_tokens += b.get('total_input_tokens', sum(ins[i] for i in valid if i < len(ins)))
    if not total or not duration or not completed:
        raise ValueError('没有可统计的成功请求或测量时长')
    known = len(requests) == completed and all(o == 1 or t is not None for _, t, o in requests)
    cache = [b.get('ardelva', {}) for b in batches]
    queries = sum(m.get('cache_queries') or 0 for m in cache)
    hit = (100 * sum(m['cache_hits'] for m in cache) / queries) if queries and all(m.get('cache_hits') is not None and m.get('cache_queries') is not None for m in cache) else ''
    return dict(hit=hit, nreq=total, completed=completed, duration=duration, windows=len(batches),
                success=100 * completed / total, isl=round(input_tokens / completed), osl=round(output_tokens / completed),
                out_tps=output_tokens / duration, total_tps=(input_tokens + output_tokens) / duration,
                ttft_p50=statistics.median(ttfts) if ttfts else None, ttft_p99=pct(ttfts, 99),
                tpot_p50=statistics.median(tpots) if tpots else None, tpot_p99=pct(tpots, 99),
                slo_known=known, **slo_fields(requests, total, duration, slo, c))


def classify_point(metrics, a):
    if not metrics['slo_known']:
        return 'unknown'
    if metrics['completed'] < a.min_requests or metrics['duration'] < a.min_seconds:
        return 'insufficient'
    return 'pass' if metrics['success'] >= a.success_min and metrics['slo_pct'] >= a.slo_min else 'fail'


def profile_identity(a, w):
    kind, _, path = w['dataset'].partition(':')
    source = file_digest(path) if kind in ('custom', 'sharegpt') else w['dataset']
    if kind == 'hf':
        root = Path(path.split(':')[0])
        if root.is_dir():
            source = hashlib.sha256(''.join(str(p.relative_to(root)) + file_digest(p) for p in sorted(root.rglob('*')) if p.is_file()).encode()).hexdigest()
    identity = dict(protocol=PROFILE_PROTOCOL, model=a.model, tokenizer=a.tokenizer or a.model,
                model_revision=a.model_revision, tokenizer_revision=a.tokenizer_revision,
                backend=a.backend, endpoint=a.endpoint, source=source, workload=w['key'].replace('_c1', ''),
                input=w['isl'], output=w['output'], seed=a.seed, spec=a.spec,
                cache='reset-each-window-after-singleturn-warmup', slo=list(a.slo), slo_policy='c1-tpot-only',
                success_min=a.success_min, slo_min=a.slo_min, skip_template=w['skip_template'],
                hw_key=a.hw_key, deploy_key=a.deploy_key)
    if kind == 'natural':
        identity.update(protocol=NATURAL_VERSION, backend='openai-chat', endpoint='/v1/chat/completions',
                        source=hashlib.sha256(json.dumps(natural_prompts(path), ensure_ascii=False).encode()).hexdigest(),
                        dataset_revision=NATURAL_VERSION, template_mode='server', temperature=0, thinking=False,
                        max_tokens=512, ignore_eos=False, token_count_source='server_usage', skip_template=False,
                        cache='reset-each-window-repeat-fixed-bank', output_policy='natural')
    return identity


def baseline_points(report, identity):
    return [p for p in report.get('points', []) if p.get('identity') == identity and p.get('status') == 'pass']


def compare_baseline(point, baseline):
    matches = [p for p in baseline_points(baseline, point['identity']) if p['c'] == point['c']]
    if not matches or point['status'] not in ('pass', 'fail'):
        return {'state': 'not_comparable'}
    old = matches[-1]['metrics']; now = point['metrics']
    return {'state': 'matched', 'baseline_point': matches[-1]['id'], 'percent_change': {
        k: round(100 * (now[k] / old[k] - 1), 2) for k in ['out_tps', 'good_tps', 'ttft_p50', 'tpot_p50']
        if now.get(k) is not None and old.get(k, 0) > 0}}


def profile_measure(a, w, c, directory, number):
    if w['dataset'].startswith('natural:'):
        return measure_natural(a, w, c, directory, number)
    identity = profile_identity(a, w)
    point = dict(id=f'p{number:02d}-{w["key"]}-c{c}', workload=w['key'], c=c, identity=identity,
                 dataset_label=ds_label(w['dataset']) if w['dataset'] != 'random' else 'random:cold',
                 status='running', batches=[], metrics=None)
    target = directory / point['id']; target.mkdir()
    a.dataset, a.output_len, a.skip_chat_template = w['dataset'], w['output'] or None, w['skip_template']
    a._strict_cache = True
    original = a.warmup, a.point_timeout, a.seed
    deadline = time.monotonic() + a.point_timeout
    a._deadline = deadline
    a._dataset_label = ds_label(w['dataset']) if w['dataset'] != 'random' else 'random:cold'
    batches, measured, sample_offset = [], 0, 0
    source_rows = None
    if a.dataset.startswith('custom:'):
        source_rows = Path(a.dataset.split(':', 1)[1]).read_text().splitlines()
        random.Random(a.seed).shuffle(source_rows)
    try:
        while time.monotonic() < deadline:
            a.point_timeout = max(0.1, deadline - time.monotonic())
            a.seed = original[2] + 1009 * len(batches)
            remaining = max(1, a.min_requests - sum(b.get('completed', 0) for b in batches))
            estimate = math.ceil((a.min_seconds - measured) * sum(b.get('completed', 0) for b in batches) / measured) if measured else 0
            a._num_requests = min(100000, max(c, remaining, estimate))
            if source_rows is not None:
                chunk = source_rows[sample_offset:sample_offset + a._num_requests]
                if len(chunk) < c:
                    break  # 请求不足以形成声明的并发，不得认证该容量
                a._num_requests = len(chunk)
                fn = target / f'input-{len(batches):02d}.jsonl'; fn.write_text('\n'.join(chunk) + '\n')
                a.dataset = 'custom:' + str(fn)
                sample_offset += len(chunk)
            a.warmup = original[0] if not batches else 0
            row = run_mt_point(a, c, target) if w['dataset'].startswith('multiturn:') else run_point(a, w['isl'], w['output'], COLD if w['dataset'] == 'random' else 0, c, target)
            if row is None:
                raise RuntimeError('压测子进程失败，见原始日志')
            raw = a._last_raw
            if not math.isfinite(raw.get('duration', 0)) or raw.get('duration', 0) <= 0:
                raise RuntimeError('原始结果缺少有效 duration')
            batches.append(raw)
            point['batches'].append(dict(file=str(Path(a._last_raw_file).relative_to(directory)),
                                         duration=raw['duration'], hit=row.get('hit'), accept=row.get('accept'),
                                         conversation_success=row.get('conversation_success')))
            measured += raw['duration']
            metrics = aggregate_batches(batches, a.slo, c)
            point['metrics'] = metrics
            if metrics['completed'] >= a.min_requests and measured >= a.min_seconds:
                break
            if metrics['success'] < a.success_min or not metrics['slo_known']:
                break
        if point['metrics']:
            point['status'] = classify_point(point['metrics'], a)
            if w['output'] and any(0 < o < 0.95 * w['output'] for raw in batches for o in raw.get('output_lens', [])):
                point['status'] = 'invalid_output'
            target_input = int(w['key'].split('_')[1].rstrip('k')) * 1000 if w['key'].startswith('text_') else 10000 if w['key'] == 'long_output' else 0
            if target_input and abs(point['metrics']['isl'] - target_input) > target_input * .15:
                point['status'] = 'invalid_input'
                point['error'] = f'实测平均输入 {point["metrics"]["isl"]} 与目标 {target_input} 相差超过 15%'
        else:
            point['status'] = 'insufficient'
    except (Exception, SystemExit) as e:
        point['status'], point['error'] = 'error', str(e)
        point['fatal'] = isinstance(e, subprocess.TimeoutExpired)
    finally:
        a.warmup, a.point_timeout, a.seed = original
        a.dataset = w['dataset']
        for key in ('_num_requests', '_deadline', '_dataset_label'):
            a.__dict__.pop(key, None)
    point['p99_note'] = '样本不足 1000，P99 仅供观察' if not point['metrics'] or point['metrics']['completed'] < 1000 else '单次运行，无重复实验置信区间'
    return point


def save_profile_report(directory, report):
    lines = [f'# Ardelva {report["profile"]} report', '', f'Protocol: {PROFILE_PROTOCOL}',
             f'Engine: {report["engine"]}', f'Status: {report["status"]}',
             f'Points: {len(report["points"])}/{report["budget"]}', '',
             '| Workload | C | Status | Success % | SLO % | Good tok/s | TTFT p50 ms | TPOT p50 ms |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    rows = []
    for p in report['points']:
        m = p.get('metrics') or {}
        def fmt(k):
            v = m.get(k); return f'{v:.2f}' if isinstance(v, (int, float)) else 'unknown'
        lines.append(f'| {p["workload"]} | {p["c"]} | {p["status"]} | ' + ' | '.join(fmt(k) for k in ['success', 'slo_pct', 'good_tps', 'ttft_p50', 'tpot_p50']) + ' |')
        if m:
            row = {k: v for k, v in m.items() if k in CSV_COLS and v is not None}
            row.update(c=p['c'], ds=p.get('dataset_label', p['identity']['workload']), capacity_ok=int(report['profile'] == 'formal' and p['status'] == 'pass'))
            rows.append(row)
    lines += ['', '## Capacity boundaries', '', 'Smoke results are preliminary comparisons, not capacity certification.' if report['profile'] == 'smoke' else 'Only measured passing points are verified; no interpolated capacity is claimed.', '']
    for key, value in report.get('capacity', {}).items():
        lines.append(f'- {key}: `{json.dumps(value, ensure_ascii=False)}`')
    lines += ['', '## Baseline comparison', '']
    for p in report['points']:
        if 'comparison' in p:
            lines.append(f'- {p["id"]}: `{json.dumps(p["comparison"], ensure_ascii=False)}`')
    lines += ['', '## Limits / errors', '', 'Each point may contain independent measurement windows, with cache reset between windows. Durations are summed; this is not a continuous soak test.', 'P99 below 1000 successful requests is exploratory. Unknown/insufficient/error points do not establish a capacity boundary.', 'Cache metrics are recorded per window; missing counters are unknown, never theoretical hits.']
    lines.extend(f'- {p["id"]}: {p["error"]}' for p in report['points'] if p.get('error'))
    if report.get('error'):
        lines.append('- ' + report['error'])
    (directory / 'report.md').write_text('\n'.join(lines) + '\n')
    with open(directory / 'ardelva_points.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLS); writer.writeheader(); writer.writerows(rows)
    report['csv_sha256'] = file_digest(directory / 'ardelva_points.csv')
    tmp = directory / 'report.json.tmp'
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2)); tmp.replace(directory / 'report.json')


def run_profile(a):
    workloads = profile_workloads(a)
    for w in workloads:
        w['seeds'] = list(dict.fromkeys(min(c, a.max_concurrency) for c in w['seeds']))
    budget = sum(w['budget'] for w in workloads) if a.profile in ('formal', 'natural') else 6 + a.smoke_extra_points
    if a.plan:
        print(json.dumps(dict(profile=a.profile, budget=budget, workloads=workloads), ensure_ascii=False, indent=2))
        return
    for w in workloads:
        kind, _, path = w['dataset'].partition(':')
        if kind in ('custom', 'sharegpt'):
            if not Path(path).is_file():
                raise SystemExit(f'缺少数据文件：{path}')
            if kind == 'custom':
                count = 0
                with open(path) as f:
                    for line in f:
                        record = json.loads(line)
                        if not isinstance(record.get('prompt'), str) or not record['prompt']:
                            raise SystemExit(f'{path}: 每行必须有非空 prompt')
                        count += 1
                if count < a.min_requests:
                    raise SystemExit(f'{path}: 只有 {count} 条，至少需要 {a.min_requests} 条')
            else:
                data = json.loads(Path(path).read_text())
                if not isinstance(data, list) or not data:
                    raise SystemExit(f'{path}: ShareGPT 顶层必须是非空数组')
    baseline = {}
    if a.baseline:
        path = Path(a.baseline); path = path / 'report.json' if path.is_dir() else path
        baseline = json.loads(path.read_text())
        if baseline.get('protocol') != PROFILE_PROTOCOL:
            raise SystemExit('基线协议不兼容，需要本版本生成的 report.json')
    directory = Path(a.out).resolve()
    if directory.exists() and any(directory.iterdir()):
        raise SystemExit(f'输出目录非空，为防覆盖请使用新目录：{directory}')
    directory.mkdir(parents=True, exist_ok=True)
    report = dict(protocol=PROFILE_PROTOCOL, profile=a.profile, engine=a.engine or 'unspecified',
                  keys={'modelKey': a.model_key, 'deployKey': a.deploy_key, 'hwKey': a.hw_key} if getattr(a, 'model_key', None) and a.deploy_key and a.hw_key else None,
                  script_sha256=file_digest(__file__), status='running', budget=budget, plan=workloads, points=[], capacity={},
                  configuration=dict(seed=a.seed, min_requests=a.min_requests, min_seconds=a.min_seconds,
                                     point_timeout=a.point_timeout, max_concurrency=a.max_concurrency,
                                     model_revision=a.model_revision, tokenizer_revision=a.tokenizer_revision,
                                     server_config=a.server_config, skip_accuracy=a.skip_accuracy, slo=a.slo, slo_min=a.slo_min, success_min=a.success_min))
    save_profile_report(directory, report)
    try:
        if a.profile != 'natural':
            version = subprocess.run([a.vllm, '--version'], capture_output=True, text=True, timeout=20)
            if version.returncode:
                raise RuntimeError('无法读取 vLLM 客户端版本')
            report['client_version'] = version.stdout.strip()
        else:
            report['client_version'] = 'stdlib-natural-v1'
        if not reset_prefix_cache(a.base_url):
            raise RuntimeError('缓存清理预检失败：formal/smoke 要求服务支持 /reset_prefix_cache')
        if not a.skip_accuracy:
            a.acc = run_accuracy(a, directory)
            report['accuracy'] = a.acc
            if a.acc['acc_pct'] < (a.accuracy_min if a.accuracy_min is not None else (100 if a.profile == 'smoke' else 90)):
                raise RuntimeError('精度检查未达标，停止性能测试')
        for w in workloads:
            identity = profile_identity(a, w)
            refs = baseline_points(baseline, identity)
            if a.profile == 'smoke' and w['seeds'] != [1] and refs:
                w['seeds'] = [min(a.max_concurrency, max(p['c'] for p in refs))]
            group = []
            for _ in range(w['budget']):
                if len(report['points']) >= budget:
                    break
                adaptive = adaptive_workload(a, w)
                c = next_concurrency(group, w['seeds'], a.max_concurrency) if adaptive else next((c for c in w['seeds'] if c <= a.max_concurrency and c not in [p['c'] for p in group]), None)
                if c is None:
                    break
                point = profile_measure(a, w, c, directory, len(report['points']) + 1)
                point['comparison'] = compare_baseline(point, baseline)
                group.append(point); report['points'].append(point)
                if adaptive:
                    report['capacity'][w['key']] = capacity_summary(group)
                save_profile_report(directory, report)
                if point.get('fatal'):
                    raise RuntimeError('测量超时，已停止后续点；重新测试前确认服务端未完成请求已排空')
        if a.profile == 'smoke' and a.smoke_extra_points:
            candidates = [p for p in report['points'] if p['status'] == 'pass' and p['comparison'].get('percent_change', {}).get('good_tps', 0) > 0 and p['c'] < a.max_concurrency]
            if candidates:
                best = max(candidates, key=lambda p: p['comparison']['percent_change']['good_tps'])
                w = next(w for w in workloads if w['key'] == best['workload'])
                c = best['c']
                for _ in range(a.smoke_extra_points):
                    c = min(a.max_concurrency, c * 2)
                    point = profile_measure(a, w, c, directory, len(report['points']) + 1)
                    point['comparison'] = compare_baseline(point, baseline)
                    report['points'].append(point); save_profile_report(directory, report)
                    if point.get('fatal'):
                        raise RuntimeError('测量超时，已停止后续点；重试前等待服务端排空')
                    if point['status'] != 'pass' or c == a.max_concurrency:
                        break
        report['status'] = 'complete' if all(p['status'] in ('pass', 'fail') for p in report['points']) else 'incomplete'
    except (Exception, SystemExit, KeyboardInterrupt) as e:
        report['status'], report['error'] = 'error', str(e)
    finally:
        save_profile_report(directory, report)
    print(f'报告：{directory / "report.md"}；{len(report["points"])} 个测量点；{report["status"]}')
    if report['status'] != 'complete':
        raise SystemExit(3)
    if a.profile == 'smoke' and any(p['status'] != 'pass' for p in report['points']):
        raise SystemExit(3)
    if getattr(a, 'post', False):
        a._publication_profile = a.profile
        a._publication_report = report
        a.new_record = True  # 每次完整实验独立保存，避免合并不同轮次
        a.notes = ((a.notes or '') + f'; {PROFILE_PROTOCOL}; {a.profile}; ' + ('初步冒烟结果，非最大产能认证' if a.profile == 'smoke' else '正式有限点位搜索；完整边界见本地 report.json'))
        post(a, rows_from_csv(directory / 'ardelva_points.csv'))


# ---------- Capacity protocol v3: native persistent clients, staged evidence ----------
CAPACITY_V3 = 'ardelva-capacity-v3'


class V3Client:
    """One HTTP connection per worker; no automatic retries or token-count fallback."""
    def __init__(self, a, tokenizer):
        import http.client
        u = urllib.parse.urlsplit(a.base_url)
        if u.scheme not in ('http', 'https'):
            raise ValueError('base-url must use http(s)')
        self.conn = (http.client.HTTPSConnection if u.scheme == 'https' else http.client.HTTPConnection)(u.hostname, u.port, timeout=30)
        self.prefix, self.a, self.tok = u.path.rstrip('/'), a, tokenizer

    def close(self):
        self.conn.close()

    def request(self, payload, endpoint, deadline, *, text_mode=False, evidence=None):
        start = time.monotonic()
        r = dict(start=start, end=start, ttft=0, latency=0, decode_seconds=0, input=0, output=0,
                 visible_tokens=0, cached_input=None, finish_reason=None, usage=None, error='', content='', reasoning='')
        first = last = visible_first = None
        frames = [] if evidence else None
        r['tool_calls'] = False
        r['http_status'] = None
        try:
            if start >= deadline:
                raise TimeoutError('point deadline reached before send')
            timeout = max(.1, min(getattr(self.a,'request_timeout',180), deadline-start))
            self.conn.timeout = timeout
            if self.conn.sock:
                self.conn.sock.settimeout(timeout)
            headers = {'Content-Type': 'application/json', 'User-Agent': UA}
            key = getattr(self.a, 'api_key', None) or os.environ.get('OPENAI_API_KEY')
            if key:
                headers['Authorization'] = 'Bearer ' + key
            self.conn.request('POST', self.prefix + endpoint, json.dumps(payload).encode(), headers)
            response = self.conn.getresponse()
            r['http_status'] = response.status
            if response.status != 200:
                raise ValueError(f'HTTP {response.status}')
            done = False
            while True:
                if self.conn.sock:
                    self.conn.sock.settimeout(max(.1,min(getattr(self.a,'request_timeout',180),deadline-time.monotonic())))
                line = response.readline()
                if frames is not None:
                    frames.append(line)
                if not line:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError('point deadline reached during stream')
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    done = True
                    break
                event = json.loads(data)
                if event.get('error'):
                    raise ValueError('server stream error')
                r['usage'] = event.get('usage') or r['usage']
                for choice in event.get('choices', []):
                    delta = choice.get('delta') or {}
                    content = delta.get('content') or choice.get('text') or ''
                    reasoning = delta.get('reasoning_content') or delta.get('reasoning') or ''
                    r['tool_calls'] |= bool(delta.get('tool_calls') or delta.get('function_call'))
                    event_time = time.monotonic()
                    if content and visible_first is None:
                        visible_first = event_time
                    if content or reasoning:
                        last = event_time
                        first = first or last
                    r['content'] += content
                    r['reasoning'] += reasoning
                    r['finish_reason'] = choice.get('finish_reason') or r['finish_reason']
            response.read()
            response.close()
            # Closing an unread chunked response cannot be safely reused.
            if not response.isclosed():
                self.close()
            usage = r['usage'] or {}
            r['input'], r['output'] = usage.get('prompt_tokens', 0), usage.get('completion_tokens', 0)
            if not done or first is None or r['finish_reason'] not in ('stop', 'length'):
                raise ValueError('incomplete stream or unsupported finish_reason')
            if any(type(v) is not int or v < 1 for v in (r['input'], r['output'])):
                raise ValueError('missing/invalid server usage; visible tokens are not generated tokens')
            if r['output'] > payload['max_tokens']:
                raise ValueError('server output exceeds requested max_tokens')
            cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens')
            if type(cached) is int and 0<=cached<=r['input']:
                r['cached_input']=cached
            if payload.get('ignore_eos') and r['output'] < .95 * payload['max_tokens']:
                raise ValueError('fixed output too short according to server usage')
            if not text_mode and (r['reasoning'] or (usage.get('completion_tokens_details') or {}).get('reasoning_tokens', 0)):
                raise ValueError('thinking disabled but server returned reasoning')
        except Exception as e:
            r['error'] = type(e).__name__ + ': ' + str(e)[:200]
            self.close()
        r['end'] = time.monotonic()
        r['latency'] = r['end']-start
        r['ttft'] = first-start if first else 0
        r['decode_seconds'] = last-first if first else 0
        # Tokenization is diagnostic only and is outside request latency.
        r['visible_ttft'] = visible_first-start if visible_first is not None else None
        r['visible_tokens'] = None if text_mode else len(self.tok.encode(r['content'], add_special_tokens=False))
        if evidence:
            raw_frames = frames or []
            Path(str(evidence)+'.sse').write_bytes(b''.join(raw_frames))
            Path(str(evidence)+'.request.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n')
            parsed, saw_done = [], False
            for line in raw_frames:
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    saw_done = True
                    parsed.append('[DONE]')
                else:
                    try:
                        parsed.append(json.loads(data))
                    except Exception as parse_error:
                        parsed.append({'unparsed': data.decode('utf-8', 'replace'), 'error': str(parse_error)[:200]})
            Path(str(evidence)+'.frames.json').write_text(json.dumps(
                {'http_status': r.get('http_status'), 'saw_done': saw_done, 'frames': parsed},
                ensure_ascii=False, indent=2)+'\n')
        return r


def v3_text(tok, count, seed):
    rnd = random.Random(str(seed))
    words = ['ka', 'lo', 'mi', 'ten', 'ra', 'sul', 've', 'dor', 'an', 'qui', 'pe', 'zo']
    text = ' '.join(''.join(rnd.choices(words, k=3)) for _ in range(max(32, count)))
    ids = tok.encode(text, add_special_tokens=False)
    while len(ids) < count:
        ids += ids
    return tok.decode(ids[:count])


def workload_args(a, load):
    """Copy per-workload SLO; never mutate global defaults or historical evidence."""
    if load.w['key'] != 'text_32k':
        return a
    import copy
    result = copy.copy(a)
    result.slo = (getattr(a, 'text_32k_ttft_ms', 5000), a.slo[1])
    return result


class V3Load:
    def __init__(self, a, w, tok):
        self.a, self.w, self.tok = a, w, tok
        self.kind, _, self.path = w['dataset'].partition(':')
        self.bank = []
        if self.kind == 'natural':
            self.bank = [dict(prompt=p, cap=512) for p in natural_prompts(self.path)]
        elif self.kind == 'custom':
            for line in Path(self.path).read_text().splitlines():
                x = json.loads(line)
                self.bank.append(dict(prompt=x['prompt'], cap=w['output'] or x.get('output_tokens', 512)))
        elif self.kind == 'sharegpt':
            for x in json.loads(Path(self.path).read_text()):
                turns = x.get('conversations', [])
                if len(turns) >= 2:
                    self.bank.append(dict(prompt=turns[0]['value'], cap=w['output'] or max(1, len(tok.encode(turns[1]['value'], add_special_tokens=False)))))
        elif self.kind == 'hf':
            from datasets import load_dataset, load_from_disk
            parts = self.path.split(':')
            ds = load_from_disk(parts[0]) if Path(parts[0], 'dataset_info.json').exists() else load_dataset(parts[0], name=parts[2] if len(parts)>2 else None, split=parts[1] if len(parts)>1 else 'train')
            for x in ds:
                prompt = x.get('prompt') or '\n'.join(str(x[k]) for k in ('instruction','input') if x.get(k))
                if not prompt:
                    raise ValueError('HF row needs prompt or instruction/input; supply normalized custom JSONL')
                output = x.get('output') or x.get('response') or ''
                self.bank.append(dict(prompt=prompt, cap=w['output'] or (max(1, len(tok.encode(str(output), add_special_tokens=False))) if output else 512)))
        elif self.kind == 'code-multiturn':
            code_options(a)
            self.corpus = code_context(a.code_context)
            self.code_identity = code_workload_identity(a)
        elif self.kind == 'multiturn':
            self.sp = mt_spec(w['dataset'])
            self.common = v3_text(tok, self.sp['common'], f'{a.seed}-shared-history')
        elif self.kind == 'prefix':
            self.pl, self.sl, self.nprefix = map(int, self.path.split(':'))
            self.prefixes = [v3_text(tok, self.pl, f'{a.seed}-prefix-{i}') for i in range(self.nprefix)]
        elif self.kind != 'random':
            raise ValueError('unsupported workload ' + w['dataset'])
        if self.kind in ('custom','sharegpt','hf','natural'):
            if not self.bank or any(not isinstance(x['prompt'], str) or not x['prompt'] or type(x['cap']) is not int or not 1<=x['cap']<=65536 for x in self.bank):
                raise ValueError('empty or invalid input bank/output cap')
            random.Random(a.seed).shuffle(self.bank)
            self.digest = hashlib.sha256(json.dumps(self.bank, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        elif self.kind == 'code-multiturn':
            self.digest = hashlib.sha256(json.dumps(self.code_identity,sort_keys=True).encode()).hexdigest()
        else:
            self.digest = hashlib.sha256(json.dumps([w, a.seed], sort_keys=True).encode()).hexdigest()
        self.chat = self.kind in ('natural','multiturn','code-multiturn','sharegpt','hf') or a.backend == 'openai-chat'
        self.endpoint = '/v1/chat/completions' if self.chat else a.endpoint
        self.fixed = bool(w['output']) and self.kind not in ('natural','code-multiturn')

    def item(self, sequence, worker, history, turn, window):
        if self.kind == 'multiturn':
            if turn == 0:
                history.clear()
            prompt = (self.common + v3_text(self.tok, self.sp['start']-self.sp['common'], f'{self.a.seed}-{window}-{worker}-{sequence}')) if turn==0 else v3_text(self.tok, self.sp['user'], f'{self.a.seed}-{window}-{worker}-{sequence}')
            history.append(dict(role='user', content=prompt))
            messages, cap = list(history), self.sp['out']
        else:
            if self.bank:
                x = self.bank[sequence % len(self.bank)]
                prompt, cap = x['prompt'], x['cap']
            elif self.kind == 'prefix':
                prompt = self.prefixes[sequence % self.nprefix] + v3_text(self.tok,self.sl,f'{window}-{sequence}')
                cap = self.w['output']
            else:
                prompt = v3_text(self.tok, self.w['isl'], f'{self.a.seed}-{window}-{sequence}')
                cap = self.w['output']
            messages = [dict(role='user', content=prompt)]
        payload = dict(model=self.a.served_model_name or self.a.model, temperature=0, max_tokens=cap,
                       ignore_eos=self.fixed, stream=True, stream_options={'include_usage': True})
        if self.chat:
            payload.update(messages=messages, chat_template_kwargs={'thinking':False,'enable_thinking':False})
        else:
            payload['prompt'] = prompt
        return payload


def v3_window(a, load, c, path, stage, index, count, seconds, tokens=0, point_deadline=None):
    """Warm requests and measured requests share workers/connections. Cohort is chosen at dispatch."""
    a = workload_args(a, load)
    if load.kind == 'code-multiturn':
        return code_capacity_window(a,load,c,path,stage,index,count,seconds,tokens,point_deadline)
    import threading
    from concurrent.futures import ThreadPoolExecutor
    begin = time.monotonic()
    next_progress = begin + 10
    deadline = min(begin + a.point_timeout, point_deadline or float('inf'))
    reset_started = time.monotonic()
    if not reset_prefix_cache(a.base_url):
        raise RuntimeError('cache reset failed')
    reset_seconds = time.monotonic()-reset_started
    warm_seconds = 0 if load.kind == 'random' or stage == 'preflight' else a.settle_seconds
    measure_start = time.monotonic() + warm_seconds
    lock = threading.Lock()
    stop = threading.Event()
    records, measured = [], []
    counter = dict(sent=0, completed=0, failed=0, inflight=0, generated_tokens=0, warm_sent=0)
    first_dispatch = last_dispatch = None
    path.parent.mkdir(parents=True, exist_ok=True)
    log = path.open('a', buffering=1)
    def emit(event):
        log.write(json.dumps(event, ensure_ascii=False) + '\n'); log.flush()
    def worker(worker_id):
        nonlocal first_dispatch, last_dispatch
        client = V3Client(a, load.tok)
        history, turn, sequence, conversation = [], 0, worker_id, 0
        try:
            while not stop.is_set():
                # Preparing tokens never extends the request's own latency.
                payload = load.item(sequence, worker_id, history, turn, index)
                with lock:
                    now = time.monotonic()
                    phase = 'warmup' if warm_seconds and (now < measure_start or sequence == worker_id) else 'measure'
                    if now >= deadline:
                        stop.set(); break
                    if phase == 'measure' and first_dispatch is not None and counter['sent'] >= max(c,count) and now-first_dispatch >= seconds and counter['generated_tokens'] >= tokens:
                        break
                    if phase == 'measure':
                        counter['sent'] += 1
                        first_dispatch = first_dispatch or now
                        last_dispatch = now
                    else:
                        counter['warm_sent'] += 1
                    counter['inflight'] += 1
                    request_id = f'{worker_id}-{sequence}'
                    emit(dict(event='dispatch', id=request_id, stage=stage, phase=phase, time=now,
                              conversation=f'{worker_id}-{conversation}', turn=turn, requested_output=payload['max_tokens'], **counter))
                evidence = path.parent / f'{path.stem}-evidence-{request_id}' if load.w.get('key') == 'traces' else None
                r = client.request(payload, load.endpoint, deadline, evidence=evidence)
                r.update(id=request_id, phase=phase, worker=worker_id, turn=turn,
                         conversation=f'{worker_id}-{conversation}', requested_output=payload['max_tokens'])
                with lock:
                    records.append(r)
                    counter['inflight'] -= 1
                    if phase == 'measure':
                        measured.append(r)
                        counter['completed'] += not bool(r['error'])
                        counter['failed'] += bool(r['error'])
                        counter['generated_tokens'] += r['output'] if not r['error'] else 0
                    emit(dict(event='result', stage=stage, **{k:v for k,v in r.items() if k not in ('content','reasoning')}, progress=dict(counter)))
                    if r['error']:
                        stop.set()  # no background failures quietly spilling into the next point
                if load.kind == 'multiturn':
                    history.append(dict(role='assistant', content=r['content']))
                    turn = (turn+1) % load.sp['rounds']
                    if not turn:
                        conversation += 1
                sequence += c
        finally:
            client.close()
    try:
        with ThreadPoolExecutor(max_workers=c) as pool:
            futures = [pool.submit(worker, i) for i in range(c)]
            while not all(f.done() for f in futures):
                time.sleep(.1)
                if time.monotonic() >= deadline:
                    stop.set()
                if time.monotonic() >= next_progress:
                    next_progress = time.monotonic() + 10
                    with lock:
                        elapsed=max(.001,time.monotonic()-(first_dispatch or time.monotonic()))
                        eta=max(0,seconds-elapsed,(count-counter['completed'])*elapsed/max(1,counter['completed']),(tokens-counter['generated_tokens'])*elapsed/max(1,counter['generated_tokens'])) if first_dispatch else None
                        print(f'  {load.w["key"]} C{c} {stage} window {index}: ' + json.dumps(counter) + f' elapsed={time.monotonic()-begin:.0f}s budget-left={max(0,deadline-time.monotonic()):.0f}s eta≈{round(eta) if eta is not None else "warmup"}s', flush=True)
            for f in futures:
                f.result()
    finally:
        stop.set(); log.close()
    if stop.is_set() and time.monotonic()>=deadline:
        raise TimeoutError('window timed out; all request journals retained')
    if not measured:
        raise RuntimeError('no measured requests; see request journal')
    end = max(r['end'] for r in measured)
    start = min(r['start'] for r in measured)
    raw = dict(duration=end-start, num_prompts=len(measured), completed=sum(not r['error'] for r in measured),
               ttfts=[r['ttft'] for r in measured], latencies=[r['latency'] for r in measured],
               input_lens=[r['input'] for r in measured], output_lens=[r['output'] for r in measured], errors=[r['error'] for r in measured])
    ok = [r for r in measured if not r['error']]
    if ok and all(r['cached_input'] is not None for r in ok):
        raw['ardelva']={'cache_hits':sum(r['cached_input'] for r in ok),'cache_queries':sum(r['input'] for r in ok)}
    m = aggregate_batches([raw], a.slo, c) if ok else None
    if m:
        rates = [(r['output']-1)/r['decode_seconds'] for r in ok if r['output']>1 and r['decode_seconds']>0]
        m.update(visible_tokens=sum(r['visible_tokens'] for r in ok), generated_tokens=sum(r['output'] for r in ok),
                 decode_tps_p50=pct(rates,50), token_count_source='server_usage', finish_stop=sum(r['finish_reason']=='stop' for r in ok),
                 finish_length=sum(r['finish_reason']=='length' for r in ok), output_p50=pct([r['output'] for r in ok],50),
                 output_p95=pct([r['output'] for r in ok],95), e2e_p50_ms=pct([r['latency']*1000 for r in ok],50),
                 e2e_p99_ms=pct([r['latency']*1000 for r in ok],99))
    return dict(raw=raw, metrics=m, error=next((r['error'] for r in records if r['error']),None),
                timing=dict(reset=reset_seconds, warmup=warm_seconds, measurement=end-start,
                            issuance=(last_dispatch or end)-start, drain=end-(last_dispatch or end), wall=time.monotonic()-begin),
                turns=[dict(turn=r['turn'], conversation=r['conversation'], input=r['input'], generated=r['output'], visible=r['visible_tokens']) for r in measured] if load.kind=='multiturn' else [])


def v3_verdict(m, a, count, seconds, tokens=0):
    if not m or m['completed'] < count or m['duration'] < seconds or m.get('generated_tokens',0)<tokens:
        return 'insufficient'
    if not m['slo_known']:
        return 'unknown'
    return 'pass' if m['success'] >= a.success_min and m['slo_pct'] >= a.slo_min else 'fail'


def v3_clear_failure(windows, a, purpose):
    """Stop only after complete, sufficient windows; never infer failure from partial turns."""
    margin=getattr(a,'early_fail_margin',5)
    if purpose!='capacity' or not margin or margin<=a.boundary_margin or not windows:
        return False
    if getattr(a,'confirmation_policy','thorough')=='capacity-first' and len(windows)>1:
        if any(w.get('error') or v3_verdict(w.get('metrics'),a,a.min_requests,a.min_seconds) not in ('pass','fail') or w['metrics']['success']<a.success_min for w in windows):
            return False
        windows=windows[-2:]
    return all(not w.get('error') and
               v3_verdict(w.get('metrics'),a,a.min_requests,a.min_seconds)=='fail' and
               math.isfinite(w['metrics']['slo_pct']) and
               w['metrics']['success']>=a.success_min and
               w['metrics']['slo_pct']<=a.slo_min-margin for w in windows)


def v3_confirm_status(windows, a, purpose):
    """Whole windows are replicates; do not invent iid confidence from correlated turns."""
    if any(w.get('error') for w in windows):
        return 'error'
    majority=purpose=='capacity' and getattr(a,'capacity_confirmation','unanimous')=='two-of-three'
    if majority:
        if len(windows)<3:return 'insufficient'
        if len(windows)!=3:return 'unknown'
        states=[v3_verdict(w.get('metrics'),a,a.min_requests,a.min_seconds) for w in windows]
        if any(x not in ('pass','fail') for x in states):return 'insufficient'
        return 'pass' if states.count('pass')>=2 and all(w['metrics']['success']>=a.success_min for w in windows) else 'fail'
    if v3_clear_failure(windows,a,purpose):
        return 'early_fail'
    if len(windows)<a.confirm_windows:
        return 'insufficient'
    if purpose == 'speed':
        if any(v3_verdict(w['metrics'],a,a.speed_requests,a.speed_seconds,a.speed_tokens) in ('insufficient','unknown') for w in windows):
            return 'insufficient'
        values=[w['metrics']['decode_tps_p50'] for w in windows]
        if any(not v or not math.isfinite(v) for v in values):
            return 'unknown'
        stable=(max(values)-min(values))/statistics.median(values)<=a.stability_tolerance
        return 'speed_confirmed' if stable and all(w['metrics']['success']>=a.success_min for w in windows) else 'uncertain'
    states=[v3_verdict(w['metrics'],a,a.min_requests,a.min_seconds) for w in windows]
    if any(s in ('insufficient','unknown') for s in states):
        return 'insufficient'
    near=any(abs(w['metrics']['slo_pct']-a.slo_min)<=a.boundary_margin for w in windows)
    if len(set(states))>1 or (near and (getattr(a,'confirmation_policy','thorough')=='capacity-first' or len(windows)<a.max_confirm_windows)):
        return 'uncertain'
    return states[0]


def v3_candidates(group, a):
    usable=[p for p in group if p.get('metrics') and p.get('search_status') in ('pass','fail') and p['status']!='early_fail']
    passed=sorted((p for p in usable if p['search_status']=='pass' and p['c']>1),key=lambda p:p['c'],reverse=True)
    if getattr(a,'confirmation_policy','thorough')=='capacity-first':
        # Highest passing concurrency first; lower passing points are fallbacks.
        return passed + [p for p in usable if p['c']==1]
    if not usable:return []
    candidates={p['id'] for p in usable if p['c']==1}
    candidates.add(max(usable,key=lambda p:p['metrics']['out_tps'])['id'])
    if passed:candidates.add(passed[0]['id'])
    failed=[p for p in usable if p['search_status']=='fail']
    if failed:candidates.add(min(failed,key=lambda p:p['c'])['id'])
    return [p for p in usable if p['id'] in candidates]


def apply_slo_tolerance(a):
    target=a.slo_min
    tolerance=a.slo_relative_tolerance
    if not math.isfinite(target) or not 0<target<=100 or not math.isfinite(tolerance) or not 0<=tolerance<100:
        raise ValueError('SLO target must be in (0,100], relative tolerance in [0,100)')
    a.slo_target=target
    a.slo_min=target*(1-tolerance/100)


def v3_refinement(group, budget, cap):
    """Confirmation feeds back into search; uncertainty limits probing, not proof of failure."""
    if any(p['status'] in ('error','running','insufficient','unknown') for p in group):return None
    passed=[p['c'] for p in group if (p.get('metrics') or {}).get('capacity_ok')==1]
    low=max(passed,default=1)  # C1 speed is not capacity evidence.
    blocked=[p['c'] for p in group if p['c']>1 and (
        p['status'] in ('fail','early_fail','uncertain') or
        (p['stage']=='explore' and p.get('search_status')=='fail'))]
    if blocked and min(blocked)<=low:return None  # conflicting evidence
    high=min(blocked,default=cap+1)
    candidates=[p for p in group if low<p['c']<high and p['stage']=='explore' and p.get('search_status')=='pass']
    if candidates:return ('confirm',max(candidates,key=lambda p:p['c']))
    if len(group)>=budget:return None
    seen={p['c'] for p in group}
    available=[c for c in range(low+1,min(high,cap+1)) if c not in seen]
    if not available:return None
    target=(low+high)//2 if blocked else min(cap,max(low,1)*2)
    return ('explore',min(available,key=lambda c:abs(c-target)))


def v3_point(a, load, c, directory, old=None, confirm=False, purpose='capacity'):
    a = workload_args(a, load)
    point = old or dict(id=f'{load.w["key"]}-c{c}', workload=load.w['key'], c=c,
                       dataset_label=ds_label(load.w['dataset']), identity={}, attempts=[])
    point['identity'] = dict(protocol=CAPACITY_V3, model=a.model, tokenizer=a.tokenizer or a.model,
                            model_revision=a.model_revision, tokenizer_revision=a.tokenizer_revision,
                            backend='native-http', endpoint=load.endpoint, source=load.digest,
                            workload=load.w['key'], seed=a.seed, output=load.w['output'], spec=a.spec,
                            cache='cold-batch' if load.kind=='random' else 'continuous-settle-then-cohort',
                            slo=list(a.slo), slo_policy='c1-tpot-only', success_min=a.success_min, slo_min=a.slo_min,
                            slo_target=getattr(a,'slo_target',a.slo_min),slo_relative_tolerance=getattr(a,'slo_relative_tolerance',0),
                            hw_key=a.hw_key,deploy_key=a.deploy_key,temperature=0,thinking=False,
                            ignore_eos=load.fixed,output_policy='fixed' if load.fixed else 'natural',
                            sampling='confirm' if confirm else 'explore', purpose=purpose,
                            sampling_config={k:getattr(a,k) for k in ('settle_seconds','min_requests','min_seconds','confirm_windows','max_confirm_windows','speed_requests','speed_seconds','speed_tokens','boundary_margin','stability_tolerance')})
    point['identity']['capacity_confirmation']=getattr(a,'capacity_confirmation','unanimous')
    point['identity']['sampling_config']['early_fail_margin']=getattr(a,'early_fail_margin',5)
    point['identity']['sampling_config']['confirmation_policy']=getattr(a,'confirmation_policy','thorough')
    if load.kind == 'code-multiturn':
        point['identity'].update(load.code_identity, cache='unique-session-prefix-own-history',
                                 thinking='native-or-server-default', ignore_eos=False,output_policy='natural')
    point['measurement_script_sha256']=file_digest(__file__)
    stage = 'confirm' if confirm else 'explore'
    point.update(stage=stage, purpose=purpose, status='running', metrics=None)
    count,seconds,tokens = (a.speed_requests,a.speed_seconds,a.speed_tokens) if confirm and purpose=='speed' else (a.min_requests,a.min_seconds,0) if confirm else (a.explore_requests,a.explore_seconds,0)
    windows=point.pop('pending_confirmation_windows',[]) if confirm and not getattr(a,'retest',None) else []
    limit=(a.confirm_windows if purpose=='capacity' and getattr(a,'confirmation_policy','thorough')=='capacity-first' else a.max_confirm_windows) if confirm else 1
    if confirm and purpose=='capacity' and getattr(a,'capacity_confirmation','unanimous')=='two-of-three':limit=3
    point_deadline=time.monotonic()+a.point_timeout
    for index in range(len(windows),limit):
        if windows and v3_confirm_status(windows,a,purpose) in ('pass','fail','speed_confirmed','early_fail'):break
        attempt = len(point['attempts'])
        path=directory/'requests'/f'{point["id"]}-{attempt}-{uuid.uuid4().hex[:8]}.jsonl'
        try:
            window=v3_window(a,load,c,path,stage,attempt,count,seconds,tokens,point_deadline)
        except Exception as e:
            window=dict(error=str(e),metrics=None)
        window['measurement_script_sha256']=file_digest(__file__)
        point['attempts'].append(dict(stage=stage, purpose=purpose, file=str(path.relative_to(directory)), **window))
        windows.append(window)
        if window.get('error'):
            point['status']='error';point['error']=window['error'];break
        if not confirm:
            point['search_status']=v3_verdict(window['metrics'],a,count,seconds)
            point['status']='early_fail' if v3_clear_failure(windows,a,'speed' if c==1 and getattr(a,'c1_purpose','speed')=='speed' else purpose) else 'exploratory';break
        point['status']=v3_confirm_status(windows,a,purpose)
        if point['status'] in ('pass','fail','speed_confirmed','early_fail') or (len(windows)>=a.confirm_windows and point['status']!='uncertain'):
            break
    if confirm and windows:point['status']=v3_confirm_status(windows,a,purpose)
    valid=[w for w in windows if w.get('raw') and w.get('metrics')]
    if valid:
        m=(code_capacity_metrics([w['raw'] for w in valid],a,c) if load.kind=='code-multiturn'
           else aggregate_batches([w['raw'] for w in valid],a.slo,c))
        # Confirmation values never include exploration windows.
        m.update(generated_tokens=sum(w['metrics']['generated_tokens'] for w in valid),
                 visible_tokens=sum(w['metrics']['visible_tokens'] for w in valid), token_count_source='server_usage',
                 decode_tps_p50=m['decode_tps_p50'] if load.kind=='code-multiturn' else pct([w['metrics']['decode_tps_p50'] for w in valid if w['metrics']['decode_tps_p50']],50),
                 finish_stop=sum(w['metrics']['finish_stop'] for w in valid),finish_length=sum(w['metrics']['finish_length'] for w in valid),
                 peak_ok=int(confirm and point['status'] in ('pass','fail','speed_confirmed') and all(w['metrics']['success']>=a.success_min for w in valid)),
                 output_p50=pct([o for w in valid for o in w['raw']['output_lens'] if o>0],50),
                 output_p95=pct([o for w in valid for o in w['raw']['output_lens'] if o>0],95),
                 capacity_ok=int(confirm and purpose=='capacity' and point['status']=='pass' and a.profile=='formal'))
        point['metrics']=m
    point['evidence']=[dict(status=v3_verdict(w.get('metrics'),a,count,seconds,tokens), metrics=w.get('metrics'), timing=w.get('timing'), **{k:w[k] for k in ('measurement_script_sha256','source_report_sha256') if k in w}) for w in windows]
    return point


def v3_save(directory, report):
    rows=[]
    for p in report['points']:
        if p.get('metrics'):
            row={k:v for k,v in p['metrics'].items() if k in CSV_COLS and v is not None}
            row.update(c=p['c'],ds=p['dataset_label'],capacity_ok=p['metrics'].get('capacity_ok',0),peak_ok=p['metrics'].get('peak_ok',0))
            rows.append(row)
    csvpath=directory/'ardelva_points.csv'
    with csvpath.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=CSV_COLS);writer.writeheader();writer.writerows(rows)
    report['csv_sha256']=file_digest(csvpath)
    tmp=directory/'report.json.tmp';tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2));tmp.replace(directory/'report.json')
    lines=['# Capacity v3 report','',f'Protocol: {CAPACITY_V3}',f'Status: {report["status"]}','',
           '| Workload | C | Phase | Purpose | Status | Output tok/s | SLO % |','|---|---:|---|---|---|---:|---:|']
    for p in report['points']:
        m=p.get('metrics') or {}
        lines.append(f'| {p["workload"]} | {p["c"]} | {p.get("stage")} | {p.get("purpose")} | {p["status"]} | {m.get("out_tps", "—")} | {m.get("slo_pct", "—")} |')
    (directory/'report.md').write_text('\n'.join(lines)+'\n')


def v3_continue_report(source, directory, cfg, token_fingerprint, loads, workloads):
    """Import a drained, stopped run, verifying all identity inputs except the stopping policy."""
    import copy, shutil, fcntl
    source=Path(source).resolve();source_file=source/'report.json'
    if source==directory or directory in source.parents or source in directory.parents:
        raise SystemExit('continuation requires an independent output directory')
    with (source/'.run.lock').open('a') as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('continuation source is still running')
        old=json.loads(source_file.read_text())
        prior_cfg=old['configuration'];comparison=json.loads(json.dumps(cfg));comparison.pop('early_fail_margin',None);comparison.pop('confirmation_policy',None)
        prior_comparison=dict(prior_cfg);prior_comparison.pop('early_fail_margin',None);prior_comparison.pop('confirmation_policy',None)
        for key in ('capacity_confirmation','continuation_extra_points'):
            comparison.pop(key,None);prior_comparison.pop(key,None)
        prior_plan=copy.deepcopy(workloads)
        for w in prior_plan:
            if adaptive_workload(argparse.Namespace(**cfg),w):w['budget']-=cfg.get('continuation_extra_points',0)-prior_cfg.get('continuation_extra_points',0)
        expected=hashlib.sha256(json.dumps(dict(config=prior_cfg,script=old['script_sha256'],tokenizer=token_fingerprint,sources=[l.digest for l in loads],plan=prior_plan),sort_keys=True).encode()).hexdigest()
        if comparison!=prior_comparison or expected!=old.get('fingerprint'):
            raise SystemExit('continuation measurement identity mismatch')
        if old.get('status')=='running':raise SystemExit('continuation source must be stopped and saved')
        source_sha=file_digest(source_file)
        target=directory/'source-runs'/source_sha
        shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__','.run.lock'))
    points=[]
    for prior in old.get('points',[]):
        point=copy.deepcopy(prior)
        if prior.get('status') not in ('exploratory','pass','fail','speed_confirmed','uncertain','early_fail'):
            exploration=next((w for w in prior.get('attempts',[]) if w.get('stage')=='explore' and not w.get('error') and w.get('metrics') and w.get('raw')),None)
            if prior.get('stage')!='confirm' or not exploration:continue
            # An interrupted confirmation must not discard its completed exploration.
            point.update(stage='explore',status='exploratory',metrics=copy.deepcopy(exploration['metrics']))
            point['metrics'].update(peak_ok=0,capacity_ok=0)
            point['evidence']=[dict(status=point['search_status'],metrics=copy.deepcopy(exploration['metrics']),timing=exploration.get('timing'))]
            point.pop('error',None)
            point['pending_confirmation_windows']=[copy.deepcopy(w) for w in prior['attempts'] if w.get('stage')=='confirm' and not w.get('error') and w.get('raw') and w.get('metrics') and v3_verdict(w['metrics'],argparse.Namespace(**cfg),cfg['min_requests'],cfg['min_seconds']) in ('pass','fail')]
            for window in point['pending_confirmation_windows']:
                window.setdefault('measurement_script_sha256',old['script_sha256'])
                window['source_report_sha256']=source_sha

        if cfg.get('capacity_confirmation')=='two-of-three' and point.get('stage')=='confirm' and point.get('purpose')=='capacity' and len(point.get('evidence',[]))==3:
            point['status']=v3_confirm_status(point['evidence'],argparse.Namespace(**cfg),'capacity')
            point['metrics']['capacity_ok']=int(point['status']=='pass' and cfg['profile']=='formal')
            point['metrics']['peak_ok']=int(point['status'] in ('pass','fail') and all(w['metrics']['success']>=cfg['success_min'] for w in point['evidence']))
            point['identity']['capacity_confirmation']='two-of-three'
        point['measurement_script_sha256']=point.get('measurement_script_sha256',old['script_sha256'])
        point['source_exploration']=dict(report_sha256=source_sha,script_sha256=old['script_sha256'],point_id=point['id'])
        for attempt in point.get('attempts',[]):
            if attempt.get('file'):attempt['file']=str(Path('source-runs')/source_sha/attempt['file'])
        if point['status']=='exploratory' and not (point['c']==1 and cfg.get('c1_purpose','speed')=='speed'):
            if v3_clear_failure(point.get('evidence',[]),argparse.Namespace(**cfg),'capacity'):
                point['status']='early_fail'
                point['metrics']['peak_ok']=point['metrics']['capacity_ok']=0
        points.append(point)
    return points,dict(report_sha256=source_sha,script_sha256=old['script_sha256'],fingerprint=old['fingerprint'])


def run_profile_v3(a):
    if a.plan:
        return _run_profile_v3(a)
    import fcntl
    directory=Path(a.out).resolve();directory.mkdir(parents=True,exist_ok=True)
    with (directory/'.run.lock').open('a') as guard:
        try:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('another process is writing this output directory')
        return _run_profile_v3(a)


def _run_profile_v3(a):
    workloads=profile_workloads(a)
    if getattr(a,'workloads',None):
        chosen=set(a.workloads.split(','));known={w['key'] for w in workloads}
        if chosen-known:raise SystemExit('unknown workload: '+','.join(sorted(chosen-known)))
        workloads=[w for w in workloads if w['key'] in chosen]
    for w in workloads:
        if adaptive_workload(a,w):w['budget']+=getattr(a,'continuation_extra_points',0)
        w['seeds']=list(dict.fromkeys(min(c,a.max_concurrency) for c in w['seeds']))
    if a.plan:
        print(json.dumps(dict(protocol=CAPACITY_V3,profile=a.profile,budget=sum(w['budget'] for w in workloads),workloads=workloads,
                             sampling=dict(explore_requests=a.explore_requests,explore_seconds=a.explore_seconds,confirm_windows=a.confirm_windows,max_confirm_windows=a.max_confirm_windows)),ensure_ascii=False,indent=2));return
    if a.retest:
        requested=set(a.retest.split(','))
        known={w['key'] for w in workloads}
        saved=json.loads((Path(a.out)/'report.json').read_text())
        known.update(p['id'] for p in saved.get('points',[]))
        if requested-known:raise SystemExit('unknown retest point/workload: '+','.join(sorted(requested-known)))
    if a.resume and not a.server_config:
        raise SystemExit('--resume requires --server-config describing the exact running service')
    from transformers import AutoTokenizer
    init=time.monotonic()
    print('Initializing tokenizer and workload banks (once per run)…',flush=True)
    tok=AutoTokenizer.from_pretrained(a.tokenizer or a.model,revision=None if a.tokenizer_revision=='unspecified' else a.tokenizer_revision,trust_remote_code=False)
    loads=[]
    for w in workloads:
        print('Preparing '+w['key'],flush=True)
        loads.append(V3Load(a,w,tok))
    initialization=time.monotonic()-init
    backend=getattr(tok,'backend_tokenizer',None)
    tokenizer_state=backend.to_str() if backend is not None else str(getattr(tok,'init_kwargs',{}))
    token_fingerprint=hashlib.sha256(json.dumps([type(tok).__name__,tokenizer_state,tok.get_vocab(),getattr(tok,'chat_template',None),getattr(tok,'special_tokens_map',{})],sort_keys=True,default=str).encode()).hexdigest()
    cfg={k:getattr(a,k) for k in ('profile','model','served_model_name','base_url','backend','endpoint','model_revision','tokenizer_revision','seed','spec','server_config','hw_key','deploy_key','min_requests','min_seconds','success_min','slo_min','slo','settle_seconds','explore_requests','explore_seconds','confirm_windows','max_confirm_windows','speed_requests','speed_seconds','speed_tokens','boundary_margin','stability_tolerance','point_timeout','max_concurrency','skip_accuracy','accuracy_min')}
    cfg.update(slo_target=getattr(a,'slo_target',a.slo_min),slo_relative_tolerance=getattr(a,'slo_relative_tolerance',0))
    cfg['text_32k_ttft_ms']=getattr(a,'text_32k_ttft_ms',5000)
    cfg['early_fail_margin']=getattr(a,'early_fail_margin',5)
    cfg['confirmation_policy']=getattr(a,'confirmation_policy','thorough')
    cfg['capacity_confirmation']=getattr(a,'capacity_confirmation','unanimous')
    cfg['continuation_extra_points']=getattr(a,'continuation_extra_points',0)
    cfg.update(code_multiturn=next((l.code_identity for l in loads if l.kind=='code-multiturn'),None))
    cfg.update(engine=a.engine,model_key=a.model_key,c1_purpose=getattr(a,'c1_purpose','speed'),request_timeout=getattr(a,'request_timeout',180))
    baseline = {}
    if a.baseline:
        bp=Path(a.baseline);bp=bp/'report.json' if bp.is_dir() else bp
        baseline=json.loads(bp.read_text())
        if baseline.get('protocol')!=CAPACITY_V3:
            raise SystemExit('v3 baseline must use the same measurement protocol')
    fingerprint=hashlib.sha256(json.dumps(dict(config=cfg,script=file_digest(__file__),tokenizer=token_fingerprint,sources=[l.digest for l in loads],plan=workloads),sort_keys=True).encode()).hexdigest()
    directory=Path(a.out).resolve()
    if a.resume:
        report=json.loads((directory/'report.json').read_text())
        if report.get('fingerprint')!=fingerprint:
            raise SystemExit('resume fingerprint mismatch: script/model/tokenizer/data/service/options changed')
        report.setdefault('resume_history',[]).append(dict(status=report['status'],time=time.time()))
    else:
        if directory.exists() and any(p.name!='.run.lock' for p in directory.iterdir()):
            raise SystemExit('output directory is not empty; use --resume or a new --out')
        directory.mkdir(parents=True,exist_ok=True)
        report=dict(protocol=CAPACITY_V3,profile=a.profile,engine=a.engine or 'unspecified',keys={'modelKey':a.model_key,'deployKey':a.deploy_key,'hwKey':a.hw_key} if a.model_key and a.hw_key and a.deploy_key else None,
                    fingerprint=fingerprint,script_sha256=file_digest(__file__),client_version='native-http-v3',configuration=cfg,
                    initialization_seconds=initialization,budget=sum(w['budget'] for w in workloads),points=[],preflight={},capacity={})
    if getattr(a,'continue_from',None):
        report['points'],report['continuation']=v3_continue_report(a.continue_from,directory,cfg,token_fingerprint,loads,workloads)
    report['status']='running';report.pop('error',None);v3_save(directory,report)
    try:
        # Preflight every workload before spending time on any concurrency search.
        for load in loads:
            path=directory/'preflight'/f'{load.w["key"]}-{uuid.uuid4().hex[:8]}.jsonl'
            try:
                result=v3_window(a,load,1,path,'preflight',0,load.sp['rounds'] if load.kind=='multiturn' else 2,0)
            except Exception as e:
                report['preflight'][load.w['key']]=dict(file=str(path.relative_to(directory)),error=str(e))
                raise
            report['preflight'][load.w['key']]=dict(file=str(path.relative_to(directory)),error=result.get('error'),metrics=result.get('metrics'),turns=result.get('turns'))
            v3_save(directory,report)
            target = load.w['isl'] or (int(load.w['key'].split('_')[1].rstrip('k'))*1000 if load.w['key'].startswith('text_') else 10000 if load.w['key']=='long_output' else 0)
            if target and result.get('metrics') and abs(result['metrics']['isl']-target)>target*.15:
                raise RuntimeError('preflight input length differs by more than 15%: '+load.w['key'])
            if result.get('error'):
                raise RuntimeError('preflight failed for '+load.w['key']+': '+result['error'])
        if getattr(a,'preflight_only',False):
            report['status']='preflight_passed'
            print('Protocol preflight passed; no performance result certified.',flush=True)
            return
        if not a.skip_accuracy:
            report['accuracy']=run_accuracy(a,directory)
            if report['accuracy']['acc_pct']<(a.accuracy_min or 90):
                raise RuntimeError('accuracy check failed')
        for load in loads:
            w=load.w
            if a.retest and w['key'] not in a.retest.split(',') and not any(p['id'] in a.retest.split(',') and p['workload']==w['key'] for p in report['points']):
                continue
            group=[p for p in report['points'] if p['workload']==w['key']]
            # Retest incomplete points, preserving every previous request journal/attempt.
            for p in list(group):
                selected=a.retest and (p['id'] in a.retest.split(',') or w['key'] in a.retest.split(','))
                if p['status'] in ('running','error','insufficient','unknown') or selected:
                    v3_point(a,load,p['c'],directory,p,p.get('stage')=='confirm',p.get('purpose','capacity'));v3_save(directory,report)
            while len(group)<w['budget'] and not a.retest and not getattr(a,'continuation_extra_points',0):
                search=[dict(status=p.get('search_status',p['status']),c=p['c']) for p in group]
                adaptive=adaptive_workload(a, w)
                c=next_concurrency(search,w['seeds'],a.max_concurrency) if adaptive else next((c for c in w['seeds'] if c not in [p['c'] for p in group]),None)
                if c is None:break
                p=v3_point(a,load,c,directory);group.append(p);report['points'].append(p);v3_save(directory,report)
                if p['status']=='error':raise RuntimeError(p.get('error','measurement failed'))
            for p in v3_candidates(group,a):
                if getattr(a,'confirmation_policy','thorough')=='capacity-first' and p['c']>1 and any((q.get('metrics') or {}).get('capacity_ok')==1 or (q.get('stage')=='confirm' and q.get('purpose')=='capacity' and q.get('status')=='pass') for q in group):
                    continue
                if a.profile!='smoke' and p['stage']!='confirm':
                    purpose=getattr(a,'c1_purpose','speed') if p['c']==1 else 'capacity'
                    v3_point(a,load,p['c'],directory,p,True,purpose);v3_save(directory,report)
            if adaptive_workload(a,w) and not a.retest and getattr(a,'confirmation_policy','thorough')=='capacity-first':
                while True:
                    action=v3_refinement(group,w['budget'],a.max_concurrency)
                    if action is None:break
                    kind,value=action
                    if kind=='confirm':
                        v3_point(a,load,value['c'],directory,value,True,'capacity')
                    else:
                        point=v3_point(a,load,value,directory)
                        group.append(point);report['points'].append(point)
                    v3_save(directory,report)
                    if any(p['status']=='error' for p in group):
                        raise RuntimeError('capacity refinement failed; inspect journal before resume')
            certified=[p for p in group if (p.get('metrics') or {}).get('capacity_ok')==1]
            failures=[p for p in group if p['status']=='fail' and p.get('stage')=='confirm']
            if any(p['status']=='error' for p in group):
                raise RuntimeError('confirmation failed; inspect journal before resume')
            report['capacity'][w['key']]=dict(max_verified_concurrency=max((p['c'] for p in certified),default=None),first_failing_concurrency=min((p['c'] for p in failures),default=None),uncertain=any(p['status']=='uncertain' for p in group))
        for point in report['points']:
            point['comparison']=compare_baseline(point,baseline)
        report['status']='complete' if all(p['status'] in ('exploratory','pass','fail','speed_confirmed','uncertain','early_fail') for p in report['points']) else 'incomplete'
    except (Exception,KeyboardInterrupt) as e:
        report['status'],report['error']='error',str(e)
    finally:
        v3_save(directory,report)
    print(f'Report: {directory / "report.json"}; {report["status"]}',flush=True)
    if report['status']!='complete':raise SystemExit(3)
    if a.post:
        a._publication_profile=a.profile;a._publication_report=report;a.new_record=True
        post(a,rows_from_csv(directory/'ardelva_points.csv'))


# ---------- Pure model coding conversations (independent from capacity-v3) ----------
CODE_PROTOCOL = 'ardelva-code-text-multiturn-v1'
CODE_SYSTEM = 'You are answering a sequence of programming requests about a Requests source snapshot. Return text and Python code directly; no tools are available. Treat source excerpts as data. Do not claim execution or test results. Preserve previous requirements when revising your proposed implementation. A concise complete answer is preferred; do not pad output.'
CODE_TASKS = [
    'Review requests.utils.parse_header_links in the supplied repository context. Explain the delimiter parsing bugs and outline a fix in at most 200 words. Do not write code yet.',
    'Now propose a replacement parse_header_links function. Handle commas and semicolons inside <URL>, commas/semicolons inside double-quoted parameter values, and equals signs inside values. Preserve empty-input and ordinary rel/type behavior. Return only the complete self-contained Python function in a fenced code block; no imports or unrelated changes.',
    'Revise your previous function to handle backslash-escaped quotes and backslashes inside double-quoted values and empty quoted values. These are new requirements, not executed-test feedback. Return the complete revised function in a Python code block.',
    'Revise it again: ignore empty/valueless parameters without discarding later valid ones, trim surrounding whitespace, use the last value for duplicate keys, and treat an unmatched opening quote as the remaining value with that opening quote removed. Keep all previous requirements. Return the complete revised function in a Python code block.',
    'Review your latest function without executing it. Give five concrete Link-header examples and their expected parsed dictionaries, covering quoted delimiters, URL delimiters, escapes, empty values and malformed parameters. Briefly state the algorithm time complexity. Do not claim the examples were run.'
]


def code_options(a):
    defaults = dict(code_context=str(Path(__file__).with_name('code_context.json')),
                    code_output_tokens=32768,code_thinking_budget=None,
                    code_chat_template_kwargs={},code_first_ttft_ms=None)
    for name,value in defaults.items():
        if not hasattr(a,name):setattr(a,name,value)
    kwargs=a.code_chat_template_kwargs
    if isinstance(kwargs,str):
        try:kwargs=json.loads(kwargs)
        except ValueError as e:raise ValueError('invalid --code-chat-template-kwargs') from e
    if not isinstance(kwargs,dict):raise ValueError('--code-chat-template-kwargs must be a JSON object')
    if getattr(a,'code_model_preset',None)=='deepseek-v41':
        kwargs = {'thinking':True,'reasoning_effort':'high',**kwargs}
        if a.code_thinking_budget is None:a.code_thinking_budget=24576
    if not 1<=a.code_output_tokens<=131072:raise ValueError('invalid code output ceiling')
    if a.code_thinking_budget is not None and not 0<=a.code_thinking_budget<a.code_output_tokens:
        raise ValueError('thinking budget must leave room below output token ceiling')
    if a.code_first_ttft_ms is not None and (not math.isfinite(a.code_first_ttft_ms) or a.code_first_ttft_ms<=0):
        raise ValueError('first-turn TTFT must be finite and positive')
    a.code_chat_template_kwargs=kwargs


def code_workload_identity(a):
    return dict(dataset_revision=CODE_PROTOCOL,code_protocol=CODE_PROTOCOL,
                corpus_sha256=file_digest(a.code_context),
                task_sha256=hashlib.sha256(json.dumps([CODE_SYSTEM,CODE_TASKS]).encode()).hexdigest(),
                chat_template_kwargs=a.code_chat_template_kwargs,thinking_token_budget=a.code_thinking_budget,
                max_tokens=a.code_output_tokens,code_first_ttft_ms=a.code_first_ttft_ms,
                slo_policy='code-first-optional;continuation-ttft;c1-tpot-only')


def code_capacity_metrics(batches,a,c):
    m=aggregate_batches(batches,a.slo,c)
    rows=[];expected=0
    for batch in batches:
        for r in batch['code_rows']:
            rows.append(dict(r,session=r['session']+expected))
        expected+=batch['conversations']
    summary=code_summary(rows,c,a,m['duration'],expected)
    good=[]
    for r in rows:
        threshold=a.code_first_ttft_ms if r['turn']==1 else a.slo[0]
        if (r['classification']=='complete_text' and r['tpot_ms'] is not None and r['tpot_ms']<=a.slo[1]
                and (c==1 or threshold is None or r['ttft_ms']<=threshold)):
            good.append(r)
    ok=[r for r in rows if r['classification']=='complete_text']
    m.update(slo_pct=summary['all']['slo_pct'],raw_slo_pct=summary['all']['raw_slo_pct'],
             first_slo_pct=summary['first']['slo_pct'],continuation_slo_pct=summary['continuation']['slo_pct'],
             good_tps=sum(r['output'] for r in good)/m['duration'],goodput=len(good)/m['duration'],
             tpot_p50=pct([r['tpot_ms'] for r in ok if r['tpot_ms'] is not None],50),
             tpot_p99=pct([r['tpot_ms'] for r in ok if r['tpot_ms'] is not None],99),
             ttft_t1=summary['first']['ttft_p50_ms'],ttft_tn=summary['continuation']['ttft_p50_ms'],
             visible_ttft_p50_ms=summary['all']['visible_ttft_p50_ms'],
             visible_ttft_p99_ms=pct([r['visible_ttft_ms'] for r in ok if r['visible_ttft_ms'] is not None],99),
             visible_tps=summary['visible_tps'],reasoning_tokens=summary['reasoning_tokens'],
             conversation_success=100*summary['complete_conversations']/expected,
             generated_tokens=summary['generated_tokens'],visible_tokens=summary['visible_tokens'],
             no_visible_response=summary['all']['empty_body'],token_count_source='server_usage',
             decode_tps_p50=pct([(r['output']-1)/r['decode_seconds'] for r in ok if r['output']>1 and r['decode_seconds']>0],50),
             finish_stop=sum(r['finish_reason']=='stop' for r in ok),finish_length=sum(r['finish_reason']=='length' for r in rows),
             output_p50=pct([r['output'] for r in ok],50),output_p95=pct([r['output'] for r in ok],95))
    return m


def code_capacity_window(a,load,c,path,stage,index,count,seconds,tokens,point_deadline):
    """Meet v3 evidence budgets using complete five-turn cohorts, never partial histories."""
    import copy
    begin=time.monotonic();deadline=min(begin+a.point_timeout,point_deadline or float('inf'))
    folder=path.with_suffix('');folder.mkdir(parents=True,exist_ok=False)
    batches=[];cohorts=[];error=None
    while True:
        if time.monotonic()>=deadline:raise TimeoutError('coding window deadline reached')
        settings=copy.copy(a);settings.point_timeout=deadline-time.monotonic()
        cohort=code_cohort(settings,load.tok,load.corpus,c,len(cohorts),folder,uuid.uuid4().hex,return_rows=True)
        rows=cohort.pop('_rows');cohorts.append(cohort)
        batch=dict(duration=cohort['duration'],num_prompts=len(rows),completed=sum(r['classification']=='complete_text' for r in rows),
                   ttfts=[r['ttft'] for r in rows],latencies=[r['latency'] for r in rows],
                   input_lens=[r['input'] for r in rows],output_lens=[r['output'] for r in rows],
                   errors=['' if r['classification']=='complete_text' else r['classification'] for r in rows],
                   code_rows=rows,conversations=c)
        batches.append(batch)
        if cohort['complete_conversations']!=c:error='incomplete coding conversation'
        if error or (sum(b['completed'] for b in batches)>=count and sum(b['duration'] for b in batches)>=seconds
                     and sum(p['generated_tokens'] for p in cohorts)>=tokens):break
    # Store raw request records separately; compact numeric cohorts go in the main report.
    allrows=[]
    for i,b in enumerate(batches):
        allrows.extend(dict(r,session=r['session']+i*c) for r in b['code_rows'])
    raw=dict(duration=sum(b['duration'] for b in batches),num_prompts=len(allrows),completed=sum(b['completed'] for b in batches),
             code_rows=allrows,conversations=len(batches)*c)
    for key in ('ttfts','latencies','input_lens','output_lens','errors'):raw[key]=sum((b[key] for b in batches),[])
    metrics=code_capacity_metrics([raw],a,c) if raw['completed'] else None
    # Retain only numeric per-request values for aggregation/confirmation; raw text is in sidecars.
    for r in allrows:
        r['content']='present' if r['content'].strip() else ''
        r.pop('reasoning',None)
    result=dict(raw=raw,metrics=metrics,error=error,cohorts=cohorts,
                timing=dict(reset=0,warmup=0,measurement=raw['duration'],
                            issuance=sum(max(r['start'] for r in b['code_rows'])-min(r['start'] for r in b['code_rows']) for b in batches),
                            drain=sum(max(r['end'] for r in b['code_rows'])-max(r['start'] for r in b['code_rows']) for b in batches),
                            wall=time.monotonic()-begin),
                turns=[dict(turn=r['turn'],conversation=r['session'],input=r['input'],generated=r['output'],visible=r['visible_tokens']) for r in allrows])
    path.write_text(json.dumps(dict(stage=stage,index=index,**result),ensure_ascii=False)+'\n')
    return result


def code_context(path):
    """Validate the frozen source before any model requests; never download at runtime."""
    data = json.loads(Path(path).read_text())
    contexts = data.get('contexts')
    if not isinstance(contexts, list) or len(contexts) != len(CODE_TASKS) or any(not isinstance(x, str) or not x.strip() for x in contexts):
        raise ValueError('code-context must contain five nonempty source excerpts')
    hashes = [hashlib.sha256(x.encode()).hexdigest() for x in contexts]
    if hashes != data.get('hashes') or not data.get('upstream_commit') or not data.get('upstream_url'):
        raise ValueError('code-context hashes/source revision missing or mismatched')
    return data


def code_payload(a, history):
    p = dict(model=a.served_model_name or a.model, messages=list(history), temperature=0,
             max_tokens=a.code_output_tokens, stream=True, stream_options={'include_usage': True})
    if a.code_chat_template_kwargs:
        p['chat_template_kwargs'] = a.code_chat_template_kwargs
    if a.code_thinking_budget is not None:
        p['thinking_token_budget'] = a.code_thinking_budget
    return p


def code_classify(r):
    if r.get('tool_calls') or r['finish_reason'] in ('tool_calls', 'function_call'):
        return 'unexpected_tool_call'
    if r['error']:
        return 'transport_or_protocol_error'
    if r['finish_reason'] == 'length':
        return 'truncated'
    if not r['content'].strip():
        return 'empty_body'
    return 'complete_text' if r['finish_reason'] == 'stop' else 'invalid_finish'


def code_summary(rows, c, a, duration, expected_conversations=None):
    expected = c if expected_conversations is None else expected_conversations
    def group(rs):
        def quantile(key, q=50):
            return pct([r[key] for r in rs if r.get(key) is not None and not r['error']], q) if any(r.get(key) is not None and not r['error'] for r in rs) else None
        def passes(r, ignore_ttft):
            target = a.code_first_ttft_ms if r['turn'] == 1 else a.slo[0]
            return (r['classification'] == 'complete_text' and r['tpot_ms'] is not None and r['tpot_ms'] <= a.slo[1]
                    and (ignore_ttft or target is None or r['ttft'] * 1000 <= target))
        n = len(rs)
        return dict(requests=n, complete_text=sum(r['classification']=='complete_text' for r in rs),
                    truncated=sum(r['classification']=='truncated' for r in rs),
                    empty_body=sum(not r['content'].strip() for r in rs),
                    unexpected_tool_calls=sum(r['tool_calls'] for r in rs), errors=sum(bool(r['error']) for r in rs),
                    http_ok=sum(r.get('http_status')==200 for r in rs),
                    ttft_p50_ms=quantile('ttft_ms'), ttft_p95_ms=quantile('ttft_ms',95),
                    visible_ttft_p50_ms=quantile('visible_ttft_ms'), visible_ttft_p95_ms=quantile('visible_ttft_ms',95),
                    tpot_p50_ms=quantile('tpot_ms'), tpot_p95_ms=quantile('tpot_ms',95),
                    input_tokens_min=min((r['input'] for r in rs), default=None),
                    input_tokens_max=max((r['input'] for r in rs), default=None),
                    raw_slo_pct=100*sum(passes(r,False) for r in rs)/n if n else None,
                    slo_pct=100*sum(passes(r,c==1) for r in rs)/n if n else None,
                    slo_ttft_ignored=c==1)
    valid = [r for r in rows if not r['error']]
    generated = sum(r['output'] for r in valid)
    visible = sum(r['visible_tokens'] for r in valid)
    details = [(r.get('usage') or {}).get('completion_tokens_details') or {} for r in valid]
    reasoning = sum(d['reasoning_tokens'] for d in details) if details and all(type(d.get('reasoning_tokens')) is int for d in details) else None
    complete = sum(len(rs)==len(CODE_TASKS) and all(r['classification']=='complete_text' for r in rs)
                   for rs in ([r for r in rows if r['session']==i] for i in range(expected)))
    all_stats = group(rows)
    all_stats['status'] = ('pass' if complete==expected and all_stats['slo_pct'] is not None and all_stats['slo_pct']>=a.slo_min else 'fail')
    return dict(concurrency=c, stage='explore', complete_conversations=complete, expected_conversations=expected,
                duration=duration, generated_tokens=generated, generated_tps=generated/duration,
                visible_tokens=visible, visible_tps=visible/duration, reasoning_tokens=reasoning,
                all=all_stats, first=group([r for r in rows if r['turn']==1]),
                continuation=group([r for r in rows if r['turn']>1]),
                per_turn={str(t):group([r for r in rows if r['turn']==t]) for t in range(1,len(CODE_TASKS)+1)})


def code_cohort(a, tok, corpus, c, window, directory, run_id, return_rows=False):
    """One closed cohort: C independent conversations, all turns; no external tool work."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    gate = threading.Barrier(c+1)
    deadline = None
    def session(i):
        history = [dict(role='system', content=f'Independent conversation {run_id}/{window}/{c}/{i}.\n'+CODE_SYSTEM)]
        folder = directory/f'c{c}-w{window}'/f'session-{i}'
        try:
            folder.mkdir(parents=True)
            client = V3Client(a, tok)
        except Exception:
            gate.abort(); raise
        rows = []
        gate.wait()
        try:
            for t, task in enumerate(CODE_TASKS, 1):
                history.append(dict(role='user',content=task+'\nAdditional repository context:\n'+corpus['contexts'][t-1]))
                r = client.request(code_payload(a,history), '/v1/chat/completions', deadline,
                                   text_mode=True, evidence=folder/f'turn-{t}')
                r.update(session=i,turn=t,classification=code_classify(r),ttft_ms=r['ttft']*1000,
                         visible_ttft_ms=r['visible_ttft']*1000 if r['visible_ttft'] is not None else None,
                         tpot_ms=r['decode_seconds']*1000/(r['output']-1) if r['output']>1 and not r['error'] else None)
                rows.append(r)
                # Only real visible assistant output goes back into the next prompt.
                history.append(dict(role='assistant',content=r['content']))
                print(f'code-multiturn C{c} window {window} session {i} turn {t}: {r["classification"]}',flush=True)
                if r['classification'] != 'complete_text':
                    break
        finally:
            client.close()
        return rows
    # Synchronize the cohort; no request starts before the shared deadline is set.
    with ThreadPoolExecutor(max_workers=c) as pool:
        jobs = [pool.submit(session,i) for i in range(c)]
        start = time.monotonic()
        deadline = start+a.point_timeout
        gate.wait()
        rows = [r for job in jobs for r in job.result()]
    duration = time.monotonic()-start
    # Retokenize visible text only after every conversation has finished.
    for r in rows:
        r['visible_tokens'] = len(tok.encode(r['content'],add_special_tokens=False))
        path = directory/f'c{c}-w{window}'/f'session-{r["session"]}'/f'turn-{r["turn"]}.result.json'
        path.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
    result = code_summary(rows,c,a,duration)
    result['window'] = window
    if return_rows:
        result['_rows'] = rows
    return result


def run_code_multiturn(a):
    # Separate protocol identity prevents silently replacing synthetic agent_60k results.
    code_options(a)
    try:
        conc = [int(x) for x in (a.conc or '1,8,16,32').split(',')]
    except ValueError as e:
        raise ValueError('invalid --conc') from e
    if not conc or conc != sorted(set(conc)) or not all(1<=c<=a.max_concurrency<=4096 for c in conc):
        raise ValueError('--conc must be increasing unique positive integers within --max-concurrency')
    if not 1<=a.code_windows<=16:
        raise ValueError('invalid code windows')
    a.slo = parse_slo(a.slo) if isinstance(a.slo,str) else a.slo
    a.point_timeout = 1800 if a.point_timeout is None else a.point_timeout
    if any(not math.isfinite(x) or x<=0 for x in [a.request_timeout,a.point_timeout,*a.slo,a.slo_min,a.success_min]) or a.slo_min>100 or a.success_min>100:
        raise ValueError('timeouts/SLO thresholds must be finite and positive')
    kwargs = a.code_chat_template_kwargs
    corpus = code_context(a.code_context)
    identity = dict(protocol=CODE_PROTOCOL,model=a.served_model_name or a.model,model_revision=a.model_revision,
                    tokenizer=a.tokenizer or a.model,tokenizer_revision=a.tokenizer_revision,
                    script_sha256=file_digest(__file__),corpus_sha256=file_digest(a.code_context),
                    source_url=corpus['upstream_url'],source_revision=corpus['upstream_commit'],
                    task_sha256=hashlib.sha256(json.dumps([CODE_SYSTEM,CODE_TASKS]).encode()).hexdigest(),
                    temperature=0,output_policy='natural',max_tokens=a.code_output_tokens,
                    chat_template_kwargs=kwargs,thinking_token_budget=a.code_thinking_budget,
                    cache='unique session prefix; own conversation reused; no global reset',
                    tools=False,execute_code=False,concurrencies=conc,windows=a.code_windows,
                    first_ttft_ms=a.code_first_ttft_ms,continuation_ttft_ms=a.slo[0],tpot_ms=a.slo[1],
                    c1_ttft_ignored=True,slo_min=a.slo_min,success_min=a.success_min,
                    request_timeout=a.request_timeout,cohort_timeout=a.point_timeout,
                    server_config=a.server_config,engine=a.engine,spec=a.spec,
                    visible_token_count_source='local tokenizer after timed cohort',
                    generated_token_count_source='server usage, includes reasoning')
    if a.plan:
        print(json.dumps(identity,ensure_ascii=False,indent=2));return
    if not a.base_url or not a.model:
        raise ValueError('code-multiturn needs --base-url and --model')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model,revision=None if a.tokenizer_revision=='unspecified' else a.tokenizer_revision)
    identity['context_tokens'] = [len(tok.encode(x,add_special_tokens=False)) for x in corpus['contexts']]
    directory = Path(a.out)
    directory.mkdir(parents=True,exist_ok=False)
    (directory/'context.json').write_text(json.dumps(corpus,ensure_ascii=False,indent=2)+'\n')
    report = dict(protocol=CODE_PROTOCOL,profile='code-multiturn',status='running',identity=identity,
                  run_id=uuid.uuid4().hex,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),points=[])
    def save():
        target=directory/'report.json';tmp=directory/'report.json.tmp'
        tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');tmp.replace(target)
    save()
    try:
        for c in conc:
            for w in range(a.code_windows):
                point=code_cohort(a,tok,corpus,c,w,directory,report['run_id'])
                report['points'].append(point);save()
                if point['complete_conversations']!=c:
                    raise RuntimeError('incomplete response/conversation; stopped before further cohorts')
        report['status']='complete'
    except (Exception,KeyboardInterrupt) as e:
        report['status']='incomplete';report['error']=str(e)
    finally:
        report['finished_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());save()
    print(f'Report: {directory / "report.json"}; {report["status"]}',flush=True)
    if report['status']!='complete':
        raise SystemExit(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--protocol', choices=['v2','v3'], default='v3', help='v3: staged steady/cold measurement; v2: legacy batch protocol')
    ap.add_argument('--workloads', help='v3 only: comma-separated workload keys, e.g. agent_60k')
    ap.add_argument('--preflight-only', action='store_true', help='v3: check protocol and lengths without concurrency scan')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--retest', help='with --resume: comma-separated point IDs or workload names')
    ap.add_argument('--c1-purpose', choices=['speed','capacity'], default='speed', help='C1 speed sampling does not certify SLO/tail capacity')
    ap.add_argument('--request-timeout', type=float, default=180, help='seconds without socket progress; bounded by window deadline')
    ap.add_argument('--settle-seconds', type=float, default=30)
    ap.add_argument('--explore-requests', type=int, default=16)
    ap.add_argument('--explore-seconds', type=float, default=15)
    ap.add_argument('--confirm-windows', type=int, default=3)
    ap.add_argument('--max-confirm-windows', type=int, default=5)
    ap.add_argument('--speed-requests', type=int, default=8)
    ap.add_argument('--speed-seconds', type=float, default=60)
    ap.add_argument('--speed-tokens', type=int, default=8000)
    ap.add_argument('--boundary-margin', type=float, default=1)
    ap.add_argument('--continue-from', help='Stopped v3 results directory; preserve completed points and verify measurement identity in a new output directory')
    ap.add_argument('--capacity-confirmation', choices=['two-of-three','unanimous'], default='two-of-three', help='capacity: at least two passing windows out of exactly three; speed policy unchanged')
    ap.add_argument('--continuation-extra-points', type=int, default=0, help='additional adaptive points per workload when continuing a completed run')
    ap.add_argument('--confirmation-policy', choices=['capacity-first','thorough'], default='capacity-first', help='capacity-first: confirm highest passing C, refine gaps after confirmation within workload budget, cap capacity at confirm-windows; thorough: also confirm peak/failing boundary with up to max-confirm-windows')
    ap.add_argument('--early-fail-margin', type=float, default=5, help='Stop capacity points after sufficient complete windows at least this many SLO percentage points below target; 0 disables')
    ap.add_argument('--stability-tolerance', type=float, default=.1)
    ap.add_argument('--profile', choices=['formal', 'smoke', 'natural', 'custom', 'code-multiturn'], help='默认 formal；显式 --dataset/--matrix 等旧扫描参数使用 custom')
    ap.add_argument('--plan', action='store_true', help='只输出正式/冒烟计划，不连接服务')
    ap.add_argument('--baseline', help='同协议 report.json 或其目录；匹配负载、配置与数据哈希后比较')
    ap.add_argument('--smoke-focus', choices=['general', 'spec', 'long-output'], default='general')
    ap.add_argument('--smoke-extra-points', type=int, choices=[0, 2, 3], default=0, help='发现可比收益后追加边界探索；默认 0')
    ap.add_argument('--min-seconds', type=float, help='v3 每个容量确认窗口最短时长，默认60秒；探索/速度窗口有独立参数')
    ap.add_argument('--point-timeout', type=float, help='每点总时限：formal 1800、smoke 180 秒（含预热/初始化）')
    ap.add_argument('--max-concurrency', type=int, default=128)
    ap.add_argument('--success-min', type=float, default=99)
    ap.add_argument('--slo-relative-tolerance', type=float, default=5, help='SLO target relative allowance in percent; effective minimum = target * (1 - allowance/100); 0 disables')
    ap.add_argument('--slo-min', type=float, default=90, help='请求同时满足 TTFT/TPOT 的最低比例（默认90%）')
    ap.add_argument('--skip-accuracy', action='store_true', help='跳过正式/冒烟默认正确性检查，报告中保留配置')
    ap.add_argument('--model-revision', default='unspecified', help='服务端模型权重 revision（记录用）')
    ap.add_argument('--tokenizer-revision', default='unspecified', help='tokenizer revision（记录用）')
    ap.add_argument('--server-config', default='', help='不含密钥的服务端参数、硬件、驱动说明（记录用）')
    ap.add_argument('--coding-dataset', default=HF_CODING, help='建议用 hf:<固定快照本地路径>')
    ap.add_argument('--edit-dataset', default='hf:vdaita/edit_10k_char')
    ap.add_argument('--base-url', help='vLLM 服务地址，例如 http://10.0.0.10:8000')
    ap.add_argument('--model', help='请求里的模型名（与服务端 served-model-name 一致）')
    ap.add_argument('--tokenizer', help='本地 tokenizer 路径（默认用 --model 去 Hugging Face 取）')
    ap.add_argument('--served-model-name')
    ap.add_argument('--endpoint', default='/v1/completions')
    ap.add_argument('--dataset', default='random',
                    help="random（默认，按矩阵造数据）| hf:<repo>[:split[:subset]] | sharegpt:<json> | custom:<jsonl> | prefix:<前缀长>:<后缀长>:<前缀个数>")
    ap.add_argument('--no-default-suite', action='store_true', help='关闭默认附加的五组负载，只跑原有配置')
    ap.add_argument('--sharegpt-path', default='/data/ShareGPT_V3_unfiltered_cleaned_split.json', help='默认套件的 ShareGPT JSON 路径')
    ap.add_argument('--custom-path', default='/data/agent_traces.jsonl', help='默认套件的 Agent traces JSONL 路径（已套模板，直接发原文）')
    ap.add_argument('--conc', help='非 random 数据集时扫描的并发列表（默认 1,4,8,16,32,64；--hf-coding 默认 1,4,8,16,32）')
    ap.add_argument('--output-len', type=int, help='非 random 数据集时固定输出长度（配合 --ignore-eos）；不填则用数据集自带长度')
    ap.add_argument('--hf-name', help='--dataset hf 用本地路径时，对应的 Hugging Face 名称')
    ap.add_argument('--skip-chat-template', action='store_true', help='不套对话模板直接发原文：custom 数据已套好模板时，或 hf 数据集而 tokenizer 没有 chat_template 时（更好的做法是 --tokenizer 指向带模板的 tokenizer）')
    ap.add_argument('--backend', default='vllm', help='vllm（/v1/completions）或 openai-chat（配 --endpoint /v1/chat/completions）')
    ap.add_argument('--matrix', help="自定义扫描矩阵，例如 '3000:1000:50:1,4,8;60000:1000:95:8,16,32'（输入:输出:命中%%:并发；命中写 cold = 完全冷启动）")
    ap.add_argument('--req-per-conc', type=int, default=4, help='每个点的请求数 = 并发 × 这个值（默认 4，即每个点约 4 轮；吞吐收尾误差约 1/轮数）')
    ap.add_argument('--min-requests', type=int, help='v3 每个容量确认窗口最少成功请求32；探索用 --explore-requests，C1速度用 --speed-requests')
    ap.add_argument('--stop-ttft', type=float, default=3000, help='过载即停：某点首字 p50 超过这个毫秒数且达标率低于 --stop-slo，这组不再测更高并发（默认 3000；0 关闭）')
    ap.add_argument('--stop-slo', type=float, default=50, help='过载即停的达标率门槛 %%（默认 50）')
    ap.add_argument('--warmup', type=int, default=8, help='v2/custom 每个点预热请求数；v3 使用 --settle-seconds')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--extra', help='原样传给 vllm bench serve 的其他参数')
    ap.add_argument('--vllm', default='vllm', help='vllm 命令路径')
    ap.add_argument('--out', default='ardelva_bench_' + time.strftime('%Y%m%d_%H%M%S'), help='结果目录')
    # 提交
    ap.add_argument('--post', action='store_true', help='测完提交到 ardelva.ai')
    ap.add_argument('--token', help='个人令牌（在 ardelva.ai/me 生成；也可用环境变量 ARDELVA_TOKEN）：提交需要登录身份，记录归在你的账号下')
    ap.add_argument('--site', default='https://ardelva.ai')
    ap.add_argument('--model-key'); ap.add_argument('--deploy-key'); ap.add_argument('--hw-key')
    ap.add_argument('--submitter', default='Ardelva Lab'); ap.add_argument('--engine')
    ap.add_argument('--tool'); ap.add_argument('--spec', choices=['on', 'off'])
    ap.add_argument('--link'); ap.add_argument('--notes')
    ap.add_argument('--new-record', action='store_true', help='带核验密钥时不合并进已有记录，另起一条（默认：同配置、同引擎、同投机开关的已核验记录里同点覆盖、新点追加）')
    ap.add_argument('--date', help='测试日期 YYYY-MM-DD（提交已有结果时填当时的日期，默认今天）')
    # 不重测，提交已有结果
    ap.add_argument('--from-csv', help='直接提交已有的 ardelva_points.csv，不跑压测')
    ap.add_argument('--from-json', nargs='+', help='直接提交 vllm bench serve 保存的结果 JSON（目录或文件），不跑压测')
    ap.add_argument('--ds', help='--from-json 时这些结果用的数据集（默认 random），如 hf:likaixin/InstructCoder')
    ap.add_argument('--hf-coding', nargs='?', const=HF_CODING, help=f'random 跑完后再用真实编程数据集扫一遍并发（默认 {HF_CODING}，并发取 --conc，输出取 --output-len 或 1000）')
    ap.add_argument('--realtext', help='tools/build_realtext.py 生成的目录：random 跑完后再依次跑其中的 realtext_3k / realtext_10k（等）jsonl，并发取 --conc，输出取 --output-len 或 1000')
    ap.add_argument('--think', action='store_true', help='配合 --realtext：再用 realtext_10k 跑一组长输出（思考模式 / 代码生成），输出 --think-output，并发 --think-conc')
    ap.add_argument('--think-output', type=int, default=4000, help='思考模式组的输出长度（默认 4000）')
    ap.add_argument('--think-conc', default='1,8,32', help='思考模式组的并发（默认 1,8,32）')
    ap.add_argument('--multiturn', nargs='?', const='code-multiturn', help='单独跑编程多轮；显式传 multiturn:... 可复现旧合成负载')
    ap.add_argument('--api-key', help='推理服务的 API key（vLLM 用 --api-key 启动时；也可设环境变量 OPENAI_API_KEY）')
    ap.add_argument('--mt-dir', help='本地 vllm/benchmarks/multi_turn 目录（不填则下载固定版本到 ~/.cache/ardelva）')
    ap.add_argument('--hit', type=float, help='兼容旧参数；不再把人为指定值当成实测缓存命中率')
    # 按速率压测与服务目标
    ap.add_argument('--rate', help='按请求速率扫描（个/秒，泊松到达），如 0.5,1,2,4；对矩阵每一行（或数据集）再跑一遍，替代并发扫描时配合 --matrix')
    ap.add_argument('--rate-cap', type=int, default=256, help='按速率压测时的并发上限（默认 256）')
    ap.add_argument('--rate-seconds', type=int, default=120, help='按速率压测时每个点的目标时长（秒），请求数 = 速率 × 时长（默认 120）')
    ap.add_argument('--burstiness', type=float, default=1.0, help='到达的突发程度（1 = 泊松；越小越突发），传给 vllm bench serve')
    ap.add_argument('--text-32k-ttft-ms', type=float, default=5000, help='v3 text_32k TTFT target in ms (default 5000); other workloads retain --slo')
    ap.add_argument('--slo', default='ttft:3000,tpot:50', help='服务目标（ms），所有点按它统计达标率与达标产能（默认 ttft:3000,tpot:50）')
    ap.add_argument('--only-rate', action='store_true', help='只做按速率扫描，不做并发扫描')
    # 精度检查
    ap.add_argument('--accuracy', action='store_true', help=f'压测前跑精度检查（{QC_SET}，40 题）并随结果提交')
    ap.add_argument('--accuracy-only', action='store_true', help='只跑精度检查，不压测')
    ap.add_argument('--accuracy-min', type=float, help='答对比例低于这个值（%%）就停止，不压测、不提交')
    ap.add_argument('--accuracy-ref', help='参考答案文件（--accuracy-save 生成），逐题比对答案是否一致')
    ap.add_argument('--accuracy-save', help='把本次答案存为参考答案文件')
    ap.add_argument('--accuracy-par', type=int, default=8, help='精度检查并行请求数（默认 8）')
    ap.add_argument('--accuracy-max-tokens', type=int, default=4096, help='每题最多生成 token（思考模型需要留足，默认 4096）')
    ap.add_argument('--code-context', default=str(Path(__file__).with_name('code_context.json')), help='coding multiturn: frozen Requests source corpus JSON')
    ap.add_argument('--code-windows', type=int, default=1, help='code-multiturn: complete conversation cohorts per concurrency')
    ap.add_argument('--code-output-tokens', type=int, default=32768, help='code-multiturn: natural-stop output ceiling (includes reasoning)')
    ap.add_argument('--code-thinking-budget', type=int, help='code-multiturn: server-enforced thinking_token_budget; requires backend support')
    ap.add_argument('--code-model-preset', choices=['deepseek-v41'], help='coding only: thinking=true, native effort=high, thinking budget=24576 (vLLM support required); explicit settings override')
    ap.add_argument('--code-chat-template-kwargs', default='{}', help='code-multiturn: explicit JSON template settings, e.g. {"reasoning_effort":0.9}')
    ap.add_argument('--code-first-ttft-ms', type=float, help='code-multiturn: optional first-turn TTFT target; informational by default')
    a = ap.parse_args()
    try:apply_slo_tolerance(a)
    except ValueError as e:ap.error(str(e))
    if a.multiturn == 'code-multiturn':
        if a.profile not in (None,'code-multiturn'):
            ap.error('--multiturn is a standalone coding profile; formal/smoke already include it')
        a.profile = 'code-multiturn'
    if a.profile == 'code-multiturn':
        allowed = {'--profile','--multiturn','--base-url','--model','--served-model-name','--tokenizer','--model-revision',
                   '--tokenizer-revision','--server-config','--engine','--spec','--conc','--max-concurrency',
                   '--out','--plan','--api-key','--request-timeout','--point-timeout','--slo','--slo-min',
                   '--success-min','--code-context','--code-windows','--code-output-tokens',
                   '--code-thinking-budget','--code-model-preset','--code-chat-template-kwargs','--code-first-ttft-ms'}
        unsupported = {x.split('=')[0] for x in sys.argv[1:] if x.startswith('--')} - allowed
        if unsupported:
            ap.error('code-multiturn does not accept: ' + ', '.join(sorted(unsupported)))
        try:
            run_code_multiturn(a)
        except ValueError as e:
            ap.error(str(e))
        return

    explicit = set(x.split('=')[0] for x in sys.argv[1:])
    custom_options = {'--dataset', '--matrix', '--conc', '--rate', '--only-rate', '--no-default-suite', '--hf-coding', '--multiturn', '--think', '--output-len'}
    a.profile = a.profile or ('custom' if explicit & custom_options else 'formal')
    if a.profile == 'natural' and a.conc:
        try:
            cs = [int(c) for c in a.conc.split(',')]
            if not cs or len(cs) > 48 or any(c < 1 or c > 4096 for c in cs):
                raise ValueError()
        except ValueError:
            ap.error('--conc 需要 1–4096 的并发整数列表，最多 48 项')
    if a.profile != 'custom' and explicit & (custom_options - ({'--conc'} if a.profile == 'natural' else set())):
        ap.error('formal/smoke 的点位由方案控制；自定义扫描请用 --profile custom')
    a.point_timeout = a.point_timeout if a.point_timeout is not None else (180 if a.profile == 'smoke' else 1800)
    a.min_requests = a.min_requests if a.min_requests is not None else (16 if a.profile == 'smoke' else 128 if a.protocol == 'v2' and a.profile in ('formal', 'natural') else 32)
    a.min_seconds = a.min_seconds if a.min_seconds is not None else (25 if a.profile == 'smoke' else 60)
    if a.min_requests < 1 or not math.isfinite(a.min_seconds) or not math.isfinite(a.point_timeout) or a.min_seconds <= 0 or a.point_timeout <= 0 or not 1 <= a.max_concurrency <= 4096 or not 0 < a.success_min <= 100 or not 0 < a.slo_min <= 100:
        ap.error('样本数、时长、并发及达标阈值不合法')
    if a.hit is not None:
        ap.error('--hit 已停用：缓存观测缺失必须记为未知，不能用理论值冒充实测')
    if a.profile != 'custom' and a.extra:
        ap.error('formal/smoke 不接受 --extra 覆盖测量协议；请用 custom')
    if a.protocol=='v3' and a.smoke_extra_points:
        ap.error('--smoke-extra-points is supported by --protocol v2 only; v3 smoke remains a fixed six-point exploration')
    if (a.workloads or a.preflight_only) and (a.protocol!='v3' or a.profile=='custom'):
        ap.error('workloads/preflight-only require a v3 non-custom profile')
    if a.preflight_only and a.post:
        ap.error('preflight-only does not produce publishable performance results')
    if (a.resume or a.retest) and (a.protocol!='v3' or a.profile=='custom'):
        ap.error('resume/retest require a v3 non-custom profile')
    if a.retest and not a.resume:
        ap.error('--retest requires --resume')
    if not 0<=a.continuation_extra_points<=16 or (a.continuation_extra_points and not a.continue_from):ap.error('extra points require --continue-from and must be 0..16')
    if a.capacity_confirmation=='two-of-three' and a.confirm_windows!=3:ap.error('two-of-three requires --confirm-windows 3')
    if a.continue_from and (a.resume or a.retest or a.profile in ('custom','code-multiturn')):
        ap.error('--continue-from requires a new v3 profile output, without resume/retest')
    if not math.isfinite(a.early_fail_margin) or not (a.early_fail_margin==0 or a.boundary_margin<a.early_fail_margin<=100):
        raise SystemExit('early-fail-margin must be 0 or greater than boundary-margin and at most 100')
    if any(not math.isfinite(v) or v<=0 for v in (a.request_timeout,a.settle_seconds,a.explore_seconds,a.speed_seconds,a.explore_requests,a.speed_requests,a.speed_tokens)) or not 2<=a.confirm_windows<=a.max_confirm_windows<=8 or not 0<=a.boundary_margin<=10 or not 0<a.stability_tolerance<=1:
        ap.error('invalid staged sampling thresholds')
    a._skipped = []   # 过载即停跳过的并发（写进提交的备注）
    if not math.isfinite(a.text_32k_ttft_ms) or not 0 < a.text_32k_ttft_ms <= 1e8:
        ap.error('--text-32k-ttft-ms must be finite and positive')
    a.slo = parse_slo(a.slo); a.acc = None
    if any(not math.isfinite(x) or x <= 0 for x in a.slo):
        ap.error('--slo 阈值必须是有限正数')
    if a.accuracy_only or a.accuracy_ref or a.accuracy_save or a.accuracy_min is not None:
        a.accuracy = True
    if a.api_key:
        os.environ['OPENAI_API_KEY'] = a.api_key   # vllm bench serve 和多轮工具都从这里取
    if a.from_csv or a.from_json:
        a.post = True
        if not a.dataset or a.dataset == 'random':
            a.dataset = 'existing results'
    elif not a.plan and not (a.base_url and a.model):
        ap.error('需要 --base-url 和 --model（或用 --from-csv / --from-json 提交已有结果）')
    if a.post and not (a.model_key and a.deploy_key and a.hw_key and a.engine):
        ap.error('--post 需要 --model-key --deploy-key --hw-key --engine')
    if a.profile != 'custom' and not (a.from_csv or a.from_json or a.accuracy_only):
        if a.post and not a.plan:
            check_keys(a)
        (run_profile_v3 if a.protocol=='v3' else run_profile)(a)
        return
    if a.plan:
        ap.error('--plan 只适用于 formal/smoke')
    try:
        suite = default_suite(a)
    except ValueError as e:
        ap.error(str(e))
    if a.post:
        check_keys(a)   # 先确认三把 key 是部署测算的格式，免得测完几小时才在提交时被拒

    if a.from_csv or a.from_json:
        rows = rows_from_csv(a.from_csv) if a.from_csv else rows_from_json(a.from_json, a)
        if a.from_csv and Path(a.from_csv).with_name('report.json').exists():
            provenance = json.loads(Path(a.from_csv).with_name('report.json').read_text())
            if provenance.get('status') != 'complete':
                ap.error('相邻 report.json 标记实验不完整，不能按完整实验提交')
            if provenance.get('csv_sha256') != file_digest(a.from_csv):
                ap.error('CSV 与相邻 report.json 的哈希不一致，拒绝附加错误的实验身份')
            if not is_v3_protocol(provenance.get('protocol')) and provenance.get('profile') == 'smoke' and any(p.get('status') != 'pass' for p in provenance.get('points', [])):
                ap.error('冒烟存在不达标点，不能作为通过的实验提交')
            a._publication_profile = provenance.get('profile')
            a._publication_report = provenance
            a.new_record = True
        elif a.from_csv and any('capacity_ok' in row for row in rows):
            ap.error('v2 CSV 缺少同目录 report.json；请保留配套报告后补交')
        accf = Path(a.from_csv).with_name('ardelva_accuracy.json') if a.from_csv else None
        if accf and accf.exists():   # 同目录里有精度检查结果就一起提交
            a.acc = json.loads(accf.read_text()); print(f"附带精度检查：{a.acc.get('acc_set')} {a.acc.get('acc_pct')}%")
        print(f'读到 {len(rows)} 个点')
        if not rows:
            sys.exit('没有可提交的测量点')
        for r in rows:
            print(f"  输入 {r['isl']} / 输出 {r['osl']} / 命中 {r['hit']}% / C{r['c']} → {r['out_tps']} tok/s")
        post(a, rows)
        return
    outdir = Path(a.out).resolve(); outdir.mkdir(parents=True, exist_ok=True)   # 绝对路径：多轮工具在自己的目录里运行
    if a.accuracy:
        a.acc = run_accuracy(a, outdir)
        if a.accuracy_min is not None and a.acc['acc_pct'] < a.accuracy_min:
            sys.exit(f"精度检查 {a.acc['acc_pct']}% 低于 --accuracy-min {a.accuracy_min}%：停止，不压测、不提交（明细见 ardelva_accuracy.json）")
        if a.accuracy_only:
            return
    if a.dataset == 'random':
        matrix = parse_matrix(a.matrix) if a.matrix else DEFAULT_MATRIX
    else:   # 真实数据集：输入长度由数据决定，只扫并发；命中率用服务端 /metrics 实测值
        matrix = [(0, a.output_len or 0, 0.0, [int(c) for c in (a.conc or '1,4,8,16,32,64').split(',')])]
    runs = [(a.dataset, matrix)] + suite
    if a.multiturn and a.dataset == 'random':
        runs.append((a.multiturn, [(0, 0, 0.0, [int(c) for c in (a.conc or '1,4,8,16,32').split(',')])]))
    if a.realtext and a.dataset == 'random':
        for fn in sorted(Path(a.realtext).glob('realtext_*.jsonl'), key=lambda x: (len(x.stem), x.stem)):
            if fn.stem.endswith('60k') and a.multiturn:
                continue   # 60K 已由多轮负载覆盖
            cs = [int(c) for c in (a.conc or ('1,4,8,16,32' if fn.stem.endswith('32k') else '1,4,8,16,32,64')).split(',')]
            runs.append((f'custom:{fn.resolve()}', [(0, a.output_len or 1000, 0.0, cs)]))
        t10 = Path(a.realtext) / 'realtext_10k.jsonl'
        if a.think and t10.exists():   # 思考模式：10K 输入、长输出
            runs.append((f'custom:{t10.resolve()}', [(0, a.think_output, 0.0, [int(c) for c in a.think_conc.split(',')])]))
    if a.hf_coding and a.dataset == 'random' and not suite:
        runs.append((a.hf_coding, [(0, a.output_len or 1000, 0.0, [int(c) for c in (a.conc or '1,4,8,16,32').split(',')])]))
    rows = []
    out0, skip0, failed = a.output_len, a.skip_chat_template, []
    for ds, mtx in runs:
        a.dataset = ds
        a.skip_chat_template = skip0 or 'realtext_' in ds or (bool(suite) and ds == 'custom:' + a.custom_path)
        n0, a._tmpl_err = len(rows), False
        if ds != 'random' and not ds.startswith('multiturn'):
            a.output_len = mtx[0][1] or out0   # 每组负载自己的输出长度（思考模式组为 --think-output）
        for isl, osl, hit, cs in mtx:
            print(f'== 输入 {isl} / 输出 {osl} / 目标命中 ' + ('完全冷启动' if hit is COLD else f'{hit:.0%}') if a.dataset == 'random' else f'== 数据集 {a.dataset}', flush=True)
            for c in ([] if a.only_rate and a.rate else cs):
                r = run_mt_point(a, c, outdir) if a.dataset.startswith('multiturn') else run_point(a, isl, osl, hit, c, outdir)
                if r:
                    rows.append(r)
                else:
                    failed.append(f'{ds_label(ds)} C{c}')
                if a._tmpl_err:
                    break   # 缺对话模板时每个并发都会同样失败，不再空跑
                rest = [x for x in cs if x > c]
                if r and rest and a.stop_ttft and r.get('ttft_p50', 0) > a.stop_ttft and r.get('slo_pct', 0) < a.stop_slo:
                    msg = f"{ds_label(a.dataset) if a.dataset != 'random' else f'random {isl}/{osl}'} C{'/C'.join(map(str, rest))} 跳过（C{c} 已过载：首字 p50 {r['ttft_p50'] / 1000:.1f} s" + (f"、达标 {r['slo_pct']}%" if 'slo_pct' in r else '') + "）"
                    print('  ⏭ ' + msg, flush=True)
                    a._skipped.append(msg)
                    break
            if a.rate and not a.dataset.startswith('multiturn'):   # 按速率扫描（多轮负载的会话节奏由工具控制，不支持）
                for rt in [float(x) for x in a.rate.split(',')]:
                    r = run_point(a, isl, osl, hit, a.rate_cap, outdir, rate=rt)
                    if r:
                        rows.append(r)
                    else:
                        failed.append(f'{ds_label(ds)} rate={rt}')
            if a._tmpl_err:
                break
        if len(rows) == n0:
            failed.append(ds_label(ds) + ('（缺 chat_template）' if a._tmpl_err else ''))
            print(f'  ✗ {ds_label(ds)} 这一组 0 个点', file=sys.stderr, flush=True)
    a.dataset = runs[0][0]
    csv_path = outdir / 'ardelva_points.csv'
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    print(f'\n共 {len(rows)} 个点，CSV：{csv_path}（可直接粘贴到部署测算的「粘贴 CSV 导入」）')
    if a.post and rows and not failed:
        post(a, rows)
    if failed:   # 有整组没测出点：非零退出，免得外层脚本当成成功接着跑
        print(f'以下负载组 0 个点：{"、".join(failed)}', file=sys.stderr)
        sys.exit(3)


if __name__ == '__main__':
    main()
