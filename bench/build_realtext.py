#!/usr/bin/env python3
"""造「有意义文本」的 custom jsonl（vllm bench serve --dataset-name custom），用于测 MTP/投机解码在真实文本上的接受率。

每条 prompt = 共享前缀（源码目录拼接，模拟前缀缓存命中） + 独立正文（HF 数据集） + 固定问题。
默认 3K: 1500 条（前缀 1500 tok + 正文 1500 tok ≈ hit50）；10K: 1000 条（前缀 5000 + 正文 5000 ≈ hit50）；32K: 600 条（前缀 16000 + 正文 16000 ≈ hit50，长文档 / 大 RAG / Agent 首轮）；60K: 700 条（前缀 57000 + 正文 3000 ≈ hit95）。
文件名 realtext_<名称>.jsonl；ardelva_bench.py 用 --dataset custom:<文件> 时自动记为数据集 realtext:<名称>。
建议压测时加 --skip-chat-template 保持长度。

示例:
  python3 build_realtext.py --tokenizer /data/models/xxx --prefix-src ~/vllm/vllm \
      --spec 3k:1500:1500:1500 --spec 10k:5000:5000:1000 --spec 32k:16000:16000:600 --spec 60k:57000:3000:700
"""
import argparse, glob, json, os

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tokenizer', required=True, help='tokenizer 路径或 HF 名（与被测模型一致）')
    ap.add_argument('--prefix-src', required=True, help='共享前缀源码目录（递归读取）')
    ap.add_argument('--prefix-glob', default='**/*.py', help='前缀文件 glob（默认 **/*.py）')
    ap.add_argument('--prefix-max-files', type=int, default=600)
    ap.add_argument('--dataset', default='likaixin/InstructCoder', help='正文 HF 数据集')
    ap.add_argument('--dataset-split', default='train')
    ap.add_argument('--dataset-rows', type=int, default=60000)
    ap.add_argument('--fields', default='instruction,input,output', help='拼接的数据集字段')
    ap.add_argument('--question', default='\n\n请逐段解释上面代码/文本的作用，并给出改进建议。')
    ap.add_argument('--spec', action='append',
                    help="名称:前缀tok:正文tok:条数，可重复；默认 3k:1500:1500:1500、10k:5000:5000:1000、32k:16000:16000:600、60k:57000:3000:700")
    ap.add_argument('--out-dir', default='.')
    a = ap.parse_args()
    specs = a.spec or ['3k:1500:1500:1500', '10k:5000:5000:1000', '32k:16000:16000:600', '60k:57000:3000:700']

    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    ds = load_dataset(a.dataset, split=a.dataset_split)
    fields = a.fields.split(',')
    txt = ['\n'.join(str(r.get(k, '')) for k in fields) for r in ds.select(range(min(a.dataset_rows, len(ds))))]
    files = sorted(glob.glob(os.path.join(os.path.expanduser(a.prefix_src), a.prefix_glob), recursive=True))
    ids = tok.encode('\n\n'.join(open(f, errors='ignore').read() for f in files[:a.prefix_max_files]), add_special_tokens=False)
    pool = tok.encode('\n\n'.join(txt), add_special_tokens=False)
    print('prefix toks', len(ids), 'pool toks', len(pool))
    os.makedirs(a.out_dir, exist_ok=True)
    for s in specs:
        name, pl, bl, n = s.split(':'); pl, bl, n = int(pl), int(bl), int(n)
        if len(ids) < pl or len(pool) < bl + 1:
            raise SystemExit(f'{name}: 前缀/正文 token 不足（prefix {len(ids)} < {pl} 或 pool {len(pool)}）')
        P = tok.decode(ids[:pl])
        fn = os.path.join(a.out_dir, f'realtext_{name}.jsonl')
        with open(fn, 'w') as f:
            for k in range(n):
                o = (k * bl) % (len(pool) - bl)
                f.write(json.dumps({'prompt': P + tok.decode(pool[o:o + bl]) + a.question}, ensure_ascii=False) + '\n')
        for l in open(fn).readlines()[:3]:
            print(fn, len(tok.encode(json.loads(l)['prompt'])))

if __name__ == '__main__':
    main()
