#!/usr/bin/env python3
"""Build the six corpora the Hexa-MoE TPAMI paper evaluates on.

`qwen3_e2e.py --data` reads a JSONL of `{"text": ...}` and packs it into
fixed-length sequences, so every dataset here is flattened to one text field
and nothing else about the harness changes.

Dataset split for prefill and supervised fine-tuning

  inference (batched prefill)   general LM   RULER
                                math         Nemotron Math
                                code         GitHub Python Code
  training (SFT, 2k seq len)    general LM   Databricks-Dolly
                                math         NuminaMath-1.5
                                code         Magicoder-Evol

Sources are the public HF mirrors of each; RULER is the released generated
benchmark (`simonjegou/ruler`, the 4096 config -- the shortest native RULER
context, packed and chopped to the harness's sequence length), "GitHub Python
Code" is the Python subset of `codeparrot/github-code`, and "Nemotron Math" is
`nvidia/Nemotron-SFT-Math-v4`, the dataset ref [38] releases.

Each corpus is capped at `--target-tokens` characters/4 worth of text, which is
far more than any batch here draws: the largest cell is 32 sequences x 2048
tokens x 8 ranks = 524288 tokens.

Run: `python prepare_paper_data.py`  (needs network once; ~150 MB total)
"""
import argparse, json, os, sys

os.environ.pop('HF_HUB_OFFLINE', None)
from datasets import load_dataset

OUTDIR = 'data/paper'

# Roughly 4 chars per token; ask for 6x the largest batch so packing never runs
# short even on a tokenizer that is denser than that.
DEFAULT_CHARS = 5_000_000 * 4


def _ruler(row):
    return f"{row['context']}\n\n{row['question']}\n{row['answer_prefix']} " \
           f"{row['answer'][0] if row['answer'] else ''}"


def _nemotron(row):
    msgs = row.get('messages') or []
    parts = [m.get('content', '') for m in msgs if m.get('content')]
    return '\n\n'.join(parts) if parts else f"{row.get('problem','')}\n\n{row.get('expected_answer','')}"


def _dolly(row):
    ctx = row.get('context') or ''
    body = f"{row['instruction']}\n\n{ctx}\n\n{row['response']}" if ctx \
        else f"{row['instruction']}\n\n{row['response']}"
    return body


CORPORA = {
    # --- inference ---
    'ruler':          dict(repo='simonjegou/ruler', kw=dict(name='4096', split='test'),
                           fn=_ruler, domain='general', stage='inference'),
    'nemotron_math':  dict(repo='nvidia/Nemotron-SFT-Math-v4', kw=dict(split='train'),
                           fn=_nemotron, domain='math', stage='inference'),
    'github_python':  dict(repo='angie-chen55/python-github-code', kw=dict(split='train'),
                           fn=lambda r: r['code'], domain='code', stage='inference'),
    # --- training (SFT) ---
    'dolly':          dict(repo='databricks/databricks-dolly-15k', kw=dict(split='train'),
                           fn=_dolly, domain='general', stage='train'),
    'numinamath':     dict(repo='AI-MO/NuminaMath-1.5', kw=dict(split='train'),
                           fn=lambda r: f"{r['problem']}\n\n{r['solution']}",
                           domain='math', stage='train'),
    'magicoder':      dict(repo='ise-uiuc/Magicoder-Evol-Instruct-110K', kw=dict(split='train'),
                           fn=lambda r: f"{r['instruction']}\n\n{r['response']}",
                           domain='code', stage='train'),
}


def build(name, spec, max_chars, min_chars=200):
    out = os.path.join(OUTDIR, f'{name}.jsonl')
    if os.path.exists(out) and os.path.getsize(out) > max_chars * 0.9:
        print(f'{out}: already built ({os.path.getsize(out)} bytes), skipping')
        return
    ds = load_dataset(spec['repo'], streaming=True, **spec['kw'])
    total, n = 0, 0
    tmp = out + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for row in ds:
            try:
                text = spec['fn'](row)
            except Exception:
                continue
            if not text or len(text) < min_chars:
                continue
            f.write(json.dumps({'text': text}) + '\n')
            total += len(text); n += 1
            if total >= max_chars:
                break
    os.replace(tmp, out)
    print(f'{out}: {n} docs, {total} chars ({spec["repo"]}, {spec["domain"]}/{spec["stage"]})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chars', type=int, default=DEFAULT_CHARS)
    ap.add_argument('--only', nargs='*', default=list(CORPORA))
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    for name in args.only:
        try:
            build(name, CORPORA[name], args.chars)
        except Exception as e:
            print(f'{name}: FAILED {type(e).__name__}: {e}', file=sys.stderr)


if __name__ == '__main__':
    main()
