#!/usr/bin/env python3
"""Aggregate a locally generated JSONL benchmark ledger into Markdown summary tables."""
import argparse, json, os, statistics as st
from collections import defaultdict

LEDGER = 'data/ledger.jsonl'
DOMAIN = {'ruler': 'general', 'nemotron_math': 'math', 'github_python': 'code',
          'dolly': 'general', 'numinamath': 'math', 'magicoder': 'code'}
NICE = {'ruler': 'RULER', 'nemotron_math': 'Nemotron Math',
        'github_python': 'GitHub Python', 'dolly': 'Dolly',
        'numinamath': 'NuminaMath-1.5', 'magicoder': 'Magicoder-Evol'}


def load(path=LEDGER):
    recs = []
    for line in open(path):
        line = line.strip()
        if line:
            try:
                recs.append(json.loads(line))
            except Exception:
                pass
    return recs


def key(r):
    # `attn` and `layers` are part of a cell's identity, not incidental metadata.
    # Without them a FlashAttention-3 row and an SDPA row for the same
    # (model, task, EP, dataset, batch) land in one group and `collapse` takes
    # the median *across attention kernels*, which is not a measurement of
    # anything. Same for a depth-truncated training cell against a full one.
    return (r['model'], r['task'], r['ep'], r['data'].replace('.jsonl', ''),
            r.get('tokens_per_rank'), r.get('seq_len'),
            r.get('attn', 'sdpa'), r.get('layers'), r.get('routing', 'unspecified'),
            r.get('device_limit', 0), r.get('ppl_batch'), r.get('score_to_input_gradient'),
            tuple((t['reference'], t['inputs_sha256'], t['routes_sha256'])
                  for t in r.get('fixed_route_traces', [])))


def med(vals):
    return st.median(vals) if vals else float('nan')


def collapse(recs):
    """Median across passes, per cell, per variant."""
    byk = defaultdict(list)
    for r in recs:
        byk[key(r)].append(r)
    out = {}
    for k, group in byk.items():
        cell = dict(n=len(group), meta=group[0], variants={})
        for v in ('deepseek', 'hexa-gather'):
            rows = [row for g in group for row in g['rows'] if row['variant'] == v]
            if not rows:
                continue
            agg = {}
            for f in rows[0]:
                if f == 'variant':
                    continue
                vals = [x[f] for x in rows if isinstance(x.get(f), (int, float))]
                agg[f] = med(vals)
                agg[f + '_min'] = min(vals) if vals else float('nan')
                agg[f + '_max'] = max(vals) if vals else float('nan')
            cell['variants'][v] = agg
        for f in ('dedup_ratio', 'cv_epd', 'cv_sfd', 'expert_imbalance',
                  'ranks_per_token', 'rows_epd', 'rows_sfd'):
            vals = [g[f] for g in group if f in g]
            if vals:
                cell[f] = med(vals)
        out[k] = cell
    return out


def perf_table(cells, model, task, title, unit='ms', seq=None, attn=None):
    ks = sorted([k for k in cells if k[0] == model and k[1] == task
                 and (seq is None or k[5] == seq)
                 and (attn is None or k[6] == attn)],
                key=lambda k: (-k[2], k[3], k[4] or 0))
    if not ks:
        return ''
    L = [f'### {title}', '',
         '| EP | dataset | seq | local bs | layers | deepseek ms | hexa-gather ms | speedup | '
         'ds samp/s | hexa samp/s | ds act MiB | hexa act MiB | act saved | '
         'ds peak GiB | hexa peak GiB | peak saved | dedup | CV epd | CV sfd |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for k in ks:
        c = cells[k]
        d, h = c['variants'].get('deepseek'), c['variants'].get('hexa-gather')
        if not d or not h:
            continue
        m = c['meta']
        bs = m.get('n_seq')
        L.append(
            f"| {k[2]} | {NICE.get(k[3], k[3])} | {k[5]} | {bs} | {k[7]} | {d['ms']:.1f} | {h['ms']:.1f} | "
            f"**{d['ms']/h['ms']:.3f}x** | {d['samples_s']:.1f} | {h['samples_s']:.1f} | "
            f"{d['act_mib']:.0f} | {h['act_mib']:.0f} | **{d['act_mib']/h['act_mib']:.2f}x** | "
            f"{d['peak_gib_avg']:.2f} | {h['peak_gib_avg']:.2f} | "
            f"{d['peak_gib_avg']/h['peak_gib_avg']:.3f}x | "
            f"{c.get('dedup_ratio', float('nan')):.2f} | "
            f"{c.get('cv_epd', float('nan')):.4f} | {c.get('cv_sfd', float('nan')):.4f} |")
    L.append('')
    return '\n'.join(L)


def decode_table(cells, model, attn=None):
    ks = sorted([k for k in cells if k[0] == model and k[1] == 'decode'
                 and (attn is None or k[6] == attn)],
                key=lambda k: -k[2])
    if not ks:
        return ''
    L = ['### Decode', '',
         '| EP | ds ms/step | hexa ms/step | speedup | ds act MiB | hexa act MiB | '
         'act saved | ds peak GiB | hexa peak GiB | dedup |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for k in ks:
        c = cells[k]
        d, h = c['variants'].get('deepseek'), c['variants'].get('hexa-gather')
        if not d or not h:
            continue
        L.append(f"| {k[2]} | {d['ms']:.3f} | {h['ms']:.3f} | **{d['ms']/h['ms']:.3f}x** | "
                 f"{d['act_mib']:.0f} | {h['act_mib']:.0f} | {d['act_mib']/h['act_mib']:.2f}x | "
                 f"{d['peak_gib_avg']:.2f} | {h['peak_gib_avg']:.2f} | "
                 f"{c.get('dedup_ratio', float('nan')):.2f} |")
    L.append('')
    return '\n'.join(L)


def ppl_table(cells, model, attn=None):
    ks = sorted([k for k in cells if k[0] == model and k[1] == 'ppl'
                 and (attn is None or k[6] == attn)],
                key=lambda k: -k[2])
    if not ks:
        return ''
    L = ['### Correctness (perplexity on held-out real text)', '',
         '| EP | dataset | seq | routing | deepseek loss | ppl | hexa-gather loss | ppl | delta loss |',
         '|---|---|---|---|---|---|---|---|---|']
    for k in ks:
        c = cells[k]
        d, h = c['variants'].get('deepseek'), c['variants'].get('hexa-gather')
        if not d or not h:
            continue
        L.append(f"| {k[2]} | {NICE.get(k[3], k[3])} | {k[5]} | {k[8]} | {d['loss']:.5f} | {d['ppl']:.4f} | "
                 f"{h['loss']:.5f} | {h['ppl']:.4f} | {h['loss']-d['loss']:+.2e} |")
    L.append('')
    return '\n'.join(L)


def spread(cells):
    """Cells whose repeated measurements disagree by more than 2%."""
    bad = []
    for k, c in cells.items():
        if c['n'] < 2:
            continue
        for v, a in c['variants'].items():
            if 'ms' not in a or a['ms'] == 0:
                continue
            s = (a['ms_max'] - a['ms_min']) / a['ms']
            if s > 0.02:
                bad.append((k, v, s, a['ms_min'], a['ms_max']))
    return sorted(bad, key=lambda x: -x[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ledger', default=LEDGER)
    ap.add_argument('--out', default=None)
    ap.add_argument('--attn', default=None,
                    help='report only this attention kernel')
    args = ap.parse_args()
    recs = load(args.ledger)
    modes = {r.get('score_to_input_gradient') for r in recs if r['task'] == 'train'}
    if len(modes) > 1:
        ap.error("Use separate ledgers for different training score-gradient modes")
    cells = collapse(recs)
    models = sorted({k[0] for k in cells})
    attns = sorted({k[6] for k in cells})
    if args.attn:
        attns = [a for a in attns if a == args.attn]
    L = [f'# Paper-protocol matrix: {len(recs)} runs, {len(cells)} cells', '']
    for a in attns:
        L += [f'# Attention: {a}', '']
        for m in models:
            if not any(k[0] == m and k[6] == a for k in cells):
                continue
            L += [f'## {m}', '']
            L.append(perf_table(cells, m, 'prefill',
                                'Batched prefill (inference), 4k sequences -- the paper protocol',
                                seq=4096, attn=a))
            L.append(perf_table(cells, m, 'prefill',
                                'Sequence-length control: the same cells at 2k',
                                seq=2048, attn=a))
            L.append(perf_table(cells, m, 'train',
                                'Supervised fine-tuning (train step)', attn=a))
            L.append(decode_table(cells, m, attn=a))
            L.append(ppl_table(cells, m, attn=a))
    sp = spread(cells)
    if sp:
        L += ['## Cells with >2% run-to-run spread', '',
              '| cell | variant | spread | min ms | max ms |', '|---|---|---|---|---|']
        for k, v, s, lo, hi in sp[:25]:
            L.append(f'| {k} | {v} | {s*100:.1f}% | {lo:.2f} | {hi:.2f} |')
        L.append('')
    txt = '\n'.join(L)
    if args.out:
        open(args.out, 'w').write(txt)
        print(f'wrote {args.out}')
    else:
        print(txt)


if __name__ == '__main__':
    main()
