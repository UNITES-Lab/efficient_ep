"""Build and simulate layouts for the DeepEP integration."""
import argparse
import os
import sys

import numpy as np
import torch

# Runnable as a bare script, without run_qwen3.sh having set PYTHONPATH.
from deep_ep import collaboration, build_units, pack_groups, layout_for_layer, metrics


# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------

def report(priors, ranks_list, unit_size, log=print):
    v_all, c_all = priors['V'].numpy(), priors['C'].numpy()
    samples = priors['samples'].numpy().astype(np.int64)
    n_layers, n_exp = v_all.shape
    log(f'{n_layers} layers, {n_exp} experts, top-{samples.shape[2]}, '
        f'{samples.shape[1]} sampled tokens/layer, unit size {unit_size}\n')
    log(f'{"EP":>4s} {"CT ident":>9s} {"CT hexa":>9s} {"traffic":>8s}   '
        f'{"CV ident":>9s} {"CV hexa":>9s} {"balance":>8s}')
    for num_ranks in ranks_list:
        if n_exp % num_ranks or (n_exp // num_ranks) % unit_size:
            log(f'{num_ranks:4d}   (skipped: experts/units do not divide)')
            continue
        ci = cvi = ch = cvh = 0.0
        for L in range(n_layers):
            ident = np.arange(n_exp)
            a, b, _ = metrics(samples[L], ident, num_ranks); ci += a; cvi += b
            hexa = layout_for_layer(v_all[L], c_all[L], num_ranks, unit_size)
            a, b, _ = metrics(samples[L], hexa, num_ranks); ch += a; cvh += b
        n = n_layers
        ci, ch, cvi, cvh = ci/n, ch/n, cvi/n, cvh/n
        log(f'{num_ranks:4d} {ci:9.3f} {ch:9.3f} {(1-ch/ci)*100:7.1f}%   '
            f'{cvi:9.4f} {cvh:9.4f} {(1-cvh/max(1e-9,cvi))*100:7.1f}%')
    log('\n  CT = mean destination ranks per token (DeepEP sends one replica each);'
        '\n  CV = rank-level load imbalance. Both exact, from raw routing samples.')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    b = sub.add_parser('build', help='build a layout for a given EP degree')
    b.add_argument('priors'); b.add_argument('--out', required=True)
    b.add_argument('--ranks', type=int, required=True)
    b.add_argument('--unit-size', type=int, default=4)
    b.add_argument('--rotate', action='store_true',
                   help="rotate the group->rank map by layer index. The packing "
                        "balances activation mass per layer, but it balances it "
                        "the SAME way in every layer, so group 0 is the heavy "
                        "one everywhere and the residual imbalance ADDS over "
                        "depth instead of cancelling. Measured on Qwen3.6-35B / "
                        "RULER at EP8: per-layer CV 0.303 -> 0.147 (the layout "
                        "working), but layer-summed CV 0.037 -> 0.132 (the "
                        "layout hurting). Rotating leaves every per-layer "
                        "quantity untouched -- same groups, same per-layer "
                        "balance -- and decorrelates which rank is busiest.")

    s = sub.add_parser('simulate', help='CT / CV across EP degrees, no GPUs needed')
    s.add_argument('priors')
    s.add_argument('--ranks', default='2,4,8,16,32')
    s.add_argument('--unit-size', type=int, default=4)

    a = p.parse_args()
    priors = torch.load(a.priors, weights_only=False)
    if a.cmd == 'build':
        v_all, c_all = priors['V'].numpy(), priors['C'].numpy()
        layout = np.stack([layout_for_layer(v_all[L], c_all[L], a.ranks, a.unit_size)
                           for L in range(v_all.shape[0])])
        if a.rotate:
            # Slot `s` sits on rank `s // per_rank`; shifting every slot by
            # `L * per_rank` (mod num_experts) moves group `g` to rank
            # `(g + L) % ranks`. Pure relabelling of ranks, so the grouping and
            # every per-layer statistic are identical.
            per_rank = layout.shape[1] // a.ranks
            for L in range(layout.shape[0]):
                layout[L] = (layout[L] + L * per_rank) % layout.shape[1]
        torch.save({'layout': torch.from_numpy(layout), 'ranks': a.ranks,
                    'unit_size': a.unit_size, 'rotated': bool(a.rotate)}, a.out)
        print(f'wrote {a.out}: {layout.shape} for EP{a.ranks}, unit size {a.unit_size}')
    else:
        report(priors, [int(x) for x in a.ranks.split(',')], a.unit_size)


if __name__ == '__main__':
    main()
