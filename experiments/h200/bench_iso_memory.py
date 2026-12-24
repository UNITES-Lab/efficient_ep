#!/usr/bin/env python3
"""The same-budget question: at a fixed activation-memory budget, which path
runs the larger micro-batch, and does that buy throughput?

`bench_h200.py` asks "at the same micro-batch, who is faster", and there Hexa's
dataflow loses at prefill -- it spends time to save memory nobody asked it to
save. Hexa's actual claim is the other axis. This script measures, per variant,

    tokens/rank  ->  (ms per layer, peak activation MiB)

by sweeping the micro-batch, and then reports for each budget the largest
micro-batch that fits and the throughput there. A path that needs 1.5x less
memory per token reaches a 1.5x larger chunk at the same budget; whether that
is *faster* depends on where its own efficiency curve has saturated, which is
what the table shows.

Peak MiB is the same measurement `bench_h200.py` reports: allocator high-water
minus the resident baseline around one layer, so DeepEP's preallocated buffers
and the weights are excluded and only the transient activations count.

All paths get the fused-SwiGLU epilogue unless `--no-fuse-swiglu`: it is a
shared improvement and leaving it out of one side would not be a comparison.
"""
import argparse, os
from types import SimpleNamespace

import torch
import torch.distributed as dist

import deep_ep
import deep_gemm

import bench_h200 as B

FWD = {
    'deepseek': B.fwd_deepseek,
    'hexa-A': B.fwd_hexa_a,
    'hexa-A-gather': B.fwd_hexa_a_gather,
    'hexa-D': B.fwd_hexa_d,
    'hexa': B.fwd_hexa,
    'hexa-gather': B.fwd_hexa_gather,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experts', type=int, default=256)
    ap.add_argument('--tokens', type=int, nargs='+',
                    default=[256, 512, 1024, 2048, 4096, 8192, 16384])
    ap.add_argument('--budgets', type=int, nargs='+', default=[128, 256, 512, 1024],
                    help='activation-memory budgets in MiB')
    ap.add_argument('--variants', nargs='+', default=list(FWD))
    ap.add_argument('--iters', type=int, default=30)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--max-alignment', type=int, default=0,
                    help='cap the group alignment (default 0, uncapped on SM90).')
    ap.add_argument('--no-fuse-swiglu', action='store_true')
    args = ap.parse_args()

    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world)
    dev = torch.device('cuda', rank)
    dist.all_reduce(torch.zeros(1, device=dev)); torch.cuda.synchronize()

    def log(m):
        if rank == 0:
            print(m, flush=True)

    fuse = not args.no_fuse_swiglu
    ne = args.experts
    log(f'EP{world} on {torch.cuda.get_device_name(rank)}, hidden={B.HIDDEN} '
        f'inter={B.INTER} top-{B.TOPK}, {ne} experts ({ne // world}/rank), '
        f'{deep_gemm.get_num_sms()} SMs'
        + (', fused SwiGLU' if fuse else '')
        + f', BLOCK_M capped at {args.max_alignment}')

    max_tok = max(args.tokens)
    deep_gemm.set_mk_alignment_for_contiguous_layout(
        deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout())
    buf = deep_ep.ElasticBuffer(dist.group.WORLD, num_max_tokens_per_rank=max_tok,
                                hidden=B.HIDDEN, num_topk=B.TOPK, explicitly_destroy=True)
    w = B.make_weights(ne, world, rank, dev, fuse_swiglu=fuse)

    res = {}
    for rep in range(args.reps):
        for ntok in args.tokens:
            rows_per_expert = max(1, world * ntok * B.TOPK // ne)
            # The library's answer (a constant 128 on SM90), unsnapped and
            # untuned, so that the micro-batch sweep varies the micro-batch and
            # not the tile. `tune=True` here would pick BLOCK_M=256, which has
            # no legal configuration together with the fused epilogue's pinned
            # BLOCK_N=256 -- the smem budget has no candidate left.
            a = B.pick_alignment(rows_per_expert, args.max_alignment,
                                 snap=False, tune=False)
            deep_gemm.set_mk_alignment_for_contiguous_layout(a)
            gen = torch.Generator(device=dev).manual_seed(4242 + rank)
            x = torch.randn((ntok, B.HIDDEN), generator=gen, device=dev, dtype=torch.bfloat16)
            logits = torch.randn((ntok, ne), generator=gen, device=dev, dtype=torch.float32)
            idx, tw = B.route(logits, B.TOPK)
            for name in args.variants:
                fn = (lambda name=name: FWD[name](buf, w, x, idx, tw, ntok, a))
                ms, mib = B.timed(fn, args.iters), B.peak_mib(fn)
                t = torch.tensor([ms, mib], device=dev)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                res[(rep, ntok, name)] = (t[0].item(), t[1].item())
            x = logits = idx = tw = None
            torch.cuda.empty_cache()
        log(f'  rep {rep}{"  (discarded: cold JIT cache)" if rep == 0 else ""}')

    keep = [r for r in range(args.reps) if r > 0] or [0]

    def med(ntok, name, i):
        v = sorted(res[(r, ntok, name)][i] for r in keep)
        return v[len(v) // 2]

    log('')
    log('Micro-batch sweep (per rank)')
    log(f'{"tokens":>7} | ' + ' | '.join(f'{n:>26}' for n in args.variants))
    log(f'{"":>7} | ' + ' | '.join(f'{"ms":>7}{"MiB":>7}{"ktok/s":>9}   ' for _ in args.variants))
    log('-' * (10 + 29 * len(args.variants)))
    for ntok in args.tokens:
        cells = []
        for name in args.variants:
            ms, mib = med(ntok, name, 0), med(ntok, name, 1)
            cells.append(f'{ms:>7.3f}{mib:>7.0f}{ntok / ms:>9.1f}   ')
        log(f'{ntok:>7} | ' + ' | '.join(cells))

    log('')
    log('At a fixed activation-memory budget: largest micro-batch that fits, and '
        'its throughput')
    log(f'{"budget":>7} | ' + ' | '.join(f'{n:>24}' for n in args.variants) + ' | vs deepseek')
    log(f'{"MiB":>7} | ' + ' | '.join(f'{"tokens":>8}{"ktok/s":>9}       ' for _ in args.variants)
        + ' | ' + '  '.join(f'{n:>13}' for n in args.variants[1:]))
    log('-' * (12 + 27 * len(args.variants) + 16 * max(0, len(args.variants) - 1)))
    for bud in args.budgets:
        best, cells = {}, []
        for name in args.variants:
            fits = [n for n in args.tokens if med(n, name, 1) <= bud]
            if fits:
                n = max(fits)
                best[name] = n / med(n, name, 0)          # tokens per ms
                cells.append(f'{n:>8}{best[name]:>9.1f}       ')
            else:
                best[name] = None
                cells.append(f'{"--":>8}{"":>9}       ')
        ratios = []
        for name in args.variants[1:]:
            ratios.append(f'{best[name] / best[args.variants[0]]:>12.2f}x'
                          if best.get(name) and best.get(args.variants[0]) else f'{"--":>13}')
        log(f'{bud:>7} | ' + ' | '.join(cells) + ' | ' + '  '.join(ratios))

    log('')
    log('Marginal cost, from the two largest micro-batches (the regime a real '
        'chunked prefill runs in)')
    log(f'{"variant":>14} {"MiB / 1k tokens":>16} {"ms / 1k tokens":>15} '
        f'{"tokens / MiB":>13}')
    n1, n0 = args.tokens[-1], args.tokens[-2]
    for name in args.variants:
        dm = (med(n1, name, 1) - med(n0, name, 1)) / (n1 - n0) * 1000
        dt = (med(n1, name, 0) - med(n0, name, 0)) / (n1 - n0) * 1000
        log(f'{name:>14} {dm:>16.1f} {dt:>15.3f} {1000 / dm:>13.0f}')

    buf.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
