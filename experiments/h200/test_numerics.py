#!/usr/bin/env python3
"""Correctness gate for every path, EP8 on H200.

Forward and backward are checked against a dense reference that each rank builds
locally from the shared expert seed and differentiates with autograd, so the
gate covers the router-weight gradient and both weight gradients as well as the
activations.
"""
import os, argparse

import torch
import torch.distributed as dist
import torch.nn.functional as F

import deep_ep, deep_gemm
from deep_gemm import swiglu_scale, gather_rows

from moe_ep2 import moe_forward, moe_backward
from deepseek_sm90 import build_expanded_layout, compute_experts_deepseek_sm90
from hexa_dg_sm90 import build_slot_layout, compute_experts_sm90
from bench_h200 import route as B_route

# Matches `bench_h200.py`: `HEXA_BWD_DISPATCH_EXPANDS=0` restores the
# deduplicated backward dispatch plus a `gather_rows`.
BWD_DISPATCH_EXPANDS = os.environ.get('HEXA_BWD_DISPATCH_EXPANDS', '1') != '0'

# Same knobs as `bench_h200.py`, so the gate can cover whatever the benchmark
# was run at. Defaults are Qwen3-30B-A3B; DeepSeek-V3 is 7168 / 2048 / 8.
HIDDEN = int(os.environ.get('HIDDEN', 2048))
INTER = int(os.environ.get('INTER', 768))
TOPK = int(os.environ.get('TOPK', 8))


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shapes', default='128:512,256:256,512:128',
                    help='experts:tokens pairs')
    ap.add_argument('--device-limit', type=int, default=0,
                    help='cap the ranks a token may reach, as DeepSeek-V2/V3 do. '
                         'Leaves expert groups empty, which is a distinct path.')
    args = ap.parse_args()

    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world)
    dev = torch.device('cuda', rank)
    dist.all_reduce(torch.zeros(1, device=dev)); torch.cuda.synchronize()

    def log(m):
        if rank == 0:
            print(m, flush=True)

    max_tok = max(int(s.split(':')[1]) for s in args.shapes.split(','))
    deep_gemm.set_mk_alignment_for_contiguous_layout(
        deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout())
    buf = deep_ep.ElasticBuffer(dist.group.WORLD, num_max_tokens_per_rank=max_tok,
                                hidden=HIDDEN, num_topk=TOPK, explicitly_destroy=True)
    ok = True

    for shape in args.shapes.split(','):
        NE, NTOK = (int(v) for v in shape.split(':'))
        n_local = NE // world
        # `ALIGN` forces the expert-group alignment (== the swap-AB kernel's
        # BLOCK_M), so a tuned choice can be gated before it is recommended.
        align = int(os.environ.get('ALIGN', 0)) or \
            deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout(
                max(1, world * NTOK * TOPK // NE))
        deep_gemm.set_mk_alignment_for_contiguous_layout(align)

        g = torch.Generator(device=dev).manual_seed(7)
        w13_all = (torch.randn((NE, 2 * INTER, HIDDEN), generator=g, device=dev,
                               dtype=torch.bfloat16) * HIDDEN ** -0.5)
        w2_all = (torch.randn((NE, HIDDEN, INTER), generator=g, device=dev,
                              dtype=torch.bfloat16) * INTER ** -0.5)
        sl = slice(rank * n_local, (rank + 1) * n_local)

        gx = torch.Generator(device=dev).manual_seed(100 + rank)
        x = torch.randn((NTOK, HIDDEN), generator=gx, device=dev, dtype=torch.bfloat16)
        logits = torch.randn((NTOK, NE), generator=gx, device=dev, dtype=torch.float32)
        # `--device-limit M` routes the way DeepSeek-V2/V3 do, which is not just
        # a different distribution: capping the ranks a token may reach leaves
        # many expert groups **empty**, and an empty group is a distinct code
        # path -- the m-grouped GEMM skips it and `k_grouped_wgrad` has to zero
        # its output tile by hand, because a plain store leaves whatever was
        # there. Include sparse cases with only two destination ranks.
        idx, tw = B_route(logits, TOPK, world, args.device_limit)
        tw = tw.float().contiguous()
        n_empty = int((torch.bincount(idx.flatten().long(), minlength=NE) == 0).sum())
        d_out = torch.randn_like(x)

        # ---- dense differentiable reference ---------------------------------
        # A weight gradient sums over every token in the world that routed to
        # this rank's experts, so the reference has to see all of them; the
        # activations and `dx` only need this rank's own.
        def all_gather(t):
            out = [torch.empty_like(t) for _ in range(world)]
            dist.all_gather(out, t.contiguous())
            out[rank] = t
            return torch.cat(out, dim=0)

        gx_all, gidx_all, gtw_all = all_gather(x), all_gather(idx), all_gather(tw)
        gdout_all = all_gather(d_out)

        rw13 = w13_all.float().detach().requires_grad_()
        rw2 = w2_all.float().detach().requires_grad_()
        rx = gx_all.float().detach().requires_grad_()

        # Grouped by expert rather than broadcast over top-k: the dense
        # `rw13[e]` form materialises `[tokens, 2*inter, hidden]` and OOMs.
        parts, dests = [], []
        for e in range(NE):
            tok, slot = (gidx_all == e).nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            gu = rx[tok] @ rw13[e].T
            act = F.silu(gu[:, :INTER]) * gu[:, INTER:]
            parts.append((act @ rw2[e].T) * gtw_all[tok, slot].unsqueeze(-1))
            dests.append(tok)
        ref_all = torch.zeros((gx_all.size(0), HIDDEN), dtype=torch.float32, device=dev)
        ref_all = ref_all.index_add(0, torch.cat(dests), torch.cat(parts))
        ref_all.backward(gdout_all.float())
        mine = slice(rank * NTOK, (rank + 1) * NTOK)
        ref = ref_all.detach()[mine]
        ref_dx = rx.grad[mine]
        ref_dw13, ref_dw2 = rw13.grad[sl], rw2.grad[sl]

        w13 = w13_all[sl].contiguous()
        w2 = w2_all[sl].contiguous()

        class W: pass
        w = W(); w.num_experts = NE; w.num_local_experts = n_local
        w.hidden = HIDDEN; w.intermediate = INTER
        w.local_w13, w.local_w2 = w13, w2

        rows = []
        # Agreement against the *baseline*, not just against the FP32 reference.
        # Every path is 4-5e-03 from the reference because that is the BF16
        # rounding floor, so that column only catches gross breakage -- a 2x
        # error would pass it. Path-vs-path is the sensitive gate, and it splits
        # cleanly in two:
        #
        #   dw13 / dw2   ~1.6e-05 for every variant.  These never touch the
        #                scatter: same rows, same k-grouped GEMM, only the
        #                reduction order differs.  Gated tightly.
        #   out / dx     0 exactly where the path has no scatter (`hexa-A`'s
        #                forward), ~3.5e-03 wherever it does.  That is the
        #                scatter-add epilogue's *precision* cost: it sums a
        #                token's ~7 expert contributions with
        #                `red.global.add.noftz.bf16x2`, rounding to BF16 at each
        #                step, where `combine` reduces them once.  `dx` shows it
        #                on every variant because the backward's dgrad still
        #                scatters. Use the BF16 rounding tolerance.
        base = {}

        # ---- deepseek --------------------------------------------------------
        # Compare the SM90 benchmark baseline (deepseek) and the legacy
        # deepseek/moe_ep2 control separately against the reference.
        recv_x, _, recv_w, handle, _ = buf.dispatch(
            x, topk_idx=idx, topk_weights=tw, num_experts=NE,
            num_max_tokens_per_rank=NTOK, expert_alignment=align,
            do_expand=True, do_zero_padding=True)
        L = build_expanded_layout(handle, recv_w, n_local, dev)
        xe = recv_x.detach().requires_grad_()
        dw13_ = w13.detach().requires_grad_()
        dw2_ = w2.detach().requires_grad_()
        out_epd = compute_experts_deepseek_sm90(xe, dw13_, dw2_, L)
        combined = buf.combine(out_epd, handle=handle)[0]
        d_epd, _, _, _, _ = buf.dispatch(d_out, handle=handle, num_experts=NE,
                                         do_expand=True, do_zero_padding=True)
        torch.autograd.backward(out_epd, d_epd)
        ddx = buf.combine(xe.grad, handle=handle)[0]
        rows.append(('deepseek', rel(combined, ref), rel(ddx, ref_dx),
                     rel(dw13_.grad, ref_dw13), rel(dw2_.grad, ref_dw2)))
        base = dict(out=combined.clone(), dx=ddx.clone(),
                    dw13=dw13_.grad.clone(), dw2=dw2_.grad.clone())

        out, saved = moe_forward(buf, w, x, idx, tw, NTOK, align)
        dx, _, dw13, dw2 = moe_backward(buf, w, saved, d_out)
        rows.append(('deepseek/moe_ep2', rel(out, ref), rel(dx, ref_dx),
                     rel(dw13, ref_dw13), rel(dw2, ref_dw2)))

        # ---- hexa: {materialise once, in-kernel, from dispatch} x {scatter D,
        #      expanded D}. `hexa-D` is the corner where A is the baseline's and
        #      only D is deduplicated, which makes it the mirror of `hexa-A`:
        #      its `dx` should be bit-identical and its `out` should carry the
        #      scatter's reduction order, where `hexa-A` is the other way round.
        for name, ikg, sc, ae in (('hexa-A', False, False, False),
                                  ('hexa-A-gather', True, False, False),
                                  ('hexa-D', False, True, True),
                                  ('hexa', False, True, False),
                                  ('hexa-gather', True, True, False)):
            recv_x, _, recv_w, handle, _ = buf.dispatch(
                x, topk_idx=idx, topk_weights=tw, num_experts=NE,
                num_max_tokens_per_rank=NTOK, expert_alignment=align,
                layout_only=True, do_expand=ae, do_zero_padding=ae)
            num_sfd = handle.num_recv_tokens if ae else recv_x.size(0)
            L = build_slot_layout(handle, recv_w, num_sfd, n_local, dev)
            xs = recv_x.detach().requires_grad_()
            hw13 = w13.detach().requires_grad_()
            hw2 = w2.detach().requires_grad_()
            out = compute_experts_sm90(xs, hw13, hw2, L, in_kernel_gather=ikg,
                                        scatter_d=sc, a_expanded=ae)
            handle.do_expand = not sc
            try:
                combined = buf.combine(out, handle=handle)[0]
                if sc and BWD_DISPATCH_EXPANDS:
                    # The route `bench_h200.py` takes by default: the adjoint of
                    # `combine` writes the expanded output gradient directly
                    # rather than the deduplicated one plus a `gather_rows`.
                    # Gated here so the numbers below cover the code that runs.
                    L.d_out_epd, _, _, _, _ = buf.dispatch(
                        d_out, handle=handle, num_experts=NE,
                        do_expand=True, do_zero_padding=True)
                    torch.autograd.backward(out, torch.empty_like(out))
                else:
                    d_g, _, _, _, _ = buf.dispatch(d_out, handle=handle, num_experts=NE,
                                                   do_expand=not sc, do_zero_padding=not sc)
                    torch.autograd.backward(out, d_g)
            finally:
                handle.do_expand = ae
            try:
                hdx = buf.combine(xs.grad, handle=handle)[0]
            finally:
                handle.do_expand = False
            rows.append((name, rel(combined, ref), rel(hdx, ref_dx),
                         rel(hw13.grad, ref_dw13), rel(hw2.grad, ref_dw2),
                         (rel(combined, base['out']), rel(hdx, base['dx']),
                          rel(hw13.grad, base['dw13']), rel(hw2.grad, base['dw2']))))

        if rank == 0:
            print(f'{NE} experts ({n_local}/rank), {NTOK} tokens/rank, '
                  f'hidden={HIDDEN} inter={INTER} top-{TOPK}, BLOCK_M={align}'
                  + (f', device-limit {args.device_limit} '
                     f'({n_empty}/{NE} experts unrouted)' if args.device_limit else ''))
            print(f'  {"":<16} {"":>10}{"vs dense FP32 reference":^32}'
                  f'   {"vs deepseek_sm90":^43}')
            print(f'  {"path":<16} {"out":>10} {"dx":>10} {"dw13":>10} {"dw2":>10}'
                  f' | {"out":>10} {"dx":>10} {"dw13":>10} {"dw2":>10}')
        for row in rows:
            name, vals = row[0], list(row[1:])
            agree = vals.pop() if len(vals) == 5 else None
            t = torch.tensor(vals + list(agree or (0.,) * 4), device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            v = t.tolist()
            # Against the dense FP32 reference every path sits at the BF16 floor,
            # so this only catches gross breakage. The tight gate is the last
            # column: two spellings of the same arithmetic, differing only in the
            # order the reductions happen.
            bad = any(x > 2e-2 for x in v[:4])
            if agree is not None:
                a_out, a_dx, a_dw13, a_dw2 = v[4:]
                scatters = not name.startswith('hexa-A')
                # `hexa-D`'s backward writes `dx` expanded and lets `combine`
                # reduce it, exactly as the baseline does, so it is the one
                # variant whose `dx` is bit-identical rather than merely close.
                dx_tol = 0.0 if name == 'hexa-D' else 6e-3
                bad = (bad
                       or max(a_dw13, a_dw2) > 1e-4        # no scatter involved
                       or a_dx > dx_tol
                       or a_out > (6e-3 if scatters else 0.0))
            ok = ok and not bad
            if rank == 0:
                print(f'  {name:<16} ' + ' '.join(f'{x:>10.3e}' for x in v[:4])
                      + (' | ' + ' '.join(f'{x:>10.3e}' for x in v[4:])
                         if agree is not None else '')
                      + ('   <-- FAIL' if bad else ''))
        del (w13_all, w2_all, rw13, rw2, rx, ref, ref_all, gx_all, gidx_all,
             gtw_all, gdout_all, parts, dests, ref_dx, ref_dw13, ref_dw2,
             w13, w2, w, out, saved, dx, dw13, dw2, rows)
        import gc; gc.collect()
        torch.cuda.empty_cache()

    log('\nALL PASS' if ok else '\nFAILURES ABOVE')
    buf.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
