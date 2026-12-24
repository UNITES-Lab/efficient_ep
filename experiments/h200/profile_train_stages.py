#!/usr/bin/env python3
"""Per-stage attribution of one training step, both paths. EP8, H200.

`profile_stages.py` does this for the forward. The training step is where the
Hexa dataflow is supposed to pay off -- the forward's activations have to
survive until the backward, so not materialising them is worth something there
that it is not worth in an inference forward -- and it is also the step with
the most stages, so a single end-to-end ratio says very little about why.

Every stage below is the same call the corresponding `compute_experts_*` makes,
in the same order, so the columns are directly comparable and their sums should
land within a few percent of `bench_h200.py --tasks train`.

    NE=128 NTOK=2048 torchrun --nproc_per_node=2 profile_train_stages.py
"""
import os, time

import torch
import torch.distributed as dist

import deep_ep
import deep_gemm
from deep_gemm import swiglu_scale, swiglu_backward_scale, gather_rows

HIDDEN, INTER, TOPK = (int(os.environ.get(k, v)) for k, v in
                       (('HIDDEN', 2048), ('INTER', 768), ('TOPK', 8)))
NE = int(os.environ.get('NE', 128))
NTOK = int(os.environ.get('NTOK', 2048))


def timed(fn, it=30, wu=10):
    for _ in range(wu):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it * 1e3


def main():
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world)
    dev = torch.device('cuda', rank)
    dist.all_reduce(torch.zeros(1, device=dev)); torch.cuda.synchronize()
    n_local = NE // world

    align = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout(
        max(1, world * NTOK * TOPK // NE))
    # MAXALIGN optionally caps the library alignment for this profile.
    align = min(align, int(os.environ.get('MAXALIGN', 0) or align))
    # An explicit ALIGN overrides both the heuristic and the cap.
    align = int(os.environ.get('ALIGN', 0)) or align
    deep_gemm.set_mk_alignment_for_contiguous_layout(align)

    g = torch.Generator(device=dev).manual_seed(1234 + rank)
    w13 = torch.randn((n_local, 2 * INTER, HIDDEN), generator=g, device=dev,
                      dtype=torch.bfloat16) * HIDDEN ** -0.5
    w2 = torch.randn((n_local, HIDDEN, INTER), generator=g, device=dev,
                     dtype=torch.bfloat16) * INTER ** -0.5
    x = torch.randn((NTOK, HIDDEN), generator=g, device=dev, dtype=torch.bfloat16)
    d_out = torch.randn_like(x)
    lg = torch.randn((NTOK, NE), generator=g, device=dev, dtype=torch.float32)
    tw, idx = torch.topk(torch.softmax(lg, -1), TOPK, -1)
    idx = idx.to(deep_ep.topk_idx_t); tw = tw.contiguous()

    buf = deep_ep.ElasticBuffer(dist.group.WORLD, num_max_tokens_per_rank=NTOK,
                                hidden=HIDDEN, num_topk=TOPK, explicitly_destroy=True)
    fp32 = lambda s: torch.zeros(s, dtype=torch.float32, device=dev)
    dw13, dw2 = fp32((n_local, 2 * INTER, HIDDEN)), fp32((n_local, HIDDEN, INTER))

    rows = []

    def rep(name, ms, col):
        t = torch.tensor([ms], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)   # EP runs at the slowest rank
        rows.append((name, col, t[0].item()))
        return t[0].item()

    # ---------------- deepseek: everything expanded ----------------
    ds = lambda: buf.dispatch(x, topk_idx=idx, topk_weights=tw, num_experts=NE,
                              num_max_tokens_per_rank=NTOK, expert_alignment=align,
                              do_expand=True, do_zero_padding=True)
    rep('dispatch', timed(ds), 0)
    recv_x, _, recv_w, h, _ = ds()
    psum, rows_e = h.psum_num_recv_tokens_per_expert, recv_x.size(0)
    em = max(1, rows_e // n_local)
    ks_cpu = list(h.num_recv_tokens_per_expert_list)
    ks_gpu = torch.tensor(ks_cpu, dtype=torch.int32, device=dev)

    gu = torch.empty((rows_e, 2 * INTER), dtype=torch.bfloat16, device=dev)
    rep('GEMM1', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        recv_x, w13, gu, psum, use_psum_layout=True, expected_m_for_psum_layout=em)), 0)
    act = swiglu_scale(gu, recv_w)
    rep('swiglu_scale', timed(lambda: swiglu_scale(gu, recv_w, act)), 0)
    eo = torch.empty((rows_e, HIDDEN), dtype=torch.bfloat16, device=dev)
    rep('GEMM2', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        act, w2, eo, psum, use_psum_layout=True, expected_m_for_psum_layout=em)), 0)
    rep('combine', timed(lambda: buf.combine(eo, handle=h)), 0)

    dsb = lambda: buf.dispatch(d_out, handle=h, num_experts=NE,
                               do_expand=True, do_zero_padding=True)
    rep('bwd: dispatch(d_out)', timed(dsb), 0)
    d_epd = dsb()[0]
    d_act = torch.empty((rows_e, INTER), dtype=torch.bfloat16, device=dev)
    rep('bwd: dgrad down', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
        d_epd, w2, d_act, psum, use_psum_layout=True, expected_m_for_psum_layout=em)), 0)
    rep('bwd: wgrad down', timed(lambda: deep_gemm.k_grouped_bf16_gemm_tn_contiguous(
        d_epd, act, dw2, ks_cpu, ks_gpu, dw2)), 0)
    rep('bwd: swiglu', timed(lambda: swiglu_backward_scale(gu, d_act, recv_w)), 0)
    d_gu = swiglu_backward_scale(gu, d_act, recv_w)[0]
    rep('bwd: wgrad up', timed(lambda: deep_gemm.k_grouped_bf16_gemm_tn_contiguous(
        d_gu, recv_x, dw13, ks_cpu, ks_gpu, dw13)), 0)
    d_x = torch.empty_like(recv_x)
    rep('bwd: dgrad up', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
        d_gu, w13, d_x, psum, use_psum_layout=True, expected_m_for_psum_layout=em)), 0)
    rep('bwd: combine(dx)', timed(lambda: buf.combine(d_x, handle=h)), 0)
    gu = act = eo = d_epd = d_act = d_gu = d_x = None
    torch.cuda.empty_cache()

    # ---------------- hexa: deduplicated, expand transiently ----------------
    hs = lambda: buf.dispatch(x, topk_idx=idx, topk_weights=tw, num_experts=NE,
                              num_max_tokens_per_rank=NTOK, expert_alignment=align,
                              layout_only=True)
    rep('dispatch', timed(hs), 1)
    recv_x2, _, recv_w2, h2, _ = hs()
    total, gather = h2.num_expanded_tokens, h2.recv_gather_idx
    psum2, n_sfd = h2.psum_num_recv_tokens_per_expert, recv_x2.size(0)
    em2 = max(1, total // n_local)
    ks_cpu2 = list(h2.num_recv_tokens_per_expert_list)
    ks_gpu2 = torch.tensor(ks_cpu2, dtype=torch.int32, device=dev)

    x_epd = gather_rows(recv_x2, gather)
    rep('gather_rows(x)', timed(lambda: gather_rows(recv_x2, gather, x_epd)), 1)
    gu2 = torch.empty((total, 2 * INTER), dtype=torch.bfloat16, device=dev)
    rep('GEMM1', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        x_epd, w13, gu2, psum2, use_psum_layout=True, expected_m_for_psum_layout=em2)), 1)
    act2 = swiglu_scale(gu2, recv_w2)
    rep('swiglu_scale', timed(lambda: swiglu_scale(gu2, recv_w2, act2)), 1)
    out = torch.zeros((n_sfd, HIDDEN), dtype=torch.bfloat16, device=dev)
    rep('GEMM2 scatter-add', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        act2, w2, out, psum2, use_psum_layout=True, expected_m_for_psum_layout=em2,
        d_scatter_idx=gather)), 1)
    rep('  zeroing its dest', timed(lambda: out.zero_()), 1)
    rep('combine', timed(lambda: buf.combine(out, handle=h2)), 1)

    hsb = lambda: buf.dispatch(d_out, handle=h2, num_experts=NE, do_expand=False)
    rep('bwd: dispatch(d_out)', timed(hsb), 1)
    d_sfd = hsb()[0].contiguous()
    d_epd2 = gather_rows(d_sfd, gather)
    rep('bwd: gather_rows(d_out)', timed(lambda: gather_rows(d_sfd, gather, d_epd2)), 1)
    d_act2 = torch.empty((total, INTER), dtype=torch.bfloat16, device=dev)
    rep('bwd: dgrad down', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
        d_epd2, w2, d_act2, psum2, use_psum_layout=True, expected_m_for_psum_layout=em2)), 1)
    rep('bwd: wgrad down', timed(lambda: deep_gemm.k_grouped_bf16_gemm_tn_contiguous(
        d_epd2, act2, dw2, ks_cpu2, ks_gpu2, dw2)), 1)
    rep('bwd: swiglu', timed(lambda: swiglu_backward_scale(gu2, d_act2, recv_w2)), 1)
    d_gu2 = swiglu_backward_scale(gu2, d_act2, recv_w2)[0]
    rep('bwd: gather_rows(x)', timed(lambda: gather_rows(recv_x2, gather, x_epd)), 1)
    rep('bwd: wgrad up', timed(lambda: deep_gemm.k_grouped_bf16_gemm_tn_contiguous(
        d_gu2, x_epd, dw13, ks_cpu2, ks_gpu2, dw13)), 1)
    d_x2 = torch.zeros_like(recv_x2)
    rep('bwd: dgrad up scatter', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
        d_gu2, w13, d_x2, psum2, use_psum_layout=True, expected_m_for_psum_layout=em2,
        d_scatter_idx=gather)), 1)
    rep('  zeroing its dest', timed(lambda: d_x2.zero_()), 1)
    rep('bwd: combine(dx)', timed(lambda: buf.combine(d_x2, handle=h2)), 1)

    gu2 = act2 = out = d_sfd = d_epd2 = d_act2 = d_gu2 = d_x2 = x_epd = None
    torch.cuda.empty_cache()

    # ---------------- hexa-D: A expanded by the dispatch, only D deduplicated --
    # The variant the EP2 grid did not contain and the one the benchmark reports
    # as fastest, so the ledger has to cover it. Every difference from `hexa`
    # above is a consequence of one choice -- A arrives expanded -- and they run
    # in both directions: no `gather_rows` in the forward and none for `x` in the
    # backward, but the output gradient now arrives deduplicated and has to be
    # expanded, and `dx` is expanded so its combine is the baseline's again.
    hd = lambda: buf.dispatch(x, topk_idx=idx, topk_weights=tw, num_experts=NE,
                              num_max_tokens_per_rank=NTOK, expert_alignment=align,
                              layout_only=True, do_expand=True, do_zero_padding=True)
    rep('dispatch(expand + layout)', timed(hd), 2)
    recv_x3, _, recv_w3, h3, _ = hd()
    total3, gather3 = h3.num_expanded_tokens, h3.recv_gather_idx
    psum3, n_sfd3 = h3.psum_num_recv_tokens_per_expert, h3.num_recv_tokens
    em3 = max(1, total3 // n_local)
    ks_cpu3 = list(h3.num_recv_tokens_per_expert_list)
    ks_gpu3 = torch.tensor(ks_cpu3, dtype=torch.int32, device=dev)

    gu3 = torch.empty((total3, 2 * INTER), dtype=torch.bfloat16, device=dev)
    out3 = torch.empty((n_sfd3, HIDDEN), dtype=torch.bfloat16, device=dev)
    rep('GEMM1', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        recv_x3, w13, gu3, psum3, use_psum_layout=True, expected_m_for_psum_layout=em3)), 2)
    rep('GEMM1 + zero_fill(D)', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        recv_x3, w13, gu3, psum3, use_psum_layout=True, expected_m_for_psum_layout=em3,
        zero_fill=out3)), 2)
    act3 = swiglu_scale(gu3, recv_w3)
    rep('swiglu_scale', timed(lambda: swiglu_scale(gu3, recv_w3, act3)), 2)
    rep('GEMM2 scatter-add', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        act3, w2, out3, psum3, use_psum_layout=True, expected_m_for_psum_layout=em3,
        d_scatter_idx=gather3)), 2)
    rep('  (zeroing, if not fused)', timed(lambda: out3.zero_()), 2)
    h3.do_expand = False
    rep('combine', timed(lambda: buf.combine(out3, handle=h3)), 2)

    hdb = lambda: buf.dispatch(d_out, handle=h3, num_experts=NE, do_expand=False)
    rep('bwd: dispatch(d_out)', timed(hdb), 2)
    d_sfd3 = hdb()[0].contiguous()
    d_epd3 = gather_rows(d_sfd3, gather3)
    rep('bwd: gather_rows(d_out)', timed(lambda: gather_rows(d_sfd3, gather3, d_epd3)), 2)
    d_act3 = torch.empty((total3, INTER), dtype=torch.bfloat16, device=dev)
    rep('bwd: dgrad down', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
        d_epd3, w2, d_act3, psum3, use_psum_layout=True, expected_m_for_psum_layout=em3)), 2)
    rep('bwd: wgrad down', timed(lambda: deep_gemm.k_grouped_bf16_gemm_tn_contiguous(
        d_epd3, act3, dw2, ks_cpu3, ks_gpu3, dw2)), 2)
    rep('bwd: swiglu', timed(lambda: swiglu_backward_scale(gu3, d_act3, recv_w3)), 2)
    d_gu3 = swiglu_backward_scale(gu3, d_act3, recv_w3)[0]
    rep('bwd: wgrad up', timed(lambda: deep_gemm.k_grouped_bf16_gemm_tn_contiguous(
        d_gu3, recv_x3, dw13, ks_cpu3, ks_gpu3, dw13)), 2)
    d_x3 = torch.empty_like(recv_x3)
    rep('bwd: dgrad up (plain store)', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
        d_gu3, w13, d_x3, psum3, use_psum_layout=True, expected_m_for_psum_layout=em3)), 2)
    h3.do_expand = True
    rep('bwd: combine(dx)', timed(lambda: buf.combine(d_x3, handle=h3)), 2)
    h3.do_expand = False

    if rank == 0:
        print(f'NE={NE} ({n_local}/rank), {NTOK} tokens/rank, hidden={HIDDEN} '
              f'inter={INTER} top-{TOPK}, BLOCK_M/alignment={align}')
        print(f'{rows_e} expanded rows, {n_sfd} deduplicated rows, '
              f'{total} slots\n')
        for col, title in ((0, 'deepseek (everything expanded)'),
                           (1, 'hexa (deduplicated, expand transiently)'),
                           (2, 'hexa-D (A from the dispatch, only D deduplicated)')):
            # Indented rows are alternatives, not stages, and do not enter the
            # total. `hexa-D` reports GEMM1 twice -- with and without the
            # accumuland's zero-fill riding along -- and takes the fused one,
            # which is what it runs.
            tot = sum(ms for n, c, ms in rows
                      if c == col and not n.startswith('  ')
                      and not (col == 2 and n == 'GEMM1'))
            print(f'  {title}')
            for name, c, ms in rows:
                if c == col:
                    print(f'    {name:<26} {ms:7.3f}')
            print(f'    {"TOTAL":<26} {tot:7.3f}\n')

    buf.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
