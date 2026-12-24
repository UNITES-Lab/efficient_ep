#!/usr/bin/env python3
"""Hexa-MoE on sm_90a vs DeepEP + DeepGEMM (non-MegaMoE), EP8 on 8x H200.

This single-layer benchmark uses synthetic routing for prefill, decode and
training. All variants use DeepEP for communication.

    deepseek       dispatch(expand, zero-padded) -> GEMM -> GEMM -> combine.
                   Training uses deepseek_sm90.py. The legacy moe_ep2 control
                   has a separate label and timing.
    hexa-A         A deduplicated and expanded once by `gather_rows`; D expanded.
    hexa-A-gather  the same with A read through the in-kernel `cp.async` gather.
    hexa-D         A expanded by the dispatch, only D reduced onto the dedup rows.
    hexa           A deduplicated *and* D reduced onto the dedup rows.
    hexa-gather    both, with the in-kernel gather. Memory-optimal.

Training also reports results with matched dtypes and accumulation semantics.
SM90 uses a default alignment of 128. The fused forward epilogue imposes
no additional cap. Pass --tune-alignment to try the optional heuristic.
"""
import argparse, os, time
from types import SimpleNamespace

import torch
import torch.distributed as dist

import deep_ep
import deep_gemm
from deep_gemm import swiglu_scale, gather_rows, interleave_gate_up

from deepseek_sm90 import build_expanded_layout, compute_experts_deepseek_sm90
from hexa_dg_sm90 import build_slot_layout, compute_experts_sm90, HAS_ZERO_FILL

from moe_ep2 import moe_forward, moe_backward

# `HEXA_BWD_DISPATCH_EXPANDS=0` restores the deduplicated backward dispatch plus
# a `gather_rows`, which is how the change is priced.
BWD_DISPATCH_EXPANDS = os.environ.get('HEXA_BWD_DISPATCH_EXPANDS', '1') != '0'

HIDDEN = int(os.environ.get('HIDDEN', 2048))
INTER = int(os.environ.get('INTER', 768))
TOPK = int(os.environ.get('TOPK', 8))


def make_weights(num_experts, world, rank, device, fuse_swiglu=False):
    assert num_experts % world == 0
    n_local = num_experts // world
    g = torch.Generator(device=device).manual_seed(1234 + rank)
    w13 = (torch.randn((n_local, 2 * INTER, HIDDEN), generator=g, device=device,
                       dtype=torch.bfloat16) * HIDDEN ** -0.5)
    w2 = (torch.randn((n_local, HIDDEN, INTER), generator=g, device=device,
                      dtype=torch.bfloat16) * INTER ** -0.5)
    # The fused epilogue wants the gate/up halves interleaved. SM90 pairs
    # accumulator columns `j` and `j + BLOCK_N / 2` inside one thread, so the
    # chunk is `get_swiglu_interleave_granularity()` (128) rather than SM100's
    # fixed 64 -- the two architectures want different weight layouts, which is
    # why `interleave_gate_up` takes the granularity from the library. A
    # one-time transform at weight-load time, and the same weight for every path
    # that fuses, so no path pays for it here.
    w13_il = interleave_gate_up(w13) if fuse_swiglu else None
    return SimpleNamespace(num_experts=num_experts, num_local_experts=n_local,
                           hidden=HIDDEN, intermediate=INTER,
                           local_w13=w13, local_w13_il=w13_il, local_w2=w2,
                           fuse_swiglu=fuse_swiglu)


# SM90 defaults to 128. The selected alignment determines BLOCK_M.
# Both --force-alignment and --tune-alignment override the default.
FUSABLE_ALIGNMENTS = (32, 64, 128, 256)


# Use whole 64-row WGMMA waves for the optional forward alignment sweep.
# These candidates have not been calibrated on Hopper.
TUNED_FORWARD_ALIGNMENTS = (128, 256)
TUNED_ALIGNMENT_MIN_ROWS = 128

# **The shrink SM90's library does not do, and it is a shared lever.**
# `get_theoretical_mk_alignment_for_contiguous_layout(expected_m)` narrows the
# group alignment on arch 10 so a tile is not wider than the group it covers;
# on SM90 it returns a constant 128 regardless. At decode that constant is very
# expensive, because the alignment *is* BLOCK_M and the padded rows are real
# GEMM work: 32 tokens/rank at 512 experts is 4 rows per expert padded to 128,
# so the two expert GEMMs do **32x** the rows they need to. Measured on the
# baseline alone, decode at 32 tokens/rank: 1.05x at 128 experts, 1.15x at 256,
# 1.13x at 512 -- larger than any Hexa/baseline difference in the file, and it
# applies to both paths.
#
# The rule is B200's, on the widths SM90's WGMMA reaches: halve while the
# narrower tile still covers the group.
#
# **Training cannot use it.** `sm90_bf16_k_grouped_gemm` asserts every group's
# k is a multiple of 128 (`ks_cpu` is the padded rows per expert), so the two
# k-grouped weight gradients require an alignment that is a multiple of 128.
# Inference does not use that kernel.
SHRINK_ALIGNMENTS = (32, 64, 128)


def shrink_alignment(rows_per_expert, floor=32):
    a = 128
    while a > floor and a // 2 >= rows_per_expert:
        a //= 2
    return a


def pick_alignment(rows_per_expert, max_alignment=0, snap=False, force=0,
                   task='prefill', tune=True, shrink=True):
    """The expert-group alignment, which on SM90 too *is* the grouped kernel's BLOCK_M.

    The library says 128 for every shape on Hopper. That is right at prefill and
    training, where a group is 256-2048 rows, and badly wrong at decode, where it
    is 4-16 -- so the default narrows it for the tasks that can (see
    `shrink_alignment`; training cannot, because the k-grouped weight gradient
    needs groups that are multiples of 128). `--no-shrink-alignment` restores the
    library's answer, which is how the shrink is priced.

    `tune` additionally turns on the B200 *widening* rule (round the group up
    least, widest wins ties) over `TUNED_FORWARD_ALIGNMENTS`; it is opt-in
    because that list was measured on a different tile machine.
    """
    if force:
        return force
    a = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout(rows_per_expert)
    if shrink and task != 'train':
        a = min(a, shrink_alignment(rows_per_expert))
    if (tune and rows_per_expert >= TUNED_ALIGNMENT_MIN_ROWS and not max_alignment):
        # Round the group up least; the widest wins ties.
        a = min(TUNED_FORWARD_ALIGNMENTS,
                key=lambda bm: (-(-rows_per_expert // bm) * bm, -bm))
    if max_alignment:
        a = min(a, max_alignment)
    if snap:
        a = max(v for v in FUSABLE_ALIGNMENTS if v <= a) if a >= 32 else 32
    return a


def route(logits, num_topk, world=1, device_limit=0):
    """Top-k routing, optionally *device-limited* the way DeepSeek-V2/V3 route.

    Unconstrained top-8 at EP8 sends a token to `8 * (1 - (7/8)^8) = 5.25` ranks
    on average, so the deduplication ratio -- the number this whole design's
    benefit scales with -- is `8 / 5.25 = 1.52`. That is the worst case, and it
    is not what the model this benchmark is named after actually does: V2 and V3
    cap the number of devices a token may be sent to (device-limited routing,
    M = 3 and node-limited M = 4), first picking the M devices with the highest
    affinity and then taking the top-k within them.

    That cap is the master variable of the comparison. It raises the
    deduplication ratio to `top-k / M` -- 2.0 at M = 4 -- and it cuts the wire
    traffic by the same factor for *both* paths, so it moves the numerator up
    and the denominator down at once. It is a property of the workload, not of
    either implementation, and both paths get the identical routing.

    Device affinity is the max expert probability on that device, which is the
    cheap version of V3's per-device sum of top affinities; the choice barely
    matters here because the logits are synthetic and exchangeable.
    """
    p = torch.softmax(logits.float(), dim=-1)
    if device_limit and device_limit < world:
        num_experts = p.size(1)
        assert num_experts % world == 0
        per_dev = num_experts // world
        assert device_limit * per_dev >= num_topk, \
            'not enough experts on the kept devices to fill top-k'
        by_dev = p.view(-1, world, per_dev)
        keep = by_dev.amax(-1).topk(device_limit, dim=-1).indices
        mask = torch.zeros(p.size(0), world, dtype=torch.bool, device=p.device)
        mask.scatter_(1, keep, True)
        p = (by_dev * mask.unsqueeze(-1)).reshape(-1, num_experts)
    tw, idx = torch.topk(p, num_topk, dim=-1)
    return idx.to(deep_ep.topk_idx_t).contiguous(), tw.contiguous()


def peak_mib(fn):
    fn(); torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn(); torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2 ** 20


def timed(fn, iters, warmup=8):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


# --- forward ----------------------------------------------------------------

def fwd_deepseek(buf, w, x, idx, tw, cap, align):
    recv_x, _, recv_w, handle, _ = buf.dispatch(
        x, topk_idx=idx, topk_weights=tw, num_experts=w.num_experts,
        num_max_tokens_per_rank=cap, expert_alignment=align,
        do_expand=True, do_zero_padding=True)
    psum = handle.psum_num_recv_tokens_per_expert
    rows = recv_x.size(0)
    em = max(1, rows // w.num_local_experts)
    if w.fuse_swiglu:
        # `silu(gate) * up * router_weight` in GEMM1's epilogue, out of the FP32
        # accumulators: the `[rows, 2 * INTER]` intermediate is never written,
        # so this removes a whole HBM round trip *and* the separate launch.
        act = torch.empty((rows, INTER), dtype=torch.bfloat16, device=x.device)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            recv_x, w.local_w13_il, act, psum, use_psum_layout=True,
            expected_m_for_psum_layout=em, fuse_swiglu=True, swiglu_row_scale=recv_w)
    else:
        gu = torch.empty((rows, 2 * INTER), dtype=torch.bfloat16, device=x.device)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            recv_x, w.local_w13, gu, psum, use_psum_layout=True, expected_m_for_psum_layout=em)
        act = swiglu_scale(gu, recv_w)
        del gu
    eo = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=x.device)
    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        act, w.local_w2, eo, psum, use_psum_layout=True, expected_m_for_psum_layout=em)
    return buf.combine(eo, handle=handle)[0]


def _hexa_fwd(buf, w, x, idx, tw, cap, align, in_kernel_gather, scatter=True,
              a_from_dispatch=False, early_zero=None):
    """One forward, over the (A source) x (D layout) grid.

    `a_from_dispatch` is the corner the EP2 session never had: A arrives
    *already expanded*, written by the dispatch epilogue out of the staging
    buffer it holds anyway, while D is still reduced onto the deduplicated
    rows. It needs `do_expand` and `layout_only` together, which DeepEP used to
    assert against -- see the note in `csrc/elastic/buffer.hpp`. The point is
    that A-side deduplication and D-side deduplication were treated as one
    choice and they are not: the A side costs a `gather_rows` pass and buys
    activation memory, the D side costs a scatter-add and buys a smaller
    combine, and at EP8 those two ledgers have opposite signs.
    """
    recv_x, _, recv_w, handle, _ = buf.dispatch(
        x, topk_idx=idx, topk_weights=tw, num_experts=w.num_experts,
        num_max_tokens_per_rank=cap, expert_alignment=align,
        layout_only=True, do_expand=a_from_dispatch,
        do_zero_padding=a_from_dispatch)
    total = handle.num_expanded_tokens
    gather = handle.recv_gather_idx
    num_sfd = total if a_from_dispatch else recv_x.size(0)
    if a_from_dispatch:
        num_sfd = handle.num_recv_tokens
    psum = handle.psum_num_recv_tokens_per_expert
    em = max(1, total // w.num_local_experts)

    # When supported, GEMM1 zeros the scatter destination. This saves a
    # launch but may increase peak memory if GEMM1 also expands A.
    # HEXA_EARLY_ZERO overrides the default for supported builds.
    if early_zero is None:
        early_zero = a_from_dispatch or in_kernel_gather
    if os.environ.get('HEXA_EARLY_ZERO'):
        early_zero = os.environ['HEXA_EARLY_ZERO'] == '1'
    # No `zero_fill` operand in the SM90 tree yet, so this degrades to the
    # `torch.zeros` below. Probed rather than hardcoded: the plumbing turns on
    # the day the kernel grows the argument.
    early_zero = early_zero and scatter and HAS_ZERO_FILL
    out = torch.empty((num_sfd, HIDDEN), dtype=torch.bfloat16,
                      device=x.device) if early_zero else None
    zf = {'zero_fill': out} if early_zero else {}

    if w.fuse_swiglu:
        act = torch.empty((total, INTER), dtype=torch.bfloat16, device=x.device)
        if a_from_dispatch:
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                recv_x, w.local_w13_il, act, psum, use_psum_layout=True,
                expected_m_for_psum_layout=em,
                fuse_swiglu=True, swiglu_row_scale=recv_w, **zf)
        elif in_kernel_gather:
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                recv_x, w.local_w13_il, act, psum, use_psum_layout=True,
                expected_m_for_psum_layout=em, a_gather_idx=gather,
                fuse_swiglu=True, swiglu_row_scale=recv_w, **zf)
        else:
            x_epd = gather_rows(recv_x, gather)
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                x_epd, w.local_w13_il, act, psum, use_psum_layout=True,
                expected_m_for_psum_layout=em,
                fuse_swiglu=True, swiglu_row_scale=recv_w, **zf)
            del x_epd
    else:
        gu = torch.empty((total, 2 * INTER), dtype=torch.bfloat16, device=x.device)
        if a_from_dispatch:
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                recv_x, w.local_w13, gu, psum, use_psum_layout=True,
                expected_m_for_psum_layout=em, **zf)
        elif in_kernel_gather:
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                recv_x, w.local_w13, gu, psum, use_psum_layout=True,
                expected_m_for_psum_layout=em, a_gather_idx=gather, **zf)
        else:
            x_epd = gather_rows(recv_x, gather)
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                x_epd, w.local_w13, gu, psum, use_psum_layout=True,
                expected_m_for_psum_layout=em, **zf)
            del x_epd
        act = swiglu_scale(gu, recv_w)
        del gu
    if scatter:
        # The scatter is the sum over a token's experts, so the expanded output
        # is never built -- but the destination must start at zero.
        if out is None:
            out = torch.zeros((num_sfd, HIDDEN), dtype=torch.bfloat16, device=x.device)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            act, w.local_w2, out, psum, use_psum_layout=True,
            expected_m_for_psum_layout=em, d_scatter_idx=gather)
        # A dispatch that expanded the data still carries `do_expand=True` on
        # the handle; the reduction onto deduplicated rows has already happened
        # in the epilogue, so the combine must be told the input is not expanded.
        handle.do_expand = False
        try:
            return buf.combine(out, handle=handle)[0]
        finally:
            handle.do_expand = a_from_dispatch

    # A-side deduplication only: write D expanded and let DeepEP's combine do the
    # reduction it was going to do anyway. `layout_only` assigns slots exactly as
    # `do_expand` would, so telling the handle its input is expanded is valid --
    # and the result is bit-identical to the baseline.
    out = torch.empty((total, HIDDEN), dtype=torch.bfloat16, device=x.device)
    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        act, w.local_w2, out, psum, use_psum_layout=True, expected_m_for_psum_layout=em)
    handle.do_expand = True
    try:
        return buf.combine(out, handle=handle)[0]
    finally:
        handle.do_expand = False


def fwd_hexa(buf, w, x, idx, tw, cap, align):
    return _hexa_fwd(buf, w, x, idx, tw, cap, align, in_kernel_gather=False)


def fwd_hexa_gather(buf, w, x, idx, tw, cap, align):
    return _hexa_fwd(buf, w, x, idx, tw, cap, align, in_kernel_gather=True)


def fwd_hexa_a(buf, w, x, idx, tw, cap, align):
    return _hexa_fwd(buf, w, x, idx, tw, cap, align, in_kernel_gather=False, scatter=False)


def fwd_hexa_a_gather(buf, w, x, idx, tw, cap, align):
    return _hexa_fwd(buf, w, x, idx, tw, cap, align, in_kernel_gather=True, scatter=False)


def fwd_hexa_d(buf, w, x, idx, tw, cap, align):
    return _hexa_fwd(buf, w, x, idx, tw, cap, align, in_kernel_gather=False,
                     scatter=True, a_from_dispatch=True)


# --- training ---------------------------------------------------------------

def train_deepseek(buf, w, x, idx, tw, cap, align, d_out, grads=None):
    """The baseline training step, structurally identical to `_hexa_train`.

    See deepseek_sm90.py for the differences between this expanded
    baseline and the separately timed legacy moe_ep2 control.
    """
    recv_x, _, recv_w, handle, _ = buf.dispatch(
        x, topk_idx=idx, topk_weights=tw, num_experts=w.num_experts,
        num_max_tokens_per_rank=cap, expert_alignment=align,
        do_expand=True, do_zero_padding=True)
    L = build_expanded_layout(handle, recv_w, w.num_local_experts, x.device)
    xs = recv_x.detach().requires_grad_()
    w13 = w.local_w13.detach().requires_grad_()
    w2 = w.local_w2.detach().requires_grad_()
    gw13, gw2 = (None, None) if grads is None else grads
    out_epd = compute_experts_deepseek_sm90(
        xs, w13, w2, L, grad_w13=gw13, grad_w2=gw2, accumulate=True)
    combined = buf.combine(out_epd, handle=handle)[0]
    d_epd, _, _, _, _ = buf.dispatch(d_out, handle=handle,
                                     num_experts=w.num_experts,
                                     do_expand=True, do_zero_padding=True)
    torch.autograd.backward(out_epd, d_epd)
    buf.combine(xs.grad, handle=handle)
    return combined


def train_deepseek_moe_ep2(buf, w, x, idx, tw, cap, align, d_out, grads=None):
    """The Hopper reference, kept as a reported row so the baseline fix is visible."""
    out, saved = moe_forward(buf, w, x, idx, tw, cap, align)
    gw13, gw2 = (None, None) if grads is None else grads
    moe_backward(buf, w, saved, d_out, grad_w13=gw13, grad_w2=gw2)
    return out


def _hexa_train(buf, w, x, idx, tw, cap, align, d_out, wgrad=None,
                in_kernel_gather=False, scatter=True, a_from_dispatch=False):
    """One training step, over the same (A source) x (D layout) grid as the forward.

    `combine` and its adjoint `dispatch` each run in whichever mode the tensor
    crossing them is in, and with the two sides chosen independently those are
    no longer the same mode: `a_from_dispatch` sends a *deduplicated* output
    forward and an *expanded* input gradient back.
    """
    recv_x, _, recv_w, handle, _ = buf.dispatch(
        x, topk_idx=idx, topk_weights=tw, num_experts=w.num_experts,
        num_max_tokens_per_rank=cap, expert_alignment=align, layout_only=True,
        do_expand=a_from_dispatch, do_zero_padding=a_from_dispatch)
    num_sfd = handle.num_recv_tokens if a_from_dispatch else recv_x.size(0)
    L = build_slot_layout(handle, recv_w, num_sfd, w.num_local_experts, x.device)
    xs = recv_x.detach().requires_grad_()
    w13 = w.local_w13.detach().requires_grad_()
    w2 = w.local_w2.detach().requires_grad_()
    out = compute_experts_sm90(
        xs, w13, w2, L,
        grad_w13=wgrad[0] if wgrad else None,
        grad_w2=wgrad[1] if wgrad else None,
        accumulate=wgrad[2] if wgrad else True,
        in_kernel_gather=in_kernel_gather, scatter_d=scatter,
        a_expanded=a_from_dispatch)
    # Backward of combine is a dispatch on the cached handle, and vice versa,
    # so each runs in the mode of the tensor it carries: the layer output is
    # expanded exactly when D was left expanded, and `xs.grad` is expanded
    # exactly when A came in expanded.
    out_expanded, dx_expanded = not scatter, a_from_dispatch
    handle.do_expand = out_expanded
    try:
        combined = buf.combine(out, handle=handle)[0]
        if scatter and BWD_DISPATCH_EXPANDS:
            # The adjoint of `combine` writes the *expanded* output gradient
            # directly instead of the deduplicated one the expert compute would
            # then have to gather. Bit-identical (`test_bwd_expand.py`) and
            # 0.036 -> 0.005 ms; see the note in `hexa_dg_sm90.py`'s `backward`.
            # The deduplicated gradient is then never needed by anything, so the
            # autograd seed is a placeholder the Function does not read.
            L.d_out_epd, _, _, _, _ = buf.dispatch(
                d_out, handle=handle, num_experts=w.num_experts,
                do_expand=True, do_zero_padding=True)
            torch.autograd.backward(out, torch.empty_like(out))
        else:
            d_grad, _, _, _, _ = buf.dispatch(d_out, handle=handle,
                                              num_experts=w.num_experts,
                                              do_expand=out_expanded,
                                              do_zero_padding=out_expanded)
            torch.autograd.backward(out, d_grad)
    finally:
        handle.do_expand = dx_expanded
    try:
        buf.combine(xs.grad, handle=handle)
    finally:
        handle.do_expand = False
    return combined


def train_hexa(buf, w, x, idx, tw, cap, align, d_out, wgrad=None):
    return _hexa_train(buf, w, x, idx, tw, cap, align, d_out, wgrad, False)


def train_hexa_gather(buf, w, x, idx, tw, cap, align, d_out, wgrad=None):
    return _hexa_train(buf, w, x, idx, tw, cap, align, d_out, wgrad, True)


def train_hexa_a(buf, w, x, idx, tw, cap, align, d_out, wgrad=None):
    return _hexa_train(buf, w, x, idx, tw, cap, align, d_out, wgrad, False, scatter=False)


def train_hexa_a_gather(buf, w, x, idx, tw, cap, align, d_out, wgrad=None):
    return _hexa_train(buf, w, x, idx, tw, cap, align, d_out, wgrad, True, scatter=False)


def train_hexa_d(buf, w, x, idx, tw, cap, align, d_out, wgrad=None):
    return _hexa_train(buf, w, x, idx, tw, cap, align, d_out, wgrad, False,
                       scatter=True, a_from_dispatch=True)


FWD_VARIANTS = ['deepseek', 'hexa-A', 'hexa-A-gather', 'hexa-D', 'hexa', 'hexa-gather']
TRAIN_VARIANTS = ['deepseek', 'hexa-A', 'hexa-A-gather', 'hexa-D', 'hexa', 'hexa-gather']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experts', type=int, nargs='+', default=[128, 256, 512])
    ap.add_argument('--tasks', nargs='+', default=['prefill', 'decode', 'train'])
    ap.add_argument('--prefill-tokens', type=int, default=4096)
    ap.add_argument('--decode-tokens', type=int, default=32)
    ap.add_argument('--train-tokens', type=int, default=2048)
    ap.add_argument('--iters', type=int, default=20)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--fuse-swiglu', action='store_true',
                    help="fold `silu(gate) * up * router_weight` into GEMM1's "
                         "epilogue for every forward path. On SM90 this pins "
                         "BLOCK_N to 256 but places no constraint on BLOCK_M, so "
                         "unlike B200 it implies no alignment cap. Forward only: "
                         "the backward needs the unfused gate/up halves.")
    ap.add_argument('--tune-alignment', action='store_true',
                    help="use the optional alignment heuristic on SM90 "
                         "in place of the library default of 128.")
    ap.add_argument('--force-alignment', type=int, default=0,
                    help="use this expert-group alignment (== the grouped "
                         "kernel's BLOCK_M) instead of the library's choice. On "
                         "SM90 the library returns a fixed 128 regardless of "
                         "group size, so this is the only way to reach any other "
                         "tile. It is a shared choice: both paths get it.")
    ap.add_argument('--max-alignment', type=int, default=0,
                    help="cap the expert-group alignment (== the grouped "
                         "kernel's BLOCK_M). Shared: both paths get it.")
    ap.add_argument('--device-limit', type=int, default=0,
                    help="cap the number of ranks a token may be routed to, as "
                         "DeepSeek-V2/V3 do. 0 is unconstrained top-k, which at "
                         "EP8/top-8 reaches 5.25 ranks and gives a deduplication "
                         "ratio of 1.52 -- the worst case for this design. A cap "
                         "of M gives top-k / M. Shared: both paths get the same "
                         "routing.")
    ap.add_argument('--no-shrink-alignment', action='store_true',
                    help="use the library's constant 128 instead of narrowing "
                         "the group alignment for small groups. The narrowing "
                         "is worth 1.05-1.15x to *both* paths at decode and is "
                         "on by default; this prices it.")
    args = ap.parse_args()
    # Hopper imposes no extra alignment cap for the fused forward epilogue.
    fused_tasks_cap = 0

    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world)
    dev = torch.device('cuda', rank)
    # PyTorch creates its NCCL comm lazily; DeepEP reads that pointer.
    dist.all_reduce(torch.zeros(1, device=dev)); torch.cuda.synchronize()

    def log(m):
        if rank == 0:
            print(m, flush=True)

    log(f'EP{world} on {torch.cuda.get_device_name(rank)} cc{torch.cuda.get_device_capability(rank)}, '
        f'hidden={HIDDEN} inter={INTER} top-{TOPK}, {deep_gemm.get_num_sms()} SMs, '
        f'DeepEP {deep_ep.__version__}'
        + (f', BLOCK_M capped at {args.max_alignment}' if args.max_alignment else '')
        + (f', BLOCK_M forced to {args.force_alignment}' if args.force_alignment else '')
        + (', fused SwiGLU epilogue (forward only; BLOCK_N pinned to 256)'
           if args.fuse_swiglu else '')
        + (f', routing device-limited to {args.device_limit} ranks' if args.device_limit else '')
        + ('' if args.no_shrink_alignment else ', alignment narrowed for small groups')
        + ('' if HAS_ZERO_FILL else ', no zero_fill (torch.zeros fallback)'))

    max_tok = max(args.prefill_tokens, args.decode_tokens, args.train_tokens)
    deep_gemm.set_mk_alignment_for_contiguous_layout(
        deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout())
    buf = deep_ep.ElasticBuffer(dist.group.WORLD, num_max_tokens_per_rank=max_tok,
                                hidden=HIDDEN, num_topk=TOPK, explicitly_destroy=True)

    res, aligns = {}, {}
    for rep in range(args.reps):
        for ne in args.experts:
            w = make_weights(ne, world, rank, dev, fuse_swiglu=args.fuse_swiglu)
            n_local = ne // world
            for task in args.tasks:
                ntok = {'prefill': args.prefill_tokens, 'decode': args.decode_tokens,
                        'train': args.train_tokens}[task]
                # The expert-group alignment *is* the grouped kernel's BLOCK_M
                # on SM90 too (`sm90.hpp:33`), but the library's answer is a
                # constant 128 here rather than a function of the group size.
                # Both paths get whatever it is.
                rows_per_expert = max(1, world * ntok * TOPK // ne)
                cap = args.max_alignment
                if task != 'train' and fused_tasks_cap:
                    cap = min(cap or fused_tasks_cap, fused_tasks_cap)
                a = pick_alignment(rows_per_expert, cap, snap=False,
                                   force=args.force_alignment, task=task,
                                   tune=args.tune_alignment,
                                   shrink=not args.no_shrink_alignment)
                deep_gemm.set_mk_alignment_for_contiguous_layout(a)
                aligns[(ne, task)] = a

                gen = torch.Generator(device=dev).manual_seed(4242 + rank)
                x = torch.randn((ntok, HIDDEN), generator=gen, device=dev, dtype=torch.bfloat16)
                logits = torch.randn((ntok, ne), generator=gen, device=dev, dtype=torch.float32)
                idx, tw = route(logits, TOPK, world, args.device_limit)
                d_out = torch.randn_like(x)

                if task == 'train':
                    # The backward reads the gate and up halves to form
                    # `d_gate_up`, so the forward has to keep them.
                    w.fuse_swiglu = False
                    def fp32(shape):
                        return torch.zeros(shape, dtype=torch.float32, device=dev)
                    # The memory columns for training use the *matched*
                    # configuration: with the FP32 weight-gradient accumulators
                    # allocated inside the step they are 800+ MiB on both sides
                    # and drown the activation difference the design is about.
                    # A real training loop hoists them, which is also the only
                    # like-for-like timing.
                    #
                    # One pair, shared by every variant. They are never timed
                    # concurrently and each only accumulates into them, so a
                    # per-variant copy buys nothing -- and at DeepSeek-V3 shapes
                    # (hidden 7168, inter 2048) a copy is 22 GiB, so six of them
                    # do not fit on the card.
                    acc = (fp32((n_local, 2 * INTER, HIDDEN)), fp32((n_local, HIDDEN, INTER)))
                    accw = acc + (True,)
                    fns = {
                        'deepseek':            lambda: train_deepseek(buf, w, x, idx, tw, ntok, a, d_out, grads=acc),
                        'deepseek/moe_ep2':    lambda: train_deepseek_moe_ep2(buf, w, x, idx, tw, ntok, a, d_out, grads=acc),
                        'hexa':                lambda: train_hexa(buf, w, x, idx, tw, ntok, a, d_out, wgrad=accw),
                        'hexa-gather':         lambda: train_hexa_gather(buf, w, x, idx, tw, ntok, a, d_out, wgrad=accw),
                        'hexa-A':              lambda: train_hexa_a(buf, w, x, idx, tw, ntok, a, d_out, wgrad=accw),
                        'hexa-D':              lambda: train_hexa_d(buf, w, x, idx, tw, ntok, a, d_out, wgrad=accw),
                        'hexa-A-gather':       lambda: train_hexa_a_gather(buf, w, x, idx, tw, ntok, a, d_out, wgrad=accw),
                        'deepseek/autograd':   lambda: train_deepseek(buf, w, x, idx, tw, ntok, a, d_out),
                        'hexa/autograd':       lambda: train_hexa(buf, w, x, idx, tw, ntok, a, d_out),
                    }
                else:
                    w.fuse_swiglu = args.fuse_swiglu
                    fns = {
                        'deepseek':      lambda: fwd_deepseek(buf, w, x, idx, tw, ntok, a),
                        'hexa-A':        lambda: fwd_hexa_a(buf, w, x, idx, tw, ntok, a),
                        'hexa-A-gather': lambda: fwd_hexa_a_gather(buf, w, x, idx, tw, ntok, a),
                        'hexa-D':        lambda: fwd_hexa_d(buf, w, x, idx, tw, ntok, a),
                        'hexa':          lambda: fwd_hexa(buf, w, x, idx, tw, ntok, a),
                        'hexa-gather':   lambda: fwd_hexa_gather(buf, w, x, idx, tw, ntok, a),
                    }

                for name, fn in fns.items():
                    ms, mib = timed(fn, args.iters), peak_mib(fn)
                    t = torch.tensor([ms, mib], device=dev)
                    dist.all_reduce(t, op=dist.ReduceOp.MAX)   # EP runs at the slowest rank
                    res[(rep, ne, task, name)] = (t[0].item(), t[1].item())
                x = logits = idx = tw = d_out = None
                torch.cuda.empty_cache()
            w = None
            torch.cuda.empty_cache()
        log(f'  rep {rep}{"  (discarded: cold JIT cache)" if rep == 0 else ""}')

    keep = [r for r in range(args.reps) if r > 0] or [0]

    def med(ne, task, name, i):
        v = sorted(res[(r, ne, task, name)][i] for r in keep)
        return v[len(v) // 2]

    log('')
    log(f'{"experts":>8}{"/rank":>7} {"task":>8} {"BLK_M":>6} | {"variant":>14} '
        f'{"ms":>8} {"vs ds":>7} | {"peak MiB":>9} {"saved":>7}')
    log('-' * 92)
    for ne in args.experts:
        for task in args.tasks:
            names = TRAIN_VARIANTS if task == 'train' else FWD_VARIANTS
            # (train rows are the matched configuration: FP32 accumulators hoisted)
            ds_ms, ds_mib = med(ne, task, 'deepseek', 0), med(ne, task, 'deepseek', 1)
            for j, name in enumerate(names):
                ms, mib = med(ne, task, name, 0), med(ne, task, name, 1)
                head = (f'{ne:>8}{ne // world:>7} {task:>8} {aligns[(ne, task)]:>6} |'
                        if j == 0 else f'{"":>8}{"":>7} {"":>8} {"":>6} |')
                log(f'{head} {name:>14} {ms:>8.3f} {ds_ms / ms:>6.2f}x | '
                    f'{mib:>9.0f} {ds_mib / max(mib, 1e-9):>6.2f}x')
            if task == 'train':
                lg = med(ne, task, 'deepseek/moe_ep2', 0)
                log(f'{"":>8}{"":>7} {"":>8} {"":>6} | {"(moe_ep2)":>14} '
                    f'{lg:>8.3f} {ds_ms / lg:>6.2f}x |   (the Hopper baseline, superseded '
                    f'by `deepseek_sm90.py`)')
                dm, hm = med(ne, task, 'deepseek/autograd', 0), med(ne, task, 'hexa/autograd', 0)
                log(f'{"":>8}{"":>7} {"":>8} {"":>6} | {"(autograd)":>14} '
                    f'{hm:>8.3f} {dm / hm:>6.2f}x |   (vs {dm:.3f} ms -- BF16 `.grad` via '
                    f'autograd, not like-for-like)')
    buf.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
