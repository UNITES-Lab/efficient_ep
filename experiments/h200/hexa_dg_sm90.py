"""Hexa-MoE expert computation on SM90.

Saved activations use deduplicated token rows (SFD). Slot indices identify
the expanded token–expert pairs (EPD). The optional in-kernel gather reads
one tile per N-block. Hopper WGMMA supports BLOCK_N up to 256 here, and
the scatter epilogue issues row reductions directly from registers.

Weight gradients use DeepGEMM's k-grouped GEMM. Aligned group starts
and zero padding avoid a separate slot-compaction pass. DeepEP supplies
`handle.recv_gather_idx`, `handle.psum_num_recv_tokens_per_expert` and
`handle.num_recv_tokens_per_expert_list`.
"""
import os
from dataclasses import dataclass
from typing import Any, List

import os
import torch

import deep_gemm
from deep_gemm import (swiglu_scale, swiglu_backward_scale, gather_rows,
                       k_grouped_wgrad)


def _probe_zero_fill() -> bool:
    """Whether this DeepGEMM build's grouped GEMM takes a `zero_fill` operand.

    A compatible kernel can zero the next scatter destination during GEMM1.
    Check the loaded extension before enabling this optimization.
    """
    try:
        doc = deep_gemm.m_grouped_bf16_gemm_nt_contiguous.__doc__ or ''
    except AttributeError:
        return False
    return 'zero_fill' in doc


HAS_ZERO_FILL = _probe_zero_fill()


@dataclass
class SlotLayout:
    """Where every routed (token, expert) pair lives -- as indices only.

    Built entirely from what `dispatch(layout_only=True)` already returns; no
    kernel launches, no device-to-host sync.
    """
    gather: torch.Tensor          # aligned slot -> SFD row, -1 on padding
    psum: torch.Tensor            # DeepGEMM's m-grouped layout descriptor
    ks_cpu: List[int]             # padded rows per expert, for the k-grouped wgrad
    ks_gpu: torch.Tensor
    row_weights: torch.Tensor     # per-slot router weight
    total: int                    # aligned slot count
    num_sfd: int                  # deduplicated row count
    expected_m: int
    # Per aligned slot: 1 when this slot is the only writer of its SFD row.
    single: torch.Tensor = None
    # The output gradient, already expanded, when the caller has one. See the
    # note in `backward`: with a scattered D the adjoint of `combine` is a
    # dispatch, and a dispatch can deliver the expanded form directly for the
    # price of writing rows it already holds in shared memory -- 0.005 ms
    # against 0.036 for the `gather_rows` it replaces. Set it and the backward
    # uses it; leave it and the backward gathers.
    d_out_epd: torch.Tensor = None


def single_writer_mask(gather, num_sfd):
    """Per aligned slot: is this slot the only writer of its SFD row?

    A unique writer can store directly into a zeroed destination.
    Count occurrences of each non-padding index in recv_gather_idx to
    identify these rows without extra dispatch metadata.
    """
    valid = gather >= 0                       # -1 is alignment padding
    idx = gather[valid]
    counts = torch.bincount(idx, minlength=num_sfd)
    out = torch.zeros(gather.numel(), dtype=torch.uint8, device=gather.device)
    out[valid] = (counts[idx] == 1).to(torch.uint8)
    return out


def build_slot_layout(handle, recv_topk_weights, num_sfd, num_local_experts, device):
    gather = handle.recv_gather_idx
    assert gather is not None, 'needs a DeepEP build whose dispatch writes `recv_gather_idx`'
    ks_cpu = list(handle.num_recv_tokens_per_expert_list)
    total = handle.num_expanded_tokens
    return SlotLayout(
        gather=gather,
        psum=handle.psum_num_recv_tokens_per_expert,
        ks_cpu=ks_cpu,
        ks_gpu=torch.tensor(ks_cpu, dtype=torch.int32, device=device),
        row_weights=recv_topk_weights,
        total=total, num_sfd=num_sfd,
        # Building the unique-writer mask adds two launches. Enable it
        # with HEXA_SINGLE_WRITER=1 when profiling the scatter epilogue.
        single=(single_writer_mask(gather, num_sfd)
                if os.environ.get('HEXA_SINGLE_WRITER', '0') == '1' else None),
        expected_m=max(1, total // num_local_experts))


class _ExpertsSm90(torch.autograd.Function):
    """SFD rows in; the expanded layout is transient scratch.

    Out is SFD rows too when `scatter_d`, and expanded rows otherwise -- see
    `compute_experts_sm90`.
    """

    @staticmethod
    def forward(ctx: Any, x_sfd, w13, w2, row_weights, L, wgrad, in_kernel_gather,
                scatter_d, a_expanded=False, early_zero=False):
        dev = x_sfd.device
        inter = w13.shape[1] // 2
        hidden = x_sfd.shape[1]
        gate_up = torch.empty((L.total, 2 * inter), dtype=torch.bfloat16, device=dev)

        # The scatter's accumuland. With `early_zero` it is allocated here and
        # filled by GEMM1's two otherwise-idle warps instead of by a
        # `torch.zeros` launch of its own -- see `compute_experts_sm90` for
        # when that is free and when it costs peak memory.
        alloc = torch.empty if early_zero else torch.zeros
        out = alloc((L.num_sfd, hidden), dtype=torch.bfloat16, device=dev) \
            if scatter_d else None

        if a_expanded:
            # A arrived expanded from the dispatch epilogue, which wrote it out
            # of a staging buffer it already held. Nothing to materialise.
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                x_sfd, w13, gate_up, L.psum, use_psum_layout=True,
                expected_m_for_psum_layout=L.expected_m,
                **({'zero_fill': out} if early_zero else {}))
        elif in_kernel_gather:
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                x_sfd, w13, gate_up, L.psum, use_psum_layout=True,
                expected_m_for_psum_layout=L.expected_m, a_gather_idx=L.gather,
                **({'zero_fill': out} if early_zero else {}))
        else:
            x_epd = gather_rows(x_sfd, L.gather)
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                x_epd, w13, gate_up, L.psum, use_psum_layout=True,
                expected_m_for_psum_layout=L.expected_m,
                **({'zero_fill': out} if early_zero else {}))
            del x_epd
        act = swiglu_scale(gate_up, row_weights)

        if scatter_d:
            # Scattering onto the deduplicated rows *is* the sum over a token's
            # experts, so the expanded output never exists -- but the
            # destination must start at zero. Filling it inside the
            # `gather_rows` above is 0.013 ms cheaper and makes it live across
            # GEMM1, which costs 86 MiB of peak; for this dataflow that is the
            # wrong side of the trade -- unless it rides along on GEMM1, which
            # is `early_zero` above.
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                act, w2, out, L.psum, use_psum_layout=True,
                expected_m_for_psum_layout=L.expected_m, d_scatter_idx=L.gather,
                d_scatter_single=L.single)
        else:
            # A-side deduplication only: write D expanded and leave the sum over
            # a token's experts to the `combine` that has to run anyway. The
            # caller sets `handle.do_expand` before combining.
            out = torch.empty((L.total, x_sfd.shape[1]), dtype=torch.bfloat16, device=dev)
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                act, w2, out, L.psum, use_psum_layout=True,
                expected_m_for_psum_layout=L.expected_m)

        ctx.L, ctx.wgrad, ctx.in_kernel_gather = L, wgrad, in_kernel_gather
        ctx.scatter_d, ctx.a_expanded = scatter_d, a_expanded
        ctx.early_zero = early_zero
        # The backward's own scatter destination (`d_x`) can ride along on the
        # backward's first m-grouped GEMM the same way, but there it is never
        # free: the variants that *have* a backward scatter are exactly the ones
        # whose backward materialises an expansion (`gather_rows(d_out)` for the
        # wgrad, `gather_rows(x)` for the up-projection's), so `d_x` goes live
        # across it. Measured at 2048 tokens/rank, 128 experts: `hexa-A`
        # 388 -> 431 MiB, `hexa-gather` 336 -> 379, for a time difference inside
        # the run-to-run scatter of a training step. Off unless asked for.
        ctx.early_zero_bwd = os.environ.get('HEXA_EARLY_ZERO_BWD') == '1' and HAS_ZERO_FILL
        ctx.save_for_backward(x_sfd, w13, w2, gate_up, act, row_weights)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out):
        x_sfd, w13, w2, gate_up, act, row_weights = ctx.saved_tensors
        L, dev = ctx.L, x_sfd.device
        inter = w13.shape[1] // 2
        hidden = x_sfd.shape[1]
        n_local = w13.shape[0]
        grad_out = grad_out.contiguous()
        ext13, ext2, accumulate = ctx.wgrad or (None, None, False)

        # `cudaSetDevice` on the autograd worker thread, and it is load-bearing.
        # DeepGEMM builds its TMA descriptors with the CUDA *driver* API
        # (`cuTensorMapEncodeTiled`), which needs a context current on the
        # calling thread. `torch.autograd.backward` runs this on an engine
        # worker thread, and nothing here is guaranteed to have bound one: the
        # caching allocator serves `torch.empty` from a cached block with no
        # CUDA call at all, and `current_stream` is pure bookkeeping. When the
        # thread happens to have made a real runtime call earlier it works;
        # when it has not, the first descriptor fails with
        # `CUDA_ERROR_INVALID_CONTEXT` and the whole context is then poisoned
        # (the next NVLink barrier times out and DeepEP aborts).
        # Allocator-state dependent, so it surfaces on some shapes and not
        # others -- it took DeepSeek-V3's 7168/2048 to expose it.
        torch.cuda.set_device(dev)

        # The k-grouped wgrad needs its operands contiguous, so the output
        # gradient is expanded once here whichever way A is read -- unless D was
        # left expanded in the forward, in which case it arrives that way.
        #
        # A scattered D makes the layer's output deduplicated, so the adjoint of
        # `combine` hands back a deduplicated gradient and this expands it. But
        # that adjoint is a *dispatch*, and a dispatch can write one row per slot
        # out of the staging buffer its epilogue already holds -- the same
        # argument that makes `hexa-D`'s forward A available at dispatch.
        # The two are bit-identical: `combine(do_expand=False)` sums a token's
        # one deduplicated row across ranks, so its adjoint broadcasts the
        # token's gradient to that row, and the expanded form broadcasts the same
        # value to every slot of that token -- which is what
        # `gather_rows(d_dedup, gather)` computes. `test_bwd_expand.py` checks it
        # on a real routing. When the caller has taken that route, `grad_out` is
        # the deduplicated gradient it never needed to materialise and is unused.
        if ctx.scatter_d and L.d_out_epd is not None:
            d_out_epd = L.d_out_epd
            # Drop the layout's reference immediately. `del d_out_epd` below
            # frees the buffer only if nothing else holds it, and `L` outlives
            # the backward -- leaving it attached kept the expansion live across
            # the two weight gradients and cost 68 MiB of peak at the EP8
            # training shape, which for this dataflow is the wrong side of the
            # trade (`hexa-D` went 362 -> 431 MiB, i.e. *worse* than the
            # baseline, for the 0.031 ms the route saves).
            L.d_out_epd = None
        else:
            d_out_epd = gather_rows(grad_out, L.gather) if ctx.scatter_d else grad_out

        # dgrad of the down projection. When `d_x` is a scatter destination it
        # has to start at zero, and this is the first m-grouped GEMM of the
        # backward, so it is the one that can carry the fill.
        d_x = torch.empty_like(x_sfd) if (ctx.early_zero_bwd and not ctx.a_expanded) else None
        d_act = torch.empty((L.total, inter), dtype=torch.bfloat16, device=dev)
        deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
            d_out_epd, w2, d_act, L.psum, use_psum_layout=True,
            expected_m_for_psum_layout=L.expected_m,
            **({'zero_fill': d_x} if d_x is not None else {}))

        # A running FP32 sum accumulates in place; a fresh gradient is a plain
        # store, which skips reading the accumulator back -- 1.6-1.7x on these
        # two GEMMs, see `k_grouped_wgrad`.
        dw2 = ext2 if ext2 is not None else torch.empty(
            (n_local, hidden, inter), dtype=torch.float32, device=dev)
        k_grouped_wgrad(d_out_epd, act, dw2, L.ks_cpu, L.ks_gpu,
                        accumulate=ext2 is not None and accumulate)
        del d_out_epd

        # act = silu(gate) * up * weight: both gradients out of one pass, and
        # the router weight's own gradient, which is what trains the gate.
        d_gate_up, d_row_weights = swiglu_backward_scale(
            gate_up, d_act.contiguous(), row_weights)
        del d_act

        # Recomputing the expansion of `x` costs one `gather_rows` and is what
        # lets the step hold only the deduplicated rows across the forward. When
        # A was expanded by the dispatch it is already saved in that form.
        x_epd = x_sfd if ctx.a_expanded else gather_rows(x_sfd, L.gather)
        dw13 = ext13 if ext13 is not None else torch.empty(
            (n_local, 2 * inter, hidden), dtype=torch.float32, device=dev)
        k_grouped_wgrad(d_gate_up, x_epd, dw13, L.ks_cpu, L.ks_gpu,
                        accumulate=ext13 is not None and accumulate)
        if not ctx.a_expanded:
            del x_epd

        # Summing a token's contributions from its several experts is exactly
        # what the scatter-add epilogue does.
        # `d_gate_up` is already slot-indexed, so this GEMM never needs a
        # gather; `in_kernel_gather` therefore only affects the forward.
        #
        # With expanded inputs, store one gradient per slot. The combine
        # operation then sums contributions belonging to the same token.
        if ctx.a_expanded:
            d_x = torch.empty_like(x_sfd)
            deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
                d_gate_up, w13, d_x, L.psum, use_psum_layout=True,
                expected_m_for_psum_layout=L.expected_m)
        else:
            if d_x is None:
                d_x = torch.zeros_like(x_sfd)
            deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
                d_gate_up, w13, d_x, L.psum, use_psum_layout=True,
                expected_m_for_psum_layout=L.expected_m, d_scatter_idx=L.gather,
                d_scatter_single=L.single)

        return (d_x,
                None if ext13 is not None else dw13.to(w13.dtype),
                None if ext2 is not None else dw2.to(w2.dtype),
                d_row_weights, None, None, None, None, None, None)


def compute_experts_sm90(x_sfd, w13, w2, layout, row_weights=None,
                          grad_w13=None, grad_w2=None, accumulate=True,
                          in_kernel_gather=False, scatter_d=True,
                          a_expanded=False, early_zero=None):
    """Expert compute between a DeepEP dispatch and combine, on sm_90a.

    `grad_w13` / `grad_w2` redirect a weight gradient into a caller-owned FP32
    buffer, which is how a running sum stays FP32 while the weights are BF16.
    `in_kernel_gather` reads A through a `cp.async` row gather instead of materialising
    it. Only the forward's first GEMM is affected -- the backward's two dgrads
    take slot-indexed operands the k-grouped weight gradients need materialised
    anyway -- so it is a smaller lever at training than at inference.

    `a_expanded` says `x_sfd` is not deduplicated at all: it is the expanded
    tensor a `do_expand=True, layout_only=True` dispatch wrote, and `layout.gather`
    is used only for the D side. That corner -- baseline's A, Hexa's D -- costs no
    `gather_rows` in the forward and none in the backward either (the saved input
    is already expanded), and its `d_x` is expanded, so the backward's scatter
    disappears as well. What it gives up is the activation-memory saving on A,
    which is the whole of `hexa-A`'s. Use it when the step is time-bound and
    `scatter_d=False` when it is memory-bound.

    When GEMM1 supports `zero_fill`, `early_zero` initializes the scatter
    destination during GEMM1. Otherwise this path uses `torch.zeros`.
    The longer lifetime can increase peak memory when a transient copy of
    A is live. `HEXA_EARLY_ZERO=0/1` overrides the default.

    `scatter_d=False` keeps the A-side deduplication and writes the forward's
    output expanded, leaving the sum over a token's experts to the `combine`
    that runs anyway; the returned tensor is then `[layout.total, hidden]` and
    the caller must set `handle.do_expand` before combining it. It is the
    training counterpart of the forward benchmark's `hexa-A`, and on B200 it is
    the faster half of the trade: `profile_train_stages.py` measures the
    scatter epilogue at +0.171 ms across the forward's GEMM2 and the backward's
    dgrad, against the 0.079 ms of combine it saves. What it costs is the
    expanded output living until the backward has run.
    """
    if row_weights is None:
        row_weights = layout.row_weights
    wgrad = None if grad_w13 is None and grad_w2 is None else (grad_w13, grad_w2, accumulate)
    assert not (a_expanded and in_kernel_gather), \
        'A cannot be both already expanded and gathered in the kernel'
    if early_zero is None:
        early_zero = a_expanded or in_kernel_gather
    if os.environ.get('HEXA_EARLY_ZERO'):
        early_zero = os.environ['HEXA_EARLY_ZERO'] == '1'
    early_zero = early_zero and HAS_ZERO_FILL
    return _ExpertsSm90.apply(x_sfd, w13, w2, row_weights, layout, wgrad,
                               in_kernel_gather, scatter_d, a_expanded, early_zero)
