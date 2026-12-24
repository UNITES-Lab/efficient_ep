"""Hexa-MoE training path using DeepGEMM and Triton kernels.

Token rows stay deduplicated (SFD). An index maps them to expanded (EPD)
token-expert pairs. Weight gradients use Triton kernels. grad_w13 and
grad_w2 select how those gradients are stored or accumulated.
"""

from dataclasses import dataclass
from typing import Any

import torch

import deep_gemm
from deep_gemm import (swiglu_scale, swiglu_backward_scale, invert_slot_map)

from hexa_moe.ops.dist_train_utils import build_epd_mapping_grouped
from hexa_moe.backend.kernels_bwd_sm120 import bwd_gate_up_w_sm120


@dataclass
class EPDLayout:
    """Where every routed (token, expert) pair lives, as indices only.

    `gather` and `epd` are both indexed by *aligned slot* -- DeepGEMM's padded
    grouped layout, which is the only layout its kernels accept -- and carry -1
    on the padding slots. `gather` points at the deduplicated row a slot reads
    from, `epd` at the compact row it writes to. Nothing here is a copy of the
    activations.
    """

    gather: torch.Tensor        # aligned slot -> SFD row,          -1 on padding
    epd: torch.Tensor           # aligned slot -> compact EPD row,  -1 on padding
    psum: torch.Tensor          # DeepGEMM's grouped-layout descriptor
    rows: torch.Tensor          # int32 [E_local, 2]: compact [start, end) per expert
    mapping: torch.Tensor       # int32 [n_epd, E_local] for the Triton wgrad
    row_weights: torch.Tensor   # per compact row router weight
    tok_s: torch.Tensor         # compact EPD row -> SFD row
    expected_m: int
    total: int                  # aligned slot count
    num_epd: int
    num_sfd: int


def build_epd_layout(handle, recv_topk_weights: torch.Tensor, num_sfd: int,
                     num_local_experts: int, num_topk: int, device) -> EPDLayout:
    """Derive the layout from a `dispatch(layout_only=True)` handle.

    `dispatch(layout_only=True)` runs the same slot assignment expanding mode
    does, but never writes the expanded copy, so `handle` already carries
    everything: the grouped-layout descriptor, the per-slot router weight, and
    the slot assignment itself. All that is left is to invert it.

    The one thing that is easy to get wrong is `psum`. It is neither a running
    sum of the receive counts nor `expert * expected_m + count`: each expert
    owns a block of slots sized by its *alignment-padded* receive count -- and
    those block sizes are not uniform, `expected_m` being only DeepGEMM's
    average-case hint -- while `psum[e]` is where that expert's real rows end
    inside its own block. So the true count is `psum[e] - blockStart[e]`. At 512
    experts every padded count happens to be 128 and the uniform-stride guess
    also works, which is exactly why it has to be spelled out here.
    """
    total = handle.num_expanded_tokens
    # DeepEP's dispatch epilogue writes the inverse assignment itself when it is
    # available; `invert_slot_map` is the fallback for builds without it.
    gather = handle.recv_gather_idx
    if gather is None:
        gather = invert_slot_map(handle.recv_src_metadata, total, num_topk)
    psum = handle.psum_num_recv_tokens_per_expert

    valid = gather >= 0
    num_epd = int(valid.sum())
    epd = torch.full((total,), -1, dtype=torch.int32, device=device)
    epd[valid] = torch.arange(num_epd, dtype=torch.int32, device=device)

    padded = torch.tensor(handle.num_recv_tokens_per_expert_list,
                          dtype=psum.dtype, device=device)
    block_end = torch.cumsum(padded, 0)
    counts = psum - (block_end - padded)
    ends = torch.cumsum(counts, 0)
    rows = torch.stack([ends - counts, ends], dim=1).to(torch.int32).contiguous()

    # Slots are already grouped by expert, so numbering the valid ones in slot
    # order leaves the compact rows grouped too -- which is what makes `rows` a
    # contiguous range per expert and the weight-gradient reduction O(pairs).
    expert_of_slot = torch.searchsorted(
        block_end, torch.arange(total, dtype=block_end.dtype, device=device),
        right=True)
    row_weights = recv_topk_weights[valid].contiguous()
    mapping, _, _ = build_epd_mapping_grouped(
        expert_of_slot[valid], row_weights, num_local_experts)

    return EPDLayout(
        gather=gather, epd=epd, psum=psum, rows=rows, mapping=mapping,
        row_weights=row_weights, tok_s=gather[valid].long(),
        expected_m=max(1, total // num_local_experts), total=total,
        num_epd=num_epd, num_sfd=num_sfd,
    )


class _ExpertsDG(torch.autograd.Function):
    """SFD rows in, SFD rows out; the expanded layout is only ever an index."""

    @staticmethod
    def forward(ctx: Any, x_sfd: torch.Tensor, w13: torch.Tensor,
                w2: torch.Tensor, row_weights: torch.Tensor,
                layout: EPDLayout, wgrad: Any = None) -> torch.Tensor:
        dev, L = x_sfd.device, layout
        inter = w13.shape[1] // 2

        gate_up = torch.zeros((L.num_epd, 2 * inter),
                              dtype=torch.bfloat16, device=dev)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            x_sfd, w13, gate_up, L.psum, use_psum_layout=True,
            expected_m_for_psum_layout=L.expected_m,
            a_gather_idx=L.gather, d_scatter_idx=L.epd)
        act = swiglu_scale(gate_up, row_weights)

        # Scattering onto the deduplicated rows *is* the sum over a token's
        # experts, so the expanded output never exists and no index_add follows.
        out_sfd = torch.zeros((L.num_sfd, x_sfd.shape[1]),
                              dtype=torch.bfloat16, device=dev)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            act, w2, out_sfd, L.psum, use_psum_layout=True,
            expected_m_for_psum_layout=L.expected_m,
            a_gather_idx=L.epd, d_scatter_idx=L.gather)

        ctx.layout = layout
        ctx.wgrad = wgrad
        ctx.save_for_backward(x_sfd, w13, w2, gate_up, act, row_weights)
        return out_sfd

    @staticmethod
    def backward(ctx: Any, grad_out_sfd: torch.Tensor):
        x_sfd, w13, w2, gate_up, act, row_weights = ctx.saved_tensors
        dev, L = x_sfd.device, ctx.layout
        inter = w13.shape[1] // 2
        grad_out_sfd = grad_out_sfd.contiguous()
        # A caller-supplied buffer takes the weight gradient instead of
        # autograd's `.grad`, exactly as `moe_ep2.moe_backward`'s `grad_w13` /
        # `grad_w2` do: it is what lets the running sum be FP32 while the
        # weights themselves stay BF16.
        ext13, ext2, accumulate = ctx.wgrad or (None, None, False)

        # dgrad of the down projection, gathering the output gradient straight
        # off the deduplicated rows.
        d_act = torch.zeros((L.num_epd, inter), dtype=torch.bfloat16, device=dev)
        deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
            grad_out_sfd, w2, d_act, L.psum, use_psum_layout=True,
            expected_m_for_psum_layout=L.expected_m,
            a_gather_idx=L.gather, d_scatter_idx=L.epd)

        # `bwd_gate_up_w_sm120` is a plain grouped `grad_y^T @ grad_x`, so it
        # serves both weight gradients; it stores rather than accumulates and
        # the grid covers the whole tensor, so neither buffer needs zeroing.
        dw2 = torch.empty_like(w2) if ext2 is None else ext2
        bwd_gate_up_w_sm120(dw2, grad_out_sfd[L.tok_s], act, L.mapping, L.rows,
                            accumulate=accumulate and ext2 is not None)

        # act = silu(gate) * up * weight. Both gradients come out of one pass:
        # the router weight scales what flows back into gate/up, and the
        # unscaled activation contracts with `d_act` to give the weight's own
        # gradient -- which is what trains the gate, and is not recoverable
        # afterwards without recomputing the activation.
        d_gate_up, d_row_weights = swiglu_backward_scale(
            gate_up, d_act.contiguous(), row_weights)

        dw13 = torch.empty_like(w13) if ext13 is None else ext13
        bwd_gate_up_w_sm120(dw13, d_gate_up, x_sfd[L.tok_s], L.mapping, L.rows,
                            accumulate=accumulate and ext13 is not None)

        # Summing a token's contributions from its several experts is exactly
        # what the scatter-add epilogue does, so the input gradient lands in the
        # deduplicated rows directly.
        d_x_sfd = torch.zeros_like(x_sfd)
        deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
            d_gate_up, w13, d_x_sfd, L.psum, use_psum_layout=True,
            expected_m_for_psum_layout=L.expected_m,
            a_gather_idx=L.epd, d_scatter_idx=L.gather)
        # A gradient that went to the caller's buffer must not also come back
        # through autograd, or it lands in `.grad` a second time.
        return (d_x_sfd,
                None if ext13 is not None else dw13,
                None if ext2 is not None else dw2,
                d_row_weights, None, None)


def compute_train_dg_op(x_sfd: torch.Tensor, w13: torch.Tensor,
                        w2: torch.Tensor, layout: EPDLayout,
                        row_weights: torch.Tensor = None,
                        grad_w13: torch.Tensor = None,
                        grad_w2: torch.Tensor = None,
                        accumulate: bool = True) -> torch.Tensor:
    """Expert compute between a DeepEP dispatch and combine, on DeepGEMM.

    `x_sfd` is `dispatch(layout_only=True)`'s deduplicated rows and the result
    is in the same rows, ready for `combine`. `w13` is the fused
    `[E_local, 2 * inter, hidden]` gate/up weight -- fused rather than two
    slices, because slicing it outside the op makes autograd rebuild a
    full-size gradient for each half and then add them, which measured larger
    than the weight-gradient GEMMs themselves.

    `row_weights` defaults to the layout's, but pass it explicitly -- as a
    tensor that requires grad -- to train the router: it is a real
    differentiable input, and its gradient is what the gate learns from.

    `grad_w13` / `grad_w2` redirect a weight gradient into a caller-owned
    buffer, which is how the running sum gets to be FP32 while the weights stay
    BF16 -- pass FP32 tensors shaped like the weights and the kernel writes
    there instead of into `.grad`, accumulating in place unless
    `accumulate=False`. Without them the gradient comes back through autograd in
    the weight's own dtype, and a BF16 running sum re-rounds on every
    micro-batch. Mixing is allowed: pass one and the other still uses autograd.
    """
    if row_weights is None:
        row_weights = layout.row_weights
    for g, w in ((grad_w13, w13), (grad_w2, w2)):
        if g is not None:
            assert g.shape == w.shape, f'{tuple(g.shape)} != {tuple(w.shape)}'
            assert g.dtype in (torch.bfloat16, torch.float32), g.dtype
    wgrad = None if grad_w13 is None and grad_w2 is None else \
        (grad_w13, grad_w2, accumulate)
    return _ExpertsDG.apply(x_sfd, w13, w2, row_weights, layout, wgrad)
