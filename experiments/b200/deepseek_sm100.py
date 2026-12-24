"""Expanded DeepEP + DeepGEMM baseline for SM100.

The benchmark labels this implementation `deepseek`. Dispatch produces
one row per token–expert pair. The grouped GEMMs read those rows directly
and combine reduces the expanded results. SM100 grouped GEMMs use ensure_zero_padding for alignment slots.

The legacy `deepseek/moe_ep2` control separately zeros expanded buffers,
scales expanded outputs in FP32 and synchronizes via `psum.tolist()`.
Here the SwiGLU kernels fuse routing weights into the forward and backward
passes, and the weight-gradient GEMMs use group sizes from DeepEP's host
metadata. Timings for the two implementations are not interchangeable.
"""
from dataclasses import dataclass
from typing import Any, List

import torch

import deep_gemm
from deep_gemm import swiglu_scale, swiglu_backward_scale, k_grouped_wgrad


@dataclass
class ExpandedLayout:
    """The expanded layout, as indices only. Mirrors `SlotLayout`."""
    psum: torch.Tensor            # DeepGEMM's m-grouped layout descriptor
    ks_cpu: List[int]             # padded rows per expert, for the k-grouped wgrad
    ks_gpu: torch.Tensor
    row_weights: torch.Tensor     # per-slot router weight
    total: int                    # expanded row count
    expected_m: int


def build_expanded_layout(handle, recv_topk_weights, num_local_experts, device):
    """Everything the expert compute needs, from what `dispatch` already returns.

    No `psum.tolist()`: `num_recv_tokens_per_expert_list` is the same aligned
    span list, already on the host, and asking for it costs no sync.
    """
    ks_cpu = list(handle.num_recv_tokens_per_expert_list)
    total = handle.num_expanded_tokens
    return ExpandedLayout(
        psum=handle.psum_num_recv_tokens_per_expert,
        ks_cpu=ks_cpu,
        ks_gpu=torch.tensor(ks_cpu, dtype=torch.int32, device=device),
        row_weights=recv_topk_weights,
        total=total,
        expected_m=max(1, total // num_local_experts))


class _ExpertsDeepSeekSm100(torch.autograd.Function):
    """Expanded rows in, expanded rows out."""

    @staticmethod
    def forward(ctx: Any, x_epd, w13, w2, row_weights, L, wgrad):
        dev = x_epd.device
        inter = w13.shape[1] // 2
        gate_up = torch.empty((L.total, 2 * inter), dtype=torch.bfloat16, device=dev)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            x_epd, w13, gate_up, L.psum, use_psum_layout=True,
            expected_m_for_psum_layout=L.expected_m)
        act = swiglu_scale(gate_up, row_weights)

        out_epd = torch.empty((L.total, x_epd.shape[1]), dtype=torch.bfloat16, device=dev)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            act, w2, out_epd, L.psum, use_psum_layout=True,
            expected_m_for_psum_layout=L.expected_m)

        ctx.L, ctx.wgrad = L, wgrad
        ctx.save_for_backward(x_epd, w13, w2, gate_up, act, row_weights)
        return out_epd

    @staticmethod
    def backward(ctx: Any, grad_out_epd):
        x_epd, w13, w2, gate_up, act, row_weights = ctx.saved_tensors
        L, dev = ctx.L, x_epd.device
        inter = w13.shape[1] // 2
        hidden = x_epd.shape[1]
        n_local = w13.shape[0]
        grad_out_epd = grad_out_epd.contiguous()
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

        # dgrad of the down projection
        d_act = torch.empty((L.total, inter), dtype=torch.bfloat16, device=dev)
        deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
            grad_out_epd, w2, d_act, L.psum, use_psum_layout=True,
            expected_m_for_psum_layout=L.expected_m)

        # A running FP32 sum accumulates in place; a fresh gradient is a plain
        # store, which skips reading the accumulator back -- 1.6-1.7x on these
        # two GEMMs, see `k_grouped_wgrad`.
        dw2 = ext2 if ext2 is not None else torch.empty(
            (n_local, hidden, inter), dtype=torch.float32, device=dev)
        k_grouped_wgrad(grad_out_epd, act, dw2, L.ks_cpu, L.ks_gpu,
                        accumulate=ext2 is not None and accumulate)

        d_gate_up, d_row_weights = swiglu_backward_scale(
            gate_up, d_act.contiguous(), row_weights)
        del d_act

        dw13 = ext13 if ext13 is not None else torch.empty(
            (n_local, 2 * inter, hidden), dtype=torch.float32, device=dev)
        k_grouped_wgrad(d_gate_up, x_epd, dw13, L.ks_cpu, L.ks_gpu,
                        accumulate=ext13 is not None and accumulate)

        # The expanded counterpart of Hexa's scatter-add: one row out per row in,
        # and the sum over a token's experts is left to `combine`.
        d_x_epd = torch.empty_like(x_epd)
        deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
            d_gate_up, w13, d_x_epd, L.psum, use_psum_layout=True,
            expected_m_for_psum_layout=L.expected_m)

        return (d_x_epd,
                None if ext13 is not None else dw13.to(w13.dtype),
                None if ext2 is not None else dw2.to(w2.dtype),
                d_row_weights, None, None)


def compute_experts_deepseek_sm100(x_epd, w13, w2, layout, row_weights=None,
                                   grad_w13=None, grad_w2=None, accumulate=True):
    """Expert compute between a DeepEP `do_expand=True` dispatch and combine.

    Same signature as `compute_experts_sm100` minus `in_kernel_gather`, which
    has no meaning when A is already expanded.
    """
    if row_weights is None:
        row_weights = layout.row_weights
    wgrad = None if grad_w13 is None and grad_w2 is None else (grad_w13, grad_w2, accumulate)
    return _ExpertsDeepSeekSm100.apply(x_epd, w13, w2, row_weights, layout, wgrad)
