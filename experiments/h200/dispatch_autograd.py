"""DeepEP dispatch with an optional FP32 return of selected-score gradients."""

import torch
import torch.distributed as dist


def return_scores(handle, slot_grad, capacity, rows, k):
    """Map local aligned slots to [source, token, top-k position].

    The metadata convention comes from common/moe_ep2.check_dispatch_layout.
    Both expanded and layout-only dispatch store one slot per local selection.
    Nonlocal columns hold -1. Alignment padding has no source.
    """
    world = dist.get_world_size() if dist.is_initialized() else 1
    meta = handle.recv_src_metadata[:handle.num_recv_tokens]
    if meta.shape != (handle.num_recv_tokens, 2 + k) or rows > capacity:
        raise ValueError("Invalid DeepEP dispatch metadata or token capacity")
    slots = meta[:, 2:].long()
    r, col = torch.where(slots >= 0)
    by_source = slot_grad.new_zeros((world * capacity, k), dtype=torch.float32)
    by_source[meta[r, 0].long(), col] = slot_grad[slots[r, col]].float()
    if world == 1:
        return by_source[:rows]
    local = by_source.new_empty((capacity, k))
    dist.reduce_scatter_tensor(local, by_source)
    return local[:rows]


class Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scores, buf, box, kwargs, dx_expanded):
        recv_x, _, recv_w, handle, _ = buf.dispatch(x, topk_weights=scores, **kwargs)
        box.append(handle)
        ctx.buf, ctx.handle, ctx.dx_expanded = buf, handle, dx_expanded
        ctx.capacity = kwargs["num_max_tokens_per_rank"]
        ctx.rows, ctx.k = scores.shape
        if not ctx.needs_input_grad[1]:
            ctx.mark_non_differentiable(recv_w)
        return recv_x, recv_w

    @staticmethod
    def backward(ctx, grad, slot_grad):
        handle = ctx.handle
        handle.do_expand = ctx.dx_expanded
        try:
            back = ctx.buf.combine(grad.contiguous(), handle=handle)[0]
        finally:
            handle.do_expand = False
        scores = None
        if ctx.needs_input_grad[1]:
            scores = return_scores(handle, slot_grad, ctx.capacity, ctx.rows, ctx.k)
        return back, scores, None, None, None, None
