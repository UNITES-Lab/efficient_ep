"""Auditable DeepEP + DeepGEMM BF16 autograd adapter (native H0).
Forward and input gradients use grouped DeepGEMM; weight gradients use cuBLAS
BF16 GEMMs, since this pinned version lacks grouped BF16 weight-grad API.
"""

import torch


class Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ids, w, buffer, E):
        nr, nd, ne, mask, _ = buffer.get_dispatch_layout(ids, E)
        rx, ri, rw, counts, handle, _ = buffer.dispatch(
            x,
            num_tokens_per_rank=nr,
            num_tokens_per_rdma_rank=nd,
            is_token_in_rank=mask,
            num_tokens_per_expert=ne,
            topk_idx=ids,
            topk_weights=w.float(),
        )
        ctx.buffer = buffer
        ctx.handle = handle
        ctx.rx_shape = rx.shape
        ctx.rw_shape = rw.shape
        ctx.dev = x.device
        ctx.wdtype = w.dtype
        return rx, ri, rw, handle

    @staticmethod
    def backward(ctx, dx, _ids, dw, _handle):
        if dx is None:
            dx = torch.zeros(ctx.rx_shape, device=ctx.dev, dtype=torch.bfloat16)
        if dw is None:
            dw = torch.zeros(ctx.rw_shape, device=ctx.dev, dtype=torch.float32)
        x, w, _ = ctx.buffer.combine(
            dx.contiguous(), ctx.handle, topk_weights=dw.float().contiguous()
        )
        return x, None, w.to(ctx.wdtype), None, None


class Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, handle, buffer):
        ctx.handle = handle
        ctx.buffer = buffer
        y, _, _ = buffer.combine(z, handle)
        return y

    @staticmethod
    def backward(ctx, dy):
        rx, *_ = ctx.buffer.dispatch(dy.contiguous(), handle=ctx.handle)
        return rx, None, None


class Grouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, mi, offsets, dg):
        y = torch.zeros(len(x), w.shape[1], device=x.device, dtype=x.dtype)
        dg.m_grouped_bf16_gemm_nt_contiguous(x.contiguous(), w.contiguous(), y, mi)
        ctx.save_for_backward(x, w, mi)
        ctx.offsets = offsets
        ctx.dg = dg
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, mi = ctx.saved_tensors
        dy = dy.contiguous()
        dx = torch.zeros_like(x)
        dw = torch.zeros_like(w)
        ctx.dg.m_grouped_bf16_gemm_nt_contiguous(dy, w.transpose(1, 2).contiguous(), dx, mi)
        for e, (lo, hi) in enumerate(zip(ctx.offsets, ctx.offsets[1:])):
            if hi > lo:
                dw[e] = dy[lo:hi].T @ x[lo:hi]
        return dx, dw, None, None, None


class NativeTrain:
    def __init__(self, group):
        import deep_ep, deep_gemm

        self.buffer = deep_ep.Buffer(group, 1024**3, 0)
        self.dg = deep_gemm

    def forward(self, x, ids, w, gate, up, down, layout):
        inv = torch.empty(layout.numel(), device=x.device, dtype=torch.int64)
        inv[layout.flatten().long()] = torch.arange(layout.numel(), device=x.device)
        rx, ri, rw, handle = Dispatch.apply(x, inv[ids], w, self.buffer, layout.numel())
        t, k = torch.where(ri >= 0)
        e = ri[t, k].long()
        order = e.argsort(stable=True)
        t, k, e = t[order], k[order], e[order]
        count = torch.bincount(e, minlength=len(gate))
        pad = (count + 127) // 128 * 128
        off = pad.cumsum(0) - pad
        start = count.cumsum(0) - count
        slot = torch.arange(len(t), device=x.device) - start[e] + off[e]
        M = int(pad.sum())
        offsets = [0] + pad.cumsum(0).cpu().tolist()
        xx = torch.zeros(M, x.shape[1], device=x.device, dtype=x.dtype)
        xx = xx.index_copy(0, slot, rx[t])
        mi = torch.full((M,), -1, device=x.device, dtype=torch.int32)
        mi[slot] = e.int()
        base = getattr(gate, "_base", None)
        shared = (
            base is not None
            and base is getattr(up, "_base", None)
            and tuple(base.shape) == (len(gate), 2 * gate.shape[1], gate.shape[2])
        )
        fused = base if shared else torch.cat([gate, up], 1)
        gu = Grouped.apply(xx, fused, mi, offsets, self.dg)
        g, u = gu.chunk(2, -1)
        act = torch.nn.functional.silu(g) * u
        yy = Grouped.apply(act, down, mi, offsets, self.dg)
        result = torch.zeros_like(rx).index_add(
            0, t, (yy[slot].float() * rw[t, k, None]).to(x.dtype)
        )
        return Combine.apply(result, handle, self.buffer)
