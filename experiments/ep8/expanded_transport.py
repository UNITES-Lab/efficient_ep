"""Dropless expanded expert-pair NCCL transport for E7.
Same expert/weights, same Hexa compute kernels. Both network row representation
and compute operands change (joint ablation; not claimed transport-only).
"""

import torch, torch.distributed as dist


class Context:
    pass


class Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ids, w, layout, precise_scores):
        c = Context()
        c.N, c.H = x.shape
        c.K = ids.shape[1]
        c.dtype = x.dtype
        c.wdtype = w.dtype
        c.precise_scores = precise_scores
        owner = torch.empty(256, device=x.device, dtype=torch.int64)
        owner[layout.flatten().long()] = torch.arange(8, device=x.device).repeat_interleave(32)
        dest = owner[ids].flatten()
        c.order = dest.argsort(stable=True)
        c.tokens = c.order // c.K
        c.slots = c.order % c.K
        sc = torch.bincount(dest, minlength=8)
        rc = torch.empty_like(sc)
        dist.all_to_all_single(rc, sc)
        c.send = sc.cpu().tolist()
        c.recv = rc.cpu().tolist()
        scores = w.flatten()[c.order, None].contiguous()
        scores = scores.float().view(torch.bfloat16) if precise_scores else scores.to(x.dtype)
        fused = torch.cat(
            [x[c.tokens], ids.flatten()[c.order, None].to(x.dtype), scores], -1
        ).contiguous()
        rx = torch.empty(sum(c.recv), c.H + 1 + scores.shape[1], device=x.device, dtype=x.dtype)
        dist.all_to_all_single(rx, fused, output_split_sizes=c.recv, input_split_sizes=c.send)
        h = rx[:, : c.H].contiguous()
        i = torch.full((len(rx), c.K), -1, device=x.device, dtype=torch.int64)
        i[:, 0] = rx[:, c.H].long()
        ww = torch.zeros(len(rx), c.K, device=x.device, dtype=torch.float32)
        ww[:, 0] = (
            rx[:, c.H + 1 :].contiguous().view(torch.float32).flatten()
            if precise_scores
            else rx[:, c.H + 1].float()
        )
        ctx.c = c
        return h, i, ww, layout[dist.get_rank()], c

    @staticmethod
    def backward(ctx, dh, _ids, dw, _local, _context):
        c = ctx.c
        dev = c.order.device
        if dh is None:
            dh = torch.zeros(sum(c.recv), c.H, device=dev, dtype=c.dtype)
        if dw is None:
            dw = torch.zeros(sum(c.recv), c.K, device=dev, dtype=c.dtype)
        fused = torch.cat([dh, dw[:, 0:1].to(c.dtype)], -1).contiguous()
        back = torch.empty(c.N * c.K, c.H + 1, device=dev, dtype=c.dtype)
        dist.all_to_all_single(back, fused, output_split_sizes=c.send, input_split_sizes=c.recv)
        dx = torch.zeros(c.N, c.H, device=dev, dtype=c.dtype).index_add(0, c.tokens, back[:, : c.H])
        gw = torch.zeros(c.N, c.K, device=dev, dtype=c.wdtype)
        gw[c.tokens, c.slots] = back[:, c.H].to(c.wdtype)
        return dx, None, gw, None, None


class Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, c):
        back = torch.empty(c.N * c.K, c.H, device=z.device, dtype=z.dtype)
        dist.all_to_all_single(
            back, z.contiguous(), output_split_sizes=c.send, input_split_sizes=c.recv
        )
        ctx.c = c
        return torch.zeros(c.N, c.H, device=z.device, dtype=z.dtype).index_add(0, c.tokens, back)

    @staticmethod
    def backward(ctx, dy):
        c = ctx.c
        rx = torch.empty(sum(c.recv), c.H, device=dy.device, dtype=dy.dtype)
        dist.all_to_all_single(
            rx, dy[c.tokens].contiguous(), output_split_sizes=c.recv, input_split_sizes=c.send
        )
        return rx, None


class Expanded:
    def dispatch(self, x, ids, w, layout):
        return Dispatch.apply(
            x,
            ids,
            w,
            layout,
            not (torch.is_grad_enabled() and (x.requires_grad or w.requires_grad)),
        )

    def combine(self, z, c):
        return Combine.apply(z, c)
