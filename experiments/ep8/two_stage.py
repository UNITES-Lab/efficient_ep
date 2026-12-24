"""Experimental EP8 NCCL hierarchical transport; four logical two-rank domains.
Expert selection unchanged. Group state is created once before steady-state timing.
"""

import torch, torch.distributed as dist


class Groups:
    def __init__(self):
        self.rank = dist.get_rank()
        assert dist.get_world_size() == 8
        self.domain = self.rank // 2
        self.leader = 2 * self.domain
        self.is_leader = self.rank % 2 == 0
        self.domains = [dist.new_group([2 * d, 2 * d + 1], backend="nccl") for d in range(4)]
        self.local = self.domains[self.domain]
        self.leaders = dist.new_group([0, 2, 4, 6], backend="nccl")


def gather_domain(x, g):
    out = [torch.empty_like(x) for _ in range(2)]
    dist.all_gather(out, x, group=g.local)
    return torch.cat(out)


def leader_exchange(x, send, g, recv=None):
    if recv is None:
        sc = torch.tensor(send, device=x.device, dtype=torch.int64)
        rc = torch.empty_like(sc)
        dist.all_to_all_single(rc, sc, group=g.leaders)
        recv = rc.cpu().tolist()
    y = torch.empty(sum(recv), x.shape[1], device=x.device, dtype=x.dtype)
    dist.all_to_all_single(y, x, output_split_sizes=recv, input_split_sizes=send, group=g.leaders)
    return y, recv


def broadcast_domain(x, g, width, device, dtype):
    n = torch.tensor(len(x) if g.is_leader else 0, device=device, dtype=torch.int64)
    dist.broadcast(n, src=g.leader, group=g.local)
    if not g.is_leader:
        x = torch.empty(int(n), width, device=device, dtype=dtype)
    dist.broadcast(x, src=g.leader, group=g.local)
    return x


def scatter_domain(x, N, g, width, device, dtype):
    out = torch.empty(N, width, device=device, dtype=dtype)
    pieces = [z.contiguous() for z in x.chunk(2)] if g.is_leader else None
    dist.scatter(out, scatter_list=pieces, src=g.leader, group=g.local)
    return out


class Context:
    pass


class Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ids, weights, layout, groups, precise_scores):
        g = groups
        c = Context()
        c.g = g
        c.N = len(x)
        c.H = x.shape[1]
        c.K = ids.shape[1]
        c.input_dtype = x.dtype
        c.score_dtype = weights.dtype
        c.precise_scores = precise_scores
        c.S = c.K * 2 if precise_scores else c.K
        score_storage = (
            weights.float().contiguous().view(torch.bfloat16)
            if precise_scores
            else weights.to(x.dtype)
        )
        fused = torch.cat([x, ids.to(x.dtype), score_storage], dim=-1)
        source = gather_domain(fused, g)
        if g.is_leader:
            all_ids = source[:, c.H : c.H + c.K].long()
            owner = torch.empty(256, device=x.device, dtype=torch.int64)
            owner[layout.flatten().long()] = torch.arange(8, device=x.device).repeat_interleave(32)
            domains = owner[all_ids] // 2
            selected = [torch.where((domains == d).any(1))[0] for d in range(4)]
            c.send = [len(a) for a in selected]
            c.pack_idx = torch.cat(selected)
            received, c.recv = leader_exchange(source[c.pack_idx].contiguous(), c.send, g)
        else:
            received = None
        received = broadcast_domain(received, g, c.H + c.K + c.S, x.device, x.dtype)
        all_ids = received[:, c.H : c.H + c.K].long()
        local = layout[g.rank].long()
        c.local_rows = torch.where((all_ids[:, :, None] == local.reshape(1, 1, -1)).any((1, 2)))[0]
        c.received_rows = len(received)
        chosen = received[c.local_rows]
        h = chosen[:, : c.H].contiguous()
        i = chosen[:, c.H : c.H + c.K].long().contiguous()
        packed_scores = chosen[:, c.H + c.K :].contiguous()
        w = packed_scores.view(torch.float32) if precise_scores else packed_scores.float()
        ctx.c = c
        return h, i, w, layout[g.rank], c

    @staticmethod
    def backward(ctx, grad_h, grad_i, grad_w, _local, _context):
        c = ctx.c
        g = c.g
        dev = c.local_rows.device
        if grad_h is None:
            grad_h = torch.zeros(len(c.local_rows), c.H, device=dev, dtype=c.input_dtype)
        if grad_w is None:
            grad_w = torch.zeros(len(c.local_rows), c.K, device=dev, dtype=c.input_dtype)
        agg = torch.zeros(c.received_rows, c.H + c.K, device=dev, dtype=c.input_dtype)
        agg.index_add_(0, c.local_rows, torch.cat([grad_h, grad_w.to(c.input_dtype)], -1))
        dist.reduce(agg, dst=g.leader, group=g.local)
        source = None
        if g.is_leader:
            returned, _ = leader_exchange(agg, c.recv, g, recv=c.send)
            source = torch.zeros(2 * c.N, c.H + c.K, device=dev, dtype=c.input_dtype)
            source.index_add_(0, c.pack_idx, returned)
        local = scatter_domain(source, c.N, g, c.H + c.K, dev, c.input_dtype)
        return (
            local[:, : c.H].contiguous(),
            None,
            local[:, c.H :].to(c.score_dtype).contiguous(),
            None,
            None,
            None,
        )


class Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, c):
        g = c.g
        agg = torch.zeros(c.received_rows, c.H, device=z.device, dtype=z.dtype)
        agg.index_add_(0, c.local_rows, z)
        dist.reduce(agg, dst=g.leader, group=g.local)
        source = None
        if g.is_leader:
            returned, _ = leader_exchange(agg, c.recv, g, recv=c.send)
            source = torch.zeros(2 * c.N, c.H, device=z.device, dtype=z.dtype)
            source.index_add_(0, c.pack_idx, returned)
        out = scatter_domain(source, c.N, g, c.H, z.device, z.dtype)
        ctx.c = c
        return out

    @staticmethod
    def backward(ctx, grad_out):
        c = ctx.c
        g = c.g
        source = gather_domain(grad_out.contiguous(), g)
        received = None
        if g.is_leader:
            received, _ = leader_exchange(source[c.pack_idx].contiguous(), c.send, g, recv=c.recv)
        received = broadcast_domain(received, g, c.H, grad_out.device, grad_out.dtype)
        return received[c.local_rows].contiguous(), None


class TwoStage:
    def __init__(self):
        self.groups = Groups()

    def dispatch(self, x, ids, weights, layout):
        return Dispatch.apply(
            x,
            ids,
            weights,
            layout,
            self.groups,
            not (torch.is_grad_enabled() and (x.requires_grad or weights.requires_grad)),
        )

    def combine(self, z, context):
        return Combine.apply(z, context)
