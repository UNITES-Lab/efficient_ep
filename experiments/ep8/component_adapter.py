import torch
from hexa_moe import dispatch_infer_op, compute_infer_op, combine_infer_op
import hexa_moe.ops.dist_infer as ops
from hexa_moe.backend.kernels_infer_compute import infer_gate_silu, infer_up_weight
from partial_down import infer_down_partial
from hexa_moe.backend.kernels_infer_compute import infer_gate_silu_up_weight as original_fused


class Component:
    def __init__(self, group, variant="no_atomic"):
        self.group = group
        self.variant = variant

    def forward(self, x, ids, weights, gate, up, down, layout):
        h, i, w, e, ns, nd, m, nt = dispatch_infer_op(x, ids, weights, 256, layout, self.group)

        def partial(y, inter, dw, mapping):
            if len(inter) == 0:
                y.zero_()
                return
            parts = torch.empty(len(inter), y.shape[1], device=y.device, dtype=y.dtype)
            infer_down_partial(parts, inter, dw, mapping, len(y))
            token = mapping[:, 1:129].reshape(-1)
            epd = mapping[:, 129:].reshape(-1)
            local = mapping[:, 0].repeat_interleave(128)
            valid = (token >= 0) & (token < len(y)) & (epd >= 0) & (epd < len(inter))
            token = token[valid]
            epd = epd[valid]
            expert = e[local[valid].long()]
            slot = (i[token] == expert[:, None]).long().argmax(1)
            lookup = torch.full((len(y), 8), -1, device=y.device, dtype=torch.long)
            lookup[token, slot] = epd
            accum = torch.zeros_like(y, dtype=torch.float32)
            for k in range(8):
                index = lookup[:, k]
                accum += parts[index.clamp(min=0)].float() * (index >= 0)[:, None]
            y.copy_(accum.to(y.dtype))

        def unfused(out, hidden, gw, uw, mapping, tw):
            infer_gate_silu(out, hidden, gw, mapping)
            infer_up_weight(out, hidden, uw, mapping, tw)

        def gathered(out, hidden, gw, uw, mapping, tw):
            token = mapping[:, 1:129].reshape(-1)
            epd = mapping[:, 129:].reshape(-1)
            valid = (token >= 0) & (token < len(hidden)) & (epd >= 0) & (epd < len(out))
            expanded = torch.zeros(
                len(out), hidden.shape[1], device=hidden.device, dtype=hidden.dtype
            )
            expanded[epd[valid]] = hidden[token[valid]]
            remap = mapping.clone()
            remap[:, 1:129] = mapping[:, 129:]
            return original_fused(out, expanded, gw, uw, remap, tw)

        key = "infer_down" if self.variant == "no_atomic" else "infer_gate_silu_up_weight"
        old = getattr(ops, key)
        setattr(
            ops,
            key,
            partial
            if self.variant == "no_atomic"
            else gathered
            if self.variant == "gathered"
            else unfused,
        )
        try:
            z = compute_infer_op(h, i, w, gate, up, down, e, self.group)
        finally:
            setattr(ops, key, old)
        return combine_infer_op(z, i, w, ns, nd, m, nt, layout, self.group)


class NoAtomic(Component):
    def __init__(self, group):
        super().__init__(group, "no_atomic")


class Unfused(Component):
    def __init__(self, group):
        super().__init__(group, "unfused")


class Gathered(Component):
    def __init__(self, group):
        super().__init__(group, "gathered")


class CompactMetadata:
    def __init__(self, group):
        self.group = group

    def forward(self, x, ids, w, gate, up, down, layout):
        from compact_kernels_compute import infer_gate_silu_up_weight, infer_down
        from compact_kernels_metadata import dist_infer_build_metadata_compute

        h, i, s, e, ns, nd, m, nt = dispatch_infer_op(x, ids, w, 256, layout, self.group)
        counts = torch.zeros(len(e), device=x.device, dtype=torch.int64)
        ops.dist_infer_build_per_local_expert_workload(counts, i, e)
        cum = counts.cumsum(0)
        tiles = ((counts + 127) // 128).cumsum(0)
        M = int(cum[-1])
        T = int(tiles[-1])
        assert max(M * gate.shape[1], len(h) * h.shape[1]) < 2**31
        mapping = -torch.ones(T, 257, device=x.device, dtype=torch.int32)
        weights = torch.ones(T, 128, device=x.device, dtype=torch.float32)
        dist_infer_build_metadata_compute(mapping, weights, cum, tiles, i, s, e)
        intermediate = torch.zeros(M, gate.shape[1], device=x.device, dtype=x.dtype)
        out = torch.zeros_like(h)
        infer_gate_silu_up_weight(intermediate, h, gate, up, mapping, weights)
        infer_down(out, intermediate, down, mapping)
        return combine_infer_op(out, i, s, ns, nd, m, nt, layout, self.group)
