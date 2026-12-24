"""Matched SFD transport, conventional per-expert BF16 GEMMs and index_add.
A joint compute/reduction reference, not an isolated AtomicAdd ablation.
"""

import torch
from hexa_moe import dispatch_infer_op, combine_infer_op


class Materialized:
    def __init__(self, group):
        self.group = group

    def forward(self, x, ids, ws, gate, up, down, layout):
        h, i, w, e, ns, nd, m, nt = dispatch_infer_op(x, ids, ws, 256, layout, self.group)
        out = torch.zeros_like(h)
        for j, expert in enumerate(e.tolist()):
            tok, k = torch.where(i == expert)
            if len(tok):
                xx = h[tok]
                hidden = torch.nn.functional.silu(xx @ gate[j].T) * (xx @ up[j].T)
                yy = hidden @ down[j].T
                out.index_add_(0, tok, (yy.float() * w[tok, k, None]).to(h.dtype))
        return combine_infer_op(out, i, w, ns, nd, m, nt, layout, self.group)
