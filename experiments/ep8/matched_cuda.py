"""Build the per-layer buffers shared with ordered-return prefill."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

BF = torch.bfloat16
import types
from collections import Counter

MODES = ("fp32_return", "bf16_return", "fp32_router", "pre_down", "lanes")


def prepare(model, b):
    # A separate placement lookup from each tensor's actual global expert layout.
    b.prepared = {}
    b.subcalls = Counter()
    for layer in model.model.layers:
        m = layer.mlp
        e = m.experts
        L = m.expert_layout
        local = L[b.r].long().to(e.down_proj.device)
        p = torch.full((256,), -1, device=local.device, dtype=torch.long)
        p[local] = torch.arange(32, device=p.device)
        assert torch.equal(local[p[local]], local) and (p >= 0).sum() == 32
        combined = torch.cat([e.gate_proj, e.up_proj], 1)
        assert combined.dtype == e.down_proj.dtype == BF and combined.shape == (32, 1024, 2048)
        assert torch.equal(combined[:, :512], e.gate_proj) and torch.equal(
            combined[:, 512:], e.up_proj
        )
        b.prepared[L.data_ptr()] = (combined, e.down_proj, p, local)
    assert len(b.prepared) == 40
