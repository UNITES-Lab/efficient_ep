"""Qwen3.5 BF16 native DeepEP 1.2.1 + DeepGEMM 2.1.1 adapter, inference."""

import torch, torch.distributed as dist


class NativeMoE:
    def __init__(self, group):
        import deep_ep, deep_gemm

        self.dg = deep_gemm
        self.buffer = deep_ep.Buffer(group, 1024**3, 0)
        self.group = group
        self.w13_cache = {}

    def pack(self, gate, up):
        fused = torch.cat([gate, up], dim=1).detach().contiguous()
        return fused[:, : gate.shape[1]], fused[:, gate.shape[1] :], fused

    def bind(self, gate, up, fused):
        self.w13_cache[(gate, up)] = fused

    def forward(self, x, ids, weights, gate, up, down, layout):
        # Semantic IDs -> storage IDs; all experts remain unique and no tokens drop.
        inv = torch.empty(layout.numel(), device=x.device, dtype=torch.int64)
        inv[layout.flatten().long()] = torch.arange(layout.numel(), device=x.device)
        mapped = inv[ids]
        npr, nrd, npe, mask, event = self.buffer.get_dispatch_layout(mapped, layout.numel())
        rx, ri, rw, counts, handle, event = self.buffer.dispatch(
            x,
            num_tokens_per_rank=npr,
            num_tokens_per_rdma_rank=nrd,
            is_token_in_rank=mask,
            num_tokens_per_expert=npe,
            topk_idx=mapped,
            topk_weights=weights,
        )
        # Production grouped BF16 GEMMs, with explicit permutation/padding charged to adapter.
        valid = ri >= 0
        tokens, k = torch.where(valid)
        experts = ri[tokens, k].long()
        order = experts.argsort(stable=True)
        tokens = tokens[order]
        k = k[order]
        experts = experts[order]
        counts = torch.bincount(experts, minlength=gate.shape[0])
        padded = (counts + 127) // 128 * 128
        offset = padded.cumsum(0) - padded
        start = counts.cumsum(0) - counts
        slot = torch.arange(len(tokens), device=x.device) - start[experts] + offset[experts]
        M = int(padded.sum())
        xx = torch.zeros(M, x.shape[1], device=x.device, dtype=x.dtype)
        xx[slot] = rx[tokens]
        mi = torch.full((M,), -1, device=x.device, dtype=torch.int32)
        mi[slot] = experts.int()
        cache_key = (gate, up)
        if cache_key not in self.w13_cache:
            self.w13_cache[cache_key] = torch.cat([gate, up], dim=1).contiguous()
        wg = self.w13_cache[cache_key]
        gu = torch.empty(M, wg.shape[1], device=x.device, dtype=x.dtype)
        self.dg.m_grouped_bf16_gemm_nt_contiguous(xx, wg, gu, mi)
        g, u = gu.chunk(2, dim=-1)
        act = (torch.nn.functional.silu(g) * u).contiguous()
        dy = torch.empty(M, x.shape[1], device=x.device, dtype=x.dtype)
        self.dg.m_grouped_bf16_gemm_nt_contiguous(act, down.contiguous(), dy, mi)
        result = torch.zeros_like(rx)
        result.index_add_(0, tokens, (dy[slot].float() * rw[tokens, k, None]).to(x.dtype))
        combined, _, event = self.buffer.combine(result, handle)
        return combined
