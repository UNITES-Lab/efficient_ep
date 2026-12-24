#!/usr/bin/env python3
"""Expert-parallel Qwen3.5/3.6-MoE (`qwen3_5_moe`), for `qwen3_e2e.py`.

The same three entry points `qwen3_ep2.py` provides for Qwen3-MoE --
`build_model`, `load_checkpoint`, and an EP replacement for the sparse block --
against a checkpoint that differs in four ways that matter:

1. **The expert weights are already fused 3-D tensors**,
   `experts.gate_up_proj [E, 2 * inter, hidden]` and
   `experts.down_proj [E, hidden, inter]`, which is exactly DeepGEMM's `b`
   layout for `m_grouped_bf16_gemm_nt_contiguous`. Qwen3-30B-A3B stores one
   2-D tensor per expert per projection and has to be assembled; here the local
   shard is a slice, so `safe_open().get_slice()[lo:hi]` pulls only this rank's
   experts off disk.
2. **A shared expert and sigmoid gate run on every token.** Both paths
   replicate this dense computation, reducing the fraction of total time
   spent on routed experts.
3. **Three quarters of the layers use linear attention** (`full_attention_interval
   = 4`, a Gated DeltaNet), which is cheaper than full attention and therefore
   moves the MoE's share of a step *up*.
4. **It is a vision-language model.** Only the text tower is built here
   (`Qwen3_5MoeForCausalLM`); `model.visual.*` and the MTP head are skipped, and
   the checkpoint's `model.language_model.` prefix maps onto the text model's
   `model.`.
"""
import json, os, re
from collections import defaultdict
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

import deep_ep
from deep_gemm import interleave_gate_up
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForCausalLM, Qwen3_5MoeMLP, Qwen3_5MoeTextRotaryEmbedding,
    Qwen3_5MoeTopKRouter,
)

import qwen3_ep2 as Q

DEFAULT_MODEL = 'models/Qwen3.6-35B-A3B'
EXPERT_KEY = re.compile(r'\.mlp\.experts\.(gate_up_proj|down_proj)$')


class _LocalExperts(nn.Module):
    """Just the two parameters, named as the checkpoint names them.

    A module rather than two attributes so `experts.gate_up_proj` resolves the
    way `load_checkpoint` addresses it.
    """

    def __init__(self, n_local, inter, hidden):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.empty(n_local, 2 * inter, hidden),
                                         requires_grad=False)
        self.down_proj = nn.Parameter(torch.empty(n_local, hidden, inter),
                                      requires_grad=False)


class Qwen35MoeSparseMoeBlockEP(nn.Module):
    """`Qwen3_5MoeSparseMoeBlock` with the routed experts under EP.

    The router, the shared expert and its gate are the stock modules and stay
    replicated: the routing decision has to be bit-identical on every rank that
    sees a token, and the shared expert is dense.
    """

    def __init__(self, config, ctx, layer_idx: int = 0):
        super().__init__()
        self.ctx = ctx
        self.layer_idx = layer_idx
        self.num_experts = config.num_experts
        self.num_local_experts = config.num_experts // ctx.world_size
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size

        self.gate = Qwen3_5MoeTopKRouter(config)
        self.experts = _LocalExperts(self.num_local_experts,
                                     self.intermediate_size, self.hidden_size)
        self.shared_expert = Qwen3_5MoeMLP(
            config, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)
        self._w = None
        self.grad_w13 = self.grad_w2 = None

    # `qwen3_e2e.py` addresses the expert parameters through these two names on
    # the block itself, as the Qwen3-MoE block does.
    @property
    def gate_up_proj(self):
        return self.experts.gate_up_proj

    @property
    def down_proj(self):
        return self.experts.down_proj

    def forward(self, hidden_states):
        import qwen3_e2e as E
        bsz, seq, hid = hidden_states.shape
        ctx = self.ctx
        x = hidden_states.reshape(-1, hid)

        shared = self.shared_expert(x)
        shared = F.sigmoid(self.shared_expert_gate(x)) * shared

        router_logits, topk_weights, topk_idx = self.gate(x)
        if getattr(ctx, 'device_limit', 0):
            topk_idx, topk_weights = E.device_limited(
                router_logits, self.gate.top_k, ctx.world_size, ctx.device_limit,
                getattr(self.gate, 'norm_topk_prob', True))
        topk_idx = topk_idx.to(deep_ep.topk_idx_t).contiguous()
        topk_weights = topk_weights.float().contiguous()
        if getattr(ctx, "fixed_routes", None) is not None:
            topk_idx, topk_weights = ctx.fixed_routes.select(self.layer_idx, topk_idx, topk_weights)
        xb = x.to(torch.bfloat16).contiguous()

        if ctx.record_route:
            E._record_route(ctx, topk_idx, self.num_experts, ctx.world_size)

        if self._w is None:
            self._w = E.weights_ns(self)
        if ctx.training_step:
            out = E._moe_train(ctx, self, self._w, xb, topk_idx, topk_weights)
        else:
            fwd = E.pick_fwd(ctx, self.layer_idx, topk_idx, self.num_experts)
            out = fwd(ctx.buffer, self._w, xb, topk_idx, topk_weights,
                      ctx.max_tokens_per_rank, ctx.alignment)
        return (out + shared).view(bsz, seq, hid)


def build_model(config, ctx):
    with torch.device('meta'), Q.default_dtype(torch.bfloat16):
        model = Qwen3_5MoeForCausalLM(config)
        if ctx is not None:
            for i, layer in enumerate(model.model.layers):
                layer.mlp = Qwen35MoeSparseMoeBlockEP(config, ctx, layer_idx=i)
    model.to_empty(device='cuda')
    # `to_empty` leaves non-persistent buffers (RoPE tables, and the Gated
    # DeltaNet's derived constants) as garbage; the rotary module is rebuilt and
    # everything else the linear attention needs is a real checkpoint tensor.
    model.model.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(config=config).to('cuda')
    return model


def load_checkpoint(model, config, model_path, ctx, log=None, layout=None):
    """Stream the shards, keeping only this rank's expert slice.

    The checkpoint is a VLM: text weights live under `model.language_model.` and
    the vision tower under `model.visual.`, which the text-only model does not
    have. The prefix is rewritten and the tower is skipped.

    **`layout`** is Hexa-MoE's routing-prior expert allocation, applied entirely
    at load time exactly as `qwen3_ep2.load_checkpoint` applies it: `layout[L,e]`
    is the slot global expert `e` occupies in layer `L`, and DeepEP places slot
    `s` on rank `s // num_local_experts`, so permuting here is all it takes to
    move an expert to another rank. The router's rows are permuted to match, so
    `topk` emits slot ids directly and the runtime path is byte-for-byte the one
    that was already there -- no index remap, no per-token cost.

    The one thing this loader has to do differently from Qwen3-MoE's: the expert
    weights here are single 3-D tensors and a rank's experts were a contiguous
    `[lo:hi]` slice. Under a permutation they are not contiguous any more, so
    the slice becomes a gather of `num_local_experts` rows.
    """
    with open(os.path.join(model_path, 'model.safetensors.index.json')) as f:
        weight_map = json.load(f)['weight_map']
    by_shard: Dict[str, List[str]] = defaultdict(list)
    for key, shard in weight_map.items():
        by_shard[shard].append(key)

    params = dict(model.named_parameters())
    fuse = getattr(ctx, 'fused_gemm_epilogue', False)
    n_local = config.num_experts // ctx.world_size
    lo, hi = ctx.rank * n_local, (ctx.rank + 1) * n_local
    num_layers = config.num_hidden_layers
    seen = 0
    # `expert_at[L, s]` is the global expert sitting in slot `s` of layer `L`.
    expert_at = None if layout is None else layout.argsort(dim=1).cpu()
    LAYER = re.compile(r'model\.layers\.(\d+)\.')

    for shard in sorted(by_shard):
        with safe_open(os.path.join(model_path, shard), framework='pt', device='cpu') as f:
            for key in by_shard[shard]:
                if key.startswith('model.visual.') or key.startswith('mtp'):
                    continue
                name = key.replace('model.language_model.', 'model.', 1)
                m = re.match(r'model\.layers\.(\d+)\.', name)
                if m is not None and int(m.group(1)) >= num_layers:
                    continue
                dst = params.get(name)
                if dst is None:
                    continue
                if EXPERT_KEY.search(name):
                    if expert_at is None:
                        # Only this rank's experts leave the file.
                        src = f.get_slice(key)[lo:hi]
                    else:
                        # This rank's slots hold non-contiguous global experts.
                        L = int(LAYER.match(name).group(1))
                        sl = f.get_slice(key)
                        src = torch.cat([sl[e:e + 1] for e in
                                         expert_at[L, lo:hi].tolist()], dim=0)
                    if fuse and name.endswith('gate_up_proj'):
                        # The fused-SwiGLU epilogue pairs accumulator columns
                        # `j` and `j + BLOCK_N / 2`, so the stored weight is not
                        # `[gate; up]` but the two halves interleaved in blocks
                        # of `get_swiglu_interleave_granularity()` rows. A
                        # one-time transform at load, exactly as
                        # `qwen3_ep2.load_checkpoint` does for Qwen3-MoE.
                        #
                        # **Forgetting it does not fail, it degrades**: every
                        # gate is multiplied by the wrong up, and the model
                        # still produces plausible text at a much worse
                        # perplexity (7.27 -> 709 on this checkpoint). There is
                        # no shape check that catches it, which is why the
                        # end-to-end perplexity gate exists.
                        src = interleave_gate_up(src)
                else:
                    src = f.get_tensor(key)
                    if expert_at is not None and name.endswith('.mlp.gate.weight'):
                        # Row `s` of the router must score the expert now in
                        # slot `s`.
                        L = int(LAYER.match(name).group(1))
                        src = src[expert_at[L]]
                dst.data.copy_(src.to(dst.dtype), non_blocking=False)
                seen += 1
    missing = [n for n in params if n not in ('lm_head.weight',) and seen == 0]
    assert seen > 0, 'nothing loaded -- check the key mapping'
    if log:
        log(f'loaded {seen} tensors on rank {ctx.rank}')
    return model
