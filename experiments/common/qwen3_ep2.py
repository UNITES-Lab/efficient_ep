#!/usr/bin/env python3
"""2-way expert-parallel inference for Qwen3-30B-A3B, on DeepEP + DeepGEMM.

The model is the stock `transformers` Qwen3-MoE implementation; the only thing
replaced is `Qwen3MoeSparseMoeBlock`, whose 128 experts are sharded across the
ranks (64 each at EP2). Everything else -- embeddings, attention, the router,
the norms, the LM head -- is replicated, and each rank drives its own slice of
the batch, so attention is data-parallel and only the MoE is expert-parallel.
That is the layout production EP engines use, and it is why the ranks can hold
different sequences at the same time.

Per MoE layer, per rank:

    router (torch)  ->  DeepEP dispatch (expand layout, alignment-padded)
                    ->  DeepGEMM m-grouped nt GEMM   gate_up_proj
                    ->  SwiGLU (torch)
                    ->  DeepGEMM m-grouped nt GEMM   down_proj
                    ->  scale by router weight
                    ->  DeepEP combine

The checkpoint's fused expert weights are already in DeepGEMM's `b` layout for
`m_grouped_bf16_gemm_nt_contiguous`, so they are consumed as stored:

    gate_up_proj  [E_local, 2 * moe_intermediate, hidden]   -> b = [groups, N, K]
    down_proj     [E_local, hidden, moe_intermediate]       -> b = [groups, N, K]

and DeepEP's expand layout is already DeepGEMM's psum group layout, so the
dispatch output is consumed with no repacking.

Usage:
    ./run_qwen3.sh --prompt "..." --max-new-tokens 64
    ./run_qwen3.sh --verify            # check the EP path against plain torch
    ./run_qwen3.sh --bench             # prefill / decode timings
    python qwen3_ep2.py --reference    # single-GPU dense baseline (no torchrun)
"""

import argparse
import contextlib
import json
import os
import re
import time
import types
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

import deep_ep
import deep_gemm
from deep_gemm import swiglu_scale       # Hexa-MoE fused epilogue, now in DeepGEMM

try:
    from hexa_moe.ops.dist_infer import compute_infer_op, compute_infer_from_counts
    HAVE_HEXA = True
except Exception:                       # optional backend
    HAVE_HEXA = False

from transformers import AutoConfig, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeForCausalLM,
    Qwen3MoeRotaryEmbedding,
    Qwen3MoeTopKRouter,
)

DEFAULT_MODEL = 'models/Qwen3-30B-A3B'

def swiglu_interleave_rows(inter: int, granularity: int):
    """Target rows for the gate and up halves under DeepGEMM's fused epilogue.

    `fuse_swiglu=True` folds accumulator columns `j` and `j + block_n / 2`, so a
    CTA's N-tile has to hold a gate chunk and its matching up chunk. That means
    the stored weight is not `[gate; up]` but `[gate[0], up[0], gate[1], up[1], ...]`
    in blocks of `granularity` rows. Doing it at load time costs nothing at run time.
    """
    assert inter % granularity == 0, f'{inter} rows do not split into {granularity}-row blocks'
    gate_rows, up_rows = [], []
    for b in range(inter // granularity):
        base = 2 * b * granularity
        gate_rows.append(torch.arange(base, base + granularity))
        up_rows.append(torch.arange(base + granularity, base + 2 * granularity))
    return torch.cat(gate_rows), torch.cat(up_rows)


# `model.layers.<L>.mlp.experts.<E>.<proj>.weight` in the released checkpoint.
# NOTE: the backslashes here were doubled, which in a raw string makes the
# pattern `\\.` -- a literal backslash followed by any character -- so it matched
# nothing and the router's rows were never permuted. Invisible without
# `--expert-layout` (the branch is a no-op when `slot_of is None`) and fatal with
# it: the expert weights move to their new slots while `topk` keeps emitting the
# original expert ids. Perplexity 9.97 -> 5677 on Qwen3-30B-A3B.
GATE_KEY = re.compile(r'^model\.layers\.(\d+)\.mlp\.gate\.weight$')
EXPERT_KEY = re.compile(r'^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$')


# ---------------------------------------------------------------------------
# Shared expert-parallel context
# ---------------------------------------------------------------------------

class EPContext:
    """State every MoE layer shares: the DeepEP buffer and the group alignment.

    One `ElasticBuffer` serves all 48 layers -- it is sized by the largest
    number of tokens a single rank will ever hand to `dispatch` at once, which
    is the prefill batch, and decode steps simply use less of it.
    """

    def __init__(self, group: dist.ProcessGroup, config, max_tokens_per_rank: int,
                 alignment: int = 0, backend: str = 'deepgemm'):
        self.backend = backend
        self.group = group
        self.rank = group.rank()
        self.world_size = group.size()
        self.num_experts = config.num_experts
        self.num_local_experts = config.num_experts // self.world_size
        self.max_tokens_per_rank = max_tokens_per_rank

        # DeepGEMM's contiguous-layout alignment is what DeepEP must pad the
        # per-expert groups to, so that both libraries agree on where each
        # expert's rows start. 128 is what DeepGEMM calls theoretical -- the
        # value its SM90 kernel is happiest with -- but it is not a correctness
        # floor: 16 still computes exactly and pads 8x less, which matters a lot
        # at decode, where a group holds a handful of rows and is rounded up to
        # a full block. `--alignment` exposes the trade-off.
        self.alignment = alignment or deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
        deep_gemm.set_mk_alignment_for_contiguous_layout(self.alignment)

        self.buffer = deep_ep.ElasticBuffer(
            group,
            num_max_tokens_per_rank=max_tokens_per_rank,
            hidden=config.hidden_size,
            num_topk=config.num_experts_per_tok,
            explicitly_destroy=True,   # tear down before the process group dies
        )

        # Per-local-expert token counts, accumulated by `dispatch` itself.
        self.expert_load = torch.zeros(self.num_local_experts, dtype=torch.int32, device='cuda')
        self.reset_stats()

        # Set by `--verify`; makes every MoE layer also run the torch reference.
        self.verify = False
        self.diffs: List[Tuple[int, float, float]] = []

        # Set by `--record-routing`: activation counts V and co-activation
        # counts C per layer, the two priors Hexa-MoE's expert layout is built
        # from. Accumulated on the GPU, reduced across ranks at the end.
        self.fused_epilogue = False
        # DeepGEMM's in-kernel SwiGLU + router-weight epilogue (CUDA), which
        # replaces the separate `swiglu_scale` pass and halves the intermediate.
        self.fused_gemm_epilogue = False
        self.zero_buffers = False
        self.record = False
        self.prior_v: Dict[int, torch.Tensor] = {}
        self.prior_c: Dict[int, torch.Tensor] = {}
        # Raw routing samples, so CT can be evaluated exactly for any candidate
        # layout offline instead of approximated from pairwise counts.
        self.prior_samples: Dict[int, List[torch.Tensor]] = defaultdict(list)
        self.max_samples = 65536

        # Set by `--skip-moe`; the MoE returns zeros, so a decode step measures
        # only what the other 48 layers cost. Output is garbage, timings are not.
        self.skip_moe = False

        # Set by `--profile`; per-phase CUDA event pairs, summed at report time.
        self.profile = False
        self.events: Dict[str, List[Tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)

    @contextlib.contextmanager
    def phase(self, name: str):
        """Time one phase on the GPU, or do nothing at all when not profiling."""
        if not self.profile:
            yield
            return
        start, stop = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        yield
        stop.record()
        self.events[name].append((start, stop))

    def phase_totals(self) -> Dict[str, float]:
        torch.cuda.synchronize()
        return {k: sum(a.elapsed_time(b) for a, b in v) for k, v in self.events.items()}

    def reset_stats(self) -> None:
        self.expert_load.zero_()
        self.events = defaultdict(list)
        self.moe_calls = 0
        self.expanded_rows = 0     # rows the expert GEMMs actually chew through
        self.recv_tokens = 0       # distinct token replicas DeepEP actually moved

    def destroy(self) -> None:
        self.buffer.destroy()


# ---------------------------------------------------------------------------
# The expert-parallel MoE block
# ---------------------------------------------------------------------------

class Qwen3MoeSparseMoeBlockEP(nn.Module):
    """Drop-in replacement for `Qwen3MoeSparseMoeBlock` under expert parallelism.

    `self.gate` is the stock `Qwen3MoeTopKRouter`, kept both because the routing
    decision must be bit-identical on every rank that sees the same token and
    because `output_router_logits=True` still works through it. The expert
    weights keep HF's parameter names and shapes, just sliced to the local
    shard, so the checkpoint loads into them directly.
    """

    def __init__(self, config, ctx: EPContext, layer_idx: int = 0):
        super().__init__()
        self.gate = Qwen3MoeTopKRouter(config)
        self.ctx = ctx                       # plain attribute, not a submodule
        self.layer_idx = layer_idx

        self.num_experts = config.num_experts
        self.num_local_experts = ctx.num_local_experts
        self.expert_offset = ctx.rank * self.num_local_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size

        self._gate_view = self._up_view = self._local_experts = None
        self._ilv = None
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_local_experts, 2 * self.intermediate_size, self.hidden_size),
            requires_grad=False)
        self.down_proj = nn.Parameter(
            torch.empty(self.num_local_experts, self.hidden_size, self.intermediate_size),
            requires_grad=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        x = hidden_states.reshape(-1, hidden_dim)

        # Identical to the stock block: softmax over all 128 experts in FP32,
        # top-k, renormalise. The router is replicated, so this is exact.
        with self.ctx.phase('router'):
            _, topk_weights, topk_idx = self.gate(x)
            topk_idx = topk_idx.to(deep_ep.topk_idx_t).contiguous()
            topk_weights = topk_weights.float().contiguous()

        if self.ctx.record:
            self._record_priors(topk_idx)

        x = x.to(torch.bfloat16).contiguous()
        if self.ctx.skip_moe:              # diagnostic: cost of everything else
            return torch.zeros_like(hidden_states)
        moe = self._ep_moe_hexa if self.ctx.backend == 'hexa' else self._ep_moe
        out = moe(x, topk_idx, topk_weights)

        if self.ctx.verify:
            ref = self._reference_moe(x, topk_idx, topk_weights)
            self.ctx.diffs.append((len(self.ctx.diffs), calc_diff(out, ref), rel_l2(out, ref)))

        return out.view(batch_size, seq_len, hidden_dim)

    def _record_priors(self, topk_idx: torch.Tensor) -> None:
        """Accumulate this layer's activation and co-activation counts.

        `V[i]` counts how often expert `i` fires; `C[i, j]` how often `i` and
        `j` fire for the same token. The co-activation matrix is just
        `onehot^T @ onehot`, which is one small GEMM rather than a loop over
        token pairs.
        """
        ctx, e = self.ctx, self.num_experts
        hot = torch.zeros((topk_idx.size(0), e), device=topk_idx.device, dtype=torch.float32)
        hot.scatter_(1, topk_idx.clamp_min(0), (topk_idx >= 0).float())
        if self.layer_idx not in ctx.prior_v:
            ctx.prior_v[self.layer_idx] = torch.zeros(e, device=hot.device, dtype=torch.float64)
            ctx.prior_c[self.layer_idx] = torch.zeros((e, e), device=hot.device, dtype=torch.float64)
        ctx.prior_v[self.layer_idx] += hot.sum(0).double()
        ctx.prior_c[self.layer_idx] += (hot.T @ hot).double()

        kept = sum(t.size(0) for t in ctx.prior_samples[self.layer_idx])
        if kept < ctx.max_samples:
            ctx.prior_samples[self.layer_idx].append(
                topk_idx[:ctx.max_samples - kept].to(torch.int16).cpu())

    # -- the EP path -------------------------------------------------------

    def _ep_moe(self, x: torch.Tensor, topk_idx: torch.Tensor,
                topk_weights: torch.Tensor) -> torch.Tensor:
        ctx = self.ctx

        # `do_expand=True` emits one row per (token, chosen expert) pair, already
        # grouped by local expert and each group padded up to `alignment` --
        # which is exactly DeepGEMM's psum contiguous layout.
        with ctx.phase('dispatch'):
            recv_x, _, recv_topk_weights, handle, _ = ctx.buffer.dispatch(
                x,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                cumulative_local_expert_recv_stats=ctx.expert_load,
                num_experts=self.num_experts,
                num_max_tokens_per_rank=ctx.max_tokens_per_rank,
                expert_alignment=ctx.alignment,
                do_expand=True,
                do_zero_padding=True,
            )

        psum = handle.psum_num_recv_tokens_per_expert
        num_rows = recv_x.size(0)
        expected_m = max(1, num_rows // self.num_local_experts)

        # The alignment gaps are never written by the SM90 kernel, so they hold
        # whatever was in the buffer. That is fine here and `torch.empty` is
        # safe: every row of both GEMMs depends only on the same row of its
        # input, so garbage in a padding row stays in that padding row, and
        # `combine` reaches rows through the handle's metadata, which lists only
        # real (token, expert) pairs. (The synthetic *training* demo does need
        # zeroed padding -- its k-grouped wgrad reduces over the aligned spans.)
        # Zeroing both buffers cost 13.5% of the MoE's prefill time.
        alloc = torch.zeros if ctx.zero_buffers else torch.empty
        if ctx.fused_gemm_epilogue:
            # DeepGEMM folds SwiGLU and the router weight into the GEMM's own
            # epilogue, so the `[rows, 2 * inter]` tensor is never written and
            # there is no second pass over it.
            with ctx.phase('gemm_up'):
                act = torch.empty((num_rows, self.intermediate_size),
                                  dtype=torch.bfloat16, device=x.device)
                deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                    recv_x, self.gate_up_proj, act, psum,
                    use_psum_layout=True, expected_m_for_psum_layout=expected_m,
                    fuse_swiglu=True, swiglu_row_scale=recv_topk_weights)
        else:
          with ctx.phase('gemm_up'):
            gate_up = alloc((num_rows, 2 * self.intermediate_size),
                            dtype=torch.bfloat16, device=x.device)
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                recv_x, self.gate_up_proj, gate_up, psum,
                use_psum_layout=True, expected_m_for_psum_layout=expected_m)

          with ctx.phase('swiglu'):
            if ctx.fused_epilogue:
                # SwiGLU and the router weight in one pass, in registers. The
                # weight is applied to the intermediate rather than the output:
                # the down projection is linear, so this is exact, and it lets
                # the second GEMM write the tensor `combine` consumes directly.
                act = swiglu_scale(gate_up, recv_topk_weights)
            else:
                gate, up = gate_up.chunk(2, dim=-1)
                act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)

        with ctx.phase('gemm_down'):
            expert_out = alloc((num_rows, self.hidden_size),
                               dtype=torch.bfloat16, device=x.device)
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                act, self.down_proj, expert_out, psum,
                use_psum_layout=True, expected_m_for_psum_layout=expected_m)

        # Combine only sums each token's contributions back to its source rank;
        # it does not apply the router weights.
        with ctx.phase('combine'):
            if not (ctx.fused_epilogue or ctx.fused_gemm_epilogue):
                expert_out = (expert_out.float()
                              * recv_topk_weights.unsqueeze(-1)).to(torch.bfloat16)
            combined, _, _ = ctx.buffer.combine(expert_out, handle=handle)

        ctx.moe_calls += 1
        ctx.expanded_rows += num_rows
        ctx.recv_tokens += handle.num_recv_tokens
        return combined

    # -- the Hexa-MoE path -------------------------------------------------

    def _interleave_rows(self):
        if self._ilv is None:
            g, u = swiglu_interleave_rows(self.intermediate_size,
                                          deep_gemm.get_swiglu_interleave_granularity())
            self._ilv = (g.to(self.gate_up_proj.device), u.to(self.gate_up_proj.device))
        return self._ilv

    def _lazy_views(self):
        """Views onto the expert shard, built once, allocating nothing.

        Hexa-MoE's kernels want `gate` and `up` as separate `[E, inter, hidden]`
        operands while the checkpoint (and DeepGEMM) wants them fused as
        `[E, 2*inter, hidden]`. Slicing the fused parameter gives exactly those
        two operands with no copy: the Triton kernels take explicit strides, so
        a non-contiguous view is as good as a tensor. Built lazily because
        `to_empty()` replaces the parameter storage after `__init__`.
        """
        if self._gate_view is None:
            i = self.intermediate_size
            self._gate_view = self.gate_up_proj[:, :i, :]
            self._up_view = self.gate_up_proj[:, i:, :]
            # `dispatch(do_expand=False)` returns `recv_topk_idx` already
            # RANK-LOCAL -- range [0, num_local_experts), not global ids -- so
            # the set to match against is 0..E_local, not this rank's global
            # slice. Rank 0 cannot tell the difference (its local and global ids
            # coincide); rank 1 matches nothing and silently contributes zero,
            # which shows up as ~1/sqrt(2) relative error after combine.
            self._local_experts = torch.arange(
                self.num_local_experts, dtype=torch.int16,
                device=self.gate_up_proj.device)
        return self._gate_view, self._up_view, self._local_experts

    def _ep_moe_hexa(self, x: torch.Tensor, topk_idx: torch.Tensor,
                     topk_weights: torch.Tensor) -> torch.Tensor:
        """DeepEP for transport, Hexa-MoE's fused Triton kernels for compute.

        Nothing is materialised between the two. `do_expand=False` leaves the
        dispatch output in DeepEP's deduplicated form -- one row per (token,
        destination rank), which is precisely Hexa-MoE's SFD tensor -- and
        `recv_topk_idx` comes back as global expert ids with `-1` in the slots
        that belong to another rank, which is exactly what
        `compute_infer_op` expects. So there is no expansion, no alignment
        padding, and no expert-id remap tensor: the global -> local match
        happens inside the metadata kernel, and the SFD -> EPD gather happens
        inside the GEMM's HBM -> SRAM load.
        """
        ctx = self.ctx
        gate_w, up_w, local_experts = self._lazy_views()

        with ctx.phase('dispatch'):
            recv_x, recv_idx, recv_w, handle, _ = ctx.buffer.dispatch(
                x,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                cumulative_local_expert_recv_stats=ctx.expert_load,
                num_experts=self.num_experts,
                num_max_tokens_per_rank=ctx.max_tokens_per_rank,
                do_expand=False,
            )

        with ctx.phase('expert_compute'):
            # DeepEP already counted the tokens per local expert while laying
            # out the all-to-all, and hands the histogram back on the host.
            # Feeding it in skips a workload kernel, two cumsums and two syncs.
            out_sfd = compute_infer_from_counts(
                recv_x, recv_idx, recv_w, gate_w, up_w, self.down_proj,
                local_experts, handle.num_recv_tokens_per_expert_list)

        with ctx.phase('combine'):
            combined, _, _ = ctx.buffer.combine(out_sfd, handle=handle)

        ctx.moe_calls += 1
        ctx.expanded_rows += recv_x.size(0)      # SFD rows: no padding to count
        ctx.recv_tokens += handle.num_recv_tokens
        return combined

    # -- the reference path, for `--verify` --------------------------------

    def _reference_moe(self, x: torch.Tensor, topk_idx: torch.Tensor,
                       topk_weights: torch.Tensor) -> torch.Tensor:
        """The same MoE in plain PyTorch, still expert-parallel.

        Each rank can only evaluate the experts it owns, so the reference
        all-gathers every rank's tokens, applies its own 64 experts to all of
        them with ordinary dense matmuls, and all-reduces the result. No DeepEP
        and no DeepGEMM are involved, which is the point: it checks the
        dispatch/GEMM/combine pipeline against the textbook definition using
        only the weights this rank actually has.
        """
        ctx = self.ctx
        group, world = ctx.group, ctx.world_size

        # Ranks may hold different numbers of tokens; pad to the global max so
        # the all-gather is uniform, and mark the padding as routed nowhere.
        local_t = torch.tensor([x.size(0)], device='cuda', dtype=torch.long)
        max_t = local_t.clone()
        dist.all_reduce(max_t, op=dist.ReduceOp.MAX, group=group)
        pad = int(max_t.item()) - x.size(0)

        px = F.pad(x, (0, 0, 0, pad))
        pidx = F.pad(topk_idx, (0, 0, 0, pad), value=-1)
        pw = F.pad(topk_weights, (0, 0, 0, pad))

        all_x = torch.empty((world * px.size(0), px.size(1)), dtype=px.dtype, device='cuda')
        all_idx = torch.empty((world * pidx.size(0), pidx.size(1)), dtype=pidx.dtype, device='cuda')
        all_w = torch.empty((world * pw.size(0), pw.size(1)), dtype=pw.dtype, device='cuda')
        dist.all_gather_into_tensor(all_x, px.contiguous(), group=group)
        dist.all_gather_into_tensor(all_idx, pidx.contiguous(), group=group)
        dist.all_gather_into_tensor(all_w, pw.contiguous(), group=group)

        out = torch.zeros((all_x.size(0), self.hidden_size), dtype=torch.float32, device='cuda')
        for local_e in range(self.num_local_experts):
            token, slot = (all_idx == self.expert_offset + local_e).nonzero(as_tuple=True)
            if token.numel() == 0:
                continue
            xs = all_x.index_select(0, token)
            gu = F.linear(xs, self.gate_up_proj[local_e])
            if ctx.fused_gemm_epilogue:
                rows_g, rows_u = self._interleave_rows()
                gate, up = gu[:, rows_g], gu[:, rows_u]
            else:
                gate, up = gu.chunk(2, dim=-1)
            act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
            ys = F.linear(act, self.down_proj[local_e]).float()
            out.index_add_(0, token, ys * all_w[token, slot].unsqueeze(-1))

        dist.all_reduce(out, group=group)
        start = ctx.rank * px.size(0)
        return out[start:start + x.size(0)].to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Error metrics
# ---------------------------------------------------------------------------

def calc_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    """The relative cosine metric DeepEP and DeepGEMM test with."""
    a, b = a.double(), b.double()
    denom = (a * a).sum() + (b * b).sum()
    return (1 - 2 * (a * b).sum() / denom).item()


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    ref = b.norm().item()
    return ((a - b).norm().item() / ref) if ref > 0 else 0.0


# ---------------------------------------------------------------------------
# Model construction and checkpoint loading
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def default_dtype(dtype: torch.dtype):
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def build_model(config, ctx: Optional[EPContext]) -> Qwen3MoeForCausalLM:
    """Build the model on `meta`, then give it real (uninitialised) storage.

    Nothing is ever randomly initialised: every parameter is overwritten from
    the checkpoint, and the only buffers (`rotary_emb`) are recomputed from the
    config afterwards.
    """
    with torch.device('meta'), default_dtype(torch.bfloat16):
        model = Qwen3MoeForCausalLM(config)
        if ctx is not None:
            for i, layer in enumerate(model.model.layers):
                layer.mlp = Qwen3MoeSparseMoeBlockEP(config, ctx, layer_idx=i)

    model.to_empty(device='cuda')
    # `to_empty` leaves the non-persistent RoPE buffers as garbage; rebuild them.
    model.model.rotary_emb = Qwen3MoeRotaryEmbedding(config).to('cuda')
    return model.eval()


def load_checkpoint(model, config, model_path: str, ctx: Optional[EPContext], log,
                    layout: Optional[torch.Tensor] = None) -> None:
    """Stream the safetensors shards into the model, keeping only local experts.

    Reading is by shard so each file is opened once, and non-local expert
    tensors are never touched -- `safe_open` is lazy, so at EP2 each rank pulls
    roughly half the checkpoint off disk instead of all of it.
    """
    with open(os.path.join(model_path, 'model.safetensors.index.json')) as f:
        weight_map = json.load(f)['weight_map']

    by_shard: Dict[str, List[str]] = defaultdict(list)
    for key, shard in weight_map.items():
        by_shard[shard].append(key)

    params = dict(model.named_parameters())
    num_layers = config.num_hidden_layers
    inter = config.moe_intermediate_size
    # The dense reference keeps all the experts, in the stock `mlp.experts`
    # submodule; an EP rank keeps only its shard, on the block itself.
    lo = ctx.rank * ctx.num_local_experts if ctx is not None else 0
    hi = lo + ctx.num_local_experts if ctx is not None else config.num_experts

    # Hexa-MoE's expert layout, applied entirely at load time. `layout[L][e]` is
    # the slot global expert `e` occupies in layer `L`; DeepEP places slot `s` on
    # rank `s // num_local_experts`, so permuting here is all it takes to move an
    # expert to another rank. The router's weight rows are permuted to match, so
    # `topk` emits slot ids directly and the runtime path is untouched -- no
    # index remap kernel, no cost per token.
    slot_of = layout if layout is not None else None
    expert_at = None if slot_of is None else slot_of.argsort(dim=1)

    # Row layout of the fused gate/up parameter.
    if ctx is not None and ctx.fused_gemm_epilogue:
        gate_rows, up_rows = swiglu_interleave_rows(
            inter, deep_gemm.get_swiglu_interleave_granularity())
        gate_rows, up_rows = gate_rows.cuda(), up_rows.cuda()
    else:
        gate_rows = torch.arange(inter, device='cuda')
        up_rows = gate_rows + inter

    loaded_dense, loaded_expert = set(), 0
    t0 = time.time()
    for n, shard in enumerate(sorted(by_shard)):
        with safe_open(os.path.join(model_path, shard), framework='pt', device='cpu') as f:
            for key in by_shard[shard]:
                m = EXPERT_KEY.match(key)
                if m is not None:
                    layer_idx, expert, proj = int(m.group(1)), int(m.group(2)), m.group(3)
                    if layer_idx >= num_layers:
                        continue
                    slot = expert if slot_of is None else int(slot_of[layer_idx, expert])
                    if not (lo <= slot < hi):
                        continue
                    expert = slot            # index the shard by slot, not by id
                    mlp = model.model.layers[layer_idx].mlp
                    blk = mlp if ctx is not None else mlp.experts
                    t = f.get_tensor(key).to('cuda', torch.bfloat16, non_blocking=True)
                    # `data[e, rows].copy_(t)` would write into the temporary
                    # that advanced indexing produces; `index_copy_` is in place.
                    if proj == 'gate_proj':
                        blk.gate_up_proj.data[expert - lo].index_copy_(0, gate_rows, t)
                    elif proj == 'up_proj':
                        blk.gate_up_proj.data[expert - lo].index_copy_(0, up_rows, t)
                    else:
                        blk.down_proj.data[expert - lo].copy_(t)
                    loaded_expert += 1
                else:
                    param = params.get(key)
                    if param is None:            # a layer we truncated away
                        continue
                    t = f.get_tensor(key).to('cuda', torch.bfloat16, non_blocking=True)
                    g = GATE_KEY.match(key)
                    if g is not None and expert_at is not None:
                        # Row `s` of the router must score the expert now sitting
                        # in slot `s`, so permute the rows the same way.
                        t = t[expert_at[int(g.group(1))]]
                    param.data.copy_(t)
                    loaded_dense.add(key)
        log(f'    shard {n + 1}/{len(by_shard)}  ({time.time() - t0:5.1f}s)')

    missing = [k for k in params if k not in loaded_dense
               and not k.endswith(('gate_up_proj', 'down_proj'))]
    assert not missing, f'parameters never loaded from the checkpoint: {missing[:8]}'
    expected = num_layers * (hi - lo) * 3
    assert loaded_expert == expected, f'loaded {loaded_expert} expert tensors, expected {expected}'


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def load_prompts(args) -> List[str]:
    """Explicit `--prompt`s, or fixed-size chunks of a text file.

    Profiling a routing prior needs far more tokens than a couple of questions
    provide -- the co-activation matrix has `num_experts**2` cells to fill -- so
    `--prompt-file` chops a corpus into uniform chunks instead.
    """
    if args.prompt_file:
        text = open(args.prompt_file, encoding='utf-8', errors='ignore').read()
        n = args.prompt_chars
        chunks = [text[i:i + n] for i in range(0, len(text), n)]
        chunks = [c for c in chunks if len(c) == n]
        assert chunks, f'{args.prompt_file} is too short for {n}-char chunks'
        return chunks[:args.max_prompts]
    return args.prompt or DEFAULT_PROMPTS


def build_inputs(tokenizer, prompts: List[str], args) -> Tuple[torch.Tensor, torch.Tensor]:
    if not args.raw:
        texts = []
        for p in prompts:
            msgs = [{'role': 'user', 'content': p}]
            try:
                texts.append(tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True,
                    enable_thinking=args.think))
            except TypeError:      # template without the `enable_thinking` switch
                texts.append(tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True))
    else:
        texts = list(prompts)

    tokenizer.padding_side = 'left'
    enc = tokenizer(texts, return_tensors='pt', padding=True)
    return enc['input_ids'].cuda(), enc['attention_mask'].cuda()


def sample_next(logits: torch.Tensor, args, generator) -> torch.Tensor:
    if args.temperature <= 0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits.float() / args.temperature, dim=-1)
    if args.top_p < 1.0:
        ordered, index = probs.sort(dim=-1, descending=True)
        drop = (ordered.cumsum(dim=-1) - ordered) > args.top_p
        ordered[drop] = 0.0
        probs = torch.zeros_like(probs).scatter_(1, index, ordered)
        probs /= probs.sum(dim=-1, keepdim=True)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


@torch.inference_mode()
def generate(model, input_ids, attention_mask, args, ctx: Optional[EPContext],
             generator, steps: Optional[int] = None) -> Tuple[torch.Tensor, float, float]:
    """Greedy/sampled decoding, with every rank taking exactly the same number of steps.

    Lockstep is not a nicety here: `dispatch` and `combine` are collectives, so
    a rank that stopped early would hang the other one. Sequences that hit EOS
    keep being fed through the model and are trimmed when they are decoded.
    """
    cache = DynamicCache()
    torch.cuda.synchronize()
    t0 = time.time()
    out = model(input_ids=input_ids, attention_mask=attention_mask,
                past_key_values=cache, use_cache=True)
    torch.cuda.synchronize()
    prefill_s = time.time() - t0

    first_logits = out.logits[:, -1, :].float().clone()
    logits = out.logits[:, -1, :]
    generated = []
    steps = args.max_new_tokens if steps is None else steps
    # Profile the decode phase only: prefill and decode are completely different
    # shapes, and averaging them together hides both.
    if ctx is not None and args.profile:
        ctx.events = defaultdict(list)
        ctx.profile = True
    t0 = time.time()
    for _ in range(steps):
        nxt = sample_next(logits, args, generator)
        generated.append(nxt)
        attention_mask = torch.cat(
            [attention_mask, torch.ones_like(attention_mask[:, :1])], dim=1)
        out = model(input_ids=nxt.unsqueeze(-1), attention_mask=attention_mask,
                    past_key_values=cache, use_cache=True)
        logits = out.logits[:, -1, :]
    torch.cuda.synchronize()
    decode_s = time.time() - t0
    if ctx is not None:
        ctx.profile = False

    tokens = torch.stack(generated, dim=1) if generated else input_ids[:, :0]
    return tokens, first_logits, prefill_s, decode_s


def trim_at_eos(tokenizer, row: List[int]) -> List[int]:
    stops = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>')}
    for i, tid in enumerate(row):
        if tid in stops:
            return row[:i]
    return row


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

DEFAULT_PROMPTS = [
    'Give me a short introduction to large language models.',
    'In one paragraph, explain what expert parallelism is and why MoE models need it.',
]


def run_ep(args) -> None:
    rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    local_rank = int(os.environ.get('LOCAL_RANK', rank))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl', device_id=torch.device(f'cuda:{local_rank}'))
    group = dist.new_group(list(range(world_size)))

    def log(msg: str = '') -> None:
        if rank == 0:
            print(msg, flush=True)

    config = AutoConfig.from_pretrained(args.model)
    config._attn_implementation = args.attn
    if args.num_layers:
        config.num_hidden_layers = args.num_layers
    assert config.num_experts % world_size == 0, \
        f'{config.num_experts} experts do not divide {world_size} ranks'

    log(f'Qwen3-MoE EP{world_size} inference | {args.model}')
    log(f'  {config.num_hidden_layers} layers, hidden={config.hidden_size}, '
        f'{config.num_experts} experts (top-{config.num_experts_per_tok}), '
        f'moe_intermediate={config.moe_intermediate_size}')
    log(f'  MoE backend: {args.moe_backend}')
    log(f'  DeepEP {deep_ep.__version__}, DeepGEMM {deep_gemm.__version__}, '
        f'transformers {__import__("transformers").__version__}, attn={args.attn}')

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Each rank drives its own slice of the batch: attention is data-parallel,
    # only the MoE is expert-parallel.
    prompts = load_prompts(args)
    mine = prompts[rank::world_size] or [prompts[0]]
    input_ids, attention_mask = build_inputs(tokenizer, mine, args)

    # The DeepEP buffer is sized by the largest per-rank token count any rank
    # will dispatch at once, which is the prefill.
    need = torch.tensor([input_ids.numel()], device='cuda', dtype=torch.long)
    dist.all_reduce(need, op=dist.ReduceOp.MAX, group=group)
    max_tokens = max(args.max_tokens, int(need.item()))
    if args.bench:
        max_tokens = max(max_tokens, max(args.bench_batch) * args.bench_prompt_len)

    assert args.moe_backend != 'hexa' or HAVE_HEXA, \
        'hexa backend requested but `hexa_moe` did not import'
    ctx = EPContext(group, config, max_tokens, alignment=args.alignment,
                    backend=args.moe_backend)
    # These change the stored weight layout, so they must be fixed before the
    # checkpoint is read.
    ctx.skip_moe = args.skip_moe
    ctx.fused_epilogue = not args.no_fused_epilogue
    ctx.fused_gemm_epilogue = (not args.no_fused_gemm_epilogue) and args.moe_backend == 'deepgemm'
    log(f'  EP context: {ctx.num_local_experts} experts/rank, alignment={ctx.alignment}, '
        f'max {max_tokens} tokens/rank, buffer {ctx.buffer.num_bytes / 2**20:.0f} MiB')

    try:
        log('  building model...')
        model = build_model(config, ctx)
        layout = None
        if args.expert_layout:
            layout = torch.load(args.expert_layout, weights_only=False)['layout'].cuda()
            assert layout.shape[1] == config.num_experts, 'layout does not match num_experts'
            layout = layout[:config.num_hidden_layers]
            log(f'  expert layout: {args.expert_layout} {tuple(layout.shape)}')
        log('  loading checkpoint...')
        t0 = time.time()
        load_checkpoint(model, config, args.model, ctx, log, layout=layout)
        torch.cuda.synchronize()
        ctx.weight_bytes = torch.cuda.memory_allocated()
        log(f'  loaded in {time.time() - t0:.1f}s, '
            f'{ctx.weight_bytes / 2**30:.1f} GiB weights on each rank')

        ctx.skip_moe = args.skip_moe
        ctx.fused_epilogue = not args.no_fused_epilogue
        ctx.fused_gemm_epilogue = not args.no_fused_gemm_epilogue
        ctx.zero_buffers = args.zero_buffers
        ctx.record = bool(args.record_routing)
        if args.verify:
            ctx.verify = True
        generator = torch.Generator(device='cuda').manual_seed(args.seed + rank)
        if not args.no_warmup:
            # DeepGEMM JIT-compiles a kernel per GEMM shape, so the very first
            # prefill and the very first decode step pay for a compile that has
            # nothing to do with steady-state throughput. Burn them here.
            log('  warmup (JIT-compiling the expert GEMMs)...')
            generate(model, input_ids, attention_mask, args, ctx, generator, steps=1)
        ctx.reset_stats()
        torch.cuda.reset_peak_memory_stats()
        tokens, first_logits, prefill_s, decode_s = generate(
            model, input_ids, attention_mask, args, ctx, generator)
        ctx.verify = False

        report_verification(ctx, log)
        report_output(tokenizer, mine, tokens, rank, world_size, group, args)
        report_perf(ctx, config, input_ids, tokens, prefill_s, decode_s, group, log, args)
        if args.profile:
            report_profile(ctx, decode_s, args, log)
        if args.dump:
            dump_outputs(args.dump, mine, first_logits, tokens, group, rank, log)
        if args.record_routing:
            save_priors(args.record_routing, ctx, group, rank, log)

        if args.bench:
            run_bench(model, config, args, ctx, log)
    finally:
        ctx.destroy()
        dist.destroy_process_group()


def report_verification(ctx: EPContext, log) -> None:
    if not ctx.diffs:
        return
    worst_cos = max(d[1] for d in ctx.diffs)
    worst_l2 = max(d[2] for d in ctx.diffs)
    log(f'\n  verification over {len(ctx.diffs)} MoE calls '
        f'(DeepEP+DeepGEMM vs plain torch, same weights, same routing):')
    log(f'    worst calc_diff  {worst_cos:.3e}')
    log(f'    worst rel-L2     {worst_l2:.3e}')
    assert worst_cos < 1e-4, f'EP path disagrees with the reference: {worst_cos:.3e}'


def report_output(tokenizer, prompts, tokens, rank, world_size, group, args) -> None:
    rows = [trim_at_eos(tokenizer, row) for row in tokens.tolist()]
    texts = [tokenizer.decode(r, skip_special_tokens=True) for r in rows]
    payload = [None] * world_size
    dist.all_gather_object(payload, list(zip(prompts, texts)), group=group)
    if rank != 0:
        return
    print('\n' + '=' * 78, flush=True)
    for r, items in enumerate(payload):
        for prompt, text in items:
            print(f'[rank {r}] >>> {prompt}', flush=True)
            print(f'{text.strip()}\n', flush=True)
    print('=' * 78, flush=True)


def report_perf(ctx, config, input_ids, tokens, prefill_s, decode_s, group, log, args) -> None:
    n_prefill = torch.tensor([float(input_ids.numel())], device='cuda')
    dist.all_reduce(n_prefill, group=group)
    n_decode = torch.tensor([float(tokens.numel())], device='cuda')
    dist.all_reduce(n_decode, group=group)

    load = ctx.expert_load.float()
    total = load.sum()
    if args.verify:
        log('\n  performance: not reported under --verify -- the torch reference '
            'runs inside the timed loop. Re-run without it.')
        return
    log(f'\n  performance (world total):')
    log(f'    prefill  {int(n_prefill.item()):6d} tokens in {prefill_s * 1e3:7.1f} ms  '
        f'({n_prefill.item() / prefill_s:8.0f} tok/s)')
    if args.max_new_tokens:
        log(f'    decode   {int(n_decode.item()):6d} tokens in {decode_s * 1e3:7.1f} ms  '
            f'({n_decode.item() / decode_s:8.0f} tok/s, '
            f'{decode_s / args.max_new_tokens * 1e3:.1f} ms/step)')
    peak = torch.cuda.max_memory_allocated() - getattr(ctx, 'weight_bytes', 0)
    log(f'    peak activation memory (rank 0, on top of weights): {peak / 2**20:.0f} MiB')
    log(f'    {ctx.moe_calls} MoE layer calls, {ctx.expanded_rows} expanded GEMM rows on rank 0 '
        f'({ctx.expanded_rows / max(1, ctx.moe_calls):.0f}/call)')
    # `expert_load` counts (token, expert) pairs; `recv_tokens` counts the token
    # replicas that actually crossed the wire. Their ratio is how much dispatch
    # deduplicated: a token activating several experts on this rank is sent once.
    if ctx.recv_tokens > 0:
        log(f'    all-to-all: {ctx.recv_tokens} token replicas moved for '
            f'{int(total.item())} (token, expert) pairs '
            f'-> {total.item() / ctx.recv_tokens:.2f} experts per delivered replica')
    if total > 0:
        share = load / total
        log(f'    local expert load: max {share.max().item() * 100:.2f}%, '
            f'min {share.min().item() * 100:.2f}%, '
            f'ideal {100 / ctx.num_local_experts:.2f}% '
            f'(imbalance {share.max().item() * ctx.num_local_experts:.2f}x)')


def report_profile(ctx: EPContext, decode_s: float, args, log) -> None:
    """Where a decode step goes, on rank 0. `rest` is everything outside the MoE
    block: attention, the norms, the LM head, and the Python launch overhead of
    running 48 layers eagerly."""
    totals = ctx.phase_totals()
    if not totals:
        return
    steps = max(1, args.max_new_tokens)
    wall_ms = decode_s * 1e3
    # Count from the events, not `moe_calls`: the latter includes the prefill,
    # which is deliberately not profiled.
    layers = len(ctx.events['dispatch']) // steps
    log(f'\n  decode profile (rank 0, GPU time over {steps} steps, '
        f'{layers} MoE layers/step):')
    moe = 0.0
    for name, ms in sorted(totals.items(), key=lambda kv: -kv[1]):
        moe += ms
        log(f'    {name:12s} {ms / steps:7.3f} ms/step  ({ms / wall_ms * 100:5.1f}%)')
    log(f'    {"MoE total":12s} {moe / steps:7.3f} ms/step  ({moe / wall_ms * 100:5.1f}%)')
    log(f'    {"rest":12s} {(wall_ms - moe) / steps:7.3f} ms/step  '
        f'({(wall_ms - moe) / wall_ms * 100:5.1f}%)  attention, norms, lm_head, launch overhead')
    log('    (recording an event around each phase costs a few ms/step itself; '
        'cross-check with --skip-moe)')


@torch.inference_mode()
def run_bench(model, config, args, ctx: EPContext, log) -> None:
    """Throughput against per-rank batch size, on synthetic tokens.

    Batch size is the whole story for an EP decode. DeepEP's expand layout pads
    every non-empty expert group up to `alignment` (128) rows, so a single token
    picking 8 experts turns into ~8 * 128 rows of expert GEMM: at batch 1 the
    padding is ~99% of the work, and it is only amortised once each expert sees
    more than a padding block's worth of tokens. Everything outside the MoE --
    48 layers of eager attention -- is launch-bound at small batch too, and
    amortises the same way.
    """
    log(f'\n  batch sweep: {args.bench_prompt_len}-token prompts, '
        f'{args.bench_steps} decode steps, per-rank batch\n')
    log(f'    {"batch":>6s} {"prefill":>10s} {"pf tok/s":>10s} {"decode":>11s} '
        f'{"dec tok/s":>10s} {"rows/call":>10s} {"act MiB":>9s}')
    vocab = config.vocab_size
    for batch in args.bench_batch:
        tokens_per_rank = batch * args.bench_prompt_len
        if tokens_per_rank > ctx.max_tokens_per_rank:
            log(f'    {batch:6d}   skipped: needs {tokens_per_rank} tokens/rank, '
                f'buffer holds {ctx.max_tokens_per_rank} (raise --max-tokens)')
            continue
        gen = torch.Generator(device='cuda').manual_seed(args.seed)
        ids = torch.randint(0, vocab, (batch, args.bench_prompt_len),
                            generator=gen, device='cuda')
        mask = torch.ones_like(ids)

        generate(model, ids, mask, args, ctx, gen, steps=1)      # warm the shapes
        ctx.reset_stats()
        torch.cuda.reset_peak_memory_stats()
        _, _, prefill_s, decode_s = generate(model, ids, mask, args, ctx, gen,
                                             steps=args.bench_steps)

        world = ctx.world_size
        pf_tps = world * tokens_per_rank / prefill_s
        dec_tps = world * batch * args.bench_steps / decode_s
        rows = ctx.expanded_rows / max(1, ctx.moe_calls)
        peak = (torch.cuda.max_memory_allocated() - getattr(ctx, 'weight_bytes', 0)) / 2**20
        # Rows an unpadded layout would need: the world routes
        # `world * batch * top_k` (token, expert) pairs and they land evenly
        # across the `world` expert shards, so `batch * top_k` arrive here.
        useful = batch * config.num_experts_per_tok
        log(f'    {batch:6d} {prefill_s * 1e3:9.1f}ms {pf_tps:10.0f} '
            f'{decode_s / args.bench_steps * 1e3:10.2f}ms {dec_tps:10.0f} '
            f'{rows:10.0f} {peak:9.0f}')
    log('\n    rows/call = rows the expert GEMMs see; act MiB = peak activation '
        'memory above the weights')


def _fp32_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """The stock dense expert loop with the SwiGLU and the top-k sum in FP32.

    Shipped `Qwen3MoeExperts` keeps the whole expert in BF16, the sum over a
    token's 8 experts included. The EP path rounds once per GEMM and lets
    DeepEP's combine reduce in higher precision, so it is the *more* accurate of
    the two. Matching the rounding here is what separates "expert parallelism
    changed the answer" from "BF16 bookkeeping changed the answer".
    """
    out = torch.zeros(hidden_states.shape, dtype=torch.float32, device=hidden_states.device)
    mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
    for expert in torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero():
        e = expert[0]
        slot, token = torch.where(mask[e])
        gate, up = F.linear(hidden_states[token], self.gate_up_proj[e]).chunk(2, dim=-1)
        act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
        ys = F.linear(act, self.down_proj[e]).float()
        out.index_add_(0, token, ys * top_k_weights[token, slot, None].float())
    return out.to(hidden_states.dtype)


def save_priors(path: str, ctx: EPContext, group, rank: int, log) -> None:
    """Reduce the routing priors across ranks and save them.

    Every rank sees different tokens, so the counts are summed: the layout is a
    property of the model and the corpus, not of one rank's shard.
    """
    layers = sorted(ctx.prior_v)
    v = torch.stack([ctx.prior_v[i] for i in layers])
    c = torch.stack([ctx.prior_c[i] for i in layers])
    dist.all_reduce(v, group=group)
    dist.all_reduce(c, group=group)
    if rank != 0:
        return
    samples = torch.stack([torch.cat(ctx.prior_samples[i]) for i in layers])
    torch.save({'V': v.cpu(), 'C': c.cpu(), 'layers': layers, 'samples': samples}, path)
    log(f'  wrote routing priors to {path}: V{tuple(v.shape)} C{tuple(c.shape)} '
        f'samples{tuple(samples.shape)}')


def dump_outputs(path: str, prompts, first_logits, tokens, group, rank, log) -> None:
    """Save each prompt's first-token logits and greedy continuation.

    The last prefill position is the honest place to compare two
    implementations: it is one forward pass deep, before greedy decoding has had
    a chance to turn a rounding difference into a different word.
    """
    payload = [None] * (group.size() if group is not None else 1)
    mine = (list(prompts), first_logits.cpu(), tokens.cpu())
    if group is not None:
        dist.all_gather_object(payload, mine, group=group)
    else:
        payload = [mine]
    if rank != 0:
        return
    out = {'prompts': [], 'logits': [], 'tokens': []}
    for prompts_r, logits_r, tokens_r in payload:
        for i, prompt in enumerate(prompts_r):
            out['prompts'].append(prompt)
            out['logits'].append(logits_r[i])
            out['tokens'].append(tokens_r[i])
    out['logits'] = torch.stack(out['logits'])
    out['tokens'] = torch.stack(out['tokens'])
    torch.save(out, path)
    log(f'  wrote {path} ({len(out["prompts"])} prompts)')


@torch.inference_mode()
def run_reference(args) -> None:
    """Single-GPU dense baseline: the stock model, all 128 experts, no EP.

    ~57 GiB of BF16 weights, so this needs a whole 80 GiB card to itself. It
    answers a question `--verify` cannot: `--verify` shares this rank's router
    and weights with the reference, so it validates the dispatch/GEMM/combine
    pipeline but not the surrounding model. This shares nothing with the EP run
    but the checkpoint on disk.

    Prompts run one at a time, so no padding enters the comparison.
    """
    torch.cuda.set_device(0)
    config = AutoConfig.from_pretrained(args.model)
    config._attn_implementation = args.attn
    if args.num_layers:
        config.num_hidden_layers = args.num_layers

    print(f'dense reference on 1 GPU | {args.model}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = build_model(config, None)
    if args.ref_fp32:
        for layer in model.model.layers:
            layer.mlp.experts.forward = types.MethodType(_fp32_experts_forward,
                                                         layer.mlp.experts)
    t0 = time.time()
    load_checkpoint(model, config, args.model, None, lambda m: print(m, flush=True))
    torch.cuda.synchronize()
    print(f'  loaded in {time.time() - t0:.1f}s, '
          f'{torch.cuda.memory_allocated() / 2**30:.1f} GiB', flush=True)

    prompts = load_prompts(args)
    all_logits, all_tokens, prefill, decode = [], [], 0.0, 0.0
    print('\n' + '=' * 78, flush=True)
    for prompt in prompts:
        input_ids, attention_mask = build_inputs(tokenizer, [prompt], args)
        generator = torch.Generator(device='cuda').manual_seed(args.seed)
        if not args.no_warmup:
            generate(model, input_ids, attention_mask, args, None, generator, steps=1)
        tokens, first_logits, prefill_s, decode_s = generate(
            model, input_ids, attention_mask, args, None, generator)
        all_logits.append(first_logits[0].cpu())
        all_tokens.append(tokens[0].cpu())
        prefill += prefill_s
        decode += decode_s
        print(f'>>> {prompt}', flush=True)
        print(tokenizer.decode(trim_at_eos(tokenizer, tokens[0].tolist()),
                               skip_special_tokens=True).strip() + '\n', flush=True)
    print('=' * 78, flush=True)
    steps = max(1, args.max_new_tokens) * len(prompts)
    print(f'  prefill {prefill / len(prompts) * 1e3:.1f} ms/prompt, '
          f'decode {decode / steps * 1e3:.2f} ms/step', flush=True)

    if args.dump:
        torch.save({'prompts': list(prompts),
                    'logits': torch.stack(all_logits),
                    'tokens': torch.stack(all_tokens)}, args.dump)
        print(f'  wrote {args.dump}', flush=True)


def run_compare(path_a: str, path_b: str) -> None:
    """Compare two `--dump` files: EP2 against the dense baseline."""
    a, b = torch.load(path_a, weights_only=False), torch.load(path_b, weights_only=False)
    print(f'{path_a}  vs  {path_b}\n')
    for i, prompt in enumerate(a['prompts']):
        if prompt not in b['prompts']:
            print(f'  (skipping, not in both) {prompt[:60]}')
            continue
        j = b['prompts'].index(prompt)
        la, lb = a['logits'][i].float(), b['logits'][j].float()
        ta, tb = a['tokens'][i].tolist(), b['tokens'][j].tolist()
        n = min(len(ta), len(tb))
        first = next((k for k in range(n) if ta[k] != tb[k]), None)
        print(f'  >>> {prompt}')
        print(f'      first-token logits: calc_diff {calc_diff(la, lb):.3e}, '
              f'rel-L2 {rel_l2(la, lb):.3e}, max |delta| {(la - lb).abs().max():.4f}')
        print(f'      argmax agrees: {la.argmax().item() == lb.argmax().item()}   '
              f'top-5 agrees: {la.topk(5).indices.tolist() == lb.topk(5).indices.tolist()}')
        print(f'      greedy tokens identical for {n if first is None else first}/{n} steps'
              + ('' if first is None else f' (diverges at step {first})'))
        print()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default=DEFAULT_MODEL, help='local checkpoint directory')
    p.add_argument('--prompt', action='append', help='repeatable; prompts are dealt out to ranks')
    p.add_argument('--max-new-tokens', type=int, default=64)
    p.add_argument('--temperature', type=float, default=0.0, help='0 = greedy')
    p.add_argument('--top-p', type=float, default=0.95)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--raw', action='store_true', help='skip the chat template')
    p.add_argument('--think', action='store_true', help='let the model emit a <think> block')
    p.add_argument('--attn', default='sdpa', choices=['sdpa', 'eager', 'flash_attention_2'])
    p.add_argument('--num-layers', type=int, default=0, help='truncate the model, for smoke tests')
    p.add_argument('--prompt-file', help='corpus to chunk into prompts (for profiling)')
    p.add_argument('--prompt-chars', type=int, default=2000, help='chars per chunk')
    p.add_argument('--max-prompts', type=int, default=64)
    p.add_argument('--record-routing',
                   help='save per-layer activation/co-activation priors to this file')
    p.add_argument('--expert-layout',
                   help='apply a Hexa-MoE expert layout (from hexa_layout.py) at load time')
    p.add_argument('--zero-buffers', action='store_true',
                   help='zero the GEMM output buffers (needed for training, not inference)')
    p.add_argument('--no-fused-gemm-epilogue', action='store_true',
                   help="don't use DeepGEMM's in-kernel SwiGLU epilogue")
    p.add_argument('--no-fused-epilogue', action='store_true',
                   help='use the plain torch SwiGLU + scaling instead of the fused kernel')
    p.add_argument('--moe-backend', default='deepgemm', choices=['deepgemm', 'hexa'],
                   help='expert compute: DeepGEMM grouped GEMMs, or Hexa-MoE fused Triton')
    p.add_argument('--alignment', type=int, default=0,
                   help='expert-group alignment (default: DeepGEMM theoretical, 128; '
                        '16 is the smallest that still computes exactly)')
    p.add_argument('--max-tokens', type=int, default=0,
                   help='floor for the DeepEP buffer size, in tokens per rank')
    p.add_argument('--verify', action='store_true',
                   help='check every MoE layer against a plain-torch reference')
    p.add_argument('--profile', action='store_true',
                   help='break a decode step down by MoE phase')
    p.add_argument('--skip-moe', action='store_true',
                   help='diagnostic: stub the MoE out to time the rest of the model')
    p.add_argument('--bench', action='store_true',
                   help='sweep per-rank batch size on synthetic tokens')
    p.add_argument('--bench-batch', type=lambda v: [int(x) for x in v.split(',')],
                   default=[1, 2, 4, 8, 16, 32, 64, 128], help='batch sizes for --bench')
    p.add_argument('--bench-prompt-len', type=int, default=128)
    p.add_argument('--bench-steps', type=int, default=16)
    p.add_argument('--no-warmup', action='store_true',
                   help='report the first run, JIT compilation included')
    p.add_argument('--reference', action='store_true',
                   help='run the dense single-GPU baseline instead (no torchrun)')
    p.add_argument('--dump', help='save first-token logits and greedy tokens to this file')
    p.add_argument('--ref-fp32', action='store_true',
                   help='with --reference: round the dense experts the way the EP path does')
    p.add_argument('--compare', nargs=2, metavar=('A', 'B'),
                   help='compare two --dump files and exit')
    args = p.parse_args()

    if args.compare:
        run_compare(*args.compare)
    elif args.reference:
        run_reference(args)
    else:
        assert 'RANK' in os.environ, 'launch with run_qwen3.sh (torchrun), or pass --reference'
        run_ep(args)


if __name__ == '__main__':
    main()
