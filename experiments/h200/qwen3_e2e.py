#!/usr/bin/env python3
"""End-to-end Qwen3 prefill, decode and training on H200.

The model uses learned routing with a replicated router, attention layers,
embeddings, normalization and language-model head. Each rank processes
its own batch slice. Only the routed experts use expert parallelism.

Inference uses bench_h200.py. Training calls deepseek_sm90.py for the
expanded baseline and hexa_dg_sm90.py for Hexa. Both time forward and
backward passes with detached routing scores by default. Pass
--score-to-input to propagate selected-score gradients to the inputs.

Run python -m analysis.table07_plan to print the Table 7 launch commands.
"""
import argparse, contextlib, json, os, sys, time
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn as nn

import deep_ep
import deep_gemm

from fixed_routes import FixedRoutes
from dispatch_autograd import Dispatch
import qwen3_ep2 as Q
import bench_h200 as B
from deepseek_sm90 import build_expanded_layout, compute_experts_deepseek_sm90
from hexa_dg_sm90 import build_slot_layout, compute_experts_sm90

DATA = 'data/wikitext103.jsonl'

# The inference variants, and the `bench_h200.py` entry point each one is.
# Keeping the mapping explicit rather than reconstructing the dataflow here is
# the point: if a kernel changes, both files change together or neither does.
FWD = {
    'deepseek':      B.fwd_deepseek,
    'hexa-A':        B.fwd_hexa_a,
    'hexa-A-gather': B.fwd_hexa_a_gather,
    'hexa-D':        B.fwd_hexa_d,
    'hexa':          B.fwd_hexa,
    'hexa-gather':   B.fwd_hexa_gather,
    # Chosen per layer at runtime; see `pick_fwd`.
    'hexa-adaptive': None,
}

# The adaptive path selects the output layout per layer. Its threshold
# balances scatter-add cost against the traffic saved during combine.
ADAPTIVE_THRESHOLD = float(os.environ.get('HEXA_ADAPTIVE_THRESHOLD', '2.2'))
# Training goes through the autograd Functions, over the same (A source) x
# (D layout) grid; `scatter` and `a_expanded` are the two booleans.
TRAIN = {
    'deepseek':      None,
    'hexa-A':        dict(in_kernel_gather=False, scatter_d=False, a_expanded=False),
    'hexa-A-gather': dict(in_kernel_gather=True,  scatter_d=False, a_expanded=False),
    'hexa-D':        dict(in_kernel_gather=False, scatter_d=True,  a_expanded=True),
    'hexa':          dict(in_kernel_gather=False, scatter_d=True,  a_expanded=False),
    'hexa-gather':   dict(in_kernel_gather=True,  scatter_d=True,  a_expanded=False),
    'hexa-adaptive': dict(in_kernel_gather=True,  scatter_d=True,  a_expanded=False),
}


def device_limited(router_logits, num_topk, world, limit, norm_topk):
    """DeepSeek-V2/V3 style device-limited routing, applied to a real router.

    A token may be sent to at most `limit` ranks: the ranks with the highest
    affinity (max expert probability there) are kept and top-k is taken within
    them. Restricting the number of destination ranks limits communication
    for both dataflows.

    It changes what the model computes, so a run with this on is no longer the
    released checkpoint; `--task ppl` prices what that costs in quality.
    """
    p = torch.softmax(router_logits.float(), dim=-1)
    num_experts = p.size(1)
    assert num_experts % world == 0
    per_dev = num_experts // world
    assert limit * per_dev >= num_topk, \
        'not enough experts on the kept devices to fill top-k'
    by_dev = p.view(-1, world, per_dev)
    keep = by_dev.amax(-1).topk(limit, dim=-1).indices
    mask = torch.zeros(p.size(0), world, dtype=torch.bool, device=p.device)
    mask.scatter_(1, keep, True)
    p = (by_dev * mask.unsqueeze(-1)).reshape(-1, num_experts)
    tw, idx = torch.topk(p, num_topk, dim=-1)
    if norm_topk:
        tw = tw / tw.sum(-1, keepdim=True)
    return idx, tw


def pick_fwd(ctx, layer_idx, topk_idx, num_experts):
    """The forward for this layer, resolving `hexa-adaptive` on first use.

    The deduplication ratio is measured once per layer and the choice cached:
    reading it every step would need a device-to-host sync per layer, which on a
    launch-bound decode step costs more than the trade is worth. Routing
    statistics are a stable property of the workload, so one measurement stands.
    """
    if ctx.variant != 'hexa-adaptive':
        return FWD[ctx.variant]
    choice = ctx.adaptive_choice.get(layer_idx)
    if choice is None:
        per = num_experts // ctx.world_size
        dev = topk_idx.long() // per
        hit = torch.zeros((topk_idx.size(0), ctx.world_size), dtype=torch.bool,
                          device=dev.device)
        hit.scatter_(1, dev, True)
        ratio = topk_idx.size(1) / (hit.sum().item() / topk_idx.size(0))
        choice = ratio >= ADAPTIVE_THRESHOLD
        ctx.adaptive_choice[layer_idx] = choice
        ctx.adaptive_ratio[layer_idx] = ratio
    # Scatter into deduplicated output rows above the threshold.
    # Otherwise keep the output expanded and deduplicate only the input.
    return B.fwd_hexa_gather if choice else B.fwd_hexa_a_gather


def weights_ns(blk):
    """The `SimpleNamespace` `bench_h200.py`'s forward functions expect.

    Built once per layer. `local_w13` and `local_w13_il` are the same storage:
    the fused-SwiGLU row interleave is applied at load time
    (`fused_gemm_epilogue`), so a fused run has the interleaved layout in
    `gate_up_proj` and an unfused run has the checkpoint's. The two never
    coexist, which is why a run does one task.
    """
    return SimpleNamespace(
        num_experts=blk.num_experts, num_local_experts=blk.num_local_experts,
        hidden=blk.hidden_size, intermediate=blk.intermediate_size,
        local_w13=blk.gate_up_proj, local_w13_il=blk.gate_up_proj,
        local_w2=blk.down_proj, fuse_swiglu=blk.ctx.fused_gemm_epilogue)


class MoEBlockE2E(Q.Qwen3MoeSparseMoeBlockEP):
    """The stock block's interface; `bench_h200.py`'s expert compute inside.

    Subclasses the EP block so `load_checkpoint` -- which addresses parameters
    by name -- is unchanged, and so the router stays the stock
    `Qwen3MoeTopKRouter` and the routing decision is the checkpoint's.
    """

    def _weights(self):
        if getattr(self, '_w', None) is None:
            self._w = weights_ns(self)
        return self._w

    def forward(self, hidden_states):
        bsz, seq, hid = hidden_states.shape
        ctx = self.ctx
        x = hidden_states.reshape(-1, hid)
        router_logits, topk_weights, topk_idx = self.gate(x)
        if ctx.device_limit:
            topk_idx, topk_weights = device_limited(
                router_logits, self.gate.top_k, ctx.world_size, ctx.device_limit,
                getattr(self.gate, 'norm_topk_prob', True))
        topk_idx = topk_idx.to(deep_ep.topk_idx_t).contiguous()
        topk_weights = topk_weights.float().contiguous()
        if getattr(ctx, "fixed_routes", None) is not None:
            topk_idx, topk_weights = ctx.fixed_routes.select(self.layer_idx, topk_idx, topk_weights)
        x = x.to(torch.bfloat16).contiguous()

        if ctx.record_route:
            _record_route(ctx, topk_idx, self.num_experts, ctx.world_size)

        w = self._weights()
        if ctx.training_step:
            out = _moe_train(ctx, self, w, x, topk_idx, topk_weights)
        else:
            fwd = pick_fwd(ctx, self.layer_idx, topk_idx, self.num_experts)
            out = fwd(ctx.buffer, w, x, topk_idx, topk_weights,
                      ctx.max_tokens_per_rank, ctx.alignment)
        return out.view(bsz, seq, hid)


def _moe_train(ctx, blk, w, x, topk_idx, topk_weights):
    """One MoE layer's forward inside a training step, differentiable.

    Mirrors `bench_h200.py`'s `_hexa_train` / `train_deepseek`: `combine` and its
    adjoint `dispatch` each run in whichever mode the tensor crossing them is
    in, and with the A and D sides chosen independently those are not the same
    mode. The FP32 weight-gradient accumulators are the caller's, hoisted out of
    the step exactly as a real optimiser would.
    """
    cfg = TRAIN[ctx.variant]
    if ctx.variant == 'hexa-adaptive':
        # Same threshold, same cached decision, expressed as the (A source) x
        # (D layout) booleans the autograd path takes.
        scatter = ctx.adaptive_choice.get(blk.layer_idx)
        if scatter is None:
            per = blk.num_experts // ctx.world_size
            dev = topk_idx.long() // per
            hit = torch.zeros((topk_idx.size(0), ctx.world_size), dtype=torch.bool,
                              device=dev.device)
            hit.scatter_(1, dev, True)
            ratio = topk_idx.size(1) / (hit.sum().item() / topk_idx.size(0))
            scatter = ratio >= ADAPTIVE_THRESHOLD
            ctx.adaptive_choice[blk.layer_idx] = scatter
            ctx.adaptive_ratio[blk.layer_idx] = ratio
        cfg = dict(in_kernel_gather=True, scatter_d=bool(scatter), a_expanded=False)
    buf, ne = ctx.buffer, blk.num_experts
    gw13, gw2 = blk.grad_w13, blk.grad_w2
    box = []
    if not ctx.score_to_input:
        topk_weights = topk_weights.detach()
    elif not topk_weights.requires_grad:
        raise RuntimeError("The selected scores have no upstream gradient path")
    common = dict(topk_idx=topk_idx, num_experts=ne,
                  num_max_tokens_per_rank=ctx.max_tokens_per_rank,
                  expert_alignment=ctx.alignment)

    if cfg is None:                                   # the DeepSeek dataflow
        recv_x, recv_w = Dispatch.apply(
            x, topk_weights, buf, box, dict(common, do_expand=True, do_zero_padding=True), True)
        handle, = box
        L = build_expanded_layout(handle, recv_w, blk.num_local_experts, x.device)
        out = compute_experts_deepseek_sm90(recv_x, blk.gate_up_proj, blk.down_proj,
                                            L, grad_w13=gw13, grad_w2=gw2)
        return _CombineFn.apply(out, buf, handle, True, True, ne)

    ae, sc = cfg['a_expanded'], cfg['scatter_d']
    recv_x, recv_w = Dispatch.apply(
        x, topk_weights, buf, box, dict(common, layout_only=True, do_expand=ae,
                          do_zero_padding=ae), ae)
    handle, = box
    num_sfd = handle.num_recv_tokens if ae else recv_x.size(0)
    L = build_slot_layout(handle, recv_w, num_sfd, blk.num_local_experts, x.device)
    out = compute_experts_sm90(recv_x, blk.gate_up_proj, blk.down_proj, L,
                               grad_w13=gw13, grad_w2=gw2, **cfg)
    # Out is expanded exactly when D was left expanded; `dx` is expanded exactly
    # when A came in expanded.
    return _CombineFn.apply(out, buf, handle, not sc, ae, ne)


class _CombineFn(torch.autograd.Function):
    """`combine` as an autograd op, with its adjoint `dispatch`.

    `bench_h200.py` drives these by hand around `torch.autograd.backward`; in a
    real model they sit in the middle of 48 layers, so the mode flags have to
    travel with the graph. `out_expanded` and `dx_expanded` are the two modes,
    and they differ for `hexa-D` -- which sends a deduplicated activation
    forward and takes an expanded gradient back.
    """

    @staticmethod
    def forward(ctx_, out, buf, handle, out_expanded, dx_expanded, num_experts):
        handle.do_expand = out_expanded
        try:
            combined = buf.combine(out, handle=handle)[0]
        finally:
            handle.do_expand = False
        ctx_.buf, ctx_.handle = buf, handle
        ctx_.out_expanded, ctx_.dx_expanded = out_expanded, dx_expanded
        ctx_.num_experts = num_experts
        return combined

    @staticmethod
    def backward(ctx_, grad):
        handle = ctx_.handle
        handle.do_expand = ctx_.out_expanded
        try:
            d, _, _, _, _ = ctx_.buf.dispatch(
                grad.contiguous(), handle=handle, num_experts=ctx_.num_experts,
                do_expand=ctx_.out_expanded, do_zero_padding=ctx_.out_expanded)
        finally:
            handle.do_expand = ctx_.dx_expanded
        return d, None, None, None, None, None


def _record_route(ctx, topk_idx, num_experts, world):
    """Measured routing statistics: the deduplication ratio and expert load.

    Count destination ranks per token to capture layer-specific routing
    and expert co-activation in the loaded model.

    Also counts, per destination rank, how many rows each dataflow's dispatch
    actually delivers -- the two are different tensors and that is the whole
    design:

      EPD (`deepseek`)   one row per (token, expert) pair landing on the rank
      SFD (`hexa-*`)     one row per *token* with at least one expert there

    The coefficient of variation of those counts across ranks is the paper's
    workload-balance metric (Figs. 8 and 11), and it is not the same number for
    the two formats even though the routing is identical.

    **Budgeted.** Recording costs a scatter and two bincounts per layer, and the
    old version also forced a device sync with `.item()` every layer -- which on
    a host-bound decode step is not free. `ctx.route_budget` lets it run for
    exactly one full pass over the layers, inside the warmup, and then stop, so
    nothing is counted twice and the timed region is untouched.
    """
    if getattr(ctx, 'record_priors', False):
        _record_priors(ctx, topk_idx, num_experts)
    if ctx.route_budget <= 0:
        return
    ctx.route_budget -= 1
    per = num_experts // world
    dev = topk_idx.long() // per
    hit = torch.zeros((topk_idx.size(0), world), dtype=torch.bool, device=dev.device)
    hit.scatter_(1, dev, True)
    ctx.route_tokens += topk_idx.size(0)
    ctx.route_ranks_t += hit.sum()
    ctx.route_pairs += topk_idx.numel()
    ctx.disp_sfd += hit.sum(0).double()
    ctx.disp_epd += torch.bincount(dev.flatten(), minlength=world).double()
    ctx.expert_hist += torch.bincount(topk_idx.flatten().long(),
                                      minlength=num_experts).double()


def _record_priors(ctx, topk_idx, num_experts):
    """Activation counts `V`, co-activation counts `C`, and raw routing samples.

    Inputs for the layout builder in experiments/common/hexa_layout.py.
    Identical arithmetic to `qwen3_ep2.py::_record_priors` -- `C` is
    `onehot^T @ onehot`, one small GEMM rather than a loop over token pairs --
    but driven from the shared `_record_route` call site, so it works for the
    Qwen3-MoE and the Qwen3.5-family block without either of them changing.

    The layer index comes from a call counter: within a forward the blocks run
    in order, so `n % num_layers` is the layer. Routing does not depend on the
    variant, so one pass with any variant is the whole prior.
    """
    e = num_experts
    layer = ctx.prior_calls % ctx.num_layers
    ctx.prior_calls += 1
    hot = torch.zeros((topk_idx.size(0), e), device=topk_idx.device, dtype=torch.float32)
    hot.scatter_(1, topk_idx.clamp_min(0).long(), (topk_idx >= 0).float())
    if layer not in ctx.prior_v:
        ctx.prior_v[layer] = torch.zeros(e, device=hot.device, dtype=torch.float64)
        ctx.prior_c[layer] = torch.zeros((e, e), device=hot.device, dtype=torch.float64)
    ctx.prior_v[layer] += hot.sum(0).double()
    ctx.prior_c[layer] += (hot.T @ hot).double()
    kept = sum(t.size(0) for t in ctx.prior_samples[layer])
    if kept < ctx.max_samples:
        ctx.prior_samples[layer].append(
            topk_idx[:ctx.max_samples - kept].to(torch.int16).cpu())


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------

def load_batches(tokenizer, path, n_seq, seq_len, rank, world, seed=0):
    """`n_seq` sequences of exactly `seq_len` real tokens, disjoint per rank.

    Wikipedia articles, concatenated and chopped -- the standard LM packing, so
    a sequence is real running text rather than a padded prompt. Each rank takes
    a different slice, because under EP every rank drives its own batch and
    giving them the same tokens would make the routing artificially identical
    across ranks.
    """
    need = n_seq * seq_len * world
    ids, docs = [], 0
    with open(path, encoding='utf-8') as f:
        for line in f:
            ids.extend(tokenizer(json.loads(line)['text'],
                                 add_special_tokens=False)['input_ids'])
            docs += 1
            if len(ids) >= need + 8:
                break
    assert len(ids) >= need, f'{path} gave {len(ids)} tokens, need {need}'
    t = torch.tensor(ids[:need], dtype=torch.long)
    t = t.view(world, n_seq, seq_len)[rank].cuda()
    return t, docs


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

def timed(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def peak_mib(fn):
    """`(activation peak, total peak)` in MiB, both allocator-accounted.

    The first subtracts the resident baseline -- weights, FP32 gradient
    accumulators, the DeepEP buffer -- and is what isolates the dataflow; it is
    the column every earlier table in this tree reports. The second is the raw
    high-water mark, which is the paper's per-rank memory metric (its plots draw
    the checkpoint size as a reference line underneath it).
    """
    fn(); torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn(); torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return (peak - base) / 2 ** 20, peak / 2 ** 20


@torch.no_grad()
def task_prefill(model, ids, ctx, args):
    """Forward over the whole prompt, keeping only the last position's logits.

    `logits_to_keep=1` is what a serving engine does -- prefill exists to fill
    the KV cache and produce one next-token distribution -- and it is also what
    makes the measurement mean anything: the LM head over all 4096 positions is
    `4096 x 151936 x 2 B = 1187 MiB` of logits, which is larger than every
    activation in the 48 MoE layers put together and pins the peak to the same
    number for every variant.
    """
    def step():
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
    return (timed(step, args.iters, args.warmup), *peak_mib(step))


@torch.no_grad()
def task_decode(model, ids, ctx, args):
    """`batch` sequences per rank, one token each per step, with a KV cache.

    Prefill runs outside the timed region. Each of the `steps` decode
    iterations processes a single token per sequence at the given local batch.
    """
    # The cache class is the model's own -- Qwen3.5's hybrid layers need a
    # different one from Qwen3-MoE's, and letting the model build it keeps this
    # family-agnostic.
    def run():
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        cache, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
        for _ in range(args.steps):
            out = model(input_ids=nxt, use_cache=True, past_key_values=cache)
            nxt = out.logits[:, -1:].argmax(-1)
        return cache

    # One prefill + `steps` decodes; the reported number is per decode step,
    # with the prefill measured separately and subtracted.
    def prefill_only():
        model(input_ids=ids, use_cache=True, logits_to_keep=1)

    full = timed(run, args.iters, args.warmup)
    pre = timed(prefill_only, args.iters, args.warmup)
    return ((full - pre) / args.steps, *peak_mib(run))


def task_train(model, ids, ctx, args):
    """Forward + backward on real tokens, cross-entropy on the next token.

    The FP32 weight-gradient accumulators are allocated once and reused, which
    is what a real optimiser does and what makes the comparison like-for-like:
    with them inside the step they are 800+ MiB on both sides and drown the
    activation difference the design is about.

    Router parameters are frozen. With --score-to-input, the selected-score
    derivative is returned to the source tokens by a separate reduce-scatter.
    The default preserves the original detached-score microbenchmark. Both
    modes omit replicated gradient synchronization and optimizer updates.
    """
    labels = ids.clone()

    def step():
        model.zero_grad(set_to_none=True)
        out = model(input_ids=ids, labels=labels, use_cache=False)
        out.loss.backward()

    return (timed(step, args.iters, args.warmup), *peak_mib(step))


@torch.no_grad()
def task_ppl(model, ids, ctx, args):
    """Token-level perplexity on held-out real text -- the correctness gate.

    A dataflow that is subtly wrong shows up here long before it shows up in a
    timing, and unlike the synthetic `test_numerics.py` this exercises all 48
    layers, the real routing and the real weights.
    """
    tot, n = 0.0, 0
    for i in range(0, ids.size(0), args.ppl_batch):
        chunk = ids[i:i + args.ppl_batch]
        if ctx.fixed_routes is not None:
            ctx.fixed_routes.begin(i, chunk)
        out = model(input_ids=chunk, labels=chunk, use_cache=False)
        tot += out.loss.float().item() * chunk.numel()
        n += chunk.numel()
    if ctx.fixed_routes is not None:
        ctx.fixed_routes.finish(ctx.variant)
    return tot / n, n


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=Q.DEFAULT_MODEL)
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--task', default='prefill',
                    choices=['prefill', 'decode', 'train', 'ppl', 'priors'])
    ap.add_argument('--record-priors', default=None,
                    help="with `--task priors`, write the activation and "
                         "co-activation counts and raw routing samples that "
                         "`experiments/common/hexa_layout.py` builds an expert layout "
                         "from. Routing is variant-independent, so one pass "
                         "is the whole prior.")
    ap.add_argument('--variants', nargs='+', default=list(FWD))
    ap.add_argument('--tokens', type=int, default=4096,
                    help='tokens per rank per forward (prefill/train)')
    ap.add_argument('--seq-len', type=int, default=1024)
    ap.add_argument('--batch', type=int, default=32,
                    help='decode: sequences per rank, i.e. tokens per step')
    ap.add_argument('--prompt-len', type=int, default=128, help='decode prompt')
    ap.add_argument('--steps', type=int, default=32, help='decode steps')
    ap.add_argument('--iters', type=int, default=5)
    ap.add_argument('--warmup', type=int, default=2)
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--num-layers', type=int, default=0, help='truncate, for smoke tests')
    # Use --attn sdpa for the PyTorch attention comparison.
    ap.add_argument('--attn', default='flash_attention_3',
                    help='attention implementation: flash_attention_3, sdpa, eager')
    ap.add_argument('--score-to-input', action='store_true',
                    help='Train only. Include selected-score gradients through the frozen gate.')
    ap.add_argument('--fixed-routing', action='store_true',
                    help='PPL only. Capture the first variant and reuse its layer IDs and scores.')
    ap.add_argument('--ppl-batch', type=int, default=4)
    ap.add_argument('--ppl-seqs', type=int, default=8)
    ap.add_argument('--alignment', type=int, default=0)
    ap.add_argument('--no-shrink-alignment', action='store_true')
    ap.add_argument('--device-limit', type=int, default=0,
                    help='cap the ranks a token may be sent to (DeepSeek-V2/V3 '
                         'device-limited routing). Raises the deduplication '
                         'ratio to at most top-k/M for BOTH dataflows. Changes '
                         'what the model computes -- check --task ppl.')
    ap.add_argument('--json-pass', type=int, default=1,
                    help='pass number, recorded in the JSON ledger')
    ap.add_argument('--json', default=None,
                    help='append one JSON record per run, for aggregation')
    ap.add_argument('--expert-layout', default=None,
                    help="Hexa-MoE routing-prior expert layout (`experiments/common/"
                         "hexa_layout.py build`). Permutes which global expert "
                         "sits in which slot, so co-activated experts share a "
                         "rank; DeepEP places slot `s` on rank `s // per_rank`. "
                         "Applied at load time to the expert weights and to the "
                         "router's rows, so the runtime path is unchanged and it "
                         "costs nothing per token. **Shared**: both dataflows "
                         "get it, and it cuts all-to-all traffic for both.")
    args = ap.parse_args()
    if args.score_to_input and args.task != 'train':
        ap.error('--score-to-input requires --task train')
    if args.fixed_routing and (args.task != 'ppl' or len(set(args.variants)) < 2):
        ap.error('--fixed-routing requires --task ppl and at least two different variants')
    if args.task == 'ppl' and min(args.ppl_batch, args.ppl_seqs, args.seq_len - 1) < 1:
        ap.error('PPL requires positive chunk and sequence counts and at least two tokens')

    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world)
    dev = torch.device('cuda', rank)
    dist.all_reduce(torch.zeros(1, device=dev)); torch.cuda.synchronize()

    def log(m=''):
        if rank == 0:
            print(m, flush=True)

    from transformers import AutoConfig, AutoTokenizer
    raw = AutoConfig.from_pretrained(args.model)
    # The Qwen3.5/3.6 checkpoints are vision-language models; the MoE lives in
    # the text tower and that is the only part built here.
    config = getattr(raw, 'text_config', None) or raw
    family = getattr(config, 'model_type', '')
    if family.startswith('qwen3_5'):
        import qwen35_ep as M
    else:
        M = None
    if args.num_layers:
        config.num_hidden_layers = args.num_layers
    # Keep the attention implementation fixed across variants within a run.
    config._attn_implementation = args.attn
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # `bench_h200.py`'s forward functions size their intermediate buffers from
    # its module globals, which default to Qwen3-30B-A3B's shape. Point them at
    # this checkpoint's -- Qwen3.6-35B-A3B is hidden 2048 / inter **512**, and
    # taking the default silently builds a `[rows, 1536]` buffer for a
    # `[rows, 1024]` GEMM.
    B.HIDDEN, B.INTER = config.hidden_size, config.moe_intermediate_size
    B.TOPK = config.num_experts_per_tok

    training = args.task == 'train'
    # Only the forward paths fuse; the backward reads both halves of `gate_up`,
    # so a training run needs the checkpoint's row layout and an inference run
    # needs the interleaved one. They cannot coexist in one parameter, which is
    # why a run does one task.
    fused = not training

    # Shape the batch. Prefill and training are `tokens` per rank; decode is
    # `batch` sequences carrying one token each per step.
    if args.task in ('prefill', 'train', 'priors'):
        n_seq = max(1, args.tokens // args.seq_len)
        seq_len = args.seq_len
    elif args.task == 'decode':
        n_seq, seq_len = args.batch, args.prompt_len
    else:
        n_seq, seq_len = args.ppl_seqs, args.seq_len
    max_tok = max(n_seq * seq_len, args.tokens)

    layout = None
    if args.expert_layout:
        blob = torch.load(args.expert_layout, weights_only=False)
        layout = blob['layout']
        assert blob['ranks'] == world, \
            f"layout was built for EP{blob['ranks']}, running EP{world}"
        assert layout.shape[1] == config.num_experts, \
            f'layout has {layout.shape[1]} experts, model has {config.num_experts}'
        layout = layout[:config.num_hidden_layers]

    rows = []
    route = {}
    adaptive_seen = {}
    fixed = (FixedRoutes(config.num_hidden_layers, config.num_experts_per_tok)
             if args.fixed_routing else None)
    for variant in args.variants:
        # A fresh context and model per variant: the DeepEP buffer, the group
        # alignment and the parameter row layout are all per-run state, and
        # 57 GiB of weights is cheap to reload next to getting that wrong.
        ctx = Q.EPContext(dist.group.WORLD, config, max_tok, alignment=args.alignment)
        ctx.world_size = world
        ctx.fused_gemm_epilogue = fused
        ctx.variant = variant
        ctx.training_step = training
        ctx.score_to_input = args.score_to_input
        ctx.fixed_routes = fixed
        ctx.record_route = True
        # One full pass over the layers' worth of routing, taken during the
        # warmup; see `_record_route`.
        ctx.route_budget = config.num_hidden_layers
        ctx.device_limit = args.device_limit
        ctx.adaptive_choice, ctx.adaptive_ratio = {}, {}
        ctx.record_priors = args.task == 'priors'
        ctx.num_layers = config.num_hidden_layers
        ctx.prior_calls = 0
        ctx.route_tokens = ctx.route_pairs = 0
        ctx.route_ranks_t = torch.zeros((), dtype=torch.float64, device=dev)
        ctx.disp_sfd = torch.zeros(world, dtype=torch.float64, device=dev)
        ctx.disp_epd = torch.zeros(world, dtype=torch.float64, device=dev)
        ctx.expert_hist = torch.zeros(config.num_experts, dtype=torch.float64, device=dev)

        # Both variants share the group alignment. The k-grouped weight
        # gradient requires a multiple of 128 during training.
        rows_per_expert = max(1, world * (n_seq * seq_len if args.task != 'decode'
                                          else n_seq) * config.num_experts_per_tok
                              // config.num_experts)
        align = args.alignment or B.pick_alignment(
            rows_per_expert, task='train' if training else 'prefill', tune=False,
            shrink=not args.no_shrink_alignment)
        ctx.alignment = align
        deep_gemm.set_mk_alignment_for_contiguous_layout(align)

        if M is not None:
            model = M.build_model(config, ctx)
            M.load_checkpoint(model, config, args.model, ctx, layout=layout)
        else:
            orig = Q.Qwen3MoeSparseMoeBlockEP
            Q.Qwen3MoeSparseMoeBlockEP = MoEBlockE2E
            try:
                model = Q.build_model(config, ctx)
                Q.load_checkpoint(model, config, args.model, ctx,
                                  lambda *a, **k: None, layout=layout)
            finally:
                Q.Qwen3MoeSparseMoeBlockEP = orig

        for blk in (l.mlp for l in model.model.layers):
            blk._w = None
            blk.grad_w13 = blk.grad_w2 = None
        if training:
            model.train()
            for p in model.parameters():
                p.requires_grad_(True)
            for blk in (l.mlp for l in model.model.layers):
                # Expert weights take their gradient into a caller-owned FP32
                # accumulator instead of `.grad`, which is how a running sum
                # stays FP32 while the weights are BF16 -- and is what the
                # synthetic training rows measure.
                blk.gate_up_proj.requires_grad_(False)
                blk.down_proj.requires_grad_(False)
                for p in blk.gate.parameters():
                    p.requires_grad_(False)     # see `task_train`'s docstring
                blk.grad_w13 = torch.zeros_like(blk.gate_up_proj, dtype=torch.float32)
                blk.grad_w2 = torch.zeros_like(blk.down_proj, dtype=torch.float32)
        else:
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)

        ids, docs = load_batches(tokenizer, args.data, n_seq, seq_len, rank, world)
        if variant == args.variants[0]:
            log(f'{os.path.basename(args.model.rstrip(chr(47)))}, EP{world} on {torch.cuda.get_device_name(0)}, '
                f'{config.num_hidden_layers} layers, {config.num_experts} experts '
                f'(top-{config.num_experts_per_tok}), hidden {config.hidden_size} '
                f'inter {config.moe_intermediate_size}')
            log(f'{args.task}: {n_seq} x {seq_len} tokens/rank '
                f'({n_seq * seq_len * world} global), real text from '
                f'{os.path.basename(args.data)}, BLOCK_M {align}'
                + (', fused SwiGLU' if fused else '')
                + (', Hexa expert layout' if layout is not None else '')
                + (f', {args.steps} decode steps' if args.task == 'decode' else ''))
            log('')

        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        if args.task == 'priors':
            with torch.no_grad():
                for i in range(0, ids.size(0), args.ppl_batch):
                    model(input_ids=ids[i:i + args.ppl_batch], use_cache=False,
                          logits_to_keep=1)
            torch.cuda.synchronize()
            Q.save_priors(args.record_priors, ctx, dist.group.WORLD, rank, log)
            ctx.destroy(); del model, ctx
            torch.cuda.empty_cache(); dist.barrier()
            break
        if args.task == 'ppl':
            val, n = task_ppl(model, ids, ctx, args)
            t = torch.tensor([val], device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            rows.append((variant, t.item() / world, float('nan'),
                         float('nan'), float('nan')))
        else:
            fn = {'prefill': task_prefill, 'decode': task_decode,
                  'train': task_train}[args.task]
            best = None
            for _ in range(args.reps):
                ms, mib, tot = fn(model, ids, ctx, args)
                best = (ms, mib, tot) if best is None or ms < best[0] else best
            t = torch.tensor(list(best), device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)   # EP runs at the slowest rank
            # The paper's memory metric is the peak *averaged* over the EP ranks;
            # the max is what a provisioning decision needs. Both are reported.
            a = torch.tensor([best[2]], device=dev)
            dist.all_reduce(a, op=dist.ReduceOp.SUM)
            rows.append((variant, t[0].item(), t[1].item(), t[2].item(),
                         a.item() / world))

        if ctx.route_tokens:
            r = torch.tensor([float(ctx.route_tokens), 0.0, float(ctx.route_pairs)],
                             dtype=torch.float64, device=dev)
            r[1] = ctx.route_ranks_t
            dist.all_reduce(r, op=dist.ReduceOp.SUM)
            hist = ctx.expert_hist.clone(); dist.all_reduce(hist, op=dist.ReduceOp.SUM)
            # Summing over source ranks turns "rows this rank sends to rank j"
            # into "rows rank j receives", which is the quantity whose spread
            # across ranks the paper reports.
            sfd = ctx.disp_sfd.clone(); dist.all_reduce(sfd, op=dist.ReduceOp.SUM)
            epd = ctx.disp_epd.clone(); dist.all_reduce(epd, op=dist.ReduceOp.SUM)
            cv = lambda v: (v.std(unbiased=False) / v.mean()).item() if v.mean() > 0 else float('nan')
            # CV cannot tell "one rank high" from "one rank low", and it is the
            # *busiest* rank that sets both the straggler and the per-rank peak
            # allocation -- so record max/mean too.
            mx = lambda v: (v.max() / v.mean()).item() if v.mean() > 0 else float('nan')
            route[variant] = (r[1].item() / r[0].item(), r[2].item() / r[1].item(),
                              hist / hist.sum(), cv(sfd), cv(epd),
                              sfd.sum().item(), epd.sum().item(),
                              mx(sfd), mx(epd))

        if getattr(ctx, 'adaptive_ratio', None):
            adaptive_seen.update(ctx.adaptive_ratio)
        ctx.destroy()
        del model, ctx
        torch.cuda.empty_cache()
        dist.barrier()

    # ---- report ----
    if args.task == 'priors':
        dist.destroy_process_group()
        return

    log('')
    payload = dict(model=os.path.basename(args.model.rstrip('/')), task=args.task,
                   ep=world, data=os.path.basename(args.data), seq_len=seq_len,
                   n_seq=n_seq, tokens_per_rank=n_seq * seq_len,
                   layers=config.num_hidden_layers, alignment=align,
                   # The attention kernel is part of a row's identity: it does
                   # not touch the dataflow under test, but it sets how much of
                   # a step the MoE is, and therefore how much of the MoE-level
                   # difference survives to the model level. Rows written before
                   # this field existed are `sdpa`.
                   attn=args.attn,
                   **{'pass': args.json_pass}, rows=[])
    if args.task == 'train':
        payload.update(training_scope='forward_backward_only', optimizer_step=False,
                       router_frozen=True, score_to_input_gradient=args.score_to_input)
    elif args.task == 'prefill':
        payload['timing_scope'] = 'prefill_with_last_position_projection'
    if args.task == 'ppl':
        payload.update(routing='fixed' if fixed else 'live', device_limit=args.device_limit,
                       ppl_batch=args.ppl_batch)
        if fixed:
            traces = [None] * world
            dist.all_gather_object(traces, fixed.summary())
            payload['fixed_route_traces'] = traces
            log(f'Fixed routing from {fixed.reference}: {fixed.layers} layers, {world} ranks')
        import math
        log(f'{"variant":>16}{"loss":>10}{"perplexity":>13}{"vs first":>14}')
        log('-' * 55)
        base = rows[0][1]
        for name, loss, _, _, _ in rows:
            log(f'{name:>16}{loss:>10.4f}{math.exp(loss):>13.4f}'
                f'{loss - base:>+14.2e}')
            payload['rows'].append(dict(variant=name, loss=loss,
                                        ppl=math.exp(loss), d_loss=loss - base))
    else:
        unit = 'ms/step' if args.task == 'decode' else 'ms'
        # `samples/s` is the paper's throughput metric; a sample is one sequence,
        # so at decode -- one token per sequence per step -- it is not defined
        # and the column is dropped.
        log(f'{"variant":>16}{unit:>10}{"vs ds":>8}{"tok/s":>12}{"samp/s":>10}'
            f'{"act MiB":>10}{"saved":>8}{"peak GiB":>10}{"saved":>8}')
        log('-' * 84)
        ds_ms, ds_mib, ds_tot = rows[0][1], rows[0][2], rows[0][4]
        ntok = (n_seq if args.task == 'decode' else n_seq * seq_len) * world
        nsamp = n_seq * world
        for name, ms, mib, tot_max, tot_avg in rows:
            sps = float('nan') if args.task == 'decode' else nsamp / ms * 1e3
            log(f'{name:>16}{ms:>10.2f}{ds_ms / ms:>7.2f}x{ntok / ms * 1e3:>12.0f}'
                f'{sps:>10.1f}{mib:>10.0f}{ds_mib / max(mib, 1e-9):>7.2f}x'
                f'{tot_avg / 1024:>10.2f}{ds_tot / max(tot_avg, 1e-9):>7.2f}x')
            payload['rows'].append(dict(
                variant=name, ms=ms, speedup=ds_ms / ms, tok_s=ntok / ms * 1e3,
                samples_s=sps, act_mib=mib, act_saved=ds_mib / max(mib, 1e-9),
                peak_gib_avg=tot_avg / 1024, peak_gib_max=tot_max / 1024,
                peak_saved=ds_tot / max(tot_avg, 1e-9)))

    if adaptive_seen:
        rs = sorted(adaptive_seen.items())
        n_sc = sum(1 for _, r in rs if r >= ADAPTIVE_THRESHOLD)
        log('')
        log(f'  hexa-adaptive: {n_sc}/{len(rs)} layers chose the scatter '
            f'(ratio >= {ADAPTIVE_THRESHOLD}); per-layer ratio '
            f'{min(r for _, r in rs):.2f}-{max(r for _, r in rs):.2f}')

    if route:
        log('')
        (rk, pr, hist, cv_sfd, cv_epd, n_sfd, n_epd,
         mx_sfd, mx_epd) = route[args.variants[0]]
        top = hist.topk(1).values.item() * config.num_experts
        log(f'  measured routing: {rk:.3f} ranks/token, deduplication ratio '
            f'{config.num_experts_per_tok / rk:.2f} '
            f'({pr:.2f} experts per delivered token replica)')
        log(f'  expert load: busiest {top:.2f}x the mean, '
            f'{(hist > 0).sum().item()}/{config.num_experts} experts used')
        # Paper Figs. 8/11: the spread of delivered rows across EP ranks. The
        # deduplicating dispatch (SFD) and the expanded one (EPD) see different
        # spreads over identical routing, which is the point.
        log(f'  dispatched-row CV across ranks: EPD (deepseek) {cv_epd:.4f}, '
            f'SFD (hexa) {cv_sfd:.4f}')
        log(f'  busiest rank / mean: EPD {mx_epd:.4f}, SFD {mx_sfd:.4f}')
        log(f'  dispatched rows total: EPD {n_epd:.0f}, SFD {n_sfd:.0f} '
            f'({n_epd / max(n_sfd, 1e-9):.2f}x)')
        payload.update(dedup_ratio=config.num_experts_per_tok / rk,
                       ranks_per_token=rk, expert_imbalance=top,
                       cv_epd=cv_epd, cv_sfd=cv_sfd,
                       max_over_mean_epd=mx_epd, max_over_mean_sfd=mx_sfd,
                       rows_epd=n_epd, rows_sfd=n_sfd)

    if rank == 0 and args.json:
        with open(args.json, 'a') as f:
            f.write(json.dumps(payload) + '\n')

    if rank == 0:
        print('', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
