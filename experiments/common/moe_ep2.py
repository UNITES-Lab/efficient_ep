"""
2-way expert-parallel (EP2) MoE demo on Hopper, built on DeepEP + DeepGEMM.

Forward (per rank, per layer):

    router -> DeepEP dispatch (expand layout) -> DeepGEMM grouped GEMM (up)
           -> SwiGLU -> DeepGEMM grouped GEMM (down) -> scale by top-k weight
           -> DeepEP combine -> output

Backward is the mirror image, and every kernel on it is also DeepEP / DeepGEMM:

    DeepEP dispatch (cached handle)        <- backward of combine
    DeepGEMM m-grouped `nn` GEMM  (dgrad)  \\ backward of the down GEMM
    DeepGEMM k-grouped `tn` GEMM  (wgrad)  /
    SwiGLU backward
    DeepGEMM m-grouped `nn` / k-grouped `tn`  (dgrad / wgrad of the up GEMM)
    DeepEP combine (carrying the top-k weight grads)  <- backward of dispatch

Everything is BF16 (weight gradients accumulate in FP32). The only PyTorch ops
on either critical path are the router top-k and the SwiGLU.

Correctness is checked against a dense single-GPU reference that every rank can
build locally, because all expert weights are generated from one shared seed.
The reference is differentiable, so `torch.autograd` supplies the gradient
reference too.

Run:
    ./run.sh                    # forward + backward checks
    ./run.sh --train 60         # a few Adam steps, loss should fall
"""

import argparse
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import deep_ep
import deep_gemm


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

class ExpertWeights:
    """All experts of one MoE layer, sliced so that each rank owns a contiguous shard.

    The full set is materialised on every rank from a single global seed: the
    shard is what the EP kernels actually use, the full set is only there so the
    reference implementation can run without any extra communication.

    Layout matches DeepGEMM's `m_grouped_bf16_gemm_nt_contiguous`, which wants
    `b` as `[num_groups, N, K]` with K (the reduction dim) minor:
        w13: [num_experts, 2 * intermediate, hidden]   (gate and up, concatenated)
        w2 : [num_experts, hidden, intermediate]

    The same bytes are also a valid `b` for the backward's
    `m_grouped_bf16_gemm_nn_contiguous`, which wants `[num_groups, K, N]` with N
    minor -- see `moe_backward` for why that works out.

    An FP32 copy of the full set is kept as well. It is not used by the EP path;
    it is the leaf the reference differentiates with respect to, so that
    `.grad` comes back in FP32 and is comparable to DeepGEMM's FP32 wgrad.
    """

    def __init__(self, num_experts: int, hidden: int, intermediate: int,
                 rank: int, world_size: int, seed: int = 1234):
        assert num_experts % world_size == 0
        self.num_experts = num_experts
        self.hidden = hidden
        self.intermediate = intermediate
        self.num_local_experts = num_experts // world_size
        self.local_expert_offset = rank * self.num_local_experts

        # Identical on every rank -> the reference needs no all-gather.
        gen = torch.Generator(device='cuda').manual_seed(seed)
        scale = hidden ** -0.5
        self.w13_fp32 = torch.randn((num_experts, 2 * intermediate, hidden), generator=gen,
                                    device='cuda', dtype=torch.float32) * scale
        self.w2_fp32 = torch.randn((num_experts, hidden, intermediate), generator=gen,
                                   device='cuda', dtype=torch.float32) * scale
        self.w13 = self.w13_fp32.to(torch.bfloat16)
        self.w2 = self.w2_fp32.to(torch.bfloat16)

        lo = self.local_expert_offset
        hi = lo + self.num_local_experts
        # The trainable shard. Bit-identical to the reference's `w13_fp32.to(bf16)`.
        self.local_w13 = self.w13[lo:hi].contiguous().requires_grad_()
        self.local_w2 = self.w2[lo:hi].contiguous().requires_grad_()

    def local_slice(self) -> slice:
        return slice(self.local_expert_offset,
                     self.local_expert_offset + self.num_local_experts)


def swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """SwiGLU over a `[m, 2 * intermediate]` tensor holding gate and up side by side."""
    gate, up = gate_up.chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate.float()) * up.float()).to(torch.bfloat16)


def swiglu_backward(gate_up: torch.Tensor, d_hidden: torch.Tensor) -> torch.Tensor:
    """Gradient of `swiglu` w.r.t. its `[m, 2 * intermediate]` input.

    With `h = silu(g) * u` and `silu(g) = g * sigmoid(g)`:
        dg = dh * u * silu'(g),   silu'(g) = sigmoid(g) + silu(g) * (1 - sigmoid(g))
        du = dh * silu(g)

    Both are zero wherever `dh` is zero, so the alignment padding rows stay zero
    -- which is what makes the k-grouped wgrad below sound.

    This is `deep_gemm.swiglu_backward`, one pass in registers. Spelled out in
    torch it allocates about ten FP32 `[m, intermediate]` temporaries and was
    **75.7% of the whole dgrad chain**, against 8.8% for the GEMM feeding it;
    the fused kernel is 13.9x faster and takes the chain from 6.46 ms to 1.92 ms
    at Qwen3-30B-A3B expert shapes. `EP_TORCH_SWIGLU_BWD=1` restores the torch
    spelling for comparison.
    """
    if os.environ.get('EP_TORCH_SWIGLU_BWD'):
        gate, up = gate_up.chunk(2, dim=-1)
        g, u, dh = gate.float(), up.float(), d_hidden.float()
        sig = torch.sigmoid(g)
        silu = g * sig
        return torch.cat((dh * u * (sig + silu * (1.0 - sig)), dh * silu),
                         dim=-1).to(torch.bfloat16)
    return deep_gemm.swiglu_backward(gate_up, d_hidden.contiguous())


def make_drop_mask(shape: Tuple[int, ...], drop_ratio: float,
                   generator: torch.Generator) -> Optional[torch.Tensor]:
    """Pick the (token, slot) pairs that will be routed nowhere, or `None`."""
    if drop_ratio <= 0:
        return None
    return torch.rand(shape, generator=generator, device='cuda') < drop_ratio


def route(logits: torch.Tensor, num_topk: int,
          drop_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Standard softmax router with re-normalised top-k weights.

    Differentiable w.r.t. `logits`. `drop_mask` marks (token, slot) pairs as
    `-1`, DeepEP's "no expert" sentinel, which is how a real model expresses a
    dropped token; the mask is passed in rather than sampled here so that two
    independent autograd graphs can be built over the identical routing.
    """
    probs = torch.softmax(logits.float(), dim=-1)
    topk_weights, topk_idx = torch.topk(probs, num_topk, dim=-1, sorted=False)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_idx = topk_idx.to(deep_ep.topk_idx_t)
    if drop_mask is not None:
        topk_idx = topk_idx.masked_fill(drop_mask, -1)
        topk_weights = topk_weights.masked_fill(drop_mask, 0.0)
    return topk_idx, topk_weights.contiguous()


# ---------------------------------------------------------------------------
# The psum group layout, and how the two GEMM families read it
# ---------------------------------------------------------------------------

def psum_group_bounds(psum: torch.Tensor, alignment: int) -> List[int]:
    """Aligned group boundaries of DeepEP's expand layout.

    DeepEP hands out `psum[i] = align(psum[i-1]) + (real rows of expert i)`, so
    expert `i` really occupies `[align(psum[i-1]), psum[i])` and the gap up to
    `align(psum[i])` is padding. The *aligned* boundaries are
    `[0, align(psum[0]), align(psum[1]), ...]`, and every span between two of
    them is a multiple of `alignment` by construction.
    """
    bounds = [0]
    for end in psum.tolist():
        bounds.append(-(-end // alignment) * alignment)
    return bounds


def aligned_group_ks(bounds: List[int]) -> List[int]:
    """Per-expert row counts over the aligned spans, for the k-grouped GEMM.

    SM90's k-grouped BF16 kernel requires a 128-aligned `k` per group, which the
    real (unaligned) expert row counts are not. Reducing over the aligned span
    instead is exactly equivalent *because the padding rows are zero*, so they
    contribute nothing to the sum -- `check_zero_padding` asserts that premise.
    """
    return [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)]


# ---------------------------------------------------------------------------
# Forward
# ---------------------------------------------------------------------------

def moe_forward(buffer: deep_ep.ElasticBuffer,
                weights: ExpertWeights,
                x: torch.Tensor,
                topk_idx: torch.Tensor,
                topk_weights: torch.Tensor,
                num_max_tokens_per_rank: int,
                alignment: int) -> Tuple[torch.Tensor, Dict]:
    """One expert-parallel MoE layer: dispatch -> grouped GEMMs -> combine.

    Autograd-free; call it inside `torch.no_grad()` (the `MoEEP2` autograd
    Function below is the differentiable entry point). Returns the combined
    output plus everything `moe_backward` needs.
    """
    num_local_experts = weights.num_local_experts

    # --- Dispatch --------------------------------------------------------
    # `do_expand=True` gives one row per (token, chosen expert) pair, with rows
    # already grouped by local expert and each group padded up to `alignment`.
    # That is exactly DeepGEMM's m-grouped "psum" contiguous layout, so the
    # GEMM can consume the dispatch output with no repacking in between.
    recv_x, _, recv_topk_weights, handle, _ = buffer.dispatch(
        x,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        num_experts=weights.num_experts,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        expert_alignment=alignment,
        do_expand=True,
        do_zero_padding=True,
    )

    scaled, saved = expert_ffn(weights, recv_x, recv_topk_weights, handle, alignment)
    combined, _, _ = buffer.combine(scaled, handle=handle)
    return combined, saved


def expert_ffn(weights: ExpertWeights,
               recv_x: torch.Tensor,
               recv_topk_weights: torch.Tensor,
               handle,
               alignment: int) -> Tuple[torch.Tensor, Dict]:
    """The compute half of the forward: two grouped GEMMs, SwiGLU, router scaling.

    Split out from `moe_forward` so that the overlap study can enqueue it while a
    dispatch for another micro-batch is still in flight. Everything here runs on
    the current stream and touches no communication.
    """
    num_local_experts = weights.num_local_experts

    # `psum[i]` = (aligned end of expert i-1) + (real token count of expert i),
    # which is the group descriptor DeepGEMM's psum layout expects.
    psum = handle.psum_num_recv_tokens_per_expert
    num_rows = recv_x.size(0)
    expected_m = max(1, num_rows // num_local_experts)

    # --- Expert FFN: two m-grouped BF16 GEMMs with a SwiGLU in between ----
    # Rows in the alignment gaps are never written by the kernel (SM90 ignores
    # DeepGEMM's `ensure_zero_padding` contract), so the buffers are
    # zero-initialised to keep the padding well-defined -- the backward's
    # k-grouped wgrad depends on it.
    gate_up = torch.zeros((num_rows, 2 * weights.intermediate),
                          dtype=torch.bfloat16, device='cuda')
    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        recv_x, weights.local_w13, gate_up, psum,
        use_psum_layout=True, expected_m_for_psum_layout=expected_m)

    hidden_act = swiglu(gate_up)

    expert_out = torch.zeros((num_rows, weights.hidden),
                             dtype=torch.bfloat16, device='cuda')
    deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        hidden_act, weights.local_w2, expert_out, psum,
        use_psum_layout=True, expected_m_for_psum_layout=expected_m)

    # --- Router-weight scaling, the epilogue combine does not do -----------
    # DeepEP's combine only sums the contributions back to the source rank; it
    # does not apply the router weights, so scale here. In expand mode
    # `recv_topk_weights` is 1-D, one weight per expanded row.
    # Multiply in FP32 and round once. Casting the router weight to BF16 first
    # instead costs a full extra rounding per row: measured 3.3e-03 -> 2.8e-03
    # relative L2 on the output, and 4.6e-03 -> 7.8e-05 on `dx`.
    scaled = (expert_out.float() * recv_topk_weights.unsqueeze(-1)).to(torch.bfloat16)

    saved = dict(handle=handle, psum=psum, recv_x=recv_x, gate_up=gate_up,
                 hidden_act=hidden_act, expert_out=expert_out,
                 recv_topk_weights=recv_topk_weights, num_rows=num_rows,
                 expected_m=expected_m, alignment=alignment)
    return scaled, saved


# ---------------------------------------------------------------------------
# Backward
# ---------------------------------------------------------------------------

def moe_backward(buffer: deep_ep.ElasticBuffer,
                 weights: ExpertWeights,
                 saved: Dict,
                 d_out: torch.Tensor,
                 grad_w13: Optional[torch.Tensor] = None,
                 grad_w2: Optional[torch.Tensor] = None,
                 ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of `moe_forward`. Returns `(dx, d_topk_weights, dw13, dw2)`.

    Weight gradients are FP32 and are accumulated in place when `grad_w13` /
    `grad_w2` are passed in (DeepGEMM's k-grouped GEMM takes the accumulator as
    its `c` argument), which is what gradient accumulation over micro-batches
    needs.

    The two GEMM directions per layer:

      forward   C[m,n] = A[m,k] @ B[n,k]^T      `nt`, B = w as stored
      dgrad    dA[m,k] = dC[m,n] @ B[k,n]       `nn`, B = w as stored
      wgrad    dB[n,k] = dC[k,m]^T @ A[k,n]     `tn`, k-grouped over rows

    `nt` reads `w13[e]` as `[n=2*inter, k=hidden]` and `nn` reads the same bytes
    as `[k=2*inter, n=hidden]`; both are "the reduction dim is whichever one the
    op says", so no transpose or repacking is needed in either direction.
    """
    handle, psum = saved['handle'], saved['psum']
    recv_x, gate_up = saved['recv_x'], saved['gate_up']
    hidden_act, expert_out = saved['hidden_act'], saved['expert_out']
    recv_topk_weights = saved['recv_topk_weights']
    num_rows, expected_m = saved['num_rows'], saved['expected_m']
    alignment = saved['alignment']

    hidden, inter = weights.hidden, weights.intermediate
    num_local_experts = weights.num_local_experts

    # --- Backward of combine is a dispatch over the cached layout ---------
    # No routing decisions are recomputed: passing the forward's handle reuses
    # the expand layout, so `d_scaled` lands row-for-row on top of `recv_x`.
    # `num_experts` is passed even though the handle carries it: DeepEP's SM-count
    # heuristic reads the argument before the handle block fills it in
    # (`elastic.py:927` vs `:940`), so leaving it out raises. It is asserted
    # against the handle's own value a few lines later either way.
    d_scaled, _, _, _, _ = buffer.dispatch(
        d_out.contiguous(), handle=handle, num_experts=weights.num_experts,
        do_expand=True, do_zero_padding=True)

    # --- Backward of the router-weight scaling ---------------------------
    d_expert_out = (d_scaled.float() * recv_topk_weights.unsqueeze(-1)).to(torch.bfloat16)
    # One scalar per expanded row; DeepEP's combine reduces it back to
    # `[num_tokens, num_topk]` for us at the end.
    d_recv_topk_weights = (d_scaled.float() * expert_out.float()).sum(-1)

    # --- Group descriptors for the wgrad GEMMs ---------------------------
    bounds = psum_group_bounds(psum, alignment)
    ks_cpu = aligned_group_ks(bounds)
    total_k = bounds[-1]
    assert total_k <= num_rows, f'aligned span {total_k} exceeds {num_rows} rows'
    ks_gpu = torch.tensor(ks_cpu, device='cuda', dtype=torch.int32)

    # --- Down GEMM: expert_out = hidden_act @ w2^T -----------------------
    d_hidden_act = torch.zeros((num_rows, inter), dtype=torch.bfloat16, device='cuda')
    deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
        d_expert_out, weights.local_w2, d_hidden_act, psum, use_psum_layout=True)

    dw2 = torch.zeros((num_local_experts, hidden, inter),
                      dtype=torch.float32, device='cuda') if grad_w2 is None else grad_w2
    # SM90 requires the `c` accumuland, so `d = c + a^T @ b` always; aliasing it
    # with `d` makes that an in-place accumulate, and a zeroed `d` a plain store.
    deep_gemm.k_grouped_bf16_gemm_tn_contiguous(
        d_expert_out[:total_k], hidden_act[:total_k], dw2, ks_cpu, ks_gpu, dw2)

    # --- SwiGLU ----------------------------------------------------------
    d_gate_up = swiglu_backward(gate_up, d_hidden_act)

    # --- Up GEMM: gate_up = recv_x @ w13^T -------------------------------
    d_recv_x = torch.zeros((num_rows, hidden), dtype=torch.bfloat16, device='cuda')
    deep_gemm.m_grouped_bf16_gemm_nn_contiguous(
        d_gate_up, weights.local_w13, d_recv_x, psum, use_psum_layout=True)

    dw13 = torch.zeros((num_local_experts, 2 * inter, hidden),
                       dtype=torch.float32, device='cuda') if grad_w13 is None else grad_w13
    deep_gemm.k_grouped_bf16_gemm_tn_contiguous(
        d_gate_up[:total_k], recv_x[:total_k], dw13, ks_cpu, ks_gpu, dw13)

    # --- Backward of dispatch is a combine -------------------------------
    # dispatch replicated each token into its top-k expanded rows, so its
    # backward sums those rows back onto the source token -- which is combine.
    # The top-k weight grads ride along on combine's second output.
    dx, d_topk_weights, _ = buffer.combine(
        d_recv_x, handle=handle, topk_weights=d_recv_topk_weights)

    return dx, d_topk_weights, dw13, dw2


class MoEEP2(torch.autograd.Function):
    """Autograd wrapper, so the PyTorch router upstream gets its gradients.

    FP32 weight gradients are also written into `aux` (`dw13_fp32` / `dw2_fp32`);
    the ones returned through autograd are cast to BF16 to match the parameter
    dtype, which throws away precision a real optimiser would want to keep.
    """

    @staticmethod
    def forward(ctx, x, topk_weights, local_w13, local_w2,
                buffer, weights, topk_idx, num_max_tokens_per_rank, alignment, aux):
        out, saved = moe_forward(buffer, weights, x, topk_idx, topk_weights,
                                 num_max_tokens_per_rank, alignment)
        # Held as plain attributes rather than `save_for_backward`: `saved`
        # is mostly intermediates that autograd has no view of anyway.
        ctx.ep = (buffer, weights, saved, aux)
        aux['saved'] = saved
        return out

    @staticmethod
    def backward(ctx, d_out):
        buffer, weights, saved, aux = ctx.ep
        dx, d_topk_weights, dw13, dw2 = moe_backward(buffer, weights, saved, d_out)
        aux['dw13_fp32'], aux['dw2_fp32'] = dw13, dw2
        return (dx, d_topk_weights, dw13.to(torch.bfloat16), dw2.to(torch.bfloat16),
                None, None, None, None, None, None)


def moe_ep2(buffer, weights, x, topk_idx, topk_weights,
            num_max_tokens_per_rank, alignment, aux: Dict) -> torch.Tensor:
    """Differentiable EP2 MoE layer."""
    return MoEEP2.apply(x, topk_weights, weights.local_w13, weights.local_w2,
                        buffer, weights, topk_idx, num_max_tokens_per_rank,
                        alignment, aux)


# ---------------------------------------------------------------------------
# Reference implementation (dense, single GPU, no communication)
# ---------------------------------------------------------------------------

def moe_reference(w13: torch.Tensor, w2: torch.Tensor, x: torch.Tensor,
                  topk_idx: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
    """Dense MoE over this rank's own tokens, using the full expert set.

    Differentiable in `w13`, `w2`, `x` and `topk_weights`. `w13` / `w2` may be
    FP32 leaves; they are cast to BF16 first so the arithmetic matches the EP
    path bit for bit, while `.grad` still comes back in FP32.

    Grouped by expert (not by top-k slot) so that each expert's weight gradient
    is one matmul, exactly as in the EP path -- that keeps the comparison down
    to a single rounding difference instead of `num_topk` of them.
    """
    num_tokens, hidden = x.shape
    num_topk = topk_idx.size(1)
    w13, w2 = w13.to(torch.bfloat16), w2.to(torch.bfloat16)

    flat_idx = topk_idx.reshape(-1)
    flat_weights = topk_weights.reshape(-1)
    token_of = torch.arange(num_tokens, device=x.device).repeat_interleave(num_topk)

    out = torch.zeros((num_tokens, hidden), dtype=torch.float32, device='cuda')
    for expert in flat_idx.unique().tolist():
        if expert < 0:
            continue
        sel = (flat_idx == expert).nonzero(as_tuple=True)[0]
        tokens = token_of[sel]
        xs = x[tokens]
        act = swiglu(xs @ w13[expert].t())
        y = act @ w2[expert].t()
        out = out.index_add(0, tokens, y.float() * flat_weights[sel].unsqueeze(-1))
    return out.to(torch.bfloat16)


def calc_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative cosine-style error, the same metric DeepEP and DeepGEMM test with."""
    a, b = a.double() + 1, b.double() + 1
    sim = 2 * (a * b).sum() / (a * a + b * b).sum()
    return (1 - sim).item()


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    """`||a - b|| / ||b||`, an unshifted relative error with no aggregation slack."""
    a, b = a.double(), b.double()
    denom = b.norm().item()
    assert denom > 0, 'reference is all zeros -- a relative error would be vacuous'
    return (a - b).norm().item() / denom


def max_rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """Largest elementwise deviation, scaled by the reference's largest magnitude."""
    a, b = a.double(), b.double()
    denom = b.abs().max().item()
    assert denom > 0, 'reference is all zeros -- a relative error would be vacuous'
    return (a - b).abs().max().item() / denom


def report_diff(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, float, float, float]:
    """`calc_diff`, relative L2, max elementwise relative error, and `||b||`.

    The norm is carried along so that an all-zero or vanishing reference cannot
    pass as a suspiciously perfect score.
    """
    assert a.shape == b.shape, f'shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}'
    assert torch.isfinite(a).all(), 'gradient is not finite'
    return calc_diff(a, b), rel_l2(a, b), max_rel(a, b), b.double().norm().item()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def check_zero_padding(saved: Dict) -> None:
    """The alignment gaps must stay zero in every row-major intermediate.

    SM90 ignores DeepGEMM's `ensure_zero_padding` contract, so nothing zeroes
    these rows for us; the forward relies on `torch.zeros` and the backward's
    k-grouped wgrad relies on the gaps contributing nothing to its reduction.
    """
    bounds = psum_group_bounds(saved['psum'], saved['alignment'])
    real_ends = saved['psum'].tolist()
    for name in ('recv_x', 'gate_up', 'hidden_act', 'expert_out'):
        t = saved[name]
        for i, real_end in enumerate(real_ends):
            gap = t[real_end:bounds[i + 1]]
            assert gap.numel() == 0 or not gap.any(), \
                f'{name}: alignment gap [{real_end}, {bounds[i + 1]}) of expert {i} is not zero'


def check_dispatch_layout(handle, recv_x: torch.Tensor, all_x: torch.Tensor,
                          all_topk_idx: torch.Tensor, weights: ExpertWeights,
                          num_max_tokens_per_rank: int, alignment: int, rank: int) -> None:
    """Verify every expanded row holds the right token and sits in the right expert group.

    `all_x` / `all_topk_idx` are the world-wide token and routing tensors, so we
    can resolve each row's source rank and index independently of the kernels.
    """
    num_recv = handle.num_recv_tokens
    meta = handle.recv_src_metadata[:num_recv]
    src_global = meta[:, 0]                     # src_rank * num_max_tokens_per_rank + src_idx
    slots = meta[:, 2:]                         # [num_recv, num_topk] expanded row per top-k entry
    num_topk = slots.size(1)

    psum = handle.psum_num_recv_tokens_per_expert.tolist()
    lo = weights.local_expert_offset
    starts = [0 if i == 0 else -(-psum[i - 1] // alignment) * alignment
              for i in range(len(psum))]

    src_topk_idx = all_topk_idx[src_global]     # [num_recv, num_topk]
    src_tokens = all_x[src_global]              # [num_recv, hidden]

    num_checked = 0
    for k in range(num_topk):
        expert = src_topk_idx[:, k]
        is_local = (expert >= lo) & (expert < lo + weights.num_local_experts)
        rows = slots[:, k][is_local]
        assert rows.numel() == 0 or (rows >= 0).all(), 'local top-k entry has no expanded row'

        # The payload of each expanded row must be the source token itself.
        assert torch.equal(recv_x[rows], src_tokens[is_local]), \
            f'rank {rank}: dispatched payload mismatch at top-{k}'

        # And the row must fall inside its expert's group window.
        local_expert = (expert[is_local] - lo).tolist()
        for row, e in zip(rows.tolist(), local_expert):
            assert starts[e] <= row < psum[e], \
                f'rank {rank}: row {row} of expert {e} outside [{starts[e]}, {psum[e]})'
        num_checked += rows.numel()

    # Every locally-routed (token, expert) pair must have been accounted for.
    expected = ((all_topk_idx >= lo) & (all_topk_idx < lo + weights.num_local_experts)).sum().item()
    assert num_checked == expected, f'rank {rank}: {num_checked} rows dispatched, expected {expected}'


def check_gradients(weights: ExpertWeights, args, group, x: torch.Tensor,
                    logits: torch.Tensor, drop_mask, buffer, alignment: int,
                    ) -> Dict[str, Tuple[float, float, float]]:
    """Compare every gradient of the EP layer against `torch.autograd` on the reference.

    Two independent autograd graphs are built over the *identical* routing (same
    logits, same drop mask), one through the EP kernels and one through the dense
    reference, and both are seeded with the same output gradient.

    The expert weight gradients need one extra step: the EP path's `dw` for a
    locally-owned expert already sums over the tokens of *every* rank (that is
    what dispatch brought in), whereas each rank's reference only sees its own
    tokens. So the reference wgrad is summed across the group before the local
    shard is sliced out of it. `dx`, `d_topk_weights` and `d_logits` are
    per-rank quantities and are compared directly.
    """
    world_size = dist.get_world_size(group)
    lo_hi = weights.local_slice()

    # --- EP path ---------------------------------------------------------
    x_ep = x.detach().clone().requires_grad_()
    logits_ep = logits.detach().clone().requires_grad_()
    topk_idx, topk_weights = route(logits_ep, args.num_topk, drop_mask)
    topk_weights.retain_grad()   # not a leaf, but it is DeepEP's combine output
    aux: Dict = {}
    out_ep = moe_ep2(buffer, weights, x_ep, topk_idx, topk_weights,
                     args.num_tokens, alignment, aux)

    # --- Reference path --------------------------------------------------
    x_ref = x.detach().clone().requires_grad_()
    logits_ref = logits.detach().clone().requires_grad_()
    w13_ref = weights.w13_fp32.detach().clone().requires_grad_()
    w2_ref = weights.w2_fp32.detach().clone().requires_grad_()
    topk_idx_ref, topk_weights_ref = route(logits_ref, args.num_topk, drop_mask)
    topk_weights_ref.retain_grad()
    assert torch.equal(topk_idx, topk_idx_ref), 'the two graphs disagree on routing'
    out_ref = moe_reference(w13_ref, w2_ref, x_ref, topk_idx_ref, topk_weights_ref)

    # --- One shared output gradient --------------------------------------
    gen = torch.Generator(device='cuda').manual_seed(args.seed + 7)
    d_out = torch.randn(out_ep.shape, generator=gen, device='cuda',
                        dtype=torch.float32).to(torch.bfloat16)
    for w in (weights.local_w13, weights.local_w2):
        w.grad = None
    out_ep.backward(d_out)
    out_ref.backward(d_out)
    check_zero_padding(aux['saved'])

    # The reference wgrad is only this rank's share; the EP wgrad is the total.
    ref_dw13, ref_dw2 = w13_ref.grad, w2_ref.grad
    if world_size > 1:
        dist.all_reduce(ref_dw13, group=group)
        dist.all_reduce(ref_dw2, group=group)

    return {
        'out': report_diff(out_ep, out_ref),
        'dx': report_diff(x_ep.grad, x_ref.grad),
        'd_topk_weights': report_diff(topk_weights.grad, topk_weights_ref.grad),
        'd_logits': report_diff(logits_ep.grad, logits_ref.grad),
        'dw13': report_diff(aux['dw13_fp32'], ref_dw13[lo_hi]),
        'dw2': report_diff(aux['dw2_fp32'], ref_dw2[lo_hi]),
    }


def check_grad_accumulation(buffer, weights: ExpertWeights, saved: Dict,
                           d_out: torch.Tensor) -> None:
    """`moe_backward`'s in-place weight-gradient accumulation must be exact.

    DeepGEMM's k-grouped GEMM computes `d = c + a^T @ b`, and the backward
    aliases `c` with `d` so that a pre-existing accumulator is added to rather
    than overwritten -- that is what gradient accumulation over micro-batches
    relies on. Running the same backward twice into one accumulator therefore
    has to give bit-exactly twice the single-shot gradient (the summands are
    identical and FP32 addition of a value to itself is exact).
    """
    _, _, dw13, dw2 = moe_backward(buffer, weights, saved, d_out)
    acc13 = torch.zeros_like(dw13)
    acc2 = torch.zeros_like(dw2)
    for _ in range(2):
        moe_backward(buffer, weights, saved, d_out, grad_w13=acc13, grad_w2=acc2)
    for name, acc, once in (('dw13', acc13, dw13), ('dw2', acc2, dw2)):
        assert torch.equal(acc, 2 * once), \
            f'{name}: two accumulated backwards differ from 2x one by ' \
            f'{(acc - 2 * once).abs().max().item():.6e}'


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def run_training(buffer, weights: ExpertWeights, args, group, log) -> None:
    """A few optimiser steps on the expert shards, to show the backward is self-consistent.

    Mixed precision the usual way round: FP32 master weights, BF16 copies for
    the kernels, and the FP32 gradients straight out of DeepGEMM's k-grouped
    GEMM. Note there is no gradient all-reduce anywhere -- under expert
    parallelism each rank's `dw` for the experts it owns is already summed over
    every rank's tokens, which is precisely what dispatch/combine arranged.

    The optimiser is Adam rather than SGD because the objective is badly
    conditioned: `x` is white noise of dimension `hidden` observed through only
    `num_tokens` samples, so the Gauss-Newton curvature spans several orders of
    magnitude. Plain SGD is stable only below lr ~ 1e-3 here (it diverges to NaN
    within three steps at anything larger), and at that lr it moves the weights
    by well under a BF16 ulp per step. Adam's per-element step is set by `--lr`
    alone, so one default works across every flag combination the demo accepts.
    """
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()

    # A teacher/student problem, so that zero loss is actually attainable and a
    # falling loss means something: the target is this very layer's output at the
    # initial weights, the student starts from those weights plus noise.
    gen = torch.Generator(device='cuda').manual_seed(args.seed + rank)
    x = torch.randn((args.num_tokens, args.hidden), generator=gen,
                    device='cuda', dtype=torch.float32).to(torch.bfloat16)
    logits = torch.randn((args.num_tokens, args.num_experts), generator=gen,
                         device='cuda', dtype=torch.float32)
    drop_mask = make_drop_mask((args.num_tokens, args.num_topk), args.drop_ratio, gen)
    topk_idx, topk_weights = route(logits, args.num_topk, drop_mask)

    with torch.no_grad():
        teacher, _ = moe_forward(buffer, weights, x, topk_idx, topk_weights,
                                 args.num_tokens, alignment)
        target = teacher.float().clone()
        noise = torch.Generator(device='cuda').manual_seed(args.seed + 99 + rank)
        for w in (weights.local_w13, weights.local_w2):
            w.data.add_(torch.randn(w.shape, generator=noise, device='cuda',
                                    dtype=torch.float32).to(torch.bfloat16),
                        alpha=args.train_noise * w.detach().float().std().item())

    # FP32 master weights and FP32 Adam moments; the BF16 shards the kernels read
    # are re-rounded from the masters after every step.
    master13 = weights.local_w13.detach().float().clone()
    master2 = weights.local_w2.detach().float().clone()
    moments = [[torch.zeros_like(master13), torch.zeros_like(master13)],
               [torch.zeros_like(master2), torch.zeros_like(master2)]]
    beta1, beta2, eps = 0.9, 0.95, 1e-8

    log(f'\nTraining {args.train} steps (Adam, lr={args.lr:g}): recover the layer\'s own '
        f'output after perturbing every expert weight by {args.train_noise:.0%} of its std')
    first = last = None
    for step in range(args.train):
        aux: Dict = {}
        with torch.no_grad():
            out, saved = moe_forward(buffer, weights, x, topk_idx, topk_weights,
                                     args.num_tokens, alignment)
            diff = out.float() - target
            # Squared error summed over `hidden`, averaged over tokens. Plain MSE
            # over every element instead divides the gradient by `hidden` too,
            # which leaves it far below the BF16 resolution of a weight update.
            loss = diff.pow(2).sum(-1).mean()
            d_out = (2.0 / diff.size(0) * diff).to(torch.bfloat16)
            _, _, dw13, dw2 = moe_backward(buffer, weights, saved, d_out)

            # Adam. `dw13` / `dw2` are already the world-wide gradient for the
            # experts this rank owns, so the moments are purely local state.
            bias1, bias2 = 1 - beta1 ** (step + 1), 1 - beta2 ** (step + 1)
            for (m, v), grad, master in ((moments[0], dw13, master13),
                                         (moments[1], dw2, master2)):
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                master.addcdiv_(m / bias1, (v / bias2).sqrt_().add_(eps), value=-args.lr)
            weights.local_w13.data.copy_(master13.to(torch.bfloat16))
            weights.local_w2.data.copy_(master2.to(torch.bfloat16))

        total = loss.detach().clone()
        if world_size > 1:
            dist.all_reduce(total, group=group)
            total /= world_size
        value = total.item()
        first = value if first is None else first
        last = value
        assert value == value and value != float('inf'), \
            f'loss went non-finite at step {step} -- lr={args.lr:g} is too large'
        if step % max(1, args.train // 10) == 0 or step == args.train - 1:
            log(f'  step {step:4d}: loss {value:.6f}')
    log(f'  loss {first:.6f} -> {last:.6f} '
        f'({"down" if last < first else "UP"} {abs(last - first) / first * 100:.1f}%)')
    assert last < first, 'loss did not decrease -- the backward is inconsistent'


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def run_benchmark(buffer, weights, args, group, log) -> None:
    """Time the whole layer end to end, plus dispatch and backward on their own."""
    rank = dist.get_rank(group)
    alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
    gen = torch.Generator(device='cuda').manual_seed(args.seed + rank)
    x = torch.randn((args.num_tokens, args.hidden), generator=gen,
                    device='cuda', dtype=torch.float32).to(torch.bfloat16)
    logits = torch.randn((args.num_tokens, args.num_experts), generator=gen,
                         device='cuda', dtype=torch.float32)
    drop_mask = make_drop_mask((args.num_tokens, args.num_topk), args.drop_ratio, gen)
    topk_idx, topk_weights = route(logits, args.num_topk, drop_mask)

    with torch.no_grad():
        _, saved0 = moe_forward(buffer, weights, x, topk_idx, topk_weights,
                                args.num_tokens, alignment)
    d_out = torch.randn((args.num_tokens, args.hidden), generator=gen,
                        device='cuda', dtype=torch.float32).to(torch.bfloat16)

    def full_layer():
        with torch.no_grad():
            moe_forward(buffer, weights, x, topk_idx, topk_weights, args.num_tokens, alignment)

    def dispatch_only():
        buffer.dispatch(x, topk_idx=topk_idx, topk_weights=topk_weights,
                        num_experts=args.num_experts,
                        num_max_tokens_per_rank=args.num_tokens,
                        expert_alignment=alignment,
                        do_expand=True, do_zero_padding=True)

    def backward_only():
        with torch.no_grad():
            moe_backward(buffer, weights, saved0, d_out)

    def fwd_bwd():
        with torch.no_grad():
            _, saved = moe_forward(buffer, weights, x, topk_idx, topk_weights,
                                   args.num_tokens, alignment)
            moe_backward(buffer, weights, saved, d_out)

    def timed(fn, iters: int) -> float:
        for _ in range(5):
            fn()
        dist.barrier(group=group)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters * 1e3          # microseconds

    layer_us = timed(full_layer, args.bench_iters)
    dispatch_us = timed(dispatch_only, args.bench_iters)
    bwd_us = timed(backward_only, args.bench_iters)
    step_us = timed(fwd_bwd, args.bench_iters)

    # Forward: two GEMMs per token-expert pair, hidden x 2*intermediate then
    # intermediate x hidden. Backward does a dgrad and a wgrad for each, so 2x.
    num_pairs = (topk_idx >= 0).sum().item()
    fwd_flops = 2 * num_pairs * args.hidden * args.intermediate * 3
    log(f'\nBenchmark ({args.bench_iters} iters, rank 0):')
    log(f'  forward         : {layer_us:8.1f} us  '
        f'({args.num_tokens / layer_us * 1e6 / 1e3:.0f}K tokens/s/rank, '
        f'{fwd_flops / (layer_us * 1e-6) / 1e12:.0f} TFLOPS expert-GEMM)')
    log(f'    dispatch only : {dispatch_us:8.1f} us')
    log(f'    GEMMs+combine : {layer_us - dispatch_us:8.1f} us')
    log(f'  backward        : {bwd_us:8.1f} us  '
        f'({2 * fwd_flops / (bwd_us * 1e-6) / 1e12:.0f} TFLOPS expert-GEMM)')
    log(f'  fwd+bwd         : {step_us:8.1f} us  '
        f'({args.num_tokens / step_us * 1e6 / 1e3:.0f}K tokens/s/rank)')


# ---------------------------------------------------------------------------
# Overlap study
# ---------------------------------------------------------------------------

def make_chunks(args, rank: int, num_chunks: int, total_tokens: int) -> List[Tuple]:
    """`num_chunks` independent (x, topk_idx, topk_weights) micro-batches."""
    per = total_tokens // num_chunks
    chunks = []
    for m in range(num_chunks):
        gen = torch.Generator(device='cuda').manual_seed(args.seed + rank + 97 * m)
        x = torch.randn((per, args.hidden), generator=gen,
                        device='cuda', dtype=torch.float32).to(torch.bfloat16)
        logits = torch.randn((per, args.num_experts), generator=gen,
                             device='cuda', dtype=torch.float32)
        chunks.append((x,) + route(logits, args.num_topk))
    return chunks


def run_overlap_study(buffer, weights: ExpertWeights, args, group, log) -> None:
    """Does hiding DeepEP communication behind the expert GEMMs pay at EP2 over NVLink?

    Measured answer here: no, and the demo therefore keeps the straight-line
    forward. This reproduces the three measurements behind that decision.

    The one non-obvious mechanic: with the default `do_cpu_sync=True`, `dispatch`
    blocks the *host* until the kernel reports how many tokens arrived, because
    that count sizes `recv_x`. So `async_with_compute_stream=True` on its own
    buys nothing -- the host cannot reach the next compute launch. The only
    order that overlaps anything is to enqueue the compute for micro-batch `i`
    first and call `dispatch` for `i + 1` after it, so the host stalls while the
    GPU already has work.
    """
    rank = dist.get_rank(group)
    alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
    total = args.num_tokens

    def timed(fn, iters: int = 30) -> float:
        for _ in range(8):
            fn()
        dist.barrier(group=group)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters * 1e3

    x, topk_idx, topk_weights = make_chunks(args, rank, 1, total)[0]

    def dispatch(num_sms: int = 0, cpu_sync: Optional[bool] = None, **kw):
        return buffer.dispatch(
            x, topk_idx=topk_idx, topk_weights=topk_weights,
            num_experts=args.num_experts, num_max_tokens_per_rank=total,
            expert_alignment=alignment, num_sms=num_sms, do_cpu_sync=cpu_sync,
            do_expand=True, do_zero_padding=True, **kw)

    # --- 1. What is dispatch actually bound by? --------------------------
    log('\nOverlap study')
    log('  1. dispatch cost vs the SM count it is given '
        f'({total} tokens/rank, {deep_gemm.get_num_sms()} SMs on the device):')
    row = []
    for num_sms in (8, 16, 32, 64, 0):
        row.append((num_sms, timed(lambda n=num_sms: dispatch(num_sms=n))))
    log('     ' + '  '.join(f'{"auto" if n == 0 else n} SMs: {us:.1f}us' for n, us in row))
    log('     -> flat in the SM count: dispatch is a fixed-latency rendezvous, '
        'not an occupancy problem.')

    # --- 2. What the async and exact-size paths cost ---------------------
    rx_sync, _, _, _, _ = dispatch()
    rx_nosync, _, _, _, _ = dispatch(cpu_sync=False)
    torch.cuda.synchronize()

    def async_then_wait():
        dispatch(async_with_compute_stream=True, allocate_on_comm_stream=True)[-1] \
            .current_stream_wait()

    sync_us = timed(dispatch)
    async_us = timed(async_then_wait)
    nosync_us = timed(lambda: dispatch(cpu_sync=False))
    log('\n  2. the price of the two ways to make dispatch non-blocking:')
    for label, us, note in (
            ('dispatch, default', sync_us, f'{rx_sync.size(0)} expanded rows'),
            ('+ async, then immediately wait', async_us,
             f'{async_us - sync_us:+.1f} us of pure comm-stream overhead'),
            ('do_cpu_sync=False (no host stall)', nosync_us,
             f'{rx_nosync.size(0)} rows: worst case, so the expert GEMMs grow '
             f'{rx_nosync.size(0) / rx_sync.size(0):.1f}x')):
        log(f'     {label:<34s}: {us:7.1f} us   ({note})')

    # --- 3. The two-stage micro-batch pipeline ---------------------------
    log('\n  3. a two-stage pipeline over micro-batches, compute of `i` against '
        'dispatch of `i+1`:')
    log(f'     {"micro-batches":>13} {"sequential":>11} {"pipelined":>10} {"gain":>7}')
    for num_chunks in (1, 2, 4):
        chunks = make_chunks(args, rank, num_chunks, total)

        def sequential():
            for c in chunks:
                moe_forward(buffer, weights, c[0], c[1], c[2],
                            total // num_chunks, alignment)

        def pipelined():
            recv = buffer.dispatch(
                chunks[0][0], topk_idx=chunks[0][1], topk_weights=chunks[0][2],
                num_experts=args.num_experts, num_max_tokens_per_rank=total // num_chunks,
                expert_alignment=alignment, do_expand=True, do_zero_padding=True)
            for i in range(num_chunks):
                recv_x, _, recv_w, handle, _ = recv
                scaled, _ = expert_ffn(weights, recv_x, recv_w, handle, alignment)
                # Queue the combine on the comm stream, ordered after the compute
                # above, and only then block the host on the next dispatch.
                buffer.combine(scaled, handle=handle, previous_event=buffer.capture(),
                               async_with_compute_stream=True, allocate_on_comm_stream=True)
                if i + 1 < num_chunks:
                    c = chunks[i + 1]
                    recv = buffer.dispatch(
                        c[0], topk_idx=c[1], topk_weights=c[2],
                        num_experts=args.num_experts,
                        num_max_tokens_per_rank=total // num_chunks,
                        expert_alignment=alignment, do_expand=True, do_zero_padding=True)
            torch.cuda.current_stream().synchronize()

        seq_us, pipe_us = timed(sequential), timed(pipelined)
        log(f'     {num_chunks:13d} {seq_us:10.1f}u {pipe_us:9.1f}u '
            f'{(seq_us - pipe_us) / seq_us * 100:+6.1f}%')
    log('     -> splitting the batch multiplies a fixed per-dispatch latency that '
        'the GEMMs are too short to hide.')


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def worker(rank: int, args: argparse.Namespace) -> None:
    world_size = args.world_size
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend='nccl',
        init_method=f'tcp://127.0.0.1:{args.port}',
        world_size=world_size,
        rank=rank,
        device_id=torch.device(f'cuda:{rank}'),
    )
    group = dist.new_group(list(range(world_size)))

    def log(msg: str) -> None:
        if rank == 0:
            print(msg, flush=True)

    # DeepGEMM's contiguous-layout alignment is what DeepEP must pad expert
    # groups to, so the two libraries agree on the group boundaries.
    alignment = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
    deep_gemm.set_mk_alignment_for_contiguous_layout(alignment)

    log(f'EP{world_size} MoE demo | hidden={args.hidden} intermediate={args.intermediate} '
        f'experts={args.num_experts} top-k={args.num_topk} tokens/rank={args.num_tokens}')
    log(f'  DeepEP {deep_ep.__version__}, DeepGEMM {deep_gemm.__version__}, '
        f'group alignment={alignment}, SMs={deep_gemm.get_num_sms()}')

    weights = ExpertWeights(args.num_experts, args.hidden, args.intermediate,
                            rank, world_size, seed=args.seed)

    buffer = deep_ep.ElasticBuffer(
        group,
        num_max_tokens_per_rank=args.num_tokens,
        hidden=args.hidden,
        num_topk=args.num_topk,
        explicitly_destroy=True,     # tear down before the process group dies
    )
    log(f'  ElasticBuffer: {buffer.num_bytes / 2**20:.0f} MiB, '
        f'logical domain (scale-out x scale-up) = {buffer.get_logical_domain_size()}')

    try:
        worst: Dict[str, float] = {}
        for it in range(args.num_iters):
            gen = torch.Generator(device='cuda').manual_seed(args.seed + 1000 * it + rank)
            x = torch.randn((args.num_tokens, args.hidden), generator=gen,
                            device='cuda', dtype=torch.float32).to(torch.bfloat16)
            logits = torch.randn((args.num_tokens, args.num_experts), generator=gen,
                                 device='cuda', dtype=torch.float32)
            drop_mask = make_drop_mask((args.num_tokens, args.num_topk),
                                       args.drop_ratio, gen)
            topk_idx, topk_weights = route(logits, args.num_topk, drop_mask)

            with torch.no_grad():
                out, saved = moe_forward(
                    buffer, weights, x, topk_idx, topk_weights,
                    num_max_tokens_per_rank=args.num_tokens, alignment=alignment)
            assert out.shape == x.shape, f'combine returned {tuple(out.shape)}, expected {tuple(x.shape)}'
            check_zero_padding(saved)

            if args.check_layout:
                # Gather the world-wide inputs so the layout check can resolve
                # each expanded row back to its source rank and token.
                all_x = torch.empty((world_size * args.num_tokens, args.hidden),
                                    dtype=x.dtype, device='cuda')
                all_idx = torch.empty((world_size * args.num_tokens, args.num_topk),
                                      dtype=topk_idx.dtype, device='cuda')
                dist.all_gather_into_tensor(all_x, x, group=group)
                dist.all_gather_into_tensor(all_idx, topk_idx, group=group)
                check_dispatch_layout(saved['handle'], saved['recv_x'], all_x, all_idx,
                                      weights, args.num_tokens, alignment, rank)

            ref = moe_reference(weights.w13, weights.w2, x, topk_idx, topk_weights)
            diff = calc_diff(out, ref)
            per_rank = [0.0] * world_size
            dist.all_gather_object(per_rank, diff, group=group)
            log(f'  iter {it}: forward diff per rank = ' +
                ', '.join(f'{d:.3e}' for d in per_rank) +
                f'   (recv tokens on rank 0: {saved["handle"].num_recv_tokens}, '
                f'expanded rows: {saved["recv_x"].size(0)})')
            assert diff < args.tol, f'rank {rank} iter {it}: diff {diff:.3e} >= tol {args.tol:.0e}'
            worst['forward'] = max(worst.get('forward', 0.0), diff)

            if args.check_grad:
                check_grad_accumulation(buffer, weights, saved, torch.randn_like(out))
                grads = check_gradients(weights, args, group, x, logits, drop_mask,
                                        buffer, alignment)
                log(f'  iter {it}: gradients (calc_diff / rel-L2 / max-rel / ||ref||)')
                for name, stats in grads.items():
                    cd, l2, mx, norm = stats
                    log(f'      {name:16s} {cd:.3e}   {l2:.3e}   {mx:.3e}   {norm:.3e}')
                    worst[name] = max(worst.get(name, 0.0), l2)
                    limit = args.grad_tol_w if name.startswith('dw') else args.grad_tol
                    assert l2 < limit, \
                        f'rank {rank} iter {it}: {name} rel-L2 {l2:.3e} >= {limit:.0e}'

        dist.barrier(group=group)
        log('\nPASS over %d iterations. Worst relative error:' % args.num_iters)
        for name, value in worst.items():
            log(f'  {name:16s} {value:.3e}')

        if args.train:
            run_training(buffer, weights, args, group, log)
        if args.bench:
            run_benchmark(buffer, weights, args, group, log)
        if args.overlap_study:
            run_overlap_study(buffer, weights, args, group, log)
    finally:
        buffer.destroy()
        dist.destroy_process_group()


def main() -> None:
    p = argparse.ArgumentParser(description='EP2 MoE demo on DeepEP + DeepGEMM')
    p.add_argument('--world-size', type=int, default=2)
    p.add_argument('--hidden', type=int, default=2048)
    p.add_argument('--intermediate', type=int, default=1408)
    p.add_argument('--num-experts', type=int, default=8)
    p.add_argument('--num-topk', type=int, default=2)
    p.add_argument('--num-tokens', type=int, default=1024, help='tokens per rank')
    p.add_argument('--num-iters', type=int, default=3)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--tol', type=float, default=1e-5, help='forward calc_diff threshold')
    p.add_argument('--grad-tol', type=float, default=2e-2,
                   help='relative-L2 threshold for activation/router gradients')
    p.add_argument('--grad-tol-w', type=float, default=2e-2,
                   help='relative-L2 threshold for expert weight gradients')
    p.add_argument('--drop-ratio', type=float, default=0.0,
                   help='fraction of top-k slots routed to no expert (-1)')
    p.add_argument('--train', type=int, default=0, metavar='STEPS',
                   help='run this many SGD steps after the checks')
    p.add_argument('--lr', type=float, default=3e-5,
                   help='Adam step size for the training loop')
    p.add_argument('--train-noise', type=float, default=0.05,
                   help='perturb the expert weights by this fraction of their std')
    p.add_argument('--bench', action='store_true', help='time the layer after the checks')
    p.add_argument('--overlap-study', action='store_true',
                   help='measure whether comm/compute overlap pays (it does not, at EP2)')
    p.add_argument('--bench-iters', type=int, default=50)
    p.add_argument('--port', type=int, default=29531)
    p.add_argument('--check-layout', action='store_true', default=True)
    p.add_argument('--no-check-layout', dest='check_layout', action='store_false')
    p.add_argument('--check-grad', action='store_true', default=True)
    p.add_argument('--no-check-grad', dest='check_grad', action='store_false')
    args = p.parse_args()

    assert torch.cuda.device_count() >= args.world_size, \
        f'need {args.world_size} GPUs, found {torch.cuda.device_count()}'
    assert args.num_experts % args.world_size == 0, 'experts must divide evenly across ranks'

    # Single node, NVLink only: DeepEP's RDMA (GIN) path is not needed.
    os.environ.setdefault('EP_DISABLE_GIN', '1')

    mp.spawn(worker, args=(args,), nprocs=args.world_size)


if __name__ == '__main__':
    main()
