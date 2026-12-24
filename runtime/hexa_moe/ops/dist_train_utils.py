"""Helpers for dist_train (inverse scatter / post-dispatch mapping)."""

import os

import torch
import triton
import triton.language as tl

from hexa_moe.backend.kernels_dist_infer_metadata import (
    dist_infer_inverse_data_movement,
    dist_infer_inverse_cross_rank_aggregation,
)

try:
    import hexa_moe_ops as ops  # type: ignore
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "hexa_moe_ops is required for dist_train. Rebuild: pip install -e ."
    ) from e


def dispatch_fuse_payload(
    fused_payload: torch.Tensor,
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    routing_weights: torch.Tensor,
) -> None:
    ops.dispatch_fuse_payload(
        fused_payload, hidden_states, topk_indices, routing_weights,
    )


def dispatch_unfuse_payload(
    fused_payload: torch.Tensor,
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    routing_weights: torch.Tensor,
) -> None:
    ops.dispatch_unfuse_payload(
        fused_payload, hidden_states, topk_indices, routing_weights,
    )


def inverse_dist_infer_data_movement(
    grad_epd: torch.Tensor,
    mapping_tiles: torch.Tensor,
    num_tokens_sfd: int,
) -> torch.Tensor:
    """Adjoint of dist_infer_data_movement (Triton, same tiling as forward)."""
    hidden_size = grad_epd.shape[1]
    grad_sfd = torch.zeros(
        num_tokens_sfd,
        hidden_size,
        dtype=grad_epd.dtype,
        device=grad_epd.device,
    )
    dist_infer_inverse_data_movement(
        grad_sfd, grad_epd, mapping_tiles, num_tokens_sfd,
    )
    return grad_sfd


def inverse_dist_infer_cross_rank_aggregation(
    grad_output_sfd: torch.Tensor,
    mapping_tiles: torch.Tensor,
    num_tokens_epd: int,
) -> torch.Tensor:
    """Adjoint of dist_infer_cross_rank_aggregation (Triton)."""
    hidden_size = grad_output_sfd.shape[1]
    grad_epd = torch.zeros(
        num_tokens_epd,
        hidden_size,
        dtype=grad_output_sfd.dtype,
        device=grad_output_sfd.device,
    )
    dist_infer_inverse_cross_rank_aggregation(
        grad_epd, grad_output_sfd, mapping_tiles,
    )
    return grad_epd


@triton.jit
def _count_post_dispatch_matches_kernel(
    counts_ptr,
    topk_indices_ptr,
    local_experts_ptr,
    num_tokens,
    top_k,
    num_local_experts,
    topk_stride_0,
    topk_stride_1,
    local_stride_0,
    TOPK: tl.constexpr,
    LOCAL_EXPERTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_e = tl.arange(0, LOCAL_EXPERTS)

    local_exp = tl.load(
        local_experts_ptr + offs_e * local_stride_0,
        mask=offs_e < num_local_experts,
        other=-1,
    )
    local_counts = tl.zeros((LOCAL_EXPERTS,), tl.int32)

    for k in tl.static_range(0, TOPK):
        topk_vals = tl.load(
            topk_indices_ptr + offs_m * topk_stride_0 + k * topk_stride_1,
            mask=(offs_m < num_tokens) & (k < top_k),
            other=-2,
        ).to(tl.int16)
        match = topk_vals[:, None] == local_exp[None, :]
        local_counts += tl.sum(match.to(tl.int32), axis=0)

    tl.atomic_add(
        counts_ptr + offs_e,
        local_counts,
        sem="relaxed",
        mask=offs_e < num_local_experts,
    )


@triton.jit
def _fill_post_dispatch_mapping_kernel(
    mapping_ptr,
    routing_local_ptr,
    counters_ptr,
    topk_indices_ptr,
    topk_weights_ptr,
    local_experts_ptr,
    num_tokens,
    top_k,
    num_local_experts,
    mapping_stride_0,
    mapping_stride_1,
    routing_local_stride_0,
    routing_local_stride_1,
    topk_indices_stride_0,
    topk_indices_stride_1,
    topk_weights_stride_0,
    topk_weights_stride_1,
    local_experts_stride_0,
    TOPK: tl.constexpr,
    LOCAL_EXPERTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_e = tl.arange(0, LOCAL_EXPERTS)

    local_exp = tl.load(
        local_experts_ptr + offs_e * local_experts_stride_0,
        mask=offs_e < num_local_experts,
        other=-1,
    )

    for k in tl.static_range(0, TOPK):
        topk_vals = tl.load(
            topk_indices_ptr + offs_m * topk_indices_stride_0 + k * topk_indices_stride_1,
            mask=(offs_m < num_tokens) & (k < top_k),
            other=-2,
        ).to(tl.int16)
        topk_w = tl.load(
            topk_weights_ptr + offs_m * topk_weights_stride_0 + k * topk_weights_stride_1,
            mask=(offs_m < num_tokens) & (k < top_k),
            other=0.0,
        )

        match = (
            (topk_vals[:, None] == local_exp[None, :])
            & (offs_m[:, None] < num_tokens)
            & (offs_e[None, :] < num_local_experts)
            & (k < top_k)
        )
        counter_ptrs = (
            counters_ptr
            + offs_e[None, :]
            + tl.zeros((BLOCK_M, 1), tl.int32)
        )
        epd_idx = tl.atomic_add(
            counter_ptrs,
            tl.full((BLOCK_M, LOCAL_EXPERTS), 1, tl.int32),
            sem="relaxed",
            mask=match,
        )
        tl.store(
            mapping_ptr + offs_m[:, None] * mapping_stride_0 + offs_e[None, :] * mapping_stride_1,
            epd_idx,
            mask=match,
        )
        tl.store(
            routing_local_ptr
            + offs_m[:, None] * routing_local_stride_0
            + offs_e[None, :] * routing_local_stride_1,
            topk_w[:, None] + tl.zeros((1, LOCAL_EXPERTS), tl.float32),
            mask=match,
        )


def _ceil_pow2_at_least_1(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


class _RoutingWeightGradient(torch.autograd.Function):
    """Connect weights written by the metadata kernel to the source scores."""

    @staticmethod
    def forward(ctx, topk_weights, topk_indices, local_experts, routing_weights):
        ctx.save_for_backward(topk_indices, local_experts)
        ctx.input_dtype = topk_weights.dtype
        return routing_weights

    @staticmethod
    def backward(ctx, grad_routing_weights):
        topk_indices, local_experts = ctx.saved_tensors
        matches = topk_indices.unsqueeze(-1) == local_experts.reshape(1, 1, -1)
        grad_scores = (grad_routing_weights.float().unsqueeze(1) * matches).sum(-1)
        return grad_scores.to(ctx.input_dtype), None, None, None


def build_post_dispatch_mapping_fused(
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    local_experts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build post-dispatch mapping without the intermediate bool map.

    This keeps the same public output contract as ``build_post_dispatch_mapping``:
    mapping values are compact EPD token indices and routing weights are bf16.
    Token order inside each expert bucket may differ from the legacy serial scan,
    but all downstream kernels consume the same mapping consistently.
    """
    num_tokens, top_k = topk_indices.shape
    num_local_experts = int(local_experts.numel())
    device = topk_indices.device

    if num_tokens == 0:
        return (
            torch.zeros(0, num_local_experts, dtype=torch.int32, device=device),
            torch.zeros(0, num_local_experts, dtype=torch.bfloat16, device=device),
            0,
        )

    if top_k > 16:
        raise ValueError(
            f"post_dispatch Triton fused path supports top_k <= 16, got {top_k}"
        )

    topk_i16 = topk_indices.to(device=device, dtype=torch.int16).contiguous()
    topk_w_bf16 = topk_weights.to(device=device, dtype=torch.bfloat16).contiguous()
    local_exp = local_experts.to(device=device, dtype=torch.int16).contiguous()

    counts = torch.zeros(num_local_experts, dtype=torch.int32, device=device)
    block_m = 64
    local_expanded = _ceil_pow2_at_least_1(num_local_experts)
    topk_expanded = _ceil_pow2_at_least_1(top_k)
    grid = (triton.cdiv(num_tokens, block_m),)
    _count_post_dispatch_matches_kernel[grid](
        counts,
        topk_i16,
        local_exp,
        num_tokens,
        top_k,
        num_local_experts,
        topk_i16.stride(0),
        topk_i16.stride(1),
        local_exp.stride(0),
        TOPK=topk_expanded,
        LOCAL_EXPERTS=local_expanded,
        BLOCK_M=block_m,
    )

    offsets = torch.empty_like(counts)
    offsets[0] = 0
    if num_local_experts > 1:
        offsets[1:] = counts[:-1].cumsum(0)
    num_epd_tokens = int(counts.sum().item())

    mapping = torch.full(
        (num_tokens, num_local_experts), -1, dtype=torch.int32, device=device,
    )
    rw_local = torch.zeros(
        num_tokens, num_local_experts, dtype=torch.bfloat16, device=device,
    )
    counters = offsets.clone()
    _fill_post_dispatch_mapping_kernel[grid](
        mapping,
        rw_local,
        counters,
        topk_i16,
        topk_w_bf16,
        local_exp,
        num_tokens,
        top_k,
        num_local_experts,
        mapping.stride(0),
        mapping.stride(1),
        rw_local.stride(0),
        rw_local.stride(1),
        topk_i16.stride(0),
        topk_i16.stride(1),
        topk_w_bf16.stride(0),
        topk_w_bf16.stride(1),
        local_exp.stride(0),
        TOPK=topk_expanded,
        LOCAL_EXPERTS=local_expanded,
        BLOCK_M=block_m,
    )
    if torch.is_grad_enabled() and topk_weights.requires_grad:
        rw_local = _RoutingWeightGradient.apply(
            topk_weights, topk_indices, local_experts, rw_local,
        )
    return mapping, rw_local, num_epd_tokens


def build_post_dispatch_mapping(
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    local_experts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build int32 mapping and bf16 routing weights for sm120 gate/down.

    Returns:
        mapping: (num_tokens, num_local_experts), epd index or -1
        routing_weights: (num_tokens, num_local_experts), bf16
        num_epd_tokens: total activated (token, expert) pairs on this rank
    """
    return build_post_dispatch_mapping_fused(
        topk_indices, topk_weights, local_experts,
    )


_CHECK_PRECONDITIONS = os.environ.get('HEXA_MOE_CHECK', '0') not in ('0', '', 'false')


def build_epd_mapping_grouped(
    expert_ids: torch.Tensor,      # int, (num_rows,): each row's local expert
    routing_weights: torch.Tensor, # float, (num_rows,)
    num_local_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Mapping for rows already grouped by expert, one expert per row.

    `build_post_dispatch_mapping` hands out EPD slots with an `atomicAdd`, so
    the order inside an expert's bucket is whatever the race produces. That is
    fine on its own: every kernel downstream reads the same mapping. It is not
    fine for a caller that has already permuted its rows into EPD order and
    intends to scatter the result back by its own index, because the two orders
    only usually agree -- measured identity on 2 of 3 identical calls, which is
    the worst kind of wrong.

    When the rows are already grouped the mapping is the identity, so build it
    directly and let the row order be the one source of truth.
    """
    num_rows = expert_ids.shape[0]
    device = expert_ids.device
    # Shape is free to check. The value preconditions are not -- reading them
    # back costs a device sync on every step -- so they sit behind
    # `HEXA_MOE_CHECK=1`. They are worth having at all because violating either
    # is silent: the mapping still builds, the kernels still run, and the answer
    # is just wrong.
    assert expert_ids.dim() == 1 and routing_weights.shape[0] == num_rows, (
        f'expected one expert id and weight per row, got {tuple(expert_ids.shape)} '
        f'and {tuple(routing_weights.shape)}')
    if _CHECK_PRECONDITIONS and num_rows > 0:
        assert bool((expert_ids >= 0).all() and (expert_ids < num_local_experts).all()), (
            'expert ids out of range for this rank')
        assert bool((expert_ids[1:] >= expert_ids[:-1]).all()), (
            'rows are not grouped by expert: `build_epd_mapping_grouped` assumes '
            'the caller has already put them in EPD order, and the per-expert row '
            'ranges the weight-gradient kernels scan are contiguous only then')
    rows = torch.arange(num_rows, device=device)
    mapping = torch.full(
        (num_rows, num_local_experts), -1, dtype=torch.int32, device=device,
    )
    mapping[rows, expert_ids] = rows.to(torch.int32)
    weights = torch.zeros(
        (num_rows, num_local_experts), dtype=torch.bfloat16, device=device,
    )
    weights[rows, expert_ids] = routing_weights.to(torch.bfloat16)
    return mapping, weights, num_rows
