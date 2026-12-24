'''
    Distributed training interface (EP), aligned with dist_infer.py APIs.

    - dispatch_train_op / combine_train_op mirror infer metadata + all_to_all.
    - compute_train_op: gate_up -> silu -> (silu⊙up fused into down Triton kernel) -> output.
'''

from typing import Any

import torch
import torch.distributed as dist

from hexa_moe.ops.dist_infer import (
    BLOCK_SIZE_FIXED,
    _a2a_split_sizes_pair,
)
from hexa_moe.backend.kernels_dist_infer_metadata import (
    dist_infer_build_activated_ep_ranks,
    dist_infer_build_metadata_dispatch,
    dist_infer_data_movement,
    dist_infer_cross_rank_aggregation,
)
from hexa_moe.ops.dist_train_utils import (
    dispatch_fuse_payload,
    dispatch_unfuse_payload,
    inverse_dist_infer_data_movement,
    inverse_dist_infer_cross_rank_aggregation,
    build_post_dispatch_mapping,
    build_epd_mapping_grouped,
)
from hexa_moe.ops.gate_up import gate_and_up_train_func, gate_and_up_train_fused_func
from hexa_moe.ops.activation import silu_func
from hexa_moe.ops.down import fused_silu_up_down_func


def _resolve_expert_layout(
    num_routed_experts: int,
    expert_layout: torch.Tensor | None,
    ep_group: dist.ProcessGroup,
    device: torch.device,
) -> torch.Tensor:
    if expert_layout is not None:
        return expert_layout
    ep_size = ep_group.size()
    assert num_routed_experts % ep_size == 0
    return torch.arange(
        num_routed_experts, dtype=torch.int16, device=device
    ).reshape(ep_size, -1)


def compute_train_op(
    hidden_states: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_weights: torch.Tensor,
    up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    local_experts: torch.Tensor,
    ep_group: dist.ProcessGroup | None = None,
    expert_rows: torch.Tensor = None,
    row_weights: torch.Tensor = None,
    w13: torch.Tensor = None,
    grouped_expert_ids: torch.Tensor = None,
) -> torch.Tensor:
    """Local MoE compute after EP dispatch (u6 gate_up + silu + down, sm120).

    `expert_rows` is `[num_local_experts, 2]` int32 giving each expert's
    `[start, end)` row range, valid only when the rows are grouped by expert.
    With it the weight-gradient kernels scan their own range instead of every
    row, which is what makes the reduction O(routed pairs).

    Pass `w13` (the fused `[E, 2I, H]` weight) instead of `gate_weights` and
    `up_weights` when it is the tensor that owns the gradient. Slicing it into
    two views outside the op costs a full-size `zeros_like`, a copy and an add
    per half in the backward, which is more traffic than the GEMMs.
    """
    del ep_group
    if hidden_states.shape[0] == 0:
        return hidden_states
    if grouped_expert_ids is not None:
        # Rows are already in EPD order, so the mapping is the identity and the
        # caller's own row order stays authoritative. See
        # `build_epd_mapping_grouped` for why deriving it instead is unsafe.
        post_dispatch_mapping, routing_weights, num_epd_tokens = build_epd_mapping_grouped(
            grouped_expert_ids, row_weights, int(local_experts.numel()),
        )
    else:
        post_dispatch_mapping, routing_weights, num_epd_tokens = build_post_dispatch_mapping(
            topk_indices, topk_weights, local_experts,
        )
    if w13 is not None:
        gate_output, up_output = gate_and_up_train_fused_func(
            hidden_states, w13, post_dispatch_mapping, num_epd_tokens, expert_rows,
        )
    else:
        gate_output, up_output = gate_and_up_train_func(
            hidden_states,
            gate_weights,
            up_weights,
            post_dispatch_mapping,
            num_epd_tokens,
            expert_rows,
        )
    activation_output = silu_func(
        gate_output, post_dispatch_mapping, routing_weights, row_weights,
    )
    return fused_silu_up_down_func(
        activation_output,
        up_output,
        down_weights,
        post_dispatch_mapping,
        expert_rows,
    )


class DispatchTrainOp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        num_routed_experts: int,
        expert_layout: torch.Tensor | None = None,
        ep_group: dist.ProcessGroup | None = None,
    ):
        ctx.set_materialize_grads(False)
        if ep_group is None:
            ep_group = dist.group.WORLD
        expert_layout = _resolve_expert_layout(
            num_routed_experts, expert_layout, ep_group, topk_indices.device
        )
        ep_group_size, _ = expert_layout.shape
        num_tokens, top_k = topk_indices.shape
        _, hidden_size = hidden_states.shape
        local_rank_id = dist.get_rank(ep_group)
        local_experts = expert_layout[local_rank_id, :]

        num_uint8_for_ep_rank = (ep_group_size + 7) // 8
        activated_ep_ranks = torch.zeros(
            num_tokens, num_uint8_for_ep_rank,
            dtype=torch.uint8, device=topk_indices.device,
        )
        dist_infer_build_activated_ep_ranks(
            activated_ep_ranks, topk_indices, expert_layout,
        )

        r = torch.arange(ep_group_size, device=topk_indices.device, dtype=torch.long)
        byte_idx = r // 8
        shift = 7 - (r % 8)
        bits = ((activated_ep_ranks[:, byte_idx].to(torch.int64) >> shift) & 1)
        per_ep_rank_num_tokens_src = bits.sum(dim=0)

        per_ep_rank_num_tiles = (
            per_ep_rank_num_tokens_src + BLOCK_SIZE_FIXED - 1
        ) // BLOCK_SIZE_FIXED
        cumsumed_num_tokens_per_rank = torch.cumsum(
            per_ep_rank_num_tokens_src.to(torch.int64), dim=0
        )
        cumsumed_num_tiles_per_rank = torch.cumsum(
            per_ep_rank_num_tiles.to(torch.int64), dim=0
        )
        num_tiles = cumsumed_num_tiles_per_rank[-1].item()
        num_epd_tokens_src = cumsumed_num_tokens_per_rank[-1].item()
        mapping_tiles = -torch.ones(
            num_tiles, 1 + 2 * BLOCK_SIZE_FIXED,
            dtype=torch.int64, device=topk_indices.device,
        )
        dist_infer_build_metadata_dispatch(
            mapping_tiles,
            cumsumed_num_tokens_per_rank,
            cumsumed_num_tiles_per_rank,
            activated_ep_ranks,
        )

        per_ep_rank_num_tokens_dst = torch.zeros(
            ep_group_size, dtype=torch.int64, device=topk_indices.device,
        )
        dist.all_to_all_single(
            per_ep_rank_num_tokens_dst,
            per_ep_rank_num_tokens_src,
            group=ep_group,
        )

        out_sizes, in_sizes = _a2a_split_sizes_pair(
            per_ep_rank_num_tokens_dst, per_ep_rank_num_tokens_src
        )
        num_epd_tokens_dst = sum(out_sizes)
        fused_width = hidden_size + 2 * top_k
        topk_indices_i16 = topk_indices.to(dtype=torch.int16).contiguous()
        topk_weights_bf16 = topk_weights.to(dtype=torch.bfloat16).contiguous()
        fused_tokens = torch.empty(
            num_tokens, fused_width,
            dtype=torch.bfloat16, device=hidden_states.device,
        )
        dispatch_fuse_payload(
            fused_tokens, hidden_states, topk_indices_i16, topk_weights_bf16,
        )
        fused_src = torch.empty(
            num_epd_tokens_src, fused_width,
            dtype=torch.bfloat16, device=hidden_states.device,
        )
        dist_infer_data_movement(fused_src, fused_tokens, mapping_tiles)
        fused_dst = torch.empty(
            num_epd_tokens_dst, fused_width,
            dtype=torch.bfloat16, device=hidden_states.device,
        )
        dist.all_to_all_single(
            fused_dst,
            fused_src,
            output_split_sizes=out_sizes,
            input_split_sizes=in_sizes,
            group=ep_group,
        )
        hidden_states_dst = torch.empty(
            num_epd_tokens_dst, hidden_size,
            dtype=hidden_states.dtype, device=hidden_states.device,
        )
        topk_indices_dst = torch.empty(
            num_epd_tokens_dst, top_k,
            dtype=torch.int16, device=topk_indices.device,
        )
        topk_weights_dst = torch.empty(
            num_epd_tokens_dst, top_k,
            dtype=torch.bfloat16, device=topk_weights.device,
        )
        if num_epd_tokens_dst > 0:
            dispatch_unfuse_payload(
                fused_dst, hidden_states_dst, topk_indices_dst, topk_weights_dst,
            )

        ctx.save_for_backward(
            mapping_tiles,
            per_ep_rank_num_tokens_src,
            per_ep_rank_num_tokens_dst,
        )
        ctx.num_tokens = num_tokens
        ctx.hidden_size = hidden_size
        ctx.top_k = top_k
        ctx.topk_weights_dtype = topk_weights.dtype
        ctx.ep_group = ep_group

        return (
            hidden_states_dst,
            topk_indices_dst,
            topk_weights_dst,
            local_experts,
            per_ep_rank_num_tokens_src,
            per_ep_rank_num_tokens_dst,
            mapping_tiles,
            num_tokens,
        )

    @staticmethod
    def backward(
        ctx,
        grad_hidden_dst,
        grad_topk_indices_dst,
        grad_topk_weights_dst,
        *_unused_grads,
    ):
        mapping_tiles, per_src, per_dst = ctx.saved_tensors
        ep_group = ctx.ep_group
        num_tokens = ctx.num_tokens

        out_sizes, in_sizes = _a2a_split_sizes_pair(per_dst, per_src)
        num_epd_src = sum(in_sizes)
        grad_hidden_src = torch.empty(
            num_epd_src,
            grad_hidden_dst.shape[1],
            dtype=grad_hidden_dst.dtype,
            device=grad_hidden_dst.device,
        )
        h1 = dist.all_to_all_single(
            grad_hidden_src,
            grad_hidden_dst,
            output_split_sizes=in_sizes,
            input_split_sizes=out_sizes,
            group=ep_group,
            async_op=True,
        )
        handles = [h1]
        grad_topk_idx = grad_topk_w = None
        # All ranks must participate even when no routed rows use local scores.
        # Skipping the collective on an empty rank misaligns subsequent NCCL ops.
        if ctx.needs_input_grad[2] and grad_topk_weights_dst is None:
            grad_topk_weights_dst = torch.zeros(
                sum(out_sizes), ctx.top_k, dtype=torch.bfloat16,
                device=grad_hidden_dst.device,
            )
        if grad_topk_indices_dst is not None:
            grad_topk_src = torch.empty(
                num_epd_src,
                grad_topk_indices_dst.shape[1],
                dtype=grad_topk_indices_dst.dtype,
                device=grad_topk_indices_dst.device,
            )
            h2 = dist.all_to_all_single(
                grad_topk_src,
                grad_topk_indices_dst,
                output_split_sizes=in_sizes,
                input_split_sizes=out_sizes,
                group=ep_group,
                async_op=True,
            )
            handles.append(h2)
        if grad_topk_weights_dst is not None:
            grad_topk_src_w = torch.empty(
                num_epd_src,
                grad_topk_weights_dst.shape[1],
                dtype=grad_topk_weights_dst.dtype,
                device=grad_topk_weights_dst.device,
            )
            h3 = dist.all_to_all_single(
                grad_topk_src_w,
                grad_topk_weights_dst,
                output_split_sizes=in_sizes,
                input_split_sizes=out_sizes,
                group=ep_group,
                async_op=True,
            )
            handles.append(h3)
        for h in handles:
            h.wait()
        grad_hidden = inverse_dist_infer_data_movement(
            grad_hidden_src, mapping_tiles, num_tokens,
        )
        if grad_topk_indices_dst is not None:
            grad_topk_idx = inverse_dist_infer_data_movement(
                grad_topk_src, mapping_tiles, num_tokens,
            )
        if grad_topk_weights_dst is not None:
            grad_topk_w = inverse_dist_infer_data_movement(
                grad_topk_src_w, mapping_tiles, num_tokens,
            )
            if grad_topk_w.dtype != ctx.topk_weights_dtype:
                grad_topk_w = grad_topk_w.to(ctx.topk_weights_dtype)

        return grad_hidden, grad_topk_idx, grad_topk_w, None, None, None


class CombineTrainOp(torch.autograd.Function):
    """EP combine: all-to-all + cross-rank aggregation.

    仅将需要反传的 ``hidden_states`` 接入 autograd；``idx_dst``/``w_dst``/``expert_layout``
    在本算子前向中未使用，若在 API 中作为占位输入会增加无用计算图边与 backward 开销。
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        per_ep_rank_num_tokens_src: torch.Tensor,
        per_ep_rank_num_tokens_dst: torch.Tensor,
        mapping_tiles: torch.Tensor,
        num_tokens: int,
        ep_group: dist.ProcessGroup | None = None,
    ) -> torch.Tensor:
        if ep_group is None:
            ep_group = dist.group.WORLD
        _, hidden_size = hidden_states.shape

        out_sizes, in_sizes = _a2a_split_sizes_pair(
            per_ep_rank_num_tokens_src, per_ep_rank_num_tokens_dst
        )
        hidden_states_dst = torch.zeros(
            per_ep_rank_num_tokens_src.sum().item(),
            hidden_size,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        dist.all_to_all_single(
            hidden_states_dst,
            hidden_states,
            output_split_sizes=out_sizes,
            input_split_sizes=in_sizes,
            group=ep_group,
        )

        hidden_states_output = torch.zeros(
            num_tokens, hidden_size,
            dtype=hidden_states.dtype, device=hidden_states.device,
        )
        dist_infer_cross_rank_aggregation(
            hidden_states_output, hidden_states_dst, mapping_tiles,
        )

        ctx.save_for_backward(
            mapping_tiles,
            per_ep_rank_num_tokens_src,
            per_ep_rank_num_tokens_dst,
        )
        ctx.combine_input_shape = hidden_states.shape
        ctx.num_tokens_epd_buf = hidden_states_dst.shape[0]
        ctx.ep_group = ep_group
        return hidden_states_output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mapping_tiles, per_src, per_dst = ctx.saved_tensors
        ep_group = ctx.ep_group
        num_tokens_epd_buf = ctx.num_tokens_epd_buf

        grad_epd_packed = inverse_dist_infer_cross_rank_aggregation(
            grad_output, mapping_tiles, num_tokens_epd_buf,
        )
        out_sizes, in_sizes = _a2a_split_sizes_pair(per_src, per_dst)
        grad_hidden = torch.empty(
            ctx.combine_input_shape,
            dtype=grad_epd_packed.dtype,
            device=grad_epd_packed.device,
        )
        dist.all_to_all_single(
            grad_hidden,
            grad_epd_packed,
            output_split_sizes=in_sizes,
            input_split_sizes=out_sizes,
            group=ep_group,
        )
        return grad_hidden, None, None, None, None, None


dispatch_train_op = DispatchTrainOp.apply
combine_train_op = CombineTrainOp.apply
