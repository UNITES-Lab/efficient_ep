'''
    Distributed Inference Interface
        - Dispatch & Building MetaData & All-to-All
        - MoE Infer
        - All-to-All & Combine
'''

import torch
from typing import Any, List, Tuple
import torch.distributed as dist


def _a2a_split_sizes(t: torch.Tensor) -> List[int]:
    """PyTorch all_to_all_single expects list[int], not a CUDA tensor."""
    return [int(x) for x in t.cpu().tolist()]


def _a2a_split_sizes_pair(
    t1: torch.Tensor, t2: torch.Tensor
) -> Tuple[List[int], List[int]]:
    """Batch two CUDA tensors to CPU in one sync to avoid two separate D2H copies."""
    stacked = torch.stack([t1, t2]).cpu()
    return stacked[0].tolist(), stacked[1].tolist()


from hexa_moe.backend.kernels_dist_infer_metadata import (
    dist_infer_build_activated_ep_ranks,
    dist_infer_build_metadata_dispatch,
    dist_infer_data_movement,
    dist_infer_build_per_local_expert_workload,
    dist_infer_build_metadata_compute,
    dist_infer_cross_rank_aggregation,
)

from hexa_moe.backend.kernels_infer_compute import (
    infer_gate_silu_up_weight,
    infer_gate_silu,
    infer_up_weight,
    infer_down,
)

BLOCK_SIZE_FIXED = 128


class DispatchInferOp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor, # bf16, (num_tokens, hidden_size)
        topk_indices: torch.Tensor, # int64, (num_tokens, top_k)
        topk_weights: torch.Tensor, # fp32, (num_tokens, top_k)
        num_routed_experts: int, # int, number of routed experts
        expert_layout: torch.Tensor | None = None, # int16, (ep_group_size, num_experts_per_rank)
        ep_group: dist.ProcessGroup | None = None, # EP group, size <= world size
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        '''
            The dtype of topk_indices is fixed to int64 to avoid all-to-all dtype convention issues.
            The dtype of topk_weights is fixed to fp32 to avoid router precision convertion issues.
            The dtype of expert_layout is fixed to int16 to save on-chip memory allocation, as
                it is not required in cross-rank communication.
        '''

        assert len(hidden_states.shape) == 2, \
            "hidden_states must be a 2D tensor"
        assert len(topk_indices.shape) == 2, \
            "topk_indices must be a 2D tensor"
        assert len(topk_weights.shape) == 2, \
            "topk_weights must be a 2D tensor"
        assert hidden_states.shape[0] == topk_indices.shape[0] == topk_weights.shape[0], \
            "hidden_states.shape[0], topk_indices.shape[0], topk_weights.shape[0] must be equal"
        assert hidden_states.dtype == torch.bfloat16, \
            "hidden_states must be of type bfloat16"
        assert topk_indices.dtype == torch.int64, \
            "topk_indices must be of type int64"
        assert topk_weights.dtype == torch.float32, \
            "topk_weights must be of type fp32"
        if ep_group is not None:
            assert ep_group.size() <= dist.get_world_size(), \
                "ep_group must be a subset of the world size"
        else:
            # Use world as ep group
            ep_group = dist.group.WORLD
        if expert_layout is not None:
            assert len(expert_layout.shape) == 2, \
                "expert_layout must be a 2D tensor"
            assert expert_layout.dtype == torch.int16, \
                "expert_layout must be of type int64"
            assert expert_layout.shape[0] == ep_group.size(), \
                "expert_layout.shape[0] must be equal to ep_group.size()"
            assert expert_layout.numel() == num_routed_experts, \
                "expert_layout.numel() must be equal to num_routed_experts"
        else:
            assert num_routed_experts > 0, \
                "num_routed_experts must be greater than 0"
            assert num_routed_experts % ep_group.size() == 0, \
                "num_routed_experts must be divisible by ep_group.size()"
            expert_layout = torch.arange(
                num_routed_experts, 
                dtype=torch.int16, device=topk_indices.device
            ).reshape(ep_group.size(), -1)

        ep_group_size, num_experts_per_rank = expert_layout.shape
        num_tokens, top_k = topk_indices.shape
        _, hidden_size = hidden_states.shape
        # Get local experts from the expert layout
        local_rank_id = dist.get_rank(ep_group)
        local_experts = expert_layout[local_rank_id, :]

        num_uint8_for_ep_rank = (ep_group_size + 7) // 8
        activated_ep_ranks = torch.zeros(
            num_tokens, num_uint8_for_ep_rank,
            dtype=torch.uint8, device=topk_indices.device
        )
        dist_infer_build_activated_ep_ranks(
            activated_ep_ranks,
            topk_indices,
            expert_layout,
        )

        r = torch.arange(ep_group_size, device=topk_indices.device, dtype=torch.long)
        byte_idx = r // 8
        shift = 7 - (r % 8)
        bits = ((activated_ep_ranks[:, byte_idx].to(torch.int64) >> shift) & 1)
        per_ep_rank_num_tokens_src = bits.sum(dim=0)
        assert per_ep_rank_num_tokens_src.numel() == ep_group_size, \
            "per_ep_rank_num_tokens_src must be equal to ep_group_size"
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
            dtype=torch.int64, device=topk_indices.device
        )
        dist_infer_build_metadata_dispatch(
            mapping_tiles,
            cumsumed_num_tokens_per_rank,
            cumsumed_num_tiles_per_rank,
            activated_ep_ranks,
        )

        # All-to-All communication
        # First build the dst tensors per rank
        # by gathering the workload from each EP rank
        per_ep_rank_num_tokens_dst = torch.zeros(
            ep_group_size,
            dtype=torch.int64, device=topk_indices.device
        )
        dist.all_to_all_single(
            per_ep_rank_num_tokens_dst,
            per_ep_rank_num_tokens_src,
            group=ep_group,
            async_op=False
        )

        # build all-to-all destination
        out_sizes, in_sizes = _a2a_split_sizes_pair(
            per_ep_rank_num_tokens_dst, per_ep_rank_num_tokens_src
        )
        num_epd_tokens_dst = sum(out_sizes)
        hidden_states_dst = torch.zeros(
            num_epd_tokens_dst, hidden_size,
            dtype=hidden_states.dtype, device=hidden_states.device
        )

        hidden_states_src = torch.zeros(
            num_epd_tokens_src, hidden_size,
            dtype=hidden_states.dtype, device=hidden_states.device
        )
        dist_infer_data_movement(
            hidden_states_src, hidden_states, mapping_tiles
        )
        h1 = dist.all_to_all_single(
            hidden_states_dst,
            hidden_states_src,
            output_split_sizes=out_sizes,
            input_split_sizes=in_sizes,
            group=ep_group,
            async_op=True,
        )

        topk_indices_dst = torch.zeros(
            num_epd_tokens_dst, top_k,
            dtype=topk_indices.dtype, device=topk_indices.device
        )
        topk_indices_src = torch.zeros(
            num_epd_tokens_src, top_k,
            dtype=topk_indices.dtype, device=topk_indices.device
        )
        dist_infer_data_movement(
            topk_indices_src, topk_indices, mapping_tiles
        )
        h2 = dist.all_to_all_single(
            topk_indices_dst,
            topk_indices_src,
            output_split_sizes=out_sizes,
            input_split_sizes=in_sizes,
            group=ep_group,
            async_op=True,
        )

        topk_weights_dst = torch.zeros(
            num_epd_tokens_dst, top_k,
            dtype=topk_weights.dtype, device=topk_weights.device
        )
        topk_weights_src = torch.zeros(
            num_epd_tokens_src, top_k,
            dtype=topk_weights.dtype, device=topk_weights.device
        )        
        dist_infer_data_movement(
            topk_weights_src, topk_weights, mapping_tiles
        )
        h3 = dist.all_to_all_single(
            topk_weights_dst,
            topk_weights_src,
            output_split_sizes=out_sizes,
            input_split_sizes=in_sizes,
            group=ep_group,
            async_op=True,
        )

        h1.wait()
        h2.wait()
        h3.wait()

        return hidden_states_dst, topk_indices_dst, topk_weights_dst, local_experts, \
            per_ep_rank_num_tokens_src, per_ep_rank_num_tokens_dst, mapping_tiles, \
            num_tokens


class ComputeInferOp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor, # bf16, (num_tokens, hidden_size)
        topk_indices: torch.Tensor, # int64, (num_tokens, top_k)
        topk_weights: torch.Tensor, # fp32, (num_tokens, top_k)
        gate_weights: torch.Tensor, # bf16, (num_local_experts, moe_intermediate_size, hidden_size)
        up_weights: torch.Tensor, # bf16, (num_local_experts, moe_intermediate_size, hidden_size)
        down_weights: torch.Tensor, # bf16, (num_local_experts, hidden_size, moe_intermediate_size)
        local_experts: torch.Tensor, # int16, (num_experts_per_rank)
        ep_group: dist.ProcessGroup | None = None, # EP group, size <= world size
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        num_tokens_sfd, hidden_size = hidden_states.shape
        moe_intermediate_size = gate_weights.shape[1]
        _, topk = topk_indices.shape
        num_local_experts = local_experts.numel()

        assert len(hidden_states.shape) == 2, \
            "hidden_states must be a 2D tensor"
        assert len(topk_indices.shape) == 2, \
            "topk_indices must be a 2D tensor"
        assert len(topk_weights.shape) == 2, \
            "topk_weights must be a 2D tensor"
        assert len(gate_weights.shape) == 3, \
            "gate_weights must be a 3D tensor"
        assert len(up_weights.shape) == 3, \
            "up_weights must be a 3D tensor"
        assert len(down_weights.shape) == 3, \
            "down_weights must be a 3D tensor"
        assert len(local_experts.shape) == 1, \
            "local_experts must be a 1D tensor"

        assert hidden_states.shape[0] == topk_indices.shape[0] == topk_weights.shape[0], \
            "hidden_states.shape[0], topk_indices.shape[0], topk_weights.shape[0] must be equal"
        assert topk_indices.shape[1] == topk_weights.shape[1], \
            "topk_indices.shape[1], topk_weights.shape[1] must be equal"
        assert gate_weights.shape[0] == up_weights.shape[0] == down_weights.shape[0] == \
            num_local_experts, \
            "gate_weights.shape[0], up_weights.shape[0], down_weights.shape[0] must be equal to num_local_experts"
        assert gate_weights.shape[1] == up_weights.shape[1] == down_weights.shape[2], \
            "gate_weights.shape[1], up_weights.shape[1], down_weights.shape[2] must be equal"
        assert gate_weights.shape[2] == up_weights.shape[2] == down_weights.shape[1] == hidden_size, \
            "gate_weights.shape[2], up_weights.shape[2], down_weights.shape[1] must be equal to hidden_size"

        assert hidden_states.dtype == gate_weights.dtype == \
            up_weights.dtype == down_weights.dtype == torch.bfloat16, \
            "hidden_states, gate_weights, up_weights, down_weights must be of type bfloat16"
        assert topk_indices.dtype == torch.int64, \
            "topk_indices must be of type int64"
        assert topk_weights.dtype == torch.float32, \
            "topk_weights must be of type fp32"
        if ep_group is not None:
            assert ep_group.size() <= dist.get_world_size(), \
                "ep_group must be a subset of the world size"
        else:
            # Use world as ep group
            ep_group = dist.group.WORLD

        # First build per local expert workload based on the topk indices
        per_local_expert_num_tokens = torch.zeros(
            num_local_experts,
            dtype=torch.int64, device=topk_indices.device
        )
        dist_infer_build_per_local_expert_workload(
            per_local_expert_num_tokens,
            topk_indices,
            local_experts,
        )

        # Then build metadata to guide the expert computing
        per_local_expert_num_tiles = (
            per_local_expert_num_tokens+ BLOCK_SIZE_FIXED - 1
        ) // BLOCK_SIZE_FIXED
        cumsumed_per_local_expert_num_tokens = torch.cumsum(
            per_local_expert_num_tokens.to(torch.int64), dim=0
        )
        cumsumed_per_local_expert_num_tiles = torch.cumsum(
            per_local_expert_num_tiles.to(torch.int64), dim=0
        )

        num_epd_tokens = cumsumed_per_local_expert_num_tokens[-1].item()
        num_tiles = cumsumed_per_local_expert_num_tiles[-1].item()
        mapping_tiles = - torch.ones(
            num_tiles, 1 + 2 * BLOCK_SIZE_FIXED, 
            dtype=torch.int64, device=topk_indices.device
        )
        tiled_weights = torch.ones(
            num_tiles, BLOCK_SIZE_FIXED,
            dtype=torch.float32, device=topk_indices.device
        )
        dist_infer_build_metadata_compute(
            mapping_tiles, tiled_weights, 
            cumsumed_per_local_expert_num_tokens,
            cumsumed_per_local_expert_num_tiles,
            topk_indices, topk_weights,
            local_experts
        )

        intermediate_states = torch.zeros(
            num_epd_tokens,
            moe_intermediate_size,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        output_hidden_states = torch.zeros(
            num_tokens_sfd,
            hidden_size,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        # infer_gate_silu(
        #     intermediate_states, hidden_states, gate_weights, mapping_tiles
        # )
        # infer_up_weight(
        #     intermediate_states, hidden_states, up_weights, mapping_tiles, tiled_weights
        # )
        infer_gate_silu_up_weight(
            intermediate_states, hidden_states, gate_weights, up_weights, mapping_tiles, tiled_weights
        )
        infer_down(
            output_hidden_states, intermediate_states, down_weights, mapping_tiles
        )

        return output_hidden_states


class CombineInferOp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor, # bf16, (num_epd_tokens, hidden_size)
        topk_indices: torch.Tensor, # int64, (num_epd_tokens, top_k)
        topk_weights: torch.Tensor, # fp32, (num_epd_tokens, top_k)
        per_ep_rank_num_tokens_src: torch.Tensor, # int64, (ep_group_size)
        per_ep_rank_num_tokens_dst: torch.Tensor, # int64, (ep_group_size)
        mapping_tiles: torch.Tensor, # int64, (num_tiles, 1 + 2 * BLOCK_SIZE_FIXED)
        num_tokens: int, # int, number of tokens
        expert_layout: torch.Tensor | None = None, # int16, (ep_group_size, num_experts_per_rank)
        ep_group: dist.ProcessGroup | None = None, # EP group, size <= world size
    ) -> torch.Tensor:

        _, hidden_size = hidden_states.shape
        _, topk = topk_indices.shape

        assert hidden_states.shape[0] == topk_indices.shape[0] == topk_weights.shape[0] == \
            per_ep_rank_num_tokens_dst.sum().item(), \
            "hidden_states, topk rows must equal per_ep_rank_num_tokens_dst.sum()"
        assert per_ep_rank_num_tokens_src.numel() == \
            per_ep_rank_num_tokens_dst.numel() == expert_layout.shape[0], \
            "per_ep_rank_num_tokens_src.numel(), per_ep_rank_num_tokens_dst.numel() must be equal to expert_layout.shape[0]"
        assert topk_indices.shape[1] == topk_weights.shape[1], \
            "topk_indices.shape[1], topk_weights.shape[1] must be equal"
        assert hidden_states.dtype == torch.bfloat16, \
            "hidden_states must be of type bfloat16"
        assert topk_indices.dtype == torch.int64, \
            "topk_indices must be of type int64"
        assert topk_weights.dtype == torch.float32, \
            "topk_weights must be of type fp32"
        if ep_group is not None:
            assert ep_group.size() <= dist.get_world_size(), \
                "ep_group must be a subset of the world size"
        else:
            # Use world as ep group
            ep_group = dist.group.WORLD
        
        # Inverse of Dispatch data all_to_all: input rows sum(dst); splits must be dst in / src out.
        out_sizes, in_sizes = _a2a_split_sizes_pair(
            per_ep_rank_num_tokens_src, per_ep_rank_num_tokens_dst
        )
        hidden_states_dst = torch.zeros(
            per_ep_rank_num_tokens_src.sum().item(), hidden_size,
            dtype=hidden_states.dtype, device=hidden_states.device
        )
        h1 = dist.all_to_all_single(
            hidden_states_dst,
            hidden_states,
            output_split_sizes=out_sizes,
            input_split_sizes=in_sizes,
            group=ep_group,
            async_op=True,
        )
        h1.wait()

        hidden_states_output = torch.zeros(
            num_tokens, hidden_size,
            dtype=hidden_states.dtype, device=hidden_states.device
        )

        dist_infer_cross_rank_aggregation(
            hidden_states_output, hidden_states_dst, mapping_tiles,
        )

        return hidden_states_output


dispatch_infer_op = DispatchInferOp.apply
compute_infer_op = ComputeInferOp.apply
combine_infer_op = CombineInferOp.apply


def compute_infer_from_counts(
    hidden_states,          # bf16, (num_tokens_sfd, hidden_size)
    topk_indices,           # int64, (num_tokens_sfd, top_k), local expert ids, -1 elsewhere
    topk_weights,           # fp32,  (num_tokens_sfd, top_k)
    gate_weights,           # bf16,  (num_local_experts, moe_intermediate_size, hidden_size)
    up_weights,
    down_weights,           # bf16,  (num_local_experts, hidden_size, moe_intermediate_size)
    local_experts,          # int16, (num_local_experts)
    per_local_expert_counts,  # sequence[int] on the HOST: tokens routed to each local expert
    _cache={},
):
    """`compute_infer_op` for a transport layer that already counted the tokens.

    An all-to-all has to know how many tokens each local expert receives before
    it can lay them out, so it has already computed exactly the histogram this
    kernel needs. DeepEP, for instance, hands it back on the handle as
    `num_recv_tokens_per_expert_list` -- on the host, already synchronised.

    Recomputing it costs more than the expert GEMMs do at decode. Measured per
    layer at 2 SFD rows on H100:

        workload kernel   0.048 ms
        two cumsums       0.045 ms
        two .item() syncs 0.023 ms
        ------------------------------
        the two GEMMs     0.092 ms

    So this variant takes the histogram, does both prefix sums on the host (64
    elements, microseconds), and ships them in a single H2D copy. It removes
    four kernel launches and both device syncs per layer, and `num_epd_tokens`
    and `num_tiles` are known without ever reading back from the GPU.

    Inference only -- no autograd, no gradient bookkeeping.
    """
    import numpy as np

    num_tokens_sfd, hidden_size = hidden_states.shape
    moe_intermediate_size = gate_weights.shape[1]
    device = hidden_states.device

    counts = np.asarray(per_local_expert_counts, dtype=np.int64)
    cum_tokens = np.cumsum(counts)
    cum_tiles = np.cumsum((counts + BLOCK_SIZE_FIXED - 1) // BLOCK_SIZE_FIXED)
    num_epd_tokens = int(cum_tokens[-1])
    num_tiles = int(cum_tiles[-1])

    # One pinned staging buffer, reused across layers, so the two prefix sums
    # cross the bus as a single asynchronous copy.
    key = (counts.size, device)
    staging = _cache.get(key)
    if staging is None:
        staging = torch.empty((2, counts.size), dtype=torch.int64, pin_memory=True)
        _cache[key] = staging
    staging[0].copy_(torch.from_numpy(cum_tokens))
    staging[1].copy_(torch.from_numpy(cum_tiles))
    dev_sums = staging.to(device, non_blocking=True)
    cumsumed_num_tokens, cumsumed_num_tiles = dev_sums[0], dev_sums[1]

    # `mapping_tiles` must start at -1: the kernels use a negative index as the
    # "this lane is padding" predicate, and only real lanes get written.
    mapping_tiles = torch.full((num_tiles, 1 + 2 * BLOCK_SIZE_FIXED), -1,
                               dtype=torch.int64, device=device)
    # `tiled_weights` needs no fill -- lanes whose index is negative are masked
    # out at the store, so whatever is in them never reaches memory.
    tiled_weights = torch.empty((num_tiles, BLOCK_SIZE_FIXED),
                                dtype=torch.float32, device=device)
    dist_infer_build_metadata_compute(
        mapping_tiles, tiled_weights,
        cumsumed_num_tokens, cumsumed_num_tiles,
        topk_indices, topk_weights, local_experts,
    )

    # Every row in `[0, num_epd_tokens)` is written by the gate/up kernel, so
    # this one needs no fill either. The output does: `infer_down` accumulates
    # a token's experts into it with `atomic_add`.
    intermediate_states = torch.empty((num_epd_tokens, moe_intermediate_size),
                                      dtype=hidden_states.dtype, device=device)
    output_hidden_states = torch.zeros((num_tokens_sfd, hidden_size),
                                       dtype=hidden_states.dtype, device=device)
    infer_gate_silu_up_weight(intermediate_states, hidden_states,
                              gate_weights, up_weights, mapping_tiles, tiled_weights)
    infer_down(output_hidden_states, intermediate_states, down_weights, mapping_tiles)
    return output_hidden_states
