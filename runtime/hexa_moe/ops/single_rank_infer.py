'''
    Single-Rank Inference Interface
        - Building MetaData
        - MoE Infer
            - Gate & Up & Activation
            - Down
            - Fused expert weights modulation on the intermediate states
'''

import torch
from typing import Any, Tuple

from hexa_moe.backend.kernels_infer_metadata import (
    infer_build_per_expert_workload,
    infer_build_metadata,
)

from hexa_moe.backend.kernels_infer_compute import (
    infer_gate_silu_up_weight,
    infer_gate_silu,
    infer_up_weight,
    infer_down,
)

BLOCK_SIZE_FIXED = 128


class MetaDataInferOp(torch.autograd.Function):

    '''
        Building MetaData for single-rank inference
    '''

    @staticmethod
    def forward(
        ctx: Any,
        topk_indices: torch.Tensor, # int64, (num_tokens, top_k)
        topk_weights: torch.Tensor, # fp32, (num_tokens, top_k)
        num_routed_experts
    ) -> Tuple[torch.int64, torch.Tensor, torch.Tensor, torch.Tensor]:

        assert topk_indices.shape == topk_weights.shape, \
            "topk_indices and topk_weights must have the same shape"
        assert topk_indices.dtype == torch.int64, \
            "topk_indices must be of type int64"
        assert topk_weights.dtype == torch.float32, \
            "topk_weights must be of type fp32"
        assert num_routed_experts > 0, \
            "num_routed_experts must be greater than 0"

        num_tokens, top_k = topk_indices.shape
        assert top_k <= num_routed_experts, \
            "top_k must be less than or equal to num_routed_experts"

        per_expert_workload = torch.zeros(
            num_routed_experts, 
            dtype=torch.int64, device=topk_indices.device
        )
        infer_build_per_expert_workload(
            per_expert_workload, topk_indices
        )

        per_expert_num_tiles = (per_expert_workload + BLOCK_SIZE_FIXED - 1) // BLOCK_SIZE_FIXED
        cumsumed_per_expert_num_tokens = torch.cumsum(
            per_expert_workload.to(torch.int64), dim=0
        )
        cumsumed_per_expert_num_tiles = torch.cumsum(
            per_expert_num_tiles.to(torch.int64), dim=0
        )
        num_tiles = cumsumed_per_expert_num_tiles[-1].item()
        num_epd_tokens = cumsumed_per_expert_num_tokens[-1].item()
        mapping_tiles = - torch.ones(
            num_tiles, 1 + 2 * BLOCK_SIZE_FIXED, 
            dtype=torch.int64, device=topk_indices.device
        )
        tiled_weights = torch.ones(
            num_tiles, BLOCK_SIZE_FIXED,
            dtype=torch.float32, device=topk_indices.device
        )
        infer_build_metadata(
            mapping_tiles, tiled_weights, 
            cumsumed_per_expert_num_tokens, cumsumed_per_expert_num_tiles,
            topk_indices, topk_weights
        )

        return num_epd_tokens, per_expert_workload, mapping_tiles, tiled_weights


class MoEInferOp(torch.autograd.Function):

    '''
        MoE Infer
            - Gate & Up & Activation
            - Down
            - Fused expert weights modulation on the intermediates
    '''

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor, # bf16, (num_tokens, hidden_size)
        gate_proj: torch.Tensor, # bf16, (num_routed_experts, moe_intermediate_size, hidden_size)
        up_proj: torch.Tensor, # bf16, (num_routed_experts, moe_intermediate_size, hidden_size)
        down_proj: torch.Tensor, # bf16, (num_routed_experts, hidden_size, moe_intermediate_size)
        num_epd_tokens: int,
        mapping_tiles: torch.Tensor, # int64, (num_tiles, 1 + 2 * BLOCK_SIZE_FIXED)
        tiled_weights: torch.Tensor, # fp32, (num_tiles, BLOCK_SIZE_FIXED)
    ) -> torch.Tensor:

        assert x.dtype == torch.bfloat16
        assert gate_proj.dtype == torch.bfloat16
        assert up_proj.dtype == torch.bfloat16
        assert mapping_tiles.dtype == torch.int64
        assert tiled_weights.dtype == torch.float32

        assert x.ndim == 2
        assert gate_proj.ndim == 3
        assert up_proj.ndim == 3
        assert mapping_tiles.ndim == 2
        assert tiled_weights.ndim == 2

        num_tokens, hidden_size = x.shape
        num_routed_experts, moe_intermediate_size = gate_proj.shape[0], gate_proj.shape[1]
        num_tiles = mapping_tiles.shape[0]

        assert gate_proj.shape[2] == hidden_size
        assert up_proj.shape == (num_routed_experts, moe_intermediate_size, hidden_size)
        assert down_proj.shape == (num_routed_experts, hidden_size, moe_intermediate_size)
        assert mapping_tiles.shape[1] == 1 + 2 * BLOCK_SIZE_FIXED
        assert tiled_weights.shape == (num_tiles, BLOCK_SIZE_FIXED)

        y = torch.zeros(
            num_epd_tokens, moe_intermediate_size,
            dtype=torch.bfloat16, device=x.device
        )
        infer_gate_silu_up_weight(
            y, x, gate_proj, up_proj, mapping_tiles, tiled_weights
        )
        # infer_gate_silu(
        #     y, x, gate_proj, mapping_tiles
        # )
        # infer_up_weight(
        #     y, x, up_proj, mapping_tiles, tiled_weights
        # )

        output = torch.zeros_like(x)
        infer_down(
            output, y, down_proj, mapping_tiles
        )

        return output


metadata_infer_op = MetaDataInferOp.apply
moe_infer_op = MoEInferOp.apply