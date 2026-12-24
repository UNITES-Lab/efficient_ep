from typing import Any, Tuple

import torch

# Wrap this in a try-block with better error message and
# instructions for building the c++ operations.
try:
    import hexa_moe_ops as ops  # type: ignore
except ModuleNotFoundError as e:
    raise ModuleNotFoundError("No module named 'hexa_moe_ops'.") from e


class BuildVector(torch.autograd.Function):

    @staticmethod
    def forward(
            ctx: Any,
            selected_experts: torch.Tensor,
            num_routed_experts: int
    ) -> torch.Tensor:

        if selected_experts.dtype != torch.int32:
            selected_experts = selected_experts.to(dtype=torch.int32)
        assert selected_experts.ndimension() == 2, "selected_experts must be a 2D tensor"
        
        vector = torch.zeros(
            num_routed_experts, dtype=torch.int32, device=selected_experts.device)

        ops.build_vector(
            vector,
            selected_experts,
            selected_experts.size(0),
            selected_experts.size(1),
            num_routed_experts,
            vector.stride(0),
            selected_experts.stride(0),
            selected_experts.stride(1)
        )

        return vector


class BuildGraph(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: Any,
        selected_experts: torch.Tensor,
        num_routed_experts: int
    ) -> torch.Tensor:

        if selected_experts.dtype != torch.int32:
            selected_experts = selected_experts.to(dtype=torch.int32)
        assert selected_experts.ndimension() == 2, "selected_experts must be a 2D tensor"

        graph = torch.zeros(
            num_routed_experts, num_routed_experts, 
            dtype=torch.int32, device=selected_experts.device)

        ops.build_graph(
            graph,
            selected_experts,
            selected_experts.size(0),
            selected_experts.size(1),
            num_routed_experts,
            graph.stride(0),
            graph.stride(1),
            selected_experts.stride(0),
            selected_experts.stride(1)
        )

        return graph


build_vector = BuildVector.apply
build_graph = BuildGraph.apply