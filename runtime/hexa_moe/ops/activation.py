import torch
import torch.distributed as dist
from typing import Any, Tuple

import torch.nn.functional as F

from hexa_moe.backend.kernels_fwd_silu import fwd_silu
from hexa_moe.backend.kernels_bwd_silu import bwd_silu


class SiluOp(torch.autograd.Function):

    '''
        Apply the SiLU activation function to the hidden states
    '''

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
        mapping_2d_indices: torch.Tensor, # int32, (num_tokens_sfd, num_local_experts)
        mapping_2d_weights: torch.Tensor, # bf16, (num_tokens_sfd, num_local_experts)
        row_weights: torch.Tensor = None, # fp32, (num_tokens_epd): one weight per row
    ) -> torch.Tensor:
        # With the rows grouped by expert each row has exactly one owning expert,
        # so the router weight is a vector and this is plain elementwise work,
        # independent of the expert count. The matrix form below has to scan
        # `num_local_experts` columns per row to find the one that is set.
        if row_weights is not None:
            ctx.row_weights = row_weights
            ctx.save_for_backward(x, mapping_2d_indices, mapping_2d_weights)
            from deep_gemm import silu_scale
            return silu_scale(x, row_weights)
        ctx.row_weights = None

        assert x.dtype == torch.bfloat16
        assert mapping_2d_indices.dtype == torch.int32
        assert mapping_2d_weights.dtype == torch.bfloat16

        y = torch.zeros_like(x)
        if x.shape[0] == 0:
            ctx.save_for_backward(x, mapping_2d_indices, mapping_2d_weights)
            return y

        ctx.save_for_backward(x, mapping_2d_indices, mapping_2d_weights)

        # Launch the kernel
        fwd_silu(
            y, x, mapping_2d_indices, mapping_2d_weights,
        )

        return y

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
    ) -> Tuple[torch.Tensor, None, torch.Tensor]:

        x, mapping_2d_indices, mapping_2d_weights = ctx.saved_tensors

        if ctx.row_weights is not None:
            from deep_gemm import silu_scale_backward
            gx, gw = silu_scale_backward(grad_output, x, ctx.row_weights)
            return gx, None, None, gw

        grad_x = torch.zeros_like(x)
        grad_w = torch.zeros(
            mapping_2d_weights.shape,
            dtype=torch.float32,
            device=mapping_2d_weights.device,
        )

        # Launch the kernel
        bwd_silu(
            grad_x, grad_w, grad_output, x, mapping_2d_indices, mapping_2d_weights,
        )

        return grad_x, None, grad_w.to(mapping_2d_weights.dtype), None


silu_func = SiluOp.apply