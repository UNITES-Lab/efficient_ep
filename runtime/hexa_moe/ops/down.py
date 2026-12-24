import torch
from typing import Any, Tuple

from hexa_moe.backend.kernels_fwd_sm120 import fwd_down_sm120, fwd_down_fused_silu_up_sm120
from hexa_moe.backend.kernels_bwd_sm120 import (
    bwd_down_w_sm120,
    bwd_down_x_sm120,
    bwd_down_w_fused_silu_up_sm120,
)


def _require_sm120_kernels() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("down requires CUDA")
    major, minor = torch.cuda.get_device_capability()
    if major * 10 + minor < 90:
        raise RuntimeError(
            "gate_up/down training kernels require SM90+ (sm120 path), got "
            f"sm{major}{minor}"
        )


class DownOp(torch.autograd.Function):

    '''
        Down the intermediate states to the hidden states
    '''

    @staticmethod
    def forward(
        ctx: Any,
        intermediate_states: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
        expert_weights: torch.Tensor, # bf16, (num_local_experts, output_hidden_size, intermediate_size)
        post_dispatch_mapping: torch.Tensor,
        expert_rows: torch.Tensor = None,  # int32 [E_local, 2]: rows grouped by expert
    ) -> torch.Tensor:

        assert intermediate_states.dtype == torch.bfloat16
        assert post_dispatch_mapping.dtype == torch.int32
        assert expert_weights.dtype == torch.bfloat16

        num_tokens_epd, intermediate_size = intermediate_states.shape
        num_tokens_sfd, num_local_experts_ = post_dispatch_mapping.shape
        num_local_experts, output_hidden_size, intermediate_size_ = expert_weights.shape

        assert num_local_experts_ == num_local_experts and \
            intermediate_size_ == intermediate_size

        ctx.expert_rows = expert_rows
        ctx.save_for_backward(intermediate_states, expert_weights, post_dispatch_mapping)

        _require_sm120_kernels()
        output_hidden_states = torch.zeros(
            num_tokens_sfd, output_hidden_size, 
            dtype=torch.bfloat16, 
            device=intermediate_states.device
        )
        fwd_down_sm120(
            output_hidden_states,
            intermediate_states,
            expert_weights,
            post_dispatch_mapping,
        )
        return output_hidden_states

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor, # bf16, (num_tokens_sfd, output_hidden_size)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        intermediate_states, expert_weights, post_dispatch_mapping = ctx.saved_tensors

        _require_sm120_kernels()
        grad_intermediate = torch.zeros_like(intermediate_states)
        # `empty_like`, not `zeros_like`: the weight-gradient kernels end in a
        # plain `tl.store` and the grid covers the whole tensor, so every element
        # is written. Zeroing it first was ~15% of the training step's GPU time at
        # 512 experts, where each of these is 768 MiB.
        grad_weights = torch.empty_like(expert_weights)
        bwd_down_w_sm120(
            grad_weights,
            grad_output,
            intermediate_states,
            post_dispatch_mapping,
            ctx.expert_rows,
        )
        bwd_down_x_sm120(
            grad_intermediate,
            grad_output,
            expert_weights,
            post_dispatch_mapping,
        )
        return grad_intermediate, grad_weights, None, None


class FusedSiluUpDownOp(torch.autograd.Function):
    """
    SiLU 分支输出 ⊙ up 分支输出后接 down 投影。
    前向在 down 的 K 维 matmul 内对 silu/up 做逐元素乘，避免单独 materialize (silu*up)（降时延与带宽）。
    """

    @staticmethod
    def forward(
        ctx: Any,
        silu_out: torch.Tensor,
        up_out: torch.Tensor,
        expert_weights: torch.Tensor,
        post_dispatch_mapping: torch.Tensor,
        expert_rows: torch.Tensor = None,  # int32 [E_local, 2]
    ) -> torch.Tensor:
        assert silu_out.dtype == torch.bfloat16
        assert up_out.dtype == torch.bfloat16
        assert silu_out.shape == up_out.shape
        assert post_dispatch_mapping.dtype == torch.int32
        assert expert_weights.dtype == torch.bfloat16

        num_tokens_sfd, num_local_experts_ = post_dispatch_mapping.shape
        num_local_experts, output_hidden_size, intermediate_size_ = expert_weights.shape
        num_tokens_epd, intermediate_size = silu_out.shape

        assert num_local_experts_ == num_local_experts
        assert intermediate_size_ == intermediate_size

        ctx.expert_rows = expert_rows
        ctx.save_for_backward(silu_out, up_out, expert_weights, post_dispatch_mapping)

        _require_sm120_kernels()
        output_hidden_states = torch.zeros(
            num_tokens_sfd, output_hidden_size,
            dtype=torch.bfloat16,
            device=silu_out.device,
        )
        fwd_down_fused_silu_up_sm120(
            output_hidden_states,
            silu_out,
            up_out,
            expert_weights,
            post_dispatch_mapping,
        )
        return output_hidden_states

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        silu_out, up_out, expert_weights, post_dispatch_mapping = ctx.saved_tensors
        _require_sm120_kernels()
        grad_weights = torch.empty_like(expert_weights)
        bwd_down_w_fused_silu_up_sm120(
            grad_weights,
            grad_output,
            silu_out,
            up_out,
            post_dispatch_mapping,
            ctx.expert_rows,
        )
        grad_intermediate = torch.zeros_like(silu_out)
        bwd_down_x_sm120(
            grad_intermediate,
            grad_output,
            expert_weights,
            post_dispatch_mapping,
        )
        grad_silu = grad_intermediate * up_out
        grad_up = grad_intermediate * silu_out
        return grad_silu, grad_up, grad_weights, None, None


down_func = DownOp.apply
fused_silu_up_down_func = FusedSiluUpDownOp.apply
