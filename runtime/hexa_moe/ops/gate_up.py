import torch
from typing import Any, Tuple

from hexa_moe.backend.kernels_fwd_sm120 import fwd_gate_up_sm120
from hexa_moe.backend.kernels_bwd_sm120 import bwd_gate_up_x_sm120, bwd_gate_up_w_sm120


def _require_sm120_kernels() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("gate_up requires CUDA")
    major, minor = torch.cuda.get_device_capability()
    if major * 10 + minor < 90:
        raise RuntimeError(
            "gate_up/down training kernels require SM90+ (sm120 path), got "
            f"sm{major}{minor}"
        )


def _alloc_gate_up_output(
    num_epd_tokens: int,
    output_hidden_size: int,
    device: torch.device,
) -> torch.Tensor:
    if num_epd_tokens <= 0:
        return torch.zeros(0, output_hidden_size, dtype=torch.bfloat16, device=device)
    return torch.zeros(
        num_epd_tokens, output_hidden_size, dtype=torch.bfloat16, device=device,
    )


class GateUpOp(torch.autograd.Function):

    '''
        Gate / Up the hidden states to the expert hidden states
    '''

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor, # bf16, (num_tokens, hidden_size)
        expert_weights: torch.Tensor, # bf16, (num_local_experts, output_hidden_size, hidden_size)
        post_dispatch_mapping: torch.Tensor, # int32, (num_tokens, num_local_experts)
        num_epd_tokens: int = -1,
        expert_rows: torch.Tensor = None,  # int32 [E_local, 2], rows grouped by expert
    ) -> torch.Tensor:

        assert hidden_states.dtype == torch.bfloat16
        assert expert_weights.dtype == torch.bfloat16
        assert post_dispatch_mapping.dtype == torch.int32

        assert hidden_states.ndim == 2
        assert expert_weights.ndim == 3
        assert post_dispatch_mapping.ndim == 2

        assert hidden_states.shape[1] == expert_weights.shape[2]
        assert post_dispatch_mapping.shape[0] == hidden_states.shape[0]

        _, output_hidden_size, _ = expert_weights.shape

        if num_epd_tokens < 0:
            num_epd_tokens = int((post_dispatch_mapping >= 0).sum().item())

        output_intermediate = _alloc_gate_up_output(
            num_epd_tokens, output_hidden_size, hidden_states.device,
        )

        ctx.save_for_backward(hidden_states, expert_weights, post_dispatch_mapping)
        ctx.expert_rows = expert_rows

        if num_epd_tokens == 0:
            return output_intermediate

        _require_sm120_kernels()
        fwd_gate_up_sm120(
            output_intermediate,
            hidden_states,
            expert_weights,
            post_dispatch_mapping,
        )

        return output_intermediate

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor, # bf16, (num_epd_tokens, output_hidden_size)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        hidden_states, expert_weights, post_dispatch_mapping = ctx.saved_tensors

        if grad_output.numel() == 0:
            return torch.zeros_like(hidden_states), torch.zeros_like(expert_weights), None, None

        _require_sm120_kernels()
        grad_x = torch.zeros_like(hidden_states)
        # `empty_like`, not `zeros_like`: the weight-gradient kernels end in a
        # plain `tl.store` and the grid covers the whole tensor, so every element
        # is written. Zeroing it first was ~15% of the training step's GPU time at
        # 512 experts, where each of these is 768 MiB.
        grad_w = torch.empty_like(expert_weights)
        bwd_gate_up_x_sm120(
            grad_x,
            grad_output,
            expert_weights,
            post_dispatch_mapping,
        )
        bwd_gate_up_w_sm120(
            grad_w,
            grad_output,
            hidden_states,
            post_dispatch_mapping,
            ctx.expert_rows,
        )

        return grad_x, grad_w, None, None, None


class GateAndUpTrainOp(torch.autograd.Function):
    """Single autograd node: gate_up + up on the same hidden (one num_epd sync)."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        gate_weights: torch.Tensor,
        up_weights: torch.Tensor,
        post_dispatch_mapping: torch.Tensor,
        num_epd_tokens: int,
        expert_rows: torch.Tensor = None,  # int32 [E_local, 2]: rows grouped by expert
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, output_hidden_size, _ = gate_weights.shape
        gate_out = _alloc_gate_up_output(
            num_epd_tokens, output_hidden_size, hidden_states.device,
        )
        up_out = _alloc_gate_up_output(
            num_epd_tokens, output_hidden_size, hidden_states.device,
        )
        ctx.expert_rows = expert_rows
        ctx.save_for_backward(
            hidden_states, gate_weights, up_weights, post_dispatch_mapping,
        )
        if num_epd_tokens > 0:
            _require_sm120_kernels()
            fwd_gate_up_sm120(
                gate_out, hidden_states, gate_weights, post_dispatch_mapping,
            )
            fwd_gate_up_sm120(
                up_out, hidden_states, up_weights, post_dispatch_mapping,
            )
        return gate_out, up_out

    @staticmethod
    def backward(
        ctx: Any,
        grad_gate: torch.Tensor,
        grad_up: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        hidden_states, gate_weights, up_weights, post_dispatch_mapping = ctx.saved_tensors
        _require_sm120_kernels()
        grad_x = torch.zeros_like(hidden_states)
        # `empty_like`, not `zeros_like`: the weight-gradient kernels end in a
        # plain `tl.store` and the grid covers the whole tensor, so every element
        # is written. Zeroing it first was ~15% of the training step's GPU time at
        # 512 experts, where each of these is 768 MiB.
        grad_gate_w = torch.empty_like(gate_weights)
        # `empty_like`, not `zeros_like`: the weight-gradient kernels end in a
        # plain `tl.store` and the grid covers the whole tensor, so every element
        # is written. Zeroing it first was ~15% of the training step's GPU time at
        # 512 experts, where each of these is 768 MiB.
        grad_up_w = torch.empty_like(up_weights)
        if grad_gate.numel() > 0:
            bwd_gate_up_x_sm120(
                grad_x, grad_gate, gate_weights, post_dispatch_mapping,
            )
            bwd_gate_up_w_sm120(
                grad_gate_w, grad_gate, hidden_states, post_dispatch_mapping,
                ctx.expert_rows,
            )
        if grad_up.numel() > 0:
            grad_x_up = torch.zeros_like(hidden_states)
            bwd_gate_up_x_sm120(
                grad_x_up, grad_up, up_weights, post_dispatch_mapping,
            )
            grad_x.add_(grad_x_up)
            bwd_gate_up_w_sm120(
                grad_up_w, grad_up, hidden_states, post_dispatch_mapping,
                ctx.expert_rows,
            )
        return grad_x, grad_gate_w, grad_up_w, None, None, None


gate_up_func = GateUpOp.apply
gate_and_up_train_func = GateAndUpTrainOp.apply


class GateAndUpTrainFusedOp(torch.autograd.Function):
    """`GateAndUpTrainOp` against the fused `[E, 2I, H]` weight.

    Taking the gate and up halves as `w13[:, :I]` / `w13[:, I:]` outside the
    op makes them non-leaf views, so autograd has to turn each of the two
    weight gradients back into a full-size `w13` gradient: a `zeros_like`, a
    device-to-device copy into the slice, and then an add of the two. At 512
    experts that is three 768 MiB tensors of traffic per step, and it measured
    larger than the weight-gradient GEMMs themselves.

    The kernels already take strides for every operand, so the two halves of a
    single `grad_w13` can be written in place and the whole detour disappears.
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        w13: torch.Tensor,  # bf16, (num_local_experts, 2 * intermediate, hidden)
        post_dispatch_mapping: torch.Tensor,
        num_epd_tokens: int,
        expert_rows: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inter = w13.shape[1] // 2
        gate_weights, up_weights = w13[:, :inter, :], w13[:, inter:, :]
        gate_out = _alloc_gate_up_output(
            num_epd_tokens, inter, hidden_states.device,
        )
        up_out = _alloc_gate_up_output(
            num_epd_tokens, inter, hidden_states.device,
        )
        ctx.expert_rows = expert_rows
        ctx.inter = inter
        ctx.save_for_backward(hidden_states, w13, post_dispatch_mapping)
        if num_epd_tokens > 0:
            _require_sm120_kernels()
            fwd_gate_up_sm120(
                gate_out, hidden_states, gate_weights, post_dispatch_mapping,
            )
            fwd_gate_up_sm120(
                up_out, hidden_states, up_weights, post_dispatch_mapping,
            )
        return gate_out, up_out

    @staticmethod
    def backward(
        ctx: Any,
        grad_gate: torch.Tensor,
        grad_up: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, None, None, None]:
        hidden_states, w13, post_dispatch_mapping = ctx.saved_tensors
        _require_sm120_kernels()
        inter = ctx.inter
        gate_weights, up_weights = w13[:, :inter, :], w13[:, inter:, :]
        grad_x = torch.zeros_like(hidden_states)
        # See the note in `GateAndUpTrainOp.backward`: the weight-gradient
        # kernels store rather than accumulate, so this needs no zeroing.
        grad_w13 = torch.empty_like(w13)
        grad_gate_w, grad_up_w = grad_w13[:, :inter, :], grad_w13[:, inter:, :]
        if grad_gate.numel() > 0:
            bwd_gate_up_x_sm120(
                grad_x, grad_gate, gate_weights, post_dispatch_mapping,
            )
            bwd_gate_up_w_sm120(
                grad_gate_w, grad_gate, hidden_states, post_dispatch_mapping,
                ctx.expert_rows,
            )
        if grad_up.numel() > 0:
            bwd_gate_up_x_sm120(
                grad_x, grad_up, up_weights, post_dispatch_mapping,
            )
            bwd_gate_up_w_sm120(
                grad_up_w, grad_up, hidden_states, post_dispatch_mapping,
                ctx.expert_rows,
            )
        return grad_x, grad_w13, None, None, None


gate_and_up_train_fused_func = GateAndUpTrainFusedOp.apply
