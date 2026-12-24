"""Megatron-Core 0.19.2 native AlltoAllTokenDispatcher and TE grouped SwiGLU.
Semantic trace IDs are mapped to contiguous native expert slots; no dropping.
"""

import torch, torch.distributed as dist


class MCoreMoE:
    def __init__(self, group):
        # Optional FA4 is incompatible with the installed CuTe package and unused by this MoE-only adapter.
        import sys

        sys.modules["flash_attn.cute"] = None
        from megatron.core import parallel_state
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.transformer.transformer_config import TransformerConfig
        from megatron.core.models.gpt.gpt_layer_specs import get_mlp_module_spec
        from megatron.core.transformer.spec_utils import build_module

        if not parallel_state.model_parallel_is_initialized():
            parallel_state.initialize_model_parallel(
                expert_model_parallel_size=8, expert_tensor_parallel_size=1
            )
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=2048,
            num_attention_heads=16,
            ffn_hidden_size=512,
            moe_ffn_hidden_size=512,
            num_moe_experts=256,
            expert_model_parallel_size=8,
            expert_tensor_parallel_size=1,
            moe_router_topk=8,
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            moe_permute_fusion=True,
            gated_linear_unit=True,
            activation_func=torch.nn.functional.silu,
            add_bias_linear=False,
            bias_activation_fusion=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            perform_initialization=False,
            gradient_accumulation_fusion=False,
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        spec = get_mlp_module_spec(use_te=True, num_experts=256, moe_grouped_gemm=True)
        self.module = spec(config=config, layer_number=1, pg_collection=pg).cuda()
        self.key = None

    def prepare(self, gate, up, down, layout):
        experts = self.module.experts
        first = experts.linear_fc1
        second = experts.linear_fc2
        print(
            "MCore checkpoint mapping",
            list(first._parameters),
            list(second._parameters),
            flush=True,
        )
        self.fused_gate_up = torch.cat([gate, up], 1).contiguous()
        for i in range(32):
            first._parameters[f"weight{i}"] = self.fused_gate_up[i]
            second._parameters[f"weight{i}"] = down[i]
        self.inverse = torch.empty(256, device=layout.device, dtype=torch.int64)
        self.inverse[layout.flatten().long()] = torch.arange(256, device=layout.device)
        self.key = (gate.data_ptr(), up.data_ptr(), down.data_ptr())

    def forward(self, x, ids, w, gate, up, down, layout):
        if self.key != (gate.data_ptr(), up.data_ptr(), down.data_ptr()):
            self.prepare(gate, up, down, layout)
        # Refresh concatenated FC1 tensors when training so the graph is not reused.
        if torch.is_grad_enabled():
            for i in range(32):
                self.module.experts.linear_fc1._parameters[f"weight{i}"] = torch.cat(
                    [gate[i], up[i]], 0
                )
        indices = self.inverse[ids]
        routing = torch.zeros(len(x), 256, device=x.device, dtype=torch.bool).scatter(
            1, indices, True
        )
        probs = torch.zeros(len(x), 256, device=x.device, dtype=torch.float32).scatter(
            1, indices, w.float()
        )
        d = self.module.token_dispatcher
        h, p = d.dispatch_preprocess(x, routing, probs)
        h, p = d.token_dispatch(h, p)
        h, count, p = d.dispatch_postprocess(h, p)
        y, bias = self.module.experts(h, count, p)
        assert bias is None
        return d.combine_postprocess(d.token_combine(d.combine_preprocess(y)))
