"""Adapter for the external Occult runtime. The coactivation layout is reconstructed separately."""

import torch


class OccultMoE:
    def __init__(self, group):
        self.group = group
        self.module = None
        self.key = None

    def prepare(self, gate, up, down, layout):
        from occult.layers.arguments import Arguments
        from occult.layers.dmoe import ParallelDroplessMLP

        g = layout.cpu().long().tolist()
        cfg = {"layer_0": {"local_expert_lists": g, "global_expert_list": sum(g, [])}}
        args = Arguments(
            hidden_size=gate.shape[2],
            ffn_hidden_size=gate.shape[1],
            moe_num_experts=layout.numel(),
            moe_top_k=8,
            moe_expert_model_parallelism=True,
            expert_parallel_group=self.group,
            bias=False,
            return_bias=False,
            fp16=False,
            bf16=True,
            device=gate.device,
            mlp_type="glu",
            activation_fn=torch.nn.functional.silu,
            moe_loss_weight=0,
            ep_size_8=cfg,
            table_experts={"layer_0": []},
            table_devices_8={"layer_0": []},
        )
        # Unused router-rearrangement tables are empty; forward_fn receives fixed IDs.
        self.module = ParallelDroplessMLP(args).eval()
        # Share gate/up storage; convert down once into original Occult weight layout.
        self.module.mlp.w1 = torch.nn.Parameter(
            gate.reshape(-1, gate.shape[2]), requires_grad=gate.requires_grad
        )
        self.module.mlp.v1 = torch.nn.Parameter(
            up.reshape(-1, up.shape[2]), requires_grad=up.requires_grad
        )
        self.module.mlp.w2 = torch.nn.Parameter(
            down.transpose(1, 2).contiguous().reshape(-1, gate.shape[2]),
            requires_grad=down.requires_grad,
        )
        # Keep BF16 checkpoint weights/hidden states and shared-harness FP32 scores.
        # FP32 metadata requires the Occult extension built with baseline_patch.py.
        self.module.args.bf16 = False

    def forward(self, x, ids, weights, gate=None, up=None, down=None, layout=None):
        if self.module is None:
            self.prepare(gate, up, down, layout)
        return self.module.forward_fn(x, weights, ids)[0]
