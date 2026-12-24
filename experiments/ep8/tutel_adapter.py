"""Lossless Tutel 0.4 public MoE layer with custom checkpoint SwiGLU experts.
Common FP32 trace scores feed the original extract_critical primitive directly; routing excluded.
capacity_factor=0 uses the global maximum occupancy: no token dropping.
"""

import torch, os

os.environ.setdefault(
    "FAST_CUMSUM", "0"
)  # Supported Tutel scan fallback, chosen uniformly during diagnosis; the large-index address fix is documented separately.


class FixedGate(torch.nn.Module):
    def __init__(self, model_dim, num_global_experts, **kwargs):
        super().__init__()
        self.top_k = 8
        self.gate_noise = 0.0
        self.capacity_factor = 0.0
        self.E = num_global_experts

    def forward(self, x):
        logits = torch.full((len(x), self.E), -float("inf"), device=x.device, dtype=torch.float32)
        return logits.scatter(1, self.ids, self.weights.float().clamp_min(1e-30).log())


class SwiGLU(torch.nn.Module):
    def __init__(self, model_dim, num_experts_per_device, sharded_count, **kwargs):
        super().__init__()
        assert sharded_count == 1
        self.gate = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16))
        self.up = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16))
        self.down = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16))

    def forward(self, x, context):
        g = torch.bmm(x, self.gate.transpose(1, 2))
        u = torch.bmm(x, self.up.transpose(1, 2))
        return torch.bmm(torch.nn.functional.silu(g) * u, self.down.transpose(1, 2))


class TutelMoE:
    def __init__(self, group):
        self.group = group
        self.module = None
        self.key = None

    def prepare(self, gate, up, down, layout):
        from tutel import moe

        key = (gate.data_ptr(), up.data_ptr(), down.data_ptr())
        if self.module is None:
            self.module = moe.moe_layer(
                gate_type={"type": "custom", "module": FixedGate},
                model_dim=2048,
                experts={"type": "custom", "module": SwiGLU, "count_per_node": 32},
                group=self.group,
                normalize_gate=True,
                is_postscore=True,
                is_gshard_loss=True,
            )
        if key != self.key:
            # Share tensors: preserve gradient leaves and avoid extra checkpoint copies.
            self.module.experts._parameters["gate"] = gate
            self.module.experts._parameters["up"] = up
            self.module.experts._parameters["down"] = down
            self.key = key
        self.inverse = torch.empty(256, device=layout.device, dtype=torch.int64)
        self.inverse[layout.flatten().long()] = torch.arange(256, device=layout.device)

    def forward(self, x, ids, w, gate, up, down, layout):
        if self.key != (gate.data_ptr(), up.data_ptr(), down.data_ptr()):
            self.prepare(gate, up, down, layout)
        from tutel.impls.fast_dispatch import extract_critical, fast_encode, fast_decode
        from tutel.impls import communicate as C

        scores = torch.zeros(len(x), 256, device=x.device, dtype=torch.float32).scatter(
            1, self.inverse[ids], w.float()
        )
        crit, _ = extract_critical(
            scores,
            top_k=8,
            loss_fn=None,
            capacity_factor=0.0,
            normalize_gate=False,
            group=self.group,
        )
        self.last_capacity = int(crit[4])
        y = fast_encode(x.float(), crit, True).to(x.dtype)
        y = C.all_to_all(y, 1, 0, group=self.group)
        y = self.module.experts(y.reshape(32, -1, 2048), self.module)
        y = C.all_to_all(y, 0, 1, group=self.group)
        return fast_decode(y.float(), crit, True).to(x.dtype)
