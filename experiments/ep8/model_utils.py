import os, torch, torch.distributed as dist, pathlib, sys, json, types
from safetensors import safe_open

R = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(R.parent / "physical/training_runner_hexa/qwen3.5_dist_trainer"))
from qwen35_moe_dist.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

from layouts import group_for


def load_model(layout="identity", backend="hexa", stage="single", layout_file=None):
    rank = dist.get_rank()
    dev = torch.device("cuda", rank)
    mp = pathlib.Path(os.environ.get("HEXA_MODEL_PATH", str(R.parent / "models/Qwen3.5-35B-A3B")))
    cfg = Qwen3_5MoeTextConfig(**json.loads((mp / "config.json").read_text())["text_config"])
    cfg._attn_implementation = "flash_attention_2"
    cfg.use_customized_layout = False
    cfg.use_cache = False
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(dev):
            model = Qwen3_5MoeForCausalLM(cfg)
    finally:
        torch.set_default_dtype(old)
    groups = []
    for li, layer in enumerate(model.model.layers):
        g = group_for(layout, li, layout_file=layout_file)
        groups.append(g)
        layer.mlp.expert_layout.copy_(torch.tensor(g, dtype=torch.int16))
    params = dict(model.named_parameters())
    loaded = set()
    index = json.loads((mp / "model.safetensors.index.json").read_text())["weight_map"]
    for fn in sorted(set(index.values())):
        with safe_open(str(mp / fn), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("model.language_model."):
                    target = "model." + key[len("model.language_model.") :]
                elif key == "lm_head.weight":
                    target = key
                else:
                    continue
                if ".mlp.experts." in target:
                    li = int(target.split(".")[2])
                    ids = groups[li][rank]
                    s = f.get_slice(key)
                    t = torch.cat([s[e : e + 1] for e in ids])
                    if target.endswith("gate_up_proj"):
                        for name, z in zip(["gate_proj", "up_proj"], t.chunk(2, dim=1)):
                            dst = target.replace("gate_up_proj", name)
                            with torch.no_grad():
                                params[dst].copy_(z.to(dev))
                            loaded.add(dst)
                        continue
                else:
                    t = f.get_tensor(key)
                if target not in params or t.shape != params[target].shape:
                    raise ValueError((key, target, t.shape))
                with torch.no_grad():
                    params[target].copy_(t.to(dev))
                loaded.add(target)
    assert set(params) == loaded
    model.to(dev)
    model.eval()
    print("Loaded all text parameters", rank, layout, backend, stage, flush=True)
    if backend == "occult":
        from occult_adapter import OccultMoE

        adapters = []
        for layer in model.model.layers:
            block = layer.mlp
            adapter = OccultMoE(dist.group.WORLD)
            adapter.prepare(
                block.experts.gate_proj,
                block.experts.up_proj,
                block.experts.down_proj,
                block.expert_layout,
            )
            block.experts.down_proj = torch.nn.Parameter(
                adapter.module.mlp.w2.reshape(32, 512, 2048).transpose(1, 2)
            )
            adapters.append(adapter)

            def fn(self, x, ids, w, adapter=adapter):
                return adapter.forward(x, ids, w)

            block._dist_hexa_forward_infer = types.MethodType(fn, block)
        model._occult_adapters = adapters
    if backend in ["tutel", "mcore"]:
        if backend == "tutel":
            from tutel_adapter import TutelMoE

            adapter_class = TutelMoE
        else:
            from mcore_adapter import MCoreMoE

            adapter_class = MCoreMoE
        adapters = []
        for layer in model.model.layers:
            block = layer.mlp
            adapter = adapter_class(dist.group.WORLD)
            with torch.no_grad():
                adapter.prepare(
                    block.experts.gate_proj,
                    block.experts.up_proj,
                    block.experts.down_proj,
                    block.expert_layout,
                )
            adapters.append(adapter)
            if backend == "mcore":
                I = block.experts.gate_proj.shape[1]
                block.experts.gate_proj = torch.nn.Parameter(adapter.fused_gate_up[:, :I])
                block.experts.up_proj = torch.nn.Parameter(adapter.fused_gate_up[:, I:])
                adapter.key = (
                    block.experts.gate_proj.data_ptr(),
                    block.experts.up_proj.data_ptr(),
                    block.experts.down_proj.data_ptr(),
                )

            def fn(self, x, ids, w, adapter=adapter):
                return adapter.forward(
                    x,
                    ids,
                    w,
                    self.experts.gate_proj,
                    self.experts.up_proj,
                    self.experts.down_proj,
                    self.expert_layout,
                )

            block._dist_hexa_forward_infer = types.MethodType(fn, block)
        model._comparison_adapters = adapters
    if backend == "native":
        from native_baseline import NativeMoE

        native = NativeMoE(dist.group.WORLD)

        def fn(self, x, ids, w):
            return native.forward(
                x,
                ids,
                w,
                self.experts.gate_proj,
                self.experts.up_proj,
                self.experts.down_proj,
                self.expert_layout,
            )

        for layer in model.model.layers:
            block = layer.mlp
            g, u, fused = native.pack(block.experts.gate_proj, block.experts.up_proj)
            block.experts.gate_proj = torch.nn.Parameter(g)
            block.experts.up_proj = torch.nn.Parameter(u)
            native.bind(block.experts.gate_proj, block.experts.up_proj, fused)
            block._dist_hexa_forward_infer = types.MethodType(fn, block)
        model._native_adapter = native
    if backend == "native_train":
        from native_train import NativeTrain

        native = NativeTrain(dist.group.WORLD)

        def fn(self, x, ids, w):
            return native.forward(
                x,
                ids,
                w,
                self.experts.gate_proj,
                self.experts.up_proj,
                self.experts.down_proj,
                self.expert_layout,
            )

        for layer in model.model.layers:
            experts = layer.mlp.experts
            fused = torch.nn.Parameter(
                torch.cat([experts.gate_proj, experts.up_proj], 1).contiguous()
            )
            I = experts.gate_proj.shape[1]
            del experts._parameters["gate_proj"]
            del experts._parameters["up_proj"]
            experts.register_parameter("gate_up_proj", fused)
            experts.gate_proj = fused[:, :I]
            experts.up_proj = fused[:, I:]
            layer.mlp._dist_hexa_forward_train = types.MethodType(fn, layer.mlp)
            layer.mlp._dist_hexa_forward_infer = types.MethodType(fn, layer.mlp)
        model._native_adapter = native
    if stage in ["two", "expanded"]:
        from two_stage import TwoStage
        from expanded_transport import Expanded
        from hexa_moe import compute_infer_op, compute_train_op

        tr = TwoStage() if stage == "two" else Expanded()

        def fn(self, x, ids, w):
            h, i, s, e, c = tr.dispatch(x, ids, w, self.expert_layout)
            compute = (
                compute_train_op if self.training and torch.is_grad_enabled() else compute_infer_op
            )
            z = compute(
                h,
                i,
                s,
                self.experts.gate_proj,
                self.experts.up_proj,
                self.experts.down_proj,
                e,
                dist.group.WORLD,
            )
            return tr.combine(z, c)

        for layer in model.model.layers:
            layer.mlp._dist_hexa_forward_train = types.MethodType(fn, layer.mlp)
            layer.mlp._dist_hexa_forward_infer = types.MethodType(fn, layer.mlp)
    return model
