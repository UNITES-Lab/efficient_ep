from pathlib import Path
import torch
from weights_cpu import BF, MODEL, BASE, index, read, tensor, sha


def load_hf(device):
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as official
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from causal_conv1d import causal_conv1d_fn
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.modules import FusedRMSNormGated

    def conv(x, weight, bias=None, activation=None, **kw):
        return causal_conv1d_fn(x, weight, bias, activation=activation)

    def gdn(q, k, v, **kw):
        keys = {
            "g",
            "beta",
            "scale",
            "initial_state",
            "output_final_state",
            "cu_seqlens",
            "use_qk_l2norm_in_kernel",
        }
        return chunk_gated_delta_rule(q, k, v, **{k: v for k, v in kw.items() if k in keys})

    official.torch_chunk_gated_delta_rule = gdn
    official.causal_conv1d_fn = conv
    cfg = Qwen3_5MoeTextConfig(**read(MODEL / "config.json")["text_config"])
    cfg._attn_implementation = "flash_attention_2"
    cfg.use_cache = False
    prev = torch.get_default_dtype()
    torch.set_default_dtype(BF)
    try:
        with torch.device(device):
            model = official.Qwen3_5MoeForCausalLM(cfg)
    finally:
        torch.set_default_dtype(prev)
    params = dict(model.named_parameters())
    keys = set()
    for name in index():
        if name.startswith(BASE):
            target = "model." + name[len(BASE) :]
        elif name == "lm_head.weight":
            target = name
        else:
            continue
        assert target in params
        value = tensor(name)
        assert value.shape == params[target].shape
        params[target].copy_(value)
        keys.add(target)
        del value
    assert keys == set(params)
    for layer in model.model.layers:
        if hasattr(layer, "linear_attn"):
            old = layer.linear_attn.norm
            gated = FusedRMSNormGated(
                cfg.linear_value_head_dim,
                eps=cfg.rms_norm_eps,
                activation=cfg.hidden_act,
                device=device,
                dtype=BF,
            )
            gated.weight.copy_(old.weight)
            layer.linear_attn.norm = gated
    return model.eval(), sha(Path(official.__file__))
