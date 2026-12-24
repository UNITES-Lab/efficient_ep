import os
import json
import torch
import numpy as np

unit_size = int(os.environ.get("HEXA_UNIT_SIZE", "4"))
if unit_size not in (2, 4):
    raise ValueError("HEXA_UNIT_SIZE must be 2 or 4")
top_k = 10
num_routed_experts = 512
layer_idx_list = np.arange(0, 60).tolist()

assert unit_size >= 2, \
    'unit_size must be greater than or equal to 2'

root = os.environ.get("HEXA_PROFILE_ROOT", "data")
load_base_dir = os.path.join(root, "vec_graph")
save_base_dir = os.path.join(root, "units")

os.makedirs(save_base_dir, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build_units(graph: torch.Tensor, unit_size: int, device: torch.device = DEVICE) -> torch.Tensor:
    """Greedy unit construction on collaboration graph (vectorized on GPU)."""
    n = graph.size(0)
    num_units = n // unit_size
    graph = graph.to(device=device, dtype=torch.float32)
    aux_flag = torch.zeros(n, dtype=torch.bool, device=graph.device)
    units = torch.full((num_units, unit_size), -1, dtype=torch.int32, device=graph.device)
    neg_inf = torch.tensor(float('-inf'), device=graph.device)
    pos_inf = torch.tensor(float('inf'), device=graph.device)

    for i in range(num_units):
        if i == 0:
            flat_idx = graph.clone().fill_diagonal_(float("-inf")).argmax()
            x, y = divmod(int(flat_idx.item()), graph.size(1))
            units[i, 0] = x
            units[i, 1] = y
            aux_flag[x] = True
            aux_flag[y] = True
            for col_idx in range(2, unit_size):
                selected = units[i, :col_idx].long()
                scores = graph[:, selected].sum(dim=1)
                scores = scores.masked_fill(aux_flag, neg_inf)
                max_idx = int(scores.argmax().item())
                units[i, col_idx] = max_idx
                aux_flag[max_idx] = True
        else:
            collab = (graph * aux_flag.to(graph.dtype)).sum(dim=1)
            collab = collab.masked_fill(aux_flag, pos_inf)
            min_idx = int(collab.argmin().item())
            assert collab[min_idx] < pos_inf, 'min element must be less than inf'
            units[i, 0] = min_idx
            aux_flag[min_idx] = True
            for col_idx in range(1, unit_size):
                selected = units[i, :col_idx].long()
                scores = graph[:, selected].sum(dim=1)
                scores = scores.masked_fill(aux_flag, neg_inf)
                max_idx = int(scores.argmax().item())
                units[i, col_idx] = max_idx
                aux_flag[max_idx] = True

    return units.cpu()


for layer_idx in layer_idx_list:
    json_path = os.path.join(load_base_dir, f"layer_{layer_idx:03d}.json")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    vec = torch.from_numpy(np.array(data["vec"]))
    graph = torch.from_numpy(np.asarray(data["graph"], dtype=np.float64))
    if not torch.isfinite(graph).all() or (graph < 0).any():
        raise ValueError(f"Invalid co-activation matrix at layer {layer_idx}")

    assert vec.numel() == num_routed_experts, \
        'vec must have the same number of elements as num_routed_experts'
    assert graph.numel() == num_routed_experts * num_routed_experts, \
        'graph must have the same number of elements as num_routed_experts * num_routed_experts'
    assert graph.shape[0] == num_routed_experts, \
        'graph must have the same number of rows as num_routed_experts'
    assert graph.shape[1] == num_routed_experts, \
        'graph must have the same number of columns as num_routed_experts'

    print(
        f'Layer {layer_idx} vec {vec.shape} graph {graph.shape} device={DEVICE}',
        flush=True,
    )

    units = build_units(graph, unit_size, device=DEVICE)

    print(f'Layer {layer_idx} done ({units.shape[0]} units)', flush=True)

    data_to_save = {
        "unit": units.tolist()
    }

    unit_dir = os.path.join(save_base_dir, f"unit_size_{unit_size}")
    os.makedirs(unit_dir, exist_ok=True)

    out_path = os.path.join(unit_dir, f"layer_{layer_idx:03d}.json")
    if sorted(units.flatten().tolist()) != list(range(num_routed_experts)):
        raise ValueError(f"Invalid expert partition at layer {layer_idx}")
    with open(out_path, "x", encoding="utf-8") as f:
        json.dump(data_to_save, f, indent=4)
