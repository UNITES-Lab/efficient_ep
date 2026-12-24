import os
import json
import torch
import numpy as np

unit_size = int(os.environ.get("HEXA_UNIT_SIZE", "4"))
if unit_size not in (2, 4):
    raise ValueError("HEXA_UNIT_SIZE must be 2 or 4")
top_k = 8
num_routed_experts = 128
layer_idx_list = np.arange(0, 48).tolist()

assert unit_size >= 2, \
    'unit_size must be greater than or equal to 2'

root = os.environ.get("HEXA_PROFILE_ROOT", "data")
load_base_dir = os.path.join(root, "vec_graph")
save_base_dir = os.path.join(root, "units")

os.makedirs(save_base_dir, exist_ok=True)

for layer_idx in layer_idx_list:
    json_path = os.path.join(load_base_dir, f"layer_{layer_idx:03d}.json")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    vec = torch.from_numpy(np.array(data["vec"]))
    graph = torch.from_numpy(np.asarray(data["graph"], dtype=np.float64))
    if not torch.isfinite(graph).all() or (graph < 0).any():
        raise ValueError(f"Invalid co-activation matrix at layer {layer_idx}")

    print(vec.shape)
    print(graph.shape)

    assert vec.numel() == num_routed_experts, \
        'vec must have the same number of elements as num_routed_experts'
    assert graph.numel() == num_routed_experts * num_routed_experts, \
        'graph must have the same number of elements as num_routed_experts * num_routed_experts'
    assert graph.shape[0] == num_routed_experts, \
        'graph must have the same number of rows as num_routed_experts'
    assert graph.shape[1] == num_routed_experts, \
        'graph must have the same number of columns as num_routed_experts'

    print(f'Layer {layer_idx} vec shape: {vec.shape} graph shape: {graph.shape}')

    # farest point sampling on graph
    aux_vec = torch.zeros_like(vec)
    aux_flag = torch.zeros(num_routed_experts, dtype=torch.bool)
    units = - torch.ones(num_routed_experts // unit_size, unit_size, dtype=torch.int32)
    for i in range(0, num_routed_experts // unit_size):
        # # mask graph with aux_flag
        # for expert_idx in range(0, num_routed_experts):
        #     if aux_flag[expert_idx]:
        #         graph[expert_idx, :] = 0.0
        #         graph[:, expert_idx] = 0.0
        if i == 0:
            # first index the max element in the graph
            flat_idx = graph.clone().fill_diagonal_(float("-inf")).argmax()
            y, x = divmod(flat_idx.item(), graph.size(1))
            # assert graph[x, y] == 1.0, 'max element must be 1.0'
            units[i, 0] = x
            units[i, 1] = y
            aux_flag[x] = True
            aux_flag[y] = True
            if unit_size > 2:
                for col_idx in range(2, unit_size):
                    aux_vec.zero_()
                    for expert_idx in range(0, num_routed_experts):
                        if not aux_flag[expert_idx]:
                            local_sum = 0.0
                            for selected_idx in range(0, col_idx):
                                local_sum += graph[expert_idx, units[i, selected_idx]]
                            aux_vec[expert_idx] = local_sum
                    # index the expert with the max aux_vec
                    max_idx = aux_vec.masked_fill(aux_flag, -torch.inf).argmax()
                    units[i, col_idx] = max_idx
                    aux_flag[max_idx] = True
        else:
            # select the start expert with least collaboration with the existing experts
            aux_vec.zero_()
            aux_vec += torch.inf
            for expert_idx_unselected in range(0, num_routed_experts):
                if not aux_flag[expert_idx_unselected]:
                    local_sum = 0.0
                    for expert_idx in range(0, num_routed_experts):
                        if aux_flag[expert_idx]:
                            local_sum += graph[expert_idx_unselected, expert_idx]
                    aux_vec[expert_idx_unselected] = local_sum
            # index the expert with the min aux_vec
            min_idx = aux_vec.argmin()
            assert aux_vec[min_idx] < torch.inf, 'min element must be less than inf'
            units[i, 0] = min_idx
            aux_flag[min_idx] = True
            # process the other experts in the unit
            for col_idx in range(1, unit_size):
                aux_vec.zero_()
                for expert_idx in range(0, num_routed_experts):
                    if not aux_flag[expert_idx]:
                        local_sum = 0.0
                        for selected_idx in range(0, col_idx):
                            local_sum += graph[expert_idx, units[i, selected_idx]]
                        aux_vec[expert_idx] = local_sum
                # index the expert with the max aux_vec
                max_idx = aux_vec.masked_fill(aux_flag, -torch.inf).argmax()
                units[i, col_idx] = max_idx
                aux_flag[max_idx] = True

    print(f'Layer {layer_idx} units: {units}')

    units_list = units.tolist()

    data_to_save = {
        "unit": units_list
    }

    unit_dir = os.path.join(save_base_dir, f"unit_size_{unit_size}")
    os.makedirs(unit_dir, exist_ok=True)

    out_path = os.path.join(unit_dir, f"layer_{layer_idx:03d}.json")
    if sorted(units.flatten().tolist()) != list(range(num_routed_experts)):
        raise ValueError(f"Invalid expert partition at layer {layer_idx}")
    with open(out_path, "x", encoding="utf-8") as f:
        json.dump(data_to_save, f, indent=4)