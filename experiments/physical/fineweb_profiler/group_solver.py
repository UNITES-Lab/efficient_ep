"""Build rank groups from disjoint profile and unit directories."""

import json
import os
from pathlib import Path
import time

import numpy as np


def solve_layer(vec, units_data, group_size):
    num_routed_experts = len(vec)
    unit_size = units_data.shape[1]
    from ortools.sat.python import cp_model

    num_units = num_routed_experts // unit_size
    num_groups = num_routed_experts // group_size
    units_per_group = group_size // unit_size

    # Calculate unit workload
    # CP-SAT performs best with integers, so we scale floats by a large factor
    scaling_factor = 10**8
    unit_workloads = [int(vec[u].sum() * scaling_factor) for u in units_data]
    total_workload = sum(unit_workloads)
    target_workload = total_workload // num_groups

    # 2. Build CP-SAT Model
    model = cp_model.CpModel()

    # Decision Variables: x[i, g] is true if unit i is assigned to group g
    x = {}
    for i in range(num_units):
        for g in range(num_groups):
            x[i, g] = model.NewBoolVar(f'x_{i}_{g}')

    # Auxiliary Variables: dev[g] represents the absolute deviation for each group
    dev = [model.NewIntVar(0, total_workload, f'dev_{g}') for g in range(num_groups)]

    # Constraint 1: Each unit must be assigned to exactly one group
    for i in range(num_units):
        model.Add(sum(x[i, g] for g in range(num_groups)) == 1)

    # Constraint 2: Each group must contain exactly units_per_group units
    for g in range(num_groups):
        model.Add(sum(x[i, g] for i in range(num_units)) == units_per_group)

    # Constraint 3: Linearize absolute deviation |group_load - target| <= dev
    for g in range(num_groups):
        group_load = sum(unit_workloads[i] * x[i, g] for i in range(num_units))
        model.Add(group_load - target_workload <= dev[g])
        model.Add(target_workload - group_load <= dev[g])

    # Objective: Minimize the sum of deviations (Load Balancing)
    model.Minimize(sum(dev))

    # 3. Solver configuration
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 30.0  # Time limit per layer
    solver.parameters.log_search_progress = False

    start_time = time.time()
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"Solver failed: {solver.StatusName(status)}")
    groups = [
        [int(e) for i in range(num_units) if solver.Value(x[i, g]) for e in units_data[i]]
        for g in range(num_groups)
    ]
    return dict(group=groups, termination=solver.StatusName(status),
                ep=num_groups, unit_size=unit_size, seconds=time.time() - start_time,
                objective=solver.ObjectiveValue() / scaling_factor)


def build_groups(experts, layers, default_ep):
    unit = int(os.environ.get("HEXA_UNIT_SIZE", "4"))
    ep = int(os.environ.get("HEXA_EP_SIZE", default_ep))
    if ep < 1 or unit not in (2, 4) or experts % (ep * unit):
        raise ValueError("EP must divide the expert count into complete units")
    size = experts // ep
    root = Path(os.environ.get("HEXA_PROFILE_ROOT", "data"))
    output = root / "layouts" / f"group_size_{size}" / f"unit_size_{unit}"
    output.mkdir(parents=True, exist_ok=True)
    for layer in range(layers):
        name = f"layer_{layer:03d}.json"
        vec = np.asarray(json.loads((root / "vec_graph" / name).read_text())["vec"])
        units_file = root / "units" / f"unit_size_{unit}" / name
        units = np.asarray(json.loads(units_file.read_text())["unit"])
        if (units.shape != (experts // unit, unit) or units.dtype.kind not in "iu"
                or sorted(units.flatten()) != list(range(experts))
                or vec.shape != (experts,) or not np.isfinite(vec).all()
                or (vec < 0).any() or vec.sum() <= 0):
            raise ValueError(f"Invalid weights or units in {name}")
        result = solve_layer(vec, units, size)
        with (output / name).open("x") as f:
            json.dump(result, f, indent=2)
        print(name, result["termination"], result["objective"])
