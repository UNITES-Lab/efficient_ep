import numpy as np, time, json, pathlib, argparse, resource

R = pathlib.Path(__file__).resolve().parent


def units_from_graph(c, u):
    if u == 1:
        return np.arange(len(c)).reshape(-1, 1)
    c = c.copy()
    np.fill_diagonal(c, -np.inf)
    remaining = set(range(len(c)))
    units = []
    while remaining:
        if not units:
            a, b = np.unravel_index(np.argmax(c), c.shape)
            unit = [int(a), int(b)]
            remaining.difference_update(unit)
        else:
            chosen = sum(units, [])
            a = min(remaining, key=lambda e: (float(c[e, chosen].sum()), e))
            unit = [a]
            remaining.remove(a)
        while len(unit) < u:
            a = max(remaining, key=lambda e: (float(c[e, unit].sum()), -e))
            unit.append(a)
            remaining.remove(a)
        units.append(unit)
    assert sorted(sum(units, [])) == list(range(len(c)))
    return np.array(units)


def solve(v, units, budget=60, seed=0, scale=10**8):
    from ortools.sat.python import cp_model

    u = units.shape[1]
    num_units = len(units)
    cap = 32 // u
    loads = [int(v[x].sum() * scale) for x in units]
    total = sum(loads)
    target = total // 8
    m = cp_model.CpModel()
    xs = [[m.NewBoolVar(f"x_{i}_{r}") for r in range(8)] for i in range(num_units)]
    for a in xs:
        m.Add(sum(a) == 1)
    dev = []
    for r in range(8):
        m.Add(sum(xs[i][r] for i in range(num_units)) == cap)
        d = m.NewIntVar(0, total, f"d{r}")
        load = sum(loads[i] * xs[i][r] for i in range(num_units))
        m.Add(load - target <= d)
        m.Add(target - load <= d)
        dev.append(d)
    m.Add(xs[0][0] == 1)
    m.Minimize(sum(dev))
    # A verified feasible greedy hint, with equivalent rank relabeling for symmetry.
    groups = [[] for _ in range(8)]
    cur = np.zeros(8)
    assignment = {}
    for i in np.argsort(-np.array(loads), kind="stable"):
        r = min((r for r in range(8) if len(groups[r]) < cap), key=lambda r: (cur[r], r))
        groups[r].append(int(i))
        assignment[int(i)] = r
        cur[r] += loads[i]
    old = assignment[0]
    for i in range(num_units):
        r = assignment[i]
        r = 0 if r == old else old if r == 0 else r
        for j in range(8):
            m.AddHint(xs[i][j], int(j == r))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = budget
    solver.parameters.num_search_workers = 8
    solver.parameters.random_seed = seed
    t = time.perf_counter()
    status = solver.Solve(m)
    result = {
        "seconds": time.perf_counter() - t,
        "termination": solver.StatusName(status),
        "threads": 8,
        "seed": seed,
        "budget_seconds": budget,
        "objective": f"L1 absolute deviations, scale={scale}",
        "host_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        groups = [
            sum([units[i].tolist() for i in range(num_units) if solver.Value(xs[i][r])], [])
            for r in range(8)
        ]
        result.update(
            group=groups,
            objective_value=solver.ObjectiveValue(),
            best_bound=solver.BestObjectiveBound(),
            relative_gap=(solver.ObjectiveValue() - solver.BestObjectiveBound())
            / max(1, abs(solver.ObjectiveValue())),
        )
    return result
