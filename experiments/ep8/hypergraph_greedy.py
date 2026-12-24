"""Capacity-constrained greedy/refined weighted token-hypergraph km1 baseline.
This is not KaHyPar. Every accepted swap is checked against the exact km1.
"""

import pathlib, numpy as np, json, time, argparse, hashlib

R = pathlib.Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--layer", type=int, default=0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--budget", type=float, default=60)
a = p.parse_args()
t0 = time.perf_counter()
ids = np.concatenate(
    [
        np.load(
            R / "routing_flat/calibration" / f"layer{a.layer:03d}_rank{r}_ids.npy", mmap_mode="r"
        )
        for r in range(8)
    ]
)
sha = hashlib.sha256(ids.tobytes()).hexdigest()
edges, weights = np.unique(np.sort(ids, axis=1), axis=0, return_counts=True)
weights = weights.astype(np.int64)
incident = [np.flatnonzero((edges == e).any(1)) for e in range(256)]
build = time.perf_counter() - t0
t = time.perf_counter()
rng = np.random.default_rng(a.seed)
degrees = np.array([weights[z].sum() for z in incident])
order = np.argsort(-(degrees * (0.9 + 0.2 * rng.random(256))))
rank_order = rng.permutation(8)
owner = np.full(256, -1, dtype=int)
capacity = np.zeros(8, dtype=int)
counts = np.zeros((len(edges), 8), dtype=np.uint8)
for e in order:
    inc = incident[e]
    active = counts[inc].sum(1) > 0
    cost = np.array(
        [
            weights[inc][active & (counts[inc, r] == 0)].sum()
            if capacity[r] < 32
            else np.iinfo(np.int64).max
            for r in range(8)
        ]
    )
    r = min(rank_order, key=lambda r: (cost[r], capacity[r]))
    owner[e] = r
    capacity[r] += 1
    counts[inc, r] += 1
objective = lambda: int(np.dot(weights, (counts > 0).sum(1) - 1))
initial = objective()
current = initial
swaps = []
for iteration in range(128):
    if time.perf_counter() - t > a.budget:
        break
    gain = np.zeros((256, 8), dtype=np.int64)
    for e, inc in enumerate(incident):
        r = owner[e]
        removed = int(weights[inc][counts[inc, r] == 1].sum())
        for dest in range(8):
            gain[e, dest] = (
                0 if dest == r else int(weights[inc][counts[inc, dest] == 0].sum()) - removed
            )
    best = (0, None, None)
    for ra in range(8):
        for rb in range(ra + 1, 8):
            aa = np.flatnonzero(owner == ra)
            bb = np.flatnonzero(owner == rb)
            aa = aa[np.argsort(gain[aa, rb], kind="stable")[:3]]
            bb = bb[np.argsort(gain[bb, ra], kind="stable")[:3]]
            for u in aa:
                for v in bb:
                    shared = np.intersect1d(incident[u], incident[v], assume_unique=True)
                    correction = int(
                        np.dot(
                            weights[shared],
                            (counts[shared, ra] == 1).astype(int) + (counts[shared, rb] == 1),
                        )
                    )
                    delta = int(gain[u, rb] + gain[v, ra] + correction)
                    if delta < best[0]:
                        best = (delta, int(u), int(v))
    if best[1] is None:
        break
    delta, u, v = best
    ru, rv = owner[u], owner[v]
    counts[incident[u], ru] -= 1
    counts[incident[u], rv] += 1
    counts[incident[v], rv] -= 1
    counts[incident[v], ru] += 1
    owner[u], owner[v] = rv, ru
    actual = objective()
    assert actual == current + delta and actual < current
    current = actual
    swaps.append({"u": u, "v": v, "delta_km1": delta})
g = [[int(e) for e in np.flatnonzero(owner == r)] for r in range(8)]
assert all(len(x) == 32 for x in g)
independent = sum(int(w) * (len(set(owner[edge])) - 1) for edge, w in zip(edges, weights))
assert independent == current
result = {
    "group": g,
    "expert_to_rank": owner.tolist(),
    "method": "greedy exact weighted-hypergraph km1, capacity32, local pair swaps (top3 candidates per side)",
    "calibration_tokens": len(ids),
    "calibration_hash": sha,
    "unique_hyperedges": len(edges),
    "seed": a.seed,
    "km1_initial": initial,
    "km1_final": current,
    "swaps": swaps,
    "build_seconds": build,
    "optimize_seconds": time.perf_counter() - t,
    "budget_seconds": a.budget,
    "threads": 1,
    "status": "feasible_heuristic",
    "termination": "budget_or_pairwise_local_optimum",
    "model_revision": "59d61f3ce65a6d9863b86d2e96597125219dc754",
}
d = R / "layouts_real" / f"hypergraph_greedy_s{a.seed}"
d.mkdir(parents=True, exist_ok=True)
(d / f"layer_{a.layer:03d}.json").write_text(json.dumps(result, indent=2))
print(
    {k: v for k, v in result.items() if k not in ["group", "expert_to_rank", "swaps"]}, flush=True
)
