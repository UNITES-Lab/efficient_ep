"""Small CPU implementation for inspecting routing invariants. No GPU timings."""

from dataclasses import dataclass
import numpy as np


def validate(routes, n_experts):
    a = np.asarray(routes)
    if a.ndim != 2 or a.size == 0 or a.dtype.kind not in "iu":
        raise ValueError("Expected a non-empty integer [tokens, k] array")
    if a.min() < 0 or a.max() >= n_experts or np.any(np.diff(np.sort(a, axis=1), axis=1) == 0):
        raise ValueError("Each token needs k distinct, in-range experts")
    return a.astype(np.int64, copy=False)


def profile(routes, n_experts):
    """Section 3.4. Accumulate pairs in chunks to avoid a tokens x experts matrix."""
    ids = validate(routes, n_experts)
    freq = np.bincount(ids.ravel(), minlength=n_experts)
    pairs = np.zeros((n_experts, n_experts), dtype=np.int64)
    for start in range(0, len(ids), 4096):
        z = ids[start : start + 4096]
        np.add.at(pairs, (z[:, :, None], z[:, None, :]), 1)
    return freq / freq.sum(), pairs / max(int(pairs.max()), 1)


def place_ep8(calibration, unit_size=2, seconds=1.0, seed=0):
    """The archived CP-SAT entry point uses 256 experts, eight ranks and 32 slots."""
    if unit_size < 1 or 32 % unit_size or seconds <= 0:
        raise ValueError("Unit size must divide 32 and solver budget must be positive")
    mass, graph = profile(calibration, 256)
    return solve_profile(mass, graph, unit_size, seconds, seed)


def solve_profile(mass, graph, unit_size, seconds, seed):
    from .archived_solver import solve, units_from_graph

    units = units_from_graph(graph, unit_size)
    result = solve(mass, units, budget=seconds, seed=seed)
    if "group" not in result:
        raise RuntimeError("CP-SAT did not return a feasible layout. Increase the time budget.")
    return np.asarray(result["group"]), result["termination"]


def occult_ep8(graph):
    """Occult Algorithm 1: greedily fill one rank at a time, breaking ties by ID."""
    from .archived_solver import units_from_graph

    if graph.shape != (256, 256) or not np.isfinite(graph).all():
        raise ValueError("Expected a finite 256x256 co-activation graph")
    return units_from_graph(graph.astype(float, copy=False), 32)


def owners(groups):
    g = np.asarray(groups)
    if (
        g.ndim != 2
        or g.size == 0
        or g.dtype.kind not in "iu"
        or not np.array_equal(np.sort(g.ravel()), np.arange(g.size))
    ):
        raise ValueError("Layout must be a complete equal-capacity permutation")
    owner = np.empty(g.size, dtype=int)
    owner[g] = np.arange(len(g))[:, None]
    return owner


@dataclass
class Plan:
    # A packet carries one hidden vector and the indices of its top-k lanes.
    packets: list
    remote_rows: int
    rank_rows: int
    assignment_cv: float
    communication_cv: float
    rho: float


def dispatch(routes, groups, sources, domains, two_stage):
    """Group by rank or domain, then by local destination rank inside that domain."""
    own = owners(groups)
    ids = validate(routes, len(own))
    src, dom = np.asarray(sources), np.asarray(domains)
    if (
        dom.shape != (len(groups),)
        or src.shape != (len(ids),)
        or src.dtype.kind not in "iu"
        or min(src) < 0
        or max(src) >= len(groups)
    ):
        raise ValueError("Invalid source ranks or domain map")
    ranks = own[ids]
    load = np.bincount(ranks.ravel(), minlength=len(groups))
    comm = np.zeros(len(groups), dtype=int)
    remote = copies = 0
    packets = []
    for t, dest in enumerate(ranks):
        route = {}
        for lane, rank in enumerate(dest):
            key = dom[rank] if two_stage else rank
            route.setdefault(key, {}).setdefault(rank, []).append(lane)
        comm[np.unique(dest)] += 1
        remote += sum((d if two_stage else dom[d]) != dom[src[t]] for d in route)
        copies += sum(len(r) for r in route.values())
        packets.append(route)
    return Plan(
        packets,
        int(remote),
        copies,
        float(load.std() / load.mean()),
        float(comm.std() / comm.mean()),
        ids.size / copies,
    )


def forward(x, ids, scores, weights, groups, sources, domains, two_stage=False):
    """Execute a toy expert bank, restore lane order, then reduce. See compact_cuda.py for GPU."""
    plan = dispatch(ids, groups, sources, domains, two_stage)
    if (
        scores.shape != ids.shape
        or x.shape[0] != len(ids)
        or weights.shape[:2] != (np.size(groups), x.shape[1])
    ):
        raise ValueError("Incompatible fixture shapes")
    lanes = np.empty((*ids.shape, weights.shape[-1]), dtype=x.dtype)
    seen = np.zeros(ids.shape, dtype=int)
    for t, packet in enumerate(plan.packets):
        for local in packet.values():
            for rank, positions in local.items():
                for j in positions:
                    expert = ids[t, j]
                    assert expert in groups[rank]
                    lanes[t, j] = (x[t] @ weights[expert]) * scores[t, j]
                    seen[t, j] += 1
    if not (seen == 1).all():
        raise RuntimeError("Every selected contribution must arrive exactly once")
    return lanes.sum(1), plan
