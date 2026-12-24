"""Routing-prior expert layout for expert parallelism (Hexa-MoE design).

Which global expert sits on which rank is a free parameter, and DeepEP places
slot `s` on rank `s // experts_per_rank`. Choosing that placement from the
model's own routing statistics -- colocating experts that fire together, while
keeping the per-rank load even -- shrinks the number of destination ranks a
token must be sent to, and DeepEP sends one replica per destination rank.

Nothing here touches a kernel or the runtime path. A layout is applied by
permuting the expert weights *and the router's weight rows* when the model is
loaded, after which `topk` emits slot ids directly and dispatch/combine run
exactly as before, at no per-token cost.

    V, C   = profile activation and co-activation counts on a corpus
    units  = build_units(collaboration(C), unit_size)     # co-activation clusters
    groups = pack_groups(units, V, num_ranks)             # balanced packing
    slots  = layout_for_layer(V, C, num_ranks, unit_size)

`metrics()` scores a candidate layout offline from recorded routing samples:
CT (mean destination ranks per token) and CV (rank load imbalance).
"""

import numpy as np


def collaboration(c: np.ndarray) -> np.ndarray:
    """Normalise co-activation counts into `P`, with the diagonal removed."""
    p = c.copy().astype(np.float64)
    np.fill_diagonal(p, 0.0)
    m = p.max()
    return p / m if m > 0 else p


# ---------------------------------------------------------------------------
# Step 1: expert units
# ---------------------------------------------------------------------------

def build_units(p: np.ndarray, unit_size: int) -> list:
    """Group experts into units of `unit_size` frequently co-activated experts.

    Farthest-point sampling in reverse: each unit is *seeded* with the expert
    least connected to what has already been placed (so units start far apart),
    then filled with the experts most connected to that seed (so a unit is
    internally tight). This is Algorithm 1 in the paper.
    """
    n = p.shape[0]
    assert n % unit_size == 0, f'{n} experts do not divide into units of {unit_size}'
    remaining = set(range(n))
    units = []
    while remaining:
        rest = np.fromiter(remaining, dtype=np.int64)
        if not units:
            # Seed the first unit with the most strongly co-activated pair.
            sub = p[np.ix_(rest, rest)]
            i, j = np.unravel_index(np.argmax(sub), sub.shape)
            unit = [int(rest[i])] + ([int(rest[j])] if rest[i] != rest[j] else [])
        else:
            placed = np.array([e for u in units for e in u], dtype=np.int64)
            affinity = p[np.ix_(rest, placed)].mean(axis=1)
            unit = [int(rest[int(np.argmin(affinity))])]     # farthest from placed
        remaining -= set(unit)
        while len(unit) < unit_size and remaining:
            rest = np.fromiter(remaining, dtype=np.int64)
            affinity = p[np.ix_(rest, np.array(unit, dtype=np.int64))].mean(axis=1)
            pick = int(rest[int(np.argmax(affinity))])       # closest to the unit
            unit.append(pick)
            remaining.discard(pick)
        units.append(unit)
    return units


# ---------------------------------------------------------------------------
# Step 2: expert groups (one per rank)
# ---------------------------------------------------------------------------

def pack_groups(units: list, v: np.ndarray, num_ranks: int) -> list:
    """Assign units to ranks, balancing activation mass under an equal-size constraint.

    The paper solves a binary integer program minimising the worst-case
    deviation from the mean. With `Nu <= 256` units and an exact
    units-per-group quota, longest-processing-time-first greedy gets within a
    few percent of that and needs no solver: repeatedly give the heaviest unit
    to the lightest group that still has room.
    """
    per_group = len(units) // num_ranks
    assert per_group * num_ranks == len(units), 'units do not divide across ranks'
    weight = [float(v[u].sum()) for u in units]
    order = np.argsort(weight)[::-1]
    groups, load = [[] for _ in range(num_ranks)], [0.0] * num_ranks
    for idx in order:
        cand = [g for g in range(num_ranks) if len(groups[g]) < per_group]
        g = min(cand, key=lambda g: load[g])
        groups[g].append(int(idx))
        load[g] += weight[idx]
    return groups


def layout_for_layer(v: np.ndarray, c: np.ndarray, num_ranks: int, unit_size: int) -> np.ndarray:
    """-> `slot_of[e]`, the slot global expert `e` should occupy."""
    units = build_units(collaboration(c), unit_size)
    groups = pack_groups(units, v, num_ranks)
    slot_of = np.empty(v.shape[0], dtype=np.int64)
    s = 0
    for g in groups:
        for unit in g:
            for e in units[unit]:
                slot_of[e] = s
                s += 1
    assert s == v.shape[0]
    return slot_of


# ---------------------------------------------------------------------------
# Metrics: what the layout is supposed to buy
# ---------------------------------------------------------------------------

def metrics(sample: np.ndarray, slot_of: np.ndarray, num_ranks: int):
    """Exact CT and CV for one layout, from raw routing samples.

    `sample` is `[tokens, top_k]` of global expert ids (`-1` = unrouted).

    CT is the mean number of *destination ranks* per token, because DeepEP sends
    one replica per destination rank however many of its experts live there.
    It is computed here by actually counting distinct ranks per token rather
    than estimated from pairwise counts -- inclusion-exclusion truncated at
    pairs is badly wrong once several experts per rank fire, which is the normal
    case at low EP degree.

    CV is the coefficient of variation of per-rank (token, expert) pair counts:
    the rank-level load imbalance Hexa-MoE's group packing targets.
    """
    per_rank = slot_of.shape[0] // num_ranks
    rank_of = np.where(slot_of >= 0, slot_of // per_rank, -1)
    valid = sample >= 0
    r = np.where(valid, rank_of[np.clip(sample, 0, None)], -1)      # [tokens, top_k]

    hit = np.zeros((sample.shape[0], num_ranks), dtype=bool)
    for k in range(r.shape[1]):
        col = r[:, k]
        ok = col >= 0
        hit[np.flatnonzero(ok), col[ok]] = True
    ct = hit.sum(axis=1).mean()

    load = np.array([(r == q).sum() for q in range(num_ranks)], dtype=np.float64)
    cv = load.std() / load.mean() if load.mean() > 0 else 0.0
    return float(ct), float(cv), load


