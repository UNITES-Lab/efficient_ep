"""Lossless mapping from global expert ID to rank and rank-local position.

Generated expert placement layouts are produced locally from routing profiles
and stored outside version control (for example under ``outputs/layouts.json``
or any path passed via ``--layout-file`` / ``HEXA_LAYOUT_FILE``).
"""

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random

NUM_LAYERS = 40
NUM_RANKS = 8
EXPERTS_PER_RANK = 32
NUM_EXPERTS = NUM_RANKS * EXPERTS_PER_RANK
DEFAULT_LAYOUT_NAMES = (
    "hexa_u2",
    "occult_coactivation",
    "metis_capacity_repaired_s0",
    "hypergraph_greedy_s0",
)


def identity_group():
    """Return the canonical contiguous EP8 expert placement."""
    return [list(range(i, i + EXPERTS_PER_RANK)) for i in range(0, NUM_EXPERTS, EXPERTS_PER_RANK)]


def inverse(groups):
    """Validate an 8x32 EP8 layout and return ``global_id -> (rank, slot)``."""
    if len(groups) != NUM_RANKS or any(len(g) != EXPERTS_PER_RANK for g in groups):
        raise ValueError("EP8 requires 32 local experts on each rank")
    mapping = [None] * NUM_EXPERTS
    for rank, group in enumerate(groups):
        for slot, expert in enumerate(group):
            if (
                type(expert) is not int
                or not 0 <= expert < NUM_EXPERTS
                or mapping[expert] is not None
            ):
                raise ValueError("Expected each global ID exactly once")
            mapping[expert] = (rank, slot)
    return mapping


def synthetic_group(name, layer, seed=0):
    """Generate a deterministic seeded EP8 permutation for synthetic runs and tests."""
    if not 0 <= layer < NUM_LAYERS:
        raise ValueError(f"Layer must lie in [0, {NUM_LAYERS})")
    if name == "identity":
        return identity_group()
    digest = hashlib.sha256(f"{seed}:{name}:{layer}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    experts = list(range(NUM_EXPERTS))
    rng.shuffle(experts)
    return [experts[i : i + EXPERTS_PER_RANK] for i in range(0, NUM_EXPERTS, EXPERTS_PER_RANK)]


def generate_synthetic_layouts(names=DEFAULT_LAYOUT_NAMES, seed=0):
    """Build a complete validated 40-layer synthetic layout dictionary."""
    return {name: [synthetic_group(name, layer, seed=seed) for layer in range(NUM_LAYERS)] for name in names}


def validate_layouts(data):
    """Validate a layout mapping of ``{layout_name: [40 layers of 8x32]}``."""
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected a non-empty JSON object mapping layout names to layer lists")
    for name, layers in data.items():
        if len(layers) != NUM_LAYERS:
            raise ValueError(f"Layout {name!r}: expected {NUM_LAYERS} layers, got {len(layers)}")
        for groups in layers:
            inverse(groups)
    return data


@lru_cache(maxsize=8)
def _load_cached(resolved_path):
    data = json.loads(Path(resolved_path).read_text(encoding="utf-8"))
    return validate_layouts(data)


def load_layouts(path):
    """Load and validate a user-generated EP8 layout JSON file."""
    resolved = str(Path(path).expanduser().resolve())
    return _load_cached(resolved)


def save_layouts(data, path):
    """Validate and write an EP8 layout JSON file."""
    validate_layouts(data)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    _load_cached.cache_clear()
    return target


def _resolve_layout_file(layout_file=None):
    if layout_file is not None:
        return Path(layout_file)
    env_path = os.environ.get("HEXA_LAYOUT_FILE")
    if env_path:
        return Path(env_path)
    default_path = Path(__file__).resolve().parents[2] / "outputs" / "layouts.json"
    if default_path.is_file():
        return default_path
    return None


def group_for(name, layer, *, layout_file=None, allow_synthetic=False, seed=0):
    """Return the 8x32 expert layout for ``name`` at ``layer``.

    ``identity`` is generated on demand. All other layouts are loaded from
    ``layout_file`` (or ``HEXA_LAYOUT_FILE`` / ``outputs/layouts.json``). When
    ``allow_synthetic=True`` and no layout file is supplied, a deterministic
    seeded permutation is returned for synthetic smoke tests.
    """
    if not 0 <= layer < NUM_LAYERS:
        raise ValueError(f"Layer must lie in [0, {NUM_LAYERS})")
    if name == "identity":
        return identity_group()
    resolved = _resolve_layout_file(layout_file)
    if resolved is not None:
        if not resolved.is_file():
            raise FileNotFoundError(f"Layout file not found: {resolved}")
        data = load_layouts(resolved)
        if name not in data:
            raise KeyError(f"Layout {name!r} not found in {resolved}; available: {sorted(data)}")
        return [row[:] for row in data[name][layer]]
    if allow_synthetic:
        return synthetic_group(name, layer, seed=seed)
    raise FileNotFoundError(
        f"No layout file found for {name!r}. Generate layouts from routing profiles "
        "using `python -m experiments.ep8.layouts build --routes-dir <dir> --output outputs/layouts.json` "
        "or specify --layout-file / HEXA_LAYOUT_FILE."
    )


def build_from_routes(routes_dir, output_path, *, unit_size=2, seconds=1.0, seed=0):
    """Build both map families from exactly the same per-layer calibration IDs."""
    import numpy as np
    if not __package__:
        # This directory also contains the GPU module reference.py.
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from reference import routing

    sizes = (unit_size,) if isinstance(unit_size, int) else tuple(unit_size)
    if not sizes or len(set(sizes)) != len(sizes) or any(u < 1 or 32 % u for u in sizes):
        raise ValueError("Provide distinct unit sizes dividing 32")
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("The time budget must be positive and finite")
    root = Path(routes_dir)
    files = [root / f"layer_{i:03d}.npz" for i in range(NUM_LAYERS)]
    missing = [p.name for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} calibration layers, starting with {missing[0]}")
    record = root / "capture.json"
    capture = json.loads(record.read_text()) if record.is_file() else {}
    if capture and capture.get("kind") != "calibration":
        raise ValueError("Use calibration traces for placement")
    count = capture.get("tokens")
    payload = {"occult_coactivation": [], **{f"hexa_u{u}": [] for u in sizes}}
    status = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            ids = data["ids"]
        if ids.ndim not in (2, 3) or ids.shape[-1] != 8 or not ids.size:
            raise ValueError(f"Invalid top-8 IDs in {path}")
        ids = ids.reshape(-1, 8)
        if count is None:
            count = len(ids)
        if len(ids) != count:
            raise ValueError(f"Inconsistent calibration token count in {path}")
        mass, graph = routing.profile(ids, NUM_EXPERTS)
        payload["occult_coactivation"].append(routing.occult_ep8(graph).tolist())
        layer_status = {}
        for size in sizes:
            groups, termination = routing.solve_profile(mass, graph, size, seconds, seed)
            key = f"hexa_u{size}"
            payload[key].append(groups.tolist())
            layer_status[key] = termination
        status.append(layer_status)
    out = save_layouts(payload, output_path)
    meta = dict(seed=seed, budget_seconds=seconds, calibration_tokens=count, capture=capture,
                termination=status, layout_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    out.with_suffix(".manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate all EP8 permutations in a layout JSON file")
    p_val.add_argument("--layout-file", type=Path, required=True)

    p_syn = sub.add_parser("generate-synthetic", help="Generate seeded synthetic EP8 layouts for testing")
    p_syn.add_argument("--output", type=Path, default=Path("outputs/synthetic_layouts.json"))
    p_syn.add_argument("--seed", type=int, default=0)

    p_build = sub.add_parser("build", help="Solve Hexa-MoE EP8 layouts from captured route NPZ files")
    p_build.add_argument("--routes-dir", type=Path, required=True)
    p_build.add_argument("--output", type=Path, default=Path("outputs/layouts.json"))
    p_build.add_argument("--unit-size", type=int, nargs="+", default=[2])
    p_build.add_argument("--seconds", type=float, default=1.0)
    p_build.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    if args.cmd == "validate":
        data = load_layouts(args.layout_file)
        for name, layers in data.items():
            print(name, len(layers), "validated EP8 permutations")
    elif args.cmd == "generate-synthetic":
        out = save_layouts(generate_synthetic_layouts(seed=args.seed), args.output)
        out.with_suffix(".manifest.json").write_text(
            json.dumps({"synthetic": True, "seed": args.seed}) + "\n"
        )
        print(f"Wrote synthetic layouts to {out}")
    elif args.cmd == "build":
        out = build_from_routes(
            args.routes_dir,
            args.output,
            unit_size=args.unit_size,
            seconds=args.seconds,
            seed=args.seed,
        )
        print(f"Wrote solved layouts to {out}")


if __name__ == "__main__":
    main()
