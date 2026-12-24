"""Count one-way BF16 hidden rows from EP8 routes. No weights or GPU required."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from analysis.reproduce import write_csv
from experiments.ep8.factorial import REPLAY_LAYERS, replay_paths
from experiments.ep8.layouts import identity_group, load_layouts
from experiments.ep8.run import read_routes
from reference.routing import owners


def count_rows(ids, groups):
    # read_routes validates the raw arrays. A remote rank copy is a subset
    # of the destination copies for the same token, including local ones.
    if ids.ndim != 3 or ids.shape[0] != 8 or ids.shape[2] != 8 or not ids.size:
        raise ValueError("Expected validated top-eight routes for eight sources")
    ranks = owners(groups)[ids]
    load = np.bincount(ranks.ravel(), minlength=8)
    counts = np.zeros(8, dtype=np.int64)
    remote = domains = 0
    for source, rows in enumerate(ranks):
        mask = np.zeros((len(rows), 8), dtype=bool)
        mask[np.arange(len(rows))[:, None], rows] = True
        counts += mask.sum(axis=0)
        domain = 2 * (source // 2)
        mask[:, domain:domain + 2] = False
        remote += int(mask.sum())
        domains += int(mask.reshape(-1, 4, 2).any(axis=2).sum())
    total = int(counts.sum())
    if not domains <= remote <= total <= ids.size:
        raise ValueError("Inconsistent destination counts")
    return dict(tokens_per_rank=ids.shape[1], all_rank_rows=total, remote_rank_rows=remote,
                remote_domain_rows=domains, rho=ids.size / total,
                assignment_cv=float(load.std() / load.mean()), row_cv=float(counts.std() / counts.mean()),
                all_mib=total / 256, direct_cross_mib=remote / 256, two_stage_cross_mib=domains / 256)


def summarize(records):
    """Keep the two aggregation orders explicit for one measured six-layer trace."""
    rows = []
    for name in sorted({r["layout"] for r in records}):
        group = [r for r in records if r["layout"] == name]
        if (sorted(r["layer"] for r in group) != sorted(REPLAY_LAYERS)
                or len({r["tokens_per_rank"] for r in group}) != 1):
            raise ValueError(f"Require six matched layers for {name}")
        total = sum(r["all_rank_rows"] for r in group)
        assignments = sum(r["tokens_per_rank"] * 8 * 8 for r in group)
        rows.append(dict(layout=name, layers=len(group), tokens_per_rank=group[0]["tokens_per_rank"],
                         layer_mean_rho=mean(r["rho"] for r in group),
                         pooled_rho=assignments / total,
                         mean_all_mib=mean(r["all_mib"] for r in group),
                         mean_direct_cross_mib=mean(r["direct_cross_mib"] for r in group),
                         mean_two_stage_cross_mib=mean(r["two_stage_cross_mib"] for r in group)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes-dir", required=True, type=Path)
    parser.add_argument("--layout-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary", type=Path, help="Optional six-layer CSV for this trace")
    args = parser.parse_args()
    if args.summary and args.output.resolve() == args.summary.resolve():
        parser.error("Use different paths for per-layer counts and aggregate results")
    layouts = load_layouts(args.layout_file)
    records = []
    for layer, path in replay_paths(args.routes_dir):
        read_routes(path, 0)  # validates all eight sources before selecting rank zero
        with np.load(path, allow_pickle=False) as data:
            ids = data["ids"]
        groups = {key: layers[layer] for key, layers in layouts.items()}
        groups["identity"] = identity_group()
        for name, mapping in groups.items():
            records.append(dict(layer=layer, layout=name, **count_rows(ids, mapping)))
    write_csv(args.output, records)
    if args.summary:
        write_csv(args.summary, summarize(records))


if __name__ == "__main__":
    main()
