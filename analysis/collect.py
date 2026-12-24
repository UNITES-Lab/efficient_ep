"""Validate complete matched runs and prepare the CSV inputs for analysis.reproduce."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from analysis.reproduce import ARMS, write_csv
from experiments.ep8.factorial import REPLAY_LAYERS, ORDERS


def validate_row(row, task, arm, layer):
    layout = "occult_coactivation" if arm in "AB" else "hexa_u2"
    exchange = "two" if arm in "BD" else "single"
    if (row["task"], row["arm"], row["layout"], row["exchange"], row["layer"]) != (
        task, arm, layout, exchange, layer
    ) or row["synthetic"] is not False:
        raise ValueError("Mismatched task, order, layout, layer or synthetic record")
    times = row["max_rank_ms"]
    if (len(times) != (20 if task == "replay" else 5)
            or not all(math.isfinite(t) and t > 0 for t in times)
            or median(times) != row["median_ms"]):
        raise ValueError("Invalid timing series or median")
    if row["before"] != row["after"] and task == "prefill":
        raise ValueError("Changed prefill verification")
    for check in (row["before"], row["after"]):
        if task == "prefill":
            if (check["identical_final"], check["identical_layers"]) != (8, 320):
                raise ValueError("Incomplete ordered-return verification")
            if check.get("seq_len", 4096) != 4096:
                raise ValueError("Short controls must be analyzed separately")
            route_fields = ("identical_router_logits", "identical_ids", "identical_bf16_weights",
                            "identical_inputs")
            if "seq_len" in check or any(k in check for k in route_fields):
                if tuple(check.get(k) for k in route_fields) != (320, 320, 320, 8):
                    raise ValueError("Incomplete ordered router verification")
            size = check["local_batch"]
            if size not in (1, 4):
                raise ValueError("Invalid batch")
        else:
            errors = check["max_rel_l2_bf16_fp32"]
            if len(errors) != 2 or not all(0 <= v <= 0.02 for v in errors):
                raise ValueError("Replay outside tolerance")
            size = check["tokens_per_rank"]
            if not isinstance(size, int) or size <= 0 or size != row["before"]["tokens_per_rank"]:
                raise ValueError("Invalid replay token count")
    return size


def read_block(folder):
    files = [folder / f"repeat_{i}.json" for i in range(5)]
    if set(folder.glob("repeat_*.json")) != set(files):
        raise ValueError(f"Expected exactly five repeats in {folder}")
    series = {a: [] for a in ARMS}
    per_layer = {layer: {a: [] for a in ARMS} for layer in REPLAY_LAYERS}
    condition = None
    for i, (file, order) in enumerate(zip(files, ORDERS)):
        run = json.loads(file.read_text())
        task = run["task"]
        if task not in ("prefill", "replay") or run["topology"] not in ("H1", "H2"):
            raise ValueError("Unknown task or topology")
        expected = [(a, l) for a in order for l in (REPLAY_LAYERS if task == "replay" else [None])]
        if run["order"] != order or run["repeat"] != i or len(run["rows"]) != len(expected):
            raise ValueError("Unexpected repeat, order or row count")
        per_arm = {a: [] for a in ARMS}
        for row, (arm, layer) in zip(run["rows"], expected):
            size = validate_row(row, task, arm, layer)
            current = (task, run["topology"], run["domain"], size, run["signature"])
            if not run["signature"] or condition is not None and current != condition:
                raise ValueError("Inputs, layouts, model index or condition changed across repeats")
            condition = current
            per_arm[arm].append(row["median_ms"])
            if layer is not None:
                per_layer[layer][arm].append(row["median_ms"])
        for a in ARMS:
            series[a].append(mean(per_arm[a]))
    return condition[:4], series, per_layer


def topology_decisions(key, per_layer):
    """Retrospective H1/direct and H2/two-stage choices on newly measured layers."""
    _, topology, domain, tokens = key
    for layer, arms in per_layer.items():
        for layout, (a, b) in (("occult", "AB"), ("hexa_u2", "CD")):
            single, two = median(arms[a]), median(arms[b])
            use_two = topology == "H2"
            chosen = two if use_two else single
            yield dict(topology=topology, domain=domain, tokens=tokens, layer=layer, layout=layout,
                       single_ms=single, two_ms=two, choice="two" if use_two else "single",
                       correct=int(chosen == min(single, two)),
                       false_enable=int(use_two and two > single), missed=int(not use_two and two < single),
                       regret_pct=100 * (chosen / min(single, two) - 1))


def collect(directories, target):
    replay, prefill, decisions, seen = [], [], [], set()
    for folder in directories:
        key, series, per_layer = read_block(folder)
        if key in seen:
            raise ValueError(f"Duplicate experimental condition: {key}")
        seen.add(key)
        task, topology, domain, size = key
        if task == "replay":
            decisions.extend(topology_decisions(key, per_layer))
        for arm, points in series.items():
            if task == "replay":
                replay.append(dict(block=f"{topology}_{domain}_{size}", arm=arm,
                                   repeats=json.dumps(list(range(5))), ms_points=json.dumps(points)))
            else:
                # Only rows passing both verification windows reach this branch.
                for repeat, ms in enumerate(points):
                    prefill.append(dict(topology=topology, domain=domain, local_batch=size,
                                        seq_len=4096, arm=arm, repeat=repeat, latency_ms=ms,
                                        numeric_ok=1, post_exact_final=8, post_exact_hidden=320))
    target.mkdir(parents=True, exist_ok=False)
    write_csv(target / "topology_choices.csv", decisions)
    if decisions:
        write_csv(target / "topology_summary.csv", [dict(
            conditions=len(decisions),
            correct=sum(d["correct"] for d in decisions),
            false_enables=sum(d["false_enable"] for d in decisions),
            missed=sum(d["missed"] for d in decisions),
            regret_pct=mean(d["regret_pct"] for d in decisions))])
    write_csv(target / "A_factorial.csv", replay)
    write_csv(target / "prefill_runs.csv", prefill)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    collect(args.directories, args.output_dir)
