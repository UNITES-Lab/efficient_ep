"""Aggregate benchmark measurements and compute paired statistics. Standard library only."""

import argparse
from collections import defaultdict
import csv
import json
from itertools import product
import math
from pathlib import Path
import random
from statistics import mean, median, stdev

ARMS = "ABCD"
PAIRS = ("A-C", "B-D", "A-B", "C-D", "A-D")


def read_csv(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired(samples, *, num_repeats=5):
    """Form paired contrasts inside each process repeat, including interaction ``I``."""
    if set(samples) != set(ARMS) or any(len(v) != num_repeats for v in samples.values()):
        raise ValueError(f"Need {num_repeats} process-level observations for each arm")
    if any(not math.isfinite(v) or v <= 0 for a in ARMS for v in samples[a]):
        raise ValueError("Latency must be finite and positive")
    effects = {k: [a - b for a, b in zip(samples[k[0]], samples[k[2]])] for k in PAIRS}
    effects["I"] = [a - b for a, b in zip(effects["C-D"], effects["A-B"])]
    return effects


def summarize_series(values):
    """Return median, mean, sample standard deviation, and CV (%) for a numeric series."""
    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError("Expected non-empty finite values")
    m = mean(values)
    sd = stdev(values) if len(values) > 1 else 0.0
    cv_pct = (100.0 * sd / m) if m else float("nan")
    return {
        "median": median(values),
        "mean": m,
        "stdev": sd,
        "cv_pct": cv_pct,
    }


def bootstrap_ci(values, *, n_resamples=None, alpha=0.05, seed=0):
    """Return a deterministic percentile bootstrap CI ``(lo, hi)`` for the median."""
    if not values:
        raise ValueError("Expected non-empty values for bootstrap")
    if not 0 < alpha < 1 or not all(map(math.isfinite, values)):
        raise ValueError("Expected finite samples and alpha between zero and one")
    if n_resamples is None:
        if len(values) != 5:
            raise ValueError("Exact resampling requires five repeats. Use --bootstrap for Monte Carlo.")
        samples = sorted(median(row) for row in product(values, repeat=5))

        def percentile(q):
            pos = (len(samples) - 1) * q
            lo = math.floor(pos)
            return samples[lo] + (pos - lo) * (samples[math.ceil(pos)] - samples[lo])

        return percentile(alpha / 2), percentile(1 - alpha / 2)
    if len(values) == 1 or n_resamples <= 0:
        v = float(values[0])
        return (v, v)
    rng = random.Random(seed)
    n = len(values)
    stats = sorted(median(rng.choices(values, k=n)) for _ in range(n_resamples))
    lo_idx = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    hi_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1))
    return (float(stats[lo_idx]), float(stats[hi_idx]))


def contrast_stats(effects, digits, bootstrap, seed):
    fields = {}
    for k, series in effects.items():
        lo, hi = bootstrap_ci(series, n_resamples=bootstrap, seed=seed)
        fields[k] = round(median(series), digits)
        fields[k + "_ci_lo"] = round(lo, digits)
        fields[k + "_ci_hi"] = round(hi, digits)
        fields[k + "_positive"] = sum(v > 0 for v in series)
        fields[k + "_ties"] = series.count(0)
    return fields


def aggregate_replay(csv_path, *, num_repeats=5, bootstrap=None, seed=0):
    """Aggregate 2x2 factorial fixed-route replay CSV rows into per-topology summaries."""
    timing = read_csv(csv_path)
    by_block = defaultdict(list)
    for row in timing:
        by_block[row["block"]].append(row)
    expected_repeats = list(range(num_repeats))
    out = []
    for block in sorted(by_block):
        sub = by_block[block]
        if len(sub) != 4 or any(json.loads(r["repeats"]) != expected_repeats for r in sub):
            raise ValueError(f"Incomplete factorial block: {block}")
        values = {r["arm"]: [float(v) for v in json.loads(r["ms_points"])] for r in sub}
        effects = paired(values, num_repeats=num_repeats)
        max_cv = max(summarize_series(v)["cv_pct"] for v in values.values())
        row = {
            "block": block,
            **{a: round(median(v), 3) for a, v in values.items()},
            **contrast_stats(effects, 3, bootstrap, seed),
            "max_cv_pct": round(max_cv, 2),
        }
        out.append(row)
    return out


def aggregate_prefill(csv_path, *, num_repeats=5, bootstrap=None, seed=0):
    """Aggregate matched ordered-prefill CSV rows into latency and contrast tables."""
    groups = defaultdict(lambda: defaultdict(dict))
    for r in read_csv(csv_path):
        if r["arm"] not in set(ARMS):
            raise ValueError("Unknown prefill arm")
        if (r["numeric_ok"], r["post_exact_final"], r["post_exact_hidden"]) != ("1", "8", "320"):
            raise ValueError("Unverified prefill entry")
        key = (r["topology"], r["domain"], int(r["local_batch"]), int(r.get("seq_len", 4096)))
        sample = groups[key][r["arm"]]
        i = int(r["repeat"])
        if i in sample:
            raise ValueError("Duplicate process index")
        sample[i] = float(r["latency_ms"])
    latencies = []
    contrasts = []
    for idx, (top, domain, batch, seq_len) in enumerate(sorted(groups)):
        group = groups[top, domain, batch, seq_len]
        if set(group) != set(ARMS) or any(set(v) != set(range(num_repeats)) for v in group.values()):
            raise ValueError("Incomplete prefill repeats or unexpected repeat ID")
        values = {a: [group[a][i] for i in range(num_repeats)] for a in ARMS}
        effects = paired(values, num_repeats=num_repeats)
        meta = dict(topology=top, domain=domain, batch=batch, seq_len=seq_len)
        max_cv = max(summarize_series(v)["cv_pct"] for v in values.values())
        latencies.append(
            {
                **meta,
                **{a: round(median(values[a]), 1) for a in ARMS},
                "max_cv_pct": round(max_cv, 2),
            }
        )
        contrasts.append({**meta, **contrast_stats(effects, 1, bootstrap, seed + idx)})
    return latencies, contrasts


def aggregate_qwen3(csv_path, *, round_ratios=True):
    """Aggregate Qwen3 end-to-end run CSV rows by ``(model, task, ep, batch)``."""

    def ratio(a, b):
        value = a / b
        return round(value, 4) if round_ratios else value

    groups = defaultdict(list)
    for r in read_csv(csv_path):
        groups[r["model"], r["task"], r["ep"], r["batch"]].append(r)
    out = []
    for (model, task, ep, batch), rows in sorted(groups.items()):
        if len({r["pass"] for r in rows}) != len(rows):
            raise ValueError("Duplicate pass")

        def med(field):
            return median(float(r[field]) for r in rows)

        base_ms_vals = [float(r["base_ms"]) for r in rows]
        hexa_ms_vals = [float(r["hexa_ms"]) for r in rows]
        out.append(
            dict(
                model=model,
                task=task,
                ep=ep,
                batch=batch,
                logged_passes=len(rows),
                rho=round(med("rho"), 4),
                memory_ratio=ratio(med("base_act_mib"), med("hexa_act_mib")),
                base_ms=round(med("base_ms"), 3),
                hexa_ms=round(med("hexa_ms"), 3),
                base_cv_pct=round(summarize_series(base_ms_vals)["cv_pct"], 2),
                hexa_cv_pct=round(summarize_series(hexa_ms_vals)["cv_pct"], 2),
                ratio=ratio(med("base_ms"), med("hexa_ms")),
                base_act_mib=round(med("base_act_mib"), 2),
                hexa_act_mib=round(med("hexa_act_mib"), 2),
            )
        )
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing newly generated experiment CSV files",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where aggregated summary CSV files are written",
    )
    ap.add_argument("--num-repeats", type=int, default=5, help="Process repeats per arm")
    ap.add_argument("--bootstrap", type=int, default=None, help="Optional Monte Carlo draws instead of exact 5^5 enumeration")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for bootstrap resampling")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    in_dir = args.input_dir
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    replay_csv = in_dir / "A_factorial.csv"
    if replay_csv.is_file():
        rows = aggregate_replay(
            replay_csv, num_repeats=args.num_repeats, bootstrap=args.bootstrap, seed=args.seed
        )
        write_csv(out_dir / "replay_summary.csv", rows)
        written.append(("replay_summary.csv", len(rows)))

    prefill_csv = in_dir / "prefill_runs.csv"
    if prefill_csv.is_file():
        lat, delta = aggregate_prefill(
            prefill_csv, num_repeats=args.num_repeats, bootstrap=args.bootstrap, seed=args.seed
        )
        write_csv(out_dir / "prefill_latency.csv", lat)
        write_csv(out_dir / "prefill_contrasts.csv", delta)
        written.append(("prefill_latency.csv", len(lat)))
        written.append(("prefill_contrasts.csv", len(delta)))

    qwen_csv = in_dir / "qwen3_runs.csv"
    if qwen_csv.is_file():
        rows = aggregate_qwen3(qwen_csv)
        write_csv(out_dir / "qwen3_summary.csv", rows)
        written.append(("qwen3_summary.csv", len(rows)))

    if not written:
        raise SystemExit(
            f"No recognized input CSVs found in {in_dir} "
            "(expected one or more of A_factorial.csv, prefill_runs.csv, qwen3_runs.csv)"
        )
    for fname, count in written:
        print(f"Wrote {out_dir / fname} ({count} rows)")


if __name__ == "__main__":
    main()
