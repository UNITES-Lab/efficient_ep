"""Fit and evaluate the communication-saving exchange selection policy on user CSVs."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import numpy as np


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def value(r, x, tm=False):
    y = float(r[x])
    require(math.isfinite(y) and (y > 0 if tm else y >= 0), f"bad {x}")
    return y


def feat(r):
    return [
        value(r, x + "1_" + u) - value(r, x + "2_" + u)
        for x, u in [("x", "mib"), ("l", "mib"), ("w", "krows")]
    ]


def delta(r):
    return value(r, "ms1", True) - value(r, "ms2", True)


def fit(rows):
    """Fit a nonnegative linear latency-saving model with collinearity pruning."""
    require(len(rows) >= 2, "Need at least two calibration rows")
    x = np.array([feat(r) for r in rows], dtype=float)
    y = np.array([delta(r) for r in rows], dtype=float)
    z = x - x.mean(0)
    sig = z.std(0)
    keep = []
    for j in range(3):
        if sig[j] < 1e-10:
            continue
        cand = keep + [j]
        if np.linalg.cond(z[:, cand] / sig[cand]) <= 1000:
            keep = cand
    best = (float("inf"), None)
    for n in range(len(keep) + 1):
        for idx in itertools.combinations(keep, n):
            b = np.zeros(3)
            if n:
                sol = np.linalg.lstsq(z[:, idx], y - y.mean(), rcond=None)[0]
                if np.any(sol < 0):
                    continue
                b[list(idx)] = sol
            bias = float(np.mean(y - x @ b))
            loss = float(np.mean((bias + x @ b - y) ** 2))
            if loss < best[0] - 1e-15:
                best = (loss, dict(bias=bias, beta=b.tolist(), eligible=keep))
    return best[1]


def predict(model, row):
    return model["bias"] + sum(b * x for b, x in zip(model["beta"], feat(row)))


def read_csv(path):
    with Path(path).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def calibrate_and_evaluate(calibration_rows, eval_rows=None, *, percentile=90.0):
    """Calibrate per-topology switching thresholds and optionally score held-out runs."""
    topologies = sorted({r["topology"] for r in calibration_rows})
    require(bool(topologies), "No topologies found in calibration rows")
    results = {}
    predictions = []
    for name in topologies:
        train = [r for r in calibration_rows if r["topology"] == name]
        layers = sorted({r["layer"] for r in train})
        require(len(layers) >= 2, f"Topology {name}: need at least two layers for leave-one-layer-out")
        errors = []
        for layer in layers:
            fold = fit([r for r in train if r["layer"] != layer])
            errors.extend(abs(predict(fold, r) - delta(r)) for r in train if r["layer"] == layer)
        model = fit(train)
        margin = float(np.percentile(errors, percentile))
        entry = dict(margin_ms=margin, calibration_rows=len(train), **model)
        if eval_rows is not None:
            test = [r for r in eval_rows if r["topology"] == name]
            missed = 0
            regret = []
            for row in test:
                d = predict(model, row)
                use_two = d > margin
                t1, t2 = value(row, "single_ms", True), value(row, "two_ms", True)
                missed += int(t2 < t1 and not use_two)
                regret.append(100.0 * ((t2 if use_two else t1) / min(t1, t2) - 1.0))
                predictions.append(
                    dict(
                        topology=name,
                        predicted_saving_ms=round(d, 6),
                        margin_ms=round(margin, 6),
                        choice="two" if use_two else "single",
                        single_ms=t1,
                        two_ms=t2,
                    )
                )
            entry["eval_rows"] = len(test)
            entry["missed"] = missed
            entry["regret_pct"] = (sum(regret) / len(regret)) if regret else 0.0
        results[name] = entry
    return results, predictions


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibration", type=Path, required=True, help="Calibration pair CSV path")
    ap.add_argument("--eval", type=Path, default=None, help="Optional held-out evaluation CSV path")
    ap.add_argument("--percentile", type=float, default=90.0, help="LOO error percentile for margin")
    ap.add_argument("--output-dir", type=Path, default=None, help="Optional output directory")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cal_rows = read_csv(args.calibration)
    eval_rows = read_csv(args.eval) if args.eval else None
    results, predictions = calibrate_and_evaluate(
        cal_rows, eval_rows, percentile=args.percentile
    )
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "policy_fit.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        if predictions:
            with (args.output_dir / "policy_predictions.csv").open(
                "w", newline="", encoding="utf-8"
            ) as f:
                writer = csv.DictWriter(f, fieldnames=list(predictions[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(predictions)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
