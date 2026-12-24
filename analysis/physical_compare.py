"""Check measurement compatibility and compare two fresh physical EP reports."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def compare(baseline, candidate, memory):
    fields = ["task", "model", "layers", "ep", "batch_per_rank", "max_length", "dataset_sha256",
              "add_special_tokens", "dtype", "attention", "timing_scope", "gpu"]
    task = baseline["task"]
    if task == "prefill":
        fields += ["sample_offset", "forwards_per_round", "warmup_rounds", "timed_rounds"]
        reduce_memory = mean
    elif task == "sft":
        fields += ["grad_accum_steps", "max_grad_norm", "freeze_router", "warmup_steps", "steps",
                   "skipped_batches", "incomplete_microsteps", "loss_weighting", "optimizer", "lr",
                   "weight_decay", "seed", "shuffle", "max_samples", "output_router_logits"]
        reduce_memory = max
    else:
        raise ValueError(f"Unknown task {task}")
    for key in fields:
        if key not in baseline or key not in candidate or baseline[key] != candidate[key]:
            raise ValueError(f"Missing or mismatched setting: {key}")
    if not baseline["dataset_sha256"] or not baseline["gpu"]:
        raise ValueError("Supply GPU measurements and a dataset digest")
    if memory not in ("torch_peak_mib", "sampled_device_peak_mib"):
        raise ValueError("Select one memory metric for both runs")
    n = baseline["timed_rounds"] if task == "prefill" else baseline["steps"] - baseline["warmup_steps"]

    def measurements(run):
        ranks = run["ranks"]
        if n <= 0 or not ranks or len(ranks) != run["ep"] or any(len(r["elapsed_s"]) != n for r in ranks):
            raise ValueError("Incomplete rank or time series")
        peaks = [r[memory] for r in ranks]
        if not all(v is not None and math.isfinite(v) and v > 0
                   for r, peak in zip(ranks, peaks) for v in [*r["elapsed_s"], peak]):
            raise ValueError("Missing or invalid latency or peak")
        latency = mean(max(ts) for ts in zip(*(r["elapsed_s"] for r in ranks)))
        return latency, reduce_memory(peaks)

    t0, p0 = measurements(baseline)
    t1, p1 = measurements(candidate)
    return dict(task=task, baseline=baseline["backend"], candidate=candidate["backend"],
                speedup=t0 / t1, memory=memory, rank_reduction=reduce_memory.__name__,
                baseline_mib=p0, candidate_mib=p1, reduction_pct=100 * (1 - p1 / p0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--memory", choices=("torch_peak_mib", "sampled_device_peak_mib"), required=True)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.baseline.read_text()),
                             json.loads(args.candidate.read_text()), args.memory), indent=2))
