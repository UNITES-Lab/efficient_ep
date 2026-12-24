from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import numpy as np
import pytest

from analysis import fit_rule, reproduce, table07_plan
from experiments.ep8.topology import check, prepare

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_paired_before_reduction():
    timings = dict(A=[1.0, 5.0, 6.0, 7.0, 8.0], B=[4.0, 3.0, 7.0, 8.0, 1.0], C=[3.0] * 5, D=[2.0] * 5)
    d = reproduce.paired(timings)
    assert d["A-B"] == [-3.0, 2.0, -1.0, -1.0, 7.0]
    assert median(d["A-B"]) != median(timings["A"]) - median(timings["B"])
    assert d["I"] == [4.0, -1.0, 2.0, 2.0, -6.0]
    for bad in ([0.0] * 5, [1.0] * 4, [float("nan")] * 5):
        with pytest.raises(ValueError):
            reproduce.paired(dict(timings, D=bad))


def test_bootstrap_and_summarize():
    vals = [10.0, 12.0, 11.0, 13.0, 14.0]
    stats = reproduce.summarize_series(vals)
    assert stats["median"] == 12.0
    assert stats["mean"] == pytest.approx(12.0)
    assert stats["stdev"] > 0.0 and stats["cv_pct"] > 0.0
    lo1, hi1 = reproduce.bootstrap_ci(vals, n_resamples=500, seed=7)
    lo2, hi2 = reproduce.bootstrap_ci(vals, n_resamples=500, seed=7)
    assert (lo1, hi1) == (lo2, hi2)
    assert min(vals) <= lo1 <= stats["median"] <= hi1 <= max(vals)


def test_reproduce_cli_with_synthetic_inputs(tmp_path):
    rng = np.random.default_rng(1234)
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "outputs"
    in_dir.mkdir()

    # Synthetic 2x2 factorial replay CSV
    with (in_dir / "A_factorial.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["block", "arm", "repeats", "ms_points"])
        writer.writeheader()
        for top, base in [("H1", 4.0), ("H2", 12.0)]:
            for arm, offset in [("A", 0.5), ("B", 1.0), ("C", -0.3), ("D", -0.8 if top == "H2" else 0.7)]:
                pts = [round(float(base + offset + rng.normal(0, 0.05)), 4) for _ in range(5)]
                writer.writerow(
                    dict(
                        block=f"T_replay_{top}_synthetic",
                        arm=arm,
                        repeats=json.dumps(list(range(5))),
                        ms_points=json.dumps(pts),
                    )
                )

    # Synthetic matched prefill CSV
    with (in_dir / "prefill_runs.csv").open("w", newline="", encoding="utf-8") as f:
        fields = [
            "topology",
            "domain",
            "local_batch",
            "seq_len",
            "arm",
            "repeat",
            "latency_ms",
            "numeric_ok",
            "post_exact_final",
            "post_exact_hidden",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for top in ("H1", "H2"):
            for arm, base in [("A", 500.0), ("B", 510.0), ("C", 480.0), ("D", 440.0 if top == "H2" else 495.0)]:
                for rep in range(5):
                    writer.writerow(
                        dict(
                            topology=top,
                            domain="general",
                            local_batch=1,
                            seq_len=4096,
                            arm=arm,
                            repeat=rep,
                            latency_ms=round(float(base + rng.normal(0, 1.5)), 3),
                            numeric_ok="1",
                            post_exact_final="8",
                            post_exact_hidden="320",
                        )
                    )

    # Synthetic Qwen3 runs CSV
    with (in_dir / "qwen3_runs.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["model", "task", "ep", "batch", "pass", "rho", "base_ms", "hexa_ms", "base_act_mib", "hexa_act_mib"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for p in (1, 2):
            writer.writerow(
                {
                    "model": "Qwen3-30B-A3B",
                    "task": "prefill",
                    "ep": 8,
                    "batch": 16,
                    "pass": p,
                    "rho": 2.0,
                    "base_ms": 100.0 + p,
                    "hexa_ms": 98.0 + p,
                    "base_act_mib": 4000.0,
                    "hexa_act_mib": 2200.0,
                }
            )

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "analysis" / "reproduce.py"),
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir),
            "--bootstrap",
            "200",
            "--seed",
            "0",
        ],
        check=True,
        capture_output=True,
    )
    assert (out_dir / "replay_summary.csv").is_file()
    assert (out_dir / "prefill_latency.csv").is_file()
    assert (out_dir / "prefill_contrasts.csv").is_file()
    assert (out_dir / "qwen3_summary.csv").is_file()
    q_rows = reproduce.read_csv(out_dir / "qwen3_summary.csv")
    assert len(q_rows) == 1
    assert int(q_rows[0]["logged_passes"]) == 2


def test_fit_rule_synthetic_calibration_and_eval(tmp_path):
    rng = np.random.default_rng(99)
    cal_path = tmp_path / "calibration.csv"
    eval_path = tmp_path / "eval.csv"
    out_dir = tmp_path / "policy_out"

    cal_fields = ["topology", "layer", "x1_mib", "x2_mib", "l1_mib", "l2_mib", "w1_krows", "w2_krows", "ms1", "ms2"]
    with cal_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cal_fields)
        writer.writeheader()
        for top, slope in [("H1", 0.02), ("H2", 0.15)]:
            for layer in range(4):
                for _ in range(4):
                    x1 = float(rng.uniform(200, 600))
                    x2 = float(x1 * rng.uniform(0.5, 0.8))
                    l1 = float(rng.uniform(50, 150))
                    l2 = float(l1 + rng.uniform(50, 150))
                    w1 = float(rng.uniform(10, 40))
                    w2 = float(w1 + rng.uniform(1, 5))
                    ms2 = 10.0
                    saving = 0.5 + slope * (x1 - x2) + float(rng.normal(0, 0.05))
                    ms1 = max(1.0, ms2 + saving)
                    writer.writerow(
                        dict(
                            topology=top,
                            layer=layer,
                            x1_mib=x1,
                            x2_mib=x2,
                            l1_mib=l1,
                            l2_mib=l2,
                            w1_krows=w1,
                            w2_krows=w2,
                            ms1=ms1,
                            ms2=ms2,
                        )
                    )

    eval_fields = ["topology", "x1_mib", "x2_mib", "l1_mib", "l2_mib", "w1_krows", "w2_krows", "single_ms", "two_ms"]
    with eval_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=eval_fields)
        writer.writeheader()
        for top in ("H1", "H2"):
            for dx in (50.0, 250.0):
                writer.writerow(
                    dict(
                        topology=top,
                        x1_mib=400.0,
                        x2_mib=400.0 - dx,
                        l1_mib=80.0,
                        l2_mib=120.0,
                        w1_krows=20.0,
                        w2_krows=22.0,
                        single_ms=25.0,
                        two_ms=15.0 if top == "H2" and dx > 100 else 28.0,
                    )
                )

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "analysis" / "fit_rule.py"),
            "--calibration",
            str(cal_path),
            "--eval",
            str(eval_path),
            "--output-dir",
            str(out_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(proc.stdout)
    assert set(summary) == {"H1", "H2"}
    assert all(summary[t]["margin_ms"] >= 0.0 for t in ("H1", "H2"))
    assert (out_dir / "policy_fit.json").is_file()
    assert (out_dir / "policy_predictions.csv").is_file()


@pytest.mark.parametrize("mode", ["H1", "H2"])
def test_transport_log(mode):
    buses = [f"{i + 1}000" for i in range(8)]
    logs = []
    for s in range(8):
        for d in range(8):
            if s == d:
                continue
            kind = "SHM" if mode == "H2" and s // 2 != d // 2 else "P2P"
            logs.append(
                f"PAIRLAB_ROUTE world=8 src={s} dst={d} srcbus={buses[s]} dstbus={buses[d]} kind={kind} restricted={int(mode == 'H2')} channel=0 conn=0"
            )
    assert check("\n".join(logs), mode, buses) == 56
    with pytest.raises(ValueError):
        check("\n".join(logs[1:]), mode, buses)
    with pytest.raises(ValueError):
        check("\n".join(logs), mode, buses[::-1])


def test_reject_unpinned_nccl(tmp_path):
    src = tmp_path / "source"
    (src / "src/graph").mkdir(parents=True)
    (src / "src/graph/paths.cc").write_text("invalid", encoding="utf-8")
    with pytest.raises(RuntimeError):
        prepare(src, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert (src / "src/graph/paths.cc").read_text(encoding="utf-8") == "invalid"


def test_qwen3_plan_and_configs():
    jobs = list(table07_plan.plan())
    assert Counter(k[1] for k, _, _ in jobs) == {"prefill": 20, "train": 9, "decode": 20}
    assert len(set(tuple(cmd) for _, _, cmd in jobs)) == 49

    lock = json.loads(
        (REPO_ROOT / "experiments" / "ep8" / "configs" / "model_lock.json").read_text(
            encoding="utf-8"
        )
    )
    assert "files" in lock or len(lock) > 0
    matrix = json.loads(
        (REPO_ROOT / "experiments" / "h200" / "configs" / "qwen3_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(matrix["configurations"]) == 18
