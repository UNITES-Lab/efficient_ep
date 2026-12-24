"""Print independent launch commands for the Qwen3 benchmark matrix. No GPU jobs are launched."""

import argparse
import json
from pathlib import Path
import shlex

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[1] / "experiments" / "h200" / "configs" / "qwen3_matrix.json"
)


def load_config(config_path=DEFAULT_CONFIG):
    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return data["configurations"], data["default_repeats"]


def plan(
    *,
    config_path=DEFAULT_CONFIG,
    output_dir=Path("outputs"),
    models_dir=Path("models"),
    data_path=Path("data/paper/github_python.jsonl"),
    num_repeats=None,
):
    configs, default_repeats = load_config(config_path)
    ledger = Path(output_dir) / "table07_fresh.jsonl"
    for entry in configs:
        model = str(entry["model"])
        task = str(entry["task"])
        ep = str(entry["ep"])
        batch = str(entry["batch"])
        seq = str(entry["seq_len"])
        key = (model, task, ep, batch, seq)
        repeats = num_repeats if num_repeats is not None else int(default_repeats[task])
        for i in range(1, 1 + repeats):
            cmd = [
                "torchrun",
                "--standalone",
                f"--nproc-per-node={ep}",
                "experiments/h200/qwen3_e2e.py",
                "--model",
                str(Path(models_dir) / model),
                "--task",
                task,
                "--variants",
                "deepseek",
                "hexa-gather",
                "--data",
                str(data_path),
                "--attn",
                "flash_attention_3",
                "--reps",
                "2",
                "--json",
                str(ledger),
                "--json-pass",
                str(i),
            ]
            if task == "decode":
                cmd += ["--batch", batch, "--prompt-len", seq, "--steps", "32"]
            else:
                cmd += ["--seq-len", seq, "--tokens", str(int(batch) * int(seq))]
            yield key, i, cmd


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--output-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--data", type=Path, default=Path("data/paper/github_python.jsonl"))
    ap.add_argument("--num-repeats", type=int, default=None)
    ap.add_argument("--task", choices=("prefill", "decode", "train"))
    ap.add_argument("--model", choices=("30B", "235B"))
    ap.add_argument("--ep", choices=("2", "4", "8"))
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    for (model, task, ep, _, _), _, cmd in plan(
        config_path=a.config,
        output_dir=a.output_dir,
        models_dir=a.models_dir,
        data_path=a.data,
        num_repeats=a.num_repeats,
    ):
        if a.task and a.task != task:
            continue
        if a.model and a.model not in model:
            continue
        if a.ep and a.ep != ep:
            continue
        print(shlex.join(cmd))


if __name__ == "__main__":
    main()
