"""Launch five fresh EP8 process groups for one matched experimental condition."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

# Prespecified for fresh runs. A precedes D three times, D precedes A twice.
ORDERS = ("ABCD", "DCBA", "BADC", "CDAB", "ABCD")
REPLAY_LAYERS = (0, 10, 20, 30, 36, 39)


def replay_paths(root):
    return [(i, root / f"layer_{i:03d}.npz") for i in REPLAY_LAYERS]


def fingerprint(inputs, layout):
    model = Path(os.environ["HEXA_MODEL_PATH"])
    sidecar = layout.with_suffix(".manifest.json")
    if sidecar.is_file():
        meta = json.loads(sidecar.read_text())
        if meta.get("synthetic"):
            raise ValueError("Use measured calibration layouts for paired runs")
        if meta.get("layout_sha256") != hashlib.sha256(layout.read_bytes()).hexdigest():
            raise ValueError("Layout differs from the build manifest")
    digest = hashlib.sha256()
    for path in [model / "config.json", model / "model.safetensors.index.json",
                 layout, *(path for _, path in inputs)]:
        with path.open("rb") as handle:
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("replay", "prefill"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--topology", choices=("H1", "H2"), required=True)
    parser.add_argument("--domain", choices=("general", "math", "code"), default="general")
    parser.add_argument("--layout-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("HEXA_MODEL_PATH"):
        parser.error("Set HEXA_MODEL_PATH to a local checkpoint")
    data = replay_paths(args.input) if args.task == "replay" else [(None, args.input)]
    fingerprint(data, args.layout_file)
    args.output_dir.mkdir(exist_ok=False, parents=True)
    for repeat in range(len(ORDERS)):
        subprocess.run([
            sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8",
            str(Path(__file__).with_name("run.py")), args.task, "--paired-repeat", str(repeat),
            "--topology", args.topology, "--domain", args.domain, "--input", str(args.input),
            "--layout-file", str(args.layout_file), "--output-dir", str(args.output_dir),
        ], check=True)


if __name__ == "__main__":
    main()
