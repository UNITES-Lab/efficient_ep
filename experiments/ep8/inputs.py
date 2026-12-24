"""Pack local text or record fresh top-eight routes on one GPU."""

import argparse
from pathlib import Path
import hashlib
import json
import os
import numpy as np


if __package__:
    from .factorial import REPLAY_LAYERS
else:
    from factorial import REPLAY_LAYERS


def token_stream(lines, tokenizer, need, *, seen=None, excluded=None):
    ids = []
    for line in lines:
        text = line.strip()
        if not text:
            continue
        doc = tokenizer.encode(text, add_special_tokens=False)
        key = hashlib.sha256(np.asarray(doc, dtype="<i8").tobytes()).digest()
        if excluded is not None and key in excluded:
            raise ValueError("A tokenized document occurs in both calibration and evaluation")
        if seen is not None:
            seen.add(key)
        ids.extend(doc)
        ids.append(248046)
        if len(ids) >= need:
            return np.asarray(ids[:need], dtype=np.int64)
    raise ValueError(f"Need {need} tokens including separators. Found {len(ids)}.")


def pack(lines, tokenizer, batch):
    return token_stream(lines, tokenizer, 8 * batch * 4096).reshape(8, batch, 4096)


def split_inputs(calibration, evaluation, tokenizer, *, count, batch, skip):
    """Keep calibration documents disjoint from the evaluation prefix consumed."""
    if count < 1 or skip < 0 or batch not in (1, 4):
        raise ValueError("Invalid token count, prefix or batch")
    seen = set()
    prior = token_stream(calibration, tokenizer, count, seen=seen)
    width = skip + batch * 4096
    rows = token_stream(evaluation, tokenizer, 8 * width, excluded=seen).reshape(8, width)
    return prior, rows[:, skip:].reshape(8, batch, 4096)


def capture(tokens, dest, *, calibration=False):
    import torch
    from reference import load_hf
    from run import read_routes

    if tokens.dtype.kind not in "iu" or not tokens.size:
        raise ValueError("Expected nonempty integer tokens")
    if calibration:
        if tokens.ndim != 1:
            raise ValueError("Calibration requires a flat calibration token stream")
        layers = tuple(range(40))
    else:
        if tokens.shape != (8, 1, 4096):
            raise ValueError("Replay requires a batch-one file")
        layers = REPLAY_LAYERS
    device = torch.device("cuda", 0)
    # Keep only uint8 expert IDs for the prior (320 MiB for 2^20 tokens).
    ids = {i: np.empty((tokens.size, 8), np.uint8) for i in layers}
    scores = {} if calibration else {i: np.empty((tokens.size, 8), np.float32) for i in layers}
    flat = tokens.reshape(-1)
    called = set()

    def hook(i):
        def store(_module, _args, result):
            _, weights, indices = result
            rows = indices.reshape(-1, 8).cpu().numpy()
            if i in called or len(rows) != end - start or rows.min() < 0 or rows.max() >= 256:
                raise ValueError(f"Unexpected router output at layer {i}")
            ids[i][start:end] = rows
            if not calibration:
                scores[i][start:end] = weights.reshape(-1, 8).float().cpu().numpy()
            called.add(i)
        return store

    with torch.no_grad():
        model, _ = load_hf(device)
        handles = [model.model.layers[i].mlp.gate.register_forward_hook(hook(i)) for i in layers]
        try:
            for start in range(0, len(flat), 4096):
                end = min(start + 4096, len(flat))
                called.clear()
                x = torch.as_tensor(flat[start:end], dtype=torch.long, device=device)[None, :]
                model.model(input_ids=x, attention_mask=torch.ones_like(x, dtype=torch.bool), use_cache=False)
                if called != set(layers):
                    raise RuntimeError("Missing router activations")
        finally:
            for handle in handles:
                handle.remove()
    dest.mkdir(parents=True, exist_ok=False)
    for i in layers:
        path = dest / f"layer_{i:03d}.npz"
        if calibration:
            np.savez(path, ids=ids[i])
        else:
            np.savez(path, ids=ids[i].reshape(8, 4096, 8), scores=scores[i].reshape(8, 4096, 8))
            read_routes(path, 0)
        print(path, ids[i].shape)
    manifest = dict(kind="calibration" if calibration else "replay", tokens=int(tokens.size),
                    layers=layers, input_sha256=hashlib.sha256(flat.tobytes()).hexdigest())
    (dest / "capture.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    t = commands.add_parser("pack")
    t.add_argument("text", type=Path)
    t.add_argument("output", type=Path)
    t.add_argument("--batch", choices=[1, 4], type=int, default=1)
    split = commands.add_parser("prepare", help="Pack separate calibration and evaluation inputs")
    split.add_argument("calibration", type=Path)
    split.add_argument("evaluation", type=Path)
    split.add_argument("outdir", type=Path)
    split.add_argument("--count", type=int, default=1_048_966)
    split.add_argument("--batch", type=int, choices=(1, 4), default=4)
    split.add_argument("--skip-per-rank", type=int, default=65_536)
    r = commands.add_parser("capture")
    r.add_argument("--calibration", action="store_true", help="Collect 40-layer IDs instead of six replay traces")
    r.add_argument("tokens", type=Path)
    r.add_argument("outdir", type=Path)
    args = parser.parse_args()
    if args.task in ("pack", "prepare"):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            os.environ["HEXA_MODEL_PATH"], local_files_only=True
        )
        if args.task == "prepare":
            with args.calibration.open(encoding="utf-8") as c, args.evaluation.open(encoding="utf-8") as e:
                prior, inputs = split_inputs(c, e, tokenizer, count=args.count, batch=args.batch,
                                             skip=args.skip_per_rank)
            args.outdir.mkdir(parents=True, exist_ok=False)
            np.save(args.outdir / "calibration.npy", prior, allow_pickle=False)
            np.save(args.outdir / "batch1.npy", inputs[:, :1], allow_pickle=False)
            if args.batch == 4:
                np.save(args.outdir / "batch4.npy", inputs, allow_pickle=False)
            return
        with args.text.open(encoding="utf-8") as lines:
            tokens = pack(lines, tokenizer, args.batch)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as f:
            np.save(f, tokens, allow_pickle=False)
        print(args.output, tokens.shape)
    else:
        if args.outdir.exists():
            parser.error("Choose a fresh destination")
        capture(np.load(args.tokens, allow_pickle=False), args.outdir, calibration=args.calibration)


if __name__ == "__main__":
    main()
