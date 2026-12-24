"""Single-process-group EP8 driver for fixed-route replay and ordered prefill."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from types import MethodType, SimpleNamespace
from collections import Counter

import numpy as np

if __package__:
    from .layouts import group_for, synthetic_group
else:
    from layouts import group_for, synthetic_group


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("replay", "prefill"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm", choices=list("ABCD"))
    mode.add_argument("--paired-repeat", type=int, choices=range(5))
    parser.add_argument("--topology", choices=("H1", "H2"))
    parser.add_argument("--domain", choices=("general", "math", "code"), default="general")
    parser.add_argument("--layer", type=int, default=0, help="Replay layer, zero-based")
    parser.add_argument(
        "--input", type=Path, help="Replay NPZ with ids and scores, or prefill NPY with token IDs"
    )
    parser.add_argument(
        "--layout-file",
        type=Path,
        default=None,
        help="User-generated EP8 layout JSON file (defaults to HEXA_LAYOUT_FILE or outputs/layouts.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to save the rank-0 timing JSON summary",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for synthetic layouts")
    parser.add_argument(
        "--synthetic", action="store_true", help="Small replay with seeded weights and routes"
    )
    opts = parser.parse_args()
    if opts.paired_repeat is not None:
        if opts.synthetic or not opts.topology or not opts.output_dir or not opts.layout_file or opts.layer:
            parser.error("Paired runs need --topology, --layout-file and --output-dir, without --synthetic/--layer")
        if os.environ.get("NCCL_PAIRLAB_ENABLE") != ("1" if opts.topology == "H2" else "0"):
            parser.error("Check NCCL_PAIRLAB_ENABLE against --topology")
        if opts.topology == "H2" and not os.environ.get("NCCL_PAIRLAB_BUS_GROUPS"):
            parser.error("Set NCCL_PAIRLAB_BUS_GROUPS for H2")
    if opts.synthetic:
        if opts.task != "replay" or opts.input:
            parser.error("--synthetic is available for replay without --input")
    elif not opts.input or not os.environ.get("HEXA_MODEL_PATH"):
        parser.error("Supply --input and set HEXA_MODEL_PATH for checkpoint runs")
    if not 0 <= opts.layer < 40 or (opts.task == "prefill" and opts.layer):
        parser.error("Choose a replay layer from 0 to 39")
    return opts


def read_routes(path, rank):
    if path is None:
        rng = np.random.default_rng(310 + rank)
        logits = rng.normal(size=(128, 256))
        ids = np.argsort(-logits, axis=1)[:, :8]
        scores = np.exp(np.take_along_axis(logits, ids, axis=1))
        scores /= scores.sum(1, keepdims=True)
    else:
        with np.load(path, allow_pickle=False) as data:
            all_ids, all_scores = data["ids"], data["scores"]
        if (
            all_ids.ndim != 3
            or all_ids.shape[0] != 8
            or all_ids.shape[2] != 8
            or not all_ids.size
            or all_ids.shape != all_scores.shape
            or all_ids.dtype.kind not in "iu"
            or all_scores.dtype != np.float32
        ):
            raise ValueError("Expected integer ids and FP32 scores, both [8, tokens, 8]")
        if (
            all_ids.min() < 0
            or all_ids.max() >= 256
            or (np.diff(np.sort(all_ids, axis=2), axis=2) == 0).any()
            or not np.isfinite(all_scores).all()
            or (all_scores < 0).any()
            or not np.allclose(all_scores.sum(axis=-1), 1, atol=1e-4)
        ):
            raise ValueError(
                "Expected distinct in-range expert IDs with normalized finite nonnegative scores"
            )
        ids, scores = all_ids[rank], all_scores[rank]
    return np.ascontiguousarray(ids, np.int64), np.ascontiguousarray(scores, np.float32)


def replay(args, b, device):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    bf = torch.bfloat16
    idx, scores = read_routes(args.input, b.r)
    ids, w = [torch.from_numpy(a).to(device) for a in (idx, scores)]
    x = (
        torch.randn(len(ids), 2048, dtype=bf, generator=torch.Generator().manual_seed(500 + b.r))
        * 0.1
    ).to(device)
    groups = (synthetic_group(b.layout, args.layer, seed=args.seed) if args.synthetic else
              group_for(b.layout, args.layer, layout_file=args.layout_file))
    placement = torch.tensor(groups, device=device, dtype=torch.int16)
    if args.synthetic:
        gen = torch.Generator(device=device).manual_seed(99 + args.layer)
        gp, down = [
            torch.randn(*shape, dtype=bf, device=device, generator=gen) * 0.02
            for shape in ((256, 1024, 2048), (256, 2048, 512))
        ]
    else:
        from weights_cpu import BASE, tensor

        prefix = BASE + f"layers.{args.layer}.mlp.experts."
        gp, down = [tensor(prefix + suffix).to(device) for suffix in ("gate_up_proj", "down_proj")]
    local = placement[b.r].long()
    gate, up = [z.contiguous() for z in gp.index_select(0, local).chunk(2, dim=1)]
    weights = (gate, up, down.index_select(0, local).contiguous())

    def direct(n, dtype):
        y = torch.zeros_like(x[:n], dtype=dtype)
        for expert in range(256):
            t, k = torch.where(ids[:n] == expert)
            if not len(t):
                continue
            g, u = F.linear(x[t].to(dtype), gp[expert].to(dtype)).chunk(2, -1)
            z = F.linear(F.silu(g) * u, down[expert].to(dtype))
            y.index_add_(0, t, (z * w[t, k, None]).to(dtype))
        return y

    targets = [direct(len(x), bf), direct(16, torch.float32)]

    def call():
        group = dist.group.WORLD
        if b.tr is not None:
            h, i, s, e, ctx = b.tr.dispatch(x, ids, w, placement)
        else:
            h, i, s, e, ns, nd, m, n = b.hexa.dispatch_infer_op(x, ids, w, 256, placement, group)
        z = b.hexa.compute_infer_op(h, i, s, *weights, e, group) if len(h) else torch.empty_like(h)
        return (
            b.tr.combine(z, ctx)
            if b.tr is not None
            else b.hexa.combine_infer_op(z, i, s, ns, nd, m, n, placement, group)
        )

    def verify():
        y = call()
        errors = []
        for target in targets:
            den = torch.linalg.vector_norm(target.double())
            err = torch.linalg.vector_norm(y[: len(target)].double() - target.double())
            errors.append(
                err / den if den else err if not err else torch.full_like(err, float("inf"))
            )
        worst = torch.stack(errors)
        worst.masked_fill_(~torch.isfinite(worst), float("inf"))
        dist.all_reduce(worst, op=dist.ReduceOp.MAX)
        if worst.max().item() > 0.02:
            raise RuntimeError(f"Replay validation failed {worst.tolist()}")
        return dict(max_rel_l2_bf16_fp32=worst.tolist(), tokens_per_rank=len(x))

    return call, verify


def capture_prefill(model, tokens, forward):
    """Hash the executed routes as well as the block and final outputs, outside timing."""
    import torch

    values = {}

    def record(key, tensor):
        if key in values:
            raise RuntimeError(f"Duplicate verification hook: {key}")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite tensor at {key}")
        data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
        values[key] = (tuple(tensor.shape), tensor.dtype, hashlib.sha256(data).digest())

    def route(index, result):
        logits, weights, ids = result
        record((index, "logits"), logits)
        record((index, "ids"), ids.long())
        record((index, "weights"), weights.bfloat16())

    def hidden(index, output):
        tensor = output[0] if isinstance(output, tuple) else output
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"Expected a BF16 hidden state at {index}")
        record((index, "hidden"), tensor)

    record("input", tokens)
    handles = []
    try:
        for i, layer in enumerate(model.model.layers):
            handles.append(layer.mlp.gate.register_forward_hook(
                lambda m, a, out, i=i: route(i, out)))
            handles.append(layer.register_forward_hook(
                lambda m, a, out, i=i: hidden(i, out)))
        hidden("final", forward(model))
    finally:
        for handle in handles:
            handle.remove()
    if len(values) != 4 * len(model.model.layers) + 2:
        raise RuntimeError("Missing router or decoder output")
    return values


def prefill(args, b, device):
    import torch
    import torch.distributed as dist
    import reference
    import compact_cuda

    token = np.load(args.input, allow_pickle=False)
    cfg = reference.read(reference.MODEL / "config.json")["text_config"]
    if (
        token.dtype.kind not in "iu"
        or token.ndim != 3 or token.shape[0] != 8 or token.shape[1] not in (1, 4)
        or not 0 < token.shape[2] <= 4096
        or (args.paired_repeat is not None and token.shape[2] != 4096)
        or token.min() < 0
        or token.max() >= cfg["vocab_size"]
    ):
        raise ValueError("Expected valid [8, 1 or 4, length] token IDs. Paired runs require length 4096")
    x = torch.as_tensor(token[b.r], device=device, dtype=torch.long)
    mask = torch.ones_like(x, dtype=torch.bool)

    def forward(model):
        return model.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state

    hf, _ = reference.load_hf(device)
    target = capture_prefill(hf, x, forward)
    del hf
    gc.collect()
    torch.cuda.empty_cache()
    from model_utils import load_model

    model = load_model(b.layout, "hexa", "single", layout_file=args.layout_file)
    compact_cuda.prepare(model, b)

    def invoke(self, x, ids, w):
        e = self.experts
        return b.run(x, ids, w, self.expert_layout, (e.gate_proj, e.up_proj, e.down_proj))

    for layer in model.model.layers:
        layer.mlp._dist_hexa_forward_infer = MethodType(invoke, layer.mlp)

    def verify():
        b.verify = True
        before = b.subcalls["actual_reverse"]
        got = capture_prefill(model, x, forward)
        ok = (
            len(target) == 162
            and got == target
            and b.subcalls["actual_reverse"] - before == 40
        )
        passed = torch.tensor(int(ok), device=device)
        dist.all_reduce(passed)
        if passed.item() != 8:
            raise RuntimeError("Ordered model failed input, router, layer or final bitwise comparison")
        b.verify = False
        return dict(identical_layers=320, identical_final=8, local_batch=len(x),
                    seq_len=x.shape[1], identical_router_logits=320, identical_ids=320,
                    identical_bf16_weights=320, identical_inputs=8)

    return lambda: forward(model), verify


def measure(args, rank, device, transport):
    import torch
    import torch.distributed as dist
    import hexa_moe

    exchange = "two" if args.arm in "BD" else "single"
    layout = "occult_coactivation" if args.arm in "AB" else "hexa_u2"
    b = SimpleNamespace(
        r=rank,
        layout=layout,
        hexa=hexa_moe,
        tr=transport if exchange == "two" else None,
        j={"exchange": exchange},
        calls=Counter(),
        mode="compact",
        verify=True,
    )
    with torch.no_grad():
        call, verify = (replay if args.task == "replay" else prefill)(args, b, device)
        before = verify()
        warm, iters = (5, 20) if args.task == "replay" else (2, 5)
        for _ in range(warm):
            call()
        timings = []
        for _ in range(iters):
            dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = call()
            torch.cuda.synchronize()
            ms = 1000 * (time.perf_counter() - start)
            elapsed = torch.tensor(ms, device=device, dtype=torch.float64)
            elapsed.masked_fill_(~torch.isfinite(out).all(), float("inf"))
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            if not torch.isfinite(elapsed):
                raise RuntimeError("Nonfinite timed output")
            timings.append(elapsed.item())
            del out
        after = verify()
    return dict(
        task=args.task,
        arm=args.arm,
        layout=layout,
        exchange=exchange,
        synthetic=args.synthetic,
        layer=args.layer if args.task == "replay" else None,
        before=before,
        after=after,
        max_rank_ms=timings,
        median_ms=statistics.median(timings),
    )


def paired_repeat(args, rank, device, transport):
    from factorial import ORDERS, replay_paths, fingerprint
    import torch
    import torch.distributed as dist
    from layouts import load_layouts

    layouts = load_layouts(args.layout_file)
    if not {"occult_coactivation", "hexa_u2"}.issubset(layouts):
        raise ValueError("Matched runs need Occult and Hexa u2 layouts")
    inputs = replay_paths(args.input) if args.task == "replay" else [(None, args.input)]
    # Every rank checks the same file identities before measurements start.
    signature = fingerprint(inputs, args.layout_file)
    signatures = [None] * 8
    dist.all_gather_object(signatures, signature)
    if len(set(signatures)) != 1:
        raise ValueError("Ranks disagree on layouts, model index or inputs")
    order = ORDERS[args.paired_repeat]
    rows = []
    for arm in order:
        for layer, path in inputs:
            job = SimpleNamespace(**vars(args))
            job.arm, job.layer, job.input = arm, layer, path
            rows.append(measure(job, rank, device, transport))
            gc.collect()
            torch.cuda.empty_cache()
    return dict(task=args.task, topology=args.topology, domain=args.domain, order=order,
                repeat=args.paired_repeat, signature=signature, rows=rows)


def main():
    args = parse()
    import torch
    import torch.distributed as dist
    from two_stage import TwoStage

    if int(os.environ.get("WORLD_SIZE", 0)) != 8 or os.environ.get("LOCAL_RANK") != os.environ.get(
        "RANK"
    ):
        raise RuntimeError("Launch with torchrun on one host with eight GPUs")
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        paired = args.paired_repeat is not None
        transport = TwoStage() if paired or args.arm in "BD" else None
        if paired:
            payload = paired_repeat(args, rank, device, transport)
            filename = f"repeat_{args.paired_repeat}.json"
        else:
            payload = measure(args, rank, device, transport)
            suffix = f"_layer{args.layer}" if args.task == "replay" else ""
            filename = f"{args.task}_{args.arm}{suffix}.json"
        if rank == 0:
            encoded = json.dumps(payload, allow_nan=False)
            if args.output_dir is not None:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                with (args.output_dir / filename).open("x", encoding="utf-8") as output:
                    output.write(encoded + "\n")
            print(encoded)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
