"""Shared, explicit layout selection and measurement for physical EP runs."""

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist


def add_arguments(parser):
    parser.add_argument("--expert-layout-dir", type=Path, help="Root containing group_size_*/unit_size_*")
    parser.add_argument("--unit-size", type=int, choices=(2, 4))
    parser.add_argument("--report", type=Path, help="Write a fresh JSON report on rank zero")


def model_config(args, config_class, world):
    if (args.expert_layout_dir is None) != (args.unit_size is None):
        raise ValueError("Specify both --expert-layout-dir and --unit-size, or neither")
    if args.batch_size < 1 or args.max_length < 1:
        raise ValueError("Batch size and maximum length must be positive")
    config = config_class.from_pretrained(args.model_dir, local_files_only=True)
    text = getattr(config, "text_config", config)
    if args.unit_size is not None:
        text.use_customized_layout = True
        text.unit_size = args.unit_size
        text.expert_layout_base_dir = str(args.expert_layout_dir)
    if text.num_experts % world:
        raise ValueError("Expert count must be divisible by EP world size")
    if getattr(text, "use_customized_layout", False):
        if not text.expert_layout_base_dir or not text.unit_size:
            raise ValueError("Incomplete customized layout in checkpoint config")
        size = text.num_experts // world
        if size % text.unit_size:
            raise ValueError("Unit size must divide rank capacity")
        root = Path(text.expert_layout_base_dir) / f"group_size_{size}" / f"unit_size_{text.unit_size}"
        for layer in range(text.num_hidden_layers):
            path = root / f"layer_{layer:03d}.json"
            groups = json.loads(path.read_text())["group"]
            if (len(groups) != world or any(len(row) != size for row in groups)
                    or any(type(e) is not int for row in groups for e in row)
                    or sorted(e for row in groups for e in row) != list(range(text.num_experts))):
                raise ValueError(f"Invalid expert permutation in {path}")
    return config


def check_layout(model, config, world):
    """Validate loaded buffers against the requested layout on every rank."""
    text = getattr(config, "text_config", config)
    size = text.num_experts // world
    custom = getattr(text, "use_customized_layout", False)
    digest = hashlib.sha256()
    count = 0
    for module in model.modules():
        if not hasattr(module, "expert_layout"):
            continue
        groups = module.expert_layout.tolist()
        if custom:
            root = Path(text.expert_layout_base_dir) / f"group_size_{size}" / f"unit_size_{text.unit_size}"
            expected = json.loads((root / f"layer_{count:03d}.json").read_text())["group"]
        else:
            expected = [list(range(i * size, (i + 1) * size)) for i in range(world)]
        if groups != expected:
            raise ValueError(f"Loaded expert layout differs at layer {count}")
        digest.update(json.dumps(groups).encode())
        count += 1
    if count != text.num_hidden_layers:
        raise ValueError(f"Expected {text.num_hidden_layers} routed layers, got {count}")
    result = dict(layout="custom" if custom else "identity", layers=count,
                  unit_size=text.unit_size if custom else None, layout_sha256=digest.hexdigest())
    if world > 1:
        copies = [None] * world
        dist.all_gather_object(copies, result)
        if any(item != result for item in copies):
            raise ValueError("Inconsistent expert layouts across ranks")
    return result


def summarize(ranks):
    """Take the slowest rank for each observation before averaging."""
    lengths = {len(row["elapsed_s"]) for row in ranks}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("Require equal, nonempty timed windows on every rank")
    if not all(math.isfinite(t) and t > 0 for row in ranks for t in row["elapsed_s"]):
        raise ValueError("Expected finite positive durations")
    slowest = [max(times) for times in zip(*(row["elapsed_s"] for row in ranks))]
    result = dict(max_rank_elapsed_s=slowest, mean_max_rank_s=sum(slowest) / len(slowest))
    for key in ("torch_peak_mib", "sampled_device_peak_mib"):
        peaks = [r[key] for r in ranks]
        if None not in peaks:
            result[f"mean_rank_{key}"] = sum(peaks) / len(peaks)
            result[f"max_rank_{key}"] = max(peaks)
    return result


def report(args, layout, durations, sampled_peak, *, data_path, **settings):
    world = dist.get_world_size() if dist.is_initialized() else 1
    row = dict(elapsed_s=durations, sampled_device_peak_mib=sampled_peak or None,
               torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None)
    ranks = [row] * world
    if world > 1:
        dist.all_gather_object(ranks, row)
    stats = summarize(ranks)
    if world == 1 or dist.get_rank() == 0:
        with open(data_path, "rb") as f:
            data_hash = hashlib.file_digest(f, "sha256").hexdigest() if args.report else None
        info = dict(source="fresh_physical_run", backend="hexa", ep=world,
                    model=Path(args.model_dir).name, dataset=Path(data_path).name,
                    dataset_sha256=data_hash, add_special_tokens=args.add_special_tokens,
                    torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                    gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                    batch_per_rank=args.batch_size, max_length=args.max_length,
                    dtype=args.dtype, attention=args.attn_implementation, **layout, **settings,
                    summary=stats, ranks=ranks)
        print("Physical EP summary", json.dumps(stats), flush=True)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x") as f:
                json.dump(info, f, allow_nan=False, indent=2)
                f.write("\n")


def dispatch_counts(ids, groups):
    """Rows per destination rank for the actual routed tensor, including padding."""
    world = groups.shape[0]
    owners = torch.empty(groups.numel(), dtype=torch.long, device=ids.device)
    owners[groups.long().flatten()] = torch.arange(world, device=ids.device).repeat_interleave(groups.shape[1])
    dest = owners[ids.long().reshape(-1, ids.shape[-1])]
    hits = torch.zeros((len(dest), world), dtype=torch.bool, device=ids.device)
    hits.scatter_(1, dest, True)
    return torch.stack((hits.sum(0), torch.bincount(dest.flatten(), minlength=world)))


def profile_dispatch(model, forward, specs, output, world):
    """Count traffic after the timing and memory windows, one sample per layer and batch."""
    counts, handles = [], []

    def hook(module):
        def record(gate, args, result):
            counts.append(dispatch_counts(result[2], module.expert_layout))
        return record

    try:
        for layer in model.modules():
            if hasattr(layer, "expert_layout"):
                handles.append(layer.gate.register_forward_hook(hook(layer)))
        for _, texts in specs:
            forward(texts)
    finally:
        for handle in handles:
            handle.remove()
    if not handles or len(counts) != len(handles) * len(specs):
        raise ValueError("Expected one router result per routed layer and forward")
    rows = torch.stack(counts)
    if world > 1:
        dist.all_reduce(rows)
        if dist.get_rank() != 0:
            return
    result = {"ranks": world, "layers": len(handles), "batches": len(specs),
              "includes_padding": True, "includes_local": True}
    for key, values in zip(("sfd_rows", "expert_assignments"), rows.cpu().unbind(1)):
        totals = values.double().sum(0)
        result[key] = dict(batch_layer_rank=values.tolist(),
                           cv_of_rank_totals=(totals.std(unbiased=False) / totals.mean()).item())
    if output:
        with output.with_suffix(".dispatch.json").open("x") as f:
            json.dump(result, f, allow_nan=False)
    else:
        print(json.dumps(result))


def sft_batch(sequences, prompts, length, pad_id, device):
    """Populate unshifted causal labels from actual tokens and mask by position."""
    pin = device.type == "cuda"
    ids = torch.full((len(sequences), length), pad_id, dtype=torch.long, pin_memory=pin)
    mask = torch.zeros_like(ids, pin_memory=pin)
    labels = torch.full_like(ids, -100, pin_memory=pin)
    for i, (tokens, prefix) in enumerate(zip(sequences, prompts, strict=True)):
        n = len(tokens)
        if not 0 <= prefix <= n <= length:
            raise ValueError("Invalid sequence or prompt length")
        ids[i, :n] = torch.as_tensor(tokens, dtype=torch.long)
        mask[i, :n] = 1
        # EOS may also serve as the padding ID. Retain real EOS targets.
        labels[i, prefix:n] = ids[i, prefix:n]
    count = int(labels[:, 1:].ne(-100).sum())
    return dict(input_ids=ids.to(device, non_blocking=pin),
                attention_mask=mask.to(device, non_blocking=pin),
                labels=labels.to(device, non_blocking=pin), n_supervised_cpu=count)
