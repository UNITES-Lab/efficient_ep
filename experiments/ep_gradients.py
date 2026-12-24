"""Gradient handling for the physical runners with a single world EP group."""

import math

import torch
import torch.distributed as dist


def split_dp_and_ep_params(model):
    """Only the three local routed expert matrices are sharded."""
    shared, shards = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if ".mlp.experts." in name:
            if name.rsplit(".mlp.experts.", 1)[1] not in {"gate_proj", "up_proj", "down_proj"}:
                raise ValueError(f"Unrecognized routed expert parameter: {name}")
            shards.append((name, param))
        else:
            shared.append((name, param))
    if not shared or not shards:
        raise ValueError("Expected both replicated weights and local expert shards")
    return shared, shards


def supervision_weight(count, device):
    """Convert a local CE mean to a global token mean after averaging gradients."""
    totals = torch.tensor([count, int(count == 0)], device=device)
    world = 1
    if dist.is_initialized():
        dist.all_reduce(totals)
        world = dist.get_world_size()
    tokens, empty = totals.tolist()
    # Avoid an undefined local mean and keep the collective order aligned.
    return 0.0 if empty else count * world / tokens


@torch.no_grad()
def sync_and_clip(shared, shards, max_norm):
    """Differentiate the mean of rank-local objectives and clip one logical model.

    Each expert owner already receives contributions from all source ranks via
    EP backward. Divide its local gradients by world size, never all-reduce
    different experts together. Include a replicated gradient in the norm once.
    """
    if not math.isfinite(max_norm) or max_norm < 0:
        raise ValueError("max_norm must be finite and nonnegative")
    world = dist.get_world_size() if dist.is_initialized() else 1
    device = shared[0][1].device
    if world > 1:
        # An unused parameter on one rank must not change the collective order.
        used = torch.tensor([p.grad is not None for _, p in shared],
                            dtype=torch.int32, device=device)
        dist.all_reduce(used)
        for (_, param), count in zip(shared, used.tolist()):
            if count == 0:
                continue
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            dist.all_reduce(param.grad)
            param.grad.div_(world)
        for _, param in shards:
            if param.grad is not None:
                param.grad.div_(world)

    if max_norm == 0:
        return None

    def squared_norm(params):
        terms = [torch.linalg.vector_norm(p.grad, dtype=torch.float32).square()
                 for _, p in params if p.grad is not None]
        return torch.stack(terms).sum() if terms else torch.zeros((), device=device)

    total = squared_norm(shards)
    if world == 1 or dist.get_rank() == 0:
        total.add_(squared_norm(shared))
    if world > 1:
        dist.all_reduce(total)
    norm = total.sqrt()
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite global gradient norm")
    factor = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    for _, param in shared + shards:
        if param.grad is not None:
            param.grad.mul_(factor)
    return norm


@torch.no_grad()
def verify_replicas(shared):
    """Hash trainable replicated parameters in bounded host chunks outside timing."""
    import hashlib

    digest = hashlib.sha256()
    for name, parameter in shared:
        digest.update(str((name, tuple(parameter.shape), parameter.dtype)).encode())
        data = parameter.detach().contiguous().reshape(-1).view(torch.uint8)
        for part in data.split(16 * 1024 * 1024):
            digest.update(part.cpu().numpy())
    result = digest.hexdigest()
    if dist.is_initialized():
        values = [None] * dist.get_world_size()
        dist.all_gather_object(values, result)
        if any(v != result for v in values):
            raise RuntimeError("Replicated parameters differ across EP ranks")
    return result
