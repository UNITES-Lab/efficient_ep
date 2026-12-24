"""Measurement controls for fresh runs. Preserve gradients through routing scores."""

import time

import torch
import torch.distributed as dist


def freeze_routers(model):
    snapshot = {}
    for name, param in model.named_parameters():
        if ".mlp.gate." in name:
            param.requires_grad_(False)
            snapshot[name] = param.detach().cpu().clone()
    if not snapshot:
        raise ValueError("No routed-expert gates found")
    return snapshot


def verify_routers(model, snapshot):
    current = {n: p for n, p in model.named_parameters() if ".mlp.gate." in n}
    if current.keys() != snapshot.keys():
        raise ValueError("Router parameter names changed")
    for name, param in current.items():
        if param.requires_grad or param.grad is not None or not torch.equal(
            param.detach().cpu(), snapshot[name]
        ):
            raise RuntimeError(f"Frozen router changed or acquired gradients: {name}")


def forward_seconds(model, scope, ids, mask):
    """Time only the selected forward. Inputs already reside on the device."""
    if scope not in ("backbone", "full"):
        raise ValueError(scope)
    target = model.model if scope == "backbone" else model
    if dist.is_initialized():
        dist.barrier()
    if ids.is_cuda:
        torch.cuda.synchronize(ids.device)
    start = time.perf_counter()
    output = target(input_ids=ids, attention_mask=mask, use_cache=False)
    if ids.is_cuda:
        torch.cuda.synchronize(ids.device)
    elapsed = time.perf_counter() - start
    del output
    return elapsed
