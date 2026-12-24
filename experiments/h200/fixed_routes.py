"""Per-rank, in-process capture and replay for paired Qwen loss evaluations."""

import hashlib

import torch


def _update(digest, tensor):
    x = tensor.detach().contiguous().cpu()
    digest.update(str((tuple(x.shape), x.dtype)).encode())
    digest.update(x.view(torch.uint8).numpy().tobytes())


class FixedRoutes:
    """Cache only input IDs and the selected slots and FP32 coefficients on CPU."""

    def __init__(self, layers, top_k):
        self.layers = layers
        self.top_k = top_k
        self.records = {}
        self.inputs = {}
        self.reference = None
        self.visited = set()
        self.chunk = None
        self.capturing = True
        self.completed = 0

    def begin(self, chunk, tokens):
        if self.chunk is not None and self.next_layer != self.layers:
            raise ValueError("Incomplete route trace for preceding input")
        if chunk in self.visited:
            raise ValueError("Repeated input chunk")
        if self.capturing:
            self.inputs[chunk] = tokens.detach().to("cpu", copy=True)
        elif chunk not in self.inputs or not torch.equal(self.inputs[chunk], tokens.cpu()):
            raise ValueError("Token IDs changed during fixed-route evaluation")
        self.visited.add(chunk)
        self.chunk = chunk
        self.next_layer = 0
        self.rows = tokens.numel()

    def select(self, layer, ids, weights):
        if self.chunk is None or layer != self.next_layer or layer >= self.layers:
            raise ValueError("Unexpected MoE layer order in fixed-route evaluation")
        if (ids.shape != (self.rows, self.top_k) or weights.shape != ids.shape
                or weights.dtype != torch.float32 or ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Expected one top-k ID and FP32 score vector per token")
        key = (self.chunk, layer)
        self.next_layer += 1
        if self.capturing:
            saved = (ids.detach().to("cpu", copy=True), weights.detach().to("cpu", copy=True))
            if not torch.isfinite(saved[1]).all():
                raise ValueError("Nonfinite routing scores")
            self.records[key] = saved
            return ids, weights

        saved_ids, saved_weights = self.records[key]
        if ids.dtype != saved_ids.dtype:
            raise ValueError("Expert index dtype changed")
        return (saved_ids.to(ids.device, copy=True), saved_weights.to(weights.device, copy=True))

    def finish(self, variant):
        if (not self.visited or self.visited != self.inputs.keys()
                or self.next_layer != self.layers or len(self.records) != len(self.inputs) * self.layers):
            raise ValueError("Incomplete fixed-route evaluation")
        if self.capturing:
            self.reference = variant
            inputs, routes = hashlib.sha256(), hashlib.sha256()
            for chunk, tokens in self.inputs.items():
                _update(inputs, tokens)
                for layer in range(self.layers):
                    for tensor in self.records[chunk, layer]:
                        _update(routes, tensor)
            self.input_hash = inputs.hexdigest()
            self.route_hash = routes.hexdigest()
        self.capturing = False
        self.visited.clear()
        self.chunk = None
        self.completed += 1

    def summary(self):
        if self.chunk is not None or self.completed < 2:
            raise ValueError("Need a complete capture and at least one complete replay")
        return dict(reference=self.reference, chunks=len(self.inputs), layers=self.layers,
                    route_vectors=sum(x.numel() for x in self.inputs.values()) * self.layers,
                    variants=self.completed, inputs_sha256=self.input_hash, routes_sha256=self.route_hash)
