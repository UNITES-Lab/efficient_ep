import os, pathlib, json, argparse, time, hashlib, zipfile, numpy as np, torch, torch.distributed as dist
from model_utils import load_model, R
import sys
sys.path.insert(0, str(R.parent))
from hexa_protocol import freeze_routers, verify_routers

p = argparse.ArgumentParser()
p.add_argument("--layout", choices=["identity", "hexa_u2"], default="identity")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=20)
p.add_argument("--phase", choices=["smoke", "main"], default="smoke")
p.add_argument("--checkpointing", action="store_true")
a = p.parse_args()
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dev = torch.device("cuda", rank)
dist.init_process_group("nccl", device_id=dev)
torch.manual_seed(a.seed)
np.random.seed(a.seed)
backend = "native_train" if a.layout == "identity" else "hexa"
model = load_model(a.layout, backend=backend)
model.train()
frozen = freeze_routers(model)
if len(frozen) != 40:
    raise ValueError("Expected one routed gate weight per decoder layer")
if a.checkpointing:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
replicated = [(n, p) for n, p in params if ".mlp.experts." not in n]
optimizer = torch.optim.AdamW([p for _, p in params], lr=2e-5, weight_decay=0, fused=True)
manifest = json.loads((R / "data/numina_sft_manifest.json").read_text())
pad = manifest["pad_id"]
rows = [json.loads(s) for s in (R / "data/numina_sft.jsonl").read_text().splitlines()]
train = [x for x in rows if x["split"] == "train"]
probe = [x for x in rows if x["split"] == "probe"]
order = np.random.default_rng(a.seed).permutation(len(train))[:4000].tolist()
dest = R / "raw/sft" / a.phase / f"{a.layout}_s{a.seed}"
dest.mkdir(parents=True, exist_ok=True)
config = {
    **vars(a),
    "model_revision": "59d61f3ce65a6d9863b86d2e96597125219dc754",
    "dataset_manifest": manifest,
    "optimizer": "torch AdamW fused; BF16 params and moments; no FP32 master",
    "lr": 2e-5,
    "weight_decay": 0,
    "eps": 1e-8,
    "betas": [0.9, 0.999],
    "warmup_steps": 0,
    "max_grad_norm": 1,
    "batch_per_rank": 1,
    "global_batch": 8,
    "sequence_length": 2048,
    "gradient_accumulation": 1,
    "frozen_router": True,
    "trainable_text_parameters_per_rank": sum(p.numel() for _, p in params),
    "layout_source": "fixed step-zero FineWeb 1M calibration",
    "backend": backend,
    "baseline_scope": "identity with native DeepEP/DeepGEMM autograd adapter vs Hexa layout/runtime; native gate/up use one contiguous fused parameter without duplicate storage; weight gradients use cuBLAS as documented; complete text model, shared attention/GDN",
    "order_hash": hashlib.sha256(json.dumps(order).encode()).hexdigest(),
    "timing_scope": "complete SFT forward/lm_head/backward/replicated SUM/global clip/fused AdamW; early embedding gradient diagnostic and probes/checkpoints are outside timed window; step allocator peaks reset before forward",
    "unused_parameter_policy": "explicit zero gradients for all trainable parameters, including empty local expert groups; identical AdamW moment decay policy for both backends",
    "loss_normalization": "sum answer CE / all-rank supervised token count; replicated gradients SUM, local expert gradients already gathered by EP",
    "checkpoints": "model-weight XOR delta against pinned original checkpoint; training RNG saved, optimizer not saved (model/evaluation reproduction, not direct training resume); intermediate checkpoints contain probes and metadata only due disk quota",
}
(dest / f"config_rank{rank}.json").write_text(json.dumps(config, indent=2))
base = (
    {
        n: p.detach().cpu().view(torch.int16).clone()
        for n, p in model.named_parameters()
        if ".mlp.experts." in n or rank == 0
    }
    if a.phase == "main"
    else None
)


def batch(item):
    ids = item["input_ids"]
    n = len(ids)
    x = torch.full((1, 2048), pad, device=dev, dtype=torch.long)
    x[0, :n] = torch.tensor(ids, device=dev)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, :n] = True
    labels = x[:, 1:].clone()
    labels[:, : max(0, item["prompt_length"] - 1)] = -100
    labels[:, max(0, n - 1) :] = -100
    return x, mask, labels


def forward_loss(item):
    x, mask, labels = batch(item)
    h = model.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
    logits = model.lm_head(h[:, :-1])
    loss = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        labels.flatten(),
        ignore_index=-100,
        reduction="sum",
    )
    return loss, int((labels != -100).sum()), int(mask.sum())


def checkpoint(step):
    if a.phase != "main":
        return
    folder = dest / f"checkpoint_{step:04d}"
    folder.mkdir(exist_ok=True)
    meta = {
        "step": step,
        "rank": rank,
        "layout": a.layout,
        "seed": a.seed,
        "base_revision": config["model_revision"],
        "format": "ZIP_DEFLATED level3 byte-plane shuffled per-parameter NumPy uint16 XOR against original BF16; replicated parameters saved only on rank0; metadata maps hash to name",
        "parameters": {},
    }
    if step and step != a.steps:
        (folder / f"rank{rank}_manifest.json").write_text(
            json.dumps(
                {
                    **meta,
                    "weights_saved": False,
                    "reason": "intermediate routing/loss probe only; final checkpoint retained; disk capacity",
                },
                indent=2,
            )
        )
        dist.barrier()
        return
    if step:
        with zipfile.ZipFile(
            folder / f"rank{rank}_weights_xor.zip",
            "w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=3,
            allowZip64=True,
        ) as z:
            for name, param in model.named_parameters():
                if name not in base:
                    continue
                arr = param.detach().cpu().view(torch.int16).numpy().view(np.uint16)
                delta = np.bitwise_xor(arr, base[name].numpy().view(np.uint16))
                key = hashlib.sha256(name.encode()).hexdigest() + ".npy"
                meta["parameters"][key] = {
                    "name": name,
                    "shape": list(param.shape),
                    "dtype": "bfloat16",
                    "encoding": "uint16_xor_byte_planes",
                    "reconstructed_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                }
                packed = delta.reshape(-1).view(np.uint8).reshape(-1, 2).T.copy()
                with z.open(key, "w", force_zip64=True) as f:
                    np.save(f, packed, allow_pickle=False)
        torch.save(
            {
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state(),
                "numpy": np.random.get_state(),
                "optimizer_step": step,
            },
            folder / f"rank{rank}_rng.pt",
        )
    (folder / f"rank{rank}_manifest.json").write_text(json.dumps(meta, indent=2))
    dist.barrier()


def evaluate_probe(step):
    model.eval()
    item = probe[rank]
    x, mask, labels = batch(item)
    captured = {}
    handles = []

    def hook(li):
        def capture(m, inp, out):
            _, w, i = out
            captured[li] = (
                i[mask.reshape(-1)].detach().cpu().numpy().astype(np.int16),
                w[mask.reshape(-1)].detach().cpu().float().numpy(),
            )

        return capture

    for li, layer in enumerate(model.model.layers):
        handles.append(layer.mlp.gate.register_forward_hook(hook(li)))
    with torch.no_grad():
        h = model.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
        logits = model.lm_head(h[:, :-1])
        loss = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            labels.flatten(),
            ignore_index=-100,
            reduction="sum",
        )
        v = torch.tensor(
            [float(loss), int((labels != -100).sum())], device=dev, dtype=torch.float64
        )
        dist.all_reduce(v)
    for hnd in handles:
        hnd.remove()
    folder = dest / "probe"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(
        folder / f"step{step:04d}_rank{rank}.npz",
        topk_ids=np.stack([captured[i][0] for i in range(40)]),
        topk_weights=np.stack([captured[i][1] for i in range(40)]),
        document_id=item["id"],
    )
    record = {
        "step": step,
        "loss": float(v[0] / v[1]),
        "global_answer_tokens": int(v[1]),
        "probe_document_ids": [x["id"] for x in probe[:8]],
    }
    if rank == 0:
        (folder / f"step{step:04d}_loss.json").write_text(json.dumps(record, indent=2))
        print("probe", record, flush=True)
    model.train()
    return record


checkpoint(0)
evaluate_probe(0)
trajectory = []
wall = time.perf_counter()
for step in range(1, a.steps + 1):
    optimizer.zero_grad(set_to_none=True)
    item = train[order[(step - 1) * 8 + rank]]
    x, mask, labels = batch(item)
    nt = torch.tensor(int((labels != -100).sum()), device=dev)
    dist.all_reduce(nt)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    h = model.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
    logits = model.lm_head(h[:, :-1])
    loss_sum = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        labels.flatten(),
        ignore_index=-100,
        reduction="sum",
    )
    loss = loss_sum / nt
    loss.backward()
    for _, param in params:
        if param.grad is None:
            param.grad = torch.zeros_like(param)
    for name, param in replicated:
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
    norm2 = torch.zeros((), device=dev, dtype=torch.float64)
    for name, param in params:
        if param.grad is not None and (".mlp.experts." in name or rank == 0):
            norm2 += param.grad.float().square().sum().double()
    dist.all_reduce(norm2)
    gn = norm2.sqrt()
    coef = (1 / (gn + 1e-6)).clamp(max=1)
    for _, param in params:
        if param.grad is not None:
            param.grad.mul_(coef)
    if not bool(torch.isfinite(gn)) or not bool(torch.isfinite(loss)):
        raise RuntimeError("Nonfinite training loss or gradient norm")
    optimizer.step()
    torch.cuda.synchronize()
    elapsed = torch.tensor(time.perf_counter() - t, device=dev, dtype=torch.float64)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    lossvalue = loss_sum.detach().double()
    dist.all_reduce(lossvalue)
    tokens = torch.tensor(int(mask.sum()), device=dev)
    dist.all_reduce(tokens)
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    early_norm = float(model.model.embed_tokens.weight.grad.float().norm())
    router_frozen = all(layer.mlp.gate.weight.grad is None for layer in model.model.layers)
    row = {
        "step": step,
        "loss": float(lossvalue / nt),
        "gradient_norm_pre_clip": float(gn),
        "early_embedding_gradient_norm_post_clip": early_norm,
        "router_frozen": router_frozen,
        "seconds_max_rank": float(elapsed),
        "global_valid_tokens": int(tokens),
        "global_supervised_tokens": int(nt),
        "peak_allocated": peak_allocated,
        "peak_reserved": peak_reserved,
        "layout": a.layout,
        "seed": a.seed,
        "phase": a.phase,
    }
    trajectory.append(row)
    (dest / f"trajectory_rank{rank}.json").write_text(json.dumps(trajectory, indent=2))
    if rank == 0:
        print("train", json.dumps(row), flush=True)
    del x, mask, labels, h, logits, loss_sum, loss
    if a.phase == "main" and step in [50, 100, 250, 500]:
        checkpoint(step)
        evaluate_probe(step)
    if a.phase == "smoke" and step == a.steps:
        evaluate_probe(step)
if a.phase == "main":
    model.eval()
    totals = torch.zeros(3, device=dev, dtype=torch.float64)
    tval = time.perf_counter()
    with torch.no_grad():
        for batch_index in range((len(probe) + 7) // 8):
            idx = batch_index * 8 + rank
            item = probe[idx] if idx < len(probe) else probe[0]
            value, ntokens, nvalid = forward_loss(item)
            if idx < len(probe):
                totals += torch.tensor(
                    [float(value), ntokens, nvalid], device=dev, dtype=torch.float64
                )
    dist.all_reduce(totals)
    record = {
        "loss": float(totals[0] / totals[1]),
        "answer_tokens": int(totals[1]),
        "valid_tokens": int(totals[2]),
        "documents": len(probe),
        "scope": "complete independent Numina holdout, answer-only next-token CE, no training documents",
        "seconds": time.perf_counter() - tval,
    }
    if rank == 0:
        (dest / "heldout_validation.json").write_text(json.dumps(record, indent=2))
        print("validation", record, flush=True)
verify_routers(model, frozen)
summary = {
    "frozen_router_weights_verified": len(frozen),
    "status": "passed",
    "steps": a.steps,
    "full_seconds": time.perf_counter() - wall,
    "includes_checkpoints_and_probes": True,
    "baseline_scope": config["baseline_scope"],
}
(dest / f"complete_rank{rank}.json").write_text(json.dumps(summary, indent=2))
dist.destroy_process_group()
