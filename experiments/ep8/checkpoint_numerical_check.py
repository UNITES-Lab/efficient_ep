from layouts import group_for
from safetensors import safe_open
import torch, torch.distributed as dist, os, json, pathlib, traceback
from hexa_moe import dispatch_train_op, compute_train_op, combine_train_op

R = pathlib.Path(__file__).resolve().parent
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
dev = torch.device("cuda", rank)


def gather(x):
    x = x.contiguous()
    out = [torch.empty_like(x) for _ in range(8)]
    dist.all_gather(out, x)
    return torch.cat(out)


def metric(x, y):
    x = x.float()
    y = y.float()
    d = x - y
    return {
        "rel_l2": float(d.norm() / (y.norm() + 1e-12)),
        "max_abs": float(d.abs().max()),
        "rms": float(d.square().mean().sqrt()),
        "cosine": float(torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0)),
        "reference_norm": float(y.norm()),
    }


stage = os.environ.get("HEXA_TEST_STAGE", "single")
if stage not in ["single", "two", "native", "native_packed", "tutel", "mcore", "expanded"]:
    raise ValueError(stage)
destination = (
    pathlib.Path(
        os.environ.get("HEXA_OUTPUT_DIR", str(R.parents[1] / "outputs" / "checkpoint_numerical_check"))
    )
    / stage
)
destination.mkdir(parents=True, exist_ok=True)
transport = None
if stage == "two":
    from two_stage import TwoStage

    transport = TwoStage()
native = None
if stage in ["native", "native_packed"]:
    from native_train import NativeTrain

    native = NativeTrain(dist.group.WORLD)
if stage == "tutel":
    from tutel_adapter import TutelMoE

    native = TutelMoE(dist.group.WORLD)
if stage == "mcore":
    from mcore_adapter import MCoreMoE

    native = MCoreMoE(dist.group.WORLD)
if stage == "expanded":
    from expanded_transport import Expanded

    transport = Expanded()
modelpath = pathlib.Path(
    os.environ.get("HEXA_MODEL_PATH", str(R.parent / "models/Qwen3.5-35B-A3B"))
)
index = json.loads((modelpath / "model.safetensors.index.json").read_text())["weight_map"]
results = []
for H, I, li in [(2048, 512, 0), (2048, 512, 20), (2048, 512, 39)]:
    for layout_name in ["identity", "hexa_u2"]:
        g = group_for(layout_name, li)
        layout = torch.tensor(g, dtype=torch.int16, device=dev)
        local = layout[rank].long()
        for case in ["live_router", "skew_empty_peers"]:
            torch.manual_seed(100 + rank)
            N = 17
            upstream_input = (torch.randn(N, H, device=dev) * 0.5).bfloat16()
            upstream_weight = (torch.randn(H, H, device=dev) * 0.02).bfloat16().requires_grad_()
            x = upstream_input @ upstream_weight.T
            x.retain_grad()
            router_key = f"model.language_model.layers.{li}.mlp.gate.weight"
            with safe_open(str(modelpath / index[router_key]), framework="pt", device="cpu") as f:
                router = f.get_tensor(router_key).to(dev)
            scores = torch.nn.functional.linear(x, router).float().softmax(-1)
            ws, ids = scores.topk(8, -1)
            ws = ws / ws.sum(-1, keepdim=True)
            if case == "skew_empty_peers":
                ids = torch.arange(8, device=dev).expand(N, 8).contiguous()
                ws = (torch.rand(N, 8, device=dev).softmax(-1)).requires_grad_()
            ws.retain_grad()
            weights = []
            for suffix in ["gate_up_proj", "down_proj"]:
                key = f"model.language_model.layers.{li}.mlp.experts." + suffix
                with safe_open(str(modelpath / index[key]), framework="pt", device="cpu") as f:
                    t = torch.cat(
                        [f.get_slice(key)[int(e) : int(e) + 1] for e in local.tolist()]
                    ).to(dev)
                if suffix == "gate_up_proj":
                    weights.extend(
                        [v.contiguous().detach().requires_grad_() for v in t.chunk(2, dim=1)]
                    )
                else:
                    weights.append(t.contiguous().detach().requires_grad_())
            packed = None
            if stage == "native_packed":
                packed = torch.cat(weights[:2], 1).detach().requires_grad_()
                weights = [packed[:, :I], packed[:, I:], weights[2]]
            upstream = torch.randn_like(x) * 0.1
            xa = gather(x.detach()).float().requires_grad_()
            ia = gather(ids)
            wa = gather(ws.detach()).float().requires_grad_()
            ua = gather(upstream).float()
            wr = [w.detach().float().requires_grad_() for w in weights]
            yr = xa * 0 + wa.sum() * 0
            for slot, e in enumerate(local.tolist()):
                t, k = torch.where(ia == e)
                if len(t):
                    a = xa[t]
                    z = torch.nn.functional.silu(a @ wr[0][slot].T) * (a @ wr[1][slot].T)
                    z = z @ wr[2][slot].T
                    yr = yr.index_add(0, t, z * wa[t, k, None])
            (yr * ua).sum().backward()
            expected = yr.detach().clone()
            dist.all_reduce(expected)
            dx = xa.grad.clone()
            dw = wa.grad.clone()
            dist.all_reduce(dx)
            dist.all_reduce(dw)
            expected_dx = dx[rank * N : (rank + 1) * N]
            if case == "live_router":
                xr = x.detach().clone().requires_grad_()
                pr = torch.nn.functional.linear(xr, router).float().softmax(-1)
                vw = pr.gather(1, ids)
                vw = vw / vw.sum(-1, keepdim=True)
                (vw * dw[rank * N : (rank + 1) * N]).sum().backward()
                expected_dx += xr.grad.float()
            # Independent BF16 reference with conventional materialized expert matmuls.
            xb = xa.detach().to(torch.bfloat16).requires_grad_()
            wb = wa.detach().requires_grad_()
            bp = [w.detach().clone().requires_grad_() for w in weights]
            yb = xb * 0
            for slot, e in enumerate(local.tolist()):
                t, k = torch.where(ia == e)
                if len(t):
                    a = xb[t]
                    z = torch.nn.functional.silu(a @ bp[0][slot].T) * (a @ bp[1][slot].T)
                    z = z @ bp[2][slot].T
                    yb = yb.index_add(0, t, (z.float() * wb[t, k, None]).to(torch.bfloat16))
            (yb.float() * ua).sum().backward()
            yb_ref = yb.detach().clone()
            dist.all_reduce(yb_ref)
            xb_grad = xb.grad.float()
            dist.all_reduce(xb_grad)
            wb_grad = wb.grad if wb.grad is not None else torch.zeros_like(wb)
            dist.all_reduce(wb_grad)
            if case == "live_router":
                xr = x.detach().clone().requires_grad_()
                pr = torch.nn.functional.linear(xr, router).float().softmax(-1)
                vw = pr.gather(1, ids)
                vw = vw / vw.sum(-1, keepdim=True)
                (vw * wb_grad[rank * N : (rank + 1) * N]).sum().backward()
                xb_grad[rank * N : (rank + 1) * N] += xr.grad.float()
            try:
                if native is not None:
                    y = native.forward(x, ids, ws, *weights, layout)
                elif transport is None:
                    dispatch = dispatch_train_op(x, ids, ws, 256, layout, dist.group.WORLD)
                    h, idx, w, experts, ns, nd, mapping, nt = dispatch
                else:
                    h, idx, w, experts, context = transport.dispatch(x, ids, ws, layout)
                if native is None:
                    z = compute_train_op(h, idx, w, *weights, experts, dist.group.WORLD)
                    y = (
                        combine_train_op(z, ns, nd, mapping, nt, dist.group.WORLD)
                        if transport is None
                        else transport.combine(z, context)
                    )
                (y * upstream).sum().backward()
                torch.cuda.synchronize()
                if packed is not None:
                    weights[0].grad = packed.grad[:, :I].clone()
                    weights[1].grad = packed.grad[:, I:].clone()
                metrics = {
                    "output": metric(y, expected[rank * N : (rank + 1) * N]),
                    "input_grad": metric(x.grad, expected_dx),
                    "score_grad": metric(
                        ws.grad if ws.grad is not None else torch.zeros_like(ws),
                        dw[rank * N : (rank + 1) * N],
                    ),
                }
                for name, w, ref in zip(["gate_grad", "up_grad", "down_grad"], weights, wr):
                    metrics[name] = metric(
                        w.grad if w.grad is not None else torch.zeros_like(w),
                        ref.grad if ref.grad is not None else torch.zeros_like(ref),
                    )
                metrics["upstream_parameter_grad"] = metric(
                    upstream_weight.grad, expected_dx.T @ upstream_input.float()
                )
                bf16_metrics = {
                    "output": metric(y, yb_ref[rank * N : (rank + 1) * N]),
                    "input_grad": metric(x.grad, xb_grad[rank * N : (rank + 1) * N]),
                    "score_grad": metric(
                        ws.grad if ws.grad is not None else torch.zeros_like(ws),
                        wb_grad[rank * N : (rank + 1) * N],
                    ),
                }
                for name, ww, ref in zip(["gate_grad", "up_grad", "down_grad"], weights, bp):
                    bf16_metrics[name] = metric(
                        ww.grad if ww.grad is not None else torch.zeros_like(ww),
                        ref.grad if ref.grad is not None else torch.zeros_like(ref),
                    )
                bf16_metrics["upstream_parameter_grad"] = metric(
                    upstream_weight.grad,
                    xb_grad[rank * N : (rank + 1) * N].T @ upstream_input.float(),
                )
                optimizer_metrics = {}
                for name, ww, ref in zip(["gate", "up", "down"], weights, wr):
                    ga = (
                        ww.grad.float()
                        if ww.grad is not None
                        else torch.zeros_like(ww, dtype=torch.float32)
                    )
                    gr = ref.grad if ref.grad is not None else torch.zeros_like(ref)
                    optimizer_metrics[name + "_sgd_update_delta"] = metric(-1e-3 * ga, -1e-3 * gr)
                    optimizer_metrics[name + "_updated_parameter"] = metric(
                        ww.detach().float() - 1e-3 * ga, ref.detach() - 1e-3 * gr
                    )
                passed = all(m.get("rel_l2", 1) < 0.02 for m in metrics.values())
                row = {
                    "stage": stage,
                    "checkpoint_layer": li,
                    "rank": rank,
                    "hidden": H,
                    "intermediate": I,
                    "tokens_per_rank": N,
                    "layout": layout_name,
                    "case": case,
                    "status": "passed" if passed else "failed",
                    "metrics": metrics,
                    "bf16_reference_metrics": bf16_metrics,
                    "sgd_lr": 1e-3,
                    "optimizer_metrics": optimizer_metrics,
                    "scope": "single MoE layer, BF16 vs FP32 autograd; real pinned checkpoint expert/router weights; synthetic upstream inputs/linear transform; frozen live router; original semantic expert IDs",
                }
            except Exception:
                row = {
                    "rank": rank,
                    "hidden": H,
                    "layout": layout_name,
                    "case": case,
                    "status": "failed",
                    "exception": traceback.format_exc(),
                }
                print(row, flush=True)
                raise
            results.append(row)
            (destination / f"numerical_rank{rank}.json").write_text(json.dumps(results, indent=2))
            print(json.dumps(row), flush=True)
dist.destroy_process_group()
assert all(row["status"] == "passed" for row in results)
