from layouts import group_for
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
if stage not in ["single", "two", "native", "expanded"]:
    raise ValueError(stage)
destination = (
    pathlib.Path(os.environ.get("HEXA_OUTPUT_DIR", str(R.parents[1] / "outputs" / "numerical_check")))
    / stage
)
destination.mkdir(parents=True, exist_ok=True)
transport = None
if stage == "two":
    from two_stage import TwoStage

    transport = TwoStage()
native = None
if stage == "native":
    from native_train import NativeTrain

    native = NativeTrain(dist.group.WORLD)
if stage == "expanded":
    from expanded_transport import Expanded

    transport = Expanded()
results = []
for H, I in [(128, 64), (2048, 512)]:
    for layout_name in ["identity", "hexa_u2"]:
        g = group_for(layout_name, 0, allow_synthetic=True)
        layout = torch.tensor(g, dtype=torch.int16, device=dev)
        local = layout[rank].long()
        for case in ["live_router", "skew_empty_peers"]:
            torch.manual_seed(100 + rank)
            N = 17
            x = (torch.randn(N, H, device=dev) * 0.5).to(torch.bfloat16).requires_grad_()
            router = torch.randn(256, H, device=dev, dtype=torch.bfloat16) * 0.02
            scores = torch.nn.functional.linear(x, router).float().softmax(-1)
            ws, ids = scores.topk(8, -1)
            ws = ws / ws.sum(-1, keepdim=True)
            if case == "skew_empty_peers":
                ids = torch.arange(8, device=dev).expand(N, 8).contiguous()
                ws = (torch.rand(N, 8, device=dev).softmax(-1)).requires_grad_()
            ws.retain_grad()
            weights = [
                (torch.randn(*shape, device=dev) * 0.02).to(torch.bfloat16).requires_grad_()
                for shape in [(32, I, H), (32, I, H), (32, H, I)]
            ]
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
                    "scope": "single MoE layer, BF16 vs FP32 autograd; synthetic correctness inputs; frozen live router",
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
