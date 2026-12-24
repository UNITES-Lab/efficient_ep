"""Synthetic CPU checks for fresh runs. No checkpoint or GPU extension needed."""

from datetime import timedelta
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist

from experiments.ep_gradients import supervision_weight, split_dp_and_ep_params, sync_and_clip
from experiments.h200.fixed_routes import FixedRoutes
from experiments.h200 import aggregate_paper
from experiments import physical_protocol as protocol
from experiments.hexa_protocol import freeze_routers, verify_routers


def test_fixed_replay_all_layers_and_chunks():
    trace = FixedRoutes(2, 2)
    ids = torch.tensor([[2, 3], [3, 1]])
    weights = torch.tensor([[0.6, 0.4], [0.8, 0.2]])
    for variant in ("deepseek", "hexa", "hexa-gather"):
        for i in range(2):
            trace.begin(i, torch.tensor([[0, i]]))
            for layer in range(2):
                given = (ids + layer, weights.roll(i, dims=0))
                if variant != "deepseek":
                    given = (ids.flip(1), weights.flip(1))
                got, scores = trace.select(layer, *given)
                assert torch.equal(got, ids + layer)
                assert torch.equal(scores, weights.roll(i, dims=0))
                if variant == "hexa":
                    got.zero_()
                    scores.zero_()
        trace.finish(variant)
    info = trace.summary()
    assert (info["chunks"], info["layers"], info["variants"]) == (2, 2, 3)
    assert len(info["routes_sha256"]) == 64
    with pytest.raises(ValueError, match="Token IDs"):
        trace.begin(0, torch.tensor([[9, 0]]))


def test_reject_incomplete_or_malformed_trace():
    trace = FixedRoutes(2, 2)
    ids = torch.tensor([[0, 1]])
    trace.begin(0, torch.tensor([5]))
    with pytest.raises(ValueError, match="layer order"):
        trace.select(1, ids, ids.float())
    with pytest.raises(ValueError, match="FP32"):
        trace.select(0, ids, ids.bfloat16())
    trace.select(0, ids, ids.float())
    with pytest.raises(ValueError, match="Incomplete"):
        trace.finish("reference")


def test_aggregation_separates_routes():
    record = dict(model="Qwen3", task="ppl", ep=8, data="data.jsonl", seq_len=16,
                  rows=[dict(variant=v, loss=1., ppl=2.72) for v in ("deepseek", "hexa-gather")])
    cells = aggregate_paper.collapse([record, dict(record, routing="live"),
                                      dict(record, routing="fixed")])
    assert len(cells) == 3
    assert "| fixed |" in aggregate_paper.ppl_table(cells, "Qwen3")


def _worker(rank, url):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=url,
                            timeout=timedelta(seconds=30))
    try:
        from experiments.h200.dispatch_autograd import return_scores
        # One local and one remote top-k selection per source, with padding.
        metadata = [[0, 0, 1, -1], [3, 0, -1, 0]] if rank == 0 else [[3, 0, 1, -1], [0, 0, -1, 0]]
        h = SimpleNamespace(recv_src_metadata=torch.tensor(metadata), num_recv_tokens=2)
        got = return_scores(h, torch.tensor([2., 1.]) + 2 * rank, 3, 1, 2)
        assert got.tolist() == ([[1., 4.]] if rank == 0 else [[3., 2.]])
        assert not supervision_weight(rank, "cpu")
        assert supervision_weight(rank + 1, "cpu") == pytest.approx((rank + 1) * 2 / 3)
        dp, ep, rare = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
        dp.grad = torch.tensor([2. + 2. * rank])
        # Expert 0 sees a sum of 8 from both sources. Expert 1 sees 24.
        ep.grad = torch.tensor([8. + 16. * rank])
        shared = [("attention", dp), ("unused_on_rank_1", rare)]
        shards = [("local_expert", ep)]
        norm = sync_and_clip(shared, shards, 6.5)
        assert norm.item() == pytest.approx(13.)
        assert dp.grad.item() == pytest.approx(1.5)
        assert ep.grad.item() == pytest.approx(2. + 4. * rank)
        assert rare.grad is None
        torch.optim.SGD([dp, ep], lr=0.25).step()
        assert dp.item() == pytest.approx(-0.375)
        assert ep.item() == pytest.approx(-0.5 - rank)
        from experiments.ep_gradients import verify_replicas
        assert len(verify_replicas(shared)) == 64
        with pytest.raises(RuntimeError, match="differ"):
            verify_replicas(shards)
        if rank == 0:
            rare.grad = torch.tensor([8.])
        sync_and_clip(shared, shards, 0)
        assert rare.grad.item() == 4.
        if rank == 1:
            ep.grad.fill_(float("inf"))
        with pytest.raises(FloatingPointError):
            sync_and_clip(shared, shards, 1.)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_two_rank_ep_optimizer_step(tmp_path, monkeypatch):
    import sys
    if sys.platform == "darwin":
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0")
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)


def test_shared_expert_and_frozen_gate():
    model = torch.nn.Module()
    model.layer = torch.nn.Module()
    m = model.layer.mlp = torch.nn.Module()
    m.gate = torch.nn.Linear(2, 1)
    m.shared_expert = torch.nn.Linear(2, 1)
    m.experts = torch.nn.Module()
    m.experts.up_proj = torch.nn.Parameter(torch.ones(2))
    frozen = freeze_routers(model)
    shared, shards = split_dp_and_ep_params(model)
    assert len(shared) == 2 and [n for n, _ in shards] == ["layer.mlp.experts.up_proj"]
    x = torch.ones(2, requires_grad=True)
    m.gate(x).sum().backward()
    torch.testing.assert_close(x.grad, m.gate.weight.detach()[0])
    verify_routers(model, frozen)


def test_profiles_and_rank_reductions():
    ids = torch.tensor([[2, 0], [2, 3]])
    groups = torch.tensor([[0, 2], [1, 3]])
    assert protocol.dispatch_counts(ids, groups).tolist() == [[2, 1], [3, 1]]
    rows = [dict(elapsed_s=[1, 3], torch_peak_mib=4, sampled_device_peak_mib=None),
            dict(elapsed_s=[2, 1], torch_peak_mib=6, sampled_device_peak_mib=7)]
    stats = protocol.summarize(rows)
    assert stats == {"max_rank_elapsed_s": [2, 3], "mean_max_rank_s": 2.5,
                     "mean_rank_torch_peak_mib": 5, "max_rank_torch_peak_mib": 6}
    rows[0]["elapsed_s"].pop()
    with pytest.raises(ValueError, match="equal"):
        protocol.summarize(rows)


def test_layout_requires_permutation_and_loaded_match(tmp_path):
    args = SimpleNamespace(model_dir="fixture", batch_size=1, max_length=4,
                           unit_size=2, expert_layout_dir=tmp_path)
    cfg = SimpleNamespace(num_experts=4, num_hidden_layers=1)
    loader = SimpleNamespace(from_pretrained=lambda *a, **kw: cfg)
    root = tmp_path / "group_size_4" / "unit_size_2"
    root.mkdir(parents=True)
    path = root / "layer_000.json"
    path.write_text(json.dumps({"group": [[0, 1, 1, 3]]}))
    with pytest.raises(ValueError, match="permutation"):
        protocol.model_config(args, loader, 1)
    path.write_text(json.dumps({"group": [[1, 2, 3, 0]]}))
    config = protocol.model_config(args, loader, 1)
    model = torch.nn.Module()
    model.expert_layout = torch.tensor([[0, 1, 2, 3]])
    with pytest.raises(ValueError, match="differs"):
        protocol.check_layout(model, config, 1)
    model.expert_layout = torch.tensor([[1, 2, 3, 0]])
    assert protocol.check_layout(model, config, 1)["layout"] == "custom"


def test_actual_targets_and_eos_padding():
    b = protocol.sft_batch([[10, 20, 30, 1], [7, 8], [2]], [2, 0, 1], 5, 1, torch.device("cpu"))
    assert b["labels"].tolist() == [[-100, -100, 30, 1, -100],
                                    [7, 8, -100, -100, -100], [-100] * 5]
    # The unprompted first token has no predecessor.
    assert b["n_supervised_cpu"] == 3
    live = b["labels"] != -100
    assert torch.equal(b["input_ids"][live], b["labels"][live])
    assert b["attention_mask"].sum().item() == 7


def test_score_derivative_reaches_inputs_with_frozen_gate():
    from experiments.h200.dispatch_autograd import Dispatch

    class Buffer:
        def dispatch(self, x, topk_weights, **kw):
            # Aligned expert slots in order [token1.k0, gap, token0.k1, token0.k0, token1.k1]
            h = SimpleNamespace(num_recv_tokens=2,
                                recv_src_metadata=torch.tensor([[1, 0, 0, 4], [0, 0, 3, 2]]))
            return x, None, topk_weights.flatten()[[2, 0, 1, 0, 3]], h, None

        def combine(self, grad, handle):
            return grad, None, None

    x = torch.tensor([[0.2, -0.8], [0.3, 0.9]], requires_grad=True)
    scores = torch.softmax(x, 1)
    recv, w = Dispatch.apply(x, scores, Buffer(), [], dict(num_max_tokens_per_rank=3), False)
    loss = recv.sum() + (w * torch.tensor([3., 0., 2., 1., 4.])).sum()
    target = x.sum() + (scores * torch.tensor([[1., 2.], [3., 4.]])).sum()
    dx = torch.autograd.grad(target, x, retain_graph=True)[0]
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], dx)


def test_ordered_prefill_hashes_and_removes_hooks():
    from experiments.ep8.run import capture_prefill

    class Gate(torch.nn.Module):
        def forward(self, x):
            return x, self.scores, torch.tensor([[0, 1]])

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.gate = Gate()

        def forward(self, x):
            self.mlp.gate(x)
            return x

    layer = Layer()
    model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    def capture():
        return capture_prefill(model, torch.tensor([7]), lambda m: layer(torch.ones(2).bfloat16()))

    layer.mlp.gate.scores = torch.tensor([[0.8, 0.2]])
    a = capture()
    layer.mlp.gate.scores = torch.tensor([[0.7, 0.3]])
    b = capture()
    assert [k for k in a if a[k] != b[k]] == [(0, "weights")]
    assert not layer._forward_hooks and not layer.mlp.gate._forward_hooks


def test_profile_to_layout_paths(monkeypatch, tmp_path):
    from experiments.physical.fineweb_profiler import group_solver
    monkeypatch.setenv("HEXA_PROFILE_ROOT", str(tmp_path))
    monkeypatch.setenv("HEXA_UNIT_SIZE", "2")
    monkeypatch.setenv("HEXA_EP_SIZE", "2")
    name = "layer_000.json"
    vec = tmp_path / "vec_graph" / name
    units = tmp_path / "units" / "unit_size_2" / name
    vec.parent.mkdir()
    units.parent.mkdir(parents=True)
    vec.write_text('{"vec":[1,2,3,4]}')
    units.write_text('{"unit":[[2,3],[0,1]]}')
    def solve(v, u, capacity):
        assert capacity == 2
        return dict(group=u.tolist(), termination="fixture", objective=0.)

    monkeypatch.setattr(group_solver, "solve_layer", solve)
    group_solver.build_groups(4, 1, 1)
    saved = tmp_path / "layouts" / "group_size_2" / "unit_size_2" / name
    assert json.loads(saved.read_text())["group"] == [[2, 3], [0, 1]]
    assert json.loads(vec.read_text()) == {"vec": [1, 2, 3, 4]}
    with pytest.raises(FileExistsError):
        group_solver.build_groups(4, 1, 1)


@pytest.mark.parametrize("family,package,suffix,cls", [
    ("qwen3", "qwen3_moe_dist", "qwen3_moe", "Qwen3Moe"),
    ("qwen3.5", "qwen35_moe_dist", "qwen3_5_moe", "Qwen3_5Moe"),
    ("olmoe", "olmoe_dist", "olmoe", "Olmoe"),
])
@pytest.mark.parametrize("train", [False, True])
def test_physical_entry_points(monkeypatch, tmp_path, family, package, suffix, cls, train):
    """Run each real CLI loop with a toy causal model and tokenizer on CPU."""
    import runpy
    import sys
    from pathlib import Path

    class Tokenizer:
        pad_token_id = eos_token_id = 0
        bos_token_id = 1

        def __call__(self, text, **kw):
            if isinstance(text, str):
                return {"input_ids": [1, 2, 3]}
            ids = torch.tensor([[1, 2, 3]] * len(text))
            return dict(input_ids=ids, attention_mask=torch.ones_like(ids))

    class Gate(torch.nn.Linear):
        def forward(self, x):
            y = super().forward(x)
            weights, ids = torch.topk(y.softmax(-1), 2)
            return y, weights, ids

    class Toy(torch.nn.Module):
        router_aux_loss_coef = 0.

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=1, num_experts=2)
            self.layer = torch.nn.Module()
            self.layer.mlp = torch.nn.Module()
            self.mlp.gate = Gate(1, 2)
            self.mlp.experts = torch.nn.Module()
            self.mlp.experts.up_proj = torch.nn.Parameter(torch.ones(1))
            self.mlp.expert_layout = torch.tensor([[0, 1]])
            self.upstream = torch.nn.Parameter(torch.ones(1))

        @property
        def mlp(self):
            return self.layer.mlp

        @property
        def model(self):
            return self

        def forward(self, input_ids, labels=None, **kwargs):
            _, weights, _ = self.mlp.gate(input_ids.reshape(-1, 1).float() * self.upstream)
            if labels is not None:
                assert labels.tolist() == [[1, 2, 3, -100]]
            loss = (weights[:, 0] * self.mlp.experts.up_proj).sum()
            return SimpleNamespace(loss=loss, aux_loss=None)

    model = Toy()
    def loader(value):
        return SimpleNamespace(from_pretrained=lambda *args, **kwargs: value)

    cfg = cls + ("TextConfig" if family == "qwen3.5" and train else "Config")
    mdl = cls + ("ForConditionalGeneration" if family == "qwen3.5" and not train else "ForCausalLM")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=loader(Tokenizer())))
    monkeypatch.setitem(sys.modules, package, SimpleNamespace())
    monkeypatch.setitem(sys.modules, package + ".configuration_" + suffix,
                        SimpleNamespace(**{cfg: loader(model.config)}))
    monkeypatch.setitem(sys.modules, package + ".modeling_" + suffix,
                        SimpleNamespace(**{mdl: loader(model)}))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    root = Path(__file__).resolve().parents[1] / "experiments/physical"
    if train:
        path = root / "training_runner_hexa" / (family + "_dist_trainer") / "math_trainer.py"
        options = ["--freeze-router", "--verify-replicas", "--warmup-steps", "1", "--max-steps", "2"]
    else:
        folder = "qwen3_moe" if family == "qwen3" else family
        path = root / "prefill_runner_hexa" / (folder + "_dist_profiler") / "dist_profiler.py"
        options = ["--timing-scope", "backbone", "--dispatch-profile", "--sample-offset", "0",
                   "--warmup-rounds", "1", "--timed-rounds", "1"]
    data = tmp_path / "input.jsonl"
    data.write_text('{"input":"abc"}\n' * 2)
    report = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [str(path), "--data-path", str(data), "--report", str(report),
                                      "--max-length", "4", "--batch-size", "1", *options])
    runpy.run_path(str(path), run_name="__main__")
    result = json.loads(report.read_text())
    assert len(result["summary"]["max_rank_elapsed_s"]) == 1
    if train:
        assert result["freeze_router"] and result["steps"] == 2
        assert model.mlp.experts.up_proj.item() != 1.
    else:
        dispatch = json.loads(report.with_suffix(".dispatch.json").read_text())
        assert dispatch["sfd_rows"]["batch_layer_rank"] == [[3], [3]]
        assert dispatch["expert_assignments"]["batch_layer_rank"] == [[6], [6]]


def test_physical_comparison_recomputes_and_rejects_mismatches():
    from analysis.physical_compare import compare
    base = dict(task="prefill", model="m", ep=2, layers=2, batch_per_rank=1, max_length=4,
                dataset_sha256="example", gpu="test", dtype="bfloat16", attention="mock",
                timing_scope="backbone", sample_offset=0, forwards_per_round=3, warmup_rounds=1,
                timed_rounds=2, add_special_tokens=False, backend="reference",
                ranks=[dict(elapsed_s=[2., 1.], torch_peak_mib=10),
                       dict(elapsed_s=[1., 4.], torch_peak_mib=20)])
    new = dict(base, backend="test", ranks=[dict(elapsed_s=[1., 2.], torch_peak_mib=8),
                                            dict(elapsed_s=[1., 2.], torch_peak_mib=16)])
    out = compare(base, new, "torch_peak_mib")
    assert out["speedup"] == 2.
    assert out["reduction_pct"] == pytest.approx(20.)
    with pytest.raises(ValueError, match="timing_scope"):
        compare(base, dict(new, timing_scope="legacy"), "torch_peak_mib")
