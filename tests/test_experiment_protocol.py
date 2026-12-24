"""Only the rounded input rows in c7.json come from Table C7. Other fixtures are synthetic."""

import json
from pathlib import Path

import numpy as np
import pytest

from analysis import collect, reproduce
from experiments.ep8 import factorial, inputs, layouts
from reference import routing


class Tokenizer:
    @staticmethod
    def encode(line, add_special_tokens):
        return [int(line)] * 4095


def test_separate_inputs_and_skip():
    cal, rows = inputs.split_inputs(["1"], map(str, range(2, 18)), Tokenizer(),
                                    count=4096, batch=1, skip=4096)
    assert cal.shape == (4096,)
    assert rows[:, 0, 0].tolist() == list(range(3, 18, 2))
    with pytest.raises(ValueError, match="both calibration and evaluation"):
        inputs.split_inputs(["1"], ["01"], Tokenizer(), count=4096, batch=1, skip=0)


def test_no_implicit_identity(tmp_path):
    for layer in inputs.REPLAY_LAYERS:
        np.savez(tmp_path / f"layer_{layer:03d}.npz", ids=np.arange(8)[None, :])
    with pytest.raises(FileNotFoundError, match="Missing 34 calibration layers"):
        layouts.build_from_routes(tmp_path, tmp_path / "maps.json")
    assert not (tmp_path / "maps.json").exists()


def test_coactivation():
    graph = np.zeros((256, 256))
    graph[4, 32] = graph[32, 4] = 10
    graph[4, 78] = graph[78, 4] = 9
    groups = routing.occult_ep8(graph).tolist()
    layouts.inverse(groups)
    assert groups[0][:3] == [4, 32, 78]
    assert groups == routing.occult_ep8(graph).tolist()


def test_build_both_unit_sizes(tmp_path, monkeypatch):
    # Isolate the builder from the optional CP-SAT dependency.
    calls = []

    def fake_solve(mass, graph, unit, budget, seed):
        calls.append((unit, budget, seed))
        return np.arange(256).reshape(8, 32), "MOCK"

    monkeypatch.setattr(routing, "solve_profile", fake_solve)
    monkeypatch.setattr(routing, "occult_ep8", lambda g: np.arange(256)[::-1].reshape(8, 32))
    for layer in range(40):
        np.savez(tmp_path / f"layer_{layer:03d}.npz", ids=np.arange(8)[None, :])
    output = tmp_path / "result.json"
    layouts.build_from_routes(tmp_path, output, unit_size=[2, 4], seed=13)
    data = layouts.load_layouts(output)
    assert set(data) == {"occult_coactivation", "hexa_u2", "hexa_u4"}
    assert data["occult_coactivation"][39][0][0] == 255
    assert calls == [(2, 1.0, 13), (4, 1.0, 13)] * 40


def test_published_c7_contrasts():
    # Six paired median contrasts and interaction intervals, Table C8, general text.
    expected = {
        "H1-b1": [35.6, 64.6, -92.0, -64.7, -26.9, 28.6, 23.7, 33.1],
        "H2-b1": [-17.9, 134.8, 1.8, 156.5, 136.9, 153.8, 147.2, 160.8],
        "H1-b4": [214.2, 247.1, -337.5, -304.0, -90.5, 33.0, 31.6, 34.8],
        "H2-b4": [134.6, 654.0, 58.6, 572.0, 704.1, 513.4, 492.7, 523.0],
    }
    data = json.loads(Path(__file__).with_name("c7.json").read_text())
    assert data.keys() == expected.keys()
    for case, arms in data.items():
        effects = reproduce.paired(arms)
        stats = reproduce.contrast_stats(effects, 1, None, 0)
        keys = ["A-C", "B-D", "A-B", "C-D", "A-D", "I", "I_ci_lo", "I_ci_hi"]
        # The tabulated inputs have already been rounded to 0.1 ms.
        assert [stats[k] for k in keys] == pytest.approx(expected[case], abs=0.100001)
        assert stats["I_positive"] == 5


def test_exact_bootstrap(monkeypatch):
    def no_rng(*args):
        pytest.fail("Exact mode used random sampling")
    monkeypatch.setattr(reproduce.random, "Random", no_rng)
    assert reproduce.bootstrap_ci([-4, 0, 1, 9, 10]) == (-4, 10)


def make_block(folder, task):
    folder.mkdir()
    for repeat, order in enumerate(factorial.ORDERS):
        rows = []
        for arm in order:
            for layer in (factorial.REPLAY_LAYERS if task == "replay" else [None]):
                ms = 100 + ord(arm) + repeat + (layer or 0)
                check = (dict(max_rel_l2_bf16_fp32=[0.01, 0.01], tokens_per_rank=4096)
                         if task == "replay" else dict(identical_layers=320, identical_final=8, local_batch=1))
                rows.append(dict(task=task, arm=arm, layer=layer, synthetic=False, before=check,
                                 after=check, layout="occult_coactivation" if arm in "AB" else "hexa_u2",
                                 exchange="two" if arm in "BD" else "single", median_ms=ms,
                                 max_rank_ms=[ms] * (20 if task == "replay" else 5)))
        data = dict(task=task, order=order, repeat=repeat, signature="fixture", rows=rows,
                    topology="H1", domain="general")
        (folder / f"repeat_{repeat}.json").write_text(json.dumps(data))


def test_collect_complete_blocks(tmp_path):
    folders = [tmp_path / task for task in ("replay", "prefill")]
    for folder in folders:
        make_block(folder, folder.name)
    out = tmp_path / "csv"
    collect.collect(folders, out)
    policy, = reproduce.read_csv(out / "topology_summary.csv")
    assert policy["conditions"] == policy["correct"] == "12"
    assert float(policy["regret_pct"]) == 0.0
    replay, = reproduce.aggregate_replay(out / "A_factorial.csv")
    assert replay["A"] == pytest.approx(167 + sum(factorial.REPLAY_LAYERS) / 6, abs=0.001)
    assert replay["I_ties"] == 5
    _, (pre,) = reproduce.aggregate_prefill(out / "prefill_runs.csv")
    assert pre["B-D"] == -2 and pre["A-D"] == -3
    assert pre["I_ci_lo"] == pre["I_ci_hi"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        collect.collect(folders * 2, tmp_path / "dup")
    (folders[0] / "repeat_1.json").unlink()
    with pytest.raises(ValueError, match="five repeats"):
        collect.read_block(folders[0])


@pytest.mark.parametrize("fault", ["signature", "order", "exact", "median", "synthetic", "missing"])
def test_reject_corrupted_record(tmp_path, fault):
    folder = tmp_path / "group"
    make_block(folder, "prefill")
    p = folder / "repeat_3.json"
    data = json.loads(p.read_text())
    row = data["rows"][0]
    if fault in ("signature", "order"):
        data[fault] = "changed"
    elif fault == "exact":
        row["after"]["identical_final"] = 7
    elif fault == "median":
        row["median_ms"] = 0
    elif fault == "synthetic":
        row["synthetic"] = True
    else:
        data["rows"].pop()
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        collect.read_block(folder)


def test_router_control_and_timing():
    torch = pytest.importorskip("torch")
    from experiments.hexa_protocol import freeze_routers, verify_routers, forward_seconds
    model = torch.nn.Module()
    model.layer = torch.nn.Module()
    model.layer.mlp = torch.nn.Module()
    mlp = model.layer.mlp
    mlp.gate = torch.nn.Linear(4, 2, bias=False)
    mlp.shared_expert_gate = torch.nn.Linear(4, 1, bias=False)
    frozen = freeze_routers(model)
    x = torch.ones((1, 4), requires_grad=True)
    mlp.gate(x).sum().backward()
    assert x.grad is not None and mlp.gate.weight.grad is None
    assert mlp.shared_expert_gate.weight.requires_grad
    verify_routers(model, frozen)
    with torch.no_grad():
        mlp.gate.weight.add_(1)
    with pytest.raises(RuntimeError):
        verify_routers(model, frozen)

    events = []
    class FakeModel:
        def __call__(self, **kw):
            events.append("head")
        def model(self, **kw):
            events.append("backbone")
    for scope in ("backbone", "full"):
        assert forward_seconds(FakeModel(), scope, x, x) >= 0
    assert events == ["backbone", "head"]


def test_traffic_against_reference():
    from analysis.traffic import count_rows
    from experiments.ep8.run import read_routes

    ids = np.stack([read_routes(None, i)[0] for i in range(8)])
    groups = layouts.synthetic_group("sample", 0)
    measured = count_rows(ids, groups)
    inputs = ids.reshape(-1, 8), groups, np.arange(8).repeat(ids.shape[1]), np.arange(8) // 2
    direct, staged = [routing.dispatch(*inputs, two_stage=mode) for mode in (False, True)]
    assert measured["remote_domain_rows"] == staged.remote_rows
    assert measured["direct_cross_mib"] == direct.remote_rows / 256
    assert measured["all_rank_rows"] == direct.rank_rows
    assert measured["rho"] == direct.rho
    assert measured["assignment_cv"] == direct.assignment_cv
    assert measured["row_cv"] == direct.communication_cv


def test_launcher_orders_and_input_signature(tmp_path, monkeypatch):
    import sys

    for name in ("config.json", "model.safetensors.index.json", "layout.json", "tokens.npy"):
        (tmp_path / name).write_bytes(b"fixture")
    monkeypatch.setenv("HEXA_MODEL_PATH", str(tmp_path))
    layout = tmp_path / "layout.json"
    tokens = tmp_path / "tokens.npy"
    monkeypatch.setattr(sys, "argv", ["factorial", "prefill", "--input", str(tokens),
                                      "--layout-file", str(layout), "--output-dir", str(tmp_path / "raw"),
                                      "--topology", "H2"])
    calls = []
    monkeypatch.setattr(factorial.subprocess, "run", lambda cmd, check: calls.append(cmd))
    factorial.main()
    assert [v[v.index("--paired-repeat") + 1] for v in calls] == list("01234")
    assert all(sorted(o) == list("ABCD") for o in factorial.ORDERS)
    assert sum(o.index("A") < o.index("D") for o in factorial.ORDERS) == 3
    sig = factorial.fingerprint([(None, tokens)], layout)
    tokens.write_bytes(b"changed")
    assert sig != factorial.fingerprint([(None, tokens)], layout)
    layout.with_suffix(".manifest.json").write_text('{"synthetic": true}')
    with pytest.raises(ValueError, match="calibration"):
        factorial.fingerprint([(None, tokens)], layout)


def test_capture_separates_calibration_and_replay(monkeypatch, tmp_path):
    """Exercise the hooks and file formats using a tiny CPU model."""
    import sys
    from types import SimpleNamespace
    from experiments.ep8 import run
    torch = pytest.importorskip("torch")

    class Gate(torch.nn.Module):
        def forward(self, x):
            shape = (x.numel(), 8)
            return None, torch.full(shape, 0.125), torch.arange(8).expand(shape)

    class Backbone:
        def __init__(self):
            self.layers = [SimpleNamespace(mlp=SimpleNamespace(gate=Gate())) for _ in range(40)]

        def __call__(self, input_ids, **kw):
            for layer in self.layers:
                layer.mlp.gate(input_ids)

    model = SimpleNamespace(model=Backbone())
    cpu = torch.device("cpu")
    monkeypatch.setattr(torch, "device", lambda *a: cpu)
    monkeypatch.setitem(sys.modules, "reference", SimpleNamespace(load_hf=lambda device: (model, None)))
    monkeypatch.setitem(sys.modules, "run", run)
    inputs.capture(np.zeros(4103, dtype=int), tmp_path / "cal", calibration=True)
    inputs.capture(np.zeros((8, 1, 4096), dtype=int), tmp_path / "eval")
    for path, count in [(tmp_path / "cal", 40), (tmp_path / "eval", 6)]:
        assert len(list(path.glob("*.npz"))) == count
    with np.load(tmp_path / "cal/layer_039.npz") as data:
        assert data["ids"].shape == (4103, 8)
    assert run.read_routes(tmp_path / "eval/layer_039.npz", 7)[0].shape == (4096, 8)

@pytest.mark.parametrize("task, expected", [("prefill", 4), ("replay", 24)])
def test_paired_iteration_order(tmp_path, monkeypatch, task, expected):
    import sys
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    from experiments.ep8 import run
    monkeypatch.setitem(sys.modules, "factorial", factorial)
    monkeypatch.setitem(sys.modules, "layouts", layouts)
    monkeypatch.setattr(factorial, "fingerprint", lambda *args: "fixture")
    monkeypatch.setattr(torch.distributed, "all_gather_object",
                        lambda out, sig: out.__setitem__(slice(None), [sig] * 8))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(run.gc, "collect", lambda: None)
    monkeypatch.setattr(run, "measure", lambda job, *_: (job.arm, job.layer))
    layout = layouts.save_layouts(layouts.generate_synthetic_layouts(), tmp_path / "layout.json")
    args = SimpleNamespace(task=task, topology="H2", domain="math", paired_repeat=1,
                           layout_file=layout, input=tmp_path)
    payload = run.paired_repeat(args, 0, None, None)
    assert len(payload["rows"]) == expected
    assert payload["rows"] == [(a, i) for a in "DCBA"
                               for i in (inputs.REPLAY_LAYERS if task == "replay" else [None])]
