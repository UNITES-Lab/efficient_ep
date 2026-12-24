import numpy as np
import pytest
from reference import routing
from experiments.ep8 import layouts
from experiments.ep8.run import read_routes


def test_activation_and_coactivation():
    v, p = routing.profile([[2, 1], [0, 2], [1, 2]], 4)
    np.testing.assert_allclose(v, np.array([1, 2, 3, 0]) / 6)
    np.testing.assert_allclose(
        p, np.array([[1, 0, 1, 0], [0, 2, 2, 0], [1, 2, 3, 0], [0, 0, 0, 0]]) / 3
    )


@pytest.mark.parametrize("bad", [[[0, 0]], [[0, -1]], [[0, 4]], [[0.0, 1.0]], [], [[]]])
def test_invalid_routes(bad):
    with pytest.raises(ValueError):
        routing.profile(bad, 4)


def test_dispatch_and_restore():
    ids = np.array([[6, 4, 7, 5], [2, 0, 3, 1]])
    groups = np.arange(8).reshape(4, 2)
    scores = np.array([[0.1, 0.3, 0.2, 0.4], [0.7, 0.2, 0.05, 0.05]])
    x = np.arange(6).reshape(2, 3).astype(float)
    weights = np.arange(48).reshape(8, 3, 2)
    expected = np.einsum("ti,tkio,tk->to", x, weights[ids], scores)
    for two in (False, True):
        y, plan = routing.forward(x, ids, scores, weights, groups, [0, 2], [0, 0, 1, 1], two)
        np.testing.assert_allclose(y, expected)
        assert plan.remote_rows == (2 if two else 4)
        assert plan.rank_rows == 4 and plan.rho == 2
        assert plan.assignment_cv == plan.communication_cv == 0


def test_placement():
    pytest.importorskip("ortools")
    ids = np.arange(256).reshape(32, 8)
    groups, status = routing.place_ep8(ids, seconds=3.0)
    assert status in ("FEASIBLE", "OPTIMAL")
    assert groups.shape == (8, 32)
    np.testing.assert_array_equal(np.bincount(routing.owners(groups)), [32] * 8)
    with pytest.raises(ValueError):
        routing.place_ep8(ids, unit_size=3)


def test_layout_roundtrip_and_inverse(tmp_path):
    layout_path = tmp_path / "synthetic_layouts.json"
    generated = layouts.generate_synthetic_layouts(seed=42)
    layouts.save_layouts(generated, layout_path)
    loaded = layouts.load_layouts(layout_path)
    assert set(loaded) == set(layouts.DEFAULT_LAYOUT_NAMES)

    for name in [*layouts.DEFAULT_LAYOUT_NAMES, "identity"]:
        for layer in range(layouts.NUM_LAYERS):
            g = layouts.group_for(name, layer, layout_file=layout_path)
            assert [g[r][s] for r, s in layouts.inverse(g)] == list(range(256))

    # Synthetic fallback without a file works deterministically when enabled.
    g1 = layouts.group_for("hexa_u2", 7, allow_synthetic=True, seed=11)
    g2 = layouts.group_for("hexa_u2", 7, allow_synthetic=True, seed=11)
    assert g1 == g2
    assert [g1[r][s] for r, s in layouts.inverse(g1)] == list(range(256))

    # Validation guards.
    g[0][1] = g[0][0]
    with pytest.raises(ValueError):
        layouts.inverse(g)
    with pytest.raises(ValueError):
        layouts.group_for("identity", 40)
    with pytest.raises(FileNotFoundError):
        layouts.group_for("hexa_u2", 0, layout_file=tmp_path / "missing.json")


def test_route_fixture(tmp_path):
    ids, scores = map(np.stack, zip(*(read_routes(None, i) for i in range(8))))
    path = tmp_path / "routes.npz"
    np.savez(path, ids=ids, scores=scores)
    for i in range(8):
        got = read_routes(path, i)
        np.testing.assert_array_equal(got[0], ids[i])
        np.testing.assert_array_equal(got[1], scores[i])
    ids[5, 0, 0] = ids[5, 0, 1]
    np.savez(path, ids=ids, scores=scores)
    with pytest.raises(ValueError):
        read_routes(path, 0)


def test_pack():
    from experiments.ep8.inputs import pack

    class Tokenizer:
        def encode(self, line, add_special_tokens):
            assert not add_special_tokens
            return [int(line)] * 4095

    rows = pack((str(i) for i in range(8)), Tokenizer(), 1)
    assert rows.shape == (8, 1, 4096)
    assert rows[:, 0, -1].tolist() == [248046] * 8
    assert rows[:, 0, 0].tolist() == list(range(8))
    with pytest.raises(ValueError):
        pack(["2"], Tokenizer(), 4)


def test_traffic_does_not_invert_mean_rho():
    from analysis.traffic import count_rows, summarize
    from experiments.ep8.factorial import REPLAY_LAYERS
    groups = np.arange(256).reshape(8, 32)
    data = []
    for i, layer in enumerate(REPLAY_LAYERS):
        ids = np.tile(np.arange(8) * (1 if i % 2 else 32), (8, 1, 1))
        data.append(dict(layer=layer, layout="fixture", **count_rows(ids, groups)))
    row, = summarize(data)
    assert row["layer_mean_rho"] == 4.5
    assert row["pooled_rho"] == pytest.approx(64 / 36)
    assert row["mean_all_mib"] == 36 / 256
    with pytest.raises(ValueError, match="six matched"):
        summarize(data[:-1])
