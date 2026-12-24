"""Optional CPU checks on the tensor index operations used by the GPU return path."""

import pytest
from pathlib import Path

torch = pytest.importorskip("torch")


def test_packed_rows(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/ep8"))
    import compact_cuda

    m = torch.tensor([[0, 0, 1, 3, 1], [1, 0, 2, 0, 2], [2, -1, -1, -1, -1]])
    assert compact_cuda.single_map(m, 3, True).tolist() == [0, 1, 2, 0, -1, -1]
    m[0, 3] = 1
    with pytest.raises(AssertionError):
        compact_cuda.single_map(m, 3, True)


def test_restore_permutation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/ep8"))
    import compact_cuda as c

    monkeypatch.setattr(c.dist, "get_world_size", lambda _: 4)
    monkeypatch.setattr(c, "exchange_counts", lambda sc, grp: sc)
    monkeypatch.setattr(c, "transfer", lambda pos, val, sc, rc, grp: (pos, val))
    histc = torch.histc
    monkeypatch.setattr(c.torch, "histc", lambda x, **kw: histc(x.float(), **kw))
    # Each peer owns two of the eight slots, with a repeated hidden row for every peer.
    pos = torch.tensor(
        [
            7 * 8 + 7,
            6 * 8 + 6,
            5 * 8 + 5,
            4 * 8 + 4,
            3 * 8 + 3,
            2 * 8 + 2,
            1 * 8 + 1,
            0,
            7 * 8 + 6,
            6 * 8 + 7,
            5 * 8 + 4,
            4 * 8 + 5,
            3 * 8 + 2,
            2 * 8 + 3,
            1 * 8,
            1,
        ]
    )
    val = (10 * ((pos // 8) % 2) + pos % 8).reshape(-1, 1).to(torch.bfloat16)
    counts = torch.tensor([2] * 4)
    original = torch.tensor([0, 1] * 4)
    got = c.restore(pos, val, counts, counts, original, 2, None, True)
    assert got.tolist() == [[28], [108]]
    pos[0] = pos[1]
    with pytest.raises(AssertionError):
        c.restore(pos, val, counts, counts, original, 2, None, True)
