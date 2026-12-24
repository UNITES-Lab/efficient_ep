"""Ordered BF16 contribution return for live prefill.
Retain one BF16 hidden dispatch per target rank or target domain. Send one weighted BF16
contribution plus a 32-bit position in the reverse pass per selected expert. Preserve all
eight lanes until reduction at the source. No claim of BF16 rank-combine traffic savings.
"""

import types
import torch
import torch.nn.functional as F
import torch.distributed as dist
import matched_cuda as mc

BF = torch.bfloat16
from collections import Counter


def prepare(model, b):
    mc.prepare(model, b)
    b.run = types.MethodType(run, b)
    b.return_counts = Counter()


def selected(h, i, s, pre):
    from transformers.integrations.moe import _grouped_linear

    gu, down, p, _ = pre
    q = p[i].flatten()
    active = torch.where(q >= 0)[0]
    if not len(active):
        return active, h.new_empty((0, h.shape[-1]))
    vals, perm = torch.sort(q[active])
    assign = active[perm]
    row = assign // 8
    slot = assign % 8
    off = torch.cumsum(torch.histc(vals.int(), bins=32, min=0, max=31), dim=0, dtype=torch.int32)
    gate, up = _grouped_linear(h[row], gu, off).chunk(2, -1)
    value = _grouped_linear(F.silu(gate) * up, down, off) * s[row, slot, None].to(BF)
    return assign, value


def exchange_counts(sc, grp):
    rc = torch.empty_like(sc)
    dist.all_to_all_single(rc, sc, group=grp)
    return rc


def transfer(pos, val, sc, rc, grp):
    assert len(pos) == len(val) and val.dtype == BF
    send, recv = torch.stack((sc, rc)).cpu().tolist()
    assert sum(send) == len(val)
    ids = torch.empty(sum(recv), device=pos.device, dtype=torch.int32)
    data = val.new_empty((sum(recv), val.shape[1]))
    dist.all_to_all_single(
        ids, pos.int().contiguous(), output_split_sizes=recv, input_split_sizes=send, group=grp
    )
    dist.all_to_all_single(
        data, val.contiguous(), output_split_sizes=recv, input_split_sizes=send, group=grp
    )
    return ids.long(), data


def to_leader(pos, val, g):
    sc = pos.new_tensor([len(pos), 0])
    rc = exchange_counts(sc, g.local)
    return transfer(pos, val, sc, rc, g.local)


def offsets(counts):
    end = counts.cumsum(0)
    return end - counts, end


def restore(pos, val, forward_sent, forward_received, original, n, group, verify):
    # pos indexes an expert within the concatenation of forward receives from each source.
    p = dist.get_world_size(group)
    assert p in (4, 8)
    begin, end = offsets(forward_received)
    if verify:
        assert not len(pos) or pos.min() >= 0 and pos.max() < end[-1] * 8
    peer = torch.bucketize(pos // 8, end, right=True)
    sc = torch.histc(peer.int(), bins=p, min=0, max=p - 1).long()
    # Sort only the peer labels. The attached position makes ordering within a peer irrelevant.
    perm = peer.argsort()
    send_pos = (pos - 8 * begin[peer])[perm]
    rc = exchange_counts(sc, group)
    rp, rv = transfer(send_pos, val[perm], sc, rc, group)
    # Every source must recover exactly one contribution in each slot.
    assert len(rv) == 8 * n
    remote = torch.repeat_interleave(torch.arange(p, device=pos.device), rc, output_size=8 * n)
    start, _ = offsets(forward_sent)
    packed = start[remote] + rp // 8
    dest = original[packed] * 8 + rp % 8
    if verify:
        assert bool((rp >= 0).all()) and bool((rp // 8 < forward_sent[remote]).all())
        assert torch.equal(dest.sort().values, torch.arange(8 * n, device=pos.device))
        assert torch.isfinite(rv).all()
    ordered = torch.empty_like(rv)
    ordered[dest] = rv
    return ordered.reshape(n, 8, val.shape[-1]).sum(dim=1)


def single_map(m, n, verify):
    k = (m.shape[1] - 1) // 2
    ts = m[:, 1 : 1 + k].reshape(-1)
    packed = m[:, 1 + k :].reshape(-1)
    use = (packed >= 0) & (ts >= 0)
    # Allocate the padded upper bound, never send padded lane values.
    z = torch.full_like(ts, -1)
    z[packed[use]] = ts[use]
    if verify:
        assert torch.equal(
            packed[use].sort().values, torch.arange(use.sum().item(), device=m.device)
        )
        assert not (ts[use] >= n).any()
    return z


def run(self, x, ids, w, L, weights, inspect=False):
    assert not inspect and self.mode == "compact"
    key = self.j["exchange"]
    self.calls[key + "_dispatch"] += 1
    if self.tr is not None:
        h, i, s, e, c = self.tr.dispatch(x, ids, w, L)
    else:
        h, i, s, e, ns, nd, m, n = self.hexa.dispatch_infer_op(x, ids, w, 256, L, dist.group.WORLD)
    prepared = self.prepared[L.data_ptr()]
    if self.verify:
        assert (
            torch.equal(e.long(), prepared[-1]) and weights[2].data_ptr() == prepared[1].data_ptr()
        )
    a, z = selected(h, i, s, prepared)
    if self.verify:
        self.return_counts["contributions"] += len(z)
    if self.tr is not None:
        from two_stage import scatter_domain

        g = c.g
        flat = 8 * c.local_rows[a // 8] + (a % 8)
        pos, val = to_leader(flat, z, g)
        if g.is_leader:
            ns = pos.new_tensor(c.send)
            nd = pos.new_tensor(c.recv)
            merged = restore(pos, val, ns, nd, c.pack_idx, 2 * c.N, g.leaders, self.verify)
        else:
            merged = None
        y = scatter_domain(merged, c.N, g, c.H, x.device, x.dtype)
    else:
        orig = single_map(m, n, self.verify)
        y = restore(a, z, ns, nd, orig, n, dist.group.WORLD, self.verify)
    self.calls[key + "_combine"] += 1
    self.subcalls["actual_dispatch"] += 1
    self.subcalls["actual_reverse"] += 1
    return y
