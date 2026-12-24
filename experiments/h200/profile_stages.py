#!/usr/bin/env python3
"""Per-stage attribution of one MoE layer, for each path. EP8, H200."""
import os, time
import torch, torch.distributed as dist
import deep_ep, deep_gemm
from deep_gemm import swiglu_scale, gather_rows, interleave_gate_up

# Same knobs as `bench_h200.py`, so this can profile whatever the benchmark
# was run at. Defaults are Qwen3-30B-A3B; DeepSeek-V3 is 7168 / 2048 / 8.
HIDDEN = int(os.environ.get('HIDDEN', 2048))
INTER = int(os.environ.get('INTER', 768))
TOPK = int(os.environ.get('TOPK', 8))
NE = int(os.environ.get('NE', 128))
NTOK = int(os.environ.get('NTOK', 4096))


def timed(fn, it=20, wu=8):
    for _ in range(wu): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / it * 1e3


def main():
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(rank); dist.init_process_group('nccl', rank=rank, world_size=world)
    dev = torch.device('cuda', rank)
    dist.all_reduce(torch.zeros(1, device=dev)); torch.cuda.synchronize()
    n_local = NE // world
    rows_per_expert = max(1, world * NTOK * TOPK // NE)
    align = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout(rows_per_expert)
    # On SM90 the library's answer is a constant 128 and the fused epilogue
    # imposes no BLOCK_M constraint, so only an explicit cap applies.
    align = min(align, int(os.environ.get('MAXALIGN', 0)) or align)
    deep_gemm.set_mk_alignment_for_contiguous_layout(align)

    g = torch.Generator(device=dev).manual_seed(1234 + rank)
    w13 = torch.randn((n_local, 2*INTER, HIDDEN), generator=g, device=dev, dtype=torch.bfloat16)*HIDDEN**-0.5
    w13_il = interleave_gate_up(w13)
    w2 = torch.randn((n_local, HIDDEN, INTER), generator=g, device=dev, dtype=torch.bfloat16)*INTER**-0.5
    x = torch.randn((NTOK, HIDDEN), generator=g, device=dev, dtype=torch.bfloat16)
    lg = torch.randn((NTOK, NE), generator=g, device=dev, dtype=torch.float32)
    tw, idx = torch.topk(torch.softmax(lg, -1), TOPK, -1)
    idx = idx.to(deep_ep.topk_idx_t); tw = tw.contiguous()

    buf = deep_ep.ElasticBuffer(dist.group.WORLD, num_max_tokens_per_rank=NTOK,
                                hidden=HIDDEN, num_topk=TOPK, explicitly_destroy=True)

    def rep(name, ms):
        t = torch.tensor([ms], device=dev); dist.all_reduce(t, op=dist.ReduceOp.MAX)
        if rank == 0: print(f'    {name:<28} {t[0].item():7.3f}')
        return t[0].item()

    if rank == 0:
        print(f'NE={NE} (local {n_local}), tokens/rank={NTOK}, BLOCK_M/alignment={align}')

    # ---------------- deepseek ----------------
    if rank == 0: print('  deepseek (expanded)')
    ds = lambda: buf.dispatch(x, topk_idx=idx, topk_weights=tw, num_experts=NE,
                              num_max_tokens_per_rank=NTOK, expert_alignment=align,
                              do_expand=True, do_zero_padding=True)
    tot = rep('dispatch(expand)', timed(ds))
    recv_x, _, recv_w, handle, _ = ds()
    psum = handle.psum_num_recv_tokens_per_expert
    rows = recv_x.size(0); em = max(1, rows // n_local)
    gu = torch.empty((rows, 2*INTER), dtype=torch.bfloat16, device=dev)
    g1 = rep('GEMM1', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        recv_x, w13, gu, psum, use_psum_layout=True, expected_m_for_psum_layout=em)))
    tot += g1
    act = swiglu_scale(gu, recv_w)
    sw = rep('swiglu_scale', timed(lambda: swiglu_scale(gu, recv_w)))
    tot += sw
    fused = rep('GEMM1+SwiGLU fused', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        recv_x, w13_il, act, psum, use_psum_layout=True, expected_m_for_psum_layout=em,
        fuse_swiglu=True, swiglu_row_scale=recv_w)))
    eo = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=dev)
    tot += rep('GEMM2', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        act, w2, eo, psum, use_psum_layout=True, expected_m_for_psum_layout=em)))
    tot += rep('combine', timed(lambda: buf.combine(eo, handle=handle)))
    if rank == 0:
        print(f'    {"TOTAL":<28} {tot:7.3f}   ({rows} expanded rows)')
        print(f'    {"TOTAL, fused":<28} {tot - g1 - sw + fused:7.3f}')

    # ---------------- hexa ----------------
    if rank == 0: print('  hexa (deduplicated, expand once)')
    hs = lambda: buf.dispatch(x, topk_idx=idx, topk_weights=tw, num_experts=NE,
                              num_max_tokens_per_rank=NTOK, expert_alignment=align,
                              layout_only=True)
    tot = rep('dispatch(layout only)', timed(hs))
    recv_x2, _, recv_w2, h2, _ = hs()
    total = h2.num_expanded_tokens; gather = h2.recv_gather_idx
    psum2 = h2.psum_num_recv_tokens_per_expert; em2 = max(1, total // n_local)
    x_epd = gather_rows(recv_x2, gather)
    tot += rep('gather_rows (materialise A)', timed(lambda: gather_rows(recv_x2, gather, x_epd)))
    gu2 = torch.empty((total, 2*INTER), dtype=torch.bfloat16, device=dev)
    g1h = rep('GEMM1 (TMA)', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        x_epd, w13, gu2, psum2, use_psum_layout=True, expected_m_for_psum_layout=em2)))
    tot += g1h
    rep('GEMM1 (in-kernel gather)', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        recv_x2, w13, gu2, psum2, use_psum_layout=True, expected_m_for_psum_layout=em2,
        a_gather_idx=gather)))
    act2 = swiglu_scale(gu2, recv_w2)
    swh = rep('swiglu_scale', timed(lambda: swiglu_scale(gu2, recv_w2)))
    tot += swh
    fusedh = rep('GEMM1+SwiGLU fused (TMA)', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        x_epd, w13_il, act2, psum2, use_psum_layout=True, expected_m_for_psum_layout=em2,
        fuse_swiglu=True, swiglu_row_scale=recv_w2)))
    rep('GEMM1+SwiGLU fused (gather)', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        recv_x2, w13_il, act2, psum2, use_psum_layout=True, expected_m_for_psum_layout=em2,
        a_gather_idx=gather, fuse_swiglu=True, swiglu_row_scale=recv_w2)))
    out = torch.zeros((recv_x2.size(0), HIDDEN), dtype=torch.bfloat16, device=dev)
    tot += rep('GEMM2 (scatter-add)', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        act2, w2, out, psum2, use_psum_layout=True, expected_m_for_psum_layout=em2,
        d_scatter_idx=gather)))
    rep('  zeroing it: torch.zeros', timed(lambda: out.zero_()))
    rep('  zeroing it: on GEMM1 (TMA)', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        x_epd, w13_il, act2, psum2, use_psum_layout=True, expected_m_for_psum_layout=em2,
        fuse_swiglu=True, swiglu_row_scale=recv_w2, zero_fill=out)) - fusedh)
    rep('  zeroing it: on GEMM1 (gather)', timed(lambda: deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
        recv_x2, w13_il, act2, psum2, use_psum_layout=True, expected_m_for_psum_layout=em2,
        a_gather_idx=gather, fuse_swiglu=True, swiglu_row_scale=recv_w2, zero_fill=out)))
    tot += rep('combine', timed(lambda: buf.combine(out, handle=h2)))
    if rank == 0:
        print(f'    {"TOTAL":<28} {tot:7.3f}   ({total} slots, {recv_x2.size(0)} dedup rows, '
              f'{int((gather < 0).sum())} padding)')
        print(f'    {"TOTAL, fused":<28} {tot - g1h - swh + fusedh:7.3f}')
    buf.destroy(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
