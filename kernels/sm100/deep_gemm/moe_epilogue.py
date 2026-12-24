"""Fused SwiGLU + router-weight epilogue for MoE expert FFNs (Hexa-MoE design).

Hexa-MoE's memory argument, applied to this stack. DeepGEMM's `a` operand has
to be materialised contiguous rows, so the SFD -> EPD gather cannot move into
its HBM -> SRAM load. Everything *between* the two GEMMs can, and that is where
the bytes actually were:

    gate, up = gate_up.chunk(2, dim=-1)                       # views, free
    act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
    ...
    scaled = (expert_out.float() * w.unsqueeze(-1)).to(torch.bfloat16)

Written that way, torch allocates four FP32 `[rows, intermediate]` temporaries
for the SwiGLU (`gate.float()`, `up.float()`, the silu, the product) and two
FP32 `[rows, hidden]` ones plus a BF16 result for the scaling. At BF16 that is
more traffic than every persistent tensor in the layer put together, and it is
all read straight back out again.

This kernel does the whole epilogue in registers: load the gate and up halves,
SwiGLU in FP32, apply the router weight, store BF16. One launch, one read, one
write, no temporaries. Measured at Qwen3-30B-A3B's expert shapes it runs at
~2.8 TB/s, i.e. at HBM bandwidth, and removed 13.5%-plus of MoE prefill time
relative to the torch spelling.

Applying the router weight *here* rather than after the down projection is
exact: the down projection is linear, so `down(h) * w == down(h * w)`. It is
also what lets the second GEMM write the tensor `combine` consumes directly,
which removes the separate `scaled` buffer entirely.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_scale_kernel(
    out_ptr, gu_ptr, w_ptr,
    num_rows, inter,
    gu_stride, out_stride,
    APPLY_W: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < num_rows) & (offs_n[None, :] < inter)

    base = gu_ptr + offs_m[:, None] * gu_stride + offs_n[None, :]
    gate = tl.load(base, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(base + inter, mask=mask, other=0.0).to(tl.float32)

    y = gate * tl.sigmoid(gate) * up
    if APPLY_W:
        # `[rows]` in DeepEP's expand mode: one router weight per expanded row.
        w = tl.load(w_ptr + offs_m, mask=offs_m < num_rows, other=0.0).to(tl.float32)
        # Alignment-padding rows carry weight 0 and uninitialised `gate_up`, so
        # select rather than multiply: `0 * NaN` is NaN, `where` is not.
        y = tl.where(w[:, None] == 0.0, 0.0, y * w[:, None])

    tl.store(out_ptr + offs_m[:, None] * out_stride + offs_n[None, :],
             y.to(out_ptr.dtype.element_ty), mask=mask)


def swiglu_scale(gate_up: torch.Tensor, weights: torch.Tensor = None,
                 out: torch.Tensor = None) -> torch.Tensor:
    """`silu(gate) * up * weight`, FP32 internally, BF16 out.

    `gate_up` is `[rows, 2 * inter]` with the gate half first, matching both the
    checkpoint's fused `gate_up_proj` and DeepGEMM's output. `weights` is the
    1-D per-row router weight from `dispatch(do_expand=True)`, or `None`.

    Padding rows carry router weight 0, and are selected to zero rather than
    multiplied, so `gate_up` may be uninitialised there and `out` never needs
    pre-zeroing.
    """
    rows, two_i = gate_up.shape
    assert two_i % 2 == 0
    inter = two_i // 2
    assert gate_up.is_contiguous(), 'gate_up must be row-contiguous'
    if out is None:
        out = torch.empty((rows, inter), dtype=torch.bfloat16, device=gate_up.device)

    block_m, block_n = 32, 128
    grid = (triton.cdiv(rows, block_m), triton.cdiv(inter, block_n))
    _swiglu_scale_kernel[grid](
        out, gate_up, weights if weights is not None else gate_up,
        rows, inter,
        gate_up.stride(0), out.stride(0),
        APPLY_W=weights is not None,
        BLOCK_M=block_m, BLOCK_N=block_n,
        num_warps=4, num_stages=3,
    )
    return out


@triton.jit
def _swiglu_backward_kernel(
    dgu_ptr, gu_ptr, dh_ptr,
    num_rows, inter,
    gu_stride, dh_stride, dgu_stride,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < num_rows) & (offs_n[None, :] < inter)

    gu = gu_ptr + offs_m[:, None] * gu_stride + offs_n[None, :]
    gate = tl.load(gu, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(gu + inter, mask=mask, other=0.0).to(tl.float32)
    dh = tl.load(dh_ptr + offs_m[:, None] * dh_stride + offs_n[None, :],
                 mask=mask, other=0.0).to(tl.float32)

    sig = tl.sigmoid(gate)
    silu = gate * sig
    d_gate = dh * up * (sig + silu * (1.0 - sig))
    d_up = dh * silu

    out = dgu_ptr + offs_m[:, None] * dgu_stride + offs_n[None, :]
    tl.store(out, d_gate.to(dgu_ptr.dtype.element_ty), mask=mask)
    tl.store(out + inter, d_up.to(dgu_ptr.dtype.element_ty), mask=mask)


def swiglu_backward(gate_up: torch.Tensor, d_hidden: torch.Tensor,
                    out: torch.Tensor = None) -> torch.Tensor:
    """Gradient of `silu(gate) * up` w.r.t. the `[rows, 2 * inter]` input.

        d_gate = dh * up * silu'(gate),   silu'(g) = sigmoid(g) + silu(g) * (1 - sigmoid(g))
        d_up   = dh * silu(gate)

    The obvious torch spelling allocates roughly ten FP32 `[rows, inter]`
    temporaries -- `gate.float()`, `up.float()`, `d_hidden.float()`, the
    sigmoid, the silu, each product, and the concatenated result -- which at
    Qwen3-30B-A3B's expert shapes is about 4 GB of round-trip traffic for
    arithmetic that fits in registers. Measured, that spelling was 75.7% of the
    whole dgrad chain, against 8.8% for the GEMM it feeds.

    This does it in one pass: FP32 internally, BF16 in and out, no temporaries.

    Padding rows stay zero, which the k-grouped weight gradient depends on:
    `d_hidden` is zero there, and both outputs are proportional to it.
    """
    rows, two_i = gate_up.shape
    assert two_i % 2 == 0
    inter = two_i // 2
    assert gate_up.is_contiguous() and d_hidden.is_contiguous()
    assert d_hidden.shape == (rows, inter)
    if out is None:
        out = torch.empty((rows, two_i), dtype=torch.bfloat16, device=gate_up.device)

    block_m, block_n = 32, 128
    grid = (triton.cdiv(rows, block_m), triton.cdiv(inter, block_n))
    _swiglu_backward_kernel[grid](
        out, gate_up, d_hidden,
        rows, inter,
        gate_up.stride(0), d_hidden.stride(0), out.stride(0),
        BLOCK_M=block_m, BLOCK_N=block_n,
        num_warps=4, num_stages=3,
    )
    return out


@triton.jit
def _invert_slot_map_kernel(gather_ptr, meta_ptr, num_rows, num_total,
                            meta_stride, TOPK: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = offs_m < num_rows
    for k in tl.static_range(TOPK):
        slot = tl.load(meta_ptr + offs_m * meta_stride + 2 + k, mask=valid, other=-1)
        write = valid & (slot >= 0) & (slot < num_total)
        tl.store(gather_ptr + tl.where(write, slot, 0), offs_m.to(tl.int32), mask=write)


def invert_slot_map(recv_src_metadata, num_total: int, topk: int):
    """Invert DeepEP's expanded-slot assignment into a gather index.

    `dispatch(layout_only=True)` records, for received row `i` and top-k slot
    `k`, the expanded row it was assigned: `recv_src_metadata[i][2 + k]`, or
    `-1` when that expert lives on another rank. A gathering GEMM needs the
    other direction -- which received row feeds each expanded row -- and `-1`
    wherever the expanded layout has an alignment gap.

    One pass over `[num_rows, top_k]`. Spelled with boolean masking and a
    scatter instead, it is half a dozen passes and costs more than the GEMM
    epilogue it feeds.
    """
    dev = recv_src_metadata.device
    gather = torch.full((num_total,), -1, dtype=torch.int32, device=dev)
    num_rows = recv_src_metadata.shape[0]
    block_m = 256
    _invert_slot_map_kernel[(triton.cdiv(num_rows, block_m),)](
        gather, recv_src_metadata, num_rows, num_total,
        recv_src_metadata.stride(0),
        TOPK=triton.next_power_of_2(topk), BLOCK_M=block_m,
        num_warps=4, num_stages=2,
    )
    return gather


@triton.jit
def _silu_scale_kernel(y_ptr, x_ptr, w_ptr, num_rows, cols,
                       x_stride, y_stride,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rm = offs_m < num_rows
    w = tl.load(w_ptr + offs_m, mask=rm, other=0.0).to(tl.float32)
    for n in range(0, tl.cdiv(cols, BLOCK_N)):
        offs_n = n * BLOCK_N + tl.arange(0, BLOCK_N)
        m = rm[:, None] & (offs_n[None, :] < cols)
        x = tl.load(x_ptr + offs_m[:, None] * x_stride + offs_n[None, :],
                    mask=m, other=0.0).to(tl.float32)
        y = x * tl.sigmoid(x) * w[:, None]
        tl.store(y_ptr + offs_m[:, None] * y_stride + offs_n[None, :],
                 y.to(y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _silu_scale_bwd_kernel(gx_ptr, gw_ptr, go_ptr, x_ptr, w_ptr, num_rows, cols,
                           x_stride, go_stride, gx_stride,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rm = offs_m < num_rows
    w = tl.load(w_ptr + offs_m, mask=rm, other=0.0).to(tl.float32)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for n in range(0, tl.cdiv(cols, BLOCK_N)):
        offs_n = n * BLOCK_N + tl.arange(0, BLOCK_N)
        m = rm[:, None] & (offs_n[None, :] < cols)
        x = tl.load(x_ptr + offs_m[:, None] * x_stride + offs_n[None, :],
                    mask=m, other=0.0).to(tl.float32)
        go = tl.load(go_ptr + offs_m[:, None] * go_stride + offs_n[None, :],
                     mask=m, other=0.0).to(tl.float32)
        sig = tl.sigmoid(x)
        silu = x * sig
        tl.store(gx_ptr + offs_m[:, None] * gx_stride + offs_n[None, :],
                 (go * w[:, None] * (sig + silu * (1.0 - sig))).to(gx_ptr.dtype.element_ty),
                 mask=m)
        acc += tl.sum(tl.where(m, go * silu, 0.0), axis=1)
    tl.store(gw_ptr + offs_m, acc, mask=rm)


def silu_scale(x: torch.Tensor, row_weights: torch.Tensor, out: torch.Tensor = None):
    """`silu(x) * w[row]`, with one router weight per row.

    The expanded layout gives each row exactly one owning expert, so the router
    weight is a vector, not a `[rows, num_local_experts]` matrix -- and this
    becomes plain elementwise work over `[rows, intermediate]`, independent of
    the expert count. Carrying the matrix instead makes the kernel scan
    `num_local_experts` columns per row to find the one that is set, which at
    512 experts was the single most expensive kernel in the training step.
    """
    rows, cols = x.shape
    if out is None:
        out = torch.empty_like(x)
    bm, bn = 16, 256
    _silu_scale_kernel[(triton.cdiv(rows, bm),)](
        out, x, row_weights, rows, cols, x.stride(0), out.stride(0),
        BLOCK_M=bm, BLOCK_N=bn, num_warps=4, num_stages=2)
    return out


def silu_scale_backward(grad_out: torch.Tensor, x: torch.Tensor, row_weights: torch.Tensor):
    """Gradients of `silu_scale` w.r.t. `x` and the per-row weight."""
    rows, cols = x.shape
    gx = torch.empty_like(x)
    gw = torch.empty((rows,), dtype=torch.float32, device=x.device)
    bm, bn = 16, 256
    _silu_scale_bwd_kernel[(triton.cdiv(rows, bm),)](
        gx, gw, grad_out, x, row_weights, rows, cols,
        x.stride(0), grad_out.stride(0), gx.stride(0),
        BLOCK_M=bm, BLOCK_N=bn, num_warps=4, num_stages=2)
    return gx, gw


@triton.jit
def _swiglu_backward_scale_kernel(
    dgu_ptr, dw_ptr, gu_ptr, dh_ptr, w_ptr,
    num_rows, inter,
    gu_stride, dh_stride, dgu_stride,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < num_rows) & (offs_n[None, :] < inter)

    gu = gu_ptr + offs_m[:, None] * gu_stride + offs_n[None, :]
    gate = tl.load(gu, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(gu + inter, mask=mask, other=0.0).to(tl.float32)
    d_act = tl.load(dh_ptr + offs_m[:, None] * dh_stride + offs_n[None, :],
                    mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs_m, mask=offs_m < num_rows, other=0.0).to(tl.float32)

    sig = tl.sigmoid(gate)
    silu = gate * sig
    h = silu * up                       # the unscaled activation
    dh = d_act * w[:, None]             # what flows into silu(gate) * up
    d_gate = dh * up * (sig + silu * (1.0 - sig))
    d_up = dh * silu

    out = dgu_ptr + offs_m[:, None] * dgu_stride + offs_n[None, :]
    tl.store(out, d_gate.to(dgu_ptr.dtype.element_ty), mask=mask)
    tl.store(out + inter, d_up.to(dgu_ptr.dtype.element_ty), mask=mask)

    # d(loss)/d(row weight) = sum_j d_act[r, j] * h[r, j]; the row is split
    # across `pid_n` blocks, so the partials accumulate.
    tl.atomic_add(dw_ptr + offs_m,
                  tl.sum(tl.where(mask, d_act * h, 0.0), axis=1),
                  mask=offs_m < num_rows)


def swiglu_backward_scale(gate_up: torch.Tensor, d_act: torch.Tensor,
                          row_weights: torch.Tensor):
    """Backward of `swiglu_scale`, w.r.t. both `gate_up` and the row weight.

    `swiglu_backward` covers only `silu(gate) * up`, so a caller that scaled by
    a router weight has to pre-multiply `d_act` by it -- and then has no way to
    produce the router weight's own gradient, which is what trains the gate.
    Both fall out of the same pass: the scale rides into `d_gate`/`d_up`, and
    the unscaled activation contracts with `d_act` along the row.

    Returns `(d_gate_up, d_row_weights)`, the latter FP32.
    """
    rows, two_i = gate_up.shape
    assert two_i % 2 == 0
    inter = two_i // 2
    assert gate_up.is_contiguous() and d_act.is_contiguous()
    assert d_act.shape == (rows, inter)
    assert row_weights.shape == (rows,)
    out = torch.empty((rows, two_i), dtype=torch.bfloat16, device=gate_up.device)
    d_w = torch.zeros((rows,), dtype=torch.float32, device=gate_up.device)

    block_m, block_n = 32, 128
    grid = (triton.cdiv(rows, block_m), triton.cdiv(inter, block_n))
    _swiglu_backward_scale_kernel[grid](
        out, d_w, gate_up, d_act, row_weights,
        rows, inter,
        gate_up.stride(0), d_act.stride(0), out.stride(0),
        BLOCK_M=block_m, BLOCK_N=block_n,
        num_warps=4, num_stages=3,
    )
    return out, d_w


# ---------------------------------------------------------------------------
# Row gather / scatter for the Hexa-MoE dataflow
# ---------------------------------------------------------------------------
#
# The SM100 `tile::gather4` and Hopper `cp.async` paths gather each A tile
# once per N-block. On SM100 swap-AB pins BLOCK_N at 128, so N=1536 reads it 12
# times. Measured on B200 the cost is a flat 0.064 ms per N-block pass, against
# 0.222 ms for the whole TMA-fed GEMM -- one pass is affordable, twelve is not,
# and TMEM cannot hold the 12 accumulators that would make it one pass.
#
# Materialising the expansion *once*, outside the GEMM, is the same single pass
# over the same bytes, and then the GEMM runs at full TMA speed. It costs the
# footprint of the expanded A, which is what Hexa is trying to avoid -- so it is
# a distinct point on the speed/memory frontier, not a replacement.


@triton.jit
def _gather_rows_kernel(out_ptr, src_ptr, idx_ptr, num_rows, cols,
                        out_stride, src_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    src_row = tl.load(idx_ptr + row)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < cols
    if src_row < 0:
        # An alignment-padding slot: the GEMM contract wants exact zeros here
        # because the fused SwiGLU epilogue consumes these padding rows.
        tl.store(out_ptr + row * out_stride + offs, tl.zeros([BLOCK], dtype=out_ptr.dtype.element_ty), mask=mask)
    else:
        v = tl.load(src_ptr + src_row * src_stride + offs, mask=mask, other=0)
        tl.store(out_ptr + row * out_stride + offs, v, mask=mask)


def gather_rows(src: torch.Tensor, index: torch.Tensor, out: torch.Tensor = None):
    """`out[i] = src[index[i]]`, with `index[i] < 0` giving a zero row.

    This is the expansion Hexa avoids inside the GEMM; materialising it here is
    the "hybrid" point on the frontier -- one pass over the data instead of the
    `N / BLOCK_N` passes the in-kernel gather pays.
    """
    assert src.dim() == 2 and index.dim() == 1
    num_rows, cols = index.numel(), src.size(1)
    if out is None:
        out = torch.empty((num_rows, cols), dtype=src.dtype, device=src.device)
    BLOCK = 1024
    grid = (num_rows, triton.cdiv(cols, BLOCK))
    _gather_rows_kernel[grid](out, src, index, num_rows, cols,
                              out.stride(0), src.stride(0), BLOCK=BLOCK,
                              num_warps=8)
    return out
