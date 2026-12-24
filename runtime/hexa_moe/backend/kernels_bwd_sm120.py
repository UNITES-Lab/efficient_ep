import torch
import triton
import triton.language as tl
from dataclasses import dataclass

@dataclass
class TritonConfig:
    BLOCK_M: int = 128
    BLOCK_N: int = 128
    BLOCK_K: int = 32
    NUM_STAGES: int = 3
    NUM_WARPS: int = 4

def assert_is_tensor(x, ndim: int):
    if x.ndim != ndim:
        raise ValueError(f"Expected tensor with {ndim} dimensions, but got {x.ndim}")

def assert_is_matrix(x):
    assert_is_tensor(x, 2)

def assert_is_vector(x):
    assert_is_tensor(x, 1)


# This kernel is bound by writing `grad_w`, and what that costs depends on
# things a single block size cannot span: FP32 output moves twice the bytes of
# BF16, and accumulation moves them twice more, as a read-modify-write whose
# latency needs occupancy to hide. Measured on the dw13 shape at 512 experts,
# the one block that used to serve every case (128x128) costs 3.47 ms
# accumulating where 128x64 costs 2.64, while for a BF16 store 64x256 is the
# fastest -- different directions, so the choice has to be made per case.
_WGRAD_CONFIGS = [
    (128, 128, 32, 4),   # store, few local experts; small batches
    (64, 256, 64, 4),    # BF16 store, many local experts
    (128, 128, 64, 4),   # FP32 store, many local experts
    (128, 64, 64, 4),    # accumulate, many local experts
    (64, 128, 64, 4),    # accumulate, few local experts
    (64, 64, 32, 4),     # accumulate, small batches
]


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_M": m, "BLOCK_SIZE_N": n, "BLOCK_SIZE_K": k},
                      num_stages=TritonConfig.NUM_STAGES, num_warps=w)
        for m, n, k, w in _WGRAD_CONFIGS
    ],
    # Deliberately *not* keyed on the token counts, which the two other
    # weight-gradient kernels here do key on: they change on every step of a
    # real training loop, and re-tuning six configs every step costs more than
    # any of them save. The tile choice barely moves with row count anyway --
    # 64 rows and 16384 rows pick the same block on every shape measured.
    key=["num_local_experts", "intermediate_size", "hidden_size", "ACCUMULATE"],
    # Tuning runs the kernel once per config, and under ACCUMULATE each of
    # those runs is a `+=` into the caller's running sum. Without this, simply
    # choosing a config would add the same gradient six times over.
    restore_value=["grad_w"],
)
@triton.jit
def bwd_gate_up_w_sm120_kernel(
    grad_w: torch.Tensor, # bf16, (num_local_experts, intermediate_size, hidden_size)
    grad_y: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
    grad_x: torch.Tensor, # bf16, (num_tokens_sfd, hidden_size)
    mapping_2d: torch.Tensor, # int32, (num_tokens_sfd, num_local_experts)
    num_tokens_epd, num_tokens_sfd,
    num_local_experts, intermediate_size, hidden_size,
    grad_w_stride_0, grad_w_stride_1, grad_w_stride_2,
    grad_y_stride_0, grad_y_stride_1,
    grad_x_stride_0, grad_x_stride_1,
    mapping_2d_stride_0, mapping_2d_stride_1,
    expert_rows,
    HAS_RANGE: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):

    # The expert is the *slowest* axis on purpose. Every (m, n) tile of one
    # expert re-reads that expert's slice of `grad_y` and `grad_x`, which is a
    # few hundred KB and would sit in L2 -- but only if the blocks sharing it
    # run at the same time. With the expert on the fast axis the resident
    # blocks span all of them at once and the working set is a hundred MB, so
    # every re-read goes to HBM instead.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_exp = tl.program_id(2)

    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    num_pid_exp = tl.num_programs(2)

    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, 16)

    offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M))
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # This kernel reduces over tokens, so its K-loop length is the row
    # count. With rows grouped by expert, expert `pid_exp` owns one
    # contiguous range; scanning only that range is what makes the
    # reduction O(routed pairs). Masking the loads and skipping the
    # `tl.dot` removes the arithmetic but not the loop trips.
    k_lo = 0
    num_tiles_k = tl.cdiv(num_tokens_sfd, BLOCK_SIZE_K)
    if HAS_RANGE:
        row_lo = tl.load(expert_rows + pid_exp * 2)
        row_hi = tl.load(expert_rows + pid_exp * 2 + 1)
        # An expert with no rows this batch adds nothing. A plain store still
        # has to write the zeros, but a running sum is already correct, so the
        # whole read-modify-write can be skipped -- at small batches most of
        # the local experts are empty and this is most of the traffic.
        if ACCUMULATE and row_hi <= row_lo:
            return
        k_lo = row_lo // BLOCK_SIZE_K
        num_tiles_k = tl.cdiv(row_hi, BLOCK_SIZE_K)
    if num_tiles_k > k_lo:
        # 预取第 0 块
        k = k_lo
        offs_k_1d = offs_k[:] + k * BLOCK_SIZE_K
        offs_k_2d = offs_k[:, None] + k * BLOCK_SIZE_K
        mask_k_1d = offs_k_1d < num_tokens_sfd
        mask_k_2d = offs_k_2d < num_tokens_sfd

        tok_idx_ptrs = mapping_2d + \
            offs_k_1d * mapping_2d_stride_0 + \
                pid_exp * mapping_2d_stride_1

        tok_idx_epd = tl.load(tok_idx_ptrs,
            mask=mask_k_1d, other=-1)
        # This kernel reduces over tokens, so a K-tile holding none of this
        # expert's tokens contributes an all-zero `a`. Skipping its `tl.dot`
        # costs a comparison; with the rows grouped by expert (EPD order) that
        # is almost every tile.
        hit = tl.max(tok_idx_epd) >= 0

        toks_epd_ptrs = grad_y + \
            tok_idx_epd[:, None] * grad_y_stride_0 + \
                offs_m[None, :] * grad_y_stride_1
        toks_sfd_ptrs = grad_x + \
            offs_k_2d * grad_x_stride_0 + \
                offs_n[None, :] * grad_x_stride_1

        mask_a = (tok_idx_epd[:, None] >= 0) & \
            (offs_m[None, :] < intermediate_size)
        mask_b = mask_k_2d & hit & \
            (offs_n[None, :] < hidden_size)

        a = tl.load(toks_epd_ptrs, mask=mask_a, other=0.0)
        b = tl.load(toks_sfd_ptrs, mask=mask_b, other=0.0)

        for k in range(k_lo + 1, num_tiles_k):
            next_offs_k_1d = offs_k[:] + k * BLOCK_SIZE_K
            next_offs_k_2d = offs_k[:, None] + k * BLOCK_SIZE_K
            next_mask_k_1d = next_offs_k_1d < num_tokens_sfd
            next_mask_k_2d = next_offs_k_2d < num_tokens_sfd

            next_tok_idx_ptrs = mapping_2d + \
                next_offs_k_1d * mapping_2d_stride_0 + \
                    pid_exp * mapping_2d_stride_1

            next_tok_idx_epd = tl.load(next_tok_idx_ptrs,
                mask=next_mask_k_1d, other=-1)
            next_hit = tl.max(next_tok_idx_epd) >= 0

            next_toks_epd_ptrs = grad_y + \
                next_tok_idx_epd[:, None] * grad_y_stride_0 + \
                    offs_m[None, :] * grad_y_stride_1
            next_toks_sfd_ptrs = grad_x + \
                next_offs_k_2d * grad_x_stride_0 + \
                    offs_n[None, :] * grad_x_stride_1

            next_mask_a = (next_tok_idx_epd[:, None] >= 0) & \
                (offs_m[None, :] < intermediate_size)
            next_mask_b = next_mask_k_2d & next_hit & \
                (offs_n[None, :] < hidden_size)

            a_next = tl.load(next_toks_epd_ptrs, mask=next_mask_a, other=0.0)
            b_next = tl.load(next_toks_sfd_ptrs, mask=next_mask_b, other=0.0)

            if hit:
                accumulator = tl.dot(a.trans(1, 0), b, accumulator)

            a = a_next
            b = b_next
            hit = next_hit

        # 处理最后一块
        if hit:
            accumulator = tl.dot(a.trans(1, 0), b, accumulator)

    grad_w_ptrs = grad_w + pid_exp * grad_w_stride_0 + \
        offs_m[:, None] * grad_w_stride_1 + \
            offs_n[None, :] * grad_w_stride_2
    mask_write = (offs_m[:, None] < intermediate_size) & \
        (offs_n[None, :] < hidden_size)

    # Under `ACCUMULATE` the caller's buffer is a running sum over
    # micro-batches, so the add happens in FP32 *before* the cast: adding
    # after it would round once per micro-batch, which is the whole reason
    # an accumulator exists. Reading it here rather than before the K-loop
    # is deliberate -- hoisting the load hides its latency but keeps a
    # second BLOCK_M x BLOCK_N FP32 tile live across the loop, and measured
    # 3.58 ms against 3.17 for the tile size this path actually wants.
    if ACCUMULATE:
        prev = tl.load(grad_w_ptrs, mask=mask_write, other=0.0)
        accumulator += prev.to(tl.float32)

    c = accumulator.to(grad_w.dtype.element_ty)

    tl.store(grad_w_ptrs, c, mask=mask_write)


def bwd_gate_up_w_sm120(
    grad_w: torch.Tensor, # bf16 or fp32, (num_local_experts, intermediate_size, hidden_size)
    grad_y: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
    grad_x: torch.Tensor, # bf16, (num_tokens_sfd, hidden_size)
    mapping_2d: torch.Tensor, # int32, (num_tokens_sfd, num_local_experts)
    expert_rows: torch.Tensor = None,  # int32 [num_local_experts, 2]:
                                       # this expert's [start, end) rows
    accumulate: bool = False,  # add into `grad_w` instead of overwriting it
):
    """Grouped `grad_y^T @ grad_x` per expert, into `grad_w`.

    `grad_w` may be BF16 or FP32. The MMA accumulator is FP32 either way, so
    the dtype only decides what the *output* costs to write -- at 256 local
    experts `dw13` is 1.5 GiB in BF16 against 3.0 GiB in FP32, and this kernel
    is bound by that store, not by its arithmetic. BF16 is the default because
    a single step does not need more; FP32 is what gradient accumulation over
    micro-batches needs, since a BF16 running sum re-rounds every step.

    With `accumulate=True` the kernel reads `grad_w`, adds in FP32 and writes
    back, which makes it a `+=`. The grid covers the whole tensor and every
    block stores, so a block whose expert has no rows this batch writes its
    accumulator back unchanged -- correct, but it does mean the read-modify-write
    traffic is paid for empty experts too.
    """

    assert_is_tensor(grad_w, 3)
    assert_is_tensor(grad_y, 2)
    assert_is_tensor(grad_x, 2)
    assert_is_tensor(mapping_2d, 2)

    assert grad_w.dtype in (torch.bfloat16, torch.float32)
    assert grad_y.dtype == torch.bfloat16
    assert grad_x.dtype == torch.bfloat16
    assert mapping_2d.dtype == torch.int32

    num_local_experts, intermediate_size, hidden_size = grad_w.shape
    num_tokens_epd = grad_y.shape[0]
    num_tokens_sfd = grad_x.shape[0]
    assert num_tokens_sfd == mapping_2d.shape[0]
    assert intermediate_size == grad_y.shape[1]
    assert hidden_size == grad_x.shape[1]

    grid = lambda meta: (
        triton.cdiv(intermediate_size, meta['BLOCK_SIZE_M']),
        triton.cdiv(hidden_size, meta['BLOCK_SIZE_N']),
        num_local_experts,
    )

    bwd_gate_up_w_sm120_kernel[grid](
        grad_w,
        grad_y,
        grad_x,
        mapping_2d,
        num_tokens_epd, num_tokens_sfd, 
        num_local_experts, intermediate_size, hidden_size,
        grad_w.stride(0), grad_w.stride(1), grad_w.stride(2),
        grad_y.stride(0), grad_y.stride(1),
        grad_x.stride(0), grad_x.stride(1),
        mapping_2d.stride(0), mapping_2d.stride(1),
        expert_rows if expert_rows is not None else mapping_2d,
        HAS_RANGE=expert_rows is not None,
        ACCUMULATE=accumulate,
    )


@triton.autotune(
    configs=[
        triton.Config({
            "BLOCK_SIZE_M": TritonConfig.BLOCK_M,
            "BLOCK_SIZE_N": TritonConfig.BLOCK_N,
            "BLOCK_SIZE_K": TritonConfig.BLOCK_K,
        }, num_stages=TritonConfig.NUM_STAGES, 
           num_warps=TritonConfig.NUM_WARPS),
    ],
    key=["num_tokens_epd", "num_tokens_sfd", 
         "num_local_experts", "output_hidden_size", "input_hidden_size"],
)
@triton.jit
def bwd_gate_up_x_sm120_kernel(
    grad_x: torch.Tensor, # bf16, (num_tokens_sfd, hidden_size)
    grad_y: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
    gate_up_weights: torch.Tensor, # bf16, (num_local_experts, intermediate_size, hidden_size)
    mapping_2d: torch.Tensor, # int32, (num_tokens_sfd, num_local_experts)
    num_tokens_epd, num_tokens_sfd, 
    num_local_experts, intermediate_size, hidden_size,
    grad_x_stride_0, grad_x_stride_1,
    grad_y_stride_0, grad_y_stride_1,
    gate_up_weights_stride_0, gate_up_weights_stride_1, gate_up_weights_stride_2,
    mapping_2d_stride_0, mapping_2d_stride_1,
    BLOCK_SIZE_M: tl.constexpr, 
    BLOCK_SIZE_N: tl.constexpr, 
    BLOCK_SIZE_K: tl.constexpr,
):

    pid_exp = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    num_pid_exp = tl.num_programs(0)
    num_pid_m = tl.num_programs(1)
    num_pid_n = tl.num_programs(2)

    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, 16)

    offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M))
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    tok_idx_ptrs = mapping_2d + offs_m[:] * mapping_2d_stride_0 + pid_exp * mapping_2d_stride_1
    tok_idx_epd = tl.load(tok_idx_ptrs, mask=offs_m[:] < num_tokens_sfd, other=-1)

    # Skip a tile that holds no token for this expert. The grid is dense over
    # (expert, token block); with tokens in SFD order every block holds a few of
    # every expert's tokens, so this never fires. Order the rows by expert (the
    # EPD layout the inference path already uses) and it skips everything but
    # `ceil(count_e / BLOCK_M)` blocks per expert -- which is the difference
    # between O(num_local_experts * num_tokens) and O(routed pairs).
    if tl.max(tok_idx_epd) < 0:
        return

    toks_epd_ptrs = grad_y + tok_idx_epd[:, None] * grad_y_stride_0 + \
        offs_k[None, :] * grad_y_stride_1
    w_ptrs = gate_up_weights + pid_exp * gate_up_weights_stride_0 + \
        offs_k[:, None] * gate_up_weights_stride_1 + \
            offs_n[None, :] * gate_up_weights_stride_2

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    num_tiles_k = tl.cdiv(intermediate_size, BLOCK_SIZE_K)
    if num_tiles_k > 0:
        # 预取第 0 块
        k = 0
        mask_tok_epd = (tok_idx_epd[:, None] >= 0) & \
            (offs_k[None, :] < intermediate_size - k * BLOCK_SIZE_K)
        mask_w = (offs_k[:, None] < intermediate_size - k * BLOCK_SIZE_K) & \
            (offs_n[None, :] < hidden_size)

        a = tl.load(toks_epd_ptrs, mask=mask_tok_epd, other=0.0)
        b = tl.load(w_ptrs, mask=mask_w, other=0.0)

        for k in range(1, num_tiles_k):
            next_toks_epd_ptrs = toks_epd_ptrs + BLOCK_SIZE_K * grad_y_stride_1
            next_w_ptrs = w_ptrs + BLOCK_SIZE_K * gate_up_weights_stride_1

            next_mask_tok_epd = (tok_idx_epd[:, None] >= 0) & \
                (offs_k[None, :] < intermediate_size - k * BLOCK_SIZE_K)
            next_mask_w = (offs_k[:, None] < intermediate_size - k * BLOCK_SIZE_K) & \
                (offs_n[None, :] < hidden_size)

            a_next = tl.load(next_toks_epd_ptrs, mask=next_mask_tok_epd, other=0.0)
            b_next = tl.load(next_w_ptrs, mask=next_mask_w, other=0.0)

            accumulator = tl.dot(a, b, accumulator)

            toks_epd_ptrs = next_toks_epd_ptrs
            w_ptrs = next_w_ptrs
            a = a_next
            b = b_next

        # 处理最后一块
        accumulator = tl.dot(a, b, accumulator)

    c = accumulator.to(grad_x.dtype.element_ty)

    grad_x_ptrs = grad_x + offs_m[:, None] * grad_x_stride_0 + offs_n[None, :] * grad_x_stride_1
    mask_write = (tok_idx_epd[:, None] >= 0) & (offs_n[None, :] < hidden_size)

    tl.atomic_add(grad_x_ptrs, c, mask=mask_write)


def bwd_gate_up_x_sm120(
    grad_x: torch.Tensor, # bf16, (num_tokens_sfd, hidden_size)
    grad_y: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
    gate_up_weights: torch.Tensor, # bf16, (num_local_experts, intermediate_size, hidden_size)
    mapping_2d: torch.Tensor, # int32, (num_tokens_sfd, num_local_experts)
):
    assert_is_tensor(grad_x, 2)
    assert_is_tensor(grad_y, 2)
    assert_is_tensor(gate_up_weights, 3)
    assert_is_tensor(mapping_2d, 2)

    assert grad_x.dtype == torch.bfloat16
    assert grad_y.dtype == torch.bfloat16
    assert gate_up_weights.dtype == torch.bfloat16
    assert mapping_2d.dtype == torch.int32

    num_tokens_sfd, hidden_size = grad_x.shape
    num_tokens_epd, intermediate_size = grad_y.shape
    num_local_experts = gate_up_weights.shape[0]
    assert num_tokens_sfd == mapping_2d.shape[0]
    assert intermediate_size == gate_up_weights.shape[1]
    assert hidden_size == gate_up_weights.shape[2]

    grid = lambda meta: (
        num_local_experts,
        triton.cdiv(num_tokens_sfd, meta['BLOCK_SIZE_M']),
        triton.cdiv(hidden_size, meta['BLOCK_SIZE_N']),
    )

    bwd_gate_up_x_sm120_kernel[grid](
        grad_x,
        grad_y,
        gate_up_weights,
        mapping_2d,
        num_tokens_epd, num_tokens_sfd, 
        num_local_experts, intermediate_size, hidden_size,
        grad_x.stride(0), grad_x.stride(1),
        grad_y.stride(0), grad_y.stride(1),
        gate_up_weights.stride(0), gate_up_weights.stride(1), gate_up_weights.stride(2),
        mapping_2d.stride(0), mapping_2d.stride(1),
    )


@triton.autotune(
    configs=[
        triton.Config({
            "BLOCK_SIZE_M": TritonConfig.BLOCK_M,
            "BLOCK_SIZE_N": TritonConfig.BLOCK_N,
            "BLOCK_SIZE_K": TritonConfig.BLOCK_K,
        }, num_stages=TritonConfig.NUM_STAGES, 
           num_warps=TritonConfig.NUM_WARPS),
    ],
    key=["num_tokens_epd", "num_tokens_sfd", 
         "num_local_experts", "intermediate_size", "hidden_size"],
)
@triton.jit
def bwd_down_w_sm120_kernel(
    grad_w: torch.Tensor, # bf16, (num_local_experts, hidden_size, intermediate_size)
    grad_y: torch.Tensor, # bf16, (num_tokens_sfd, hidden_size)
    grad_x: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
    mapping_2d: torch.Tensor, # int32, (num_tokens_sfd, num_local_experts)
    num_tokens_epd, num_tokens_sfd,
    num_local_experts, hidden_size, intermediate_size,
    grad_w_stride_0, grad_w_stride_1, grad_w_stride_2,
    grad_y_stride_0, grad_y_stride_1,
    grad_x_stride_0, grad_x_stride_1,
    mapping_2d_stride_0, mapping_2d_stride_1,
    expert_rows,
    HAS_RANGE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):

    pid_exp = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    num_pid_exp = tl.num_programs(0)
    num_pid_m = tl.num_programs(1)
    num_pid_n = tl.num_programs(2)

    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, 16)

    offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M))
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # This kernel reduces over tokens, so its K-loop length is the row
    # count. With rows grouped by expert, expert `pid_exp` owns one
    # contiguous range; scanning only that range is what makes the
    # reduction O(routed pairs). Masking the loads and skipping the
    # `tl.dot` removes the arithmetic but not the loop trips.
    k_lo = 0
    num_tiles_k = tl.cdiv(num_tokens_sfd, BLOCK_SIZE_K)
    if HAS_RANGE:
        k_lo = tl.load(expert_rows + pid_exp * 2) // BLOCK_SIZE_K
        num_tiles_k = tl.cdiv(tl.load(expert_rows + pid_exp * 2 + 1), BLOCK_SIZE_K)
    if num_tiles_k > k_lo:
        # 预取第 0 块
        k = k_lo
        offs_k_1d = offs_k[:] + k * BLOCK_SIZE_K
        offs_k_2d = offs_k[:, None] + k * BLOCK_SIZE_K
        mask_k_1d = offs_k_1d < num_tokens_sfd
        mask_k_2d = offs_k_2d < num_tokens_sfd

        tok_idx_ptrs = mapping_2d + \
            offs_k_1d * mapping_2d_stride_0 + \
                pid_exp * mapping_2d_stride_1

        tok_idx_epd = tl.load(tok_idx_ptrs,
            mask=mask_k_1d, other=-1)
        # This kernel reduces over tokens, so a K-tile holding none of this
        # expert's tokens contributes an all-zero `a`. Skipping its `tl.dot`
        # costs a comparison; with the rows grouped by expert (EPD order) that
        # is almost every tile.
        hit = tl.max(tok_idx_epd) >= 0

        toks_epd_ptrs = grad_x + \
            tok_idx_epd[:, None] * grad_x_stride_0 + \
                offs_n[None, :] * grad_x_stride_1
        toks_sfd_ptrs = grad_y + \
            offs_k_2d * grad_y_stride_0 + \
                offs_m[None, :] * grad_y_stride_1

        valid_tok = tok_idx_epd[:, None] >= 0
        mask_a = valid_tok & (offs_m[None, :] < hidden_size)
        mask_b = mask_k_2d & (offs_n[None, :] < intermediate_size) & valid_tok

        a = tl.load(toks_sfd_ptrs, mask=mask_a, other=0.0)
        b = tl.load(toks_epd_ptrs, mask=mask_b, other=0.0)

        for k in range(k_lo + 1, num_tiles_k):
            next_offs_k_1d = offs_k[:] + k * BLOCK_SIZE_K
            next_offs_k_2d = offs_k[:, None] + k * BLOCK_SIZE_K
            next_mask_k_1d = next_offs_k_1d < num_tokens_sfd
            next_mask_k_2d = next_offs_k_2d < num_tokens_sfd

            next_tok_idx_ptrs = mapping_2d + \
                next_offs_k_1d * mapping_2d_stride_0 + \
                    pid_exp * mapping_2d_stride_1

            next_tok_idx_epd = tl.load(next_tok_idx_ptrs,
                mask=next_mask_k_1d, other=-1)
            next_hit = tl.max(next_tok_idx_epd) >= 0

            next_toks_epd_ptrs = grad_x + \
                next_tok_idx_epd[:, None] * grad_x_stride_0 + \
                    offs_n[None, :] * grad_x_stride_1
            next_toks_sfd_ptrs = grad_y + \
                next_offs_k_2d * grad_y_stride_0 + \
                    offs_m[None, :] * grad_y_stride_1

            next_valid_tok = next_tok_idx_epd[:, None] >= 0
            next_mask_a = next_valid_tok & (offs_m[None, :] < hidden_size)
            next_mask_b = next_mask_k_2d & (offs_n[None, :] < intermediate_size) & next_valid_tok

            a_next = tl.load(next_toks_sfd_ptrs, mask=next_mask_a, other=0.0)
            b_next = tl.load(next_toks_epd_ptrs, mask=next_mask_b, other=0.0)

            if hit:
                accumulator = tl.dot(a.trans(1, 0), b, accumulator)

            a = a_next
            b = b_next
            hit = next_hit

        # 处理最后一块
        if hit:
            accumulator = tl.dot(a.trans(1, 0), b, accumulator)

    c = accumulator.to(grad_w.dtype.element_ty)

    grad_w_ptrs = grad_w + pid_exp * grad_w_stride_0 + \
        offs_m[:, None] * grad_w_stride_1 + \
            offs_n[None, :] * grad_w_stride_2
    mask_write = (offs_m[:, None] < hidden_size) & \
        (offs_n[None, :] < intermediate_size)

    tl.store(grad_w_ptrs, c, mask=mask_write)



def bwd_down_w_sm120(
    grad_w: torch.Tensor, # bf16, (num_local_experts, hidden_size, intermediate_size)
    grad_y: torch.Tensor, # bf16, (num_tokens_sfd, hidden_size)
    grad_x: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
    mapping_2d: torch.Tensor, # int32, (num_tokens_sfd, num_local_experts)
    expert_rows: torch.Tensor = None,  # int32 [num_local_experts, 2]:
                                       # this expert's [start, end) rows
):
    assert_is_tensor(grad_w, 3)
    assert_is_tensor(grad_y, 2)
    assert_is_tensor(grad_x, 2)
    assert_is_tensor(mapping_2d, 2)
    
    assert grad_w.dtype == torch.bfloat16
    assert grad_y.dtype == torch.bfloat16
    assert grad_x.dtype == torch.bfloat16
    assert mapping_2d.dtype == torch.int32

    num_local_experts, hidden_size, intermediate_size = grad_w.shape
    num_tokens_sfd = grad_y.shape[0]
    num_tokens_epd = grad_x.shape[0]
    assert num_tokens_sfd == mapping_2d.shape[0]
    assert hidden_size == grad_y.shape[1]
    assert intermediate_size == grad_x.shape[1]

    grid = lambda meta: (
        num_local_experts,
        triton.cdiv(hidden_size, meta['BLOCK_SIZE_M']),
        triton.cdiv(intermediate_size, meta['BLOCK_SIZE_N']),
    )

    bwd_down_w_sm120_kernel[grid](
        grad_w,
        grad_y,
        grad_x,
        mapping_2d,
        num_tokens_epd, num_tokens_sfd, 
        num_local_experts, hidden_size, intermediate_size,
        grad_w.stride(0), grad_w.stride(1), grad_w.stride(2),
        grad_y.stride(0), grad_y.stride(1),
        grad_x.stride(0), grad_x.stride(1),
        mapping_2d.stride(0), mapping_2d.stride(1),
        expert_rows if expert_rows is not None else mapping_2d,
        HAS_RANGE=expert_rows is not None,
    )


@triton.autotune(
    configs=[
        triton.Config({
            "BLOCK_SIZE_M": TritonConfig.BLOCK_M,
            "BLOCK_SIZE_N": TritonConfig.BLOCK_N,
            "BLOCK_SIZE_K": TritonConfig.BLOCK_K,
        }, num_stages=TritonConfig.NUM_STAGES, 
           num_warps=TritonConfig.NUM_WARPS),
    ],
    key=["num_tokens_epd", "num_tokens_sfd", 
         "num_local_experts", "hidden_size", "intermediate_size"],
)
@triton.jit
def bwd_down_w_fused_silu_up_sm120_kernel(
    grad_w,
    grad_y,
    silu_x,
    up_x,
    mapping_2d,
    num_tokens_epd, num_tokens_sfd,
    num_local_experts, hidden_size, intermediate_size,
    grad_w_stride_0, grad_w_stride_1, grad_w_stride_2,
    grad_y_stride_0, grad_y_stride_1,
    silu_x_stride_0, silu_x_stride_1,
    up_x_stride_0, up_x_stride_1,
    mapping_2d_stride_0, mapping_2d_stride_1,
    expert_rows,
    HAS_RANGE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):

    pid_exp = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    num_pid_m = tl.num_programs(1)
    num_pid_n = tl.num_programs(2)

    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, 16)

    offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M))
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # This kernel reduces over tokens, so its K-loop length is the row
    # count. With rows grouped by expert, expert `pid_exp` owns one
    # contiguous range; scanning only that range is what makes the
    # reduction O(routed pairs). Masking the loads and skipping the
    # `tl.dot` removes the arithmetic but not the loop trips.
    k_lo = 0
    num_tiles_k = tl.cdiv(num_tokens_sfd, BLOCK_SIZE_K)
    if HAS_RANGE:
        k_lo = tl.load(expert_rows + pid_exp * 2) // BLOCK_SIZE_K
        num_tiles_k = tl.cdiv(tl.load(expert_rows + pid_exp * 2 + 1), BLOCK_SIZE_K)
    if num_tiles_k > k_lo:
        k = k_lo
        offs_k_1d = offs_k[:] + k * BLOCK_SIZE_K
        offs_k_2d = offs_k[:, None] + k * BLOCK_SIZE_K
        mask_k_1d = offs_k_1d < num_tokens_sfd
        mask_k_2d = offs_k_2d < num_tokens_sfd

        tok_idx_ptrs = mapping_2d + \
            offs_k_1d * mapping_2d_stride_0 + \
                pid_exp * mapping_2d_stride_1

        tok_idx_epd = tl.load(tok_idx_ptrs,
            mask=mask_k_1d, other=-1)
        # This kernel reduces over tokens, so a K-tile holding none of this
        # expert's tokens contributes an all-zero `a`. Skipping its `tl.dot`
        # costs a comparison; with the rows grouped by expert (EPD order) that
        # is almost every tile.
        hit = tl.max(tok_idx_epd) >= 0

        silu_epd_ptrs = silu_x + \
            tok_idx_epd[:, None] * silu_x_stride_0 + \
                offs_n[None, :] * silu_x_stride_1
        up_epd_ptrs = up_x + \
            tok_idx_epd[:, None] * up_x_stride_0 + \
                offs_n[None, :] * up_x_stride_1
        toks_sfd_ptrs = grad_y + \
            offs_k_2d * grad_y_stride_0 + \
                offs_m[None, :] * grad_y_stride_1

        valid_tok = tok_idx_epd[:, None] >= 0
        mask_a = valid_tok & (offs_m[None, :] < hidden_size)
        mask_b = mask_k_2d & (offs_n[None, :] < intermediate_size) & valid_tok

        a = tl.load(toks_sfd_ptrs, mask=mask_a, other=0.0)
        silu_b = tl.load(silu_epd_ptrs, mask=mask_b, other=0.0)
        up_b = tl.load(up_epd_ptrs, mask=mask_b, other=0.0)
        b = silu_b * up_b

        for k in range(k_lo + 1, num_tiles_k):
            next_offs_k_1d = offs_k[:] + k * BLOCK_SIZE_K
            next_offs_k_2d = offs_k[:, None] + k * BLOCK_SIZE_K
            next_mask_k_1d = next_offs_k_1d < num_tokens_sfd
            next_mask_k_2d = next_offs_k_2d < num_tokens_sfd

            next_tok_idx_ptrs = mapping_2d + \
                next_offs_k_1d * mapping_2d_stride_0 + \
                    pid_exp * mapping_2d_stride_1

            next_tok_idx_epd = tl.load(next_tok_idx_ptrs,
                mask=next_mask_k_1d, other=-1)
            next_hit = tl.max(next_tok_idx_epd) >= 0

            next_silu_epd_ptrs = silu_x + \
                next_tok_idx_epd[:, None] * silu_x_stride_0 + \
                    offs_n[None, :] * silu_x_stride_1
            next_up_epd_ptrs = up_x + \
                next_tok_idx_epd[:, None] * up_x_stride_0 + \
                    offs_n[None, :] * up_x_stride_1
            next_toks_sfd_ptrs = grad_y + \
                next_offs_k_2d * grad_y_stride_0 + \
                    offs_m[None, :] * grad_y_stride_1

            next_valid_tok = next_tok_idx_epd[:, None] >= 0
            next_mask_a = next_valid_tok & (offs_m[None, :] < hidden_size)
            next_mask_b = next_mask_k_2d & (offs_n[None, :] < intermediate_size) & next_valid_tok

            a_next = tl.load(next_toks_sfd_ptrs, mask=next_mask_a, other=0.0)
            silu_bn = tl.load(next_silu_epd_ptrs, mask=next_mask_b, other=0.0)
            up_bn = tl.load(next_up_epd_ptrs, mask=next_mask_b, other=0.0)
            b_next = silu_bn * up_bn

            if hit:
                accumulator = tl.dot(a.trans(1, 0), b, accumulator)

            a = a_next
            b = b_next
            hit = next_hit

        if hit:
            accumulator = tl.dot(a.trans(1, 0), b, accumulator)

    c = accumulator.to(grad_w.dtype.element_ty)

    grad_w_ptrs = grad_w + pid_exp * grad_w_stride_0 + \
        offs_m[:, None] * grad_w_stride_1 + \
            offs_n[None, :] * grad_w_stride_2
    mask_write = (offs_m[:, None] < hidden_size) & \
        (offs_n[None, :] < intermediate_size)

    tl.store(grad_w_ptrs, c, mask=mask_write)


def bwd_down_w_fused_silu_up_sm120(
    grad_w: torch.Tensor,
    grad_y: torch.Tensor,
    silu_x: torch.Tensor,
    up_x: torch.Tensor,
    mapping_2d: torch.Tensor,
    expert_rows: torch.Tensor = None,  # int32 [num_local_experts, 2]:
                                       # this expert's [start, end) rows
):
    assert_is_tensor(grad_w, 3)
    assert_is_tensor(grad_y, 2)
    assert_is_tensor(silu_x, 2)
    assert_is_tensor(up_x, 2)
    assert_is_tensor(mapping_2d, 2)
    
    assert grad_w.dtype == torch.bfloat16
    assert grad_y.dtype == torch.bfloat16
    assert silu_x.dtype == torch.bfloat16
    assert up_x.dtype == torch.bfloat16
    assert mapping_2d.dtype == torch.int32

    num_local_experts, hidden_size, intermediate_size = grad_w.shape
    num_tokens_sfd = grad_y.shape[0]
    num_tokens_epd = silu_x.shape[0]
    assert silu_x.shape == up_x.shape
    assert num_tokens_sfd == mapping_2d.shape[0]
    assert hidden_size == grad_y.shape[1]
    assert intermediate_size == silu_x.shape[1]

    grid = lambda meta: (
        num_local_experts,
        triton.cdiv(hidden_size, meta['BLOCK_SIZE_M']),
        triton.cdiv(intermediate_size, meta['BLOCK_SIZE_N']),
    )

    bwd_down_w_fused_silu_up_sm120_kernel[grid](
        grad_w,
        grad_y,
        silu_x,
        up_x,
        mapping_2d,
        num_tokens_epd, num_tokens_sfd,
        num_local_experts, hidden_size, intermediate_size,
        grad_w.stride(0), grad_w.stride(1), grad_w.stride(2),
        grad_y.stride(0), grad_y.stride(1),
        silu_x.stride(0), silu_x.stride(1),
        up_x.stride(0), up_x.stride(1),
        mapping_2d.stride(0), mapping_2d.stride(1),
        expert_rows if expert_rows is not None else mapping_2d,
        HAS_RANGE=expert_rows is not None,
    )


@triton.autotune(
    configs=[
        triton.Config({
            "BLOCK_SIZE_M": TritonConfig.BLOCK_M,
            "BLOCK_SIZE_N": TritonConfig.BLOCK_N,
            "BLOCK_SIZE_K": TritonConfig.BLOCK_K,
        }, num_stages=TritonConfig.NUM_STAGES, 
           num_warps=TritonConfig.NUM_WARPS),
    ],
    key=["num_tokens_epd", "num_tokens_sfd", 
         "num_local_experts", "hidden_size", "intermediate_size"],
)
@triton.jit
def bwd_down_x_sm120_kernel(
    grad_x: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
    grad_y: torch.Tensor, # bf16, (num_tokens_sfd, hidden_size)
    down_weights: torch.Tensor, # bf16, (num_local_experts, hidden_size, intermediate_size)
    mapping_2d: torch.Tensor, # int32, (num_tokens_sfd, num_local_experts)
    num_tokens_epd, num_tokens_sfd, 
    num_local_experts, hidden_size, intermediate_size,
    grad_x_stride_0, grad_x_stride_1,
    grad_y_stride_0, grad_y_stride_1,
    down_weights_stride_0, down_weights_stride_1, down_weights_stride_2,
    mapping_2d_stride_0, mapping_2d_stride_1,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):

    pid_exp = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    num_pid_exp = tl.num_programs(0)
    num_pid_m = tl.num_programs(1)
    num_pid_n = tl.num_programs(2)

    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, 16)

    offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M))
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N))
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    tok_idx_ptrs = mapping_2d + offs_m[:] * mapping_2d_stride_0 + pid_exp * mapping_2d_stride_1
    tok_idx_epd = tl.load(tok_idx_ptrs, mask=offs_m[:] < num_tokens_sfd, other=-1)

    # Skip a tile that holds no token for this expert. The grid is dense over
    # (expert, token block); with tokens in SFD order every block holds a few of
    # every expert's tokens, so this never fires. Order the rows by expert (the
    # EPD layout the inference path already uses) and it skips everything but
    # `ceil(count_e / BLOCK_M)` blocks per expert -- which is the difference
    # between O(num_local_experts * num_tokens) and O(routed pairs).
    if tl.max(tok_idx_epd) < 0:
        return
    
    toks_sfd_ptrs = grad_y + offs_m[:, None] * grad_y_stride_0 + \
        offs_k[None, :] * grad_y_stride_1
    w_ptrs = down_weights + pid_exp * down_weights_stride_0 + \
        offs_k[:, None] * down_weights_stride_1 + \
            offs_n[None, :] * down_weights_stride_2

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    num_tiles_k = tl.cdiv(hidden_size, BLOCK_SIZE_K)
    if num_tiles_k > 0:
        # 预取第 0 块
        k = 0
        mask_tok_sfd = (offs_m[:, None] < num_tokens_sfd) & \
            (offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K)
        mask_w = (offs_k[:, None] < hidden_size - k * BLOCK_SIZE_K) & \
            (offs_n[None, :] < intermediate_size)
        
        a = tl.load(toks_sfd_ptrs, mask=mask_tok_sfd, other=0.0)
        b = tl.load(w_ptrs, mask=mask_w, other=0.0)

        for k in range(1, num_tiles_k):
            next_toks_sfd_ptrs = toks_sfd_ptrs + BLOCK_SIZE_K * grad_y_stride_1
            next_w_ptrs = w_ptrs + BLOCK_SIZE_K * down_weights_stride_1

            next_mask_tok_sfd = (offs_m[:, None] < num_tokens_sfd) & \
                (offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K)
            next_mask_w = (offs_k[:, None] < hidden_size - k * BLOCK_SIZE_K) & \
                (offs_n[None, :] < intermediate_size)

            a_next = tl.load(next_toks_sfd_ptrs, mask=next_mask_tok_sfd, other=0.0)
            b_next = tl.load(next_w_ptrs, mask=next_mask_w, other=0.0)

            accumulator = tl.dot(a, b, accumulator)

            toks_sfd_ptrs = next_toks_sfd_ptrs
            w_ptrs = next_w_ptrs
            a = a_next
            b = b_next

        # 处理最后一块
        accumulator = tl.dot(a, b, accumulator)

    c = accumulator.to(grad_x.dtype.element_ty)

    grad_x_ptrs = grad_x + tok_idx_epd[:, None] * grad_x_stride_0 + offs_n[None, :] * grad_x_stride_1
    mask_write = (tok_idx_epd[:, None] >= 0) & (offs_n[None, :] < intermediate_size)

    tl.store(grad_x_ptrs, c, mask=mask_write)


def bwd_down_x_sm120(
    grad_x: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
    grad_y: torch.Tensor, # bf16, (num_tokens_sfd, hidden_size)
    down_weights: torch.Tensor, # bf16, (num_local_experts, hidden_size, intermediate_size)
    mapping_2d: torch.Tensor, # int32, (num_tokens_sfd, num_local_experts)
):

    assert_is_tensor(grad_x, 2)
    assert_is_tensor(grad_y, 2)
    assert_is_tensor(down_weights, 3)
    assert_is_tensor(mapping_2d, 2)

    assert grad_x.dtype == torch.bfloat16
    assert grad_y.dtype == torch.bfloat16
    assert down_weights.dtype == torch.bfloat16
    assert mapping_2d.dtype == torch.int32

    num_tokens_epd, intermediate_size = grad_x.shape
    num_tokens_sfd, hidden_size = grad_y.shape
    num_local_experts = down_weights.shape[0]
    assert num_tokens_sfd == mapping_2d.shape[0]
    assert intermediate_size == grad_x.shape[1]
    assert hidden_size == down_weights.shape[1]
    assert intermediate_size == down_weights.shape[2]

    grid = lambda meta: (
        num_local_experts,
        triton.cdiv(num_tokens_sfd, meta['BLOCK_SIZE_M']),
        triton.cdiv(intermediate_size, meta['BLOCK_SIZE_N']),
    )

    bwd_down_x_sm120_kernel[grid](
        grad_x,
        grad_y,
        down_weights,
        mapping_2d,
        num_tokens_epd, num_tokens_sfd, 
        num_local_experts, hidden_size, intermediate_size,
        grad_x.stride(0), grad_x.stride(1),
        grad_y.stride(0), grad_y.stride(1),
        down_weights.stride(0), down_weights.stride(1), down_weights.stride(2),
        mapping_2d.stride(0), mapping_2d.stride(1),
    )