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
def fwd_gate_up_sm120_kernel(
    y, #[num_tokens_epd, output_hidden_size]
    x, #[num_tokens_sfd, input_hidden_size]
    w, #[num_local_experts, output_hidden_size, input_hidden_size]
    mapping_2d, #[num_tokens_sfd, num_local_experts]
    num_tokens_epd, num_tokens_sfd, 
    num_local_experts, output_hidden_size, input_hidden_size,
    y_stride_0, y_stride_1,
    x_stride_0, x_stride_1,
    w_stride_0, w_stride_1, w_stride_2,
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

    toks_sfd_ptrs = x + offs_m[:, None] * x_stride_0 + offs_k[None, :] * x_stride_1
    w_ptrs = w + pid_exp * w_stride_0 + offs_n[:, None] * w_stride_1 + offs_k[None, :] * w_stride_2

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    num_tiles_k = tl.cdiv(input_hidden_size, BLOCK_SIZE_K)
    if num_tiles_k > 0:
        # 预取第 0 块
        k = 0
        mask_tok_sfd = (offs_m[:, None] < num_tokens_sfd) & \
            (offs_k[None, :] < input_hidden_size - k * BLOCK_SIZE_K)
        mask_w = (offs_n[:, None] < output_hidden_size) & \
            (offs_k[None, :] < input_hidden_size - k * BLOCK_SIZE_K)
        a = tl.load(toks_sfd_ptrs, mask=mask_tok_sfd, other=0.0)
        b = tl.load(w_ptrs, mask=mask_w, other=0.0)

        # 双缓冲 K-loop：load 下一块的同时对当前块做 tl.dot
        for k in range(1, num_tiles_k):
            next_toks_sfd_ptrs = toks_sfd_ptrs + BLOCK_SIZE_K * x_stride_1
            next_w_ptrs = w_ptrs + BLOCK_SIZE_K * w_stride_2

            next_mask_tok_sfd = (offs_m[:, None] < num_tokens_sfd) & \
                (offs_k[None, :] < input_hidden_size - k * BLOCK_SIZE_K)
            next_mask_w = (offs_n[:, None] < output_hidden_size) & \
                (offs_k[None, :] < input_hidden_size - k * BLOCK_SIZE_K)

            a_next = tl.load(next_toks_sfd_ptrs, mask=next_mask_tok_sfd, other=0.0)
            b_next = tl.load(next_w_ptrs, mask=next_mask_w, other=0.0)

            accumulator = tl.dot(a, b.trans(1, 0), accumulator)

            toks_sfd_ptrs = next_toks_sfd_ptrs
            w_ptrs = next_w_ptrs
            a = a_next
            b = b_next

        # 处理最后一块
        accumulator = tl.dot(a, b.trans(1, 0), accumulator)

    c = accumulator.to(y.dtype.element_ty)

    toks_epd_ptrs = y + tok_idx_epd[:, None] * y_stride_0 + offs_n[None, :] * y_stride_1
    mask_write = (tok_idx_epd[:, None] >= 0) & (offs_n[None, :] < output_hidden_size)

    tl.store(toks_epd_ptrs, c, mask=mask_write)


def fwd_gate_up_sm120(
    y: torch.Tensor, # [num_tokens_epd, output_hidden_size]
    x: torch.Tensor, # [num_tokens_sfd, input_hidden_size]
    w: torch.Tensor, # [num_local_experts, output_hidden_size, input_hidden_size]
    mapping_2d: torch.Tensor # [num_tokens_sfd, num_local_experts]
):
    assert_is_tensor(y, 2)
    assert_is_tensor(x, 2)
    assert_is_tensor(w, 3)
    assert_is_tensor(mapping_2d, 2)

    assert y.dtype == torch.bfloat16
    assert x.dtype == torch.bfloat16
    assert w.dtype == torch.bfloat16
    assert mapping_2d.dtype == torch.int32

    num_tokens_epd = y.shape[0]
    num_tokens_sfd = x.shape[0]
    num_local_experts, output_hidden_size, input_hidden_size = w.shape

    assert y.shape == (num_tokens_epd, output_hidden_size)
    assert x.shape == (num_tokens_sfd, input_hidden_size)
    assert mapping_2d.shape == (num_tokens_sfd, num_local_experts)

    grid = lambda meta: (
        num_local_experts,
        triton.cdiv(num_tokens_sfd, meta['BLOCK_SIZE_M']),
        triton.cdiv(output_hidden_size, meta['BLOCK_SIZE_N']),
    )

    fwd_gate_up_sm120_kernel[grid](
        y, x, w, mapping_2d,
        num_tokens_epd, num_tokens_sfd, 
        num_local_experts, output_hidden_size, input_hidden_size,
        y.stride(0), y.stride(1),
        x.stride(0), x.stride(1),
        w.stride(0), w.stride(1), w.stride(2),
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
         "num_local_experts", "output_hidden_size", "input_hidden_size"],
)
@triton.jit
def fwd_down_sm120_kernel(
    y, #[num_tokens_sfd, output_hidden_size]
    x, #[num_tokens_epd, input_hidden_size]
    w, #[num_local_experts, output_hidden_size, input_hidden_size]
    mapping_2d, #[num_tokens_sfd, num_local_experts]
    num_tokens_epd, num_tokens_sfd, 
    num_local_experts, output_hidden_size, input_hidden_size,
    y_stride_0, y_stride_1,
    x_stride_0, x_stride_1,
    w_stride_0, w_stride_1, w_stride_2,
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

    toks_epd_ptrs = x + tok_idx_epd[:, None] * x_stride_0 + offs_k[None, :] * x_stride_1
    w_ptrs = w + pid_exp * w_stride_0 + offs_n[:, None] * w_stride_1 + offs_k[None, :] * w_stride_2

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    num_tiles_k = tl.cdiv(input_hidden_size, BLOCK_SIZE_K)
    if num_tiles_k > 0:
        # 预取第 0 块
        k = 0
        mask_tok_epd = (tok_idx_epd[:, None] >= 0) & \
            (offs_k[None, :] < input_hidden_size - k * BLOCK_SIZE_K)
        mask_w = (offs_n[:, None] < output_hidden_size) & \
            (offs_k[None, :] < input_hidden_size - k * BLOCK_SIZE_K)

        a = tl.load(toks_epd_ptrs, mask=mask_tok_epd, other=0.0)
        b = tl.load(w_ptrs, mask=mask_w, other=0.0)

        # 双缓冲 K-loop：load 下一块的同时对当前块做 tl.dot
        for k in range(1, num_tiles_k):
            next_toks_epd_ptrs = toks_epd_ptrs + BLOCK_SIZE_K * x_stride_1
            next_w_ptrs = w_ptrs + BLOCK_SIZE_K * w_stride_2

            next_mask_tok_epd = (tok_idx_epd[:, None] >= 0) & \
                (offs_k[None, :] < input_hidden_size - k * BLOCK_SIZE_K)
            next_mask_w = (offs_n[:, None] < output_hidden_size) & \
                (offs_k[None, :] < input_hidden_size - k * BLOCK_SIZE_K)

            a_next = tl.load(next_toks_epd_ptrs, mask=next_mask_tok_epd, other=0.0)
            b_next = tl.load(next_w_ptrs, mask=next_mask_w, other=0.0)

            accumulator = tl.dot(a, b.trans(1, 0), accumulator)

            toks_epd_ptrs = next_toks_epd_ptrs
            w_ptrs = next_w_ptrs
            a = a_next
            b = b_next

        # 处理最后一块
        accumulator = tl.dot(a, b.trans(1, 0), accumulator)

    c = accumulator.to(y.dtype.element_ty)

    toks_sfd_ptrs = y + offs_m[:, None] * y_stride_0 + offs_n[None, :] * y_stride_1
    mask_write = (tok_idx_epd[:, None] >= 0) & (offs_n[None, :] < output_hidden_size)

    tl.atomic_add(toks_sfd_ptrs, c, mask=mask_write)


def fwd_down_sm120(
    y: torch.Tensor, # [num_tokens_sfd, output_hidden_size]
    x: torch.Tensor, # [num_tokens_epd, input_hidden_size]
    w: torch.Tensor, # [num_local_experts, output_hidden_size, input_hidden_size]
    mapping_2d: torch.Tensor # [num_tokens_sfd, num_local_experts]
):
    assert_is_tensor(y, 2)
    assert_is_tensor(x, 2)
    assert_is_tensor(w, 3)
    assert_is_tensor(mapping_2d, 2)

    assert y.dtype == torch.bfloat16
    assert x.dtype == torch.bfloat16
    assert w.dtype == torch.bfloat16
    assert mapping_2d.dtype == torch.int32

    num_tokens_sfd, output_hidden_size = y.shape
    num_tokens_epd, input_hidden_size = x.shape
    num_local_experts = w.shape[0]

    assert mapping_2d.shape[0] == num_tokens_sfd and \
        mapping_2d.shape[1] == num_local_experts and \
        w.shape[1] == output_hidden_size and \
        w.shape[2] == input_hidden_size

    grid = lambda meta: (
        num_local_experts,
        triton.cdiv(num_tokens_sfd, meta['BLOCK_SIZE_M']),
        triton.cdiv(output_hidden_size, meta['BLOCK_SIZE_N']),
    )

    fwd_down_sm120_kernel[grid](
        y, x, w, mapping_2d,
        num_tokens_epd, num_tokens_sfd, 
        num_local_experts, output_hidden_size, input_hidden_size,
        y.stride(0), y.stride(1),
        x.stride(0), x.stride(1),
        w.stride(0), w.stride(1), w.stride(2),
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
         "num_local_experts", "output_hidden_size", "input_hidden_size"],
)
@triton.jit
def fwd_down_fused_silu_up_sm120_kernel(
    y,
    silu_x,
    up_x,
    w,
    mapping_2d,
    num_tokens_epd, num_tokens_sfd,
    num_local_experts, output_hidden_size, input_hidden_size,
    y_stride_0, y_stride_1,
    silu_x_stride_0, silu_x_stride_1,
    up_x_stride_0, up_x_stride_1,
    w_stride_0, w_stride_1, w_stride_2,
    mapping_2d_stride_0, mapping_2d_stride_1,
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

    silu_epd_ptrs = silu_x + tok_idx_epd[:, None] * silu_x_stride_0 + offs_k[None, :] * silu_x_stride_1
    up_epd_ptrs = up_x + tok_idx_epd[:, None] * up_x_stride_0 + offs_k[None, :] * up_x_stride_1
    w_ptrs = w + pid_exp * w_stride_0 + offs_n[:, None] * w_stride_1 + offs_k[None, :] * w_stride_2

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    num_tiles_k = tl.cdiv(input_hidden_size, BLOCK_SIZE_K)
    if num_tiles_k > 0:
        k = 0
        mask_tok_epd = (tok_idx_epd[:, None] >= 0) & \
            (offs_k[None, :] < input_hidden_size - k * BLOCK_SIZE_K)
        mask_w = (offs_n[:, None] < output_hidden_size) & \
            (offs_k[None, :] < input_hidden_size - k * BLOCK_SIZE_K)

        silu_a = tl.load(silu_epd_ptrs, mask=mask_tok_epd, other=0.0)
        up_a = tl.load(up_epd_ptrs, mask=mask_tok_epd, other=0.0)
        a = silu_a * up_a
        b = tl.load(w_ptrs, mask=mask_w, other=0.0)

        for k in range(1, num_tiles_k):
            next_silu_epd_ptrs = silu_epd_ptrs + BLOCK_SIZE_K * silu_x_stride_1
            next_up_epd_ptrs = up_epd_ptrs + BLOCK_SIZE_K * up_x_stride_1
            next_w_ptrs = w_ptrs + BLOCK_SIZE_K * w_stride_2

            next_mask_tok_epd = (tok_idx_epd[:, None] >= 0) & \
                (offs_k[None, :] < input_hidden_size - k * BLOCK_SIZE_K)
            next_mask_w = (offs_n[:, None] < output_hidden_size) & \
                (offs_k[None, :] < input_hidden_size - k * BLOCK_SIZE_K)

            silu_next = tl.load(next_silu_epd_ptrs, mask=next_mask_tok_epd, other=0.0)
            up_next = tl.load(next_up_epd_ptrs, mask=next_mask_tok_epd, other=0.0)
            a_next = silu_next * up_next
            b_next = tl.load(next_w_ptrs, mask=next_mask_w, other=0.0)

            accumulator = tl.dot(a, b.trans(1, 0), accumulator)

            silu_epd_ptrs = next_silu_epd_ptrs
            up_epd_ptrs = next_up_epd_ptrs
            w_ptrs = next_w_ptrs
            a = a_next
            b = b_next

        accumulator = tl.dot(a, b.trans(1, 0), accumulator)

    c = accumulator.to(y.dtype.element_ty)

    toks_sfd_ptrs = y + offs_m[:, None] * y_stride_0 + offs_n[None, :] * y_stride_1
    mask_write = (tok_idx_epd[:, None] >= 0) & (offs_n[None, :] < output_hidden_size)

    tl.atomic_add(toks_sfd_ptrs, c, mask=mask_write)


def fwd_down_fused_silu_up_sm120(
    y: torch.Tensor,
    silu_x: torch.Tensor,
    up_x: torch.Tensor,
    w: torch.Tensor,
    mapping_2d: torch.Tensor,
):
    assert_is_tensor(y, 2)
    assert_is_tensor(silu_x, 2)
    assert_is_tensor(up_x, 2)
    assert_is_tensor(w, 3)
    assert_is_tensor(mapping_2d, 2)

    assert y.dtype == torch.bfloat16
    assert silu_x.dtype == torch.bfloat16
    assert up_x.dtype == torch.bfloat16
    assert w.dtype == torch.bfloat16
    assert mapping_2d.dtype == torch.int32

    num_tokens_sfd, output_hidden_size = y.shape
    num_tokens_epd, input_hidden_size = silu_x.shape
    num_tokens_epd_up, input_hidden_size_up = up_x.shape
    num_local_experts = w.shape[0]

    assert num_tokens_epd == num_tokens_epd_up and input_hidden_size == input_hidden_size_up
    assert mapping_2d.shape[0] == num_tokens_sfd and \
        mapping_2d.shape[1] == num_local_experts and \
        w.shape[1] == output_hidden_size and \
        w.shape[2] == input_hidden_size

    grid = lambda meta: (
        num_local_experts,
        triton.cdiv(num_tokens_sfd, meta['BLOCK_SIZE_M']),
        triton.cdiv(output_hidden_size, meta['BLOCK_SIZE_N']),
    )

    fwd_down_fused_silu_up_sm120_kernel[grid](
        y, silu_x, up_x, w, mapping_2d,
        num_tokens_epd, num_tokens_sfd,
        num_local_experts, output_hidden_size, input_hidden_size,
        y.stride(0), y.stride(1),
        silu_x.stride(0), silu_x.stride(1),
        up_x.stride(0), up_x.stride(1),
        w.stride(0), w.stride(1), w.stride(2),
        mapping_2d.stride(0), mapping_2d.stride(1),
    )