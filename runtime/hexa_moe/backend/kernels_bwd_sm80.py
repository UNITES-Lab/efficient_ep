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
         "num_local_experts", "intermediate_size", "hidden_size"],
)
@triton.jit
def bwd_gate_up_w_sm80_kernel(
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

    num_tiles_k = tl.cdiv(num_tokens_sfd, BLOCK_SIZE_K)
    if num_tiles_k > 0:
        # 预取第 0 块
        k = 0
        offs_k_1d = offs_k[:] + k * BLOCK_SIZE_K
        offs_k_2d = offs_k[:, None] + k * BLOCK_SIZE_K
        mask_k_1d = offs_k_1d < num_tokens_sfd
        mask_k_2d = offs_k_2d < num_tokens_sfd

        tok_idx_ptrs = mapping_2d + \
            offs_k_1d * mapping_2d_stride_0 + \
                pid_exp * mapping_2d_stride_1

        tok_idx_epd = tl.load(tok_idx_ptrs,
            mask=mask_k_1d, other=-1)

        toks_epd_ptrs = grad_y + \
            tok_idx_epd[:, None] * grad_y_stride_0 + \
                offs_m[None, :] * grad_y_stride_1
        toks_sfd_ptrs = grad_x + \
            offs_k_2d * grad_x_stride_0 + \
                offs_n[None, :] * grad_x_stride_1

        mask_a = (tok_idx_epd[:, None] >= 0) & \
            (offs_m[None, :] < intermediate_size)
        mask_b = mask_k_2d & \
            (offs_n[None, :] < hidden_size)

        a = tl.load(toks_epd_ptrs, mask=mask_a, other=0.0)
        b = tl.load(toks_sfd_ptrs, mask=mask_b, other=0.0)

        # 双缓冲 K-loop
        for k in range(1, num_tiles_k):
            next_offs_k_1d = offs_k[:] + k * BLOCK_SIZE_K
            next_offs_k_2d = offs_k[:, None] + k * BLOCK_SIZE_K
            next_mask_k_1d = next_offs_k_1d < num_tokens_sfd
            next_mask_k_2d = next_offs_k_2d < num_tokens_sfd

            next_tok_idx_ptrs = mapping_2d + \
                next_offs_k_1d * mapping_2d_stride_0 + \
                    pid_exp * mapping_2d_stride_1
            next_tok_idx_epd = tl.load(next_tok_idx_ptrs,
                mask=next_mask_k_1d, other=-1)

            next_toks_epd_ptrs = grad_y + \
                next_tok_idx_epd[:, None] * grad_y_stride_0 + \
                    offs_m[None, :] * grad_y_stride_1
            next_toks_sfd_ptrs = grad_x + \
                next_offs_k_2d * grad_x_stride_0 + \
                    offs_n[None, :] * grad_x_stride_1

            next_mask_a = (next_tok_idx_epd[:, None] >= 0) & \
                (offs_m[None, :] < intermediate_size)
            next_mask_b = next_mask_k_2d & \
                (offs_n[None, :] < hidden_size)

            a_next = tl.load(next_toks_epd_ptrs, mask=next_mask_a, other=0.0)
            b_next = tl.load(next_toks_sfd_ptrs, mask=next_mask_b, other=0.0)

            accumulator = tl.dot(a.trans(1, 0), b, accumulator)

            a = a_next
            b = b_next

        # 处理最后一块
        accumulator = tl.dot(a.trans(1, 0), b, accumulator)

    c = accumulator.to(grad_w.dtype.element_ty)

    grad_w_ptrs = grad_w + pid_exp * grad_w_stride_0 + \
        offs_m[:, None] * grad_w_stride_1 + \
            offs_n[None, :] * grad_w_stride_2
    mask_write = (offs_m[:, None] < intermediate_size) & \
        (offs_n[None, :] < hidden_size)

    tl.store(grad_w_ptrs, c, mask=mask_write)


def bwd_gate_up_w_sm80(
    grad_w: torch.Tensor, # bf16, (num_local_experts, intermediate_size, hidden_size)
    grad_y: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
    grad_x: torch.Tensor, # bf16, (num_tokens_sfd, hidden_size)
    mapping_2d: torch.Tensor, # int32, (num_tokens_sfd, num_local_experts)
):

    assert_is_tensor(grad_w, 3)
    assert_is_tensor(grad_y, 2)
    assert_is_tensor(grad_x, 2)
    assert_is_tensor(mapping_2d, 2)

    assert grad_w.dtype == torch.bfloat16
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
        num_local_experts,
        triton.cdiv(intermediate_size, meta['BLOCK_SIZE_M']),
        triton.cdiv(hidden_size, meta['BLOCK_SIZE_N']),
    )

    bwd_gate_up_w_sm80_kernel[grid](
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
def bwd_gate_up_x_sm80_kernel(
    grad_x: torch.Tensor, # fp32, (num_tokens_sfd, hidden_size)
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

    grad_x_ptrs = grad_x + offs_m[:, None] * grad_x_stride_0 + offs_n[None, :] * grad_x_stride_1
    mask_write = (tok_idx_epd[:, None] >= 0) & (offs_n[None, :] < hidden_size)

    tl.atomic_add(grad_x_ptrs, accumulator, mask=mask_write)


def bwd_gate_up_x_sm80(
    grad_x: torch.Tensor, # fp32, (num_tokens_sfd, hidden_size)
    grad_y: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
    gate_up_weights: torch.Tensor, # bf16, (num_local_experts, intermediate_size, hidden_size)
    mapping_2d: torch.Tensor, # int32, (num_tokens_sfd, num_local_experts)
):
    assert_is_tensor(grad_x, 2)
    assert_is_tensor(grad_y, 2)
    assert_is_tensor(gate_up_weights, 3)
    assert_is_tensor(mapping_2d, 2)

    assert grad_x.dtype == torch.float32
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

    bwd_gate_up_x_sm80_kernel[grid](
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
def bwd_down_w_sm80_kernel(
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

    num_tiles_k = tl.cdiv(num_tokens_sfd, BLOCK_SIZE_K)
    if num_tiles_k > 0:
        # 预取第 0 块
        k = 0
        offs_k_1d = offs_k[:] + k * BLOCK_SIZE_K
        offs_k_2d = offs_k[:, None] + k * BLOCK_SIZE_K
        mask_k_1d = offs_k_1d < num_tokens_sfd
        mask_k_2d = offs_k_2d < num_tokens_sfd

        tok_idx_ptrs = mapping_2d + \
            offs_k_1d * mapping_2d_stride_0 + \
                pid_exp * mapping_2d_stride_1

        tok_idx_epd = tl.load(tok_idx_ptrs,
            mask=mask_k_1d, other=-1)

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

        for k in range(1, num_tiles_k):
            next_offs_k_1d = offs_k[:] + k * BLOCK_SIZE_K
            next_offs_k_2d = offs_k[:, None] + k * BLOCK_SIZE_K
            next_mask_k_1d = next_offs_k_1d < num_tokens_sfd
            next_mask_k_2d = next_offs_k_2d < num_tokens_sfd

            next_tok_idx_ptrs = mapping_2d + \
                next_offs_k_1d * mapping_2d_stride_0 + \
                    pid_exp * mapping_2d_stride_1

            next_tok_idx_epd = tl.load(next_tok_idx_ptrs,
                mask=next_mask_k_1d, other=-1)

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

            accumulator = tl.dot(a.trans(1, 0), b, accumulator)

            a = a_next
            b = b_next

        # 处理最后一块
        accumulator = tl.dot(a.trans(1, 0), b, accumulator)

    c = accumulator.to(grad_w.dtype.element_ty)

    grad_w_ptrs = grad_w + pid_exp * grad_w_stride_0 + \
        offs_m[:, None] * grad_w_stride_1 + \
            offs_n[None, :] * grad_w_stride_2
    mask_write = (offs_m[:, None] < hidden_size) & \
        (offs_n[None, :] < intermediate_size)

    tl.store(grad_w_ptrs, c, mask=mask_write)



def bwd_down_w_sm80(
    grad_w: torch.Tensor, # bf16, (num_local_experts, hidden_size, intermediate_size)
    grad_y: torch.Tensor, # bf16, (num_tokens_sfd, hidden_size)
    grad_x: torch.Tensor, # bf16, (num_tokens_epd, intermediate_size)
    mapping_2d: torch.Tensor, # int32, (num_tokens_sfd, num_local_experts)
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

    bwd_down_w_sm80_kernel[grid](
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
def bwd_down_x_sm80_kernel(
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


def bwd_down_x_sm80(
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

    bwd_down_x_sm80_kernel[grid](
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