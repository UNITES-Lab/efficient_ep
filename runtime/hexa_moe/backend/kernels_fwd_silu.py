import torch
import triton
import triton.language as tl
from dataclasses import dataclass

@dataclass
class TritonConfig:
    BLOCK_M: int = 128
    BLOCK_N: int = 128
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
        }, num_stages=TritonConfig.NUM_STAGES, 
           num_warps=TritonConfig.NUM_WARPS),
    ],
    key=["num_tokens_epd", "intermediate_size", 
         "num_tokens_sfd", "num_local_experts"],
)
@triton.jit
def fwd_silu_kernel(
    y, #[num_tokens_epd, intermediate_size]
    x, #[num_tokens_epd, intermediate_size]
    mapping_2d_indices, #[num_tokens_sfd, num_local_experts]
    mapping_2d_weights, #[num_tokens_sfd, num_local_experts]
    num_tokens_epd, intermediate_size,
    num_tokens_sfd, num_local_experts,
    y_stride_0, y_stride_1,
    x_stride_0, x_stride_1,
    mapping_2d_indices_stride_0, mapping_2d_indices_stride_1,
    mapping_2d_weights_stride_0, mapping_2d_weights_stride_1,
    BLOCK_SIZE_M: tl.constexpr, 
    BLOCK_SIZE_N: tl.constexpr,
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

    tok_idx_ptrs = \
        mapping_2d_indices + offs_m[:] * mapping_2d_indices_stride_0 + pid_exp * mapping_2d_indices_stride_1
    tok_idx_epd = tl.load(tok_idx_ptrs, mask=offs_m[:] < num_tokens_sfd, other=-1)

    x_tile = tl.load(
        x + tok_idx_epd[:, None] * x_stride_0 + \
            offs_n[None, :] * x_stride_1, 
        mask=(tok_idx_epd[:, None] >= 0) & (offs_n[None, :] < intermediate_size), 
        other=0.0)
    w_tile = tl.load(
        mapping_2d_weights + offs_m[:] * mapping_2d_weights_stride_0 + \
            pid_exp * mapping_2d_weights_stride_1, 
        mask=offs_m[:] < num_tokens_sfd, 
        other=0.0)

    x_tile_f32 = x_tile.to(tl.float32)
    sigmoid_x = tl.sigmoid(x_tile_f32)
    y_tile = w_tile[:, None] * x_tile_f32 * sigmoid_x
    y_tile = y_tile.to(x.dtype.element_ty)

    tl.store(
        y + tok_idx_epd[:, None] * y_stride_0 + \
            offs_n[None, :] * y_stride_1, 
        y_tile, 
        mask=(tok_idx_epd[:, None] >= 0) & (offs_n[None, :] < intermediate_size))


def fwd_silu(
    y, #[num_tokens_epd, intermediate_size]
    x, #[num_tokens_epd, intermediate_size]
    mapping_2d_indices, #[num_tokens_sfd, num_local_experts]
    mapping_2d_weights, #[num_tokens_sfd, num_local_experts]
):
    assert_is_tensor(x, 2)
    assert_is_tensor(y, 2)
    assert_is_tensor(mapping_2d_indices, 2)
    assert_is_tensor(mapping_2d_weights, 2)

    assert x.dtype == torch.bfloat16
    assert y.dtype == torch.bfloat16
    assert mapping_2d_indices.dtype == torch.int32
    assert mapping_2d_weights.dtype == torch.bfloat16

    assert x.shape == y.shape
    assert mapping_2d_indices.shape == mapping_2d_weights.shape

    num_tokens_epd, intermediate_size = x.shape
    num_tokens_sfd, num_local_experts = mapping_2d_indices.shape

    grid = lambda meta: (
        num_local_experts,
        triton.cdiv(num_tokens_sfd, meta['BLOCK_SIZE_M']),
        triton.cdiv(intermediate_size, meta['BLOCK_SIZE_N']),
    )

    fwd_silu_kernel[grid](
        y, x, mapping_2d_indices, mapping_2d_weights,
        num_tokens_epd, intermediate_size,
        num_tokens_sfd, num_local_experts,
        y.stride(0), y.stride(1),
        x.stride(0), x.stride(1),
        mapping_2d_indices.stride(0), mapping_2d_indices.stride(1),
        mapping_2d_weights.stride(0), mapping_2d_weights.stride(1),
    )
