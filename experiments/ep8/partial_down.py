import torch, triton
import triton.language as tl
from hexa_moe.backend.kernels_infer_compute import TritonConfig, assert_is_tensor, BLOCK_SIZE_FIXED


@triton.autotune(
    configs=[
        triton.Config(
            {
                "BLOCK_SIZE_M": TritonConfig.BLOCK_M,
                "BLOCK_SIZE_N": TritonConfig.BLOCK_N,
                "BLOCK_SIZE_K": TritonConfig.BLOCK_K,
            },
            num_stages=TritonConfig.NUM_STAGES,
            num_warps=TritonConfig.NUM_WARPS,
        ),
    ],
    key=["num_tiles", "hidden_size"],
    reset_to_zero=["y"],
)
@triton.jit
def infer_down_partial_kernel(
    y,  # [num_tokens_sfd, hidden_size]
    x,  # [num_tokens_epd, moe_intermediate_size]
    w,  # [num_local_experts, hidden_size, moe_intermediate_size]
    mapping_tiles,  # [num_tiles, 1 + 2 * BLOCK_SIZE_FIXED]
    num_tiles,
    hidden_size,
    moe_intermediate_size,
    num_tokens_sfd,
    num_tokens_epd,
    num_local_experts,
    y_stride_0,
    y_stride_1,
    x_stride_0,
    x_stride_1,
    w_stride_0,
    w_stride_1,
    w_stride_2,
    mapping_tiles_stride_0,
    mapping_tiles_stride_1,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, 16)

    offs_block_m = tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    exp_idx = tl.load(mapping_tiles + pid_m * mapping_tiles_stride_0)

    sfd_indices = tl.load(
        mapping_tiles + pid_m * mapping_tiles_stride_0 + (1 + offs_block_m) * mapping_tiles_stride_1
    )
    epd_indices = tl.load(
        mapping_tiles
        + pid_m * mapping_tiles_stride_0
        + (1 + BLOCK_SIZE_M + offs_block_m) * mapping_tiles_stride_1
    )

    exp_ok = (exp_idx >= 0) & (exp_idx < num_local_experts)
    safe_exp = tl.where(exp_ok, exp_idx, 0)
    safe_epd = tl.where((epd_indices >= 0) & (epd_indices < num_tokens_epd), epd_indices, 0)

    toks_epd_ptrs = x + safe_epd[:, None] * x_stride_0 + offs_k[None, :] * x_stride_1
    w_ptrs = w + safe_exp * w_stride_0 + offs_n[:, None] * w_stride_1 + offs_k[None, :] * w_stride_2

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    mask_m = (epd_indices[:, None] >= 0) & (epd_indices[:, None] < num_tokens_epd) & exp_ok
    mask_n = offs_n[:, None] < hidden_size
    mask_k = offs_k[None, :] < moe_intermediate_size
    mask_w_base = mask_n & exp_ok
    for k in range(0, tl.cdiv(moe_intermediate_size, BLOCK_SIZE_K) - 1):
        a_tile = tl.load(toks_epd_ptrs, mask=mask_m & mask_k, other=0.0)
        b_tile = tl.load(w_ptrs, mask=mask_w_base & mask_k, other=0.0)

        accumulator = tl.dot(a_tile, b_tile.trans(1, 0), accumulator)

        toks_epd_ptrs = toks_epd_ptrs + BLOCK_SIZE_K * x_stride_1
        w_ptrs = w_ptrs + BLOCK_SIZE_K * w_stride_2

    mask_k = (
        offs_k[None, :]
        < moe_intermediate_size - (tl.cdiv(moe_intermediate_size, BLOCK_SIZE_K) - 1) * BLOCK_SIZE_K
    )
    a_tile = tl.load(toks_epd_ptrs, mask=mask_m & mask_k, other=0.0)
    b_tile = tl.load(w_ptrs, mask=mask_w_base & mask_k, other=0.0)

    accumulator = tl.dot(a_tile, b_tile.trans(1, 0), accumulator)

    safe_sfd = tl.where((sfd_indices >= 0) & (sfd_indices < num_tokens_sfd), sfd_indices, 0)
    toks_sfd_ptrs = y + safe_epd[:, None] * y_stride_0 + offs_n[None, :] * y_stride_1
    # Must gate on sfd_indices: atomic_add uses sfd row; old mask only checked epd (wrong).
    mask_write = (
        (sfd_indices[:, None] >= 0)
        & (sfd_indices[:, None] < num_tokens_sfd)
        & (epd_indices[:, None] >= 0)
        & (epd_indices[:, None] < num_tokens_epd)
        & (offs_n[None, :] < hidden_size)
        & exp_ok
    )

    tl.store(toks_sfd_ptrs, accumulator.to(y.dtype.element_ty), mask=mask_write)


def infer_down_partial(
    y: torch.Tensor,  # [num_tokens_sfd, hidden_size]
    x: torch.Tensor,  # [num_tokens_epd, moe_intermediate_size]
    w: torch.Tensor,  # [num_local_experts, hidden_size, moe_intermediate_size]
    mapping_tiles: torch.Tensor,  # [num_tiles, 1 + 2 * BLOCK_SIZE_FIXED]
    num_tokens_sfd: int,
):
    assert_is_tensor(y, 2)
    assert_is_tensor(x, 2)
    assert_is_tensor(w, 3)
    assert_is_tensor(mapping_tiles, 2)

    assert y.dtype == torch.bfloat16
    assert x.dtype == torch.bfloat16
    assert w.dtype == torch.bfloat16
    assert mapping_tiles.dtype == torch.int64

    num_tiles = mapping_tiles.shape[0]
    _, hidden_size = y.shape
    _, moe_intermediate_size = x.shape

    assert mapping_tiles.shape[1] == 1 + 2 * BLOCK_SIZE_FIXED
    assert w.shape[1] == hidden_size
    assert w.shape[2] == moe_intermediate_size

    grid = lambda meta: (
        num_tiles,
        triton.cdiv(hidden_size, meta["BLOCK_SIZE_N"]),
    )

    infer_down_partial_kernel[grid](
        y,
        x,
        w,
        mapping_tiles,
        num_tiles,
        hidden_size,
        moe_intermediate_size,
        num_tokens_sfd,
        x.shape[0],
        w.shape[0],
        y.stride(0),
        y.stride(1),
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        w.stride(2),
        mapping_tiles.stride(0),
        mapping_tiles.stride(1),
    )
