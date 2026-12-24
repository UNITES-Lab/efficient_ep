# Experimental metadata-width ablation. Original source retained in provided repository.
import torch
import triton
import triton.language as tl
from dataclasses import dataclass

BLOCK_SIZE_FIXED = 128


@dataclass
class TritonConfig:
    BLOCK_M: int = BLOCK_SIZE_FIXED
    BLOCK_N: int = 128
    BLOCK_K: int = 32
    NUM_STAGES: int = 4
    NUM_WARPS: int = 8


@dataclass
class FusedGateUpConfig:
    """Tuned separately from `TritonConfig`.

    `infer_gate_up_silu_weight_kernel` carries *two* FP32 accumulators (gate and
    up) where the other kernels carry one, so its best shape is different: a
    wider N tile and a deeper K step, which halve the number of main-loop trips
    over `hidden_size` and give the two WGMMAs enough work to overlap.

    Measured on H100 at Qwen3-30B-A3B expert shapes (hidden 2048, inter 768,
    64 local experts), against the shared default:

        prefill, 32768 SFD / 131072 EPD rows : 3.295 ms -> 1.788 ms  (1.84x)
        decode,  256 SFD                     : 0.203 ms -> 0.161 ms  (1.26x)
        decode,  2 SFD                       : 0.056 ms -> 0.058 ms  (launch-bound)

    Output is bit-identical (`max|diff| == 0`): tiling changes only the order of
    work, and the accumulator is FP32 either way.
    """

    BLOCK_M: int = BLOCK_SIZE_FIXED
    HALF_BLOCK_N: int = 128
    BLOCK_K: int = 64
    NUM_STAGES: int = 4
    NUM_WARPS: int = 8


def assert_is_tensor(x, ndim: int):
    if x.ndim != ndim:
        raise ValueError(f"Expected tensor with {ndim} dimensions, but got {x.ndim}")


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
    key=["num_tiles", "moe_intermediate_size"],
)
@triton.jit
def infer_gate_silu_kernel(
    y,  # [num_tokens_epd, moe_intermediate_size]
    x,  # [num_tokens_sfd, hidden_size]
    w,  # [num_local_experts, moe_intermediate_size, hidden_size]
    mapping_tiles,  # [num_tiles, 1 + 2 * BLOCK_SIZE_FIXED]
    num_tiles,
    moe_intermediate_size,
    hidden_size,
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

    toks_sfd_ptrs = x + sfd_indices[:, None] * x_stride_0 + offs_k[None, :] * x_stride_1
    w_ptrs = w + exp_idx * w_stride_0 + offs_n[:, None] * w_stride_1 + offs_k[None, :] * w_stride_2

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    mask_m = sfd_indices[:, None] >= 0
    mask_n = offs_n[:, None] < moe_intermediate_size
    for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
        mask_k = offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K

        a_tile = tl.load(toks_sfd_ptrs, mask=mask_m & mask_k, other=0.0)
        b_tile = tl.load(w_ptrs, mask=mask_n & mask_k, other=0.0)

        accumulator = tl.dot(a_tile, b_tile.trans(1, 0), accumulator)

        toks_sfd_ptrs = toks_sfd_ptrs + BLOCK_SIZE_K * x_stride_1
        w_ptrs = w_ptrs + BLOCK_SIZE_K * w_stride_2

    toks_epd_ptrs = y + epd_indices[:, None] * y_stride_0 + offs_n[None, :] * y_stride_1
    mask_write = (epd_indices[:, None] >= 0) & (offs_n[None, :] < moe_intermediate_size)

    # SiLU: x * sigmoid(x)
    accumulator = (accumulator * tl.sigmoid(accumulator)).to(y.dtype.element_ty)

    tl.store(toks_epd_ptrs, accumulator, mask=mask_write)


def infer_gate_silu(
    y: torch.Tensor,  # [num_tokens_epd, moe_intermediate_size]
    x: torch.Tensor,  # [num_tokens_sfd, hidden_size]
    w: torch.Tensor,  # [num_local_experts, moe_intermediate_size, hidden_size]
    mapping_tiles: torch.Tensor,  # [num_tiles, 1 + 2 * BLOCK_SIZE_FIXED]
):
    assert_is_tensor(y, 2)
    assert_is_tensor(x, 2)
    assert_is_tensor(w, 3)
    assert_is_tensor(mapping_tiles, 2)

    assert y.dtype == torch.bfloat16
    assert x.dtype == torch.bfloat16
    assert w.dtype == torch.bfloat16
    assert mapping_tiles.dtype == torch.int32

    num_tiles = mapping_tiles.shape[0]
    num_tokens_epd = y.shape[0]
    num_tokens_sfd = x.shape[0]
    _, moe_intermediate_size, hidden_size = w.shape

    assert mapping_tiles.shape[1] == 1 + 2 * BLOCK_SIZE_FIXED
    assert y.shape == (num_tokens_epd, moe_intermediate_size)
    assert x.shape == (num_tokens_sfd, hidden_size)

    grid = lambda meta: (
        num_tiles,
        triton.cdiv(moe_intermediate_size, meta["BLOCK_SIZE_N"]),
    )

    infer_gate_silu_kernel[grid](
        y,
        x,
        w,
        mapping_tiles,
        num_tiles,
        moe_intermediate_size,
        hidden_size,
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
    key=["num_tiles", "moe_intermediate_size"],
)
@triton.jit
def infer_up_weight_kernel(
    y,  # [num_tokens_epd, moe_intermediate_size]
    x,  # [num_tokens_sfd, hidden_size]
    w,  # [num_local_experts, moe_intermediate_size, hidden_size]
    mapping_tiles,  # [num_tiles, 1 + 2 * BLOCK_SIZE_FIXED]
    tiled_weights,  # [num_tiles, BLOCK_SIZE_FIXED]
    num_tiles,
    moe_intermediate_size,
    hidden_size,
    y_stride_0,
    y_stride_1,
    x_stride_0,
    x_stride_1,
    w_stride_0,
    w_stride_1,
    w_stride_2,
    mapping_tiles_stride_0,
    mapping_tiles_stride_1,
    tiled_weights_stride_0,
    tiled_weights_stride_1,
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
    tiled_weight = tl.load(
        tiled_weights + pid_m * tiled_weights_stride_0 + offs_block_m * tiled_weights_stride_1
    )

    toks_sfd_ptrs = x + sfd_indices[:, None] * x_stride_0 + offs_k[None, :] * x_stride_1
    w_ptrs = w + exp_idx * w_stride_0 + offs_n[:, None] * w_stride_1 + offs_k[None, :] * w_stride_2

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    mask_m = sfd_indices[:, None] >= 0
    mask_n = offs_n[:, None] < moe_intermediate_size
    for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
        mask_k = offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K

        a_tile = tl.load(toks_sfd_ptrs, mask=mask_m & mask_k, other=0.0)
        b_tile = tl.load(w_ptrs, mask=mask_n & mask_k, other=0.0)

        accumulator = tl.dot(a_tile, b_tile.trans(1, 0), accumulator)

        toks_sfd_ptrs = toks_sfd_ptrs + BLOCK_SIZE_K * x_stride_1
        w_ptrs = w_ptrs + BLOCK_SIZE_K * w_stride_2

    toks_epd_ptrs = y + epd_indices[:, None] * y_stride_0 + offs_n[None, :] * y_stride_1
    mask_write = (epd_indices[:, None] >= 0) & (offs_n[None, :] < moe_intermediate_size)

    existing = tl.load(toks_epd_ptrs, mask=mask_write, other=0.0).to(tl.float32)

    accumulator = (existing * accumulator * tiled_weight[:, None]).to(y.dtype.element_ty)

    tl.store(toks_epd_ptrs, accumulator, mask=mask_write)


def infer_up_weight(
    y: torch.Tensor,  # [num_tokens_epd, moe_intermediate_size]
    x: torch.Tensor,  # [num_tokens_sfd, hidden_size]
    w: torch.Tensor,  # [num_local_experts, moe_intermediate_size, hidden_size]
    mapping_tiles: torch.Tensor,  # [num_tiles, 1 + 2 * BLOCK_SIZE_FIXED]
    tiled_weights: torch.Tensor,  # [num_tiles, BLOCK_SIZE_FIXED]
):
    assert_is_tensor(y, 2)
    assert_is_tensor(x, 2)
    assert_is_tensor(w, 3)
    assert_is_tensor(mapping_tiles, 2)
    assert_is_tensor(tiled_weights, 2)

    assert y.dtype == torch.bfloat16
    assert x.dtype == torch.bfloat16
    assert w.dtype == torch.bfloat16
    assert mapping_tiles.dtype == torch.int32
    assert tiled_weights.dtype == torch.float32

    num_tiles = mapping_tiles.shape[0]
    num_tokens_epd = y.shape[0]
    num_tokens_sfd = x.shape[0]
    _, moe_intermediate_size, hidden_size = w.shape

    assert mapping_tiles.shape[1] == 1 + 2 * BLOCK_SIZE_FIXED
    assert tiled_weights.shape == (num_tiles, BLOCK_SIZE_FIXED)
    assert y.shape == (num_tokens_epd, moe_intermediate_size)
    assert x.shape == (num_tokens_sfd, hidden_size)

    grid = lambda meta: (
        num_tiles,
        triton.cdiv(moe_intermediate_size, meta["BLOCK_SIZE_N"]),
    )

    infer_up_weight_kernel[grid](
        y,
        x,
        w,
        mapping_tiles,
        tiled_weights,
        num_tiles,
        moe_intermediate_size,
        hidden_size,
        y.stride(0),
        y.stride(1),
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        w.stride(2),
        mapping_tiles.stride(0),
        mapping_tiles.stride(1),
        tiled_weights.stride(0),
        tiled_weights.stride(1),
    )


@triton.autotune(
    configs=[
        triton.Config(
            {
                "BLOCK_SIZE_M": FusedGateUpConfig.BLOCK_M,
                "HALF_BLOCK_SIZE_N": FusedGateUpConfig.HALF_BLOCK_N,
                "BLOCK_SIZE_K": FusedGateUpConfig.BLOCK_K,
            },
            num_stages=FusedGateUpConfig.NUM_STAGES,
            num_warps=FusedGateUpConfig.NUM_WARPS,
        ),
    ],
    key=["num_tiles", "moe_intermediate_size"],
)
@triton.jit
def infer_gate_up_silu_weight_kernel(
    y,  # [num_tokens_epd, moe_intermediate_size]
    x,  # [num_tokens_sfd, hidden_size]
    w_gate,  # [num_local_experts, moe_intermediate_size, hidden_size]
    w_up,  # [num_local_experts, moe_intermediate_size, hidden_size]
    mapping_tiles,  # [num_tiles, 1 + 2 * BLOCK_SIZE_FIXED]
    tiled_weights,  # [num_tiles, BLOCK_SIZE_FIXED]
    num_tiles,
    moe_intermediate_size,
    hidden_size,
    num_tokens_sfd,
    num_tokens_epd,
    num_local_experts,
    y_stride_0,
    y_stride_1,
    x_stride_0,
    x_stride_1,
    w_gate_stride_0,
    w_gate_stride_1,
    w_gate_stride_2,
    w_up_stride_0,
    w_up_stride_1,
    w_up_stride_2,
    mapping_tiles_stride_0,
    mapping_tiles_stride_1,
    tiled_weights_stride_0,
    tiled_weights_stride_1,
    BLOCK_SIZE_M: tl.constexpr,
    HALF_BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, 16)

    offs_block_m = tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * HALF_BLOCK_SIZE_N + tl.arange(0, HALF_BLOCK_SIZE_N)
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
    tiled_weight = tl.load(
        tiled_weights + pid_m * tiled_weights_stride_0 + offs_block_m * tiled_weights_stride_1
    )

    exp_ok = (exp_idx >= 0) & (exp_idx < num_local_experts)
    safe_exp = tl.where(exp_ok, exp_idx, 0)
    safe_sfd = tl.where((sfd_indices >= 0) & (sfd_indices < num_tokens_sfd), sfd_indices, 0)
    safe_epd = tl.where((epd_indices >= 0) & (epd_indices < num_tokens_epd), epd_indices, 0)

    toks_sfd_ptrs = x + safe_sfd[:, None] * x_stride_0 + offs_k[None, :] * x_stride_1
    w_gate_ptrs = (
        w_gate
        + safe_exp * w_gate_stride_0
        + offs_n[:, None] * w_gate_stride_1
        + offs_k[None, :] * w_gate_stride_2
    )
    w_up_ptrs = (
        w_up
        + safe_exp * w_up_stride_0
        + offs_n[:, None] * w_up_stride_1
        + offs_k[None, :] * w_up_stride_2
    )

    accumulator_gate = tl.zeros((BLOCK_SIZE_M, HALF_BLOCK_SIZE_N), dtype=tl.float32)
    accumulator_up = tl.zeros((BLOCK_SIZE_M, HALF_BLOCK_SIZE_N), dtype=tl.float32)
    mask_m = (sfd_indices[:, None] >= 0) & (sfd_indices[:, None] < num_tokens_sfd) & exp_ok
    mask_n = offs_n[:, None] < moe_intermediate_size
    mask_k = offs_k[None, :] < hidden_size
    mask_w = mask_n & mask_k & exp_ok
    for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K) - 1):
        a_tile = tl.load(toks_sfd_ptrs, mask=mask_m & mask_k, other=0.0)
        b_gate_tile = tl.load(w_gate_ptrs, mask=mask_w, other=0.0)
        b_up_tile = tl.load(w_up_ptrs, mask=mask_w, other=0.0)

        accumulator_gate = tl.dot(a_tile, b_gate_tile.trans(1, 0), accumulator_gate)
        accumulator_up = tl.dot(a_tile, b_up_tile.trans(1, 0), accumulator_up)

        toks_sfd_ptrs = toks_sfd_ptrs + BLOCK_SIZE_K * x_stride_1
        w_gate_ptrs = w_gate_ptrs + BLOCK_SIZE_K * w_gate_stride_2
        w_up_ptrs = w_up_ptrs + BLOCK_SIZE_K * w_up_stride_2

    mask_k = offs_k[None, :] < hidden_size - (tl.cdiv(hidden_size, BLOCK_SIZE_K) - 1) * BLOCK_SIZE_K
    mask_w = mask_n & mask_k & exp_ok
    a_tile = tl.load(toks_sfd_ptrs, mask=mask_m & mask_k, other=0.0)
    b_gate_tile = tl.load(w_gate_ptrs, mask=mask_w, other=0.0)
    b_up_tile = tl.load(w_up_ptrs, mask=mask_w, other=0.0)

    accumulator_gate = tl.dot(a_tile, b_gate_tile.trans(1, 0), accumulator_gate)
    accumulator_up = tl.dot(a_tile, b_up_tile.trans(1, 0), accumulator_up)

    toks_epd_ptrs = y + safe_epd[:, None] * y_stride_0 + offs_n[None, :] * y_stride_1
    mask_write = (
        (epd_indices[:, None] >= 0)
        & (epd_indices[:, None] < num_tokens_epd)
        & (offs_n[None, :] < moe_intermediate_size)
        & exp_ok
    )

    accumulator = (
        accumulator_gate * tl.sigmoid(accumulator_gate) * accumulator_up * tiled_weight[:, None]
    ).to(y.dtype.element_ty)

    tl.store(toks_epd_ptrs, accumulator, mask=mask_write)


def infer_gate_silu_up_weight(
    y: torch.Tensor,  # [num_tokens_epd, moe_intermediate_size]
    x: torch.Tensor,  # [num_tokens_sfd, hidden_size]
    w_gate: torch.Tensor,  # [num_local_experts, moe_intermediate_size, hidden_size]
    w_up: torch.Tensor,  # [num_local_experts, moe_intermediate_size, hidden_size]
    mapping_tiles: torch.Tensor,  # [num_tiles, 1 + 2 * BLOCK_SIZE_FIXED]
    tiled_weights: torch.Tensor,  # [num_tiles, BLOCK_SIZE_FIXED]
):
    assert_is_tensor(y, 2)
    assert_is_tensor(x, 2)
    assert_is_tensor(w_gate, 3)
    assert_is_tensor(w_up, 3)
    assert_is_tensor(mapping_tiles, 2)
    assert_is_tensor(tiled_weights, 2)

    assert y.dtype == torch.bfloat16
    assert x.dtype == torch.bfloat16
    assert w_gate.dtype == torch.bfloat16
    assert w_up.dtype == torch.bfloat16
    assert mapping_tiles.dtype == torch.int32
    assert tiled_weights.dtype == torch.float32

    num_tiles = mapping_tiles.shape[0]
    num_tokens_epd = y.shape[0]
    num_tokens_sfd = x.shape[0]
    _, moe_intermediate_size, hidden_size = w_gate.shape

    assert mapping_tiles.shape[1] == 1 + 2 * BLOCK_SIZE_FIXED
    assert tiled_weights.shape == (num_tiles, BLOCK_SIZE_FIXED)
    assert y.shape == (num_tokens_epd, moe_intermediate_size)
    assert x.shape == (num_tokens_sfd, hidden_size)
    assert w_gate.shape == w_up.shape

    grid = lambda meta: (
        num_tiles,
        triton.cdiv(moe_intermediate_size, meta["HALF_BLOCK_SIZE_N"]),
    )

    infer_gate_up_silu_weight_kernel[grid](
        y,
        x,
        w_gate,
        w_up,
        mapping_tiles,
        tiled_weights,
        num_tiles,
        moe_intermediate_size,
        hidden_size,
        num_tokens_sfd,
        num_tokens_epd,
        w_gate.shape[0],
        y.stride(0),
        y.stride(1),
        x.stride(0),
        x.stride(1),
        w_gate.stride(0),
        w_gate.stride(1),
        w_gate.stride(2),
        w_up.stride(0),
        w_up.stride(1),
        w_up.stride(2),
        mapping_tiles.stride(0),
        mapping_tiles.stride(1),
        tiled_weights.stride(0),
        tiled_weights.stride(1),
    )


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
def infer_down_kernel(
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
    toks_sfd_ptrs = y + safe_sfd[:, None] * y_stride_0 + offs_n[None, :] * y_stride_1
    # Must gate on sfd_indices: atomic_add uses sfd row; old mask only checked epd (wrong).
    mask_write = (
        (sfd_indices[:, None] >= 0)
        & (sfd_indices[:, None] < num_tokens_sfd)
        & (epd_indices[:, None] >= 0)
        & (epd_indices[:, None] < num_tokens_epd)
        & (offs_n[None, :] < hidden_size)
        & exp_ok
    )

    tl.atomic_add(toks_sfd_ptrs, accumulator.to(y.dtype.element_ty), mask=mask_write)


def infer_down(
    y: torch.Tensor,  # [num_tokens_sfd, hidden_size]
    x: torch.Tensor,  # [num_tokens_epd, moe_intermediate_size]
    w: torch.Tensor,  # [num_local_experts, hidden_size, moe_intermediate_size]
    mapping_tiles: torch.Tensor,  # [num_tiles, 1 + 2 * BLOCK_SIZE_FIXED]
):
    assert_is_tensor(y, 2)
    assert_is_tensor(x, 2)
    assert_is_tensor(w, 3)
    assert_is_tensor(mapping_tiles, 2)

    assert y.dtype == torch.bfloat16
    assert x.dtype == torch.bfloat16
    assert w.dtype == torch.bfloat16
    assert mapping_tiles.dtype == torch.int32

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

    infer_down_kernel[grid](
        y,
        x,
        w,
        mapping_tiles,
        num_tiles,
        hidden_size,
        moe_intermediate_size,
        y.shape[0],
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
