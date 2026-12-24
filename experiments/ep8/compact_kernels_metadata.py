# Experimental metadata-width ablation. Original source retained in provided repository.
import torch
import triton
import triton.language as tl
import torch.nn.functional as F

BLOCK_SIZE_FIXED = 128


def ceil_pow2(n: int) -> int:
    """Smallest power of two >= n (for n >= 1)."""
    return 1 << ((n - 1).bit_length())


def assert_is_tensor(x, ndim: int):
    if x.ndim != ndim:
        raise ValueError(f"Expected tensor with {ndim} dimensions, but got {x.ndim}")


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_M": 128}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_SIZE_M": 256}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_SIZE_M": 512}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_SIZE_M": 256}, num_stages=2, num_warps=2),
        triton.Config({"BLOCK_SIZE_M": 512}, num_stages=2, num_warps=2),
    ],
    key=["num_tokens"],
    reset_to_zero=["activated_ep_ranks"],
)
@triton.jit
def dist_infer_build_activated_ep_ranks_kernel(
    activated_ep_ranks,
    topk_indices,
    expert_layout,
    num_tokens,
    topk,
    ep_group_size,
    num_experts_per_rank,
    num_uint8_for_ep_rank,
    activated_ep_ranks_stride_0,
    activated_ep_ranks_stride_1,
    topk_indices_stride_0,
    topk_indices_stride_1,
    expert_layout_stride_0,
    expert_layout_stride_1,
    TOPK: tl.constexpr,
    EP_GROUP_SIZE_EXPANDED: tl.constexpr,
    NUM_EXPERTS_PER_RANK_EXPANDED: tl.constexpr,
    NUM_UINT8_EXPANDED: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_ep_ranks = tl.arange(0, EP_GROUP_SIZE_EXPANDED)
    offs_exp_per_rank = tl.arange(0, NUM_EXPERTS_PER_RANK_EXPANDED)

    # First, load the expert layout and convert to int16
    expert_layout_tile = tl.load(
        expert_layout
        + offs_ep_ranks[:, None] * expert_layout_stride_0
        + offs_exp_per_rank[None, :] * expert_layout_stride_1,
        mask=(offs_ep_ranks[:, None] < ep_group_size)
        & (offs_exp_per_rank[None, :] < num_experts_per_rank),
        other=-1,
    )  # uint16, [EP_GROUP_SIZE_EXPANDED, NUM_EXPERTS_PER_RANK_EXPANDED]

    # Second, prepare the result tile in bool mask type
    activated_ep_ranks_tile = tl.zeros(
        (BLOCK_SIZE_M, EP_GROUP_SIZE_EXPANDED),
        tl.int1,  # bool
    )

    # Third, iterate over topk and accumulate activation mask
    # Note: We use TOPK constexpr for static loop unrolling
    for k in tl.static_range(0, TOPK):
        # Load topk indices for this k
        topk_ptrs_k = topk_indices + offs_m * topk_indices_stride_0 + k * topk_indices_stride_1
        topk_tile_k = tl.load(
            topk_ptrs_k, mask=(offs_m < num_tokens) & (k < topk), other=-2
        )  # int64
        topk_tile_k = tl.cast(topk_tile_k, tl.int16)  # [BLOCK_SIZE_M], int16

        # 3D broadcast comparison: [EP, EXPERTS, 1] vs [1, 1, BLOCK_M]
        # Result: [EP_GROUP_SIZE_EXPANDED, NUM_EXPERTS_PER_RANK_EXPANDED, BLOCK_SIZE_M]
        match = expert_layout_tile[:, :, None] == topk_tile_k[None, None, :]

        # Reduce over expert dimension: any expert on this EP matches?
        # Sum over axis 1 (NUM_EXPERTS_PER_RANK), result: [EP_GROUP_SIZE_EXPANDED, BLOCK_SIZE_M]
        match_any = tl.sum(match, axis=1) > 0

        # Transpose to [BLOCK_SIZE_M, EP_GROUP_SIZE_EXPANDED] and OR-accumulate
        activated_ep_ranks_tile = activated_ep_ranks_tile | tl.trans(match_any)

    # Fourth, pack bool mask into uint8
    # Each byte contains 8 EP rank bits. MSB = smaller EP rank index.
    for byte_idx in tl.static_range(0, NUM_UINT8_EXPANDED):
        # Initialize accumulator for this byte
        packed_u8 = tl.zeros((BLOCK_SIZE_M,), tl.uint8)

        # Pack 8 bits into one byte
        for bit in tl.static_range(0, 8):
            ep_idx = byte_idx * 8 + bit

            if ep_idx < ep_group_size:
                # Extract bool column for this EP rank: [BLOCK_SIZE_M]
                # bit_vals = tl.trans(activated_ep_ranks_tile)[:, ep_idx]
                mask_ep_idx = offs_ep_ranks == ep_idx  # [EP_GROUP_SIZE_EXPANDED]
                # [BLOCK_SIZE_M, EP_GROUP_SIZE_EXPANDED]
                bit_vals = activated_ep_ranks_tile & mask_ep_idx[None, :]
                bit_vals = tl.sum(bit_vals, axis=1) > 0  # [BLOCK_SIZE_M]
                # Convert bool to uint8 and shift to correct bit position
                # MSB corresponds to smaller ep_idx, so shift by (7 - bit)
                packed_u8 = packed_u8 | (bit_vals.to(tl.uint8) << (7 - bit))

        # Store result
        out_ptrs = (
            activated_ep_ranks
            + offs_m * activated_ep_ranks_stride_0
            + byte_idx * activated_ep_ranks_stride_1
        )
        tl.store(out_ptrs, packed_u8, mask=offs_m < num_tokens)


def dist_infer_build_activated_ep_ranks(
    activated_ep_ranks,
    topk_indices,
    expert_layout,
):
    num_tokens, topk = topk_indices.shape
    ep_group_size, num_experts_per_rank = expert_layout.shape
    num_uint8_for_ep_rank = (ep_group_size + 7) // 8

    assert_is_tensor(activated_ep_ranks, 2)
    assert_is_tensor(topk_indices, 2)
    assert_is_tensor(expert_layout, 2)
    assert activated_ep_ranks.dtype == torch.uint8
    assert topk_indices.dtype == torch.int64
    assert expert_layout.dtype == torch.int16
    assert activated_ep_ranks.shape == (num_tokens, num_uint8_for_ep_rank)

    # Expand to the next power-of-2 (ceil pow2)
    topk_expanded = ceil_pow2(topk)
    ep_group_size_expanded = ceil_pow2(ep_group_size)
    num_experts_per_rank_expanded = ceil_pow2(num_experts_per_rank)
    num_uint8_expanded = ceil_pow2(num_uint8_for_ep_rank)

    activated_ep_ranks.zero_()

    grid = lambda meta: (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]),)

    dist_infer_build_activated_ep_ranks_kernel[grid](
        activated_ep_ranks,
        topk_indices,
        expert_layout,
        num_tokens,
        topk,
        ep_group_size,
        num_experts_per_rank,
        num_uint8_for_ep_rank,
        activated_ep_ranks.stride(0),
        activated_ep_ranks.stride(1),
        topk_indices.stride(0),
        topk_indices.stride(1),
        expert_layout.stride(0),
        expert_layout.stride(1),
        TOPK=topk_expanded,
        EP_GROUP_SIZE_EXPANDED=ep_group_size_expanded,
        NUM_EXPERTS_PER_RANK_EXPANDED=num_experts_per_rank_expanded,
        NUM_UINT8_EXPANDED=num_uint8_expanded,
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_M": BLOCK_SIZE_FIXED}, num_stages=2, num_warps=2),
        triton.Config({"BLOCK_SIZE_M": BLOCK_SIZE_FIXED}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_SIZE_M": BLOCK_SIZE_FIXED}, num_stages=4, num_warps=2),
        triton.Config({"BLOCK_SIZE_M": BLOCK_SIZE_FIXED}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_SIZE_M": BLOCK_SIZE_FIXED}, num_stages=4, num_warps=8),
    ],
    key=["num_tokens"],
)
@triton.jit
def dist_infer_build_metadata_dispatch_kernel(
    mapping_tiles,
    cumsumed_per_ep_rank_num_tokens,
    cumsumed_per_ep_rank_num_tiles,
    activated_ep_ranks,
    num_tokens,
    mapping_tiles_stride_0,
    mapping_tiles_stride_1,
    cumsumed_per_ep_rank_num_tokens_stride_0,
    cumsumed_per_ep_rank_num_tiles_stride_0,
    activated_ep_ranks_stride_0,
    activated_ep_ranks_stride_1,
    BLOCK_SIZE_M: tl.constexpr,
):
    pid_expert = tl.program_id(0)

    offs_block_m = tl.arange(0, BLOCK_SIZE_M)
    ep_byte = pid_expert >> 3
    shift_amt = 7 - (pid_expert & 7)

    epd_start_idx = tl.load(
        cumsumed_per_ep_rank_num_tokens
        + (pid_expert - 1) * cumsumed_per_ep_rank_num_tokens_stride_0,
        mask=pid_expert > 0,
        other=0,
    )

    tile_start_idx = tl.load(
        cumsumed_per_ep_rank_num_tiles + (pid_expert - 1) * cumsumed_per_ep_rank_num_tiles_stride_0,
        mask=pid_expert > 0,
        other=0,
    )

    record_ctr = tl.full((), 0, tl.int64)

    for inner_m in range(0, tl.cdiv(num_tokens, BLOCK_SIZE_M)):
        token_indices = inner_m * BLOCK_SIZE_M + offs_block_m
        packed_u8 = tl.load(
            activated_ep_ranks
            + token_indices * activated_ep_ranks_stride_0
            + ep_byte * activated_ep_ranks_stride_1,
            mask=token_indices < num_tokens,
            other=0,
        ).to(tl.uint32)
        hit_per_token = ((packed_u8 >> shift_amt) & 1) != 0

        local_pos = tl.cumsum(hit_per_token, axis=0) - 1
        global_pos = record_ctr + local_pos
        can_write = hit_per_token > 0

        out_tile = global_pos // BLOCK_SIZE_M
        out_offset = global_pos % BLOCK_SIZE_M
        out_base = (tile_start_idx + out_tile) * mapping_tiles_stride_0

        tl.store(mapping_tiles + out_base, pid_expert, mask=can_write)
        tl.store(
            mapping_tiles + out_base + (1 + out_offset) * mapping_tiles_stride_1,
            token_indices,
            mask=can_write,
        )
        tl.store(
            mapping_tiles + out_base + (1 + BLOCK_SIZE_M + out_offset) * mapping_tiles_stride_1,
            epd_start_idx + global_pos,
            mask=can_write,
        )

        record_ctr += tl.sum(hit_per_token).to(tl.int64)


def dist_infer_build_metadata_dispatch(
    mapping_tiles,
    cumsumed_per_ep_rank_num_tokens,
    cumsumed_per_ep_rank_num_tiles,
    activated_ep_ranks,
):
    ep_group_size = cumsumed_per_ep_rank_num_tokens.numel()
    num_tokens, num_uint8 = activated_ep_ranks.shape
    assert num_uint8 == (ep_group_size + 7) // 8, (
        "activated_ep_ranks width must equal ceil(ep_group_size / 8)"
    )

    assert_is_tensor(mapping_tiles, 2)
    assert_is_tensor(cumsumed_per_ep_rank_num_tokens, 1)
    assert_is_tensor(cumsumed_per_ep_rank_num_tiles, 1)
    assert_is_tensor(activated_ep_ranks, 2)

    assert mapping_tiles.shape[1] == 1 + 2 * BLOCK_SIZE_FIXED, (
        "mapping_tiles must have shape [num_tiles, 1 + 2 * BLOCK_SIZE]"
    )
    assert cumsumed_per_ep_rank_num_tiles.numel() == ep_group_size
    assert cumsumed_per_ep_rank_num_tokens.dtype == torch.int64, (
        "cumsumed_per_ep_rank_num_tokens must be int64 (avoids cumsum overflow)"
    )
    assert cumsumed_per_ep_rank_num_tiles.dtype == torch.int64, (
        "cumsumed_per_ep_rank_num_tiles must be int64 (avoids cumsum overflow)"
    )
    assert activated_ep_ranks.dtype == torch.uint8, (
        "activated_ep_ranks must be uint8 (packed ep-rank mask)"
    )

    # IMPORTANT: This kernel writes sparsely with masks. Ensure padding/unused entries
    # are unambiguous (-1) rather than stale values from a previous allocation/run.
    mapping_tiles.fill_(-1)

    grid = lambda meta: (ep_group_size,)

    dist_infer_build_metadata_dispatch_kernel[grid](
        mapping_tiles,
        cumsumed_per_ep_rank_num_tokens,
        cumsumed_per_ep_rank_num_tiles,
        activated_ep_ranks,
        num_tokens,
        mapping_tiles.stride(0),
        mapping_tiles.stride(1),
        cumsumed_per_ep_rank_num_tokens.stride(0),
        cumsumed_per_ep_rank_num_tiles.stride(0),
        activated_ep_ranks.stride(0),
        activated_ep_ranks.stride(1),
    )


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 16}, num_stages=2, num_warps=2
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 128}, num_stages=2, num_warps=4
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 128}, num_stages=4, num_warps=2
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 256}, num_stages=4, num_warps=4
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 256}, num_stages=4, num_warps=8
        ),
    ],
    key=["num_tokens"],
)
@triton.jit
def dist_infer_data_movement_kernel(
    x_epd,
    x,
    mapping_tiles,
    x_dim,
    x_epd_stride_0,
    x_epd_stride_1,
    x_stride_0,
    x_stride_1,
    mapping_tiles_stride_0,
    mapping_tiles_stride_1,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    offs_sfd_tokens = tl.load(
        mapping_tiles + pid_m * mapping_tiles_stride_0 + (1 + offs_m) * mapping_tiles_stride_1
    )  # int64, [BLOCK_SIZE_M]
    offs_epd_tokens = tl.load(
        mapping_tiles
        + pid_m * mapping_tiles_stride_0
        + (1 + BLOCK_SIZE_M + offs_m) * mapping_tiles_stride_1
    )  # int64, [BLOCK_SIZE_M]

    valid_mask = (offs_sfd_tokens[:, None] >= 0) & (offs_n[None, :] < x_dim)

    x_sfd_tile = tl.load(
        x + offs_sfd_tokens[:, None] * x_stride_0 + offs_n[None, :] * x_stride_1,
        mask=valid_mask,
        other=0.0,
    )  # [BLOCK_SIZE_M, BLOCK_SIZE_N]

    tl.store(
        x_epd + offs_epd_tokens[:, None] * x_epd_stride_0 + offs_n[None, :] * x_epd_stride_1,
        x_sfd_tile,
        mask=valid_mask,
    )


def dist_infer_data_movement(x_epd, x, mapping_tiles):
    assert mapping_tiles.dtype == torch.int32
    assert x_epd.dtype == x.dtype
    assert x_epd.shape[1] == x.shape[1]
    assert mapping_tiles.shape[1] == 1 + 2 * BLOCK_SIZE_FIXED

    grid = lambda meta: (
        mapping_tiles.shape[0],
        triton.cdiv(x.shape[1], meta["BLOCK_SIZE_N"]),
    )

    dist_infer_data_movement_kernel[grid](
        x_epd,
        x,
        mapping_tiles,
        x.shape[1],
        x_epd.stride(0),
        x_epd.stride(1),
        x.stride(0),
        x.stride(1),
        mapping_tiles.stride(0),
        mapping_tiles.stride(1),
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_M": 128}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_SIZE_M": 256}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_SIZE_M": 512}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_SIZE_M": 256}, num_stages=2, num_warps=2),
        triton.Config({"BLOCK_SIZE_M": 512}, num_stages=2, num_warps=2),
    ],
    key=[],
    reset_to_zero=["per_local_expert_num_tokens"],
)
@triton.jit
def dist_infer_build_per_local_expert_workload_kernel(
    per_local_expert_num_tokens,
    topk_indices,
    local_experts,
    num_tokens,
    topk,
    per_local_expert_num_tokens_stride_0,
    topk_indices_stride_0,
    topk_indices_stride_1,
    local_experts_stride_0,
    TOPK: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_local_expert_idx = tl.program_id(1)

    offs_k = tl.arange(0, TOPK)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

    # Load all the top-k indices
    topk_indices_tile = tl.load(
        topk_indices
        + offs_m[:, None] * topk_indices_stride_0
        + offs_k[None, :] * topk_indices_stride_1,
        mask=(offs_m[:, None] < num_tokens) & (offs_k[None, :] < topk),
        other=-1,
    )  # int64, [BLOCK_SIZE_M, TOPK]

    # Load the local expert
    local_expert_idx = tl.load(
        local_experts + pid_local_expert_idx * local_experts_stride_0,
    )  # int16, [1]
    local_expert_idx = tl.cast(local_expert_idx, tl.int64)

    # build mask
    mask_tile = topk_indices_tile == local_expert_idx
    hit_per_token = tl.sum(mask_tile, axis=1) > 0
    hit_per_token = tl.sum(hit_per_token, axis=0)

    # save using atomic add
    tl.atomic_add(
        per_local_expert_num_tokens + pid_local_expert_idx * per_local_expert_num_tokens_stride_0,
        hit_per_token,
    )


def dist_infer_build_per_local_expert_workload(
    per_local_expert_num_tokens,
    topk_indices,
    local_experts,
):
    num_tokens, topk = topk_indices.shape
    num_local_experts = local_experts.numel()

    assert_is_tensor(per_local_expert_num_tokens, 1)
    assert_is_tensor(topk_indices, 2)
    assert_is_tensor(local_experts, 1)

    assert per_local_expert_num_tokens.dtype == torch.int64
    assert topk_indices.dtype == torch.int64
    assert local_experts.dtype == torch.int16
    assert per_local_expert_num_tokens.numel() == num_local_experts
    assert local_experts.shape[0] == num_local_experts

    grid = lambda meta: (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]), num_local_experts)

    dist_infer_build_per_local_expert_workload_kernel[grid](
        per_local_expert_num_tokens,
        topk_indices,
        local_experts,
        num_tokens,
        topk,
        per_local_expert_num_tokens.stride(0),
        topk_indices.stride(0),
        topk_indices.stride(1),
        local_experts.stride(0),
        TOPK=ceil_pow2(topk),
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_M": BLOCK_SIZE_FIXED}, num_stages=2, num_warps=2),
        triton.Config({"BLOCK_SIZE_M": BLOCK_SIZE_FIXED}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_SIZE_M": BLOCK_SIZE_FIXED}, num_stages=4, num_warps=2),
        triton.Config({"BLOCK_SIZE_M": BLOCK_SIZE_FIXED}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_SIZE_M": BLOCK_SIZE_FIXED}, num_stages=4, num_warps=8),
    ],
    key=[],
)
@triton.jit
def dist_infer_build_metadata_compute_kernel(
    mapping_tiles,
    tiled_weights,
    cumsumed_per_local_expert_num_tokens,
    cumsumed_per_local_expert_num_tiles,
    topk_indices,
    topk_weights,
    local_experts,
    num_tokens,
    topk,
    mapping_tiles_stride_0,
    mapping_tiles_stride_1,
    tiled_weights_stride_0,
    tiled_weights_stride_1,
    cumsumed_per_local_expert_num_tokens_stride_0,
    cumsumed_per_local_expert_num_tiles_stride_0,
    topk_indices_stride_0,
    topk_indices_stride_1,
    topk_weights_stride_0,
    topk_weights_stride_1,
    local_experts_stride_0,
    TOPK: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    SCAN_BLOCK_M: tl.constexpr,
):
    pid_local_expert = tl.program_id(0)

    # `BLOCK_SIZE_M` is the width of a metadata tile and is fixed by the layout.
    # `SCAN_BLOCK_M` is how many tokens this program scans per trip, and is free:
    # the output address is derived from `global_pos`, not from the scan width.
    # Widening the scan cuts the serial trip count -- the running `record_ctr`
    # forces one program per expert, so trips, not occupancy, set the latency.
    offs_block_m = tl.arange(0, SCAN_BLOCK_M)
    offs_k = tl.arange(0, TOPK)

    epd_start_idx = tl.load(
        cumsumed_per_local_expert_num_tokens
        + (pid_local_expert - 1) * cumsumed_per_local_expert_num_tokens_stride_0,
        mask=pid_local_expert > 0,
        other=0,
    )

    tile_start_idx = tl.load(
        cumsumed_per_local_expert_num_tiles
        + (pid_local_expert - 1) * cumsumed_per_local_expert_num_tiles_stride_0,
        mask=pid_local_expert > 0,
        other=0,
    )

    local_expert = tl.load(
        local_experts + pid_local_expert * local_experts_stride_0,
    )  # int16, [1]
    local_expert = tl.cast(local_expert, tl.int64)

    record_ctr = tl.full((), 0, tl.int64)

    for inner_m in range(0, tl.cdiv(num_tokens, SCAN_BLOCK_M)):
        token_indices = inner_m * SCAN_BLOCK_M + offs_block_m
        topk_indices_tile = tl.load(
            topk_indices
            + token_indices[:, None] * topk_indices_stride_0
            + offs_k[None, :] * topk_indices_stride_1,
            mask=(token_indices[:, None] < num_tokens) & (offs_k[None, :] < topk),
            other=-1,
        )  # int64, [BLOCK_SIZE_M, TOPK]
        topk_weights_tile = tl.load(
            topk_weights
            + token_indices[:, None] * topk_weights_stride_0
            + offs_k[None, :] * topk_weights_stride_1,
            mask=(token_indices[:, None] < num_tokens) & (offs_k[None, :] < topk),
            other=1.0,
        )  # float32, [BLOCK_SIZE_M, TOPK]

        match_mask = topk_indices_tile == local_expert
        hit_per_token = tl.max(match_mask, axis=1)
        matched_weight = tl.sum(tl.where(match_mask, topk_weights_tile, 0.0), axis=1)

        local_pos = tl.cumsum(hit_per_token, axis=0) - 1
        global_pos = record_ctr + local_pos
        can_write = hit_per_token > 0

        out_tile = global_pos // BLOCK_SIZE_M
        out_offset = global_pos % BLOCK_SIZE_M
        out_base = (tile_start_idx + out_tile) * mapping_tiles_stride_0

        tl.store(mapping_tiles + out_base, tl.cast(pid_local_expert, tl.int64), mask=can_write)
        tl.store(
            mapping_tiles + out_base + (1 + out_offset) * mapping_tiles_stride_1,
            token_indices,
            mask=can_write,
        )
        tl.store(
            mapping_tiles + out_base + (1 + BLOCK_SIZE_M + out_offset) * mapping_tiles_stride_1,
            epd_start_idx + global_pos,
            mask=can_write,
        )
        tl.store(
            tiled_weights
            + (tile_start_idx + out_tile) * tiled_weights_stride_0
            + out_offset * tiled_weights_stride_1,
            matched_weight,
            mask=can_write,
        )

        record_ctr += tl.sum(hit_per_token).to(tl.int64)


def dist_infer_build_metadata_compute(
    mapping_tiles,
    tiled_weights,
    cumsumed_per_local_expert_num_tokens,
    cumsumed_per_local_expert_num_tiles,
    topk_indices,
    topk_weights,
    local_experts,
):
    num_tokens, topk = topk_indices.shape
    assert (
        mapping_tiles.shape[0]
        == tiled_weights.shape[0]
        == cumsumed_per_local_expert_num_tiles[-1].item()
    )
    assert topk_indices.shape[0] == topk_weights.shape[0]
    assert topk_indices.shape[1] == topk_weights.shape[1]
    assert (
        cumsumed_per_local_expert_num_tokens.numel()
        == cumsumed_per_local_expert_num_tiles.numel()
        == local_experts.numel()
    )

    assert local_experts.dtype == torch.int16
    assert mapping_tiles.dtype == torch.int32
    assert tiled_weights.dtype == torch.float32
    assert topk_indices.dtype == torch.int64
    assert topk_weights.dtype == torch.float32
    assert cumsumed_per_local_expert_num_tokens.dtype == torch.int64
    assert cumsumed_per_local_expert_num_tiles.dtype == torch.int64

    assert mapping_tiles.shape[1] == 1 + 2 * BLOCK_SIZE_FIXED
    assert tiled_weights.shape[1] == BLOCK_SIZE_FIXED

    grid = lambda meta: (local_experts.numel(),)

    # One program per expert scans every token, so the trip count is what costs.
    # Widen the scan for long token lists; keep it narrow for short ones so a
    # decode step does not pay for a mostly-masked tile.
    scan_block = 128 if num_tokens <= 256 else (512 if num_tokens <= 4096 else 1024)

    dist_infer_build_metadata_compute_kernel[grid](
        mapping_tiles,
        tiled_weights,
        cumsumed_per_local_expert_num_tokens,
        cumsumed_per_local_expert_num_tiles,
        topk_indices,
        topk_weights,
        local_experts,
        num_tokens,
        topk,
        mapping_tiles.stride(0),
        mapping_tiles.stride(1),
        tiled_weights.stride(0),
        tiled_weights.stride(1),
        cumsumed_per_local_expert_num_tokens.stride(0),
        cumsumed_per_local_expert_num_tiles.stride(0),
        topk_indices.stride(0),
        topk_indices.stride(1),
        topk_weights.stride(0),
        topk_weights.stride(1),
        local_experts.stride(0),
        TOPK=ceil_pow2(topk),
        SCAN_BLOCK_M=scan_block,
    )


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 16}, num_stages=2, num_warps=2
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 128}, num_stages=2, num_warps=4
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 128}, num_stages=4, num_warps=2
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 256}, num_stages=4, num_warps=4
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 256}, num_stages=4, num_warps=8
        ),
    ],
    key=["x_dim"],
    reset_to_zero=["x"],
)
@triton.jit
def dist_infer_cross_rank_aggregation_kernel(
    x,
    x_epd,
    mapping_tiles,
    x_dim,
    num_tokens_sfd,
    num_tokens_epd,
    x_stride_0,
    x_stride_1,
    x_epd_stride_0,
    x_epd_stride_1,
    mapping_tiles_stride_0,
    mapping_tiles_stride_1,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    offs_sfd_tokens = tl.load(
        mapping_tiles + pid_m * mapping_tiles_stride_0 + (1 + offs_m) * mapping_tiles_stride_1
    )  # int64, [BLOCK_SIZE_M]
    offs_epd_tokens = tl.load(
        mapping_tiles
        + pid_m * mapping_tiles_stride_0
        + (1 + BLOCK_SIZE_M + offs_m) * mapping_tiles_stride_1
    )  # int64, [BLOCK_SIZE_M]

    # Bounds on both token index axes: without this, bad metadata or split mismatch
    # can index past x / x_epd and trigger illegal global memory access.
    valid_mask = (
        (offs_epd_tokens[:, None] >= 0)
        & (offs_epd_tokens[:, None] < num_tokens_epd)
        & (offs_sfd_tokens[:, None] >= 0)
        & (offs_sfd_tokens[:, None] < num_tokens_sfd)
        & (offs_n[None, :] < x_dim)
    )

    x_epd_tile = tl.load(
        x_epd + offs_epd_tokens[:, None] * x_epd_stride_0 + offs_n[None, :] * x_epd_stride_1,
        mask=valid_mask,
        other=0.0,
    )  # [BLOCK_SIZE_M, BLOCK_SIZE_N]

    tl.atomic_add(
        x + offs_sfd_tokens[:, None] * x_stride_0 + offs_n[None, :] * x_stride_1,
        x_epd_tile,
        mask=valid_mask,
    )


def dist_infer_cross_rank_aggregation(
    hidden_states_output,
    hidden_states,
    mapping_tiles,
):
    assert hidden_states_output.shape[1] == hidden_states.shape[1]
    assert mapping_tiles.shape[1] == 1 + 2 * BLOCK_SIZE_FIXED

    num_tiles = mapping_tiles.shape[0]
    hidden_size = hidden_states_output.shape[1]
    num_tokens_sfd = int(hidden_states_output.shape[0])
    num_tokens_epd = int(hidden_states.shape[0])

    grid = lambda meta: (num_tiles, triton.cdiv(hidden_size, meta["BLOCK_SIZE_N"]))

    dist_infer_cross_rank_aggregation_kernel[grid](
        hidden_states_output,
        hidden_states,
        mapping_tiles,
        hidden_size,
        num_tokens_sfd,
        num_tokens_epd,
        hidden_states_output.stride(0),
        hidden_states_output.stride(1),
        hidden_states.stride(0),
        hidden_states.stride(1),
        mapping_tiles.stride(0),
        mapping_tiles.stride(1),
    )


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 16}, num_stages=2, num_warps=2
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 128}, num_stages=2, num_warps=4
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 128}, num_stages=4, num_warps=2
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 256}, num_stages=4, num_warps=4
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 256}, num_stages=4, num_warps=8
        ),
    ],
    key=["x_dim"],
    reset_to_zero=["grad_sfd"],
)
@triton.jit
def dist_infer_inverse_data_movement_kernel(
    grad_sfd,
    grad_epd,
    mapping_tiles,
    x_dim,
    num_tokens_sfd,
    num_tokens_epd,
    grad_sfd_stride_0,
    grad_sfd_stride_1,
    grad_epd_stride_0,
    grad_epd_stride_1,
    mapping_tiles_stride_0,
    mapping_tiles_stride_1,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """Adjoint of dist_infer_data_movement: grad_epd -> atomic_add grad_sfd."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    offs_sfd_tokens = tl.load(
        mapping_tiles + pid_m * mapping_tiles_stride_0 + (1 + offs_m) * mapping_tiles_stride_1
    )
    offs_epd_tokens = tl.load(
        mapping_tiles
        + pid_m * mapping_tiles_stride_0
        + (1 + BLOCK_SIZE_M + offs_m) * mapping_tiles_stride_1
    )

    valid_mask = (
        (offs_epd_tokens[:, None] >= 0)
        & (offs_epd_tokens[:, None] < num_tokens_epd)
        & (offs_sfd_tokens[:, None] >= 0)
        & (offs_sfd_tokens[:, None] < num_tokens_sfd)
        & (offs_n[None, :] < x_dim)
    )

    grad_epd_tile = tl.load(
        grad_epd
        + offs_epd_tokens[:, None] * grad_epd_stride_0
        + offs_n[None, :] * grad_epd_stride_1,
        mask=valid_mask,
        other=0.0,
    )

    tl.atomic_add(
        grad_sfd
        + offs_sfd_tokens[:, None] * grad_sfd_stride_0
        + offs_n[None, :] * grad_sfd_stride_1,
        grad_epd_tile,
        mask=valid_mask,
    )


def dist_infer_inverse_data_movement(
    grad_sfd: torch.Tensor,
    grad_epd: torch.Tensor,
    mapping_tiles: torch.Tensor,
    num_tokens_sfd: int,
) -> None:
    assert mapping_tiles.dtype == torch.int32
    assert grad_sfd.dtype == grad_epd.dtype
    assert grad_sfd.shape[1] == grad_epd.shape[1]
    assert mapping_tiles.shape[1] == 1 + 2 * BLOCK_SIZE_FIXED
    assert grad_sfd.shape[0] == num_tokens_sfd

    num_tokens_epd = grad_epd.shape[0]
    x_dim = grad_sfd.shape[1]

    grid = lambda meta: (
        mapping_tiles.shape[0],
        triton.cdiv(x_dim, meta["BLOCK_SIZE_N"]),
    )

    dist_infer_inverse_data_movement_kernel[grid](
        grad_sfd,
        grad_epd,
        mapping_tiles,
        x_dim,
        num_tokens_sfd,
        num_tokens_epd,
        grad_sfd.stride(0),
        grad_sfd.stride(1),
        grad_epd.stride(0),
        grad_epd.stride(1),
        mapping_tiles.stride(0),
        mapping_tiles.stride(1),
    )


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 16}, num_stages=2, num_warps=2
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 128}, num_stages=2, num_warps=4
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 128}, num_stages=4, num_warps=2
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 256}, num_stages=4, num_warps=4
        ),
        triton.Config(
            {"BLOCK_SIZE_M": BLOCK_SIZE_FIXED, "BLOCK_SIZE_N": 256}, num_stages=4, num_warps=8
        ),
    ],
    key=["x_dim"],
    reset_to_zero=["grad_epd"],
)
@triton.jit
def dist_infer_inverse_cross_rank_aggregation_kernel(
    grad_epd,
    grad_sfd,
    mapping_tiles,
    x_dim,
    num_tokens_sfd,
    num_tokens_epd,
    grad_epd_stride_0,
    grad_epd_stride_1,
    grad_sfd_stride_0,
    grad_sfd_stride_1,
    mapping_tiles_stride_0,
    mapping_tiles_stride_1,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    """Adjoint of dist_infer_cross_rank_aggregation: grad_sfd -> atomic_add grad_epd."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    offs_sfd_tokens = tl.load(
        mapping_tiles + pid_m * mapping_tiles_stride_0 + (1 + offs_m) * mapping_tiles_stride_1
    )
    offs_epd_tokens = tl.load(
        mapping_tiles
        + pid_m * mapping_tiles_stride_0
        + (1 + BLOCK_SIZE_M + offs_m) * mapping_tiles_stride_1
    )

    valid_mask = (
        (offs_epd_tokens[:, None] >= 0)
        & (offs_epd_tokens[:, None] < num_tokens_epd)
        & (offs_sfd_tokens[:, None] >= 0)
        & (offs_sfd_tokens[:, None] < num_tokens_sfd)
        & (offs_n[None, :] < x_dim)
    )

    grad_sfd_tile = tl.load(
        grad_sfd
        + offs_sfd_tokens[:, None] * grad_sfd_stride_0
        + offs_n[None, :] * grad_sfd_stride_1,
        mask=valid_mask,
        other=0.0,
    )

    tl.atomic_add(
        grad_epd
        + offs_epd_tokens[:, None] * grad_epd_stride_0
        + offs_n[None, :] * grad_epd_stride_1,
        grad_sfd_tile,
        mask=valid_mask,
    )


def dist_infer_inverse_cross_rank_aggregation(
    grad_epd: torch.Tensor,
    grad_sfd: torch.Tensor,
    mapping_tiles: torch.Tensor,
) -> None:
    assert mapping_tiles.dtype == torch.int32
    assert grad_epd.dtype == grad_sfd.dtype
    assert grad_epd.shape[1] == grad_sfd.shape[1]
    assert mapping_tiles.shape[1] == 1 + 2 * BLOCK_SIZE_FIXED

    num_tokens_sfd = int(grad_sfd.shape[0])
    num_tokens_epd = int(grad_epd.shape[0])
    x_dim = grad_sfd.shape[1]

    grid = lambda meta: (
        mapping_tiles.shape[0],
        triton.cdiv(x_dim, meta["BLOCK_SIZE_N"]),
    )

    dist_infer_inverse_cross_rank_aggregation_kernel[grid](
        grad_epd,
        grad_sfd,
        mapping_tiles,
        x_dim,
        num_tokens_sfd,
        num_tokens_epd,
        grad_epd.stride(0),
        grad_epd.stride(1),
        grad_sfd.stride(0),
        grad_sfd.stride(1),
        mapping_tiles.stride(0),
        mapping_tiles.stride(1),
    )
