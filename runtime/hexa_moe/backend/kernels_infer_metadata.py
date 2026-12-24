import torch
import triton
import triton.language as tl
import torch.nn.functional as F

BLOCK_SIZE_FIXED = 128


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
    reset_to_zero=["per_expert_workload"],
)
@triton.jit
def infer_build_per_expert_workload_kernel(
    per_expert_workload, 
    topk_indices,
    num_tokens, 
    topk,
    per_expert_workload_stride_0,
    topk_indices_stride_0,
    topk_indices_stride_1,
    TOPK: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    valid_token = offs_m < num_tokens

    for k in range(TOPK):
        expert_ids = tl.load(
            topk_indices + offs_m * topk_indices_stride_0 + k * topk_indices_stride_1,
            mask=valid_token & (k < topk),
            other=-1
        )
        valid = valid_token & (k < topk) & (expert_ids >= 0)
        tl.atomic_add(
            per_expert_workload + expert_ids * per_expert_workload_stride_0,
            1,
            mask=valid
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
def infer_build_metadata_kernel(
    mapping_tiles, 
    tiled_weights, 
    cumsumed_per_expert_num_tokens, 
    cumsumed_per_expert_num_tiles,
    topk_indices, 
    topk_weights,
    num_tokens,
    topk,
    mapping_tiles_stride_0, 
    mapping_tiles_stride_1,
    tiled_weights_stride_0, 
    tiled_weights_stride_1,
    cumsumed_per_expert_num_tokens_stride_0, 
    cumsumed_per_expert_num_tiles_stride_0,
    topk_indices_stride_0, 
    topk_indices_stride_1,
    topk_weights_stride_0, 
    topk_weights_stride_1,
    TOPK: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr
):
    pid_expert = tl.program_id(0)

    offs_block_m = tl.arange(0, BLOCK_SIZE_M)
    offs_topk = tl.arange(0, TOPK)

    epd_start_idx = tl.load(
        cumsumed_per_expert_num_tokens + (pid_expert - 1) * cumsumed_per_expert_num_tokens_stride_0,
        mask=pid_expert > 0,
        other=0,
    )

    tile_start_idx = tl.load(
        cumsumed_per_expert_num_tiles + (pid_expert - 1) * cumsumed_per_expert_num_tiles_stride_0,
        mask=pid_expert > 0,
        other=0,
    )

    record_ctr = tl.full((), 0, tl.int64)

    for inner_m in range(0, tl.cdiv(num_tokens, BLOCK_SIZE_M)):
        token_indices = inner_m * BLOCK_SIZE_M + offs_block_m
        topk_indices_tile = tl.load(
            topk_indices + \
                token_indices[:, None] * topk_indices_stride_0 + \
                    offs_topk[None, :] * topk_indices_stride_1,
            mask=(token_indices[:, None] < num_tokens) & \
                (offs_topk[None, :] < topk),
            other=-1
        )
        topk_weights_tile = tl.load(
            topk_weights + \
                token_indices[:, None] * topk_weights_stride_0 + \
                    offs_topk[None, :] * topk_weights_stride_1,
            mask=(token_indices[:, None] < num_tokens) & \
                (offs_topk[None, :] < topk),
            other=1.0
        )

        match_mask = topk_indices_tile == pid_expert
        hit_per_token = tl.max(match_mask, axis=1)
        matched_weight = tl.sum(
            tl.where(match_mask, topk_weights_tile, 0.0), axis=1
        )

        local_pos = tl.cumsum(hit_per_token, axis=0) - 1
        global_pos = record_ctr + local_pos
        can_write = hit_per_token > 0

        out_tile = global_pos // BLOCK_SIZE_M
        out_offset = global_pos % BLOCK_SIZE_M
        out_base = (tile_start_idx + out_tile) * mapping_tiles_stride_0

        tl.store(
            mapping_tiles + out_base,
            pid_expert,
            mask=can_write
        )
        tl.store(
            mapping_tiles + out_base + (1 + out_offset) * mapping_tiles_stride_1,
            token_indices,
            mask=can_write
        )
        tl.store(
            mapping_tiles + out_base + (1 + BLOCK_SIZE_M + out_offset) * mapping_tiles_stride_1,
            epd_start_idx + global_pos,
            mask=can_write
        )
        tl.store(
            tiled_weights + (tile_start_idx + out_tile) * tiled_weights_stride_0 + \
                out_offset * tiled_weights_stride_1,
            matched_weight,
            mask=can_write
        )

        record_ctr += tl.sum(hit_per_token).to(tl.int64)


def infer_build_per_expert_workload(
    per_expert_workload, topk_indices
):
    num_tokens, topk = topk_indices.shape

    assert_is_tensor(per_expert_workload, 1)
    assert_is_tensor(topk_indices, 2)
    assert per_expert_workload.dtype == torch.int64
    assert topk_indices.dtype == torch.int64

    per_expert_workload.zero_()

    grid = lambda meta: (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]),)

    if topk <= 8:
        infer_build_per_expert_workload_kernel[grid](
                per_expert_workload, 
                topk_indices,
                num_tokens, 
                topk,
                per_expert_workload.stride(0),
                topk_indices.stride(0),
                topk_indices.stride(1),
                TOPK=8
        )
    elif topk <= 16:
        infer_build_per_expert_workload_kernel[grid](
                per_expert_workload, 
                topk_indices,
                num_tokens, 
                topk,
                per_expert_workload.stride(0),
                topk_indices.stride(0),
                topk_indices.stride(1),
                TOPK=16
        )
    else:
        raise ValueError(f"Topk must be less than or equal to 16, got {topk}")


def infer_build_metadata(
    mapping_tiles, tiled_weights, 
    cumsumed_per_expert_num_tokens, cumsumed_per_expert_num_tiles,
    topk_indices, topk_weights
):
    num_routed_experts = cumsumed_per_expert_num_tokens.numel()
    num_tokens, topk = topk_indices.shape

    assert_is_tensor(mapping_tiles, 2)
    assert_is_tensor(tiled_weights, 2)
    assert_is_tensor(cumsumed_per_expert_num_tokens, 1)
    assert_is_tensor(cumsumed_per_expert_num_tiles, 1)
    assert_is_tensor(topk_indices, 2)
    assert_is_tensor(topk_weights, 2)

    assert mapping_tiles.shape[0] == \
        tiled_weights.shape[0] == cumsumed_per_expert_num_tiles[-1].item()
    assert cumsumed_per_expert_num_tokens.numel() == \
        cumsumed_per_expert_num_tiles.numel() == num_routed_experts
    assert cumsumed_per_expert_num_tokens.dtype == torch.int64, \
        "cumsumed_per_expert_num_tokens must be int64 (avoids cumsum overflow)"
    assert cumsumed_per_expert_num_tiles.dtype == torch.int64, \
        "cumsumed_per_expert_num_tiles must be int64 (avoids cumsum overflow)"
    assert topk_indices.shape[0] == \
        topk_weights.shape[0] == num_tokens
    assert topk_indices.shape[1] == \
        topk_weights.shape[1] == topk

    grid = lambda meta: (num_routed_experts,)

    if topk <= 8:
        infer_build_metadata_kernel[grid](
            mapping_tiles, tiled_weights, 
            cumsumed_per_expert_num_tokens, cumsumed_per_expert_num_tiles,
            topk_indices, topk_weights,
            num_tokens, topk,
            mapping_tiles.stride(0),
            mapping_tiles.stride(1),
            tiled_weights.stride(0),
            tiled_weights.stride(1),
            cumsumed_per_expert_num_tokens.stride(0),
            cumsumed_per_expert_num_tiles.stride(0),
            topk_indices.stride(0),
            topk_indices.stride(1),
            topk_weights.stride(0),
            topk_weights.stride(1),
            TOPK=8
        )
    elif topk <= 16:
        infer_build_metadata_kernel[grid](
            mapping_tiles, tiled_weights, 
            cumsumed_per_expert_num_tokens, cumsumed_per_expert_num_tiles,
            topk_indices, topk_weights,
            num_tokens, topk,
            mapping_tiles.stride(0),
            mapping_tiles.stride(1),
            tiled_weights.stride(0),
            tiled_weights.stride(1),
            cumsumed_per_expert_num_tokens.stride(0),
            cumsumed_per_expert_num_tiles.stride(0),
            topk_indices.stride(0),
            topk_indices.stride(1),
            topk_weights.stride(0),
            topk_weights.stride(1),
            TOPK=16
        )
    else:
        raise ValueError(f"Topk must be less than or equal to 16, got {topk}")


if __name__ == "__main__":
    def benchmark_cuda_op(op, warmup=20, iters=200):
        for _ in range(warmup):
            op()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            op()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters

    num_tokens = 8197
    hidden_size = 1792
    num_routed_experts = 256
    top_k = 8

    hidden_states = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(num_routed_experts, hidden_size, device="cuda", dtype=torch.bfloat16)

    router_logits = F.linear(hidden_states, gate)
    routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
    routing_weights, selected_experts = torch.topk(routing_weights, top_k, dim=-1)

    per_expert_workload = torch.zeros(num_routed_experts, device="cuda", dtype=torch.int64)
    infer_build_per_expert_workload(per_expert_workload, selected_experts)
    t_workload_ms = benchmark_cuda_op(
        lambda: infer_build_per_expert_workload(per_expert_workload, selected_experts)
    )
    print(f"[bench] infer_build_per_expert_workload: {t_workload_ms:.4f} ms")

    # Check correctness
    ref_per_expert_workload = torch.zeros(num_routed_experts, device="cuda", dtype=torch.int64)
    for i in range(num_routed_experts):
        ref_per_expert_workload[i] = (selected_experts == i).sum().to(torch.int64)

    print(per_expert_workload)

    assert torch.allclose(per_expert_workload, ref_per_expert_workload)

    cumsumed_per_expert_num_tokens = torch.cumsum(
        per_expert_workload.to(torch.int64),
        dim=0,
    )
    per_expert_num_tiles = (
        per_expert_workload + BLOCK_SIZE_FIXED - 1
    ) // BLOCK_SIZE_FIXED
    cumsumed_per_expert_num_tiles = torch.cumsum(
        per_expert_num_tiles.to(torch.int64),
        dim=0,
    )
    num_tiles = cumsumed_per_expert_num_tiles[-1].item()

    mapping_tiles = - torch.ones(
        num_tiles, 1 + 2 * BLOCK_SIZE_FIXED, 
        device="cuda", dtype=torch.int64
    )
    tiled_weights = torch.ones(
        num_tiles, BLOCK_SIZE_FIXED, 
        device="cuda", dtype=torch.float32
    )
    infer_build_metadata(
        mapping_tiles, tiled_weights, 
        cumsumed_per_expert_num_tokens, cumsumed_per_expert_num_tiles,
        selected_experts, routing_weights
    )
    t_metadata_ms = benchmark_cuda_op(
        lambda: infer_build_metadata(
            mapping_tiles,
            tiled_weights,
            cumsumed_per_expert_num_tokens,
            cumsumed_per_expert_num_tiles,
            selected_experts,
            routing_weights,
        )
    )
    print(f"[bench] infer_build_metadata: {t_metadata_ms:.4f} ms")
    print(mapping_tiles)

    # Check correctness
    ref_mapping_tiles = - torch.ones(
        num_tiles, 1 + 2 * BLOCK_SIZE_FIXED, 
        device="cuda", dtype=torch.int64
    )
    ref_tiled_weights = torch.ones(
        num_tiles, BLOCK_SIZE_FIXED, 
        device="cuda", dtype=torch.float32
    )

    for i in range(num_routed_experts):
        ctr = 0
        tile_idx = cumsumed_per_expert_num_tiles[i - 1].item() if i > 0 else 0
        epd_token_idx = cumsumed_per_expert_num_tokens[i - 1].item() if i > 0 else 0
        for j in range(num_tokens):
            if i in selected_experts[j]:
                # Get the index of expert i in selected_experts[j]
                expert_idx = -1
                for k in range(top_k):
                    if selected_experts[j, k] == i:
                        expert_idx = k
                        break
                assert expert_idx != -1
                ref_mapping_tiles[tile_idx, 0] = i
                ref_mapping_tiles[tile_idx, 1 + ctr] = j
                ref_mapping_tiles[tile_idx, 1 + BLOCK_SIZE_FIXED + ctr] = epd_token_idx
                ref_tiled_weights[tile_idx, ctr] = routing_weights[j, expert_idx]
                ctr += 1
                epd_token_idx += 1
                if ctr >= BLOCK_SIZE_FIXED:
                    tile_idx += 1
                    ctr = 0

    print(ref_mapping_tiles)
    assert torch.allclose(mapping_tiles, ref_mapping_tiles)
    assert torch.allclose(tiled_weights, ref_tiled_weights)