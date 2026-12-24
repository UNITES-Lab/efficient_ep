#include <assert.h>
#include <cstdint>
#include <cub/cub.cuh>
#include <c10/util/BFloat16.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <torch/extension.h>
#include <ATen/native/cuda/KernelUtils.cuh>
#include <ATen/cuda/CUDAContext.h>

#define WARP_SIZE 32
#define TOP_K_MAX 16
#define kWarpsPerBlock 4
#define MAX_NUM_EXPERT_GROUPS 256
#define MAX_EXPERT_GROUP_SIZE 64
#define MAX_WORLD_SIZE_MERGED 64
#define kThreadsPerBlock 128


#define CUDA_CALL(code)					             \
  do {                                               \
    cudaError_t status = code;                       \
    std::string err = cudaGetErrorString(status);    \
    TORCH_CHECK(status == cudaSuccess, err);		 \
  } while (0)

namespace hexa_moe {
namespace pre_dispatch {

__global__ void kernel_build_bool_map(
    bool * __restrict__ pre_dispatch_bool_map,
    const int16_t * __restrict__ topk_indices,
    const int16_t * __restrict__ expert_map,
    const int16_t * __restrict__ expert_group_bound,
    const int num_tokens,
    const int top_k,
    const int num_expert_groups,
    const int expert_group_size,
    const int world_size_merged,
    const int pre_dispatch_bool_map_stride_0,
    const int pre_dispatch_bool_map_stride_1,
    const int topk_indices_stride_0,
    const int topk_indices_stride_1,
    const int expert_map_stride_0,
    const int expert_map_stride_1,
    const int expert_group_bound_stride_0,
    const int expert_group_bound_stride_1
) {
    int trd_idx = threadIdx.x;  // 0, 1, ..., 31
    int warp_idx = threadIdx.y; // 0, 1, 2, 3
    int thread_idx = warp_idx * WARP_SIZE + trd_idx; // 0, 1, ..., 127
    int token_chunk_start_idx = blockIdx.x * kThreadsPerBlock;
    int this_token_idx = token_chunk_start_idx + thread_idx;

    // Use shared memory for pre_dispatch_bool_map
    // 256 * 64 * 2 = 32768 bytes
    __shared__ int16_t expert_map_shared[MAX_NUM_EXPERT_GROUPS][MAX_EXPERT_GROUP_SIZE];
    // 64 * 2 * 2 = 256 bytes
    __shared__ int16_t expert_group_bound_shared[MAX_WORLD_SIZE_MERGED][2];

    // Initialize shared memory: int16/int32 with -1, bool with 0 (false)
    for (int i = thread_idx; i < MAX_NUM_EXPERT_GROUPS * MAX_EXPERT_GROUP_SIZE; i += kThreadsPerBlock) {
        expert_map_shared[i / MAX_EXPERT_GROUP_SIZE][i % MAX_EXPERT_GROUP_SIZE] = -1;
    }
    for (int i = thread_idx; i < MAX_WORLD_SIZE_MERGED * 2; i += kThreadsPerBlock) {
        expert_group_bound_shared[i / 2][i % 2] = -1;
    }
    __syncthreads();

    // Load expert_map from global to shared (num_expert_groups * expert_group_size elements)
    const int expert_map_total = num_expert_groups * expert_group_size;
    for (int g = thread_idx; g < expert_map_total; g += kThreadsPerBlock) {
        int i = g / expert_group_size;
        int j = g % expert_group_size;
        expert_map_shared[i][j] = 
            expert_map[i * expert_map_stride_0 + j * expert_map_stride_1];
    }
    // Load expert_group_bound from global to shared (world_size_merged * 2 elements)
    const int expert_group_bound_total = world_size_merged * 2;
    for (int g = thread_idx; g < expert_group_bound_total; g += kThreadsPerBlock) {
        int i = g / 2;
        int j = g % 2;
        expert_group_bound_shared[i][j] = 
            expert_group_bound[i * expert_group_bound_stride_0 + j * expert_group_bound_stride_1];
    }
    __syncthreads();

    // Store the results back to global memory (only valid token rows)
    if (this_token_idx < num_tokens) {
        int16_t this_topk_indices[TOP_K_MAX] = {-1};
        bool this_pre_dispatch_bool_map[MAX_WORLD_SIZE_MERGED] = {false};
        for (int i = 0; i < top_k; i++) {
            this_topk_indices[i] =
                topk_indices[this_token_idx * topk_indices_stride_0 + 
                             i * topk_indices_stride_1];
        }
        for (int i = 0; i < top_k; i++) {
            int16_t this_topk_idx = this_topk_indices[i];
            assert(this_topk_idx >= 0);
            int activated_expert_group_idx = -1;
            int activated_rank_merged_idx = -1;
            // Index the activated expert group from expert_map_shared
            // Skip cells with -1 (padding) to avoid false matches
            for (int j = 0; j < num_expert_groups * expert_group_size; j++) {
                int16_t map_val = expert_map_shared[j / expert_group_size][j % expert_group_size];
                if (map_val >= 0 && map_val == this_topk_idx) {
                    activated_expert_group_idx = j / expert_group_size;
                    break;
                }
            }
            assert(activated_expert_group_idx >= 0);
            // Index the activated rank from expert_group_bound_shared
            // Bounds are [start, end): start <= group_idx < end
            for (int j = 0; j < world_size_merged; j++) {
                int16_t bound_start = expert_group_bound_shared[j][0];
                int16_t bound_end = expert_group_bound_shared[j][1];
                if (bound_start <= activated_expert_group_idx && activated_expert_group_idx < bound_end) {
                    activated_rank_merged_idx = j;
                    break;
                }
            }
            assert(activated_rank_merged_idx >= 0);
            this_pre_dispatch_bool_map[activated_rank_merged_idx] = true;
        }
        for (int i = 0; i < world_size_merged; i++) {
            pre_dispatch_bool_map[
                this_token_idx * pre_dispatch_bool_map_stride_0 + 
                    i * pre_dispatch_bool_map_stride_1] =
                this_pre_dispatch_bool_map[i];
        }
    }
}


__global__ void kernel_build_data_volume(
    __nv_bfloat16 * __restrict__ pre_dispatch_data_volume,
    int16_t * __restrict__ pre_dispatch_topk_indices,
    __nv_bfloat16 * __restrict__ pre_dispatch_routing_weights,
    __nv_bfloat16 * __restrict__ hidden_states,
    int16_t * __restrict__ topk_indices,
    __nv_bfloat16 * __restrict__ routing_weights,
    int32_t * __restrict__ per_element_mapping,
    int num_tokens_after_pre_dispatch,
    int num_tokens,
    int top_k,
    int hidden_size,
    int world_size_merged,
    int pre_dispatch_data_volume_stride_0,
    int pre_dispatch_data_volume_stride_1,
    int pre_dispatch_topk_indices_stride_0,
    int pre_dispatch_topk_indices_stride_1,
    int pre_dispatch_routing_weights_stride_0,
    int pre_dispatch_routing_weights_stride_1,
    int hidden_states_stride_0,
    int hidden_states_stride_1,
    int topk_indices_stride_0,
    int topk_indices_stride_1,
    int routing_weights_stride_0,
    int routing_weights_stride_1,
    int per_element_mapping_stride_0,
    int per_element_mapping_stride_1
) {
    int trd_idx = threadIdx.x;  // 0, 1, ..., 31
    int warp_idx = threadIdx.y; // 0, 1, 2, 3
    int thread_idx = warp_idx * WARP_SIZE + trd_idx; // 0, 1, ..., 127
    int token_chunk_start_idx = blockIdx.x * WARP_SIZE;
    int this_token_idx = token_chunk_start_idx + trd_idx;
    int this_rank_merged_idx = blockIdx.y;

    // Bounds check: skip threads that exceed num_tokens
    if (this_token_idx < num_tokens) {
        // Output token index for (token, merged-rank) pair
        int32_t output_token_idx =
            per_element_mapping[
                this_token_idx * per_element_mapping_stride_0 +
                this_rank_merged_idx * per_element_mapping_stride_1];

        // Only copy when this token is dispatched to this rank (output_token_idx >= 0)
        if (output_token_idx >= 0) {
            for (int i = warp_idx * 8; i < hidden_size; i += 8 * kWarpsPerBlock) {
                // Input ptr
                uint4* in4 =
                    reinterpret_cast<uint4*>(
                        hidden_states + this_token_idx * hidden_states_stride_0 +
                        i * hidden_states_stride_1);
                // Output ptr
                uint4* out4 = reinterpret_cast<uint4*>(
                    pre_dispatch_data_volume + output_token_idx * pre_dispatch_data_volume_stride_0 +
                    i * pre_dispatch_data_volume_stride_1);
                // Load 8 __nv_bfloat16 (16 bytes) and store
                *out4 = *in4;
            }

            // Only one warp writes metadata to avoid redundant concurrent stores.
            if (warp_idx == 0) {
                for (int j = 0; j < top_k; j++) {
                    int16_t this_topk_idx = topk_indices[
                        this_token_idx * topk_indices_stride_0 + j * topk_indices_stride_1];
                    assert(this_topk_idx >= 0);
                    pre_dispatch_topk_indices[
                        output_token_idx * pre_dispatch_topk_indices_stride_0 +
                        j * pre_dispatch_topk_indices_stride_1] = this_topk_idx;
                    pre_dispatch_routing_weights[
                        output_token_idx * pre_dispatch_routing_weights_stride_0 +
                        j * pre_dispatch_routing_weights_stride_1] = routing_weights[
                        this_token_idx * routing_weights_stride_0 + j * routing_weights_stride_1];
                }
            }
        }
    }
}


cudaError_t launch_pre_dispatch_build_bool_map(
    bool * __restrict__ pre_dispatch_bool_map,
    const int16_t * __restrict__ topk_indices,
    const int16_t * __restrict__ expert_map,
    const int16_t * __restrict__ expert_group_bound,
    int num_tokens,
    int top_k,
    int num_expert_groups,
    int expert_group_size,
    int world_size_merged,
    int pre_dispatch_bool_map_stride_0,
    int pre_dispatch_bool_map_stride_1,
    int topk_indices_stride_0,
    int topk_indices_stride_1,
    int expert_map_stride_0,
    int expert_map_stride_1,
    int expert_group_bound_stride_0,
    int expert_group_bound_stride_1,
    cudaStream_t stream
) {
    TORCH_CHECK(top_k <= TOP_K_MAX, "top_k must be less than or equal to TOP_K_MAX");
    TORCH_CHECK(num_expert_groups <= MAX_NUM_EXPERT_GROUPS,
        "num_expert_groups (", num_expert_groups, ") exceeds MAX_NUM_EXPERT_GROUPS (", MAX_NUM_EXPERT_GROUPS, ")");
    TORCH_CHECK(expert_group_size <= MAX_EXPERT_GROUP_SIZE,
        "expert_group_size (", expert_group_size, ") exceeds MAX_EXPERT_GROUP_SIZE (", MAX_EXPERT_GROUP_SIZE, ")");
    TORCH_CHECK(world_size_merged <= MAX_WORLD_SIZE_MERGED,
        "world_size_merged (", world_size_merged, ") exceeds MAX_WORLD_SIZE_MERGED (", MAX_WORLD_SIZE_MERGED, ")");

    int num_token_chunks = std::ceil((float)num_tokens / kThreadsPerBlock);
    dim3 grid_dim(num_token_chunks, 1, 1);
    dim3 block_dim(WARP_SIZE, kWarpsPerBlock, 1);
    kernel_build_bool_map<<<grid_dim, block_dim, 0, stream>>>(
        pre_dispatch_bool_map,
        topk_indices,
        expert_map,
        expert_group_bound,
        num_tokens,
        top_k,
        num_expert_groups,
        expert_group_size,
        world_size_merged,
        pre_dispatch_bool_map_stride_0,
        pre_dispatch_bool_map_stride_1,
        topk_indices_stride_0,
        topk_indices_stride_1,
        expert_map_stride_0,
        expert_map_stride_1,
        expert_group_bound_stride_0,
        expert_group_bound_stride_1
    );

    return cudaGetLastError();
}

cudaError_t launch_pre_dispatch_build_data_volume(
    __nv_bfloat16 * __restrict__ pre_dispatch_data_volume,
    int16_t * __restrict__ pre_dispatch_topk_indices,
    __nv_bfloat16 * __restrict__ pre_dispatch_routing_weights,
    __nv_bfloat16 * __restrict__ hidden_states,
    int16_t * __restrict__ topk_indices,
    __nv_bfloat16 * __restrict__ routing_weights,
    int32_t * __restrict__ per_element_mapping,
    int num_tokens_after_pre_dispatch,
    int num_tokens,
    int top_k,
    int hidden_size,
    int world_size_merged,
    int pre_dispatch_data_volume_stride_0,
    int pre_dispatch_data_volume_stride_1,
    int pre_dispatch_topk_indices_stride_0,
    int pre_dispatch_topk_indices_stride_1,
    int pre_dispatch_routing_weights_stride_0,
    int pre_dispatch_routing_weights_stride_1,
    int hidden_states_stride_0,
    int hidden_states_stride_1,
    int topk_indices_stride_0,
    int topk_indices_stride_1,
    int routing_weights_stride_0,
    int routing_weights_stride_1,
    int per_element_mapping_stride_0,
    int per_element_mapping_stride_1,
    cudaStream_t stream
) {
    TORCH_CHECK(top_k <= TOP_K_MAX, "top_k must be less than or equal to TOP_K_MAX");
    TORCH_CHECK(hidden_size % (8 * kWarpsPerBlock) == 0, "hidden_size must be divisible by 8 * kWarpsPerBlock");
    TORCH_CHECK(world_size_merged > 0, "world_size_merged must be greater than 0");
    TORCH_CHECK(world_size_merged <= MAX_WORLD_SIZE_MERGED,
        "world_size_merged (", world_size_merged, ") exceeds MAX_WORLD_SIZE_MERGED (", MAX_WORLD_SIZE_MERGED, ")");

    int num_token_chunks = std::ceil((float)num_tokens / WARP_SIZE);
    dim3 grid_dim(num_token_chunks, world_size_merged, 1);
    dim3 block_dim(WARP_SIZE, kWarpsPerBlock, 1);
    kernel_build_data_volume<<<grid_dim, block_dim, 0, stream>>>(
        pre_dispatch_data_volume,
        pre_dispatch_topk_indices,
        pre_dispatch_routing_weights,
        hidden_states,
        topk_indices,
        routing_weights,
        per_element_mapping,
        num_tokens_after_pre_dispatch,
        num_tokens,
        top_k,
        hidden_size,
        world_size_merged,
        pre_dispatch_data_volume_stride_0,
        pre_dispatch_data_volume_stride_1,
        pre_dispatch_topk_indices_stride_0,
        pre_dispatch_topk_indices_stride_1,
        pre_dispatch_routing_weights_stride_0,
        pre_dispatch_routing_weights_stride_1,
        hidden_states_stride_0,
        hidden_states_stride_1,
        topk_indices_stride_0,
        topk_indices_stride_1,
        routing_weights_stride_0,
        routing_weights_stride_1,
        per_element_mapping_stride_0,
        per_element_mapping_stride_1
    );
    return cudaGetLastError();
}

}  // namespace pre_dispatch

void pre_dispatch_build_bool_map(
    torch::Tensor pre_dispatch_bool_map, // [num_tokens, world_size_merged]
    torch::Tensor topk_indices, // [num_tokens, top_k]
    torch::Tensor expert_map, // [num_expert_groups, expert_group_size]
    torch::Tensor expert_group_bound  // [world_size_merged, 2]
) {
    
    TORCH_CHECK(pre_dispatch_bool_map.is_cuda());
    TORCH_CHECK(pre_dispatch_bool_map.ndimension() == 2);
    TORCH_CHECK(pre_dispatch_bool_map.scalar_type() == torch::kBool);

    TORCH_CHECK(topk_indices.is_cuda());
    TORCH_CHECK(topk_indices.ndimension() == 2);
    TORCH_CHECK(topk_indices.scalar_type() == torch::kInt16);

    TORCH_CHECK(expert_map.is_cuda());
    TORCH_CHECK(expert_map.ndimension() == 2);
    TORCH_CHECK(expert_map.scalar_type() == torch::kInt16);

    TORCH_CHECK(expert_group_bound.is_cuda());
    TORCH_CHECK(expert_group_bound.ndimension() == 2);
    TORCH_CHECK(expert_group_bound.scalar_type() == torch::kInt16);

    int num_tokens = topk_indices.size(0);
    int top_k = topk_indices.size(1);
    int num_expert_groups = expert_map.size(0);
    int expert_group_size = expert_map.size(1);
    int world_size_merged = expert_group_bound.size(0);

    CUDA_CALL(pre_dispatch::launch_pre_dispatch_build_bool_map(
        pre_dispatch_bool_map.data_ptr<bool>(),
        topk_indices.data_ptr<int16_t>(),
        expert_map.data_ptr<int16_t>(),
        expert_group_bound.data_ptr<int16_t>(),
        num_tokens,
        top_k,
        num_expert_groups,
        expert_group_size,
        world_size_merged,
        pre_dispatch_bool_map.stride(0),
        pre_dispatch_bool_map.stride(1),
        topk_indices.stride(0),
        topk_indices.stride(1),
        expert_map.stride(0),
        expert_map.stride(1),
        expert_group_bound.stride(0),
        expert_group_bound.stride(1),
        at::cuda::getCurrentCUDAStream()));
}

void pre_dispatch_build_data_volume(
    torch::Tensor pre_dispatch_data_volume,
    torch::Tensor pre_dispatch_topk_indices,
    torch::Tensor pre_dispatch_routing_weights,
    torch::Tensor hidden_states,
    torch::Tensor topk_indices,
    torch::Tensor routing_weights,
    torch::Tensor per_element_mapping
) {
    
    TORCH_CHECK(pre_dispatch_data_volume.is_cuda());
    TORCH_CHECK(pre_dispatch_data_volume.ndimension() == 2);
    TORCH_CHECK(pre_dispatch_data_volume.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(pre_dispatch_data_volume.stride(1) == 1,
        "pre_dispatch_data_volume must be contiguous on the last dimension");

    TORCH_CHECK(pre_dispatch_topk_indices.is_cuda());
    TORCH_CHECK(pre_dispatch_topk_indices.ndimension() == 2);
    TORCH_CHECK(pre_dispatch_topk_indices.scalar_type() == torch::kInt16);

    TORCH_CHECK(pre_dispatch_routing_weights.is_cuda());
    TORCH_CHECK(pre_dispatch_routing_weights.ndimension() == 2);
    TORCH_CHECK(pre_dispatch_routing_weights.scalar_type() == torch::kBFloat16);

    TORCH_CHECK(hidden_states.is_cuda());
    TORCH_CHECK(hidden_states.ndimension() == 2);
    TORCH_CHECK(hidden_states.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(hidden_states.stride(1) == 1,
        "hidden_states must be contiguous on the last dimension");

    TORCH_CHECK(topk_indices.is_cuda());
    TORCH_CHECK(topk_indices.ndimension() == 2);
    TORCH_CHECK(topk_indices.scalar_type() == torch::kInt16);

    TORCH_CHECK(routing_weights.is_cuda());
    TORCH_CHECK(routing_weights.ndimension() == 2);
    TORCH_CHECK(routing_weights.scalar_type() == torch::kBFloat16);

    TORCH_CHECK(per_element_mapping.is_cuda());
    TORCH_CHECK(per_element_mapping.ndimension() == 2);
    TORCH_CHECK(per_element_mapping.scalar_type() == torch::kInt32);

    TORCH_CHECK(pre_dispatch_data_volume.size(0) == pre_dispatch_topk_indices.size(0) &&
                pre_dispatch_data_volume.size(0) == pre_dispatch_routing_weights.size(0));
    TORCH_CHECK(hidden_states.size(0) == topk_indices.size(0) && \
                topk_indices.size(0) == routing_weights.size(0) && \
                routing_weights.size(0) == per_element_mapping.size(0));
    TORCH_CHECK(pre_dispatch_data_volume.size(1) == hidden_states.size(1));
    TORCH_CHECK(pre_dispatch_topk_indices.size(1) == topk_indices.size(1) &&
                pre_dispatch_topk_indices.size(1) == routing_weights.size(1));

    int num_tokens_after_pre_dispatch = pre_dispatch_data_volume.size(0);
    int top_k = pre_dispatch_topk_indices.size(1);
    int hidden_size = hidden_states.size(1);
    int num_tokens = topk_indices.size(0);
    int world_size_merged = per_element_mapping.size(1);

    CUDA_CALL(pre_dispatch::launch_pre_dispatch_build_data_volume(
        reinterpret_cast<__nv_bfloat16*>(pre_dispatch_data_volume.data_ptr<c10::BFloat16>()),
        pre_dispatch_topk_indices.data_ptr<int16_t>(),
        reinterpret_cast<__nv_bfloat16*>(pre_dispatch_routing_weights.data_ptr<c10::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(hidden_states.data_ptr<c10::BFloat16>()),
        topk_indices.data_ptr<int16_t>(),
        reinterpret_cast<__nv_bfloat16*>(routing_weights.data_ptr<c10::BFloat16>()),
        per_element_mapping.data_ptr<int32_t>(),
        num_tokens_after_pre_dispatch,
        num_tokens,
        top_k,
        hidden_size,
        world_size_merged,
        pre_dispatch_data_volume.stride(0),
        pre_dispatch_data_volume.stride(1),
        pre_dispatch_topk_indices.stride(0),
        pre_dispatch_topk_indices.stride(1),
        pre_dispatch_routing_weights.stride(0),
        pre_dispatch_routing_weights.stride(1),
        hidden_states.stride(0),
        hidden_states.stride(1),
        topk_indices.stride(0),
        topk_indices.stride(1),
        routing_weights.stride(0),
        routing_weights.stride(1),
        per_element_mapping.stride(0),
        per_element_mapping.stride(1),
        at::cuda::getCurrentCUDAStream()));
}

}