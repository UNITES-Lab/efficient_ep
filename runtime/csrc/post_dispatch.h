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
#define MAX_NUM_LOCAL_EXPERTS 64
#define MAX_WORLD_SIZE_MERGED 64
#define kThreadsPerBlock 128


#define CUDA_CALL(code)					             \
  do {                                               \
    cudaError_t status = code;                       \
    std::string err = cudaGetErrorString(status);    \
    TORCH_CHECK(status == cudaSuccess, err);		 \
  } while (0)

namespace hexa_moe {
namespace post_dispatch {


__global__ void kernel_post_dispatch_build_bool_mapping(
    bool * __restrict__ post_dispatch_bool_mapping,
    __nv_bfloat16 * __restrict__ post_dispatch_routing_weights,
    int16_t * __restrict__ topk_indices,
    __nv_bfloat16 * __restrict__ routing_weights,
    int16_t * __restrict__ local_experts,
    int num_tokens,
    int num_local_experts,
    int top_k,
    int post_dispatch_bool_mapping_stride_0,
    int post_dispatch_bool_mapping_stride_1,
    int post_dispatch_routing_weights_stride_0,
    int post_dispatch_routing_weights_stride_1,
    int topk_indices_stride_0,
    int topk_indices_stride_1,
    int routing_weights_stride_0,
    int routing_weights_stride_1,
    int local_experts_stride_0
) {
    int trd_idx = threadIdx.x;  // 0, 1, ..., 31
    int warp_idx = threadIdx.y; // 0, 1, 2, 3
    int thread_idx = warp_idx * WARP_SIZE + trd_idx; // 0, 1, ..., 127
    int token_chunk_start_idx = blockIdx.x * kThreadsPerBlock;
    int this_token_idx = token_chunk_start_idx + thread_idx;

    // Use shared memory for post_dispatch_bool_mapping
    __shared__ int16_t local_experts_shared[MAX_NUM_LOCAL_EXPERTS];

    // Initialize shared memory: int16_t with -1, __nv_bfloat16 with 0.0, bool with 0 (false)
    for (int i = thread_idx; i < MAX_NUM_LOCAL_EXPERTS; i += kThreadsPerBlock) {
        local_experts_shared[i] = -1;
    }
    __syncthreads();

    // Load local_experts from global to shared (num_local_experts elements)
    for (int i = thread_idx; i < num_local_experts; i += kThreadsPerBlock) {
        local_experts_shared[i] = local_experts[i * local_experts_stride_0];
    }
    __syncthreads();

    if (this_token_idx < num_tokens) {
        // Define the local variables for this token using per-thread registers
        bool this_post_dispatch_bool_mapping[MAX_NUM_LOCAL_EXPERTS] = \
            {false};
        __nv_bfloat16 this_post_dispatch_routing_weights[MAX_NUM_LOCAL_EXPERTS] = \
            {__float2bfloat16(0.0f)};
        int16_t this_topk_indices[TOP_K_MAX] = \
            {-1};
        __nv_bfloat16 this_routing_weights[TOP_K_MAX] = \
            {__float2bfloat16(0.0f)};

        for (int i = 0; i < top_k; i += 1) {
            this_topk_indices[i] = 
                topk_indices[this_token_idx * topk_indices_stride_0 + i * topk_indices_stride_1];
            this_routing_weights[i] = 
                routing_weights[this_token_idx * routing_weights_stride_0 + i * routing_weights_stride_1];
        }

        for (int i = 0; i < top_k; i += 1) {
            int16_t this_topk_idx = this_topk_indices[i];
            // Traverse the local experts to index the activated expert
            for (int j = 0; j < num_local_experts; j += 1) {
                if (local_experts_shared[j] == this_topk_idx) {
                    this_post_dispatch_bool_mapping[j] = 
                        true;
                    this_post_dispatch_routing_weights[j] = 
                        this_routing_weights[i];
                    break;
                }
            }
        }

        for (int i = 0; i < num_local_experts; i += 1) {
            post_dispatch_bool_mapping[
                this_token_idx * post_dispatch_bool_mapping_stride_0 + 
                i * post_dispatch_bool_mapping_stride_1] =
                    this_post_dispatch_bool_mapping[i];
            post_dispatch_routing_weights[
                this_token_idx * post_dispatch_routing_weights_stride_0 + 
                i * post_dispatch_routing_weights_stride_1] =
                    this_post_dispatch_routing_weights[i];
        }
    }
}


cudaError_t launch_post_dispatch_build_bool_mapping(
    bool * __restrict__ post_dispatch_bool_mapping,
    __nv_bfloat16 * __restrict__ post_dispatch_routing_weights,
    int16_t * __restrict__ topk_indices,
    __nv_bfloat16 * __restrict__ routing_weights,
    int16_t * __restrict__ local_experts,
    int num_tokens,
    int num_local_experts,
    int top_k,
    int post_dispatch_bool_mapping_stride_0,
    int post_dispatch_bool_mapping_stride_1,
    int post_dispatch_routing_weights_stride_0,
    int post_dispatch_routing_weights_stride_1,
    int topk_indices_stride_0,
    int topk_indices_stride_1,
    int routing_weights_stride_0,
    int routing_weights_stride_1,
    int local_experts_stride_0,
    cudaStream_t stream
) {
    TORCH_CHECK(top_k <= TOP_K_MAX, "top_k must be less than or equal to TOP_K_MAX");
    TORCH_CHECK(num_local_experts <= MAX_NUM_LOCAL_EXPERTS,
        "num_local_experts (", num_local_experts, ") exceeds MAX_NUM_LOCAL_EXPERTS (", MAX_NUM_LOCAL_EXPERTS, ")");

    if (num_tokens == 0) {
        return cudaSuccess;
    }

    int num_token_chunks = std::ceil((float)num_tokens / kThreadsPerBlock);
    dim3 grid_dim(num_token_chunks, 1, 1);
    dim3 block_dim(WARP_SIZE, kWarpsPerBlock, 1);
    kernel_post_dispatch_build_bool_mapping<<<grid_dim, block_dim, 0, stream>>>(
        post_dispatch_bool_mapping,
        post_dispatch_routing_weights,
        topk_indices,
        routing_weights,
        local_experts,
        num_tokens,
        num_local_experts,
        top_k,
        post_dispatch_bool_mapping_stride_0,
        post_dispatch_bool_mapping_stride_1,
        post_dispatch_routing_weights_stride_0,
        post_dispatch_routing_weights_stride_1,
        topk_indices_stride_0,
        topk_indices_stride_1,
        routing_weights_stride_0,
        routing_weights_stride_1,
        local_experts_stride_0
    );

    return cudaGetLastError();
}

} // namespace post_dispatch

void post_dispatch_build_bool_mapping(
    torch::Tensor post_dispatch_bool_mapping, // [num_tokens, num_local_experts]
    torch::Tensor post_dispatch_routing_weights, // [num_tokens, num_local_experts]
    torch::Tensor topk_indices, // [num_tokens, top_k]
    torch::Tensor routing_weights, // [num_tokens, top_k]
    torch::Tensor local_experts // [num_local_experts]
) {
    TORCH_CHECK(post_dispatch_bool_mapping.is_cuda());
    TORCH_CHECK(post_dispatch_routing_weights.is_cuda());
    TORCH_CHECK(topk_indices.is_cuda());
    TORCH_CHECK(routing_weights.is_cuda());
    TORCH_CHECK(local_experts.is_cuda());

    TORCH_CHECK(post_dispatch_bool_mapping.dtype() == torch::kBool);
    TORCH_CHECK(post_dispatch_routing_weights.dtype() == torch::kBFloat16);
    TORCH_CHECK(topk_indices.dtype() == torch::kInt16);
    TORCH_CHECK(routing_weights.dtype() == torch::kBFloat16);
    TORCH_CHECK(local_experts.dtype() == torch::kInt16);

    TORCH_CHECK(post_dispatch_bool_mapping.ndimension() == 2);
    TORCH_CHECK(post_dispatch_routing_weights.ndimension() == 2);
    TORCH_CHECK(topk_indices.ndimension() == 2);
    TORCH_CHECK(routing_weights.ndimension() == 2);
    TORCH_CHECK(local_experts.ndimension() == 1);

    int num_tokens = post_dispatch_bool_mapping.size(0);
    int num_local_experts = post_dispatch_bool_mapping.size(1);
    int top_k = topk_indices.size(1);

    // Check num_tokens
    TORCH_CHECK(num_tokens == topk_indices.size(0));
    TORCH_CHECK(num_tokens == routing_weights.size(0));
    TORCH_CHECK(num_tokens == post_dispatch_routing_weights.size(0));

    // Check num_local_experts
    TORCH_CHECK(num_local_experts == local_experts.numel());
    TORCH_CHECK(num_local_experts == post_dispatch_routing_weights.size(1));

    // Check top_k
    TORCH_CHECK(top_k == routing_weights.size(1));

    CUDA_CALL(post_dispatch::launch_post_dispatch_build_bool_mapping(
        post_dispatch_bool_mapping.data_ptr<bool>(),
        reinterpret_cast<__nv_bfloat16*>(post_dispatch_routing_weights.data_ptr<c10::BFloat16>()),
        topk_indices.data_ptr<int16_t>(),
        reinterpret_cast<__nv_bfloat16*>(routing_weights.data_ptr<c10::BFloat16>()),
        local_experts.data_ptr<int16_t>(),
        num_tokens,
        num_local_experts,
        top_k,
        post_dispatch_bool_mapping.stride(0),
        post_dispatch_bool_mapping.stride(1),
        post_dispatch_routing_weights.stride(0),
        post_dispatch_routing_weights.stride(1),
        topk_indices.stride(0),
        topk_indices.stride(1),
        routing_weights.stride(0),
        routing_weights.stride(1),
        local_experts.stride(0),
        at::cuda::getCurrentCUDAStream()
    ));
}

} // namespace hexa_moe