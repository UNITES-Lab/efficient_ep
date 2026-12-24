#include <assert.h>
#include <cstdint>
#include <cub/cub.cuh>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <torch/extension.h>
#include <ATen/native/cuda/KernelUtils.cuh>
#include <ATen/cuda/CUDAContext.h>

#define WARP_SIZE 32
#define kWarpsPerBlock 4
#define MAX_NUM_EXPERTS 1024
#define kThreadsPerBlock 128


#define CUDA_CALL(code)					             \
  do {                                               \
    cudaError_t status = code;                       \
    std::string err = cudaGetErrorString(status);    \
    TORCH_CHECK(status == cudaSuccess, err);		 \
  } while (0)

namespace hexa_moe {
namespace moe_workload {


__global__ void kernel_build_workload_vector(
    int32_t * __restrict__ workload_vector,
    const int32_t * __restrict__ topk_indices,
    const int num_tokens,
    const int top_k,
    const int num_experts,
    const int workload_vector_stride_0,
    const int topk_indices_stride_0,
    const int topk_indices_stride_1
) {
    int trd_idx = threadIdx.x;  // 0, 1, ..., 31
    int warp_idx = threadIdx.y; // 0, 1, 2, 3
    int thread_idx = warp_idx * WARP_SIZE + trd_idx;
    int token_idx = blockIdx.x * kThreadsPerBlock + thread_idx;

    // Use shared memory for expert workload summary
    __shared__ int32_t workload_per_expert[MAX_NUM_EXPERTS];

    // Initialize shared workload buffer for this block (only needed range: [0, num_experts))
    for (int e = thread_idx; e < num_experts && e < MAX_NUM_EXPERTS; e += kThreadsPerBlock) {
        workload_per_expert[e] = 0;
    }
    __syncthreads();

    if (token_idx < num_tokens) {
        for (int i = 0; i < top_k; ++i) {
            int32_t this_expert = topk_indices[
                token_idx * topk_indices_stride_0 + i * topk_indices_stride_1
            ];

            assert(this_expert >= 0 && this_expert < num_experts && this_expert < MAX_NUM_EXPERTS);
            // Atomic add on shared-memory counter for this expert
            atomicAdd(&workload_per_expert[this_expert], 1);
        }
    }
    __syncthreads();

    // Write back to global workload_vector using atomic add
    for (int e = thread_idx; e < num_experts && e < MAX_NUM_EXPERTS; e += kThreadsPerBlock) {
        int32_t val = workload_per_expert[e];
        if (val != 0) {
            atomicAdd(&workload_vector[e * workload_vector_stride_0], val);
        }
    }
}


cudaError_t launch_build_workload_vector(
    int32_t * __restrict__ workload_vector,
    const int32_t * __restrict__ topk_indices,
    const int num_tokens,
    const int top_k,
    const int num_experts,
    const int workload_vector_stride_0,
    const int topk_indices_stride_0,
    const int topk_indices_stride_1,
    cudaStream_t stream
) {
    int num_token_chunks = std::ceil((float)num_tokens / kThreadsPerBlock);
    dim3 grid_dim(num_token_chunks, 1, 1);
    dim3 block_dim(WARP_SIZE, kWarpsPerBlock, 1);
    kernel_build_workload_vector<<<grid_dim, block_dim, 0, stream>>>(
        workload_vector,
        topk_indices,
        num_tokens,
        top_k,
        num_experts,
        workload_vector_stride_0,
        topk_indices_stride_0,
        topk_indices_stride_1
    );
    return cudaGetLastError();
}

}

void build_workload_vector(
    torch::Tensor workload_vector,
    torch::Tensor topk_indices
) {
    TORCH_CHECK(workload_vector.is_cuda());
    TORCH_CHECK(workload_vector.ndimension() == 1);
    TORCH_CHECK(workload_vector.scalar_type() == torch::kInt32);

    TORCH_CHECK(topk_indices.is_cuda());
    TORCH_CHECK(topk_indices.ndimension() == 2);
    TORCH_CHECK(topk_indices.scalar_type() == torch::kInt32);

    int num_tokens = topk_indices.size(0);
    int top_k = topk_indices.size(1);
    int num_experts = workload_vector.size(0);

    CUDA_CALL(moe_workload::launch_build_workload_vector(
            workload_vector.data_ptr<int32_t>(),
            topk_indices.data_ptr<int32_t>(),
            num_tokens,
            top_k,
            num_experts,
            workload_vector.stride(0),
            topk_indices.stride(0),
            topk_indices.stride(1),
            at::cuda::getCurrentCUDAStream()
    ));
}

}