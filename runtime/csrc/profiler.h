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

#define MAX_TOP_K 16

#define CUDA_CALL(code)					    \
  do {                                                      \
    cudaError_t status = code;                              \
    std::string err = cudaGetErrorString(status);           \
    TORCH_CHECK(status == cudaSuccess, err);		    \
  } while (0)

namespace hexa_moe {
namespace profiler {

__global__ void kernel_build_vector(
    int32_t * __restrict__ vector,
    const int32_t * __restrict__ selected_experts,
    int kTokensPerBlock,
    int num_tokens,
    int top_k,
    int num_experts,
    const int vector_stride_0,
    const int selected_experts_stride_0,
    const int selected_experts_stride_1
) {
    int32_t local_selected_experts[MAX_TOP_K] = {0};
    int token_chunk_start = kTokensPerBlock * blockIdx.x + threadIdx.x;
    if (token_chunk_start < num_tokens) {
        for (int i = 0; i < top_k; i += 1) {
            local_selected_experts[i] = \
                selected_experts[token_chunk_start * selected_experts_stride_0 + i * selected_experts_stride_1];
        }
        for (int i = 0; i < top_k; i += 1) {
            at::native::fastAtomicAdd(
                vector,
                static_cast<int>(local_selected_experts[i] * vector_stride_0),
                num_experts,
                static_cast<int32_t>(1),
                true
            );
        }
    }
}

__global__ void kernel_build_graph(
    int32_t * __restrict__ graph,
    const int32_t * __restrict__ selected_experts,
    int kTokensPerBlock,
    int num_tokens,
    int top_k,
    int num_experts,
    const int graph_stride_0,
    const int graph_stride_1,
    const int selected_experts_stride_0,
    const int selected_experts_stride_1
) {
    int32_t local_selected_experts[MAX_TOP_K] = {0};
    int token_chunk_start = kTokensPerBlock * blockIdx.x + threadIdx.x;
    if (token_chunk_start < num_tokens) {
        for (int i = 0; i < top_k; i += 1) {
            local_selected_experts[i] = \
                selected_experts[token_chunk_start * selected_experts_stride_0 + i * selected_experts_stride_1];
        }
        for (int i = 0; i < top_k; i += 1) {
            for (int j = 0; j < top_k; j += 1) {
                if (j != i) {
                    at::native::fastAtomicAdd(
                        graph,
                        static_cast<int>(local_selected_experts[i]) * num_experts + static_cast<int>(local_selected_experts[j]),
                        num_experts * num_experts,
                        static_cast<int32_t>(1),
                        true
                    );
                }
            }
        }
    }
}

cudaError_t launch_build_vector(
    int32_t * __restrict__ vector,
    const int32_t * __restrict__ selected_experts,
    const int num_tokens,
    const int top_k,
    const int num_experts,
    const int vector_stride_0,
    const int selected_experts_stride_0,
    const int selected_experts_stride_1,
    cudaStream_t stream
) {
    const int kTokensPerBlock = 128;
    int num_tok_chunks = std::ceil((float)num_tokens / kTokensPerBlock);
    dim3 grid_dim(num_tok_chunks, 1, 1);
    dim3 block_dim(kTokensPerBlock, 1, 1);
    kernel_build_vector<<<grid_dim, block_dim, 0, stream>>>(
        vector,
        selected_experts,
        kTokensPerBlock,
        num_tokens,
        top_k,
        num_experts,
        vector_stride_0,
        selected_experts_stride_0,
        selected_experts_stride_1
    );
    return cudaGetLastError();
}

cudaError_t launch_build_graph(
    int32_t * __restrict__ graph,
    const int32_t * __restrict__ selected_experts,
    const int num_tokens,
    const int top_k,
    const int num_experts,
    const int graph_stride_0,
    const int graph_stride_1,
    const int selected_experts_stride_0,
    const int selected_experts_stride_1,
    cudaStream_t stream
) {
    const int kTokensPerBlock = 128;
    int num_tok_chunks = std::ceil((float)num_tokens / kTokensPerBlock);
    dim3 grid_dim(num_tok_chunks, 1, 1);
    dim3 block_dim(kTokensPerBlock, 1, 1);
    kernel_build_graph<<<grid_dim, block_dim, 0, stream>>>(
        graph,
        selected_experts,
        kTokensPerBlock,
        num_tokens,
        top_k,
        num_experts,
        graph_stride_0,
        graph_stride_1,
        selected_experts_stride_0,
        selected_experts_stride_1
    );
    return cudaGetLastError();
}
}

void build_vector(
    torch::Tensor vector,
    torch::Tensor selected_experts,
    int num_tokens,
    int top_k,
    int num_experts,
    int vector_stride_0,
    int selected_experts_stride_0,
    int selected_experts_stride_1
) {
    TORCH_CHECK(vector.is_cuda());
    TORCH_CHECK(vector.ndimension() == 1);
    TORCH_CHECK(vector.scalar_type() == torch::kInt32);
    TORCH_CHECK(vector.numel() == num_experts);

    TORCH_CHECK(selected_experts.is_cuda());
    TORCH_CHECK(selected_experts.ndimension() == 2);
    TORCH_CHECK(selected_experts.scalar_type() == torch::kInt32);
    TORCH_CHECK(selected_experts.size(0) == num_tokens);
    TORCH_CHECK(selected_experts.size(1) == top_k);

    TORCH_CHECK(top_k <= MAX_TOP_K, "top_k must be less than or equal to MAX_TOP_K");

    CUDA_CALL(profiler::launch_build_vector(
            vector.data_ptr<int32_t>(),
            selected_experts.data_ptr<int32_t>(),
            num_tokens,
            top_k,
            num_experts,
            vector_stride_0,
            selected_experts_stride_0,
            selected_experts_stride_1,
            at::cuda::getCurrentCUDAStream()
    ));

    return;
}

void build_graph(
    torch::Tensor graph,
    torch::Tensor selected_experts,
    int num_tokens,
    int top_k,
    int num_experts,
    int graph_stride_0,
    int graph_stride_1,
    int selected_experts_stride_0,
    int selected_experts_stride_1
) {
    TORCH_CHECK(graph.is_cuda());
    TORCH_CHECK(graph.ndimension() == 2);
    TORCH_CHECK(graph.scalar_type() == torch::kInt32);
    TORCH_CHECK(graph.size(0) == num_experts);
    TORCH_CHECK(graph.size(1) == num_experts);

    TORCH_CHECK(selected_experts.is_cuda());
    TORCH_CHECK(selected_experts.ndimension() == 2);
    TORCH_CHECK(selected_experts.scalar_type() == torch::kInt32);
    TORCH_CHECK(selected_experts.size(0) == num_tokens);
    TORCH_CHECK(selected_experts.size(1) == top_k);

    TORCH_CHECK(top_k <= MAX_TOP_K, "top_k must be less than or equal to MAX_TOP_K");

    CUDA_CALL(profiler::launch_build_graph(
        graph.data_ptr<int32_t>(),
        selected_experts.data_ptr<int32_t>(),
        num_tokens,
        top_k,
        num_experts,
        graph_stride_0,
        graph_stride_1,
        selected_experts_stride_0,
        selected_experts_stride_1,
        at::cuda::getCurrentCUDAStream()
    ));

    return;
}

}