#include <cstdint>
#include <vector>

#include <c10/util/BFloat16.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DISPATCH_CUDA_CALL(code)                    \
  do {                                              \
    cudaError_t status = code;                      \
    std::string err = cudaGetErrorString(status);   \
    TORCH_CHECK(status == cudaSuccess, err);        \
  } while (0)

namespace hexa_moe {
namespace dispatch_fusion {

constexpr int kDispatchFusionThreads = 256;

__global__ void kernel_dispatch_fuse_payload(
    __nv_bfloat16* __restrict__ fused_payload,
    const __nv_bfloat16* __restrict__ hidden_states,
    const int16_t* __restrict__ topk_indices,
    const __nv_bfloat16* __restrict__ routing_weights,
    int num_tokens,
    int hidden_size,
    int top_k,
    int fused_stride_0,
    int fused_stride_1,
    int hidden_stride_0,
    int hidden_stride_1,
    int topk_stride_0,
    int topk_stride_1,
    int rw_stride_0,
    int rw_stride_1) {
  int token_idx = blockIdx.x;
  int lane = threadIdx.x;

  if (token_idx >= num_tokens) {
    return;
  }

  const int fused_width = hidden_size + 2 * top_k;
  for (int j = lane; j < fused_width; j += blockDim.x) {
    const int out_offset = token_idx * fused_stride_0 + j * fused_stride_1;
    if (j < hidden_size) {
      const int in_offset = token_idx * hidden_stride_0 + j * hidden_stride_1;
      fused_payload[out_offset] = hidden_states[in_offset];
    } else if (j < hidden_size + top_k) {
      const int k = j - hidden_size;
      const int in_offset = token_idx * topk_stride_0 + k * topk_stride_1;
      fused_payload[out_offset] = __float2bfloat16(static_cast<float>(topk_indices[in_offset]));
    } else {
      const int k = j - hidden_size - top_k;
      const int in_offset = token_idx * rw_stride_0 + k * rw_stride_1;
      fused_payload[out_offset] = routing_weights[in_offset];
    }
  }
}

__global__ void kernel_dispatch_unfuse_payload(
    const __nv_bfloat16* __restrict__ fused_payload,
    __nv_bfloat16* __restrict__ hidden_states,
    int16_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ routing_weights,
    int num_tokens,
    int hidden_size,
    int top_k,
    int fused_stride_0,
    int fused_stride_1,
    int hidden_stride_0,
    int hidden_stride_1,
    int topk_stride_0,
    int topk_stride_1,
    int rw_stride_0,
    int rw_stride_1) {
  int token_idx = blockIdx.x;
  int lane = threadIdx.x;

  if (token_idx >= num_tokens) {
    return;
  }

  const int fused_width = hidden_size + 2 * top_k;
  for (int j = lane; j < fused_width; j += blockDim.x) {
    const int in_offset = token_idx * fused_stride_0 + j * fused_stride_1;
    if (j < hidden_size) {
      const int out_offset = token_idx * hidden_stride_0 + j * hidden_stride_1;
      hidden_states[out_offset] = fused_payload[in_offset];
    } else if (j < hidden_size + top_k) {
      const int k = j - hidden_size;
      const int out_offset = token_idx * topk_stride_0 + k * topk_stride_1;
      const float expert_id = __bfloat162float(fused_payload[in_offset]);
      topk_indices[out_offset] = static_cast<int16_t>(__float2int_rn(expert_id));
    } else {
      const int k = j - hidden_size - top_k;
      const int out_offset = token_idx * rw_stride_0 + k * rw_stride_1;
      routing_weights[out_offset] = fused_payload[in_offset];
    }
  }
}

void dispatch_fuse_payload(
    torch::Tensor fused_payload,
    torch::Tensor hidden_states,
    torch::Tensor topk_indices,
    torch::Tensor routing_weights) {
  TORCH_CHECK(fused_payload.is_cuda() && hidden_states.is_cuda() && topk_indices.is_cuda() && routing_weights.is_cuda());
  TORCH_CHECK(fused_payload.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(hidden_states.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(topk_indices.scalar_type() == torch::kInt16);
  TORCH_CHECK(routing_weights.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(fused_payload.ndimension() == 2 && hidden_states.ndimension() == 2 && topk_indices.ndimension() == 2 && routing_weights.ndimension() == 2);
  TORCH_CHECK(hidden_states.size(0) == topk_indices.size(0) && hidden_states.size(0) == routing_weights.size(0));
  TORCH_CHECK(topk_indices.size(1) == routing_weights.size(1));
  TORCH_CHECK(fused_payload.size(0) == hidden_states.size(0));
  TORCH_CHECK(fused_payload.size(1) == hidden_states.size(1) + 2 * topk_indices.size(1));

  const int num_tokens = hidden_states.size(0);
  const int hidden_size = hidden_states.size(1);
  const int top_k = topk_indices.size(1);
  dim3 grid_dim(num_tokens, 1, 1);
  dim3 block_dim(kDispatchFusionThreads, 1, 1);

  kernel_dispatch_fuse_payload<<<grid_dim, block_dim, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<__nv_bfloat16*>(fused_payload.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(hidden_states.data_ptr<c10::BFloat16>()),
      topk_indices.data_ptr<int16_t>(),
      reinterpret_cast<__nv_bfloat16*>(routing_weights.data_ptr<c10::BFloat16>()),
      num_tokens,
      hidden_size,
      top_k,
      fused_payload.stride(0),
      fused_payload.stride(1),
      hidden_states.stride(0),
      hidden_states.stride(1),
      topk_indices.stride(0),
      topk_indices.stride(1),
      routing_weights.stride(0),
      routing_weights.stride(1));
  DISPATCH_CUDA_CALL(cudaGetLastError());
}

void dispatch_unfuse_payload(
    torch::Tensor fused_payload,
    torch::Tensor hidden_states,
    torch::Tensor topk_indices,
    torch::Tensor routing_weights) {
  TORCH_CHECK(fused_payload.is_cuda() && hidden_states.is_cuda() && topk_indices.is_cuda() && routing_weights.is_cuda());
  TORCH_CHECK(fused_payload.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(hidden_states.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(topk_indices.scalar_type() == torch::kInt16);
  TORCH_CHECK(routing_weights.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(fused_payload.ndimension() == 2 && hidden_states.ndimension() == 2 && topk_indices.ndimension() == 2 && routing_weights.ndimension() == 2);
  TORCH_CHECK(hidden_states.size(0) == topk_indices.size(0) && hidden_states.size(0) == routing_weights.size(0));
  TORCH_CHECK(topk_indices.size(1) == routing_weights.size(1));
  TORCH_CHECK(fused_payload.size(0) == hidden_states.size(0));
  TORCH_CHECK(fused_payload.size(1) == hidden_states.size(1) + 2 * topk_indices.size(1));

  const int num_tokens = hidden_states.size(0);
  const int hidden_size = hidden_states.size(1);
  const int top_k = topk_indices.size(1);
  dim3 grid_dim(num_tokens, 1, 1);
  dim3 block_dim(kDispatchFusionThreads, 1, 1);

  kernel_dispatch_unfuse_payload<<<grid_dim, block_dim, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<__nv_bfloat16*>(fused_payload.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(hidden_states.data_ptr<c10::BFloat16>()),
      topk_indices.data_ptr<int16_t>(),
      reinterpret_cast<__nv_bfloat16*>(routing_weights.data_ptr<c10::BFloat16>()),
      num_tokens,
      hidden_size,
      top_k,
      fused_payload.stride(0),
      fused_payload.stride(1),
      hidden_states.stride(0),
      hidden_states.stride(1),
      topk_indices.stride(0),
      topk_indices.stride(1),
      routing_weights.stride(0),
      routing_weights.stride(1));
  DISPATCH_CUDA_CALL(cudaGetLastError());
}

}  // namespace dispatch_fusion
}  // namespace hexa_moe

