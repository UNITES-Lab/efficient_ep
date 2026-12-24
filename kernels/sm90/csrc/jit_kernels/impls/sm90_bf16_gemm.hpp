#pragma once

#include <cstdlib>

#include <torch/python.h>

#include "../../jit/compiler.hpp"
#include "../../jit/kernel_runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/format.hpp"
#include "../heuristics/sm90.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

class SM90BF16GemmRuntime final: public LaunchRuntime<SM90BF16GemmRuntime> {
public:
    struct Args {
        GemmDesc gemm_desc;
        GemmConfig gemm_config;
        LaunchArgs launch_args;

        void *grouped_layout;
        // Hexa-MoE gathered-A path: read rows through an index instead of a
        // materialised expansion. Null `a_gather_idx` selects the TMA path.
        void *a_gather_idx = nullptr;
        void *a_gather_ptr = nullptr;
        uint64_t a_gather_lda = 0;
        bool gather_a = false;
        // Fused SwiGLU epilogue: the CTA folds its gate and up halves into one
        // output column each, so D is `BLOCK_N / 2` wide.
        bool fuse_swiglu = false;
        void *swiglu_row_scale = nullptr;
        // Scatter epilogue: reduce into deduplicated output rows via an index.
        bool scatter_d = false;
        void *d_scatter_idx = nullptr;
        void *d_scatter_single = nullptr;
        void *d_scatter_ptr = nullptr;
        uint64_t d_scatter_ldd = 0;
        // Zero-fill of an unrelated buffer, ridden on the producer warps the
        // TMA path leaves idle. Zero bytes disables it.
        void *zero_fill_ptr = nullptr;
        uint64_t zero_fill_bytes = 0;
        CUtensorMap tensor_map_a;
        CUtensorMap tensor_map_b;
        CUtensorMap tensor_map_cd;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/sm90_bf16_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm90_bf16_gemm_impl<
        {}, {},
        {}, {}, {},
        {},
        {}, {}, {},
        {}, {}, {},
        {},
        {}, {},
        {}, {},
        {},
        {}, {},
        {}, {}, {},
        {}
    >);
}};
)",
        // TODO: add CD dtype
        to_string(args.gemm_desc.major_a), to_string(args.gemm_desc.major_b),
        get_compiled_dim(args.gemm_desc.m, 'm', args.gemm_desc.compiled_dims),
        get_compiled_dim(args.gemm_desc.n, 'n', args.gemm_desc.compiled_dims),
        get_compiled_dim(args.gemm_desc.k, 'k', args.gemm_desc.compiled_dims),
        args.gemm_desc.num_groups,
        args.gemm_config.layout.block_m, args.gemm_config.layout.block_n, args.gemm_config.layout.block_k,
        args.gemm_config.storage_config.swizzle_a_mode,
        args.gemm_config.storage_config.swizzle_b_mode,
        args.gemm_config.storage_config.swizzle_cd_mode,
        args.gemm_config.pipeline_config.num_stages,
        args.gemm_config.launch_config.num_tma_threads, args.gemm_config.launch_config.num_math_threads,
        // TODO: refactor with cluster M/N
        args.gemm_config.layout.get_cluster_size(), args.gemm_config.layout.cluster_n > 1,
        args.gemm_config.launch_config.num_sms,
        to_string(args.gemm_desc.gemm_type), args.gemm_desc.with_accumulation,
        args.gather_a, args.fuse_swiglu, args.scatter_d,
        to_string(args.gemm_desc.cd_dtype));
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        // TODO: optimize `args` copy
        DG_CUDA_UNIFIED_CHECK(launch_kernel(kernel, config,
            args.grouped_layout,
            args.a_gather_idx, args.a_gather_ptr, args.a_gather_lda,
            args.swiglu_row_scale,
            args.d_scatter_idx, args.d_scatter_single, args.d_scatter_ptr, args.d_scatter_ldd,
            args.zero_fill_ptr, args.zero_fill_bytes,
            args.gemm_desc.m, args.gemm_desc.n, args.gemm_desc.k,
            args.tensor_map_a, args.tensor_map_b,
            args.tensor_map_cd));
    }
};

static void sm90_bf16_gemm(const torch::Tensor& a,
                           const torch::Tensor& b,
                           const std::optional<torch::Tensor>& c,
                           const torch::Tensor& d,
                           const int& m, const int& n, const int& k,
                           const cute::UMMA::Major& major_a, const cute::UMMA::Major& major_b,
                           const std::string& compiled_dims) {
    const auto desc = GemmDesc {
        .gemm_type = GemmType::Normal,
        .kernel_type = KernelType::KernelNoSF,
        .m = m, .n = n, .k = k, .num_groups = 1,
        .a_dtype = a.scalar_type(), .b_dtype = b.scalar_type(),
        .cd_dtype = d.scalar_type(),
        .major_a = major_a, .major_b = major_b,
        .with_accumulation = c.has_value(),
        .num_sms = device_runtime->get_num_sms(),
        .tc_util = device_runtime->get_tc_util(), .compiled_dims = compiled_dims
    };
    const auto config = get_best_config<SM90ArchSpec>(desc);

    // Requires no TMA splits
    const auto tensor_map_a = make_tma_a_desc(major_a, a, m, k,
                                              config.storage_config.load_block_m,
                                              config.layout.block_k,
                                              static_cast<int>(a.stride(get_non_contiguous_dim(major_a))), 1,
                                              config.storage_config.swizzle_a_mode);
    const auto tensor_map_b = make_tma_b_desc(major_b, b, n, k,
                                              config.storage_config.load_block_n,
                                              config.layout.block_k,
                                              static_cast<int>(b.stride(get_non_contiguous_dim(major_b))), 1,
                                              config.storage_config.swizzle_b_mode);
    const auto tensor_map_cd = make_tma_cd_desc(d, m, n,
                                                config.storage_config.store_block_m,
                                                config.storage_config.store_block_n,
                                                static_cast<int>(d.stride(-2)), 1,
                                                config.storage_config.swizzle_cd_mode);

    // Launch
    const SM90BF16GemmRuntime::Args& args = {
        .gemm_desc = desc,
        .gemm_config = config,
        .launch_args = LaunchArgs(config.launch_config.num_sms, config.launch_config.num_threads,
                                  config.pipeline_config.smem_size,
                                  config.layout.get_cluster_size()),
        .grouped_layout = nullptr,
        .tensor_map_a = tensor_map_a,
        .tensor_map_b = tensor_map_b,
        .tensor_map_cd = tensor_map_cd,
    };
    const auto code = SM90BF16GemmRuntime::generate(args);
    const auto runtime = compiler->build("sm90_bf16_gemm", code);
    SM90BF16GemmRuntime::launch(runtime, args);
}

// `block_n` pinned for the fused-SwiGLU epilogue, and the resulting weight
// interleave granularity (`block_n / 2`) that callers must lay their expert
// weights out with.
constexpr int kSwiGLUBlockN = 256;
constexpr int kSwiGLUInterleave = kSwiGLUBlockN / 2;

static void sm90_m_grouped_bf16_gemm_contiguous(const torch::Tensor& a,
                                                const torch::Tensor& b,
                                                const torch::Tensor& d,
                                                const torch::Tensor& m_indices,
                                                const int& num_groups, const int& m, const int& n, const int& k,
                                                const cute::UMMA::Major& major_a, const cute::UMMA::Major& major_b,
                                                const std::string& compiled_dims,
                                                const bool& use_psum_layout,
                                                const std::optional<int>& expected_m_for_psum_layout,
                                                const std::optional<torch::Tensor>& a_gather_idx = std::nullopt,
                                                const bool& fuse_swiglu = false,
                                                const std::optional<torch::Tensor>& swiglu_row_scale = std::nullopt,
                                                const std::optional<torch::Tensor>& d_scatter_idx = std::nullopt,
                                                const std::optional<torch::Tensor>& zero_fill = std::nullopt,
                                                const std::optional<torch::Tensor>& d_scatter_single = std::nullopt) {
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K);
    DG_HOST_ASSERT(k % 64 == 0);

    // Gathered A (Hexa-MoE): `a` holds the deduplicated rows and `a_gather_idx`
    // maps each of the `m` logical rows to one of them, so the expanded,
    // alignment-padded copy is never built. A negative index is a padding row.
    const bool gather_a = a_gather_idx.has_value();
    if (gather_a) {
        DG_HOST_ASSERT(a_gather_idx->scalar_type() == torch::kInt32);
        DG_HOST_ASSERT(a_gather_idx->is_contiguous() and a_gather_idx->numel() >= m);
        DG_HOST_ASSERT(a.dim() == 2 and a.stride(1) == 1);
        DG_HOST_ASSERT(a.size(1) == k);
    }

    const auto gemm_type = use_psum_layout ?
        GemmType::MGroupedContiguousWithPsumLayout : GemmType::MGroupedContiguous;

    // Only psum layout can use expected m
    if (expected_m_for_psum_layout)
        DG_HOST_ASSERT(use_psum_layout);

    const auto desc = GemmDesc {
        .gemm_type = gemm_type,
        .kernel_type = KernelType::KernelNoSF,
        .m = m, .n = n, .k = k, .num_groups = num_groups,
        .a_dtype = a.scalar_type(), .b_dtype = b.scalar_type(),
        .cd_dtype = d.scalar_type(),
        .major_a = major_a, .major_b = major_b,
        .with_accumulation = false,
        .num_sms = device_runtime->get_num_sms(),
        .tc_util = device_runtime->get_tc_util(), .compiled_dims = compiled_dims,
        // DG_FORCE_BLOCK_N pins the tile width for experiments. A narrower
        // tile frees the shared memory that `smem_cd` (block_m * block_n) takes
        // and buys pipeline stages, which is the knob the gathered-A path wants:
        // `cp.async` has to be pipelined deeper than TMA to hide the same
        // latency, and the heuristic sizes stages without knowing which load
        // path the kernel will use.
        .forced_block_n = fuse_swiglu ? kSwiGLUBlockN
                        : (std::getenv("DG_FORCE_BLOCK_N")
                           ? std::atoi(std::getenv("DG_FORCE_BLOCK_N")) : 0),
        .expected_m = expected_m_for_psum_layout.value_or(m),
        .expected_n = n, .expected_k = k,
        .expected_num_groups = expected_m_for_psum_layout.has_value() ? num_groups : 1
    };
    auto config = get_best_config<SM90ArchSpec>(desc);

    // `cp.async` cannot be multicast, so a gathered A forces a single-CTA cluster.
    //
    // That is not why the gathered path is slower. `DG_FORCE_CLUSTER1` puts the
    // TMA path under the same restriction, and on an EP4 / 512-expert prefill
    // (40576x1536x2048, 128 groups) the gap does not move: at cluster 1 the
    // materialised-A GEMM is 0.421 ms and the gathered one 0.597 ms, the same
    // 42% that separates them when TMA is allowed its 2-CTA cluster (0.441 vs
    // 0.597). The cost is the load mechanism -- 128 threads computing addresses
    // and issuing 16-byte `cp.async`s while reproducing TMA's B128 swizzle by
    // hand -- not the lost broadcast, so restoring multicast to the gather
    // would buy nothing.
    //
    // The same switch shows the cluster heuristic mis-picking for these shapes:
    // a 2-CTA cluster is *slower* than a single CTA here, 1.251 -> 1.226 ms of
    // end-to-end prefill (3 runs, +-0.002). Left opt-in rather than changed in
    // the heuristic, which would need testing across shapes this repo does not
    // cover.
    if (gather_a or (std::getenv("DG_FORCE_CLUSTER1") != nullptr))
        config.layout.cluster_m = config.layout.cluster_n = 1;

    // A fused SwiGLU stores half the columns, so the D tile -- and its swizzle
    // -- are derived from `block_n / 2`, while A/B and the accumulator keep the
    // full `block_n`.
    if (fuse_swiglu) {
        DG_HOST_ASSERT(config.layout.block_n == kSwiGLUBlockN);
        config.storage_config.store_block_n = config.layout.block_n / 2;
        config.storage_config.swizzle_cd_mode =
            get_swizzle_mode(config.storage_config.store_block_n, c10::elementSize(desc.cd_dtype));
    }
    const int n_out = fuse_swiglu ? n / 2 : n;

    // The scatter epilogue writes rows of a caller-supplied buffer directly, so
    // the D descriptor is unused; `d` is then just a shape carrier.
    if (zero_fill.has_value()) {
        // 16-byte vector stores, so the buffer's byte count must be a multiple
        // of 16. Every use is a `[rows, hidden]` BF16 activation, so this holds.
        DG_HOST_ASSERT(zero_fill->is_contiguous());
        const auto bytes = zero_fill->numel() * c10::elementSize(zero_fill->scalar_type());
        DG_HOST_ASSERT(bytes % 16 == 0);
    }

    const bool scatter_d = d_scatter_idx.has_value();
    if (scatter_d) {
        DG_HOST_ASSERT(d_scatter_idx->scalar_type() == torch::kInt32);
        DG_HOST_ASSERT(d_scatter_idx->is_contiguous() and d_scatter_idx->numel() >= m);
        DG_HOST_ASSERT(d.stride(1) == 1);
    }

    // Requires no TMA splits
    // When gathering, the A descriptor is never used by the kernel; build it
    // over the real (deduplicated) row count so it stays a valid descriptor.
    const auto tensor_map_a = make_tma_a_desc(major_a, a, gather_a ? static_cast<int>(a.size(0)) : m, k,
                                              config.storage_config.load_block_m,
                                              config.layout.block_k,
                                              static_cast<int>(a.stride(get_non_contiguous_dim(major_a))), 1,
                                              config.storage_config.swizzle_a_mode);
    const auto tensor_map_b = make_tma_b_desc(major_b, b, n, k,
                                              config.storage_config.load_block_n,
                                              config.layout.block_k,
                                              static_cast<int>(b.stride(get_non_contiguous_dim(major_b))), num_groups,
                                              config.storage_config.swizzle_b_mode);
    const auto tensor_map_cd = make_tma_cd_desc(d, m, n_out,
                                                config.storage_config.store_block_m,
                                                config.storage_config.store_block_n,
                                                static_cast<int>(d.stride(-2)), 1,
                                                config.storage_config.swizzle_cd_mode);

    // Launch
    const SM90BF16GemmRuntime::Args& args = {
        .gemm_desc = desc,
        .gemm_config = config,
        .launch_args = LaunchArgs(config.launch_config.num_sms, config.launch_config.num_threads,
                                  config.pipeline_config.smem_size,
                                  config.layout.get_cluster_size()),
        .grouped_layout = m_indices.data_ptr(),
        .a_gather_idx = gather_a ? a_gather_idx->data_ptr() : nullptr,
        .a_gather_ptr = gather_a ? a.data_ptr() : nullptr,
        .a_gather_lda = gather_a ? static_cast<uint64_t>(a.stride(0)) : 0,
        .gather_a = gather_a,
        .fuse_swiglu = fuse_swiglu,
        .swiglu_row_scale = swiglu_row_scale.has_value() ? swiglu_row_scale->data_ptr() : nullptr,
        .scatter_d = scatter_d,
        .d_scatter_idx = scatter_d ? d_scatter_idx->data_ptr() : nullptr,
        .d_scatter_single = (scatter_d and d_scatter_single.has_value())
                            ? d_scatter_single->data_ptr() : nullptr,
        .d_scatter_ptr = scatter_d ? d.data_ptr() : nullptr,
        .d_scatter_ldd = scatter_d ? static_cast<uint64_t>(d.stride(0)) : 0,
        .zero_fill_ptr = zero_fill.has_value() ? zero_fill->data_ptr() : nullptr,
        .zero_fill_bytes = zero_fill.has_value()
            ? static_cast<uint64_t>(zero_fill->numel()) * c10::elementSize(zero_fill->scalar_type()) : 0,
        .tensor_map_a = tensor_map_a,
        .tensor_map_b = tensor_map_b,
        .tensor_map_cd = tensor_map_cd,
    };
    const auto code = SM90BF16GemmRuntime::generate(args);
    const auto runtime = compiler->build("sm90_m_grouped_bf16_gemm_contiguous", code);
    SM90BF16GemmRuntime::launch(runtime, args);
}

static void sm90_bf16_m_grouped_gemm_masked(const torch::Tensor& a,
                                            const torch::Tensor& b,
                                            const torch::Tensor& d,
                                            const torch::Tensor& masked_m,
                                            const int& num_groups, const int& m, const int& n, const int& k,
                                            const int& expected_m,
                                            const cute::UMMA::Major& major_a, const cute::UMMA::Major& major_b,
                                            const std::string& compiled_dims) {
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K and major_b == cute::UMMA::Major::K);
    DG_HOST_ASSERT(k % 64 == 0);

    const auto desc = GemmDesc {
        .gemm_type = GemmType::MGroupedMasked,
        .kernel_type = KernelType::KernelNoSF,
        .m = m, .n = n, .k = k, .num_groups = num_groups,
        .a_dtype = a.scalar_type(), .b_dtype = b.scalar_type(),
        .cd_dtype = d.scalar_type(),
        .major_a = major_a, .major_b = major_b,
        .with_accumulation = false,
        .num_sms = device_runtime->get_num_sms(),
        .tc_util = device_runtime->get_tc_util(), .compiled_dims = compiled_dims,
        .expected_m = expected_m, .expected_n = 0, .expected_k = 0, .expected_num_groups = num_groups
    };
    const auto config = get_best_config<SM90ArchSpec>(desc);

    // Requires no TMA splits
    const auto tensor_map_a = make_tma_a_desc(major_a, a, m, k,
                                              config.storage_config.load_block_m,
                                              config.layout.block_k,
                                              static_cast<int>(a.stride(get_non_contiguous_dim(major_a))), num_groups,
                                              config.storage_config.swizzle_a_mode);
    const auto tensor_map_b = make_tma_b_desc(major_b, b, n, k,
                                              config.storage_config.load_block_n,
                                              config.layout.block_k,
                                              static_cast<int>(b.stride(get_non_contiguous_dim(major_b))), num_groups,
                                              config.storage_config.swizzle_b_mode);
    const auto tensor_map_cd = make_tma_cd_desc(d, m, n,
                                                config.storage_config.store_block_m,
                                                config.storage_config.store_block_n,
                                                static_cast<int>(d.stride(-2)), num_groups,
                                                config.storage_config.swizzle_cd_mode);

    // Launch
    const SM90BF16GemmRuntime::Args& args = {
        .gemm_desc = desc,
        .gemm_config = config,
        .launch_args = LaunchArgs(config.launch_config.num_sms, config.launch_config.num_threads,
                                  config.pipeline_config.smem_size,
                                  config.layout.get_cluster_size()),
        .grouped_layout = masked_m.data_ptr(),
        .tensor_map_a = tensor_map_a,
        .tensor_map_b = tensor_map_b,
        .tensor_map_cd = tensor_map_cd,
    };
    const auto code = SM90BF16GemmRuntime::generate(args);
    const auto runtime = compiler->build("sm90_bf16_m_grouped_gemm_masked", code);
    SM90BF16GemmRuntime::launch(runtime, args);
}

static void sm90_bf16_k_grouped_gemm(const torch::Tensor& a,
                                     const torch::Tensor& b,
                                     const std::optional<torch::Tensor>& c,
                                     const torch::Tensor& d,
                                     const int& m, const int& n,
                                     const std::vector<int>& ks_cpu, const torch::Tensor& grouped_layout,
                                     const cute::UMMA::Major& major_a, const cute::UMMA::Major& major_b,
                                     const std::string& compiled_dims) {
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::MN and major_b == cute::UMMA::Major::MN);

    int sum_k = 0;
    for (const auto k: ks_cpu) {
        sum_k += k;
        DG_HOST_ASSERT(k % 128 == 0);
    }
    const auto num_groups = static_cast<int>(ks_cpu.size());

    // Get config using max K for better performance
    const auto max_k = *std::max_element(ks_cpu.begin(), ks_cpu.end());
    const auto desc = GemmDesc {
        .gemm_type = GemmType::KGroupedContiguous,
        .kernel_type = KernelType::KernelNoSF,
        .m = m, .n = n, .k = sum_k, .num_groups = num_groups,
        .a_dtype = a.scalar_type(), .b_dtype = b.scalar_type(),
        .cd_dtype = d.scalar_type(),
        .major_a = major_a, .major_b = major_b,
        .with_accumulation = c.has_value(),
        .num_sms = device_runtime->get_num_sms(),
        .tc_util = device_runtime->get_tc_util(), .compiled_dims = compiled_dims,
        .expected_m = m, .expected_n = n, .expected_k = max_k, .expected_num_groups = num_groups
    };
    const auto config = get_best_config<SM90ArchSpec>(desc);

    // Create tensor descriptors
    const auto tensor_map_a = make_tma_a_desc(cute::UMMA::Major::MN, a, m, sum_k,
                                              config.storage_config.load_block_m,
                                              config.layout.block_k,
                                              static_cast<int>(a.stride(0)), 1,
                                              config.storage_config.swizzle_a_mode);
    const auto tensor_map_b = make_tma_b_desc(cute::UMMA::Major::MN, b, n, sum_k,
                                              config.storage_config.load_block_n,
                                              config.layout.block_k,
                                              static_cast<int>(b.stride(0)), 1,
                                              config.storage_config.swizzle_b_mode);
    const auto tensor_map_cd = make_tma_cd_desc(d, m, n,
                                                config.storage_config.store_block_m,
                                                config.storage_config.store_block_n,
                                                static_cast<int>(d.stride(1)), num_groups,
                                                config.storage_config.swizzle_cd_mode);

    // Launch kernel
    const SM90BF16GemmRuntime::Args& args = {
        .gemm_desc = desc,
        .gemm_config = config,
        .launch_args = LaunchArgs(config.launch_config.num_sms, config.launch_config.num_threads,
                                  config.pipeline_config.smem_size,
                                  config.layout.get_cluster_size()),
        .grouped_layout = grouped_layout.data_ptr(),
        .tensor_map_a = tensor_map_a,
        .tensor_map_b = tensor_map_b,
        .tensor_map_cd = tensor_map_cd,
    };
    const auto code = SM90BF16GemmRuntime::generate(args);
    const auto runtime = compiler->build("sm90_bf16_k_grouped_gemm", code);
    SM90BF16GemmRuntime::launch(runtime, args);
}

static void sm90_bf16_bhr_hdr_bhd(const torch::Tensor& tensor_a,
                                  const torch::Tensor& tensor_b,
                                  const torch::Tensor& tensor_d,
                                  const int& b, const int& h, const int& r, const int& d,
                                  const std::string& compiled_dims = "nk") {
    const auto desc = GemmDesc {
        .gemm_type = GemmType::Batched,
        .kernel_type = KernelType::KernelNoSF,
        .m = b, .n = d, .k = r, .num_groups = h,
        .a_dtype = tensor_a.scalar_type(), .b_dtype = tensor_b.scalar_type(),
        .cd_dtype = tensor_d.scalar_type(),
        .major_a = cute::UMMA::Major::K, .major_b = cute::UMMA::Major::K,
        .with_accumulation = false,
        .num_sms = device_runtime->get_num_sms(),
        .tc_util = device_runtime->get_tc_util(), .compiled_dims = compiled_dims
    };
    const auto config = get_best_config<SM90ArchSpec>(desc);

    const int load_block_m = config.storage_config.load_block_m;
    const auto tensor_map_a = make_tma_3d_desc(tensor_a, r, b, h,
                                               config.layout.block_k, load_block_m, 1,
                                               tensor_a.stride(0), tensor_a.stride(1),
                                               config.storage_config.swizzle_a_mode);
    const int load_block_n = config.storage_config.load_block_n;
    const auto tensor_map_b = make_tma_3d_desc(tensor_b, r, d, h,
                                               config.layout.block_k, load_block_n, 1,
                                               tensor_b.stride(1), tensor_b.stride(0),
                                               config.storage_config.swizzle_b_mode);
    const int store_block_m = config.storage_config.store_block_m;
    const int store_block_n = config.storage_config.store_block_n;
    const auto tensor_map_cd = make_tma_3d_desc(tensor_d, d, b, h,
                                                store_block_n, store_block_m, 1,
                                                tensor_d.stride(0), tensor_d.stride(1),
                                                config.storage_config.swizzle_cd_mode);

    // Launch
    const SM90BF16GemmRuntime::Args& args = {
        .gemm_desc = desc,
        .gemm_config = config,
        .launch_args = LaunchArgs(config.launch_config.num_sms, config.launch_config.num_threads,
                                  config.pipeline_config.smem_size,
                                  config.layout.get_cluster_size()),
        .grouped_layout = nullptr,
        .tensor_map_a = tensor_map_a,
        .tensor_map_b = tensor_map_b,
        .tensor_map_cd = tensor_map_cd,
    };
    const auto code = SM90BF16GemmRuntime::generate(args);
    const auto runtime = compiler->build("sm90_bf16_bhr_hdr_bhd", code);
    SM90BF16GemmRuntime::launch(runtime, args);
}

static void sm90_bf16_bhd_hdr_bhr(const torch::Tensor& tensor_a,
                                  const torch::Tensor& tensor_b,
                                  const torch::Tensor& tensor_d,
                                  const int& b, const int& h, const int& r, const int& d,
                                  const std::string& compiled_dims = "nk") {
    const auto desc = GemmDesc {
        .gemm_type = GemmType::Batched,
        .kernel_type = KernelType::KernelNoSF,
        .m = b, .n = r, .k = d, .num_groups = h,
        .a_dtype = tensor_a.scalar_type(), .b_dtype = tensor_b.scalar_type(),
        .cd_dtype = tensor_d.scalar_type(),
        .major_a = cute::UMMA::Major::K, .major_b = cute::UMMA::Major::MN,
        .with_accumulation = false,
        .num_sms = device_runtime->get_num_sms(),
        .tc_util = device_runtime->get_tc_util(), .compiled_dims = compiled_dims
    };
    const auto config = get_best_config<SM90ArchSpec>(desc);

    const int load_block_m = config.storage_config.load_block_m;
    const auto tensor_map_a = make_tma_3d_desc(tensor_a, d, b, h,
                                               config.layout.block_k, load_block_m, 1,
                                               tensor_a.stride(0), tensor_a.stride(1),
                                               config.storage_config.swizzle_a_mode);
    const int load_block_n = config.storage_config.load_block_n;
    const auto tensor_map_b = make_tma_3d_desc(tensor_b, r, d, h,
                                               load_block_n, config.layout.block_k, 1,
                                               tensor_b.stride(1), tensor_b.stride(0),
                                               config.storage_config.swizzle_b_mode);
    const int store_block_m = config.storage_config.store_block_m;
    const int store_block_n = config.storage_config.store_block_n;
    const auto tensor_map_cd = make_tma_3d_desc(tensor_d, r, b, h,
                                                store_block_n, store_block_m, 1,
                                                tensor_d.stride(0), tensor_d.stride(1),
                                                config.storage_config.swizzle_cd_mode);
    // Launch
    const SM90BF16GemmRuntime::Args& args = {
        .gemm_desc = desc,
        .gemm_config = config,
        .launch_args = LaunchArgs(config.launch_config.num_sms, config.launch_config.num_threads,
                                  config.pipeline_config.smem_size,
                                  config.layout.get_cluster_size()),
        .grouped_layout = nullptr,
        .tensor_map_a = tensor_map_a,
        .tensor_map_b = tensor_map_b,
        .tensor_map_cd = tensor_map_cd,
    };
    const auto code = SM90BF16GemmRuntime::generate(args);
    const auto runtime = compiler->build("sm90_bf16_bhd_hdr_bhr", code);
    SM90BF16GemmRuntime::launch(runtime, args);
}

} // namespace deep_gemm
