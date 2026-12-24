#pragma once

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm100_desc.hpp>

#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/gather_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/epilogue/transform.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>
#include <deep_gemm/scheduler/gemm.cuh>

namespace deep_gemm {

// PRICING SWITCH for the vectorised scatter epilogue below. 0 compiles only the
// scalar `red.add.bf16x2` loop. Numerically equivalent either way (the reduce
// order across CTAs is nondeterministic in both). Wipe `DG_JIT_CACHE_DIR` when
// flipping it -- the JIT cache key does not hash the device headers.
#ifndef DG_SCATTER_VEC
#define DG_SCATTER_VEC 1
#endif

/// Transpose a 4x4 block of 32-bit values held across the four lanes of a
/// WGMMA row-quad: on entry lane `q` holds `v[j]` for j = 0..3, on exit it holds
/// what lane `j` held in `v[q]`.
///
/// Two `shfl.bfly` rounds. In each, a lane keeps the two elements whose index
/// agrees with its own in the round's bit and exchanges the other two with its
/// partner -- so only two shuffles per round are live, and which two is a
/// uniform function of the lane, not a dynamic register index.
__device__ __forceinline__ void quad_transpose4(uint32_t (&v)[4], const uint32_t& q) {
    // Round 1 (partner q^1): a lane keeps the two elements whose index agrees
    // with it in bit 0 and overwrites the other two. It sends exactly the two it
    // is about to overwrite, because those are the two the partner needs.
    {
        const bool up = (q & 1) != 0;
        const uint32_t s0 = up ? v[0] : v[1];
        const uint32_t s1 = up ? v[2] : v[3];
        const uint32_t g0 = __shfl_xor_sync(0xffffffffu, s0, 1);
        const uint32_t g1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        // Uniform-per-lane selects, so the shuffles above stay convergent.
        (up ? v[0] : v[1]) = g0;
        (up ? v[2] : v[3]) = g1;
    }
    // Round 2 (partner q^2), same rule one bit up.
    {
        const bool up = (q & 2) != 0;
        const uint32_t s0 = up ? v[0] : v[2];
        const uint32_t s1 = up ? v[1] : v[3];
        const uint32_t g0 = __shfl_xor_sync(0xffffffffu, s0, 2);
        const uint32_t g1 = __shfl_xor_sync(0xffffffffu, s1, 2);
        (up ? v[0] : v[2]) = g0;
        (up ? v[1] : v[3]) = g1;
    }
}

template <cute::UMMA::Major kMajorA, cute::UMMA::Major kMajorB,
          uint32_t SHAPE_M, uint32_t SHAPE_N, uint32_t SHAPE_K,
          uint32_t kNumGroups,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K_,
          uint32_t kSwizzleAMode, uint32_t kSwizzleBMode, uint32_t kSwizzleDMode,
          uint32_t kNumStages_,
          uint32_t kNumTMAThreads, uint32_t kNumMathThreads,
          uint32_t kNumTMAMulticast, bool kIsTMAMulticastOnA,
          uint32_t kNumSMs,
          GemmType kGemmType, bool kWithAccumulation,
          bool kGatherA, bool kFuseSwiGLU, bool kScatterD,
          typename cd_dtype_t>
CUTLASS_GLOBAL __launch_bounds__(kNumTMAThreads + kNumMathThreads, 1) void
sm90_bf16_gemm_impl(int* grouped_layout,
                    const int* a_gather_idx,
                    const cutlass::bfloat16_t* a_gather_ptr,
                    uint64_t a_gather_lda,
                    const float* swiglu_row_scale,
                    const int* d_scatter_idx,
                    const uint8_t* d_scatter_single,
                    cutlass::bfloat16_t* d_scatter_ptr,
                    uint64_t d_scatter_ldd,
                    // Optional zero-fill of an *unrelated* buffer, ridden along
                    // on the producer warps this kernel has no role for. See
                    // the fill site below for why it lives here.
                    uint8_t* zero_fill_ptr,
                    uint64_t zero_fill_bytes,
                    uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
                    const __grid_constant__ cute::TmaDescriptor tensor_map_a,
                    const __grid_constant__ cute::TmaDescriptor tensor_map_b,
                    const __grid_constant__ cute::TmaDescriptor tensor_map_cd) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)
    // Enlarge `BLOCK_K` for some cases
    // NOTES: this is for reducing the `warpgroup_wait<0>()` overhead
    constexpr uint32_t kDoMergeStages =
        kNumStages_ >= 10 and
        kGemmType == GemmType::Normal and
        kMajorA == cute::UMMA::Major::K and kMajorB == cute::UMMA::Major::K and
        kNumMathThreads == 128;
    // Ensure there are at least `kNumMinStages` stages after merge
    constexpr uint32_t kNumMinStages = 5;
    constexpr uint32_t kNumStagesPerMerge = kDoMergeStages ? kNumStages_ / kNumMinStages : 1;
    constexpr uint32_t BLOCK_K = BLOCK_K_ * kNumStagesPerMerge;
    constexpr uint32_t kNumStages = kNumStages_ / kNumStagesPerMerge;

    // Types
    using WGMMA = typename mma::sm90::BF16MMASelector<BLOCK_N, kMajorA, kMajorB>::type;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    DG_STATIC_ASSERT(BLOCK_M % WGMMA::M == 0 or BLOCK_M < WGMMA::M, "Invalid block size");

    // C/D type: BF16 and FP32 are supported, with or without accumulation
    DG_STATIC_ASSERT(cute::is_same_v<cd_dtype_t, float> or cute::is_same_v<cd_dtype_t, cutlass::bfloat16_t>, "Invalid C/D data dtype");

    // Overwrite shape constants if the compiler gives
    shape_m = SHAPE_M != 0 ? SHAPE_M : shape_m;
    shape_n = SHAPE_N != 0 ? SHAPE_N : shape_n;
    shape_k = SHAPE_K != 0 ? SHAPE_K : shape_k;

    // Shared memory
    // With a fused SwiGLU the CTA's `BLOCK_N` accumulator columns hold a gate
    // half and an up half that collapse into one output column each, so D is
    // half as wide. B must be laid out so those halves are the matching pair:
    // rows `[gate[b*BLOCK_N/2 : ...], up[b*BLOCK_N/2 : ...]]` per N-block.
    static constexpr uint32_t BLOCK_N_D = kFuseSwiGLU ? BLOCK_N / 2 : BLOCK_N;
    static constexpr uint32_t SMEM_D_SIZE = math::constexpr_align(BLOCK_M * BLOCK_N_D * static_cast<uint32_t>(sizeof(cd_dtype_t)), 1024u);
    static constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(__nv_bfloat16);
    static constexpr uint32_t SMEM_B_SIZE_PER_STAGE = BLOCK_N * BLOCK_K * sizeof(__nv_bfloat16);

    // NOTES: Make sure we have enough shared memory for WGMMA padding
    static constexpr uint32_t WGMMA_A_SIZE_PER_STAGE = WGMMA::M * BLOCK_K * sizeof(__nv_fp8_e4m3);
    DG_STATIC_ASSERT(WGMMA_A_SIZE_PER_STAGE <= SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE * kNumStages, "Memory Out of bound for WGMMA");

    // Configs
    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_a);
        cute::prefetch_tma_descriptor(&tensor_map_b);
        cute::prefetch_tma_descriptor(&tensor_map_cd);
    }
    __syncwarp();

    // Align to 1024 bytes for swizzle-128B
    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    DG_STATIC_ASSERT(SMEM_D_SIZE % 1024 == 0 and SMEM_A_SIZE_PER_STAGE % 1024 == 0 and SMEM_B_SIZE_PER_STAGE % 1024 == 0, 
                     "Shared memory of A/B/D must be aligned to 1024 bytes");

    // D/A/B shared memory
    auto smem_d = reinterpret_cast<cd_dtype_t*>(smem_buffer);
    auto smem_a = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<cutlass::bfloat16_t*>(smem_buffer + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    });

    // Fill barriers
    auto barrier_start_ptr = reinterpret_cast<Barrier*>(smem_buffer + SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE));
    auto full_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (i); });
    auto empty_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumStages + i); });
    // When A is gathered it arrives via `cp.async`, which signals an arrive
    // count rather than a transaction-byte count, so it cannot share
    // `full_barriers` (those are transaction barriers sized for A + B).
    auto a_full_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (2 * kNumStages + i); });

    // Initialize barriers
    if (warp_idx == kNumMathThreads / 32 + 1 and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++ i) {
            full_barriers[i]->init(1);
            empty_barriers[i]->init(kNumTMAMulticast * kNumMathThreads / 32);
            if constexpr (kGatherA)
                a_full_barriers[i]->init(kNumTMAThreads);
        }

        // Make initialized barrier visible in async proxy
        cutlass::arch::fence_barrier_init();
    }

    // Synchronize all threads to make barrier visible in normal memory model
    (kNumTMAMulticast > 1) ? comm::cluster_sync_with_relaxed_arrive() : __syncthreads();

    // Register reconfigurations
    constexpr uint32_t kNumTMARegisters = 48;
    constexpr uint32_t kNumMathRegisters = kNumMathThreads == 128 ? 248 : 224;

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();

    // Block scheduler
    uint32_t m_block_idx, n_block_idx;
    auto scheduler = sched::Scheduler<kGemmType, BLOCK_M, BLOCK_N, kNumGroups, kNumTMAMulticast, kIsTMAMulticastOnA, kNumSMs>(shape_m, shape_n, shape_k, grouped_layout);

    // Pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    if (warp_idx >= kNumMathThreads / 32) {
        // TMA warp-group for loading data
        cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();

        // Zero an unrelated buffer, on the producer warps this kernel has no
        // role for.
        //
        // The producer warp-group is 128 threads (`sm90.hpp`:
        // `num_tma_threads = 128`) and in the TMA path exactly one of its four
        // warps does anything past the prologue: warp 1 initialises the
        // barriers once, warp 2 issues every TMA for the whole persistent loop,
        // and **warps 0 and 3 idle from here to kernel exit**. The scatter-add
        // epilogue's accumuland has to start at zero, and a `torch.zeros` for it
        // needs a separate launch. Warps 0 and 3 of the producer group
        // can zero the destination while this GEMM runs.
        //
        // No barrier is needed: the buffer is unrelated to this GEMM's own
        // operands, so the only ordering the consumer needs is kernel
        // completion, and the fill is placed after `cudaGridDependencySynchronize`
        // so it cannot race a programmatically-dependent predecessor.
        //
        // In the gathered-A path all four producer warps carry the copy loop, so
        // this is not free there -- it delays two of them at startup rather than
        // riding on idle time. Priced separately; the caller decides.
        if (zero_fill_bytes != 0) {
            const uint32_t producer_warp = warp_idx - kNumMathThreads / 32;
            if (producer_warp == 0 or producer_warp == 3) {
                constexpr uint32_t kNumFillThreads = 64;
                const uint32_t fill_tid = (producer_warp == 0 ? 0u : 32u) + lane_idx;
                const uint64_t num_vecs = zero_fill_bytes / sizeof(int4);
                const auto vecs = reinterpret_cast<int4*>(zero_fill_ptr);
                const int4 zero = {0, 0, 0, 0};
                // Keep one vector store in flight per thread.
                for (uint64_t i = blockIdx.x * kNumFillThreads + fill_tid; i < num_vecs;
                     i += static_cast<uint64_t>(gridDim.x) * kNumFillThreads)
                    vecs[i] = zero;
            }
        }

        if constexpr (kGatherA) {
            // A is gathered row by row with `cp.async`, so unlike the TMA path
            // the whole producer warp-group participates: 16 bytes per
            // instruction, `BLOCK_M * BLOCK_K * 2 / 16` of them per stage,
            // spread over `kNumTMAThreads`. B still goes through TMA, issued by
            // a single thread, so the two arrive on separate barriers.
            DG_STATIC_ASSERT(kNumTMAMulticast == 1, "Gathered A does not support TMA multicast");
            DG_STATIC_ASSERT(kMajorA == cute::UMMA::Major::K, "Gathered A must be K-major");
            const uint32_t tma_tid = threadIdx.x - kNumMathThreads;
            gather::RowPlan<BLOCK_M, BLOCK_K, kNumTMAThreads, cutlass::bfloat16_t> row_plan;

            while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
                const auto num_total_k_blocks = math::ceil_div(scheduler.current_shape_k, BLOCK_K);
                // The gathered rows depend on `m_block_idx` alone, so the index
                // reads are hoisted out of the K loop -- see `RowPlan`. Without
                // this every `cp.async` carries a dependent global load of its
                // own, doubling the producer's issue count on a path that is
                // instruction-bound.
                constexpr bool kWithGroupOffsetA = kGemmType == GemmType::MGroupedMasked;
                const auto m_idx = scheduler.template get_global_idx<kWithGroupOffsetA, sched::IndexType::MN>(shape_m, BLOCK_M, m_block_idx);
                row_plan.load(a_gather_idx, m_idx, shape_m, tma_tid);

                for (uint32_t k_block_idx = 0; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx)) {
                    empty_barriers[stage_idx]->wait(phase ^ 1);

                    const auto n_idx = scheduler.template get_global_idx<(kMajorB == cute::UMMA::Major::K), sched::IndexType::MN>(shape_n, BLOCK_N, n_block_idx, m_block_idx);
                    const uint32_t k_a_idx = scheduler.template get_global_idx<false, sched::IndexType::K>(shape_k, BLOCK_K, k_block_idx, m_block_idx);
                    const uint32_t k_b_idx = scheduler.template get_global_idx<(kMajorB == cute::UMMA::Major::MN), sched::IndexType::K>(shape_k, BLOCK_K, k_block_idx, m_block_idx);

                    gather::gather_rows_to_smem<BLOCK_M, BLOCK_K, kNumTMAThreads, cutlass::bfloat16_t>(
                        smem_a[stage_idx], a_gather_ptr, row_plan,
                        k_a_idx, a_gather_lda, tma_tid);
                    gather::cp_async_arrive(a_full_barriers[stage_idx]);

                    if (tma_tid == 0) {
                        auto& full_barrier = *full_barriers[stage_idx];
                        if constexpr (kMajorB == cute::UMMA::Major::K)
                            tma::copy<BLOCK_K, BLOCK_N, kSwizzleBMode, cutlass::bfloat16_t, false>(
                                &tensor_map_b, &full_barrier, smem_b[stage_idx], k_b_idx, n_idx, 1, 0);
                        if constexpr (kMajorB == cute::UMMA::Major::MN)
                            tma::copy<BLOCK_N, BLOCK_K, kSwizzleBMode, cutlass::bfloat16_t, false>(
                                &tensor_map_b, &full_barrier, smem_b[stage_idx], n_idx, k_b_idx, 1, 0);
                        full_barrier.arrive_and_expect_tx(SMEM_B_SIZE_PER_STAGE);
                    }
                }
            }
        } else

        // NOTES: only one thread (or warp) will be used
        // We use the third warp, as warp 0/1 may be doing WGMMA with `BLOCK_M == 32`
        if (warp_idx == kNumMathThreads / 32 + 2 and cute::elect_one_sync()) {
            DG_STATIC_ASSERT(kNumTMAThreads >= 128, "Need at least 128 threads for TMA warp-group");

            // Persistently schedule over blocks
            while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
                // Assign TMA multicast number into A and B
                // NOTES: there may be additional odd rows/columns or cases where multicast is not possible.
                const bool is_tma_multicast_valid = scheduler.is_tma_multicast_valid(m_block_idx);
                const uint32_t num_tma_multicast_a = (kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;
                const uint32_t num_tma_multicast_b = (not kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;
                DG_STATIC_ASSERT(kNumTMAMulticast <= 2, "Scheduler does not support > 2 TMA multicast");

                const auto num_total_k_blocks = math::ceil_div(scheduler.current_shape_k, BLOCK_K);
                for (uint32_t k_block_idx = 0; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx)) {
                    // Wait consumer release
                    empty_barriers[stage_idx]->wait(phase ^ 1);

                    constexpr bool kWithGroupOffsetA = kGemmType == GemmType::MGroupedMasked;
                    auto& full_barrier = *full_barriers[stage_idx];

                    const auto m_idx = scheduler.template get_global_idx<kWithGroupOffsetA, sched::IndexType::MN>(shape_m, BLOCK_M, m_block_idx);
                    const auto n_idx = scheduler.template get_global_idx<(kMajorB == cute::UMMA::Major::K), sched::IndexType::MN>(shape_n, BLOCK_N, n_block_idx, m_block_idx);

                    DG_STATIC_ASSERT(kGemmType == GemmType::Normal or kGemmType == GemmType::KGroupedContiguous or kMajorA == cute::UMMA::Major::K, "Invalid major");
                    uint32_t k_a_idx = scheduler.template get_global_idx<(kMajorA == cute::UMMA::Major::MN), sched::IndexType::K> (
                        shape_k, BLOCK_K, k_block_idx, m_block_idx);
                    uint32_t k_b_idx = scheduler.template get_global_idx<(kMajorB == cute::UMMA::Major::MN), sched::IndexType::K> (
                        shape_k, BLOCK_K, k_block_idx, m_block_idx);

                    // Issue TMAs
                    constexpr bool kIsBatchedMM = (kGemmType == GemmType::Batched);
                    const uint32_t batch_idx = (kIsBatchedMM ? scheduler.current_group_idx : 0);
                    if constexpr (kMajorA == cute::UMMA::Major::K)
                        tma::copy<BLOCK_K, BLOCK_M, kSwizzleAMode, cutlass::bfloat16_t, kIsBatchedMM>(
                            &tensor_map_a, &full_barrier, smem_a[stage_idx], k_a_idx, m_idx, num_tma_multicast_a, batch_idx);
                    if constexpr (kMajorA == cute::UMMA::Major::MN)
                        tma::copy<BLOCK_M, BLOCK_K, kSwizzleAMode, cutlass::bfloat16_t, kIsBatchedMM>(
                            &tensor_map_a, &full_barrier, smem_a[stage_idx], m_idx, k_a_idx, num_tma_multicast_a, batch_idx);
                    if constexpr (kMajorB == cute::UMMA::Major::K)
                        tma::copy<BLOCK_K, BLOCK_N, kSwizzleBMode, cutlass::bfloat16_t, kIsBatchedMM>(
                            &tensor_map_b, &full_barrier, smem_b[stage_idx], k_b_idx, n_idx, num_tma_multicast_b, batch_idx);
                    if constexpr (kMajorB == cute::UMMA::Major::MN)
                        tma::copy<BLOCK_N, BLOCK_K, kSwizzleBMode, cutlass::bfloat16_t, kIsBatchedMM>(
                            &tensor_map_b, &full_barrier, smem_b[stage_idx], n_idx, k_b_idx, num_tma_multicast_b, batch_idx);
                    full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);  // NOLINT
                }
            }

            // To safely deconstruct distributed shared barriers, we need another round of empty waits
            if constexpr (kNumTMAMulticast > 1) {
                for (uint32_t i = 0; i < kNumStages; advance_pipeline(i))
                    empty_barriers[stage_idx]->wait(phase ^ 1);
            }
        }
    } else {
        // Math warp-groups for WGMMA
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        // NOTES: use `__shfl_sync` to encourage NVCC to use unified registers
        const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
        
        // Merged stages only happens in NT normal GEMM cases
        constexpr uint32_t BLOCK_ATOM_K = BLOCK_K / kNumStagesPerMerge;
        auto a_desc = mma::sm90::make_gmma_desc<kMajorA, BLOCK_M, BLOCK_ATOM_K, kSwizzleAMode>(smem_a[0], math_wg_idx * WGMMA::M, 0);
        auto b_desc = mma::sm90::make_gmma_desc<kMajorB, BLOCK_N, BLOCK_ATOM_K, kSwizzleBMode>(smem_b[0], 0, 0);
        const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);
        const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);

        while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
            constexpr uint32_t WAVE_BLOCK_M = BLOCK_M <= WGMMA::M ? BLOCK_M : WGMMA::M * 2;
            DG_STATIC_ASSERT(BLOCK_M % WAVE_BLOCK_M == 0, "Invalid block sizes");
            float accum[WGMMA::kNumAccum * (BLOCK_M / WAVE_BLOCK_M)] = {0};

            // Pick threads whose WGMMA results are to be stored in shared memory
            DG_STATIC_ASSERT(BLOCK_M >= 64 or kNumMathThreads == 128, "Only one math warp group for `BLOCK_M < 64`");
            constexpr uint32_t kNumWGMMAStoreThreads = WAVE_BLOCK_M * (128 / WGMMA::M);
            const bool do_wgmma_store = BLOCK_M >= 64 or warp_idx < kNumWGMMAStoreThreads / 32;

            // Empty barrier arrival
            auto empty_barrier_arrive = [&](uint32_t s) {
                if constexpr (kNumTMAMulticast == 1) {
                    lane_idx == 0 ? empty_barriers[s]->arrive() : void();
                } else {
                    auto target_cta = scheduler.is_peer_cta_alive ? lane_idx : cute::block_rank_in_cluster();
                    lane_idx < kNumTMAMulticast ? empty_barriers[s]->arrive(target_cta) : void();
                }
            };

            // TODO: remove some useless computation for unaligned Ms
            const auto num_total_k_blocks = math::ceil_div(scheduler.current_shape_k, BLOCK_K);
            for (uint32_t k_block_idx = 0; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx)) {
                const auto a_desc_base_lo = a_desc_lo + stage_idx * (SMEM_A_SIZE_PER_STAGE / 16);
                const auto b_desc_base_lo = b_desc_lo + stage_idx * (SMEM_B_SIZE_PER_STAGE / 16);

                // Wait TMA arrivals
                full_barriers[stage_idx]->wait(phase);
                // A rides a separate barrier when it is gathered, because
                // `cp.async` signals an arrive count, not transaction bytes.
                if constexpr (kGatherA)
                    a_full_barriers[stage_idx]->wait(phase);

                // Commit WGMMA instructions
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum * (BLOCK_M / WAVE_BLOCK_M); ++ i)
                    ptx::warpgroup_fence_operand(accum[i]);
                ptx::warpgroup_arrive();
                #pragma unroll
                for (uint32_t local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++ local_idx) {
                    auto shifted_accum = accum + WGMMA::kNumAccum * local_idx;
                    #pragma unroll
                    for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++ k) {
                        const uint32_t atom_k_idx = k * WGMMA::K / BLOCK_ATOM_K;
                        a_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<kMajorA, BLOCK_M, BLOCK_ATOM_K, kSwizzleAMode, nv_bfloat16>(
                            a_desc_base_lo, local_idx * WAVE_BLOCK_M, (k * WGMMA::K) % BLOCK_ATOM_K, atom_k_idx * BLOCK_M * BLOCK_ATOM_K);
                        b_desc.reg32_[0] = mma::sm90::advance_gmma_desc_lo<kMajorB, BLOCK_N, BLOCK_ATOM_K, kSwizzleBMode, nv_bfloat16>(
                            b_desc_base_lo, 0, (k * WGMMA::K) % BLOCK_ATOM_K, atom_k_idx * BLOCK_N * BLOCK_ATOM_K);
                        WGMMA::wgmma(a_desc, b_desc, shifted_accum, 1);
                    }
                }
                ptx::warpgroup_commit_batch();
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum * (BLOCK_M / WAVE_BLOCK_M); ++ i)
                    ptx::warpgroup_fence_operand(accum[i]);
                ptx::warpgroup_wait<0>();

                // Notify barrier arrival
                empty_barrier_arrive(stage_idx);
            }

            constexpr uint32_t WGMMA_M_PER_WARP_ = WGMMA::M / 4;
            // Fused SwiGLU: register `r` and register `r + kNumAccum / 2` hold
            // the gate and up values of the same output column -- accumulator
            // group `g` covers columns `(lane % 4) * 2 + 8g`, so columns `j` and
            // `j + BLOCK_N / 2` land in groups `g` and `g + kNumAccum / 8`, in
            // this same thread. No shuffle, no shared memory round trip.
            constexpr uint32_t kNumAccumD = kFuseSwiGLU ? WGMMA::kNumAccum / 2 : WGMMA::kNumAccum;
            if constexpr (kFuseSwiGLU) {
                // Optional per-row scale, folded in here as well. For an MoE
                // this is the router weight: the down projection is linear, so
                // scaling the intermediate is exact, and doing it in the
                // epilogue saves a whole pass over `[rows, intermediate]`.
                const auto scale_m_idx = scheduler.template get_global_idx<
                    kGemmType == GemmType::MGroupedMasked, sched::IndexType::MN>(shape_m, BLOCK_M, m_block_idx);
                #pragma unroll
                for (uint32_t local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++ local_idx) {
                    auto shifted_accum = accum + WGMMA::kNumAccum * local_idx;
                    // A register's row within the block: WGMMA gives lanes rows
                    // `lane / 4` and `lane / 4 + 8`, the latter holding the odd
                    // half of each 4-register group.
                    const uint32_t row_lo = local_idx * WAVE_BLOCK_M + warp_idx * WGMMA_M_PER_WARP_ + lane_idx / 4;
                    float s_lo = 1.0f, s_hi = 1.0f;
                    if (swiglu_row_scale != nullptr) {
                        const uint32_t g_lo = scale_m_idx + row_lo, g_hi = g_lo + 8;
                        s_lo = g_lo < shape_m ? swiglu_row_scale[g_lo] : 0.0f;
                        s_hi = g_hi < shape_m ? swiglu_row_scale[g_hi] : 0.0f;
                    }
                    #pragma unroll
                    for (uint32_t r = 0; r < kNumAccumD; ++ r) {
                        const float g = shifted_accum[r], u = shifted_accum[r + kNumAccumD];
                        // Reciprocal-multiply, not `g / (1.0f + expf(-g))`.
                        // IEEE `div.rn.f32` carries special-case branches for
                        // zero/inf/denormal operands, and an alignment padding
                        // row reaches here with `g == 0` exactly -- the gathered
                        // A path zero-fills those slots, and `do_zero_padding`
                        // does the same for a materialised expansion. The slow
                        // path is per-thread divergent, so one padding row
                        // serialises its whole warp: measured +0.20 ms on a
                        // 40576x1536x2048 grouped GEMM, a per-tile cliff that
                        // appears as soon as *any* padding row is present.
                        // `__frcp_rn` is correctly rounded and branch-free; the
                        // extra rounding is ~1 ulp of FP32, far under the BF16
                        // output's 8-bit mantissa.
                        shifted_accum[r] = (g * __frcp_rn(1.0f + expf(-g))) * u * ((r % 4) < 2 ? s_lo : s_hi);
                    }
                }
            }

            // TMA checks
            constexpr uint32_t kNumElemBytes = sizeof(nv_bfloat16);
            constexpr uint32_t TMA_D_BLOCK_N = kSwizzleDMode == 0 ? BLOCK_N_D : (kSwizzleDMode / kNumElemBytes);
            constexpr uint32_t WGMMA_M_PER_WARP = WGMMA::M / 4;
            DG_STATIC_ASSERT(BLOCK_M % 8 == 0, "Invalid swizzling atom");
            DG_STATIC_ASSERT(BLOCK_N_D % TMA_D_BLOCK_N == 0 and BLOCK_N_D / TMA_D_BLOCK_N <= 32,
                            "Unaligned TMA store or too many TMA store instructions");
            DG_STATIC_ASSERT(TMA_D_BLOCK_N % 8 == 0, "Invalid TMA block N");

            // Skip WGMMA store for the unfilled parts
            if (not do_wgmma_store)
                continue;

            if constexpr (kScatterD) {
                // Hexa-MoE scatter epilogue: reduce straight from the
                // accumulators into the deduplicated (SFD) output instead of
                // writing one expanded row per (token, expert) pair and letting
                // a later combine sum them. `d_scatter_idx[m]` names the
                // destination row; a negative entry is alignment padding.
                //
                // WGMMA hands a lane rows `lane / 4` and `lane / 4 + 8`, and
                // columns `(lane % 4) * 2 + 8i` -- an even column, so each pair
                // of registers is one 4-byte-aligned packed BF16 atomic.
                const auto m_idx = scheduler.template get_global_idx<
                    (not is_m_grouped_contiguous(kGemmType)), sched::IndexType::MN>(shape_m, BLOCK_M, m_block_idx);
                const uint32_t n_out = kFuseSwiGLU ? shape_n / 2 : shape_n;

                // The vectorised form. PTX ISA 8.1 (sm_90 and later) has `.v2`
                // and `.v4` shapes of `red.add` for the packed half types, which
                // move 8 and 16 bytes where the scalar `bf16x2` moves 4.
                // Vector reductions lower the scatter instruction count.
                // H200 measurements for 34048 x 2048 inputs and 22008 output rows
                //
                //   red.add.bf16x2       4 B/inst   0.195 ms   0.71 TB/s
                //   red.add.v2.bf16x2    8 B/inst   0.122      1.14
                //   red.add.v4.bf16x2   16 B/inst   0.087      1.61
                //   plain 16 B store               0.033      4.20
                //
                // 2.24x for the same bytes, so the width is worth having.
                //
                // **Getting 16 contiguous bytes into one lane costs a transpose
                // here, and it did not on SM100.** SM100's non-swap epilogue
                // reads TMEM with `SM100_TMEM_LOAD_32dp32b8x`, which already
                // hands one lane eight consecutive N values of one M row. WGMMA
                // hands a lane only *two* -- columns `(lane % 4) * 2 + 8i` -- so
                // the eight consecutive columns `8i .. 8i + 7` of a row live in
                // the four lanes `lane & ~3 .. lane | 3`, which all share that
                // row (`row = lane / 4`).
                //
                // Predicating three of those four lanes off would not help: a
                // warp issues the instruction either way, so the instruction
                // count is unchanged and only the work drops. What is needed is
                // a 4x4 transpose across the quad over *four* accumulator groups
                // at once, after which every lane owns eight consecutive columns
                // of a different group and all 32 lanes issue a `.v4`. Four
                // `shfl.bfly` per transpose (two rounds, two live registers per
                // round -- the other two are the ones this lane keeps), against
                // six `red` instructions saved.
                //
                // `DG_SCATTER_VEC=0` compiles the scalar loop only, which is how
                // this is priced. The scalar loop is also the runtime fallback
                // for a destination row stride or an N that is not a multiple of
                // eight; `d_scatter_ldd` is the hidden size in every caller here,
                // so it is not taken in practice.
                constexpr bool kVecScatter = (DG_SCATTER_VEC != 0) and
                    (kNumAccumD % 16 == 0) and (BLOCK_N_D % 8 == 0);
                const bool vec_scatter = kVecScatter and
                    (d_scatter_ldd % 8 == 0) and (n_out % BLOCK_N_D == 0);

                #pragma unroll
                for (uint32_t local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++ local_idx) {
                    auto shifted_accum = accum + WGMMA::kNumAccum * local_idx;
                    const uint32_t m_off = local_idx * WAVE_BLOCK_M + warp_idx * WGMMA_M_PER_WARP_ + lane_idx / 4;
                    const uint32_t g0 = m_idx + m_off, g1 = g0 + 8;
                    const int dst0 = g0 < shape_m ? d_scatter_idx[g0] : -1;
                    const int dst1 = g1 < shape_m ? d_scatter_idx[g1] : -1;
                    const bool one0 = d_scatter_single != nullptr and dst0 >= 0
                                      and d_scatter_single[g0] != 0;
                    const bool one1 = d_scatter_single != nullptr and dst1 >= 0
                                      and d_scatter_single[g1] != 0;

                    if constexpr (kVecScatter) {
                    if (vec_scatter) {
                        // `dst0` / `dst1` depend on `lane_idx / 4` only, so they
                        // are uniform across the quad the transpose runs in.
                        const uint32_t q = lane_idx % 4;
                        #pragma unroll
                        for (uint32_t i0 = 0; i0 < kNumAccumD / 4; i0 += 4) {
                            uint32_t lo[4], hi[4];
                            #pragma unroll
                            for (uint32_t j = 0; j < 4; ++ j) {
                                const auto vl = __floats2bfloat162_rn(
                                    shifted_accum[(i0 + j) * 4 + 0], shifted_accum[(i0 + j) * 4 + 1]);
                                const auto vh = __floats2bfloat162_rn(
                                    shifted_accum[(i0 + j) * 4 + 2], shifted_accum[(i0 + j) * 4 + 3]);
                                lo[j] = *reinterpret_cast<const uint32_t*>(&vl);
                                hi[j] = *reinterpret_cast<const uint32_t*>(&vh);
                            }
                            quad_transpose4(lo, q);
                            quad_transpose4(hi, q);
                            // After the transpose lane `q` owns group `i0 + q`,
                            // i.e. columns `8 * (i0 + q) .. + 7` of both rows.
                            const uint32_t col = n_block_idx * BLOCK_N_D + (i0 + q) * 8;
                            if (dst0 >= 0) {
                                if (one0)
                                    asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};\n" ::
                                        "l"(d_scatter_ptr + static_cast<uint64_t>(dst0) * d_scatter_ldd + col),
                                        "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
                                else
                                    asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};\n" ::
                                        "l"(d_scatter_ptr + static_cast<uint64_t>(dst0) * d_scatter_ldd + col),
                                        "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
                            }
                            if (dst1 >= 0) {
                                if (one1)
                                    asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};\n" ::
                                        "l"(d_scatter_ptr + static_cast<uint64_t>(dst1) * d_scatter_ldd + col),
                                        "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
                                else
                                    asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};\n" ::
                                        "l"(d_scatter_ptr + static_cast<uint64_t>(dst1) * d_scatter_ldd + col),
                                        "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
                            }
                        }
                        continue;
                    }
                    }

                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAccumD / 4; ++ i) {
                        const uint32_t col = n_block_idx * BLOCK_N_D + (lane_idx % 4) * 2 + i * 8;
                        if (col + 1 >= n_out)
                            continue;
                        // `red`, not `atom`: `atomicAdd` returns the old value
                        // and the compiler emits the returning form, which pays
                        // for a result nothing reads. Measured 1.16x at these
                        // shapes, same accuracy (both 3.45e-03 against an FP32
                        // reference; they differ only in atomic ordering).
                        if (dst0 >= 0) {
                            const auto v = __floats2bfloat162_rn(shifted_accum[i * 4 + 0], shifted_accum[i * 4 + 1]);
                            asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" ::
                                "l"(d_scatter_ptr + static_cast<uint64_t>(dst0) * d_scatter_ldd + col),
                                "r"(*reinterpret_cast<const uint32_t*>(&v)) : "memory");
                        }
                        if (dst1 >= 0) {
                            const auto v = __floats2bfloat162_rn(shifted_accum[i * 4 + 2], shifted_accum[i * 4 + 3]);
                            asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" ::
                                "l"(d_scatter_ptr + static_cast<uint64_t>(dst1) * d_scatter_ldd + col),
                                "r"(*reinterpret_cast<const uint32_t*>(&v)) : "memory");
                        }
                    }
                }
                continue;
            }

            // Wait last TMA store to be finished
            if (threadIdx.x < BLOCK_N_D / TMA_D_BLOCK_N)
                cute::tma_store_wait<0>();
            cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 0);

            if constexpr (cute::is_same_v<cd_dtype_t, cutlass::bfloat16_t>) {
                // Write back to shared memory using STSM and issue TMA stores
                DG_STATIC_ASSERT(kSwizzleDMode > 0, "Invalid swizzling type");
                DG_STATIC_ASSERT(WGMMA::kNumAccum % 4 == 0, "Invalid STSM x2 vectorization");
                #pragma unroll
                for (uint32_t local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++ local_idx) {
                    auto m_offset = local_idx * WAVE_BLOCK_M;
                    auto shifted_accum = accum + WGMMA::kNumAccum * local_idx;
                    #pragma unroll
                    for (auto i = 0; i < kNumAccumD / 4; ++ i) {
                        // Swizzle or padding into the correct address
                        uint8_t* smem_ptr = nullptr;
                        if constexpr (kSwizzleDMode > 0) {
                            // Calculate the swizzling atom offset and in-atom offset
                            constexpr uint32_t kNumBankGroupBytes = 16;
                            auto atom_offset = i / (TMA_D_BLOCK_N / 8), in_atom_offset = i % (TMA_D_BLOCK_N / 8);

                            // Calculate the index of the bank group to be written in the atom
                            auto bank_group_index = in_atom_offset + lane_idx * (kSwizzleDMode / kNumBankGroupBytes);

                            // Reshape the atom in another view and swizzle
                            //  - original: `(BLOCK_M, kSwizzleDMode / kNumBankGroupBytes)`
                            //  - new: `(BLOCK_M * kSwizzleDMode / kNumBankGroupBytes / 8, 8)`
                            constexpr bool kHasShortcut = (kSwizzleDMode / kNumBankGroupBytes) == 8;
                            auto row = kHasShortcut ? (in_atom_offset / 8 + lane_idx) : (bank_group_index / 8);
                            auto col = kHasShortcut ? (in_atom_offset) : (bank_group_index % 8);
                            col ^= row % (kSwizzleDMode / 16);

                            // Add back into the base pointer
                            // NOTES: think twice before modifying this, as changes may affect the number of instructions
                            smem_ptr = reinterpret_cast<uint8_t*>(smem_d) +                // Base pointer
                                warp_idx * (WGMMA_M_PER_WARP * kSwizzleDMode) +            // Warp offset
                                m_offset * kSwizzleDMode +                                 // Wave offset
                                atom_offset * BLOCK_M * kSwizzleDMode +                    // Swizzle atom offset (constants)
                                row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes; // In-atom offset
                        } else {
                            // No swizzling
                            smem_ptr = reinterpret_cast<uint8_t*>(smem_d + (m_offset + warp_idx * WGMMA_M_PER_WARP + lane_idx) * BLOCK_N_D + i * 8);
                        }

                        // NOTES: only 16 lanes' addresses are used
                        ptx::SM90_U32x2_STSM_N<nv_bfloat162>::copy(
                            __float22bfloat162_rn({shifted_accum[i * 4 + 0], shifted_accum[i * 4 + 1]}),
                            __float22bfloat162_rn({shifted_accum[i * 4 + 2], shifted_accum[i * 4 + 3]}),
                            smem_ptr
                        );
                    }
                }
            } else {
                // Use `st.shared` if STSM is not available
                #pragma unroll
                for (uint32_t local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++ local_idx) {
                    auto m_offset = local_idx * WAVE_BLOCK_M;
                    auto shifted_accum = accum + WGMMA::kNumAccum * local_idx;
                    auto smem_d_0 = reinterpret_cast<float2*>(smem_d + (m_offset + warp_idx * WGMMA_M_PER_WARP + lane_idx / 4 + 0) * BLOCK_N_D + (lane_idx % 4) * 2);
                    auto smem_d_1 = reinterpret_cast<float2*>(smem_d + (m_offset + warp_idx * WGMMA_M_PER_WARP + lane_idx / 4 + 8) * BLOCK_N_D + (lane_idx % 4) * 2);
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAccumD / 4; ++ i) {
                        ptx::st_shared(smem_d_0 + i * 4, make_float2(shifted_accum[i * 4 + 0], shifted_accum[i * 4 + 1]));
                        ptx::st_shared(smem_d_1 + i * 4, make_float2(shifted_accum[i * 4 + 2], shifted_accum[i * 4 + 3]));
                    }
                }
            }
            cute::tma_store_fence();
            cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 0);

            // Use TMA store to write back to global memory
            const auto m_idx = scheduler.template get_global_idx<(not is_m_grouped_contiguous(kGemmType)), sched::IndexType::MN>(shape_m, BLOCK_M, m_block_idx);
            DG_STATIC_ASSERT(kNumWGMMAStoreThreads >= BLOCK_N_D / TMA_D_BLOCK_N, "Too many TMA blocks");
            if (threadIdx.x < BLOCK_N_D / TMA_D_BLOCK_N) {
                auto in_block_n_offset = threadIdx.x * TMA_D_BLOCK_N;
                auto smem_ptr = smem_d + in_block_n_offset * BLOCK_M;
                if constexpr (kGemmType == GemmType::Batched) {
                    using cute_tma_t = cute::conditional_t<kWithAccumulation,
                        cute::SM90_TMA_REDUCE_ADD_3D, cute::SM90_TMA_STORE_3D>;
                    cute_tma_t::copy(&tensor_map_cd, smem_ptr,
                                     n_block_idx * BLOCK_N_D + in_block_n_offset,
                                     m_idx, scheduler.current_group_idx);
                } else {
                    using cute_tma_t = cute::conditional_t<kWithAccumulation,
                        cute::SM90_TMA_REDUCE_ADD_2D, cute::SM90_TMA_STORE_2D>;
                    cute_tma_t::copy(&tensor_map_cd, smem_ptr,
                                     n_block_idx * BLOCK_N_D + in_block_n_offset, m_idx);
                }
                cute::tma_store_arrive();
            }
            __syncwarp();
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_90a");
#endif
}

};  // namespace deep_gemm

#pragma clang diagnostic pop
