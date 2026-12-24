#pragma once

#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/copy_sm100_tma.hpp>
#include <cutlass/arch/barrier.h>

#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/ptx/tma.cuh>

namespace deep_gemm::tma {

template <uint32_t BLOCK_INNER, uint32_t kSwizzleMode, typename dtype_t>
constexpr uint32_t get_inner_block_atom_size() {
    return kSwizzleMode == 0 ? BLOCK_INNER : kSwizzleMode / sizeof(dtype_t);
}

template <uint32_t BLOCK_INNER, uint32_t BLOCK_OUTER,
          uint32_t kSwizzleMode,
          typename dtype_t, bool kIs3DTMA = false>
CUTLASS_DEVICE void
copy(void const* desc_ptr, cutlass::arch::ClusterTransactionBarrier* barrier_ptr,
     dtype_t* smem_ptr, const uint32_t& inner_idx, const uint32_t& outer_idx,
     const uint32_t& num_tma_multicast = 1, const uint32_t& batch_idx = 0) {
    DG_STATIC_ASSERT(static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL) ==
                     static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL), "Invalid cache hint");
    constexpr uint32_t BLOCK_INNER_ATOM = get_inner_block_atom_size<BLOCK_INNER, kSwizzleMode, dtype_t>();

    if constexpr (not kIs3DTMA) {
        if (num_tma_multicast == 1) {
            #pragma unroll
            for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM; ++ i) {
                cute::SM90_TMA_LOAD_2D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                             static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL),
                                             smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM,
                                             inner_idx + i * BLOCK_INNER_ATOM, outer_idx);
            }
        } else {
            #if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000))
                // 2-CTA function will send signals to the leader CTA only
                #pragma unroll
                for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM; ++ i) {
                    cute::SM100_TMA_2SM_LOAD_2D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                                      static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL),
                                                      smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM,
                                                      inner_idx + i * BLOCK_INNER_ATOM, outer_idx);
                }
            #elif (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900))
                if (cute::block_rank_in_cluster() == 0) {
                    #pragma unroll
                    for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM; ++ i) {
                        cute::SM90_TMA_LOAD_MULTICAST_2D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                                               (1 << num_tma_multicast) - 1, static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                                                               smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM,
                                                               inner_idx + i * BLOCK_INNER_ATOM, outer_idx);
                    }
                }
            #endif
        }
    } else {
        if (num_tma_multicast == 1) {
            #pragma unroll
            for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM; ++ i) {
                cute::SM90_TMA_LOAD_3D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                            static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL),
                                            smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM,
                                            inner_idx + i * BLOCK_INNER_ATOM, outer_idx, batch_idx);
            }
        } else {
            #if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000))
                // 2-CTA function will send signals to the leader CTA only
                #pragma unroll
                for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM; ++ i) {
                    cute::SM100_TMA_2SM_LOAD_3D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                                      static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL),
                                                      smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM,
                                                      inner_idx + i * BLOCK_INNER_ATOM, outer_idx, batch_idx);
                }
            #elif (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900))
                if (cute::block_rank_in_cluster() == 0) {
                    #pragma unroll
                    for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM; ++ i) {
                        cute::SM90_TMA_LOAD_MULTICAST_3D::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                                               (1 << num_tma_multicast) - 1, static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                                                               smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM,
                                                               inner_idx + i * BLOCK_INNER_ATOM, outer_idx, batch_idx);
                    }
                }
            #endif
        }
    }
}

// Gathered load of an A tile: `tile::gather4` fetches four rows named by index
// in one instruction, so a `BLOCK_OUTER x BLOCK_INNER` tile costs
// `BLOCK_OUTER / 4` instructions instead of the `BLOCK_OUTER * BLOCK_INNER *
// sizeof(dtype) / 16` `cp.async`s Hopper needs (1024 -> 32 at 128x64 bf16).
//
// Two hardware properties allow this operation to replace `tma::copy`.
//
//   - the swizzle is derived from the destination shared-memory *address*, so
//     consecutive 4-row groups tile the block with the same layout a single
//     tiled TMA would have produced, and the UMMA descriptor is unchanged;
//   - a row index outside `[0, globalDim[1])` reads as zeros, which is exactly
//     what an alignment-padding slot (`row_idx[i] < 0`) needs.
//
// The descriptor must be built with an outer box dim of **1** -- the four rows
// come from the instruction operands, not from the box. A box of 4 encodes
// without complaint and then faults at run time.
template <uint32_t BLOCK_INNER, uint32_t BLOCK_OUTER,
          uint32_t kSwizzleMode, typename dtype_t>
CUTLASS_DEVICE void
gather4_copy(void const* desc_ptr, cutlass::arch::ClusterTransactionBarrier* barrier_ptr,
             dtype_t* smem_ptr, const uint32_t& inner_idx,
             const int* row_idx, const uint32_t& num_valid_rows) {
    // `row_idx` points at shared memory: the caller stages the block's indices
    // there once, so this reads them at L1 latency and, more importantly, does
    // not re-touch global memory on every k-block.
    // One instruction writes 4 rows of `BLOCK_INNER` elements contiguously, so
    // the row stride in shared memory has to be exactly the box row.
    DG_STATIC_ASSERT(kSwizzleMode == BLOCK_INNER * sizeof(dtype_t),
                     "Gathered A needs the swizzle to span exactly one row");
    DG_STATIC_ASSERT(BLOCK_OUTER % 4 == 0, "Gather granularity is 4 rows");

    #pragma unroll
    for (uint32_t r = 0; r < BLOCK_OUTER; r += 4) {
        int4 rows;
        if (r + 3 < num_valid_rows) {
            rows = *reinterpret_cast<const int4*>(row_idx + r);
        } else {
            // Past the end of the index array: -1 gathers a zero row.
            rows.x = (r + 0 < num_valid_rows) ? row_idx[r + 0] : -1;
            rows.y = (r + 1 < num_valid_rows) ? row_idx[r + 1] : -1;
            rows.z = (r + 2 < num_valid_rows) ? row_idx[r + 2] : -1;
            rows.w = (r + 3 < num_valid_rows) ? row_idx[r + 3] : -1;
        }
        ptx::tma_gather4(desc_ptr, *barrier_ptr, smem_ptr + r * BLOCK_INNER,
                         inner_idx, rows,
                         static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL));
    }
}

// The same gather, issued by all 32 lanes of a warp instead of one. Each lane
// takes every 32nd 4-row group; they all `complete_tx` into the same barrier,
// which the caller sizes once with `arrive_and_expect_tx` (the transaction
// count is order-independent within a phase).
template <uint32_t BLOCK_INNER, uint32_t BLOCK_OUTER,
          uint32_t kSwizzleMode, typename dtype_t>
CUTLASS_DEVICE void
gather4_copy_warp(void const* desc_ptr, cutlass::arch::ClusterTransactionBarrier* barrier_ptr,
                  dtype_t* smem_ptr, const uint32_t& inner_idx,
                  const int* row_idx, const uint32_t& lane_idx) {
    DG_STATIC_ASSERT(kSwizzleMode == BLOCK_INNER * sizeof(dtype_t),
                     "Gathered A needs the swizzle to span exactly one row");
    DG_STATIC_ASSERT(BLOCK_OUTER % 4 == 0, "Gather granularity is 4 rows");
    constexpr uint32_t kNumGroups = BLOCK_OUTER / 4;

    #pragma unroll
    for (uint32_t g = lane_idx; g < kNumGroups; g += 32) {
        const int4 rows = *reinterpret_cast<const int4*>(row_idx + g * 4);
        ptx::tma_gather4(desc_ptr, *barrier_ptr, smem_ptr + g * 4 * BLOCK_INNER,
                         inner_idx, rows,
                         static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL));
    }
}

} // namespace deep_gemm::tma
