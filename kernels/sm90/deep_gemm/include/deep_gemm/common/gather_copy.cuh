#pragma once

#include <cutlass/arch/barrier.h>

#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/common/utils.cuh>

namespace deep_gemm::gather {

// Row-gathering replacement for the A-operand TMA load (the Hexa-MoE "SFD"
// layout: the GEMM reads deduplicated rows through an index instead of a
// materialised, alignment-padded expansion).
//
// TMA cannot gather -- it copies a rectangular tile at a (row, col) origin --
// so the rows are moved with `cp.async` instead, which means reproducing by
// hand the shared-memory layout that TMA would have produced, because the GMMA
// descriptor built by `make_gmma_desc` reads it back.
//
// For a K-major A operand that layout is `LayoutType::B128`: 8-row atoms of 128
// bytes, stacked along MN with a 1024-byte stride (SBO), and inside an atom the
// CUTLASS `Swizzle<3,4,3>` pattern, which on a byte offset `o` is
//
//     o' = o ^ (((o >> 7) & 7) << 4)
//
// Within one atom `o = r * 128 + c * 16 + b`, so `o >> 7 == r` and the swizzle
// reduces to XOR-ing the 16-byte chunk index with the row index:
//
//     byte offset = atom * 1024 + r * 128 + (c ^ r) * 16 + b
//
// A 16-byte chunk is exactly one `cp.async` transfer, so one instruction moves
// one chunk. With BLOCK_K = 64 bfloat16 (= 128 bytes = 8 chunks) a row is 8
// instructions.

// CEILING PROBE ONLY -- results are numerically WRONG when != 1. Divides the
// chunks actually moved, to price what a gather with N-times fewer issued
// instructions would cost (e.g. one 128-byte bulk copy per row instead of eight
// 16-byte ones). Must be 1 for any real run.
#ifndef DG_GATHER_DIVISOR
#define DG_GATHER_DIVISOR 1
#endif
// Companion probe: issue every instruction but let all but 1/N of them fetch
// nothing (`src_bytes = 0` zero-fills without a transfer). Holding bytes equal
// to a DG_GATHER_DIVISOR=N run, the difference is pure issue cost.
#ifndef DG_GATHER_NULLFRAC
#define DG_GATHER_NULLFRAC 1
#endif
// PRICING PROBE, numerically correct either way. 0 restores the pre-hoist
// spelling: read `row_idx` from global memory inside the copy loop, once per
// chunk per K-block, instead of once per M-block into registers. Set it to 0
// (and wipe `DG_JIT_CACHE_DIR` -- the JIT cache key hashes the generated stub,
// not the headers it includes) to reproduce what the hoist is worth.
#ifndef DG_GATHER_HOIST_IDX
#define DG_GATHER_HOIST_IDX 1
#endif

constexpr uint32_t kChunkBytes = 16;

/// Byte offset of chunk `c` of row `m` inside a B128-swizzled `[BLOCK_M, BLOCK_K]` tile.
template <uint32_t BLOCK_K, typename dtype_t>
__device__ __forceinline__ uint32_t b128_swizzled_offset(const uint32_t& m, const uint32_t& c) {
    constexpr uint32_t kRowBytes = BLOCK_K * sizeof(dtype_t);
    DG_STATIC_ASSERT(kRowBytes == 128, "B128 swizzle needs a 128-byte row (BLOCK_K * sizeof == 128)");
    const uint32_t atom = m >> 3, r = m & 7;
    return atom * (8u * kRowBytes) + r * kRowBytes + ((c ^ r) * kChunkBytes);
}

/// Issue one 16-byte global -> shared `cp.async`.
///
/// `src_bytes` is `cp.async`'s source-size operand: when it is smaller than the
/// 16-byte copy size the hardware zero-fills the remainder, so passing 0 turns
/// the instruction into a shared-memory zero-fill at no extra cost. That is how
/// padding rows are handled -- skipping them instead would leave whatever the
/// previous pipeline stage wrote, and DeepGEMM's contract is that the alignment
/// gaps read as zero.
__device__ __forceinline__ void cp_async_16B(uint32_t smem_addr, const void* gmem_ptr, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(valid ? 16u : 0u));
}

/// Arrive on `barrier` once this thread's prior `cp.async` operations have landed.
/// `.noinc` means the barrier's arrive count must already account for this thread.
__device__ __forceinline__ void cp_async_arrive(void* barrier) {
    const uint32_t addr = cute::cast_smem_ptr_to_uint(barrier);
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(addr));
}

/// The per-thread source rows for one gathered `[BLOCK_M, BLOCK_K]` tile.
///
/// **Why this is a separate object rather than a load inside the copy loop.**
/// The index a chunk needs depends only on `m_block`, not on `k_block` -- the
/// same `BLOCK_M` rows are gathered for every K-block of the tile. Reading
/// `row_idx[global_m]` inside the copy loop therefore reissues the identical
/// dependent global load `num_k_blocks` times, and it doubles the instructions
/// on the producer's issue path: a thread moves `kChunksPerRow`-worth of chunks
/// per K-block, so one index load per chunk is one extra instruction per
/// `cp.async`. Reusing the index reduces instruction count on the producer
/// path for each subsequent K-block.
///
/// Hoisting it into registers costs `kTotalChunks / kNumThreads` ints per thread
/// -- eight at BLOCK_M=128, BLOCK_K=64, 128 producer threads -- and no shared
/// memory, so it does not compete with the pipeline stages. The thread's chunk
/// column `c` is invariant too (`i = thread_idx + j * kNumThreads` with
/// `kNumThreads` a multiple of `kChunksPerRow`), which is why only the row is
/// stored.
template <uint32_t BLOCK_M, uint32_t BLOCK_K, uint32_t kNumThreads, typename dtype_t>
struct RowPlan {
    static constexpr uint32_t kChunksPerRow = (BLOCK_K * sizeof(dtype_t)) / kChunkBytes;
    static constexpr uint32_t kTotalChunks = BLOCK_M * kChunksPerRow;
    static constexpr uint32_t kChunksPerThread = kTotalChunks / kNumThreads;
    DG_STATIC_ASSERT(kTotalChunks % kNumThreads == 0, "Chunks must divide across the producer threads");

#if DG_GATHER_HOIST_IDX
    int src_row[kChunksPerThread];
#else
    const int* row_idx;
    uint32_t m_base, num_valid_rows;
#endif

    /// Read this thread's `kChunksPerThread` source rows once per M-block.
    /// A negative entry (or a row past `num_valid_rows`) is alignment padding.
    __device__ __forceinline__ void load(const int* row_idx_, const uint32_t& m_base_,
                                         const uint32_t& num_valid_rows_,
                                         const uint32_t& thread_idx) {
#if DG_GATHER_HOIST_IDX
        #pragma unroll
        for (uint32_t j = 0; j < kChunksPerThread; ++ j) {
            const uint32_t global_m = m_base_ + (thread_idx + j * kNumThreads) / kChunksPerRow;
            src_row[j] = global_m < num_valid_rows_ ? row_idx_[global_m] : -1;
        }
#else
        row_idx = row_idx_, m_base = m_base_, num_valid_rows = num_valid_rows_;
#endif
    }

    /// Source row for this thread's `j`-th chunk, whose flat chunk index is `i`.
    __device__ __forceinline__ int row(const uint32_t& j, const uint32_t& i) const {
#if DG_GATHER_HOIST_IDX
        return src_row[j];
#else
        const uint32_t global_m = m_base + i / kChunksPerRow;
        return global_m < num_valid_rows ? row_idx[global_m] : -1;
#endif
    }
};

/// Gather `BLOCK_M` rows of A into one pipeline stage's shared-memory tile.
///
/// Threads `[0, kNumThreads)` of the producer warp-group cooperate; `plan` must
/// have been loaded for this M-block by the same threads.
template <uint32_t BLOCK_M, uint32_t BLOCK_K, uint32_t kNumThreads, typename dtype_t>
__device__ __forceinline__ void gather_rows_to_smem(
        dtype_t* smem_tile, const dtype_t* gmem_a,
        const RowPlan<BLOCK_M, BLOCK_K, kNumThreads, dtype_t>& plan,
        const uint32_t& k_base, const uint64_t& lda, const uint32_t& thread_idx) {
    using plan_t = RowPlan<BLOCK_M, BLOCK_K, kNumThreads, dtype_t>;
    constexpr uint32_t kChunksPerRow = plan_t::kChunksPerRow;
    constexpr uint32_t kElemsPerChunk = kChunkBytes / sizeof(dtype_t);

    const uint32_t smem_base = cute::cast_smem_ptr_to_uint(smem_tile);
    #pragma unroll
    for (uint32_t j = 0; j < plan_t::kChunksPerThread / DG_GATHER_DIVISOR; ++ j) {
        const uint32_t i = thread_idx + j * kNumThreads;
        const uint32_t m = i / kChunksPerRow, c = i % kChunksPerRow;
        const int src_row = plan.row(j, i);
        const bool ok = (src_row >= 0) and ((i % DG_GATHER_NULLFRAC) == 0);
        const dtype_t* src = gmem_a + static_cast<uint64_t>(ok ? src_row : 0) * lda
                                    + k_base + c * kElemsPerChunk;
        cp_async_16B(smem_base + b128_swizzled_offset<BLOCK_K, dtype_t>(m, c), src, ok);
    }
}

} // namespace deep_gemm::gather
