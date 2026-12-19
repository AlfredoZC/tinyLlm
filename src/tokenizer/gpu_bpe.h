#pragma once

// BPE tokenizer on the GPU: training (pair counting, best pair, merge) and encoding. It learns EXACTLY the
// merges of the CPU tokenizer (bpe_tokenizer.h) and encodes to exactly its token ids: same pair counts (D9),
// same tie-break (D10), same non-overlapping merge (D11). Like the rest of the engine this header compiles
// without CUDA: the .cu file goes through common/cuda_compat.h, which emulates the kernel launches with threads.
//
// The token array lives on the device for the whole training: the text goes up once (one byte per token, a
// kernel widens it to 16 bits) and the final tokens come back once. Per round only the best pair (8 bytes) and
// the new length (4 bytes) travel to the host: the host needs them to stop (D5) and to size the next launches.
//
// Every kernel exists as Naive (what the course teaches first) and Optimized, and has a CPU counterpart that
// the unit tests compare it with (tests/test_gpu_bpe.cu):
//
//   step (gpu_bpe.cu)                          CPU counterpart              mirrors (course)
//   count_pairs Naive                          count_pairs_sequential       ec2/07_histogram/02_race_and_atomic.cu
//                                                                           (one global atomic per position)
//   count_pairs Optimized                      same                         ec2/07_histogram/04_private_shared.cu +
//                                                                           05_coarsening.cu. The course privatizes a
//                                                                           dense histogram of a few bins; this one has
//                                                                           1M bins (4 MB), so the private copy is a
//                                                                           small hash table in shared memory (NEW,
//                                                                           see D74)
//   find_best_pair Naive                       find_best_pair_sequential    ec2/08_reduction/04_shared_memory_kernel.cu
//                                                                           (tree in shared memory) in two launches
//                                                                           like 07_two_stage_warp_kernel.cu
//   find_best_pair Optimized                   same                         ec2/08_reduction/06_warp_level_kernel.cu +
//                                                                           11_coarsened_max_kernel.cu + one atomic max
//                                                                           per block (08_multi_block_atomic.cu)
//   merge_pair  = mark + scan + scatter        merge_pair_sequential        ec2/10_filter/04_flags_scan_scatter.cu
//   scan Naive (Kogge-Stone, coarsened)                                     ec2/09_scan/02_kogge_stone.cu,
//                                                                           05_coarsened_scan.cu, 06_hierarchical_scan.cu
//   scan Optimized (warp shuffles)                                          same, the warp level with __shfl_up_sync
//   run parity of "aaaa" (max scan of run starts)                           NEW: the course filter has no rule for
//                                                                           overlapping pairs (D11); see D73
//   bytes_to_tokens, scatter                                                elementwise kernels (ec2/01 style)
//
// Naive and Optimized differ in the merge in how the flags are produced and in who adds the tile offsets: Naive writes
// the flags to an array (one kernel), scans it and adds the offsets of the tiles in a kernel; Optimized computes each
// flag while the scan loads its tile (no flags array) and the kernel that reads the scanned array adds the offset of
// the element's tile (D75): two passes over memory and one launch less per scan. Only when the pair is (a, a) is a second
// scan (the start of each run) launched.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "sampling/gpu_sampling.h"  // GpuImpl
#include "tokenizer/bpe_tokenizer.h"

namespace tinyllm {

#ifdef __CUDACC__
constexpr int GPU_BPE_BLOCK_THREADS = 256;
#else
// The emulation runs every thread as an OS thread and every barrier spins (see GPU_SAMPLING_BLOCK_THREADS), and every
// launch starts one OS thread per CUDA thread: on a loaded machine a test of a few thousand launches with 64 threads
// took 5 minutes. One warp (32 threads) halves that and makes the tile small enough that short test sequences cross many
// tile boundaries. The paths that need several warps (the totals of the warps in the scan) run in the CUDA build
// (256 threads), in the tests and under compute-sanitizer.
constexpr int GPU_BPE_BLOCK_THREADS = 32;
#endif

// Elements one block of the scan handles: GPU_BPE_BLOCK_THREADS threads, GPU_BPE_SCAN_ITEMS contiguous elements each.
#ifdef __CUDACC__
constexpr unsigned int GPU_BPE_SCAN_ITEMS = 4;
#else
// Two items per thread: a tile of 64 elements.
constexpr unsigned int GPU_BPE_SCAN_ITEMS = 2;
#endif
constexpr unsigned int GPU_BPE_SCAN_TILE = GPU_BPE_BLOCK_THREADS * GPU_BPE_SCAN_ITEMS;

// Positions counted by one block of the optimized pair counting (and slots of its shared hash table).
constexpr unsigned int GPU_BPE_COUNT_POSITIONS_PER_BLOCK = 4096;
constexpr unsigned int GPU_BPE_COUNT_HASH_SLOTS = 4096;

// The inclusive scan operators of gpu_inclusive_scan (values must be >= 0 for Max: its identity is 0).
enum class GpuScanOp { Sum, Max };

// ---- Step by step, on device pointers (used by the unit tests and the report) ----
// Every function waits for its kernels and throws std::runtime_error if a launch or a kernel failed.
// d_* are device pointers.

// out[i] = in[0] op ... op in[i] for i < n. Any n (several levels of tiles when n > GPU_BPE_SCAN_TILE).
void gpu_inclusive_scan(GpuImpl impl, GpuScanOp op, const int* d_in, int* d_out, unsigned int n);

// Adds into d_counts (vocab * vocab entries, zeroed by the caller) one count per adjacent pair, as
// count_pairs_sequential does. Every token must be < vocab.
void gpu_count_pairs(GpuImpl impl, const TokenId* d_tokens, unsigned int n, unsigned int vocab,
                     unsigned int* d_counts);

// The best pair of the table with the tie-break of pair_beats (D10): the same value as
// find_best_pair_sequential (count 0 and pair (0, 0) when the table is all zeros).
PairCount gpu_find_best_pair(GpuImpl impl, const unsigned int* d_counts, unsigned int vocab);

// Same output and return value as merge_pair_sequential. d_in and d_out must not overlap (D11: runs of the
// same token take pairs at the offsets 0, 2, 4, ... of the run).
unsigned int gpu_merge_pair(GpuImpl impl, const TokenId* d_in, TokenId* d_out, unsigned int n, TokenId left,
                            TokenId right, TokenId new_token);

// ---- Whole training and encoding ----

// Milliseconds spent in each phase of a training or an encoding. The phases of the rounds are measured with
// CUDA events (wall clock in the emulation); upload and download include the copies over PCIe.
struct GpuBpeTimes {
  double uploadMs = 0.0;    // text to the device and widening to 16 bits
  double countMs = 0.0;     // clearing the table and counting pairs, all rounds
  double bestMs = 0.0;      // best-pair reduction, all rounds
  double mergeMs = 0.0;     // mark + scan + scatter, all rounds
  double downloadMs = 0.0;  // final tokens back to the host
  double totalMs = 0.0;     // the whole call, host wall clock (includes the small per-round copies)
  unsigned int rounds = 0;  // merges applied
  double kernelMs() const { return countMs + bestMs + mergeMs; }
};

// Same contract and the same result as trainBpe(text, mergeCount) (merges, mergeCounts and finalTokens equal).
// Throws std::invalid_argument for a vocabulary that does not fit (like trainBpe) or a text of 2^30 bytes or more,
// std::runtime_error on a device error.
TrainingResult trainBpeGpu(GpuImpl impl, const std::string& text, unsigned int mergeCount,
                           GpuBpeTimes* times = nullptr);

// Same tokens as BpeTokenizer(merges).encode(text): every merge in order, each as one pass of gpu_merge_pair
// over the tokens that stay on the device. Throws std::invalid_argument for merges that BpeTokenizer rejects
// because of the ids (a merge may only use ids below its own), std::runtime_error on a device error.
std::vector<TokenId> encodeGpu(GpuImpl impl, const std::vector<MergeRule>& merges, const std::string& text,
                               GpuBpeTimes* times = nullptr);

}  // namespace tinyllm
