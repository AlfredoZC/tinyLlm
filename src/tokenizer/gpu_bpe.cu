// BPE tokenizer kernels: see gpu_bpe.h for the mapping to the CPU functions and to the course files. The
// token array stays on the device during the whole training; the host only reads the best pair and the new length
// of each round.
//
// Convention (D41): kernels are named <step>_<version>_kernel or templated on GpuImpl, the launchers that take
// device pointers are gpu_<step>, __device__ helpers are snake_case.

#include "tokenizer/gpu_bpe.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_compat.h"

namespace tinyllm {

namespace {

constexpr int BLOCK = GPU_BPE_BLOCK_THREADS;
constexpr int WARP = 32;
constexpr int N_WARPS = BLOCK / WARP;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr unsigned ITEMS = GPU_BPE_SCAN_ITEMS;
constexpr unsigned TILE = GPU_BPE_SCAN_TILE;
constexpr unsigned POSITIONS_PER_BLOCK = GPU_BPE_COUNT_POSITIONS_PER_BLOCK;
constexpr unsigned HASH_SLOTS = GPU_BPE_COUNT_HASH_SLOTS;
// Probes of the shared hash table before a pair is counted straight in the global table.
constexpr int MAX_PROBES = 8;
constexpr int EMPTY_SLOT = -1;
// Blocks of the best-pair reduction. The naive version launches this many blocks that stride over the table; the
// optimized one too (one atomic max per block). The same number in both so the versions differ only in how a
// block reduces and how the blocks combine.
#ifdef __CUDACC__
constexpr unsigned BEST_BLOCKS = 256;
#else
constexpr unsigned BEST_BLOCKS = 16;
#endif
// Largest text: the scans and counts use 32-bit indices and the int scans must not overflow.
constexpr size_t MAX_TEXT_BYTES = size_t{1} << 30;

static_assert(BLOCK % WARP == 0, "the warp scans use whole warps");
static_assert(N_WARPS <= WARP, "one total per warp must fit in a warp");
static_assert((HASH_SLOTS & (HASH_SLOTS - 1)) == 0, "the hash uses the high bits of a product: slots must be a power of 2");
static_assert(POSITIONS_PER_BLOCK % BLOCK == 0, "every thread of the counting block handles whole strides");

constexpr unsigned HASH_SHIFT = [] {
  unsigned bits = 0;
  while ((1u << bits) < HASH_SLOTS) {
    ++bits;
  }
  return 32u - bits;
}();

void check(cudaError_t error, const char* what) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
  }
}

template <class Kernel, class... Args>
void launch_blocks(Kernel kernel, unsigned blocks, Args... args) {
  if (blocks < 1) {
    return;
  }
  launch(kernel, dim3(blocks), dim3(BLOCK), args...);
  check(cudaGetLastError(), "kernel launch");
}

void wait_for_kernels() {
  check(cudaDeviceSynchronize(), "kernel execution");
}

// Device memory that is freed when the object goes away (also when an exception leaves the function).
template <class T>
class Device {
 public:
  Device() = default;
  explicit Device(size_t count) { allocate(count); }
  ~Device() { cudaFree(pointer_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  Device(Device&& other) noexcept : pointer_(other.pointer_) { other.pointer_ = nullptr; }
  Device& operator=(Device&& other) noexcept {
    std::swap(pointer_, other.pointer_);
    return *this;
  }
  void allocate(size_t count) {
    cudaFree(pointer_);
    pointer_ = nullptr;
    check(cudaMalloc(&pointer_, (count == 0 ? 1 : count) * sizeof(T)), "cudaMalloc");
  }
  T* get() const { return pointer_; }

 private:
  T* pointer_ = nullptr;
};

// ---------------------------------------------------------------------------------------------------------------
// Widening the text: one byte per token on the way up, 16 bits on the device
// ---------------------------------------------------------------------------------------------------------------

__global__ void bytes_to_tokens_kernel(const unsigned char* bytes, TokenId* tokens, unsigned n) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    tokens[i] = static_cast<TokenId>(bytes[i]);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Pair counting (histogram)
// ---------------------------------------------------------------------------------------------------------------

// Naive: one thread per position and one global atomic per position, as in 07_histogram/02_race_and_atomic.cu.
// The text has few distinct pairs that repeat a lot ("e " is about 3 % of the bible), so many threads add to the
// same address and the atomics serialize.
__global__ void count_pairs_naive_kernel(const TokenId* tokens, unsigned n, unsigned vocab, unsigned* counts) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i + 1 < n) {
    atomicAdd(&counts[static_cast<unsigned>(tokens[i]) * vocab + tokens[i + 1]], 1u);
  }
}

// Optimized: privatization as in 07_histogram/04_private_shared.cu, with the coarsening of 05_coarsening.cu (each
// block counts POSITIONS_PER_BLOCK positions). The global table has vocab^2 bins (up to 4 MB for vocabulary 1024),
// so a private dense copy per block does not fit in shared memory (48 KB); the block's private histogram is an
// open-addressing hash table of HASH_SLOTS (key = the bin, count). A block of 4096 consecutive positions has far
// fewer than 4096 distinct pairs, so almost every position is counted with a shared-memory atomic and the global
// table receives one atomic per distinct pair and block instead of one per position. A pair that finds no slot in
// MAX_PROBES probes is counted straight in the global table, so the result never depends on the table filling up.
// The hash table has no equivalent in the course (D74).
__global__ void count_pairs_shared_kernel(const TokenId* tokens, unsigned n, unsigned vocab, unsigned* counts) {
  __shared__ int keys[HASH_SLOTS];
  __shared__ unsigned slot_counts[HASH_SLOTS];
  for (unsigned s = threadIdx.x; s < HASH_SLOTS; s += BLOCK) {
    keys[s] = EMPTY_SLOT;
    slot_counts[s] = 0;
  }
  __syncthreads();

  const unsigned first = blockIdx.x * POSITIONS_PER_BLOCK;
  for (unsigned k = 0; k < POSITIONS_PER_BLOCK / BLOCK; ++k) {
    // Consecutive threads take consecutive positions: the loads of tokens are coalesced.
    const unsigned i = first + k * BLOCK + threadIdx.x;
    if (i + 1 < n) {
      const unsigned bin = static_cast<unsigned>(tokens[i]) * vocab + tokens[i + 1];
      const unsigned home = (bin * 2654435761u) >> HASH_SHIFT;
      bool counted = false;
      for (int probe = 0; probe < MAX_PROBES && !counted; ++probe) {
        const unsigned slot = (home + probe) & (HASH_SLOTS - 1);
        const int old = atomicCAS(&keys[slot], EMPTY_SLOT, static_cast<int>(bin));
        if (old == EMPTY_SLOT || old == static_cast<int>(bin)) {
          atomicAdd(&slot_counts[slot], 1u);
          counted = true;
        }
      }
      if (!counted) {
        atomicAdd(&counts[bin], 1u);
      }
    }
  }
  __syncthreads();

  for (unsigned s = threadIdx.x; s < HASH_SLOTS; s += BLOCK) {
    if (keys[s] != EMPTY_SLOT) {
      atomicAdd(&counts[static_cast<unsigned>(keys[s])], slot_counts[s]);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Best pair (max reduction)
// ---------------------------------------------------------------------------------------------------------------

// The comparison of pair_beats (D10) as one integer: the count in the high 32 bits and, in the low 32, the bin
// complemented. A larger count gives a larger key; at the same count the smaller bin (left * vocab + right, which
// orders pairs by left first and then by right because right < vocab) gives the larger key. So the plain maximum
// of the keys is the best pair: the operator is a total order, associative and commutative, and the result does not
// depend on the order the blocks combine in. Count 0 means "no pair counted" (the identity of the reduction).
using Key = unsigned long long;

__device__ inline Key pair_key(unsigned count, unsigned bin) {
  return (static_cast<Key>(count) << 32) | static_cast<Key>(0xffffffffu - bin);
}

// atomicMax on 64 bits: native in CUDA; the emulation of cuda_compat.h has no 64-bit atomicMax, so a compare-and-swap
// loop (it has atomicCAS for unsigned long long).
__device__ inline void atomic_max_key(Key* address, Key value) {
#ifdef __CUDACC__
  atomicMax(address, value);
#else
  Key current = __atomic_load_n(address, __ATOMIC_RELAXED);
  while (value > current && !__atomic_compare_exchange_n(address, &current, value, false, __ATOMIC_RELAXED,
                                                         __ATOMIC_RELAXED)) {
  }
#endif
}

// Each thread's best key over the bins it strides over (the coarsening of 11_coarsened_max_kernel.cu).
__device__ inline Key best_key_of_stride(const unsigned* counts, unsigned bins) {
  Key mine = 0;
  const unsigned stride = gridDim.x * BLOCK;
  for (unsigned bin = blockIdx.x * BLOCK + threadIdx.x; bin < bins; bin += stride) {
    const Key key = pair_key(counts[bin], bin);
    mine = key > mine ? key : mine;
  }
  return mine;
}

// Naive: tree in shared memory (08_reduction/04_shared_memory_kernel.cu), one partial per block, then a second
// kernel with one block that reduces the partials the same way (the two launches of 07_two_stage_warp_kernel.cu).
__device__ inline Key block_max_tree(Key mine) {
  __shared__ Key tree[BLOCK];
  const int t = threadIdx.x;
  tree[t] = mine;
  for (int stride = BLOCK / 2; stride > 0; stride /= 2) {
    __syncthreads();
    if (t < stride && tree[t + stride] > tree[t]) {
      tree[t] = tree[t + stride];
    }
  }
  __syncthreads();
  const Key result = tree[0];
  __syncthreads();
  return result;
}

__global__ void best_pair_naive_kernel(const unsigned* counts, unsigned bins, Key* partial) {
  const Key best = block_max_tree(best_key_of_stride(counts, bins));
  if (threadIdx.x == 0) {
    partial[blockIdx.x] = best;
  }
}

__global__ void best_pair_naive_final_kernel(const Key* partial, unsigned blocks, Key* result) {
  Key mine = 0;
  for (unsigned b = threadIdx.x; b < blocks; b += BLOCK) {
    mine = partial[b] > mine ? partial[b] : mine;
  }
  const Key best = block_max_tree(mine);
  if (threadIdx.x == 0) {
    *result = best;
  }
}

// Optimized: warp-level max with __shfl_xor_sync (08_reduction/06_warp_level_kernel.cu), the per-warp results
// combined by thread 0, and one atomic max per block on the global result (08_multi_block_atomic.cu): a single
// launch and no array of partials. The result cell must be 0 before the launch.
__global__ void best_pair_optimized_kernel(const unsigned* counts, unsigned bins, Key* result) {
  __shared__ Key warp_best[N_WARPS];
  Key mine = best_key_of_stride(counts, bins);
  for (int mask = WARP / 2; mask > 0; mask /= 2) {
    const Key other = __shfl_xor_sync(FULL_MASK, mine, mask);
    mine = other > mine ? other : mine;
  }
  if (threadIdx.x % WARP == 0) {
    warp_best[threadIdx.x / WARP] = mine;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    Key best = warp_best[0];
    for (int w = 1; w < N_WARPS; ++w) {
      best = warp_best[w] > best ? warp_best[w] : best;
    }
    atomic_max_key(result, best);
  }
}

PairCount decode_key(Key key, unsigned vocab) {
  const unsigned count = static_cast<unsigned>(key >> 32);
  if (count == 0) {
    return PairCount{0, 0, 0};
  }
  const unsigned bin = 0xffffffffu - static_cast<unsigned>(key & 0xffffffffu);
  return PairCount{static_cast<TokenId>(bin / vocab), static_cast<TokenId>(bin % vocab), count};
}


// ---------------------------------------------------------------------------------------------------------------
// Scan: tiles of BLOCK * ITEMS elements, one block per tile (09_scan/06_hierarchical_scan.cu)
//   pass 1   every tile is scanned on its own and writes its total;
//   pass 2   the totals are scanned (inclusive) by ONE block that walks over them in chunks carrying the running
//            total, instead of recursing with more tiles: for 3.9 M elements there are 3.8 k totals, which is 4 chunks of
//            one block, and the recursion would cost two more launches per scan (D75);
//   pass 3   tile b adds the scanned total of the tiles before it. The naive version does this as a kernel
//            (the second kernel of 06_hierarchical_scan.cu); the optimized one skips it: the kernel that reads the
//            scanned array adds the offset of the element's tile when it reads the element (one launch and one pass
//            over 4 bytes per element less).
// ---------------------------------------------------------------------------------------------------------------

template <GpuScanOp Op>
__device__ inline int combine(int a, int b) {
  if constexpr (Op == GpuScanOp::Sum) {
    return a + b;
  } else {
    return a > b ? a : b;
  }
}

// Identity of both operators for the values used here (>= 0).
constexpr int IDENTITY = 0;

// Exclusive scan of one value per thread across the block.
// Naive: Kogge-Stone in shared memory (09_scan/02_kogge_stone.cu): log2(BLOCK) steps, two barriers each.
// Optimized: Kogge-Stone inside each warp with __shfl_up_sync (no shared memory, no barriers), then the totals of the
// previous warps are combined (N_WARPS <= 8 numbers).
// The shared memory is reused by the next call in the same kernel: callers put a barrier between two calls.
template <GpuImpl I, GpuScanOp Op>
__device__ int block_exclusive_scan(int value) {
  const int t = threadIdx.x;
  if constexpr (I == GpuImpl::Naive) {
    __shared__ int xy[BLOCK];
    xy[t] = value;
    for (int stride = 1; stride < BLOCK; stride *= 2) {
      __syncthreads();
      int temp = xy[t];
      if (t >= stride) {
        temp = combine<Op>(temp, xy[t - stride]);
      }
      __syncthreads();
      xy[t] = temp;
    }
    __syncthreads();
    return t > 0 ? xy[t - 1] : IDENTITY;
  } else {
    __shared__ int warp_total[N_WARPS];
    const int lane = t % WARP;
    const int warp = t / WARP;
    int inclusive = value;
    for (int delta = 1; delta < WARP; delta *= 2) {
      const int other = __shfl_up_sync(FULL_MASK, inclusive, delta);
      if (lane >= delta) {
        inclusive = combine<Op>(inclusive, other);
      }
    }
    if (lane == WARP - 1) {
      warp_total[warp] = inclusive;
    }
    const int before_in_warp = __shfl_up_sync(FULL_MASK, inclusive, 1);
    __syncthreads();
    int offset = IDENTITY;
    for (int w = 0; w < warp; ++w) {
      offset = combine<Op>(offset, warp_total[w]);
    }
    return combine<Op>(offset, lane > 0 ? before_in_warp : IDENTITY);
  }
}

// What the merge needs to decide, for each position, whether a pair starts there and whether the token is kept.
struct MergeView {
  const TokenId* tokens;
  const int* run_start;    // inclusive max scan of (i + 1) at the begin of each run of `left` (left == right only)
  const int* run_offsets;  // scanned tile totals of run_start when its tile offsets were not added (else nullptr)
  unsigned n;
  TokenId left;
  TokenId right;

  // run_start[i] with the offset of its tile when the scan left it out.
  __device__ int run_start_at(unsigned i) const {
    int value = run_start[i];
    if (run_offsets != nullptr && i >= TILE) {
      value = combine<GpuScanOp::Max>(value, run_offsets[i / TILE - 1]);
    }
    return value;
  }
};

// i starts a run of `left`: it is `left` and the token before is not (or there is none).
__device__ inline bool begins_run(const MergeView& m, unsigned i) {
  return m.tokens[i] == m.left && (i == 0 || m.tokens[i - 1] != m.left);
}

// A pair is merged at position i (the CPU's pass takes it when it reaches i not already used).
//   left != right: i cannot be the second half of a previous pair (that would need tokens[i] == right != left),
//                  so every occurrence of "left right" is taken.
//   left == right: the CPU takes the pairs at the offsets 0, 2, 4, ... of each run (D11). run_start - 1 is the
//                  first position of the run that contains i, so i is taken when its offset in the run is even.
//                  There is no such rule in the course filter (D73).
__device__ inline bool pair_starts_at(const MergeView& m, unsigned i) {
  if (i + 1 >= m.n || m.tokens[i] != m.left || m.tokens[i + 1] != m.right) {
    return false;
  }
  if (m.left != m.right) {
    return true;
  }
  return ((i + 1 - static_cast<unsigned>(m.run_start_at(i))) & 1u) == 0;
}

// The token at i is written to the output unless the pair that starts at i - 1 already used it.
__device__ inline bool token_is_kept(const MergeView& m, unsigned i) {
  return i == 0 || !pair_starts_at(m, i - 1);
}

// Sources of the first scan: the value of element i, computed on the fly or read from an array. The merge flags are
// functions of the tokens, so the optimized merge scans them without ever storing them.
struct ArraySource {
  const int* values;
  __device__ int operator()(unsigned i) const { return values[i]; }
};

struct RunBeginSource {
  MergeView merge;
  __device__ int operator()(unsigned i) const { return begins_run(merge, i) ? static_cast<int>(i) + 1 : 0; }
};

struct KeepSource {
  MergeView merge;
  __device__ int operator()(unsigned i) const { return token_is_kept(merge, i) ? 1 : 0; }
};

// Pass 1: every block scans its tile and writes the tile total. Each thread takes ITEMS contiguous elements and scans
// them in registers (05_coarsened_scan.cu), the block scans the per-thread totals (block_exclusive_scan), and the
// thread adds the total of the threads before it.
template <GpuImpl I, GpuScanOp Op, class Source>
__global__ void scan_tile_kernel(Source source, unsigned n, int* out, int* tile_totals) {
  const unsigned base = blockIdx.x * TILE + threadIdx.x * ITEMS;
  int local[ITEMS];
  int running = IDENTITY;
  for (unsigned k = 0; k < ITEMS; ++k) {
    const unsigned i = base + k;
    const int value = i < n ? source(i) : IDENTITY;
    running = combine<Op>(running, value);
    local[k] = running;
  }
  const int before = block_exclusive_scan<I, Op>(running);
  for (unsigned k = 0; k < ITEMS; ++k) {
    if (base + k < n) {
      out[base + k] = combine<Op>(before, local[k]);
    }
  }
  if (threadIdx.x == BLOCK - 1) {
    tile_totals[blockIdx.x] = combine<Op>(before, running);
  }
}

// Pass 2: inclusive scan of `count` numbers with one block, chunk after chunk; the running total of the previous
// chunks is carried in shared memory.
template <GpuImpl I, GpuScanOp Op>
__global__ void scan_totals_kernel(const int* totals, unsigned count, int* scanned) {
  __shared__ int carry;
  if (threadIdx.x == 0) {
    carry = IDENTITY;
  }
  __syncthreads();
  for (unsigned first = 0; first < count; first += TILE) {
    const unsigned base = first + threadIdx.x * ITEMS;
    int local[ITEMS];
    int running = IDENTITY;
    for (unsigned k = 0; k < ITEMS; ++k) {
      running = combine<Op>(running, base + k < count ? totals[base + k] : IDENTITY);
      local[k] = running;
    }
    const int before = combine<Op>(carry, block_exclusive_scan<I, Op>(running));
    for (unsigned k = 0; k < ITEMS; ++k) {
      if (base + k < count) {
        scanned[base + k] = combine<Op>(before, local[k]);
      }
    }
    __syncthreads();  // every thread has read the carry and left the scan's shared memory
    if (threadIdx.x == BLOCK - 1) {
      carry = combine<Op>(before, running);
    }
    __syncthreads();
  }
}

// Pass 3 of the naive scan: tile b adds the scanned total of the tiles before it.
template <GpuScanOp Op>
__global__ void scan_add_offsets_kernel(int* out, unsigned n, const int* scanned_totals) {
  if (blockIdx.x == 0) {
    return;
  }
  const int offset = scanned_totals[blockIdx.x - 1];
  for (unsigned k = 0; k < ITEMS; ++k) {
    const unsigned i = blockIdx.x * TILE + k * BLOCK + threadIdx.x;
    if (i < n) {
      out[i] = combine<Op>(out[i], offset);
    }
  }
}

// Device memory of the tile totals and their scan for up to `capacity` elements.
struct ScanBuffers {
  unsigned tiles = 0;
  Device<int> totals;
  Device<int> scanned;
  void reserve(unsigned n) {
    const unsigned needed = std::max((n + TILE - 1) / TILE, 1u);
    if (needed > tiles) {
      tiles = needed;
      totals.allocate(needed);
      scanned.allocate(needed);
    }
  }
  // The total of everything scanned (the last element of the inclusive scan), valid after run_scan.
  const int* grand_total(unsigned n) const {
    const unsigned used = (n + TILE - 1) / TILE;
    return used > 1 ? scanned.get() + (used - 1) : totals.get();
  }
};

// Inclusive scan of n values given by `source` into out. With add_offsets false, out holds every tile scanned on its own
// and the caller adds scanned[tile - 1] (see MergeView::run_start_at).
template <GpuImpl I, GpuScanOp Op, class Source>
void run_scan(Source source, unsigned n, int* out, ScanBuffers& buffers, bool add_offsets) {
  if (n == 0) {
    return;
  }
  buffers.reserve(n);
  const unsigned tiles = (n + TILE - 1) / TILE;
  launch_blocks(scan_tile_kernel<I, Op, Source>, tiles, source, n, out, buffers.totals.get());
  if (tiles > 1) {
    launch_blocks(scan_totals_kernel<I, Op>, 1, static_cast<const int*>(buffers.totals.get()), tiles,
                  buffers.scanned.get());
    if (add_offsets) {
      launch_blocks(scan_add_offsets_kernel<Op>, tiles, out, n, static_cast<const int*>(buffers.scanned.get()));
    }
  }
}

template <GpuImpl I>
void scan_dispatch(GpuScanOp op, const int* in, int* out, unsigned n, ScanBuffers& buffers) {
  if (op == GpuScanOp::Sum) {
    run_scan<I, GpuScanOp::Sum>(ArraySource{in}, n, out, buffers, true);
  } else {
    run_scan<I, GpuScanOp::Max>(ArraySource{in}, n, out, buffers, true);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Merge = mark + scan + scatter (10_filter/04_flags_scan_scatter.cu)
// ---------------------------------------------------------------------------------------------------------------

// Naive marks: one kernel per flag array, which the scan then reads from memory.
__global__ void mark_run_begin_kernel(MergeView merge, int* flags) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < merge.n) {
    flags[i] = begins_run(merge, i) ? static_cast<int>(i) + 1 : 0;
  }
}

__global__ void mark_keep_kernel(MergeView merge, int* flags) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < merge.n) {
    flags[i] = token_is_kept(merge, i) ? 1 : 0;
  }
}

// Scatter: the kept token i goes to slot position[i] - 1 (position = inclusive scan of the keep flags); a token that
// starts a pair is written as the new token, the second half of a pair is not written at all. position_offsets is the
// scanned tile totals when the scan did not add them (optimized), nullptr when position is complete (naive).
__global__ void scatter_kernel(MergeView merge, const int* position, const int* position_offsets, unsigned new_token,
                               TokenId* out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < merge.n && token_is_kept(merge, i)) {
    int slot = position[i];
    if (position_offsets != nullptr && i >= TILE) {
      slot += position_offsets[i / TILE - 1];
    }
    out[slot - 1] = pair_starts_at(merge, i) ? static_cast<TokenId>(new_token) : merge.tokens[i];
  }
}

// Buffers of one merge. flags is only used by the naive version.
struct MergeWorkspace {
  unsigned capacity = 0;
  unsigned flags_capacity = 0;
  Device<int> flags;
  Device<int> run_start;
  Device<int> position;
  ScanBuffers run_buffers;
  ScanBuffers position_buffers;

  void reserve(unsigned n, GpuImpl impl) {
    if (n > capacity) {
      capacity = n;
      run_start.allocate(n);
      position.allocate(n);
      run_buffers.reserve(n);
      position_buffers.reserve(n);
    }
    const unsigned flags_needed = impl == GpuImpl::Naive ? capacity : 1;
    if (flags_capacity < flags_needed) {
      flags_capacity = flags_needed;
      flags.allocate(flags_needed);
    }
  }
};

// Launches the steps of one merge; the new length is read by merged_length. No host wait.
template <GpuImpl I>
void merge_launch(MergeWorkspace& ws, const TokenId* in, TokenId* out, unsigned n, TokenId left, TokenId right,
                  unsigned new_token) {
  const unsigned blocks = (n + BLOCK - 1) / BLOCK;
  constexpr bool ADD_OFFSETS = I == GpuImpl::Naive;
  MergeView merge = {in, ws.run_start.get(), nullptr, n, left, right};
  if (left == right) {
    // Runs of the same token need the start of each run to know the parity of the offset (D11); with two different
    // tokens the scan is not needed at all and is not launched.
    if constexpr (I == GpuImpl::Naive) {
      launch_blocks(mark_run_begin_kernel, blocks, merge, ws.flags.get());
      run_scan<I, GpuScanOp::Max>(ArraySource{ws.flags.get()}, n, ws.run_start.get(), ws.run_buffers, ADD_OFFSETS);
    } else {
      merge.run_offsets = ws.run_buffers.scanned.get();
      run_scan<I, GpuScanOp::Max>(RunBeginSource{merge}, n, ws.run_start.get(), ws.run_buffers, ADD_OFFSETS);
    }
  }
  if constexpr (I == GpuImpl::Naive) {
    launch_blocks(mark_keep_kernel, blocks, merge, ws.flags.get());
    run_scan<I, GpuScanOp::Sum>(ArraySource{ws.flags.get()}, n, ws.position.get(), ws.position_buffers, ADD_OFFSETS);
    launch_blocks(scatter_kernel, blocks, merge, static_cast<const int*>(ws.position.get()),
                  static_cast<const int*>(nullptr), new_token, out);
  } else {
    run_scan<I, GpuScanOp::Sum>(KeepSource{merge}, n, ws.position.get(), ws.position_buffers, ADD_OFFSETS);
    launch_blocks(scatter_kernel, blocks, merge, static_cast<const int*>(ws.position.get()),
                  static_cast<const int*>(ws.position_buffers.scanned.get()), new_token, out);
  }
}

void merge_launch_any(GpuImpl impl, MergeWorkspace& ws, const TokenId* in, TokenId* out, unsigned n, TokenId left,
                      TokenId right, unsigned new_token) {
  if (impl == GpuImpl::Naive) {
    merge_launch<GpuImpl::Naive>(ws, in, out, n, left, right, new_token);
  } else {
    merge_launch<GpuImpl::Optimized>(ws, in, out, n, left, right, new_token);
  }
}

// Waits for the merge and returns how many tokens it wrote.
unsigned merged_length(const MergeWorkspace& ws, unsigned n) {
  int length = 0;
  check(cudaMemcpy(&length, ws.position_buffers.grand_total(n), sizeof(int), cudaMemcpyDeviceToHost),
        "read new length");
  return static_cast<unsigned>(length);
}

// ---------------------------------------------------------------------------------------------------------------
// Counting and best pair on the host side
// ---------------------------------------------------------------------------------------------------------------

void count_launch(GpuImpl impl, const TokenId* tokens, unsigned n, unsigned vocab, unsigned* counts) {
  if (n < 2) {
    return;
  }
  if (impl == GpuImpl::Naive) {
    launch_blocks(count_pairs_naive_kernel, (n - 1 + BLOCK - 1) / BLOCK, tokens, n, vocab, counts);
  } else {
    launch_blocks(count_pairs_shared_kernel, (n - 1 + POSITIONS_PER_BLOCK - 1) / POSITIONS_PER_BLOCK, tokens, n, vocab,
                  counts);
  }
}

// Buffers of the best-pair reduction; `result` holds the winning key after best_launch.
struct BestWorkspace {
  Device<Key> partial;
  Device<Key> result;
  BestWorkspace() : partial(BEST_BLOCKS), result(1) {}
};

void best_launch(GpuImpl impl, BestWorkspace& ws, const unsigned* counts, unsigned vocab) {
  const unsigned bins = vocab * vocab;
  if (impl == GpuImpl::Naive) {
    launch_blocks(best_pair_naive_kernel, BEST_BLOCKS, counts, bins, ws.partial.get());
    launch_blocks(best_pair_naive_final_kernel, 1, static_cast<const Key*>(ws.partial.get()), BEST_BLOCKS,
                  ws.result.get());
  } else {
    check(cudaMemset(ws.result.get(), 0, sizeof(Key)), "clear best pair");
    launch_blocks(best_pair_optimized_kernel, BEST_BLOCKS, counts, bins, ws.result.get());
  }
}

PairCount read_best(const BestWorkspace& ws, unsigned vocab) {
  Key key = 0;
  check(cudaMemcpy(&key, ws.result.get(), sizeof(Key), cudaMemcpyDeviceToHost), "read best pair");
  return decode_key(key, vocab);
}

// ---------------------------------------------------------------------------------------------------------------
// Timing of the phases: CUDA events on a GPU, the wall clock in the emulation (where launches are synchronous)
// ---------------------------------------------------------------------------------------------------------------

class PhaseClock {
 public:
  static constexpr int SLOTS = 5;
  PhaseClock() {
#ifdef __CUDACC__
    for (cudaEvent_t& event : events_) {
      check(cudaEventCreate(&event), "cudaEventCreate");
    }
#endif
  }
  ~PhaseClock() {
#ifdef __CUDACC__
    for (cudaEvent_t event : events_) {
      cudaEventDestroy(event);
    }
#endif
  }
  PhaseClock(const PhaseClock&) = delete;
  PhaseClock& operator=(const PhaseClock&) = delete;

  void mark(int slot) {
#ifdef __CUDACC__
    check(cudaEventRecord(events_[slot]), "cudaEventRecord");
#else
    times_[slot] = std::chrono::steady_clock::now();
#endif
  }
  // Milliseconds between two marks; the device must have finished the work before the second one (the caller has read
  // something back since).
  double between(int first, int second) {
#ifdef __CUDACC__
    check(cudaEventSynchronize(events_[second]), "cudaEventSynchronize");
    float milliseconds = 0.0f;
    check(cudaEventElapsedTime(&milliseconds, events_[first], events_[second]), "cudaEventElapsedTime");
    return milliseconds;
#else
    return std::chrono::duration<double, std::milli>(times_[second] - times_[first]).count();
#endif
  }

 private:
#ifdef __CUDACC__
  cudaEvent_t events_[SLOTS];
#else
  std::chrono::steady_clock::time_point times_[SLOTS];
#endif
};

double millisecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// Copies the text up (one byte per token) and widens it to 16-bit tokens on the device.
void upload_text(const std::string& text, TokenId* d_tokens) {
  const unsigned n = static_cast<unsigned>(text.size());
  Device<unsigned char> d_bytes(n);
  check(cudaMemcpy(d_bytes.get(), text.data(), n, cudaMemcpyHostToDevice), "upload text");
  launch_blocks(bytes_to_tokens_kernel, (n + BLOCK - 1) / BLOCK, static_cast<const unsigned char*>(d_bytes.get()),
                d_tokens, n);
  wait_for_kernels();
}

void checkTextSize(const std::string& text) {
  if (text.size() >= MAX_TEXT_BYTES) {
    throw std::invalid_argument("text of " + std::to_string(text.size()) + " bytes is too large for the GPU tokenizer");
  }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------------------------------------------

void gpu_inclusive_scan(GpuImpl impl, GpuScanOp op, const int* d_in, int* d_out, unsigned int n) {
  ScanBuffers buffers;
  if (impl == GpuImpl::Naive) {
    scan_dispatch<GpuImpl::Naive>(op, d_in, d_out, n, buffers);
  } else {
    scan_dispatch<GpuImpl::Optimized>(op, d_in, d_out, n, buffers);
  }
  wait_for_kernels();
}

void gpu_count_pairs(GpuImpl impl, const TokenId* d_tokens, unsigned int n, unsigned int vocab,
                     unsigned int* d_counts) {
  count_launch(impl, d_tokens, n, vocab, d_counts);
  wait_for_kernels();
}

PairCount gpu_find_best_pair(GpuImpl impl, const unsigned int* d_counts, unsigned int vocab) {
  if (vocab == 0) {
    return PairCount{0, 0, 0};
  }
  BestWorkspace ws;
  best_launch(impl, ws, d_counts, vocab);
  wait_for_kernels();
  return read_best(ws, vocab);
}

unsigned int gpu_merge_pair(GpuImpl impl, const TokenId* d_in, TokenId* d_out, unsigned int n, TokenId left,
                            TokenId right, TokenId new_token) {
  if (n == 0) {
    return 0;
  }
  MergeWorkspace ws;
  ws.reserve(n, impl);
  merge_launch_any(impl, ws, d_in, d_out, n, left, right, new_token);
  wait_for_kernels();
  return merged_length(ws, n);
}

TrainingResult trainBpeGpu(GpuImpl impl, const std::string& text, unsigned int mergeCount, GpuBpeTimes* times) {
  const unsigned int vocab = NUM_BYTE_TOKENS + mergeCount;
  if (mergeCount > MAX_VOCAB_SIZE || vocab > MAX_VOCAB_SIZE) {
    throw std::invalid_argument("vocabulary too large for the pair table");
  }
  checkTextSize(text);
  GpuBpeTimes local;
  GpuBpeTimes& t = times != nullptr ? *times : local;
  t = GpuBpeTimes();
  const auto callStart = std::chrono::steady_clock::now();

  TrainingResult result;
  unsigned int n = static_cast<unsigned int>(text.size());
  if (n == 0 || mergeCount == 0) {
    result.finalTokens = bytesToTokens(text);
    return result;
  }

  // The token array and its twin stay on the device: each round reads one and writes the other, then they swap.
  Device<TokenId> buffer_a(n);
  Device<TokenId> buffer_b(n);
  Device<unsigned int> counts(static_cast<size_t>(vocab) * vocab);
  BestWorkspace best_ws;
  MergeWorkspace merge_ws;
  merge_ws.reserve(n, impl);
  PhaseClock clock;

  const auto uploadStart = std::chrono::steady_clock::now();
  upload_text(text, buffer_a.get());
  t.uploadMs = millisecondsSince(uploadStart);

  TokenId* current = buffer_a.get();
  TokenId* other = buffer_b.get();
  for (unsigned int round = 0; round < mergeCount; ++round) {
    clock.mark(0);
    check(cudaMemset(counts.get(), 0, static_cast<size_t>(vocab) * vocab * sizeof(unsigned int)), "clear counts");
    count_launch(impl, current, n, vocab, counts.get());
    clock.mark(1);
    best_launch(impl, best_ws, counts.get(), vocab);
    clock.mark(2);
    const PairCount best = read_best(best_ws, vocab);  // the host waits here: it needs the pair to stop and to launch
    if (best.count < 2) {
      t.countMs += clock.between(0, 1);
      t.bestMs += clock.between(1, 2);
      break;  // D5
    }
    clock.mark(3);
    merge_launch_any(impl, merge_ws, current, other, n, best.left, best.right, NUM_BYTE_TOKENS + round);
    clock.mark(4);
    n = merged_length(merge_ws, n);  // and here, for the length of the next round
    t.countMs += clock.between(0, 1);
    t.bestMs += clock.between(1, 2);
    t.mergeMs += clock.between(3, 4);
    std::swap(current, other);
    result.merges.push_back(MergeRule{best.left, best.right});
    result.mergeCounts.push_back(best.count);
    ++t.rounds;
  }
  wait_for_kernels();

  const auto downloadStart = std::chrono::steady_clock::now();
  result.finalTokens.resize(n);
  check(cudaMemcpy(result.finalTokens.data(), current, static_cast<size_t>(n) * sizeof(TokenId),
                   cudaMemcpyDeviceToHost),
        "download tokens");
  t.downloadMs = millisecondsSince(downloadStart);
  t.totalMs = millisecondsSince(callStart);
  return result;
}

std::vector<TokenId> encodeGpu(GpuImpl impl, const std::vector<MergeRule>& merges, const std::string& text,
                               GpuBpeTimes* times) {
  if (merges.size() > MAX_VOCAB_SIZE - NUM_BYTE_TOKENS) {
    throw std::invalid_argument(std::to_string(merges.size()) + " merges exceed the maximum of " +
                                std::to_string(MAX_VOCAB_SIZE - NUM_BYTE_TOKENS));
  }
  for (size_t k = 0; k < merges.size(); ++k) {
    if (merges[k].left >= NUM_BYTE_TOKENS + k || merges[k].right >= NUM_BYTE_TOKENS + k) {
      throw std::invalid_argument("merge " + std::to_string(k) + " uses a token that does not exist yet");
    }
  }
  checkTextSize(text);
  GpuBpeTimes local;
  GpuBpeTimes& t = times != nullptr ? *times : local;
  t = GpuBpeTimes();
  const auto callStart = std::chrono::steady_clock::now();

  unsigned int n = static_cast<unsigned int>(text.size());
  std::vector<TokenId> tokens;
  if (n == 0 || merges.empty()) {
    return bytesToTokens(text);
  }
  Device<TokenId> buffer_a(n);
  Device<TokenId> buffer_b(n);
  MergeWorkspace merge_ws;
  merge_ws.reserve(n, impl);
  PhaseClock clock;

  const auto uploadStart = std::chrono::steady_clock::now();
  upload_text(text, buffer_a.get());
  t.uploadMs = millisecondsSince(uploadStart);

  TokenId* current = buffer_a.get();
  TokenId* other = buffer_b.get();
  for (size_t k = 0; k < merges.size() && n >= 2; ++k) {  // a single token has no pair to merge
    clock.mark(0);
    merge_launch_any(impl, merge_ws, current, other, n, merges[k].left, merges[k].right,
                     static_cast<unsigned>(NUM_BYTE_TOKENS + k));
    clock.mark(1);
    n = merged_length(merge_ws, n);
    t.mergeMs += clock.between(0, 1);
    std::swap(current, other);
    ++t.rounds;
  }
  wait_for_kernels();

  const auto downloadStart = std::chrono::steady_clock::now();
  tokens.resize(n);
  check(cudaMemcpy(tokens.data(), current, static_cast<size_t>(n) * sizeof(TokenId), cudaMemcpyDeviceToHost),
        "download tokens");
  t.downloadMs = millisecondsSince(downloadStart);
  t.totalMs = millisecondsSince(callStart);
  return tokens;
}

}  // namespace tinyllm
