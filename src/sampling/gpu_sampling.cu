// GPU sampling kernels: see gpu_sampling.h for the mapping, the course files each one mirrors and the
// exactness argument. One block of GPU_SAMPLING_BLOCK_THREADS threads handles one row. Every __device__
// function below is called by ALL the threads of the block (so its __syncthreads are never divergent) and
// ends with the shared memory it used free to be reused.

#include "sampling/gpu_sampling.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_compat.h"

namespace tinyllm {

namespace {

constexpr int BLOCK = GPU_SAMPLING_BLOCK_THREADS;
constexpr int WARP = 32;
constexpr int N_WARPS = BLOCK / WARP;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr int MAX_VOCAB = GPU_SAMPLING_MAX_VOCAB;
constexpr int SELECT_MAX = GPU_TOPK_SELECT_MAX;
// Entries each thread owns when it handles a row of MAX_VOCAB (registers of the enumeration sort).
constexpr int PER_THREAD_MAX = MAX_VOCAB / BLOCK;
static_assert(BLOCK % WARP == 0, "the warp reductions use whole warps");
static_assert(N_WARPS <= WARP, "one partial per warp must fit in a warp");
static_assert(MAX_VOCAB % BLOCK == 0, "PER_THREAD_MAX counts whole strides");
static_assert((MAX_VOCAB & (MAX_VOCAB - 1)) == 0, "the bitonic network pads to a power of two <= MAX_VOCAB");

__device__ inline int laneIdx() {
  return threadIdx.x % WARP;
}

__device__ inline int warpIdx() {
  return threadIdx.x / WARP;
}

// ---- Block reductions ----
// Naive: tree in shared memory (ec2/08_reduction/04_shared_memory_kernel.cu). Optimized: butterfly with
// __shfl_xor_sync inside each warp (the shuffle of 05/06_warp_*), then the N_WARPS partials are combined
// in the same order by every thread. The butterfly leaves the result in every lane, so no broadcast is needed.

__device__ inline float warp_max(float value) {
  for (int mask = WARP / 2; mask > 0; mask /= 2) {
    value = fmaxf_(value, __shfl_xor_sync(FULL_MASK, value, mask));
  }
  return value;
}

__device__ inline float warp_sum(float value) {
  for (int mask = WARP / 2; mask > 0; mask /= 2) {
    value += __shfl_xor_sync(FULL_MASK, value, mask);
  }
  return value;
}

template <GpuImpl I>
__device__ float block_max(float value) {
  const int t = threadIdx.x;
  if constexpr (I == GpuImpl::Naive) {
    __shared__ float tree[BLOCK];
    tree[t] = value;
    for (int stride = BLOCK / 2; stride > 0; stride /= 2) {
      __syncthreads();
      if (t < stride) {
        tree[t] = fmaxf_(tree[t], tree[t + stride]);
      }
    }
    __syncthreads();
    const float result = tree[0];
    __syncthreads();
    return result;
  } else {
    __shared__ float partial[N_WARPS];
    value = warp_max(value);
    if (laneIdx() == 0) {
      partial[warpIdx()] = value;
    }
    __syncthreads();
    float result = partial[0];
    for (int w = 1; w < N_WARPS; ++w) {
      result = fmaxf_(result, partial[w]);
    }
    __syncthreads();
    return result;
  }
}

template <GpuImpl I>
__device__ float block_sum(float value) {
  const int t = threadIdx.x;
  if constexpr (I == GpuImpl::Naive) {
    __shared__ float tree[BLOCK];
    tree[t] = value;
    for (int stride = BLOCK / 2; stride > 0; stride /= 2) {
      __syncthreads();
      if (t < stride) {
        tree[t] += tree[t + stride];
      }
    }
    __syncthreads();
    const float result = tree[0];
    __syncthreads();
    return result;
  } else {
    __shared__ float partial[N_WARPS];
    value = warp_sum(value);
    if (laneIdx() == 0) {
      partial[warpIdx()] = value;
    }
    __syncthreads();
    float result = partial[0];
    for (int w = 1; w < N_WARPS; ++w) {
      result += partial[w];
    }
    __syncthreads();
    return result;
  }
}

// ---- Best element: (value, index), larger value first and smaller index on a tie ----

struct Best {
  float value;
  int index;
};

__device__ inline bool is_better(float valueA, int indexA, float valueB, int indexB) {
  return valueA > valueB || (valueA == valueB && indexA < indexB);
}

template <GpuImpl I>
__device__ Best block_argmax_reduce(Best mine) {
  const int t = threadIdx.x;
  if constexpr (I == GpuImpl::Naive) {
    __shared__ float treeValue[BLOCK];
    __shared__ int treeIndex[BLOCK];
    treeValue[t] = mine.value;
    treeIndex[t] = mine.index;
    for (int stride = BLOCK / 2; stride > 0; stride /= 2) {
      __syncthreads();
      if (t < stride && is_better(treeValue[t + stride], treeIndex[t + stride], treeValue[t], treeIndex[t])) {
        treeValue[t] = treeValue[t + stride];
        treeIndex[t] = treeIndex[t + stride];
      }
    }
    __syncthreads();
    const Best result = {treeValue[0], treeIndex[0]};
    __syncthreads();
    return result;
  } else {
    __shared__ float partialValue[N_WARPS];
    __shared__ int partialIndex[N_WARPS];
    for (int mask = WARP / 2; mask > 0; mask /= 2) {
      const float otherValue = __shfl_xor_sync(FULL_MASK, mine.value, mask);
      const int otherIndex = __shfl_xor_sync(FULL_MASK, mine.index, mask);
      if (is_better(otherValue, otherIndex, mine.value, mine.index)) {
        mine.value = otherValue;
        mine.index = otherIndex;
      }
    }
    if (laneIdx() == 0) {
      partialValue[warpIdx()] = mine.value;
      partialIndex[warpIdx()] = mine.index;
    }
    __syncthreads();
    Best result = {partialValue[0], partialIndex[0]};
    for (int w = 1; w < N_WARPS; ++w) {
      if (is_better(partialValue[w], partialIndex[w], result.value, result.index)) {
        result.value = partialValue[w];
        result.index = partialIndex[w];
      }
    }
    __syncthreads();
    return result;
  }
}

// Index of the largest of count values (smallest index on a tie, like argmax_sequential). Each thread first
// takes the best of its strided elements (the coarsening of 11_coarsened_max_kernel.cu), so any count works.
template <GpuImpl I>
__device__ int block_argmax(const float* values, int count) {
  Best mine = {-INFINITY, INT_MAX};
  for (int i = threadIdx.x; i < count; i += BLOCK) {
    if (is_better(values[i], i, mine.value, mine.index)) {
      mine.value = values[i];
      mine.index = i;
    }
  }
  const Best best = block_argmax_reduce<I>(mine);
  return best.index == INT_MAX ? 0 : best.index;  // INT_MAX only if every value is NaN
}

// ---- Temperature and softmax over one row ----
// Two steps so that the fused kernel can sort the temperature-scaled logits (the key the CPU orders by, see
// Sampler::sampleWithUniform) and only then turn them into probabilities. They are the same operations as
// apply_temperature_sequential followed by softmax_sequential; only the order of the sum changes.

struct SoftmaxStats {
  float maximum;
  float sum;
};

// p[i] = x[i] / temperature for the whole row; returns the maximum and the sum of exp(p[i] - maximum).
template <GpuImpl I>
__device__ SoftmaxStats softmax_stats(const float* x, int vocab, float temperature, float* p) {
  float maximum = -INFINITY;
  for (int i = threadIdx.x; i < vocab; i += BLOCK) {
    const float scaled = x[i] / temperature;
    // A NaN logit is read as -infinity (P62): it never beats a real logit and the keys stay totally ordered, which both
    // sorts and the selection of the k best need (a NaN key made the enumeration sort write two elements to one place).
    const float key = scaled != scaled ? -INFINITY : scaled;
    p[i] = key;
    maximum = fmaxf_(maximum, key);
  }
  maximum = block_max<I>(maximum);
  float sum = 0.0f;
  for (int i = threadIdx.x; i < vocab; i += BLOCK) {
    sum += expf(p[i] - maximum);
  }
  sum = block_sum<I>(sum);
  return {maximum, sum};
}

// p[i] = exp(p[i] - maximum) / sum for i < count, where p held the scaled logits (in any order). Each thread
// converts the entries it owns (i = t, t + BLOCK, ...), so no barrier is needed before a loop with the same stride.
__device__ inline void softmax_finish(float* p, int count, SoftmaxStats stats) {
  for (int i = threadIdx.x; i < count; i += BLOCK) {
    p[i] = expf(p[i] - stats.maximum) / stats.sum;
  }
}

// ---- Sorting one row of keys in shared memory: descending, ties by smaller id ----
// Both sorts order (key descending, id ascending), a total order, so the result is the one of the stable merge
// sort of the CPU (D22) whatever the algorithm. The key is a probability in the unit tests and the scaled logit
// in the fused kernel; any float works (NaN excluded).

__device__ inline bool comes_first(float keyA, int idA, float keyB, int idB) {
  return keyA > keyB || (keyA == keyB && idA < idB);
}

// Naive: enumeration sort. The position of an element is the number of elements that come before it; every
// element finds it with a pass over the row, O(V^2) work. No data movement until every rank is known, so it
// works in place (ranks and values are kept in registers until the barrier).
template <GpuImpl I>
__device__ void sort_row(float* p, int* ids, int vocab) {
  const int t = threadIdx.x;
  if constexpr (I == GpuImpl::Naive) {
    float value[PER_THREAD_MAX];
    int rank[PER_THREAD_MAX];
    __syncthreads();
    for (int c = 0; c < PER_THREAD_MAX; ++c) {
      const int i = t + c * BLOCK;
      value[c] = 0.0f;
      rank[c] = 0;
      if (i < vocab) {
        const float mine = p[i];
        int before = 0;
        for (int j = 0; j < vocab; ++j) {
          before += comes_first(p[j], j, mine, i) ? 1 : 0;
        }
        value[c] = mine;
        rank[c] = before;
      }
    }
    __syncthreads();
    for (int c = 0; c < PER_THREAD_MAX; ++c) {
      const int i = t + c * BLOCK;
      if (i < vocab) {
        p[rank[c]] = value[c];
        ids[rank[c]] = i;
      }
    }
    __syncthreads();
  } else {
    // Bitonic network: log2(n) * (log2(n) + 1) / 2 stages of independent compare-exchanges, the same for any
    // data (no divergence on the values). The row is padded to a power of two n with (-infinity, id >= vocab): they
    // come last under comes_first, also after a real -infinity because their id is larger.
    int n = 1;
    while (n < vocab) {
      n *= 2;
    }
    for (int i = t; i < n; i += BLOCK) {
      if (i >= vocab) {
        p[i] = -INFINITY;
      }
      ids[i] = i;
    }
    __syncthreads();
    for (int k = 2; k <= n; k *= 2) {
      for (int j = k / 2; j > 0; j /= 2) {
        // The n / 2 independent pairs (i, i + j) of this stage, one per loop turn: pair q is the q-th index whose bit j
        // is 0, so all threads work (visiting every i and skipping half of them leaves half of the threads idle).
        for (int pair = t; pair < n / 2; pair += BLOCK) {
          const int i = 2 * pair - (pair & (j - 1));
          const int partner = i + j;
          const bool ascending = (i & k) == 0;  // "ascending" = comes_first order
          const bool swap = ascending ? comes_first(p[partner], ids[partner], p[i], ids[i])
                                      : comes_first(p[i], ids[i], p[partner], ids[partner]);
          if (swap) {
            const float tmpProb = p[i];
            p[i] = p[partner];
            p[partner] = tmpProb;
            const int tmpId = ids[i];
            ids[i] = ids[partner];
            ids[partner] = tmpId;
          }
        }
        __syncthreads();
      }
    }
  }
}

// k best of the row by k rounds of the block argmax: a round picks the best remaining entry (smaller id on a
// tie) and marks it with NaN, which is_better never prefers, so a real -infinity is still selectable. Cost
// k * (V / BLOCK + reduction) against a whole sort. p (keys) is destroyed. out_keys/out_ids (k entries) come out
// sorted in the order the sort would give.
template <GpuImpl I>
__device__ void select_top_k(float* p, int vocab, int k, float* out_keys, int* out_ids) {
  for (int round = 0; round < k; ++round) {
    Best mine = {-INFINITY, INT_MAX};
    for (int i = threadIdx.x; i < vocab; i += BLOCK) {
      if (is_better(p[i], i, mine.value, mine.index)) {
        mine.value = p[i];
        mine.index = i;
      }
    }
    const Best best = block_argmax_reduce<I>(mine);
    if (threadIdx.x == 0) {
      out_keys[round] = best.value;
      out_ids[round] = best.index;
      // best.index is INT_MAX only when no entry is a number (every key NaN): nothing to mark, and writing p[INT_MAX]
      // would corrupt shared memory. softmax_stats keeps NaN out of the keys, so this is a second line of defence;
      // the host rejects the token INT_MAX that such a round would leave behind.
      if (best.index != INT_MAX) {
        p[best.index] = NAN;
      }
    }
    __syncthreads();
  }
}

// ---- Inclusive scan of x[0..m) in place (m <= MAX_VOCAB) ----
// Coarsened scan of 09_scan/05_coarsened_scan.cu: every thread scans its own contiguous subsection of
// ceil(m / BLOCK) entries (phase 1), the subsection totals are scanned across the block (phase 2: Kogge-Stone
// in shared memory for Naive, in registers with __shfl_up_sync inside each warp for Optimized) and each thread
// adds the total of the subsections to its left (phase 3). Needs a barrier between its caller's writes and
// the call, and leaves one after it.
template <GpuImpl I>
__device__ void inclusive_scan(float* x, int m) {
  const int t = threadIdx.x;
  const int chunk = (m + BLOCK - 1) / BLOCK;
  const int first = t * chunk;
  const int last = first + chunk < m ? first + chunk : m;
  float total = 0.0f;
  if (first < last) {
    for (int i = first + 1; i < last; ++i) {
      x[i] += x[i - 1];
    }
    total = x[last - 1];
  }
  float offset = 0.0f;  // sum of the subsections to the left
  if constexpr (I == GpuImpl::Naive) {
    __shared__ float part[BLOCK];
    part[t] = total;
    for (int stride = 1; stride < BLOCK; stride *= 2) {
      __syncthreads();
      float temp = part[t];
      if (t >= stride) {
        temp += part[t - stride];
      }
      __syncthreads();
      part[t] = temp;
    }
    __syncthreads();
    offset = t > 0 ? part[t - 1] : 0.0f;
    __syncthreads();
  } else {
    __shared__ float warpTotal[N_WARPS];
    const int lane = laneIdx();
    float inclusive = total;
    for (int delta = 1; delta < WARP; delta *= 2) {
      const float below = __shfl_up_sync(FULL_MASK, inclusive, delta);
      if (lane >= delta) {
        inclusive += below;
      }
    }
    float exclusive = __shfl_up_sync(FULL_MASK, inclusive, 1);
    if (lane == 0) {
      exclusive = 0.0f;
    }
    if (lane == WARP - 1) {
      warpTotal[warpIdx()] = inclusive;
    }
    __syncthreads();
    float warpOffset = 0.0f;
    for (int w = 0; w < warpIdx(); ++w) {
      warpOffset += warpTotal[w];
    }
    offset = warpOffset + exclusive;
    __syncthreads();
  }
  if (first < last) {
    for (int i = first; i < last; ++i) {
      x[i] += offset;
    }
  }
  __syncthreads();
}

// ---- Top-p cut and draw over an inclusive scan ----

// Number of positions top_p_filter_sequential keeps: position 0, and position i >= 1 while the probability
// before it, cumulative[i - 1], is < top_p. The kept positions are a prefix because the scan never decreases.
__device__ int top_p_cut(const float* cumulative, int m, float top_p) {
  __shared__ int cut;
  if (top_p >= 1.0f) {
    return m;
  }
  if (threadIdx.x == 0) {
    cut = 1;
  }
  __syncthreads();
  for (int i = 1 + threadIdx.x; i < m; i += BLOCK) {
    if (cumulative[i - 1] < top_p) {
      atomicMax(&cut, i + 1);
    }
  }
  __syncthreads();
  const int result = cut;
  __syncthreads();
  return result;
}

// Position chosen for u: the first i < count with cumulative[i] > u * cumulative[count - 1]
// (draw_from_cumulative_sequential). Naive: one thread walks the array like the CPU. Optimized: every thread
// tests its positions; exactly one satisfies "crosses the point here and not before". When none does
// (u * total rounded up to total) both answer the last position with weight, like the CPU.
template <GpuImpl I>
__device__ int draw_position(const float* cumulative, int count, float uniform) {
  __shared__ int found;
  __shared__ int lastWithWeight;
  const float threshold = uniform * cumulative[count - 1];
  if (threadIdx.x == 0) {
    found = -1;
    lastWithWeight = 0;
  }
  __syncthreads();
  if constexpr (I == GpuImpl::Naive) {
    if (threadIdx.x == 0) {
      for (int i = 0; i < count; ++i) {
        if (cumulative[i] > threshold) {
          found = i;
          break;
        }
      }
      if (found < 0) {
        for (int i = count - 1; i > 0; --i) {
          if (cumulative[i] > cumulative[i - 1]) {
            lastWithWeight = i;
            break;
          }
        }
      }
    }
  } else {
    for (int i = threadIdx.x; i < count; i += BLOCK) {
      if (cumulative[i] > threshold && (i == 0 || cumulative[i - 1] <= threshold)) {
        found = i;
      }
      if (i > 0 && cumulative[i] > cumulative[i - 1]) {
        atomicMax(&lastWithWeight, i);
      }
    }
  }
  __syncthreads();
  const int result = found >= 0 ? found : lastWithWeight;
  __syncthreads();
  return result;
}

// ---- Kernels (one block per row) ----

// Everything the fused kernel needs per row besides the logits, in one 16-byte record: the host fills an array of
// them and copies it with ONE cudaMemcpy instead of four (each copy has a fixed cost of several microseconds,
// the same order as the kernel itself for a batch of 1; see experiment E14).
struct RowConfig {
  float temperature;
  int topK;
  float topP;
  float uniform;
};

template <GpuImpl I>
__global__ void argmax_kernel(const float* logits, int* out, int vocab) {
  const int token = block_argmax<I>(logits + static_cast<size_t>(blockIdx.x) * vocab, vocab);
  if (threadIdx.x == 0) {
    out[blockIdx.x] = token;
  }
}

template <GpuImpl I>
__global__ void softmax_kernel(const float* logits, const float* temperatures, float* probs, int vocab) {
  const size_t base = static_cast<size_t>(blockIdx.x) * vocab;
  float* p = probs + base;
  const SoftmaxStats stats = softmax_stats<I>(logits + base, vocab, temperatures[blockIdx.x], p);
  softmax_finish(p, vocab, stats);
}

template <GpuImpl I>
__global__ void sort_kernel(const float* probs, float* sorted_probs, int* order, int vocab) {
  __shared__ float sP[MAX_VOCAB];
  __shared__ int sI[MAX_VOCAB];
  const size_t base = static_cast<size_t>(blockIdx.x) * vocab;
  for (int i = threadIdx.x; i < vocab; i += BLOCK) {
    sP[i] = probs[base + i];
  }
  sort_row<I>(sP, sI, vocab);
  for (int i = threadIdx.x; i < vocab; i += BLOCK) {
    sorted_probs[base + i] = sP[i];
    order[base + i] = sI[i];
  }
}

template <GpuImpl I>
__global__ void top_k_select_kernel(const float* probs, float* out_probs, int* out_ids, int vocab, int k) {
  __shared__ float sP[MAX_VOCAB];
  __shared__ float selP[SELECT_MAX];
  __shared__ int selI[SELECT_MAX];
  const size_t base = static_cast<size_t>(blockIdx.x) * vocab;
  for (int i = threadIdx.x; i < vocab; i += BLOCK) {
    sP[i] = probs[base + i];
  }
  __syncthreads();
  select_top_k<I>(sP, vocab, k, selP, selI);
  if (static_cast<int>(threadIdx.x) < k) {
    out_probs[static_cast<size_t>(blockIdx.x) * k + threadIdx.x] = selP[threadIdx.x];
    out_ids[static_cast<size_t>(blockIdx.x) * k + threadIdx.x] = selI[threadIdx.x];
  }
}

template <GpuImpl I>
__global__ void scan_kernel(const float* values, float* out, int vocab) {
  __shared__ float sX[MAX_VOCAB];
  const size_t base = static_cast<size_t>(blockIdx.x) * vocab;
  for (int i = threadIdx.x; i < vocab; i += BLOCK) {
    sX[i] = values[base + i];
  }
  __syncthreads();
  inclusive_scan<I>(sX, vocab);
  for (int i = threadIdx.x; i < vocab; i += BLOCK) {
    out[base + i] = sX[i];
  }
}

__global__ void top_p_count_kernel(const float* cumulative, const float* top_p, int* kept, int vocab) {
  const int cut = top_p_cut(cumulative + static_cast<size_t>(blockIdx.x) * vocab, vocab, top_p[blockIdx.x]);
  if (threadIdx.x == 0) {
    kept[blockIdx.x] = cut;
  }
}

template <GpuImpl I>
__global__ void draw_kernel(const float* cumulative, const float* uniforms, int* out, int vocab) {
  const int position =
      draw_position<I>(cumulative + static_cast<size_t>(blockIdx.x) * vocab, vocab, uniforms[blockIdx.x]);
  if (threadIdx.x == 0) {
    out[blockIdx.x] = position;
  }
}

// The whole of Sampler::sample for one row: greedy rows take the argmax; the others run temperature, softmax,
// ordering (sort, or selection when 0 < top_k <= GPU_TOPK_SELECT_MAX in the Optimized version), the top-k
// cut, renormalization, scan, top-p cut and draw, all in shared memory.
//
// The top-k cut does not zero the tail: the first m = min(top_k, vocab) entries are all that can be drawn, so
// renormalizing, scanning and drawing over m entries equals the CPU's pass over the zero-filled row (the
// zeros add nothing to the sum, repeat the last scan value and have no weight). The second scan of the CPU
// (after the top-p filter) is not run either: it equals the first one up to the cut and is constant after it.
template <GpuImpl I>
__global__ void sample_kernel(const float* logits, const RowConfig* config, int vocab, int* tokens) {
  __shared__ float sP[MAX_VOCAB];
  __shared__ int sI[MAX_VOCAB];
  __shared__ float selP[SELECT_MAX];
  __shared__ int selI[SELECT_MAX];
  const int row = blockIdx.x;
  const float* x = logits + static_cast<size_t>(row) * vocab;
  const float temperature = config[row].temperature;

  if (temperature < GREEDY_TEMPERATURE_THRESHOLD) {  // same for every thread of the block
    const int token = block_argmax<I>(x, vocab);
    if (threadIdx.x == 0) {
      tokens[row] = token;
    }
    return;
  }

  const SoftmaxStats stats = softmax_stats<I>(x, vocab, temperature, sP);  // sP: the scaled logits

  const int topK = config[row].topK;
  const int m = (topK > 0 && topK < vocab) ? topK : vocab;
  float* probs = sP;
  int* ids = sI;
  if (I == GpuImpl::Optimized && m < vocab && m <= SELECT_MAX) {
    select_top_k<I>(sP, vocab, m, selP, selI);
    probs = selP;
    ids = selI;
  } else {
    sort_row<I>(sP, sI, vocab);
  }

  // The first m entries are the m largest keys in order; their probabilities are computed here, from the same
  // expressions as softmax_sequential, so the exp and the division are done once per entry that can be drawn.
  softmax_finish(probs, m, stats);
  float sum = 0.0f;
  for (int i = threadIdx.x; i < m; i += BLOCK) {
    sum += probs[i];
  }
  sum = block_sum<I>(sum);
  for (int i = threadIdx.x; i < m; i += BLOCK) {
    probs[i] /= sum;
  }
  __syncthreads();
  inclusive_scan<I>(probs, m);
  const int cut = top_p_cut(probs, m, config[row].topP);
  const int position = draw_position<I>(probs, cut, config[row].uniform);
  if (threadIdx.x == 0) {
    tokens[row] = ids[position];
  }
}

// ---- Host side ----

void check(cudaError_t error, const char* what) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
  }
}

// launch_rows waits for the kernel unless a timing scope (TimedLaunches) is open: the CUDA events that time a
// launch must be recorded before the host waits, or the latency of the wait would be counted as kernel time.
bool waitAfterLaunch = true;

struct TimedLaunches {
  TimedLaunches() { waitAfterLaunch = false; }
  ~TimedLaunches() { waitAfterLaunch = true; }
};

template <class Kernel, class... Args>
void launch_rows(Kernel kernel, int rows, Args... args) {
  if (rows < 1) {
    return;
  }
  launch(kernel, dim3(static_cast<unsigned>(rows)), dim3(BLOCK), args...);
  check(cudaGetLastError(), "kernel launch");
  if (waitAfterLaunch) {
    check(cudaDeviceSynchronize(), "kernel execution");
  }
}

void checkVocab(int vocab, bool needsShared) {
  if (vocab < 1) {
    throw std::invalid_argument("vocab must be >= 1");
  }
  if (needsShared && vocab > GPU_SAMPLING_MAX_VOCAB) {
    throw std::invalid_argument("vocab " + std::to_string(vocab) + " exceeds GPU_SAMPLING_MAX_VOCAB (" +
                                std::to_string(GPU_SAMPLING_MAX_VOCAB) + ")");
  }
}

}  // namespace

struct GpuSamplerBuffers {
  float* logits = nullptr;
  RowConfig* config = nullptr;
  int* tokens = nullptr;
  size_t logitCapacity = 0;  // floats
  int rowCapacity = 0;
  std::vector<RowConfig> hostConfig;
#ifdef __CUDACC__
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
#endif

  void release() {
    cudaFree(logits);
    cudaFree(config);
    cudaFree(tokens);
    logits = nullptr;
    config = nullptr;
    tokens = nullptr;
    logitCapacity = 0;
    rowCapacity = 0;
  }
};

GpuSampler::GpuSampler(GpuImpl impl) : impl_(impl), buffers_(new GpuSamplerBuffers()) {
#ifdef __CUDACC__
  check(cudaEventCreate(&buffers_->start), "cudaEventCreate");
  check(cudaEventCreate(&buffers_->stop), "cudaEventCreate");
#endif
}

GpuSampler::~GpuSampler() {
  buffers_->release();
#ifdef __CUDACC__
  cudaEventDestroy(buffers_->start);
  cudaEventDestroy(buffers_->stop);
#endif
  delete buffers_;
}

void GpuSampler::ensureCapacity(int rows, int vocab, bool needLogitBuffer) {
  const size_t logitCount = static_cast<size_t>(rows) * static_cast<size_t>(vocab);
  if (needLogitBuffer && logitCount > buffers_->logitCapacity) {
    cudaFree(buffers_->logits);
    buffers_->logits = nullptr;
    buffers_->logitCapacity = 0;
    check(cudaMalloc(&buffers_->logits, logitCount * sizeof(float)), "cudaMalloc logits");
    buffers_->logitCapacity = logitCount;
  }
  if (rows > buffers_->rowCapacity) {
    cudaFree(buffers_->config);
    cudaFree(buffers_->tokens);
    buffers_->rowCapacity = 0;
    const size_t n = static_cast<size_t>(rows);
    check(cudaMalloc(&buffers_->config, n * sizeof(RowConfig)), "cudaMalloc row config");
    check(cudaMalloc(&buffers_->tokens, n * sizeof(int)), "cudaMalloc tokens");
    buffers_->rowCapacity = rows;
  }
}

void GpuSampler::uploadRows(const float* logits, const float* d_logits, int rows, int vocab,
                            const SamplingParams* params, const float* uniforms) {
  if (rows < 0) {
    throw std::invalid_argument("rows must be >= 0");
  }
  checkVocab(vocab, false);
  rows_ = 0;
  inputLogits_ = nullptr;
  if (rows == 0) {
    return;
  }
  if ((logits == nullptr && d_logits == nullptr) || params == nullptr || uniforms == nullptr) {
    throw std::invalid_argument("logits, params and uniforms must not be null");
  }
  GpuSamplerBuffers& b = *buffers_;
  b.hostConfig.resize(static_cast<size_t>(rows));
  bool allGreedy = true;
  for (int r = 0; r < rows; ++r) {
    validate_sampling_params(params[r]);
    b.hostConfig[r] = {params[r].temperature, params[r].topK, params[r].topP, uniforms[r]};
  }
  for (int r = 0; r < rows; ++r) {
    allGreedy = allGreedy && params[r].temperature < GREEDY_TEMPERATURE_THRESHOLD;
  }
  // A row that is not greedy keeps its probabilities in shared memory, which limits the vocabulary; an argmax does not.
  checkVocab(vocab, !allGreedy);
  ensureCapacity(rows, vocab, d_logits == nullptr);
  const size_t n = static_cast<size_t>(rows);
  if (d_logits == nullptr) {
    check(cudaMemcpy(b.logits, logits, n * vocab * sizeof(float), cudaMemcpyHostToDevice), "copy logits");
    inputLogits_ = b.logits;
  } else {
    inputLogits_ = d_logits;
  }
  check(cudaMemcpy(b.config, b.hostConfig.data(), n * sizeof(RowConfig), cudaMemcpyHostToDevice), "copy row config");
  rows_ = rows;
  vocab_ = vocab;
}

void GpuSampler::upload(const float* logits, int rows, int vocab, const SamplingParams* params,
                        const float* uniforms) {
  uploadRows(logits, nullptr, rows, vocab, params, uniforms);
}

void GpuSampler::uploadDevice(const float* d_logits, int rows, int vocab, const SamplingParams* params,
                              const float* uniforms) {
  uploadRows(nullptr, d_logits, rows, vocab, params, uniforms);
}

double GpuSampler::run() {
  if (rows_ == 0) {
    return 0.0;
  }
  GpuSamplerBuffers& b = *buffers_;
#ifdef __CUDACC__
  TimedLaunches timed;
  check(cudaEventRecord(b.start), "cudaEventRecord");
#else
  Timer timer;
#endif
  if (impl_ == GpuImpl::Naive) {
    launch_rows(sample_kernel<GpuImpl::Naive>, rows_, inputLogits_, b.config, vocab_, b.tokens);
  } else {
    launch_rows(sample_kernel<GpuImpl::Optimized>, rows_, inputLogits_, b.config, vocab_, b.tokens);
  }
#ifdef __CUDACC__
  check(cudaEventRecord(b.stop), "cudaEventRecord");
  check(cudaEventSynchronize(b.stop), "cudaEventSynchronize");
  float milliseconds = 0.0f;
  check(cudaEventElapsedTime(&milliseconds, b.start, b.stop), "cudaEventElapsedTime");
  return milliseconds;
#else
  return timer.ms();
#endif
}

void GpuSampler::download(int* tokens) {
  if (rows_ == 0) {
    return;
  }
  check(cudaMemcpy(tokens, buffers_->tokens, static_cast<size_t>(rows_) * sizeof(int), cudaMemcpyDeviceToHost),
        "copy tokens");
  // A token outside the vocabulary means a kernel bug or corrupted device memory, never a valid answer: say so here
  // instead of handing an id like 2147483647 to the caller (the server would index its tokenizer with it).
  for (int r = 0; r < rows_; ++r) {
    if (tokens[r] < 0 || tokens[r] >= vocab_) {
      throw std::runtime_error("the GPU sampler returned token " + std::to_string(tokens[r]) + " for row " +
                               std::to_string(r) + ", outside the vocabulary of " + std::to_string(vocab_));
    }
  }
}

void GpuSampler::sampleRows(const float* logits, int rows, int vocab, const SamplingParams* params,
                            const float* uniforms, int* tokens) {
  upload(logits, rows, vocab, params, uniforms);
  run();
  download(tokens);
}

void GpuSampler::drawUniforms(Sampler* const* samplers, int num_requests, int vocab, std::vector<SamplingParams>* params,
                              std::vector<float>* uniforms) const {
  if (num_requests < 0 || vocab < 1) {
    throw std::invalid_argument("sampleRequests needs num_requests >= 0 and vocab >= 1");
  }
  for (int r = 0; r < num_requests; ++r) {
    if (samplers[r] == nullptr) {
      throw std::invalid_argument("sampleRequests: null sampler");
    }
  }
  // Validate the vocabulary before drawing, so a rejected batch leaves every generator where it was.
  bool allGreedy = true;
  for (int r = 0; r < num_requests; ++r) {
    allGreedy = allGreedy && samplers[r]->isGreedy();
  }
  checkVocab(vocab, !allGreedy);
  params->assign(static_cast<size_t>(num_requests), SamplingParams());
  uniforms->assign(static_cast<size_t>(num_requests), 0.0f);
  for (int r = 0; r < num_requests; ++r) {
    (*params)[r] = samplers[r]->params();
    if (!samplers[r]->isGreedy()) {
      (*uniforms)[r] = samplers[r]->nextUniform();
    }
  }
}

void GpuSampler::sampleRequests(Sampler* const* samplers, const float* logits, int num_requests, int vocab,
                                int* tokens) {
  std::vector<SamplingParams> params;
  std::vector<float> uniforms;
  drawUniforms(samplers, num_requests, vocab, &params, &uniforms);
  sampleRows(logits, num_requests, vocab, params.data(), uniforms.data(), tokens);
}

void GpuSampler::sampleRequestsDevice(Sampler* const* samplers, const float* d_logits, int num_requests, int vocab,
                                      int* tokens) {
  if (num_requests > 0 && d_logits == nullptr) {
    throw std::invalid_argument("sampleRequestsDevice: null device logits");
  }
  std::vector<SamplingParams> params;
  std::vector<float> uniforms;
  drawUniforms(samplers, num_requests, vocab, &params, &uniforms);
  uploadDevice(d_logits, num_requests, vocab, params.data(), uniforms.data());
  run();
  download(tokens);
}

// ---- Step by step ----

void gpu_argmax_rows(GpuImpl impl, const float* d_logits, int rows, int vocab, int* d_out) {
  checkVocab(vocab, false);
  if (impl == GpuImpl::Naive) {
    launch_rows(argmax_kernel<GpuImpl::Naive>, rows, d_logits, d_out, vocab);
  } else {
    launch_rows(argmax_kernel<GpuImpl::Optimized>, rows, d_logits, d_out, vocab);
  }
}

void gpu_softmax_rows(GpuImpl impl, const float* d_logits, const float* d_temperatures, int rows, int vocab,
                      float* d_probs) {
  checkVocab(vocab, false);
  if (impl == GpuImpl::Naive) {
    launch_rows(softmax_kernel<GpuImpl::Naive>, rows, d_logits, d_temperatures, d_probs, vocab);
  } else {
    launch_rows(softmax_kernel<GpuImpl::Optimized>, rows, d_logits, d_temperatures, d_probs, vocab);
  }
}

void gpu_sort_rows(GpuImpl impl, const float* d_probs, int rows, int vocab, float* d_sorted_probs,
                   int* d_order) {
  checkVocab(vocab, true);
  if (impl == GpuImpl::Naive) {
    launch_rows(sort_kernel<GpuImpl::Naive>, rows, d_probs, d_sorted_probs, d_order, vocab);
  } else {
    launch_rows(sort_kernel<GpuImpl::Optimized>, rows, d_probs, d_sorted_probs, d_order, vocab);
  }
}

void gpu_top_k_select_rows(GpuImpl impl, const float* d_probs, int rows, int vocab, int k, float* d_out_probs,
                           int* d_out_ids) {
  checkVocab(vocab, true);
  if (k < 1 || k > vocab || k > GPU_TOPK_SELECT_MAX) {
    throw std::invalid_argument("k must be in [1, min(vocab, GPU_TOPK_SELECT_MAX)]");
  }
  if (impl == GpuImpl::Naive) {
    launch_rows(top_k_select_kernel<GpuImpl::Naive>, rows, d_probs, d_out_probs, d_out_ids, vocab, k);
  } else {
    launch_rows(top_k_select_kernel<GpuImpl::Optimized>, rows, d_probs, d_out_probs, d_out_ids, vocab, k);
  }
}

void gpu_inclusive_scan_rows(GpuImpl impl, const float* d_values, int rows, int vocab, float* d_out) {
  checkVocab(vocab, true);
  if (impl == GpuImpl::Naive) {
    launch_rows(scan_kernel<GpuImpl::Naive>, rows, d_values, d_out, vocab);
  } else {
    launch_rows(scan_kernel<GpuImpl::Optimized>, rows, d_values, d_out, vocab);
  }
}

void gpu_top_p_count_rows(const float* d_cumulative, const float* d_top_p, int rows, int vocab, int* d_kept) {
  checkVocab(vocab, false);
  launch_rows(top_p_count_kernel, rows, d_cumulative, d_top_p, d_kept, vocab);
}

void gpu_draw_rows(GpuImpl impl, const float* d_cumulative, const float* d_uniforms, int rows, int vocab,
                   int* d_out) {
  checkVocab(vocab, false);
  if (impl == GpuImpl::Naive) {
    launch_rows(draw_kernel<GpuImpl::Naive>, rows, d_cumulative, d_uniforms, d_out, vocab);
  } else {
    launch_rows(draw_kernel<GpuImpl::Optimized>, rows, d_cumulative, d_uniforms, d_out, vocab);
  }
}

namespace {

// Time of one call of `work` in milliseconds: events around it on a GPU, the wall clock in the emulation.
template <class Work>
double timeOnce(Work work) {
#ifdef __CUDACC__
  cudaEvent_t start;
  cudaEvent_t stop;
  check(cudaEventCreate(&start), "cudaEventCreate");
  check(cudaEventCreate(&stop), "cudaEventCreate");
  {
    TimedLaunches timed;
    check(cudaEventRecord(start), "cudaEventRecord");
    work();
    check(cudaEventRecord(stop), "cudaEventRecord");
  }
  check(cudaEventSynchronize(stop), "cudaEventSynchronize");
  float milliseconds = 0.0f;
  check(cudaEventElapsedTime(&milliseconds, start, stop), "cudaEventElapsedTime");
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return milliseconds;
#else
  Timer timer;
  work();
  return timer.ms();
#endif
}

template <class Work>
GpuStepTime stepTime(const char* step, Work work, int runs, int warmup) {
  std::vector<double> times;
  for (int run = 0; run < warmup + runs; ++run) {
    const double ms = timeOnce(work);
    if (run >= warmup) {
      times.push_back(ms);
    }
  }
  std::sort(times.begin(), times.end());
  const size_t middle = times.size() / 2;
  const double median = times.size() % 2 == 1 ? times[middle] : 0.5 * (times[middle - 1] + times[middle]);
  return {step, median, times.front(), times.back(), runs};
}

}  // namespace

std::vector<GpuStepTime> gpu_step_times(GpuImpl impl, int rows, int vocab, int runs, int warmup) {
  if (rows < 1 || runs < 1 || warmup < 0) {
    throw std::invalid_argument("gpu_step_times needs rows >= 1, runs >= 1 and warmup >= 0");
  }
  checkVocab(vocab, true);
  const size_t count = static_cast<size_t>(rows) * vocab;
  // Normal logits (Box-Muller over a fixed linear congruential generator), the same for every call.
  std::vector<float> logits(count);
  uint32_t state = 12345u;
  auto nextUnit = [&state] {
    state = state * 1664525u + 1013904223u;
    return (static_cast<float>(state >> 8) + 0.5f) * (1.0f / 16777216.0f);
  };
  for (float& value : logits) {
    value = std::sqrt(-2.0f * std::log(nextUnit())) * std::cos(6.2831853f * nextUnit());
  }
  std::vector<float> ones(static_cast<size_t>(rows), 1.0f);
  std::vector<float> halves(static_cast<size_t>(rows), 0.5f);
  std::vector<RowConfig> config(static_cast<size_t>(rows), RowConfig{1.0f, 0, 0.9f, 0.5f});

  float* d_logits = nullptr;
  float* d_probs = nullptr;
  float* d_sorted = nullptr;
  float* d_cumulative = nullptr;
  float* d_temperatures = nullptr;
  float* d_uniforms = nullptr;
  int* d_order = nullptr;
  int* d_tokens = nullptr;
  RowConfig* d_config = nullptr;
  check(cudaMalloc(&d_logits, count * sizeof(float)), "cudaMalloc");
  check(cudaMalloc(&d_probs, count * sizeof(float)), "cudaMalloc");
  check(cudaMalloc(&d_sorted, count * sizeof(float)), "cudaMalloc");
  check(cudaMalloc(&d_cumulative, count * sizeof(float)), "cudaMalloc");
  check(cudaMalloc(&d_order, count * sizeof(int)), "cudaMalloc");
  check(cudaMalloc(&d_temperatures, ones.size() * sizeof(float)), "cudaMalloc");
  check(cudaMalloc(&d_uniforms, halves.size() * sizeof(float)), "cudaMalloc");
  check(cudaMalloc(&d_tokens, ones.size() * sizeof(int)), "cudaMalloc");
  check(cudaMalloc(&d_config, config.size() * sizeof(RowConfig)), "cudaMalloc");
  check(cudaMemcpy(d_logits, logits.data(), count * sizeof(float), cudaMemcpyHostToDevice), "copy");
  check(cudaMemcpy(d_temperatures, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
  check(cudaMemcpy(d_uniforms, halves.data(), halves.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
  check(cudaMemcpy(d_config, config.data(), config.size() * sizeof(RowConfig), cudaMemcpyHostToDevice), "copy");
  gpu_softmax_rows(impl, d_logits, d_temperatures, rows, vocab, d_probs);  // inputs of the later steps
  gpu_sort_rows(impl, d_probs, rows, vocab, d_sorted, d_order);
  gpu_inclusive_scan_rows(impl, d_sorted, rows, vocab, d_cumulative);

  std::vector<GpuStepTime> times;
  times.push_back(stepTime("argmax", [&] { gpu_argmax_rows(impl, d_logits, rows, vocab, d_tokens); }, runs, warmup));
  times.push_back(stepTime("softmax", [&] { gpu_softmax_rows(impl, d_logits, d_temperatures, rows, vocab, d_probs); }, runs, warmup));
  times.push_back(stepTime("sort", [&] { gpu_sort_rows(impl, d_probs, rows, vocab, d_sorted, d_order); }, runs, warmup));
  times.push_back(stepTime("scan", [&] { gpu_inclusive_scan_rows(impl, d_sorted, rows, vocab, d_cumulative); }, runs, warmup));
  times.push_back(stepTime("draw", [&] { gpu_draw_rows(impl, d_cumulative, d_uniforms, rows, vocab, d_tokens); }, runs, warmup));
  times.push_back(stepTime("fused", [&] {
                     if (impl == GpuImpl::Naive) {
                       launch_rows(sample_kernel<GpuImpl::Naive>, rows, d_logits, d_config, vocab, d_tokens);
                     } else {
                       launch_rows(sample_kernel<GpuImpl::Optimized>, rows, d_logits, d_config, vocab, d_tokens);
                     }
                   }, runs, warmup));

  cudaFree(d_logits);
  cudaFree(d_probs);
  cudaFree(d_sorted);
  cudaFree(d_cumulative);
  cudaFree(d_order);
  cudaFree(d_temperatures);
  cudaFree(d_uniforms);
  cudaFree(d_tokens);
  cudaFree(d_config);
  return times;
}

}  // namespace tinyllm
