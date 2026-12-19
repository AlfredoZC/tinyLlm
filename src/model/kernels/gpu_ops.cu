// GPU kernels of the transformer: see gpu_ops.h for the list, the CPU counterpart and the course file each kernel
// mirrors. Naive is the mapping the course teaches first (one thread per output element); Optimized replaces what is
// slow about it with the course's own tools (coalescing, shared-memory tiles, warp reductions, thread coarsening,
// fusion). Both versions are kept: the report compares them (E15 to E17).
//
// Block sizes (D50): on a real GPU the blocks are the sizes below; in the emulation of cuda_compat.h (every thread is an
// OS thread and every barrier spins) they are smaller, which keeps every multi-warp and multi-tile path exercised and
// the tests fast. BY_BACKEND(gpu, emulated) picks one at compile time.

#include "model/kernels/gpu_ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_compat.h"

namespace tinyllm {

namespace {

constexpr int WARP = 32;
constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr float INV_SQRT_2 = 0.70710678118654752f;

constexpr int ELEM_BLOCK = BY_BACKEND(256, 32);      // elementwise kernels: threads per block (one warp emulated)
constexpr int LN_BLOCK = BY_BACKEND(128, 64);        // layer norm: threads per row (4 warps; 2 in the emulation)
constexpr int LINEAR_WARPS = BY_BACKEND(4, 2);       // warp-per-output linear: warps (output rows) per block
constexpr int TILE = BY_BACKEND(16, 8);              // tiled linear: TILE x TILE threads, a TILE x TILE tile of x and of W
constexpr int NAIVE_BLOCK_2D = BY_BACKEND(16, 8);    // naive linear: threads per side
constexpr int CONV_BLOCK = BY_BACKEND(128, 64);      // convolution: channels per block
constexpr int CONV_TILE = BY_BACKEND(16, 4);         // convolution: tokens per thread (a sliding window in registers)
constexpr int ATT_BLOCK = BY_BACKEND(128, 64);       // attention: threads per (query, head) block
constexpr int ATT_CHUNK = BY_BACKEND(256, 16);       // attention: keys whose scores sit in shared memory at once
constexpr int LINEAR_WARP_MAX_ROWS = 8;              // rows the warp-per-output kernel accumulates in registers
constexpr int MAX_CONV_WIDTH = 8;

static_assert(LN_BLOCK % WARP == 0 && ATT_BLOCK % WARP == 0, "the warp reductions use whole warps");
static_assert(ATT_BLOCK / WARP <= WARP, "one partial per warp must fit in a warp");
static_assert(LINEAR_WARPS * WARP <= 1024, "block size");

// Rows up to which the Optimized linear uses the warp-per-output kernel (set by gpu_set_linear_warp_rows).
int g_linear_warp_rows = LINEAR_WARP_MAX_ROWS;

// ---- small device helpers ----

__device__ inline float gelu_value(float x) {
  return 0.5f * x * (1.0f + erff(x * INV_SQRT_2));
}

// Result of a linear layer: stored, GELU applied, or added to the output (epilogues of GpuEpilogue as ints).
constexpr int EPILOGUE_NONE = 0;
constexpr int EPILOGUE_GELU = 1;
constexpr int EPILOGUE_ADD = 2;

__device__ inline void store_result(float* y, int index, float value, int epilogue) {
  if (epilogue == EPILOGUE_GELU) {
    y[index] = gelu_value(value);
  } else if (epilogue == EPILOGUE_ADD) {
    y[index] += value;
  } else {
    y[index] = value;
  }
}

__device__ inline float warp_sum(float value) {
  for (int mask = WARP / 2; mask > 0; mask /= 2) {
    value += __shfl_xor_sync(FULL_MASK, value, mask);
  }
  return value;
}

__device__ inline float warp_max(float value) {
  for (int mask = WARP / 2; mask > 0; mask /= 2) {
    value = fmaxf_(value, __shfl_xor_sync(FULL_MASK, value, mask));
  }
  return value;
}

// Block reductions: a butterfly with __shfl_xor_sync inside each warp (08_reduction/05_warp_reduce.cu), then the
// per-warp partials combined in the same order by every thread, so the result is the same in all of them
// (07_two_stage_warp_kernel.cu). Every thread of the block must call them (they contain barriers).
template <int BLOCK>
__device__ float block_sum(float value) {
  __shared__ float partial[BLOCK / WARP];
  value = warp_sum(value);
  if (threadIdx.x % WARP == 0) {
    partial[threadIdx.x / WARP] = value;
  }
  __syncthreads();
  float result = partial[0];
  for (int w = 1; w < BLOCK / WARP; ++w) {
    result += partial[w];
  }
  __syncthreads();
  return result;
}

template <int BLOCK>
__device__ float block_max(float value) {
  __shared__ float partial[BLOCK / WARP];
  value = warp_max(value);
  if (threadIdx.x % WARP == 0) {
    partial[threadIdx.x / WARP] = value;
  }
  __syncthreads();
  float result = partial[0];
  for (int w = 1; w < BLOCK / WARP; ++w) {
    result = fmaxf_(result, partial[w]);
  }
  __syncthreads();
  return result;
}

bool aligned16(const void* pointer) {
  return reinterpret_cast<uintptr_t>(pointer) % 16 == 0;
}

// ---- host helpers ----

template <class Kernel, class... Args>
void launch_checked(Kernel kernel, dim3 grid, dim3 block, Args... args) {
  launch(kernel, grid, block, args...);
  gpu_check(cudaGetLastError(), "kernel launch");
}

unsigned blocks_for(long long count, int block) {
  return static_cast<unsigned>((count + block - 1) / block);
}

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

// ======================================================================================================
// Embedding
// ======================================================================================================

// Naive: one thread per output element, as 03_vector_add_any_n.cu.
__global__ void embedding_naive_kernel(const float* tok_emb, const float* pos_emb, const int* tokens,
                                       const int* positions, int first_position, int rows, int d_model, float* x) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < rows * d_model) {
    const int row = index / d_model;
    const int c = index % d_model;
    const int position = positions != nullptr ? positions[row] : first_position + row;
    x[index] = tok_emb[tokens[row] * d_model + c] + pos_emb[position * d_model + c];
  }
}

// Optimized: one float4 per thread (4 floats per load, 04_performance/04_float4_vector_add.cu); d_model % 4 == 0.
__global__ void embedding_vector_kernel(const float* tok_emb, const float* pos_emb, const int* tokens,
                                        const int* positions, int first_position, int rows, int d_model, float* x) {
  const int quads = d_model / 4;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < rows * quads) {
    const int row = index / quads;
    const int c = index % quads;
    const int position = positions != nullptr ? positions[row] : first_position + row;
    const float4 a = reinterpret_cast<const float4*>(tok_emb + tokens[row] * d_model)[c];
    const float4 b = reinterpret_cast<const float4*>(pos_emb + position * d_model)[c];
    float4 sum;
    sum.x = a.x + b.x;
    sum.y = a.y + b.y;
    sum.z = a.z + b.z;
    sum.w = a.w + b.w;
    reinterpret_cast<float4*>(x + row * d_model)[c] = sum;
  }
}

// ======================================================================================================
// Layer norm
// ======================================================================================================

// Naive: one thread per row with the two sequential passes of layer_norm_sequential (the sum of
// 08_reduction/01_sequential_reduction.cu run by one thread). A decode step has one row: one thread.
__global__ void layer_norm_naive_kernel(const float* x, const float* gamma, const float* beta, float* y, int rows,
                                        int d_model, float eps) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < rows) {
    const float* row = &x[r * d_model];
    float sum = 0.0f;
    for (int c = 0; c < d_model; ++c) {
      sum += row[c];
    }
    const float mean = sum / static_cast<float>(d_model);
    float squared_sum = 0.0f;
    for (int c = 0; c < d_model; ++c) {
      const float distance = row[c] - mean;
      squared_sum += distance * distance;
    }
    const float variance = squared_sum / static_cast<float>(d_model);
    const float inverse_std = 1.0f / sqrtf(variance + eps);
    for (int c = 0; c < d_model; ++c) {
      y[r * d_model + c] = (row[c] - mean) * inverse_std * gamma[c] + beta[c];
    }
  }
}

// Optimized: one block per row; the threads stride over the row (coalesced), and the mean and the variance are block
// reductions (two passes, like the CPU: the variance is the mean of the squared distances to the mean).
__global__ void layer_norm_block_kernel(const float* x, const float* gamma, const float* beta, float* y, int rows,
                                        int d_model, float eps) {
  const int r = blockIdx.x;
  const int t = threadIdx.x;
  const float* row = &x[r * d_model];
  float sum = 0.0f;
  for (int c = t; c < d_model; c += LN_BLOCK) {
    sum += row[c];
  }
  const float mean = block_sum<LN_BLOCK>(sum) / static_cast<float>(d_model);
  float squared_sum = 0.0f;
  for (int c = t; c < d_model; c += LN_BLOCK) {
    const float distance = row[c] - mean;
    squared_sum += distance * distance;
  }
  const float variance = block_sum<LN_BLOCK>(squared_sum) / static_cast<float>(d_model);
  const float inverse_std = 1.0f / sqrtf(variance + eps);
  // Every thread has finished reading its elements (the reductions end in a barrier), so writing in place is safe.
  for (int c = t; c < d_model; c += LN_BLOCK) {
    y[r * d_model + c] = (row[c] - mean) * inverse_std * gamma[c] + beta[c];
  }
  (void)rows;
}

// ======================================================================================================
// Linear: y = x * W^T + b
// ======================================================================================================

// Naive decode form: one thread per output, 01_first_kernels/12_matvec.cu. Neighbouring threads read rows of W
// that are in_features floats apart: the loads are not coalesced.
__global__ void matvec_naive_kernel(const float* x, const float* weight, const float* bias, float* y, int in_features,
                                    int out_features) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < out_features) {
    float sum = 0.0f;
    for (int j = 0; j < in_features; ++j) {
      sum += weight[i * in_features + j] * x[j];
    }
    y[i] = bias != nullptr ? sum + bias[i] : sum;
  }
}

// Naive prefill form: one thread per output element of a 2D grid, 01_first_kernels/07_matmul.cu with the weight read as
// its transpose.
__global__ void matmul_naive_kernel(const float* x, const float* weight, const float* bias, float* y, int rows,
                                    int in_features, int out_features) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < rows && col < out_features) {
    float sum = 0.0f;
    for (int k = 0; k < in_features; ++k) {
      sum += x[row * in_features + k] * weight[col * in_features + k];
    }
    y[row * out_features + col] = bias != nullptr ? sum + bias[col] : sum;
  }
}

// Optimized decode form: one WARP per output row of W. The 32 lanes read consecutive floats of that row (a coalesced
// 128-byte request), accumulate privately and combine with a warp reduction (08_reduction/05_warp_reduce.cu). Up to
// LINEAR_WARP_MAX_ROWS rows of x share every weight value read (batched decode), so W is read once for all of them.
// The whole warp has the same `col`, so the early return keeps the shuffles legal.
__global__ void linear_warp_kernel(const float* x, const float* weight, const float* bias, float* y, int rows,
                                   int in_features, int out_features, int epilogue) {
  const int warp = threadIdx.x / WARP;
  const int lane = threadIdx.x % WARP;
  const int col = blockIdx.x * LINEAR_WARPS + warp;
  if (col >= out_features) {
    return;
  }
  float accumulator[LINEAR_WARP_MAX_ROWS];
  for (int r = 0; r < LINEAR_WARP_MAX_ROWS; ++r) {
    accumulator[r] = 0.0f;
  }
  const float* weight_row = &weight[col * in_features];
  for (int k = lane; k < in_features; k += WARP) {
    const float w = weight_row[k];
    for (int r = 0; r < LINEAR_WARP_MAX_ROWS; ++r) {
      if (r < rows) {
        accumulator[r] += w * x[r * in_features + k];
      }
    }
  }
  for (int r = 0; r < LINEAR_WARP_MAX_ROWS; ++r) {
    if (r < rows) {
      const float sum = warp_sum(accumulator[r]);
      if (lane == 0) {
        store_result(y, r * out_features + col, bias != nullptr ? sum + bias[col] : sum, epilogue);
      }
    }
  }
}

// Optimized prefill form: shared-memory tiles (03_memory_tiling/04_tiled_matmul_boundary.cu). A thread block computes
// a TILE x TILE tile of y. Both tiles are loaded along in_features (x[row][k] and W[col][k]), so neighbouring threads
// read neighbouring floats: coalesced loads, which is the corner turning of 04_performance/03_corner_turning.cu
// (W is the transposed operand). The W tile is stored with a row of TILE + 1 floats so that the threads of a warp,
// which read different rows of it, hit different banks (05_bank_conflicts_padding.cu). Out-of-range elements load 0.
__global__ void linear_tiled_kernel(const float* x, const float* weight, const float* bias, float* y, int rows,
                                    int in_features, int out_features, int epilogue) {
  __shared__ float x_tile[TILE][TILE + 1];
  __shared__ float w_tile[TILE][TILE + 1];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row = blockIdx.y * TILE + ty;
  const int col = blockIdx.x * TILE + tx;
  const int w_row = blockIdx.x * TILE + ty;  // the W row this thread loads (it is a column of y for the block)
  float sum = 0.0f;
  for (int k0 = 0; k0 < in_features; k0 += TILE) {
    const int k = k0 + tx;
    x_tile[ty][tx] = (row < rows && k < in_features) ? x[row * in_features + k] : 0.0f;
    w_tile[ty][tx] = (w_row < out_features && k < in_features) ? weight[w_row * in_features + k] : 0.0f;
    __syncthreads();
    for (int kk = 0; kk < TILE; ++kk) {
      sum += x_tile[ty][kk] * w_tile[tx][kk];
    }
    __syncthreads();
  }
  if (row < rows && col < out_features) {
    store_result(y, row * out_features + col, bias != nullptr ? sum + bias[col] : sum, epilogue);
  }
}

// ======================================================================================================
// Elementwise
// ======================================================================================================

__global__ void gelu_scalar_kernel(const float* x, float* y, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    y[i] = gelu_value(x[i]);
  }
}

__global__ void gelu_vector_kernel(const float* x, float* y, int quads) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < quads) {
    float4 v = reinterpret_cast<const float4*>(x)[i];
    v.x = gelu_value(v.x);
    v.y = gelu_value(v.y);
    v.z = gelu_value(v.z);
    v.w = gelu_value(v.w);
    reinterpret_cast<float4*>(y)[i] = v;
  }
}

__global__ void residual_scalar_kernel(float* x, const float* y, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    x[i] += y[i];
  }
}

__global__ void residual_vector_kernel(float* x, const float* y, int quads) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < quads) {
    float4 a = reinterpret_cast<float4*>(x)[i];
    const float4 b = reinterpret_cast<const float4*>(y)[i];
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
    reinterpret_cast<float4*>(x)[i] = a;
  }
}

// ======================================================================================================
// Causal depthwise convolution
// ======================================================================================================

// Value of the input of channel c at `position` of the sequence: x for position >= 0, the history (rows are the
// inputs that came before, oldest first) for a negative one, zero without history.
__device__ inline float conv_input(const float* x, const float* history, int position, int num_history, int d_model,
                                   int c) {
  if (position >= 0) {
    return x[position * d_model + c];
  }
  return history != nullptr ? history[(position + num_history) * d_model + c] : 0.0f;
}

// Naive: one thread per output (t, c), 05_conv/01_conv1d.cu with the filter ending at the current token. Neighbouring
// threads have neighbouring channels, so the loads are already coalesced; every input is read conv_width times.
__global__ void conv_naive_kernel(const float* x, const float* weight, const float* bias, const float* history,
                                  float* y, int num_tokens, int d_model, int conv_width) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < num_tokens * d_model) {
    const int t = index / d_model;
    const int c = index % d_model;
    const int num_history = conv_width - 1;
    float sum = bias[c];
    for (int j = 0; j < conv_width; ++j) {
      sum += weight[c * conv_width + j] * conv_input(x, history, t - num_history + j, num_history, d_model, c);
    }
    y[index] = sum;
  }
}

// Optimized: a thread owns channel c and walks CONV_TILE consecutive tokens, keeping the last conv_width inputs in
// registers (a sliding window), with the filter in registers as well: every input is read from memory once instead
// of conv_width times (thread coarsening along the tokens, 04_performance/06_thread_coarsening.cu; the tile of
// 05_conv/04_conv2d_tiled.cu has a halo, here it is the conv_width - 1 inputs read before the first token of the tile
// = the cost of the halo is (conv_width - 1) / CONV_TILE extra reads). The result is written, or added to the
// residual stream (fusion with the residual add). Template on the filter width so the loops unroll.
template <int W>
__global__ void conv_window_kernel(const float* x, const float* weight, const float* bias, const float* history,
                                   float* y, float* residual, int num_tokens, int d_model) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= d_model) {
    return;
  }
  const int t_begin = blockIdx.y * CONV_TILE;
  const int t_end = imin(t_begin + CONV_TILE, num_tokens);
  float filter[W];
  float window[W];
  for (int j = 0; j < W; ++j) {
    filter[j] = weight[c * W + j];
  }
  const float b = bias[c];
  for (int j = 0; j < W - 1; ++j) {
    window[j] = conv_input(x, history, t_begin - (W - 1) + j, W - 1, d_model, c);
  }
  for (int t = t_begin; t < t_end; ++t) {
    window[W - 1] = x[t * d_model + c];
    float sum = b;
    for (int j = 0; j < W; ++j) {
      sum += filter[j] * window[j];
    }
    if (residual != nullptr) {
      residual[t * d_model + c] += sum;
    } else {
      y[t * d_model + c] = sum;
    }
    for (int j = 0; j < W - 1; ++j) {
      window[j] = window[j + 1];
    }
  }
}

// history = the last conv_width - 1 rows of [history; x]. Every channel is independent, so a thread owns a whole
// column: it reads the old rows into registers before writing the new ones (no race between the rows).
__global__ void conv_history_kernel(const float* x, float* history, int num_tokens, int d_model, int conv_width) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < d_model) {
    const int num_history = conv_width - 1;
    float old_rows[MAX_CONV_WIDTH];
    for (int i = 0; i < num_history; ++i) {
      old_rows[i] = history[i * d_model + c];
    }
    for (int i = 0; i < num_history; ++i) {
      const int source = num_tokens + i;
      history[i * d_model + c] = source < num_history ? old_rows[source] : x[(source - num_history) * d_model + c];
    }
  }
}

// Decode batch: row r is the next token of the sequence in slot slots[r]. Thread (r, c) owns the column c of the
// history of that slot, so it can read the old rows and shift them in the same kernel without a race.
__global__ void conv_decode_kernel(const float* x, const float* weight, const float* bias, float* history,
                                   size_t slot_stride, const int* slots, float* y, float* residual, int rows,
                                   int d_model, int conv_width) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < rows * d_model) {
    const int r = index / d_model;
    const int c = index % d_model;
    const int num_history = conv_width - 1;
    float* slot_history = history + static_cast<size_t>(slots[r]) * slot_stride;
    float sum = bias[c];
    for (int j = 0; j < num_history; ++j) {
      sum += weight[c * conv_width + j] * slot_history[j * d_model + c];
    }
    const float input = x[index];
    sum += weight[c * conv_width + num_history] * input;
    for (int j = 0; j + 1 < num_history; ++j) {
      slot_history[j * d_model + c] = slot_history[(j + 1) * d_model + c];
    }
    if (num_history > 0) {
      slot_history[(num_history - 1) * d_model + c] = input;
    }
    if (residual != nullptr) {
      residual[index] += sum;
    } else {
      y[index] = sum;
    }
  }
}

// ======================================================================================================
// Splitting the QKV projection into q and the KV cache
// ======================================================================================================

// One thread per element of qkv [rows, 3 * d_model]: q goes to its array, k and v to (slot, head, position, i) of
// the cache [slot][head][capacity][head_dim].
__global__ void split_qkv_kernel(const float* qkv, float* q, float* k_cache, float* v_cache, const int* slots,
                                 const int* positions, int slot0, int position0, int rows, int capacity,
                                 int num_heads, int head_dim) {
  const int d_model = num_heads * head_dim;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < rows * 3 * d_model) {
    const int row = index / (3 * d_model);
    const int j = index % (3 * d_model);
    const float value = qkv[index];
    if (j < d_model) {
      q[row * d_model + j] = value;
    } else {
      const int slot = slots != nullptr ? slots[row] : slot0;
      const int position = positions != nullptr ? positions[row] : position0 + row;
      const int within = (j < 2 * d_model) ? j - d_model : j - 2 * d_model;
      const int head = within / head_dim;
      const int i = within % head_dim;
      const size_t at = ((static_cast<size_t>(slot) * num_heads + head) * capacity + position) * head_dim + i;
      (j < 2 * d_model ? k_cache : v_cache)[at] = value;
    }
  }
}

// ======================================================================================================
// Attention
// ======================================================================================================

__device__ inline int first_visible_key(int position, int window) {
  return (window > 0 && position - window + 1 > 0) ? position - window + 1 : 0;
}

struct AttentionRow {
  int slot;
  int position;
};

__device__ inline AttentionRow attention_row(const int* slots, const int* positions, int slot0, int position0,
                                             int row) {
  return {slots != nullptr ? slots[row] : slot0, positions != nullptr ? positions[row] : position0 + row};
}

// Naive, kernel 1 of 3 (13_attention/03_attention_three_kernels.cu, scaled_QKT_kernel): one thread per (row, head,
// key position) writes the scaled score to the global scratch S [row][head][capacity]. Positions the mask hides are
// not written (and never read by the next kernels).
__global__ void attention_scores_kernel(const float* q, const float* k_cache, float* scores, const int* slots,
                                        const int* positions, int slot0, int position0, int rows, int num_heads,
                                        int head_dim, int capacity, int window) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < rows * num_heads * capacity) {
    const int row = index / (num_heads * capacity);
    const int head = (index / capacity) % num_heads;
    const int col = index % capacity;
    const AttentionRow at = attention_row(slots, positions, slot0, position0, row);
    if (col <= at.position && col >= first_visible_key(at.position, window)) {
      const float* query = &q[row * num_heads * head_dim + head * head_dim];
      const float* key = &k_cache[((static_cast<size_t>(at.slot) * num_heads + head) * capacity + col) * head_dim];
      float dot = 0.0f;
      for (int k = 0; k < head_dim; ++k) {
        dot += query[k] * key[k];
      }
      scores[index] = (1.0f / sqrtf(static_cast<float>(head_dim))) * dot;
    }
  }
}

// Naive, kernel 2 of 3 (02_softmax_kernel.cu): one thread per (row, head) turns its row of S into probabilities in
// place: maximum, E = exp(S - max), D = sum of E, P = E / D.
__global__ void attention_softmax_kernel(float* scores, const int* slots, const int* positions, int slot0,
                                         int position0, int rows, int num_heads, int capacity, int window) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < rows * num_heads) {
    const int row = index / num_heads;
    const AttentionRow at = attention_row(slots, positions, slot0, position0, row);
    float* s = &scores[static_cast<size_t>(index) * capacity];
    const int first = first_visible_key(at.position, window);
    float max_score = -INFINITY;
    for (int col = first; col <= at.position; ++col) {
      max_score = fmaxf_(max_score, s[col]);
    }
    float denominator = 0.0f;
    for (int col = first; col <= at.position; ++col) {
      s[col] = expf(s[col] - max_score);
      denominator += s[col];
    }
    for (int col = first; col <= at.position; ++col) {
      s[col] /= denominator;
    }
  }
}

// Naive, kernel 3 of 3 (PV_kernel): one thread per output element (row, head, i): out = sum over keys of P * V.
__global__ void attention_pv_kernel(const float* scores, const float* v_cache, float* out, const int* slots,
                                    const int* positions, int slot0, int position0, int rows, int num_heads,
                                    int head_dim, int capacity, int window) {
  const int d_model = num_heads * head_dim;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < rows * d_model) {
    const int row = index / d_model;
    const int head = (index % d_model) / head_dim;
    const int i = index % head_dim;
    const AttentionRow at = attention_row(slots, positions, slot0, position0, row);
    const float* p = &scores[(static_cast<size_t>(row) * num_heads + head) * capacity];
    const float* values = &v_cache[(static_cast<size_t>(at.slot) * num_heads + head) * capacity * head_dim];
    float sum = 0.0f;
    for (int col = first_visible_key(at.position, window); col <= at.position; ++col) {
      sum += p[col] * values[col * head_dim + i];
    }
    out[index] = sum;
  }
}

// Optimized: ONE kernel per (query row, head), no score matrix in global memory (13_attention/05_flash_attention.cu).
// The block walks the visible keys in chunks of ATT_CHUNK:
//   1. scores of the chunk: warp w handles keys w, w + warps, ...; its 32 lanes read the key row coalesced (head_dim
//      floats), multiply by the query held in shared memory and combine with a warp reduction;
//   2. running maximum m and sum D with the online softmax of 04_online_softmax.cu: when the maximum grows, the sum
//      and the output accumulators already collected are multiplied by exp(m_old - m_new);
//   3. output: the block is split into G = ATT_BLOCK / head_dim groups of head_dim threads; thread (g, i) adds
//      exp(s - m) * V[key][i] over the keys g, g + G, ... of the chunk, so V is read coalesced along i.
// The cost is proportional to the number of visible keys, so with a window of w tokens it does not grow with the
// context (the band of the question in section 4 of the assignment). The cache layout [slot][head][capacity][head_dim]
// of D15 makes the keys of a head contiguous.
__global__ void attention_fused_kernel(const float* q, const float* k_cache, const float* v_cache, float* out,
                                       const int* slots, const int* positions, int slot0, int position0,
                                       int num_heads, int head_dim, int capacity, int window) {
  __shared__ float query[ATT_BLOCK];
  __shared__ float chunk_scores[ATT_CHUNK];
  __shared__ float partial[ATT_BLOCK];
  constexpr int N_WARPS = ATT_BLOCK / WARP;
  const int t = threadIdx.x;
  const int warp = t / WARP;
  const int lane = t % WARP;
  const int d_model = num_heads * head_dim;
  const int row = blockIdx.x / num_heads;
  const int head = blockIdx.x % num_heads;
  const AttentionRow at = attention_row(slots, positions, slot0, position0, row);
  const size_t base = (static_cast<size_t>(at.slot) * num_heads + head) * capacity * head_dim;
  const float* keys = k_cache + base;
  const float* values = v_cache + base;
  const int first = first_visible_key(at.position, window);
  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

  if (t < head_dim) {
    query[t] = q[row * d_model + head * head_dim + t];
  }
  __syncthreads();

  const int groups = ATT_BLOCK / head_dim;
  const bool active = t < groups * head_dim;
  const int group = t / head_dim;
  const int component = t % head_dim;
  float running_max = -INFINITY;
  float denominator = 0.0f;
  float accumulator = 0.0f;

  for (int chunk_start = first; chunk_start <= at.position; chunk_start += ATT_CHUNK) {
    const int n = imin(ATT_CHUNK, at.position - chunk_start + 1);
    for (int j = warp; j < n; j += N_WARPS) {
      const float* key = keys + static_cast<size_t>(chunk_start + j) * head_dim;
      float dot = 0.0f;
      for (int e = lane; e < head_dim; e += WARP) {
        dot += query[e] * key[e];
      }
      dot = warp_sum(dot);
      if (lane == 0) {
        chunk_scores[j] = scale * dot;
      }
    }
    __syncthreads();
    float local_max = -INFINITY;
    for (int j = t; j < n; j += ATT_BLOCK) {
      local_max = fmaxf_(local_max, chunk_scores[j]);
    }
    const float new_max = fmaxf_(running_max, block_max<ATT_BLOCK>(local_max));
    const float rescale = expf(running_max - new_max);  // 0 for the first chunk (running_max = -inf)
    float local_sum = 0.0f;
    for (int j = t; j < n; j += ATT_BLOCK) {
      const float e = expf(chunk_scores[j] - new_max);
      chunk_scores[j] = e;
      local_sum += e;
    }
    denominator = denominator * rescale + block_sum<ATT_BLOCK>(local_sum);  // ends in a barrier: chunk_scores is final
    running_max = new_max;
    accumulator *= rescale;
    if (active) {
      for (int j = group; j < n; j += groups) {
        accumulator += chunk_scores[j] * values[static_cast<size_t>(chunk_start + j) * head_dim + component];
      }
    }
    __syncthreads();  // chunk_scores is overwritten by the next chunk
  }
  partial[t] = active ? accumulator : 0.0f;
  __syncthreads();
  if (t < head_dim) {
    float sum = 0.0f;
    for (int g = 0; g < groups; ++g) {
      sum += partial[g * head_dim + t];
    }
    out[row * d_model + head * head_dim + t] = sum / denominator;
  }
}

}  // namespace

// ======================================================================================================
// Host side
// ======================================================================================================

void gpu_check(int error, const char* what) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(static_cast<cudaError_t>(error)));
  }
}

float* gpu_alloc_floats(size_t count) {
  float* pointer = nullptr;
  gpu_check(cudaMalloc(&pointer, (count == 0 ? 1 : count) * sizeof(float)), "cudaMalloc");
  return pointer;
}

void gpu_free(void* device_pointer) {
  cudaFree(device_pointer);
}

void gpu_upload(void* device_destination, const void* host_source, size_t bytes) {
  gpu_check(cudaMemcpy(device_destination, host_source, bytes, cudaMemcpyHostToDevice), "copy to the device");
}

void gpu_download(void* host_destination, const void* device_source, size_t bytes) {
  gpu_check(cudaMemcpy(host_destination, device_source, bytes, cudaMemcpyDeviceToHost), "copy to the host");
}

void gpu_synchronize() {
  gpu_check(cudaDeviceSynchronize(), "kernel execution");
}

int gpu_attention_max_head_dim() {
  return ATT_BLOCK;
}

int gpu_max_conv_width() {
  return MAX_CONV_WIDTH;
}

int gpu_linear_warp_max_rows() {
  return LINEAR_WARP_MAX_ROWS;
}

void gpu_set_linear_warp_rows(int rows) {
  g_linear_warp_rows = std::max(0, std::min(rows, LINEAR_WARP_MAX_ROWS));
}

void gpu_embedding_lookup(GpuImpl impl, const float* d_tok_emb, const float* d_pos_emb, const int* d_tokens,
                          const int* d_positions, int first_position, int rows, int d_model, float* d_x) {
  require(rows >= 0 && d_model >= 1, "embedding: rows must be >= 0 and d_model >= 1");
  if (rows == 0) {
    return;
  }
  const bool vector = impl == GpuImpl::Optimized && d_model % 4 == 0 && aligned16(d_tok_emb) && aligned16(d_pos_emb) &&
                      aligned16(d_x);
  if (vector) {
    launch_checked(embedding_vector_kernel, dim3(blocks_for(static_cast<long long>(rows) * (d_model / 4), ELEM_BLOCK)),
                   dim3(ELEM_BLOCK), d_tok_emb, d_pos_emb, d_tokens, d_positions, first_position, rows, d_model, d_x);
  } else {
    launch_checked(embedding_naive_kernel, dim3(blocks_for(static_cast<long long>(rows) * d_model, ELEM_BLOCK)),
                   dim3(ELEM_BLOCK), d_tok_emb, d_pos_emb, d_tokens, d_positions, first_position, rows, d_model, d_x);
  }
}

void gpu_layer_norm(GpuImpl impl, const float* d_x, const float* d_gamma, const float* d_beta, float* d_y, int rows,
                    int d_model, float eps) {
  require(rows >= 0 && d_model >= 1, "layer_norm: rows must be >= 0 and d_model >= 1");
  if (rows == 0) {
    return;
  }
  if (impl == GpuImpl::Naive) {
    launch_checked(layer_norm_naive_kernel, dim3(blocks_for(rows, ELEM_BLOCK)), dim3(ELEM_BLOCK), d_x, d_gamma, d_beta,
                   d_y, rows, d_model, eps);
  } else {
    launch_checked(layer_norm_block_kernel, dim3(static_cast<unsigned>(rows)), dim3(LN_BLOCK), d_x, d_gamma, d_beta,
                   d_y, rows, d_model, eps);
  }
}

void gpu_gelu(GpuImpl impl, const float* d_x, float* d_y, int count) {
  require(count >= 0, "gelu: count must be >= 0");
  if (count == 0) {
    return;
  }
  if (impl == GpuImpl::Optimized && count % 4 == 0 && aligned16(d_x) && aligned16(d_y)) {
    launch_checked(gelu_vector_kernel, dim3(blocks_for(count / 4, ELEM_BLOCK)), dim3(ELEM_BLOCK), d_x, d_y, count / 4);
  } else {
    launch_checked(gelu_scalar_kernel, dim3(blocks_for(count, ELEM_BLOCK)), dim3(ELEM_BLOCK), d_x, d_y, count);
  }
}

void gpu_residual_add(GpuImpl impl, float* d_x, const float* d_y, int count) {
  require(count >= 0, "residual_add: count must be >= 0");
  if (count == 0) {
    return;
  }
  if (impl == GpuImpl::Optimized && count % 4 == 0 && aligned16(d_x) && aligned16(d_y)) {
    launch_checked(residual_vector_kernel, dim3(blocks_for(count / 4, ELEM_BLOCK)), dim3(ELEM_BLOCK), d_x, d_y,
                   count / 4);
  } else {
    launch_checked(residual_scalar_kernel, dim3(blocks_for(count, ELEM_BLOCK)), dim3(ELEM_BLOCK), d_x, d_y, count);
  }
}

void gpu_linear(GpuImpl impl, const float* d_x, const float* d_weight, const float* d_bias, float* d_y, int rows,
                int in_features, int out_features, GpuEpilogue epilogue, float* d_temp) {
  require(rows >= 0 && in_features >= 1 && out_features >= 1, "linear: bad sizes");
  if (rows == 0) {
    return;
  }
  if (impl == GpuImpl::Naive) {
    // The epilogue is the separate elementwise kernel it replaces in the Optimized version.
    float* target = d_y;
    if (epilogue == GpuEpilogue::AddToOutput) {
      require(d_temp != nullptr, "linear: the naive version needs d_temp for AddToOutput");
      target = d_temp;
    }
    if (rows == 1) {
      launch_checked(matvec_naive_kernel, dim3(blocks_for(out_features, ELEM_BLOCK)), dim3(ELEM_BLOCK), d_x, d_weight,
                     d_bias, target, in_features, out_features);
    } else {
      launch_checked(matmul_naive_kernel,
                     dim3(blocks_for(out_features, NAIVE_BLOCK_2D), blocks_for(rows, NAIVE_BLOCK_2D)),
                     dim3(NAIVE_BLOCK_2D, NAIVE_BLOCK_2D), d_x, d_weight, d_bias, target, rows, in_features,
                     out_features);
    }
    if (epilogue == GpuEpilogue::Gelu) {
      gpu_gelu(GpuImpl::Naive, d_y, d_y, rows * out_features);
    } else if (epilogue == GpuEpilogue::AddToOutput) {
      gpu_residual_add(GpuImpl::Naive, d_y, d_temp, rows * out_features);
    }
    return;
  }
  const int code = epilogue == GpuEpilogue::Gelu ? EPILOGUE_GELU
                   : epilogue == GpuEpilogue::AddToOutput ? EPILOGUE_ADD
                                                          : EPILOGUE_NONE;
  if (rows <= g_linear_warp_rows) {
    launch_checked(linear_warp_kernel, dim3(blocks_for(out_features, LINEAR_WARPS)), dim3(LINEAR_WARPS * WARP), d_x,
                   d_weight, d_bias, d_y, rows, in_features, out_features, code);
  } else {
    launch_checked(linear_tiled_kernel, dim3(blocks_for(out_features, TILE), blocks_for(rows, TILE)), dim3(TILE, TILE),
                   d_x, d_weight, d_bias, d_y, rows, in_features, out_features, code);
  }
}

void gpu_unembed(GpuImpl impl, const float* d_x, const float* d_tok_emb, float* d_logits, int rows, int vocab_size,
                 int d_model) {
  gpu_linear(impl, d_x, d_tok_emb, nullptr, d_logits, rows, d_model, vocab_size);
}

void gpu_causal_conv1d(GpuImpl impl, const float* d_x, const float* d_weight, const float* d_bias,
                       const float* d_history, float* d_y, float* d_residual, int num_tokens, int d_model,
                       int conv_width) {
  require(num_tokens >= 0 && d_model >= 1 && conv_width >= 1, "conv: bad sizes");
  if (num_tokens == 0) {
    return;
  }
  if (impl == GpuImpl::Naive) {
    require(d_y != nullptr, "conv: the naive version needs d_y");
    launch_checked(conv_naive_kernel, dim3(blocks_for(static_cast<long long>(num_tokens) * d_model, ELEM_BLOCK)),
                   dim3(ELEM_BLOCK), d_x, d_weight, d_bias, d_history, d_y, num_tokens, d_model, conv_width);
    if (d_residual != nullptr) {
      gpu_residual_add(GpuImpl::Naive, d_residual, d_y, num_tokens * d_model);
    }
    return;
  }
  require(conv_width <= MAX_CONV_WIDTH, "conv: the optimized version supports a filter of at most " +
                                            std::to_string(MAX_CONV_WIDTH) + " taps");
  require(d_y != nullptr || d_residual != nullptr, "conv: d_y or d_residual is needed");
  const dim3 grid(blocks_for(d_model, CONV_BLOCK), blocks_for(num_tokens, CONV_TILE));
  const dim3 block(CONV_BLOCK);
#define TINYLLM_CONV_CASE(W)                                                                                      \
  case W:                                                                                                         \
    launch_checked(conv_window_kernel<W>, grid, block, d_x, d_weight, d_bias, d_history, d_y, d_residual,         \
                   num_tokens, d_model);                                                                          \
    break;
  switch (conv_width) {
    TINYLLM_CONV_CASE(1)
    TINYLLM_CONV_CASE(2)
    TINYLLM_CONV_CASE(3)
    TINYLLM_CONV_CASE(4)
    TINYLLM_CONV_CASE(5)
    TINYLLM_CONV_CASE(6)
    TINYLLM_CONV_CASE(7)
    TINYLLM_CONV_CASE(8)
    default:
      break;
  }
#undef TINYLLM_CONV_CASE
}

void gpu_conv_history_update(const float* d_x, float* d_history, int num_tokens, int d_model, int conv_width) {
  require(num_tokens >= 0 && d_model >= 1 && conv_width >= 1 && conv_width <= MAX_CONV_WIDTH,
          "conv history: bad sizes (conv_width must be 1 to " + std::to_string(MAX_CONV_WIDTH) + ")");
  if (conv_width == 1 || num_tokens == 0) {
    return;
  }
  launch_checked(conv_history_kernel, dim3(blocks_for(d_model, ELEM_BLOCK)), dim3(ELEM_BLOCK), d_x, d_history,
                 num_tokens, d_model, conv_width);
}

void gpu_conv_decode_batch(GpuImpl impl, const float* d_x, const float* d_weight, const float* d_bias,
                           float* d_history, size_t history_slot_stride, const int* d_slots, float* d_y,
                           float* d_residual, int rows, int d_model, int conv_width) {
  require(rows >= 0 && d_model >= 1 && conv_width >= 1 && conv_width <= MAX_CONV_WIDTH, "conv decode: bad sizes");
  if (rows == 0) {
    return;
  }
  const bool fused = impl == GpuImpl::Optimized && d_residual != nullptr;
  if (!fused) {
    require(d_y != nullptr, "conv decode: d_y is needed (the naive version adds the residual in a second kernel)");
  }
  launch_checked(conv_decode_kernel, dim3(blocks_for(static_cast<long long>(rows) * d_model, ELEM_BLOCK)),
                 dim3(ELEM_BLOCK), d_x, d_weight, d_bias, d_history, history_slot_stride, d_slots, d_y,
                 fused ? d_residual : static_cast<float*>(nullptr), rows, d_model, conv_width);
  if (!fused && d_residual != nullptr) {
    gpu_residual_add(GpuImpl::Naive, d_residual, d_y, rows * d_model);
  }
}

void gpu_split_qkv(const float* d_qkv, float* d_q, float* d_k_cache, float* d_v_cache, const int* d_slots,
                   const int* d_positions, int slot0, int position0, int rows, int capacity, int num_heads,
                   int head_dim) {
  require(rows >= 0 && capacity >= 1 && num_heads >= 1 && head_dim >= 1, "split_qkv: bad sizes");
  if (rows == 0) {
    return;
  }
  const long long total = static_cast<long long>(rows) * 3 * num_heads * head_dim;
  launch_checked(split_qkv_kernel, dim3(blocks_for(total, ELEM_BLOCK)), dim3(ELEM_BLOCK), d_qkv, d_q, d_k_cache,
                 d_v_cache, d_slots, d_positions, slot0, position0, rows, capacity, num_heads, head_dim);
}

void gpu_attention(GpuImpl impl, const GpuAttentionArgs& a) {
  require(a.rows >= 0 && a.num_heads >= 1 && a.head_dim >= 1 && a.capacity >= 1 && a.window >= 0,
          "attention: bad sizes");
  if (a.rows == 0) {
    return;
  }
  if (impl == GpuImpl::Optimized) {
    require(a.head_dim <= ATT_BLOCK, "attention: head_dim " + std::to_string(a.head_dim) + " exceeds the block size " +
                                         std::to_string(ATT_BLOCK));
    launch_checked(attention_fused_kernel, dim3(static_cast<unsigned>(a.rows * a.num_heads)), dim3(ATT_BLOCK), a.q,
                   a.k_cache, a.v_cache, a.out, a.slots, a.positions, a.slot0, a.position0, a.num_heads, a.head_dim,
                   a.capacity, a.window);
    return;
  }
  // Naive: S lives in global memory, so the rows are processed in chunks that fit the scratch.
  const size_t floats_per_row = static_cast<size_t>(a.num_heads) * a.capacity;
  require(a.scores != nullptr && a.scores_capacity >= floats_per_row,
          "attention: the naive version needs a scratch of at least num_heads * capacity floats");
  const int rows_per_chunk = static_cast<int>(std::min<size_t>(a.scores_capacity / floats_per_row, a.rows));
  const int d_model = a.num_heads * a.head_dim;
  for (int start = 0; start < a.rows; start += rows_per_chunk) {
    const int n = std::min(rows_per_chunk, a.rows - start);
    const float* q = a.q + static_cast<size_t>(start) * d_model;
    float* out = a.out + static_cast<size_t>(start) * d_model;
    const int* slots = a.slots != nullptr ? a.slots + start : nullptr;
    const int* positions = a.positions != nullptr ? a.positions + start : nullptr;
    const int position0 = a.position0 + start;
    launch_checked(attention_scores_kernel, dim3(blocks_for(static_cast<long long>(n) * floats_per_row, ELEM_BLOCK)),
                   dim3(ELEM_BLOCK), q, a.k_cache, a.scores, slots, positions, a.slot0, position0, n, a.num_heads,
                   a.head_dim, a.capacity, a.window);
    launch_checked(attention_softmax_kernel, dim3(blocks_for(static_cast<long long>(n) * a.num_heads, ELEM_BLOCK)),
                   dim3(ELEM_BLOCK), a.scores, slots, positions, a.slot0, position0, n, a.num_heads, a.capacity,
                   a.window);
    launch_checked(attention_pv_kernel, dim3(blocks_for(static_cast<long long>(n) * d_model, ELEM_BLOCK)),
                   dim3(ELEM_BLOCK), a.scores, a.v_cache, out, slots, positions, a.slot0, position0, n, a.num_heads,
                   a.head_dim, a.capacity, a.window);
  }
}

// ======================================================================================================
// Timing of one kernel family
// ======================================================================================================

namespace {

// Device allocations of a timed case, freed together.
class DeviceScope {
 public:
  ~DeviceScope() {
    for (void* pointer : pointers_) {
      cudaFree(pointer);
    }
  }
  float* floats(size_t count) {
    float* pointer = gpu_alloc_floats(count);
    pointers_.push_back(pointer);
    gpu_check(cudaMemset(pointer, 0, (count == 0 ? 1 : count) * sizeof(float)), "cudaMemset");
    return pointer;
  }
  int* ints(size_t count) {
    int* pointer = nullptr;
    gpu_check(cudaMalloc(&pointer, (count == 0 ? 1 : count) * sizeof(int)), "cudaMalloc");
    pointers_.push_back(pointer);
    return pointer;
  }

 private:
  std::vector<void*> pointers_;
};

struct Transfer {
  void* device;
  std::vector<unsigned char> host;
};

float random_unit(uint64_t& state) {
  state += 0x9e3779b97f4a7c15ull;
  uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z ^= z >> 31;
  return static_cast<float>(z >> 40) / static_cast<float>(1u << 24) * 2.0f - 1.0f;
}

// Everything gpu_time_op needs for one operation: the buffers to copy in, the buffers to copy out, and the launches.
struct OpCase {
  DeviceScope memory;
  std::vector<Transfer> inputs;
  std::vector<Transfer> outputs;
  std::function<void()> run;
  uint64_t seed = 12345;

  float* randomInput(size_t count) {
    float* device = memory.floats(count);
    Transfer transfer;
    transfer.device = device;
    transfer.host.resize(count * sizeof(float));
    float* host = reinterpret_cast<float*>(transfer.host.data());
    for (size_t i = 0; i < count; ++i) {
      host[i] = random_unit(seed);
    }
    gpu_upload(device, host, count * sizeof(float));
    inputs.push_back(std::move(transfer));
    return device;
  }
  int* intInput(const std::vector<int>& values) {
    int* device = memory.ints(values.size());
    Transfer transfer;
    transfer.device = device;
    transfer.host.resize(values.size() * sizeof(int));
    std::copy(values.begin(), values.end(), reinterpret_cast<int*>(transfer.host.data()));
    gpu_upload(device, values.data(), values.size() * sizeof(int));
    inputs.push_back(std::move(transfer));
    return device;
  }
  float* output(size_t count) {
    float* device = memory.floats(count);
    Transfer transfer;
    transfer.device = device;
    transfer.host.resize(count * sizeof(float));
    outputs.push_back(std::move(transfer));
    return device;
  }
  // A buffer that is read and written (in-place): copied in and out.
  float* inOut(size_t count) {
    float* device = randomInput(count);
    Transfer transfer;
    transfer.device = device;
    transfer.host.resize(count * sizeof(float));
    outputs.push_back(std::move(transfer));
    return device;
  }
  float* scratch(size_t count) { return memory.floats(count); }
};

double kernelMilliseconds(const std::function<void()>& run) {
#ifdef __CUDACC__
  cudaEvent_t start;
  cudaEvent_t stop;
  gpu_check(cudaEventCreate(&start), "cudaEventCreate");
  gpu_check(cudaEventCreate(&stop), "cudaEventCreate");
  gpu_check(cudaEventRecord(start), "cudaEventRecord");
  run();
  gpu_check(cudaEventRecord(stop), "cudaEventRecord");
  gpu_check(cudaEventSynchronize(stop), "cudaEventSynchronize");
  float milliseconds = 0.0f;
  gpu_check(cudaEventElapsedTime(&milliseconds, start, stop), "cudaEventElapsedTime");
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return milliseconds;
#else
  Timer timer;
  run();
  return timer.ms();
#endif
}

double endToEndMilliseconds(OpCase& c) {
  const auto begin = std::chrono::steady_clock::now();
  for (const Transfer& t : c.inputs) {
    gpu_upload(t.device, t.host.data(), t.host.size());
  }
  c.run();
  for (Transfer& t : c.outputs) {
    gpu_download(t.host.data(), t.device, t.host.size());  // the first copy waits for the kernels
  }
  gpu_synchronize();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
}

struct Spread {
  double median;
  double min;
  double max;
};

Spread spreadOf(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const size_t middle = values.size() / 2;
  const double median = values.size() % 2 == 1 ? values[middle] : 0.5 * (values[middle - 1] + values[middle]);
  return {median, values.front(), values.back()};
}

void buildCase(OpCase& c, const std::string& op, GpuImpl impl, const GpuOpShape& s) {
  const size_t rows = static_cast<size_t>(s.rows);
  const size_t in = static_cast<size_t>(s.in);
  const size_t out = static_cast<size_t>(s.out);
  if (op == "embedding") {
    const int vocab = s.out;
    std::vector<int> tokens(rows);
    for (size_t i = 0; i < rows; ++i) {
      tokens[i] = static_cast<int>((i * 7 + 3) % static_cast<size_t>(vocab));
    }
    const float* tok = c.randomInput(static_cast<size_t>(vocab) * in);
    const float* pos = c.randomInput(rows * in);
    const int* d_tokens = c.intInput(tokens);
    float* x = c.output(rows * in);
    c.run = [=] { gpu_embedding_lookup(impl, tok, pos, d_tokens, nullptr, 0, s.rows, s.in, x); };
  } else if (op == "layer_norm") {
    const float* x = c.randomInput(rows * in);
    const float* gamma = c.randomInput(in);
    const float* beta = c.randomInput(in);
    float* y = c.output(rows * in);
    c.run = [=] { gpu_layer_norm(impl, x, gamma, beta, y, s.rows, s.in, 1e-5f); };
  } else if (op == "linear") {
    const float* x = c.randomInput(rows * in);
    const float* w = c.randomInput(out * in);
    const float* b = c.randomInput(out);
    float* y = c.output(rows * out);
    c.run = [=] { gpu_linear(impl, x, w, b, y, s.rows, s.in, s.out); };
  } else if (op == "unembed") {
    const float* x = c.randomInput(rows * in);
    const float* tok = c.randomInput(out * in);
    float* logits = c.output(rows * out);
    c.run = [=] { gpu_unembed(impl, x, tok, logits, s.rows, s.out, s.in); };
  } else if (op == "conv") {
    const size_t width = static_cast<size_t>(s.conv_width);
    const float* x = c.randomInput(rows * in);
    const float* w = c.randomInput(in * width);
    const float* b = c.randomInput(in);
    const float* history = c.randomInput((width - 1) * in + 1);
    float* y = c.output(rows * in);
    c.run = [=] { gpu_causal_conv1d(impl, x, w, b, history, y, nullptr, s.rows, s.in, s.conv_width); };
  } else if (op == "conv_decode") {
    const size_t width = static_cast<size_t>(s.conv_width);
    std::vector<int> slots(rows);
    for (size_t i = 0; i < rows; ++i) {
      slots[i] = static_cast<int>(i);
    }
    const float* x = c.randomInput(rows * in);
    const float* w = c.randomInput(in * width);
    const float* b = c.randomInput(in);
    float* history = c.inOut(rows * (width - 1) * in + 1);
    const int* d_slots = c.intInput(slots);
    float* y = c.output(rows * in);
    const size_t stride = (width - 1) * in;
    c.run = [=] { gpu_conv_decode_batch(impl, x, w, b, history, stride, d_slots, y, nullptr, s.rows, s.in, s.conv_width); };
  } else if (op == "gelu") {
    const float* x = c.randomInput(rows * in);
    float* y = c.output(rows * in);
    c.run = [=] { gpu_gelu(impl, x, y, s.rows * s.in); };
  } else if (op == "residual_add") {
    float* x = c.inOut(rows * in);
    const float* y = c.randomInput(rows * in);
    c.run = [=] { gpu_residual_add(impl, x, y, s.rows * s.in); };
  } else if (op == "attention" || op == "attention_prefill") {
    const bool prefill = op == "attention_prefill";
    const int queries = prefill ? s.rows : s.batch;
    const int slots_count = prefill ? 1 : s.batch;
    const int d_model = s.num_heads * s.head_dim;
    const size_t cache_floats = static_cast<size_t>(slots_count) * s.num_heads * s.context * s.head_dim;
    std::vector<int> slots(static_cast<size_t>(queries)), positions(static_cast<size_t>(queries));
    for (int r = 0; r < queries; ++r) {
      slots[static_cast<size_t>(r)] = prefill ? 0 : r;
      positions[static_cast<size_t>(r)] = prefill ? r : s.context - 1;
    }
    GpuAttentionArgs args;
    args.q = c.randomInput(static_cast<size_t>(queries) * d_model);
    args.k_cache = c.randomInput(cache_floats);
    args.v_cache = c.randomInput(cache_floats);
    args.out = c.output(static_cast<size_t>(queries) * d_model);
    // Naive scratch: the whole set of rows at once when it fits in 256 MB, else in chunks.
    const size_t wanted = static_cast<size_t>(queries) * s.num_heads * s.context;
    args.scores_capacity = std::min<size_t>(wanted, size_t{64} << 20);
    args.scores = impl == GpuImpl::Naive ? c.scratch(args.scores_capacity) : nullptr;
    if (prefill) {
      args.slot0 = 0;
      args.position0 = 0;
    } else {
      args.slots = c.intInput(slots);
      args.positions = c.intInput(positions);
    }
    args.rows = queries;
    args.num_heads = s.num_heads;
    args.head_dim = s.head_dim;
    args.capacity = s.context;
    args.window = s.window;
    c.run = [=] { gpu_attention(impl, args); };
  } else {
    throw std::invalid_argument("unknown operation '" + op + "'");
  }
}

}  // namespace

std::vector<std::string> gpu_op_names() {
  return {"embedding", "layer_norm", "linear", "unembed", "conv", "conv_decode", "gelu", "residual_add", "attention",
          "attention_prefill"};
}

GpuOpTime gpu_time_op(const std::string& op, GpuImpl impl, const GpuOpShape& shape, int runs, int warmup) {
  require(runs >= 1 && warmup >= 0, "gpu_time_op needs runs >= 1 and warmup >= 0");
  require(shape.rows >= 1 && shape.in >= 1 && shape.out >= 1 && shape.num_heads >= 1 && shape.head_dim >= 1 &&
              shape.context >= 1 && shape.conv_width >= 1 && shape.batch >= 1,
          "gpu_time_op: every size must be >= 1");
  OpCase c;
  buildCase(c, op, impl, shape);
  GpuOpTime result;
  result.runs = runs;
  for (const Transfer& t : c.inputs) {
    result.bytes_in += t.host.size();
  }
  for (const Transfer& t : c.outputs) {
    result.bytes_out += t.host.size();
  }
  for (int i = 0; i < warmup; ++i) {
    kernelMilliseconds(c.run);
    endToEndMilliseconds(c);
  }
  std::vector<double> kernel, e2e;
  for (int i = 0; i < runs; ++i) {
    kernel.push_back(kernelMilliseconds(c.run));
    gpu_synchronize();
  }
  for (int i = 0; i < runs; ++i) {
    e2e.push_back(endToEndMilliseconds(c));
  }
  const Spread k = spreadOf(kernel);
  const Spread e = spreadOf(e2e);
  result.kernel_median = k.median;
  result.kernel_min = k.min;
  result.kernel_max = k.max;
  result.e2e_median = e.median;
  result.e2e_min = e.min;
  result.e2e_max = e.max;
  return result;
}

double gpu_time_copy(size_t bytes, bool to_device, int runs, int warmup) {
  require(bytes >= 1 && runs >= 1 && warmup >= 0, "gpu_time_copy: bad arguments");
  std::vector<unsigned char> host(bytes, 1);
  void* device = nullptr;
  gpu_check(cudaMalloc(&device, bytes), "cudaMalloc");
  gpu_check(cudaMemset(device, 0, bytes), "cudaMemset");  // a copy out of uninitialized memory is an initcheck error
  std::vector<double> times;
  for (int i = 0; i < warmup + runs; ++i) {
    const auto begin = std::chrono::steady_clock::now();
    if (to_device) {
      gpu_upload(device, host.data(), bytes);
    } else {
      gpu_download(host.data(), device, bytes);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    if (i >= warmup) {
      times.push_back(ms);
    }
  }
  cudaFree(device);
  return spreadOf(times).median;
}

}  // namespace tinyllm
