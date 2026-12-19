#pragma once

// GPU kernels of the transformer, one family per operation of the CPU engine (cpu_ops.h), each in a Naive and an
// Optimized version (GpuImpl, the same enum the sampling kernels use) and each with a CPU counterpart that the unit
// tests compare it with. Like the rest of the engine this header compiles without CUDA: gpu_ops.cu goes through
// common/cuda_compat.h, which emulates the launches with threads.
//
// Every function takes DEVICE pointers (cudaMalloc), launches its kernel(s) on the default stream and returns
// without waiting: the next cudaMemcpy (or cudaDeviceSynchronize) waits. It throws std::runtime_error if the launch
// is rejected and std::invalid_argument for sizes it cannot handle. Matrices are row-major, a row is one token; a
// linear weight is [out_features, in_features] like PyTorch (y = x * weight^T + bias).
//
//   family                      CPU counterpart (cpu_ops.h)       mirrors (course, ec2/)
//   gpu_embedding_lookup        embedding_lookup_sequential       indexed copy: 03_vector_add_any_n.cu (one thread per
//                                                                 element); Optimized: float4 loads of
//                                                                 04_performance/04_float4_vector_add.cu
//   gpu_layer_norm              layer_norm_sequential             Naive: one thread per row, the sequential sum of
//                                                                 08_reduction/01_sequential_reduction.cu on the device;
//                                                                 Optimized: one block per row with the warp-shuffle
//                                                                 block reductions of 08_reduction/06,07_*
//   gpu_linear (rows == 1)      linear_vector_sequential          Naive: 01_first_kernels/12_matvec.cu (one thread per
//                                                                 output); Optimized: one warp per output row, the
//                                                                 warp reduction of 08_reduction/05_warp_reduce.cu
//   gpu_linear (rows > 1)       linear_sequential                 Naive: 01_first_kernels/07_matmul.cu; Optimized:
//                                                                 03_memory_tiling/04_tiled_matmul_boundary.cu with the
//                                                                 corner turning of 04_performance/03_corner_turning.cu
//                                                                 and the padding of 05_bank_conflicts_padding.cu
//   gpu_unembed                 unembed_sequential                the linear kernels with the embedding table, no bias
//   gpu_causal_conv1d           causal_conv1d_sequential          05_conv/01_conv1d.cu (one thread per output); Optimized:
//                                                                 each thread keeps a sliding window of the inputs in
//                                                                 registers over a tile of tokens (04_performance/
//                                                                 06_thread_coarsening.cu; the halo is conv_width - 1
//                                                                 tokens per tile)
//   gpu_conv_history_update     conv_history_update_sequential    NEW (the course convolves a whole signal at once)
//   gpu_conv_decode_batch       causal_conv1d_sequential +        NEW (one token per request, each with its own history)
//                               conv_history_update_sequential
//   gpu_gelu, gpu_residual_add  gelu_sequential,                  no equivalent in the course (elementwise maps);
//                               residual_add_sequential           Optimized: float4 loads (04_float4_vector_add.cu)
//   gpu_split_qkv               split_qkv_sequential              NEW (copies the new K and V into the KV cache)
//   gpu_attention               attention_sequential              Naive: the three kernels of 13_attention/
//                                                                 03_attention_three_kernels.cu (scores in global
//                                                                 memory, softmax, P times V); Optimized: one fused
//                                                                 kernel per (query, head) with the online softmax of
//                                                                 04_online_softmax.cu, as 05_flash_attention.cu does,
//                                                                 and the KV cache reads of 06_kv_cache.cu
//
// Fusion lives inside the Optimized version only: gpu_linear and gpu_causal_conv1d take an epilogue (GELU, or "add
// the result to the residual stream") that Optimized applies in the same kernel and Naive runs as the separate
// elementwise kernel it replaces. The CPU counterpart of a fused call is the composition of the CPU functions.
//
// Exactness: the sums are done in another order than the CPU's (warp and block reductions, tiles, online softmax)
// and expf / erff / sqrtf are CUDA's, so results differ by rounding. The tests compare with the tolerance of D52.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "sampling/gpu_sampling.h"  // GpuImpl

namespace tinyllm {

// What happens to the result of a linear layer: stored as is, GELU applied, or added to the output array (the
// residual stream: y += x * W^T + b).
enum class GpuEpilogue { None, Gelu, AddToOutput };

// Throws std::runtime_error naming `what` if `error` (a cudaError_t) is not cudaSuccess.
void gpu_check(int error, const char* what);

// Device memory helpers for code that is compiled as plain C++ (the benchmark) and so cannot call the CUDA runtime.
float* gpu_alloc_floats(size_t count);
void gpu_free(void* device_pointer);
void gpu_upload(void* device_destination, const void* host_source, size_t bytes);
void gpu_download(void* host_destination, const void* device_source, size_t bytes);
void gpu_synchronize();

// Limits of the Optimized kernels, as functions so that a file compiled without nvcc sees the values of the .cu.
int gpu_attention_max_head_dim();  // head_dim must not exceed the attention block size
int gpu_max_conv_width();          // conv_width of the register-window convolution and of the history update
int gpu_linear_warp_max_rows();    // Optimized linear: up to this many rows use the warp-per-output kernel
// Experiments (E16): from now on gpu_linear (Optimized) uses the warp-per-output kernel for up to `rows` rows and the
// tiled kernel above that; rows is clamped to 0..gpu_linear_warp_max_rows() (0: always tiled). Not thread safe; the
// default is gpu_linear_warp_max_rows().
void gpu_set_linear_warp_rows(int rows);

// x[r] = tok_emb[tokens[r]] + pos_emb[position of row r]. The position of row r is positions[r] when `d_positions`
// is not null and first_position + r otherwise (a prefill uses the second form, a decode batch the first). tokens
// are int on the device.
void gpu_embedding_lookup(GpuImpl impl, const float* d_tok_emb, const float* d_pos_emb, const int* d_tokens,
                          const int* d_positions, int first_position, int rows, int d_model, float* d_x);

// y[r] = (x[r] - mean) / sqrt(variance + eps) * gamma + beta per row (layer_norm_sequential). x and y may coincide.
void gpu_layer_norm(GpuImpl impl, const float* d_x, const float* d_gamma, const float* d_beta, float* d_y, int rows,
                    int d_model, float eps);

// y = x * weight^T + bias, d_bias may be null. With GpuEpilogue::AddToOutput y is the residual stream (y += result)
// and Naive needs d_temp [rows, out_features] to hold the result before adding it; d_temp is ignored otherwise.
// x and y must not overlap.
void gpu_linear(GpuImpl impl, const float* d_x, const float* d_weight, const float* d_bias, float* d_y, int rows,
                int in_features, int out_features, GpuEpilogue epilogue = GpuEpilogue::None, float* d_temp = nullptr);

// logits[r][v] = tok_emb[v] . x[r] (weights tied): gpu_linear without bias.
void gpu_unembed(GpuImpl impl, const float* d_x, const float* d_tok_emb, float* d_logits, int rows, int vocab_size,
                 int d_model);

// Depthwise causal convolution of the num_tokens rows of one sequence (causal_conv1d_sequential). d_history
// [conv_width - 1, d_model] holds the inputs that came before (null: zeros). The result goes to d_y when d_residual
// is null; otherwise it is added to d_residual (d_residual += conv) and d_y is only the scratch of Naive (it must be
// non-null for Naive and may be null for Optimized). The history is read, never written: use
// gpu_conv_history_update afterwards. conv_width <= gpu_max_conv_width() for Optimized.
void gpu_causal_conv1d(GpuImpl impl, const float* d_x, const float* d_weight, const float* d_bias,
                       const float* d_history, float* d_y, float* d_residual, int num_tokens, int d_model,
                       int conv_width);

// history = the last conv_width - 1 rows of [history; x], in place (conv_history_update_sequential).
void gpu_conv_history_update(const float* d_x, float* d_history, int num_tokens, int d_model, int conv_width);

// One token per request: row r of d_x is the next input of the sequence in slot slots[r]. history is
// [slot][conv_width - 1][d_model] (the base of the current layer; slots are distinct); the convolution reads the
// slot's history and shifts it, in the same kernel. Result: d_y (d_residual null) or d_residual += conv.
void gpu_conv_decode_batch(GpuImpl impl, const float* d_x, const float* d_weight, const float* d_bias,
                           float* d_history, size_t history_slot_stride, const int* d_slots, float* d_y,
                           float* d_residual, int rows, int d_model, int conv_width);

// y = gelu(x) (exact, with erf) and x += y; x and y may coincide for the GELU.
void gpu_gelu(GpuImpl impl, const float* d_x, float* d_y, int count);
void gpu_residual_add(GpuImpl impl, float* d_x, const float* d_y, int count);

// Splits qkv [rows, 3 * d_model] into q [rows, d_model] and the new K and V rows, written to the caches at
// (slot, position) of every row. The cache is [slot][head][capacity][head_dim]: the layer base pointers. The slot
// and position of row r are d_slots[r] and d_positions[r] when those are not null, slot0 and position0 + r otherwise.
void gpu_split_qkv(const float* d_qkv, float* d_q, float* d_k_cache, float* d_v_cache, const int* d_slots,
                   const int* d_positions, int slot0, int position0, int rows, int capacity, int num_heads,
                   int head_dim);

// Attention of `rows` query rows over the KV cache (attention_sequential for each (row, head) unit). The query of row
// r sits at position positions[r] (or position0 + r) of slot slots[r] (or slot0) and sees the cached positions
// c <= position with position - c < window when window > 0. q and out are [rows, d_model]; the caches are
// [slot][head][capacity][head_dim]. d_scores is the scratch of Naive: scores_capacity floats, at least
// num_heads * capacity (Naive processes the rows in chunks that fit); Optimized ignores it (it may be null).
struct GpuAttentionArgs {
  const float* q = nullptr;
  const float* k_cache = nullptr;
  const float* v_cache = nullptr;
  float* out = nullptr;
  float* scores = nullptr;
  size_t scores_capacity = 0;
  const int* slots = nullptr;      // per row, or null: slot0
  const int* positions = nullptr;  // per row, or null: position0 + row
  int slot0 = 0;
  int position0 = 0;
  int rows = 0;
  int num_heads = 0;
  int head_dim = 0;
  int capacity = 0;
  int window = 0;
};
void gpu_attention(GpuImpl impl, const GpuAttentionArgs& args);

// ---- Timing of one kernel family (used by bench_gpu_engine) ----

// The shape of a timed call. Fields not used by an operation are ignored.
struct GpuOpShape {
  int rows = 1;        // tokens (linear, layer_norm, conv, gelu, residual, embedding, unembed) or queries (attention)
  int in = 256;        // in_features (linear), d_model (the others)
  int out = 256;       // out_features (linear), vocabulary (unembed)
  int num_heads = 4;   // attention
  int head_dim = 64;   // attention
  int context = 256;   // attention: positions in the cache (a decode query sits at context - 1)
  int window = 0;      // attention
  int conv_width = 4;  // conv
  int batch = 1;       // attention and conv_decode: requests, each with its own cache slot
};

// Names accepted by gpu_time_op: "embedding", "layer_norm", "linear", "unembed", "conv", "conv_decode", "gelu",
// "residual_add", "attention".
std::vector<std::string> gpu_op_names();

struct GpuOpTime {
  double kernel_median = 0.0;  // ms, CUDA events around the launches only
  double kernel_min = 0.0;
  double kernel_max = 0.0;
  double e2e_median = 0.0;     // ms, steady_clock: copy every input to the device, run, copy the result back
  double e2e_min = 0.0;
  double e2e_max = 0.0;
  size_t bytes_in = 0;         // copied to the device in the end-to-end time
  size_t bytes_out = 0;        // copied back
  int runs = 0;
};

// Median, min and max of `runs` runs after `warmup` ones on random data of the given shape. Throws
// std::invalid_argument for an unknown operation or an unusable shape.
GpuOpTime gpu_time_op(const std::string& op, GpuImpl impl, const GpuOpShape& shape, int runs, int warmup);

// Median time in ms of a cudaMemcpy of `bytes` from pageable host memory (to_device) or back, over `runs` runs
// after `warmup` ones; the PCIe cost the report asks for.
double gpu_time_copy(size_t bytes, bool to_device, int runs, int warmup);

}  // namespace tinyllm
