#pragma once

// Next-token sampling on the GPU, for a batch of logit rows [rows, vocab]. It does the same steps as the CPU
// Sampler (sampler.h) in the same order: temperature, softmax, ordering, top-k, renormalize, top-p, draw.
// Like the rest of the engine this header compiles without CUDA: the .cu file goes through
// common/cuda_compat.h, which emulates the kernel launches with threads.
//
// Mapping: one block of GPU_SAMPLING_BLOCK_THREADS threads per row. A row of 1024 logits is 4 KB, so the
// probabilities and the token ids (8 KB) stay in shared memory for all the steps (the fused kernel reads
// the logits once and writes one token), and the block reductions, the scan and the sort need no other
// block. A batch of 64 rows is 64 independent blocks; a batch of 1 uses a single SM (nothing to gain there:
// see the crossover in bench_sampling).
//
// Every kernel is a template on GpuImpl: Naive is the version written the way the course teaches it first
// (shared-memory tree reductions, Kogge-Stone scan, enumeration sort), Optimized the one that replaces the
// slow part (warp-shuffle reductions, warp-shuffle scan, bitonic sort, selection for a small top-k). Both are
// kept: the report compares them.
//
//   kernel (file gpu_sampling.cu)          CPU counterpart (sampler.h)       mirrors (course)
//   argmax_kernel<Naive>                   argmax_sequential (cpu_ops.h)     ec2/08_reduction/04_shared_memory_kernel.cu
//   argmax_kernel<Optimized>               same                              ec2/08_reduction/06_warp_level_kernel.cu,
//                                                                            11_coarsened_max_kernel.cu (per-thread
//                                                                            max over strided elements, then warp)
//   softmax_kernel<Naive|Optimized>        apply_temperature_sequential +    ec2/13_attention/02_softmax_kernel.cu
//                                          softmax_sequential                (block_reduce_max / block_reduce_sum)
//   sort_kernel<Naive>                     sort_by_probability_sequential    NEW (enumeration sort): the course
//                                                                            has no sort that fits one block
//   sort_kernel<Optimized>                 same                              NEW (bitonic network, named in
//                                                                            ec2/12_sorting/README.md section 10, no code)
//   top_k_select_kernel<Naive|Optimized>   sort + top_k_filter_sequential    k rounds of the argmax reduction above
//   scan_kernel<Naive>                     inclusive_scan_sequential         ec2/09_scan/05_coarsened_scan.cu with
//                                                                            the Kogge-Stone of 02_kogge_stone.cu
//   scan_kernel<Optimized>                 same                              same coarsened scan, Kogge-Stone
//                                                                            inside each warp with __shfl_up_sync
//   top_p_count_kernel                     top_p_filter_sequential           elementwise predicate + max (filter step
//                                                                            of ec2/10_filter, without compaction)
//   draw_kernel<Naive|Optimized>           draw_from_cumulative_sequential   ec2/10_filter flag-per-element:
//                                                                            the one position that crosses the point
//   sample_kernel<Naive|Optimized>         Sampler::sample                   all of the above fused in one kernel
//
// The order key is the temperature-scaled logit, not the probability (D42), on both devices.
//
// Exactness against the CPU (D43): the host draws one u in [0, 1) per row with the request's generator
// (Sampler::nextUniform) and passes it in the launch, so the GPU needs no generator and both devices
// consume the same sequence. With the same logits, parameters and u the GPU picks the CPU's token except
// when a float summation done in another order moves a cumulative value across u * total (or across top_p)
// by a rounding error; the tests state how often that is allowed to happen.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "sampling/sampler.h"

namespace tinyllm {

#ifdef __CUDACC__
constexpr int GPU_SAMPLING_BLOCK_THREADS = 256;
#else
// The emulation of cuda_compat.h runs every thread as an OS thread and every barrier spins: 256 threads make a
// test run take minutes. Two warps keep every multi-warp path (warp partials, scan offsets) exercised.
constexpr int GPU_SAMPLING_BLOCK_THREADS = 64;
#endif
// A row's probabilities and ids live in shared memory (8 bytes per entry, 32 KB of the 48 KB of static
// shared memory per block at 4096), so the sampler takes up to this many logits per row.
constexpr int GPU_SAMPLING_MAX_VOCAB = 4096;
// Up to this top-k the sampler selects the k best with k block-argmax rounds instead of sorting the row.
constexpr int GPU_TOPK_SELECT_MAX = 32;

enum class GpuImpl { Naive, Optimized };

struct GpuSamplerBuffers;  // device memory, defined in gpu_sampling.cu

class GpuSampler {
 public:
  explicit GpuSampler(GpuImpl impl = GpuImpl::Optimized);
  ~GpuSampler();
  GpuSampler(const GpuSampler&) = delete;
  GpuSampler& operator=(const GpuSampler&) = delete;

  GpuImpl impl() const { return impl_; }

  // Token of every row. logits is [rows, vocab] on the host; params has one entry per row (the seed is not
  // used here); uniforms has one number in [0, 1) per row (ignored for a greedy row); tokens receives rows
  // ids. Copies the inputs to the device, runs the kernel and copies the tokens back (end-to-end).
  // Throws std::invalid_argument for vocab < 1, rows < 0, invalid parameters, or vocab > GPU_SAMPLING_MAX_VOCAB
  // unless every row is greedy (an argmax needs no shared memory, so it takes any vocabulary).
  void sampleRows(const float* logits, int rows, int vocab, const SamplingParams* params, const float* uniforms,
                  int* tokens);

  // One row per request, with that request's Sampler: parameters from the sampler, u from its generator
  // (none for a greedy request), like sample_requests on the CPU, so a request gets the same token and the
  // same generator state on either device whoever shares the batch.
  void sampleRequests(Sampler* const* samplers, const float* logits, int num_requests, int vocab, int* tokens);

  // The same, with the logits already on the device (d_logits is [num_requests, vocab], for example
  // GpuEngine::deviceLogits() after a decode step): they are not copied to the host and back, only the row
  // parameters go up and the tokens come down. Same tokens and same generator state as sampleRequests on the same
  // values. The caller must have finished writing d_logits (the engine's decode step waits for its kernels).
  void sampleRequestsDevice(Sampler* const* samplers, const float* d_logits, int num_requests, int vocab, int* tokens);

  // The same in three steps, to time them apart (bench_sampling): upload copies inputs to the device, run
  // launches the kernel and waits for it (returns its time in milliseconds), download copies the tokens back.
  void upload(const float* logits, int rows, int vocab, const SamplingParams* params, const float* uniforms);
  // Like upload, but the logits are read where they are (device memory owned by the caller) instead of copied.
  void uploadDevice(const float* d_logits, int rows, int vocab, const SamplingParams* params, const float* uniforms);
  double run();
  void download(int* tokens);

 private:
  void ensureCapacity(int rows, int vocab, bool needLogitBuffer);
  void uploadRows(const float* logits, const float* d_logits, int rows, int vocab, const SamplingParams* params,
                  const float* uniforms);
  void drawUniforms(Sampler* const* samplers, int num_requests, int vocab, std::vector<SamplingParams>* params,
                    std::vector<float>* uniforms) const;

  GpuImpl impl_;
  GpuSamplerBuffers* buffers_;
  const float* inputLogits_ = nullptr;  // what run() reads: the sampler's own copy or the caller's device logits
  int rows_ = 0;
  int vocab_ = 0;
};

// ---- Step by step, on device pointers (used by the unit tests and the report) ----
// Every function launches one block per row, waits for the kernel and throws std::runtime_error if the launch
// or the kernel failed. d_* are device pointers; matrices are [rows, vocab] row-major.

// out[r] = index of the largest logit of row r (the smallest index on a tie, like argmax_sequential).
void gpu_argmax_rows(GpuImpl impl, const float* d_logits, int rows, int vocab, int* d_out);

// probs[r] = softmax(logits[r] / temperatures[r]); temperatures[r] must be > 0.
void gpu_softmax_rows(GpuImpl impl, const float* d_logits, const float* d_temperatures, int rows, int vocab,
                      float* d_probs);

// Descending order of every row with ties by smaller id: sorted_probs[r][i] is the i-th largest, order[r][i] its
// id (sort_by_probability_sequential). vocab <= GPU_SAMPLING_MAX_VOCAB.
void gpu_sort_rows(GpuImpl impl, const float* d_probs, int rows, int vocab, float* d_sorted_probs, int* d_order);

// The k largest of every row, in descending order with the same tie rule: out_probs and out_ids are [rows, k].
// 1 <= k <= min(vocab, GPU_TOPK_SELECT_MAX).
void gpu_top_k_select_rows(GpuImpl impl, const float* d_probs, int rows, int vocab, int k, float* d_out_probs,
                           int* d_out_ids);

// out[r][i] = values[r][0] + ... + values[r][i]. vocab <= GPU_SAMPLING_MAX_VOCAB.
void gpu_inclusive_scan_rows(GpuImpl impl, const float* d_values, int rows, int vocab, float* d_out);

// kept[r] = number of positions that top_p_filter_sequential keeps in row r, given the inclusive scan of the
// (sorted, renormalized) probabilities: position 0 and every position i >= 1 with scan[i - 1] < top_p.
void gpu_top_p_count_rows(const float* d_cumulative, const float* d_top_p, int rows, int vocab, int* d_kept);

// out[r] = draw_from_cumulative_sequential(cumulative[r], vocab, uniforms[r]).
void gpu_draw_rows(GpuImpl impl, const float* d_cumulative, const float* d_uniforms, int rows, int vocab,
                   int* d_out);

// Median (with minimum and maximum) kernel time in milliseconds of each step on random inputs (rows x vocab, normal logits), measured with CUDA
// events (wall clock in the emulation) over `runs` launches after `warmup` ones. Steps: argmax, softmax, sort,
// scan, draw, and the fused sample kernel. Used by bench_sampling --sampling steps for the naive-versus-optimized
// comparison of the report.
struct GpuStepTime {
  const char* step;
  double median;
  double min;
  double max;
  int runs;
};
std::vector<GpuStepTime> gpu_step_times(GpuImpl impl, int rows, int vocab, int runs, int warmup);

}  // namespace tinyllm
