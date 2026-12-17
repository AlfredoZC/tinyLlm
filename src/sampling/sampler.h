#pragma once

// Next-token sampling on the CPU: greedy, temperature, top-k and top-p (nucleus).
//
// Like cpu_ops.h, every step is a plain function over float arrays plus their sizes, written as the
// sequential programs of the course, so a CUDA kernel can replace one step at a time and be checked
// against it. A row is the logits of one position: [vocab_size].
//
//   function                              mirrors (course)
//   max_sequential, sum_sequential        ec2/08_reduction/01_sequential_reduction.cu (reduce_sequential
//                                         with the max and the add operators)
//   apply_temperature_sequential          elementwise map, no equivalent in the course
//   softmax_sequential                    ec2/13_attention/02_softmax_kernel.cu (softmaxOnHost)
//   sort_by_probability_sequential,       ec2/11_merge/01_merge_sequential.cu and
//   merge_sequential                      ec2/12_sorting/05_merge_sort.cu (stable merge sort)
//   inclusive_scan_sequential,            ec2/09_scan/01_sequential_scan.cu
//   exclusive_scan_sequential
//   top_k_filter_sequential,              elementwise zeroing of a sorted array (the filter step of
//   top_p_filter_sequential               ec2/10_filter, without compaction)
//   draw_from_cumulative_sequential       inverse CDF: first position whose scan value passes the threshold
//   uniform_from_random_bits              no equivalent in the course (see below)
//
// Order of the pipeline for one row (Sampler::sample):
//   temperature -> softmax -> sort descending (by scaled logit) -> top-k cut -> renormalize -> top-p cut -> draw.
// With top_k = 0 and top_p = 0.9 it is the same computation as sample_top_p in reference/bench_torch.py
// (softmax, sort, cumulative sum, keep a token while the probability before it is < p, multinomial).
//
// Ties are resolved by token id, like the tokenizer (smaller id wins): the sort is stable and the
// token ids enter it in increasing order, so among equal keys the smaller id comes first. A top-k
// or top-p cut that falls inside a group of equal keys therefore keeps the smaller ids. The key the
// tokens are ordered by is the temperature-scaled logit, not the float probability (D42): equal logits
// give equal probabilities, but two different logits can round to the same probability and then the larger
// logit must still come first (otherwise top_k = 1 would not be greedy), and the order is the same on the GPU,
// whose exp and sums differ from the CPU's in the last bits while x / temperature does not.
// Greedy (temperature ~ 0) is argmax_sequential, which also returns the smallest id on a tie.
//
// Random numbers: the course draws with std::mt19937 (sorting.cu, scan.cu, tiny_server.cpp). Sampler
// uses the same generator but converts its 32-bit output to a float in [0, 1) itself
// (uniform_from_random_bits) instead of std::uniform_real_distribution, whose result is not specified by
// the standard and can round up to 1.0. That keeps a run reproducible across compilers and lets a GPU
// version use the same mapping.

#include <cstdint>
#include <random>
#include <vector>

namespace tinyllm {

// Below this temperature the row is decoded greedily: dividing by it would overflow float logits.
constexpr float GREEDY_TEMPERATURE_THRESHOLD = 1e-6f;

struct SamplingParams {
  float temperature = 1.0f;  // < GREEDY_TEMPERATURE_THRESHOLD (0 included): greedy; 1: the model's own distribution
  int topK = 0;              // keep the K most probable tokens; 0, or >= vocab_size: no top-k
  float topP = 1.0f;         // keep the smallest set of tokens whose probability reaches P; >= 1: no top-p
  uint32_t seed = 0;         // seed of the generator; the same seed gives the same tokens
};

// Throws std::invalid_argument if temperature < 0 or NaN, topK < 0, or topP < 0 or NaN. Shared by Sampler and
// the GPU sampler so both reject the same parameters.
void validate_sampling_params(const SamplingParams& params);

// max / sum of count values (count >= 1 for the max). Reductions of the course, one thread.
float max_sequential(const float* values, int count);
float sum_sequential(const float* values, int count);

// logits[i] /= temperature, in place. temperature must be > 0.
void apply_temperature_sequential(float* logits, int count, float temperature);

// Stable softmax: probs[i] = exp(logits[i] - max) / sum_j exp(logits[j] - max). Subtracting the row
// maximum keeps exp() from overflowing and does not change the result. logits and probs may be the same array.
void softmax_sequential(const float* logits, float* probs, int count);

// Stable merge of two descending runs A[m] and B[n] (probabilities with their token ids) into C[m + n]:
// on equal probabilities the element of A goes first. Same loop as merge_sequential in the course.
void merge_sequential(const float* probsA, const int* idsA, int m, const float* probsB, const int* idsB, int n,
                      float* probsC, int* idsC);

// Sorts the probabilities in descending order: sorted_probs[i] is the i-th largest and order[i] its token id.
// Equal probabilities keep increasing token ids. Bottom-up merge sort with runs of 1, 2, 4, ...
// elements (the passes of 05_merge_sort.cu). scratch_probs and scratch_ids need count entries each.
void sort_by_probability_sequential(const float* probs, int count, float* sorted_probs, int* order,
                                    float* scratch_probs, int* scratch_ids);

// out[i] = values[0] + ... + values[i], and out[i] = values[0] + ... + values[i - 1] (out[0] = 0).
void inclusive_scan_sequential(const float* values, float* out, int count);
void exclusive_scan_sequential(const float* values, float* out, int count);

// Top-k on a descending array: sets every entry from position top_k on to 0. Does nothing when
// top_k <= 0 or top_k >= count.
void top_k_filter_sequential(float* sorted_probs, int count, int top_k);

// Divides every entry by the sum so that they add up to 1 again after a filter. The sum must be > 0.
void renormalize_sequential(float* values, int count);

// Top-p on a descending array whose exclusive scan is `before` (before[i] = probability of the tokens that
// come before position i): keeps position i while before[i] < top_p, so the token that crosses p stays in
// and position 0 always stays (an empty set would have nothing to draw). Does nothing when top_p >= 1.
void top_p_filter_sequential(float* sorted_probs, const float* before, int count, float top_p);

// Inverse CDF: given the inclusive scan of the weights, returns the first position i with
// cumulative[i] > uniform * cumulative[count - 1], that is, the position whose slice of the scan contains
// the point. uniform is in [0, 1). A position with weight 0 is never returned.
int draw_from_cumulative_sequential(const float* cumulative, int count, float uniform);

// Maps 32 random bits to a float in [0, 1): the top 24 bits times 2^-24 (a float has a 24-bit significand,
// so every result is exact and 1.0 cannot happen).
float uniform_from_random_bits(uint32_t bits);

class Sampler {
 public:
  // Throws std::invalid_argument if temperature < 0 or NaN, topK < 0, or topP < 0 or NaN (validate_sampling_params).
  explicit Sampler(const SamplingParams& params);

  const SamplingParams& params() const { return params_; }

  // True when the row is decoded greedily (argmax): such a row consumes no random number.
  bool isGreedy() const { return params_.temperature < GREEDY_TEMPERATURE_THRESHOLD; }

  // The next random number of this request, in [0, 1): exactly what sample() uses for a non-greedy row.
  // The GPU sampler takes it from here and passes it to the kernel, so both devices consume the same
  // sequence of the same generator (see sample_requests and GpuSampler::sampleRequests).
  float nextUniform() { return uniform_from_random_bits(generator_()); }

  // Token chosen from one row of logits [vocab_size]. Greedy rows draw no random number; every other row
  // draws exactly one, so a batch gives the same tokens as sampling its rows one after another.
  // Throws std::invalid_argument if vocab_size < 1.
  int sample(const float* logits, int vocab_size);

  // The same with the random number given (ignored by a greedy row): sample() is nextUniform() followed by this.
  // It does not touch the generator. The GPU comparison and the benchmarks use it to feed both devices one u.
  int sampleWithUniform(const float* logits, int vocab_size, float uniform);

  // Same for num_rows rows (logits is [num_rows, vocab_size], row-major); tokens receives num_rows ids.
  void sampleBatch(const float* logits, int num_rows, int vocab_size, int* tokens);

 private:
  void resizeScratch(int vocab_size);

  SamplingParams params_;
  std::mt19937 generator_;
  // Scratch arrays, reused for every row.
  std::vector<float> scaled_;  // logits / temperature: the key the tokens are ordered by
  std::vector<float> probs_;
  std::vector<float> sortedProbs_;
  std::vector<int> order_;
  std::vector<float> scratchProbs_;
  std::vector<int> scratchIds_;
  std::vector<float> cumulative_;
};

// Batch of requests: row r of logits ([num_requests, vocab_size], row-major) belongs to samplers[r], which
// has its own parameters and generator. The result of a request depends only on its own sampler and its own
// row, never on which other requests share the batch or in which position: a request sampled alone, first
// of eight or last of two gets the same token. Throws std::invalid_argument on a null sampler,
// num_requests < 0 or vocab_size < 1.
void sample_requests(Sampler* const* samplers, const float* logits, int num_requests, int vocab_size,
                     int* tokens);

}  // namespace tinyllm
