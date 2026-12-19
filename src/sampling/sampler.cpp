#include "sampling/sampler.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "model/cpu_ops.h"

namespace tinyllm {

float max_sequential(const float* values, int count) {
  float best = -INFINITY;
  for (int i = 0; i < count; ++i) {
    best = std::fmax(best, values[i]);
  }
  return best;
}

float sum_sequential(const float* values, int count) {
  float sum = 0.0f;
  for (int i = 0; i < count; ++i) {
    sum += values[i];
  }
  return sum;
}

void apply_temperature_sequential(float* logits, int count, float temperature) {
  for (int i = 0; i < count; ++i) {
    logits[i] /= temperature;
  }
}

void softmax_sequential(const float* logits, float* probs, int count) {
  const float row_max = max_sequential(logits, count);
  for (int i = 0; i < count; ++i) {
    probs[i] = std::exp(logits[i] - row_max);
  }
  const float row_sum = sum_sequential(probs, count);
  for (int i = 0; i < count; ++i) {
    probs[i] /= row_sum;
  }
}

void merge_sequential(const float* probsA, const int* idsA, int m, const float* probsB, const int* idsB, int n,
                      float* probsC, int* idsC) {
  int i = 0;
  int j = 0;
  int k = 0;
  while (i < m && j < n) {
    // >= (not >): on a tie the element of A, which has the smaller token id, goes first.
    if (probsA[i] >= probsB[j]) {
      probsC[k] = probsA[i];
      idsC[k++] = idsA[i++];
    } else {
      probsC[k] = probsB[j];
      idsC[k++] = idsB[j++];
    }
  }
  while (i < m) {
    probsC[k] = probsA[i];
    idsC[k++] = idsA[i++];
  }
  while (j < n) {
    probsC[k] = probsB[j];
    idsC[k++] = idsB[j++];
  }
}

void sort_by_probability_sequential(const float* probs, int count, float* sorted_probs, int* order,
                                    float* scratch_probs, int* scratch_ids) {
  for (int i = 0; i < count; ++i) {
    sorted_probs[i] = probs[i];
    order[i] = i;
  }
  // Each pass merges neighbouring runs of `width` elements into runs of 2 * width, reading from one pair of
  // arrays and writing to the other; the two pairs swap roles after every pass.
  float* source_probs = sorted_probs;
  int* source_ids = order;
  float* target_probs = scratch_probs;
  int* target_ids = scratch_ids;
  for (int width = 1; width < count; width *= 2) {
    for (int start = 0; start < count; start += 2 * width) {
      const int middle = std::min(start + width, count);
      const int end = std::min(start + 2 * width, count);
      merge_sequential(source_probs + start, source_ids + start, middle - start, source_probs + middle,
                       source_ids + middle, end - middle, target_probs + start, target_ids + start);
    }
    std::swap(source_probs, target_probs);
    std::swap(source_ids, target_ids);
  }
  if (source_probs != sorted_probs) {
    std::copy(source_probs, source_probs + count, sorted_probs);
    std::copy(source_ids, source_ids + count, order);
  }
}

void inclusive_scan_sequential(const float* values, float* out, int count) {
  float run = 0.0f;
  for (int i = 0; i < count; ++i) {
    run += values[i];
    out[i] = run;
  }
}

void exclusive_scan_sequential(const float* values, float* out, int count) {
  float run = 0.0f;
  for (int i = 0; i < count; ++i) {
    out[i] = run;
    run += values[i];
  }
}

void top_k_filter_sequential(float* sorted_probs, int count, int top_k) {
  if (top_k <= 0 || top_k >= count) {
    return;
  }
  for (int i = top_k; i < count; ++i) {
    sorted_probs[i] = 0.0f;
  }
}

void renormalize_sequential(float* values, int count) {
  const float total = sum_sequential(values, count);
  for (int i = 0; i < count; ++i) {
    values[i] /= total;
  }
}

void top_p_filter_sequential(float* sorted_probs, const float* before, int count, float top_p) {
  if (top_p >= 1.0f) {
    return;
  }
  // Position 0 has nothing before it (before[0] = 0), so it is only dropped when top_p <= 0: it is skipped
  // here so the row never ends up empty.
  for (int i = 1; i < count; ++i) {
    if (before[i] >= top_p) {
      sorted_probs[i] = 0.0f;
    }
  }
}

int draw_from_cumulative_sequential(const float* cumulative, int count, float uniform) {
  const float threshold = uniform * cumulative[count - 1];
  for (int i = 0; i < count; ++i) {
    if (cumulative[i] > threshold) {
      return i;
    }
  }
  // Only reachable with uniform >= 1 (or NaN weights): answer the last position that has weight.
  for (int i = count - 1; i > 0; --i) {
    if (cumulative[i] > cumulative[i - 1]) {
      return i;
    }
  }
  return 0;
}

float uniform_from_random_bits(uint32_t bits) {
  return static_cast<float>(bits >> 8) * (1.0f / 16777216.0f);
}

void validate_sampling_params(const SamplingParams& params) {
  // Written as "not (x >= 0)" so that NaN is rejected too; infinity is rejected as well (a temperature of infinity
  // divides every logit to 0, and a top_p of infinity is no cut: both are a mistake, not a setting).
  if (!(params.temperature >= 0.0f) || !std::isfinite(params.temperature)) {
    throw std::invalid_argument("temperature must be a finite number >= 0");
  }
  if (params.topK < 0) {
    throw std::invalid_argument("top_k must be >= 0");
  }
  if (!(params.topP >= 0.0f) || !std::isfinite(params.topP)) {
    throw std::invalid_argument("top_p must be a finite number >= 0");
  }
}

Sampler::Sampler(const SamplingParams& params) : params_(params), generator_(params.seed) {
  validate_sampling_params(params);
}

void Sampler::resizeScratch(int vocab_size) {
  const size_t size = static_cast<size_t>(vocab_size);
  scaled_.resize(size);
  probs_.resize(size);
  sortedProbs_.resize(size);
  order_.resize(size);
  scratchProbs_.resize(size);
  scratchIds_.resize(size);
  cumulative_.resize(size);
}

int Sampler::sample(const float* logits, int vocab_size) {
  if (vocab_size < 1) {
    throw std::invalid_argument("vocab_size must be >= 1");
  }
  // A greedy row draws no number.
  return sampleWithUniform(logits, vocab_size, isGreedy() ? 0.0f : nextUniform());
}

int Sampler::sampleWithUniform(const float* logits, int vocab_size, float uniform) {
  if (vocab_size < 1) {
    throw std::invalid_argument("vocab_size must be >= 1");
  }
  if (isGreedy()) {
    return argmax_sequential(logits, vocab_size);
  }
  resizeScratch(vocab_size);

  std::copy(logits, logits + vocab_size, scaled_.begin());
  apply_temperature_sequential(scaled_.data(), vocab_size, params_.temperature);
  softmax_sequential(scaled_.data(), probs_.data(), vocab_size);
  // The order is that of the scaled logits (ties by smaller id), not of the float probabilities: softmax is
  // monotonic but two different logits can round to the same float probability, and then the id would decide
  // between a larger and a smaller logit (top_k = 1 would not be greedy). The GPU gets the same order
  // because x / temperature is exact IEEE on both sides, while its exp and its sums differ in the last bits (D42).
  sort_by_probability_sequential(scaled_.data(), vocab_size, sortedProbs_.data(), order_.data(),
                                 scratchProbs_.data(), scratchIds_.data());
  for (int i = 0; i < vocab_size; ++i) {
    sortedProbs_[i] = probs_[order_[i]];
  }
  top_k_filter_sequential(sortedProbs_.data(), vocab_size, params_.topK);
  renormalize_sequential(sortedProbs_.data(), vocab_size);
  exclusive_scan_sequential(sortedProbs_.data(), cumulative_.data(), vocab_size);
  top_p_filter_sequential(sortedProbs_.data(), cumulative_.data(), vocab_size, params_.topP);
  inclusive_scan_sequential(sortedProbs_.data(), cumulative_.data(), vocab_size);

  return order_[draw_from_cumulative_sequential(cumulative_.data(), vocab_size, uniform)];
}

void Sampler::sampleBatch(const float* logits, int num_rows, int vocab_size, int* tokens) {
  for (int row = 0; row < num_rows; ++row) {
    tokens[row] = sample(logits + static_cast<size_t>(row) * vocab_size, vocab_size);
  }
}

void sample_requests(Sampler* const* samplers, const float* logits, int num_requests, int vocab_size,
                     int* tokens) {
  if (num_requests < 0 || vocab_size < 1) {
    throw std::invalid_argument("sample_requests needs num_requests >= 0 and vocab_size >= 1");
  }
  // Checked before the first row so a bad batch does not advance the generators of the requests before it.
  for (int row = 0; row < num_requests; ++row) {
    if (samplers[row] == nullptr) {
      throw std::invalid_argument("sample_requests: null sampler");
    }
  }
  for (int row = 0; row < num_requests; ++row) {
    tokens[row] = samplers[row]->sample(logits + static_cast<size_t>(row) * vocab_size, vocab_size);
  }
}

}  // namespace tinyllm
