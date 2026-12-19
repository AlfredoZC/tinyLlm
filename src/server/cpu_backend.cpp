#include "server/cpu_backend.h"

#include <cstring>
#include <exception>
#include <future>
#include <stdexcept>
#include <string>

namespace tinyllm {

namespace {

// Two requests of one batch on the same slot would run at the same time on the same KvCache (a data race in the
// AcrossRequests mode, a corrupted sequence in any mode); GpuEngine refuses it too. The scheduler never does it.
template <typename Item>
void checkDistinctSlots(const Item* items, int count) {
  for (int i = 0; i < count; ++i) {
    for (int j = 0; j < i; ++j) {
      if (items[j].slot == items[i].slot) {
        throw std::invalid_argument("slot " + std::to_string(items[i].slot) + " appears twice in the batch");
      }
    }
  }
}

}  // namespace

CpuBackend::CpuBackend(const ModelWeights& weights, int numSlots, int threads, CpuParallelism parallelism)
    : weights_(weights),
      parallelism_(parallelism),
      pool_(threads > 1 ? std::make_unique<ThreadPool>(static_cast<size_t>(threads)) : nullptr),
      engine_(weights, parallelism == CpuParallelism::IntraOp ? pool_.get() : nullptr) {
  if (numSlots < 1) {
    throw std::invalid_argument("a backend needs at least one slot");
  }
  caches_.reserve(static_cast<size_t>(numSlots));
  for (int slot = 0; slot < numSlots; ++slot) caches_.push_back(engine_.newCache());
  logits_.assign(static_cast<size_t>(numSlots) * static_cast<size_t>(weights.config.vocabSize), 0.0f);
}

std::string CpuBackend::name() const {
  if (pool_ == nullptr) return "cpu (sequential)";
  return "cpu (" + std::to_string(pool_->size()) +
         (parallelism_ == CpuParallelism::IntraOp ? " threads inside each request)" : " threads across requests)");
}

template <typename Job>
void CpuBackend::forEachRequest(int count, Job job) {
  if (parallelism_ != CpuParallelism::AcrossRequests || pool_ == nullptr || count < 2) {
    for (int i = 0; i < count; ++i) job(i);
    return;
  }
  std::vector<std::future<void>> futures;
  futures.reserve(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) futures.push_back(pool_->submit([&job, i] { job(i); }));
  std::exception_ptr first;
  for (std::future<void>& future : futures) {
    try {
      future.get();
    } catch (...) {
      if (!first) first = std::current_exception();
    }
  }
  if (first) std::rethrow_exception(first);
}

void CpuBackend::prefill(const PrefillItem* items, int count, int* firstTokens) {
  const int vocab = weights_.config.vocabSize;
  for (int i = 0; i < count; ++i) {
    if (items[i].slot < 0 || items[i].slot >= numSlots()) throw std::out_of_range("slot out of range");
  }
  checkDistinctSlots(items, count);
  forEachRequest(count, [&](int i) {
    KvCache& cache = caches_[static_cast<size_t>(items[i].slot)];
    cache.reset();  // the slot served another request before
    const std::vector<float> logits = engine_.prefill(*items[i].prompt, cache);
    float* row = &logits_[static_cast<size_t>(i) * static_cast<size_t>(vocab)];
    std::memcpy(row, logits.data(), static_cast<size_t>(vocab) * sizeof(float));
    // One row of sample_requests (sampling.h, D40): this request's own sampler on this request's logits.
    firstTokens[i] = items[i].sampler->sample(row, vocab);
  });
}

void CpuBackend::decodeStep(const DecodeItem* items, int count, int* nextTokens) {
  const int vocab = weights_.config.vocabSize;
  for (int i = 0; i < count; ++i) {
    if (items[i].slot < 0 || items[i].slot >= numSlots()) throw std::out_of_range("slot out of range");
  }
  checkDistinctSlots(items, count);
  forEachRequest(count, [&](int i) {
    KvCache& cache = caches_[static_cast<size_t>(items[i].slot)];
    const std::vector<float> logits = engine_.decodeStep(items[i].token, cache);
    float* row = &logits_[static_cast<size_t>(i) * static_cast<size_t>(vocab)];
    std::memcpy(row, logits.data(), static_cast<size_t>(vocab) * sizeof(float));
    nextTokens[i] = items[i].sampler->sample(row, vocab);
  });
}

}  // namespace tinyllm
