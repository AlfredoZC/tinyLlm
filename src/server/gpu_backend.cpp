#include "server/gpu_backend.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace tinyllm {

GpuEngineOptions GpuBackend::optionsFor(const ModelWeights& weights, int numSlots, GpuImpl impl) {
  if (numSlots < 1) {
    throw std::invalid_argument("a backend needs at least one slot");
  }
  GpuEngineOptions options;
  options.impl = impl;
  options.maxBatch = numSlots;
  options.numSlots = numSlots;
  options.capacity = weights.config.context;
  options.maxPrefillTokens = weights.config.context;
  return options;
}

GpuBackend::GpuBackend(const ModelWeights& weights, int numSlots, GpuImpl impl)
    : engine_(weights, optionsFor(weights, numSlots, impl)), sampler_(impl) {
  slots_.reserve(static_cast<size_t>(numSlots));
  for (int i = 0; i < numSlots; ++i) slots_.push_back(engine_.acquireSlot());
  logits_.assign(static_cast<size_t>(numSlots) * static_cast<size_t>(weights.config.vocabSize), 0.0f);
  samplerPtrs_.reserve(static_cast<size_t>(numSlots));
  engineSlots_.reserve(static_cast<size_t>(numSlots));
  tokens_.reserve(static_cast<size_t>(numSlots));
}

void GpuBackend::prefill(const PrefillItem* items, int count, int* firstTokens) {
  const size_t vocab = static_cast<size_t>(engine_.config().vocabSize);
  samplerPtrs_.clear();
  for (int i = 0; i < count; ++i) {
    if (items[i].slot < 0 || items[i].slot >= numSlots()) throw std::out_of_range("slot out of range");
    const int slot = slots_[static_cast<size_t>(items[i].slot)];
    engine_.resetSlot(slot);  // the slot served another request before
    const std::vector<float> logits = engine_.prefill(*items[i].prompt, slot);
    std::memcpy(&logits_[static_cast<size_t>(i) * vocab], logits.data(), vocab * sizeof(float));
    samplerPtrs_.push_back(items[i].sampler);
  }
  // The prompts are different lengths, so each is its own engine call; the sampling of the new requests is one call.
  sampler_.sampleRequests(samplerPtrs_.data(), logits_.data(), count, static_cast<int>(vocab), firstTokens);
}

void GpuBackend::decodeStep(const DecodeItem* items, int count, int* nextTokens) {
  const size_t vocab = static_cast<size_t>(engine_.config().vocabSize);
  engineSlots_.clear();
  tokens_.clear();
  samplerPtrs_.clear();
  for (int i = 0; i < count; ++i) {
    if (items[i].slot < 0 || items[i].slot >= numSlots()) throw std::out_of_range("slot out of range");
    engineSlots_.push_back(slots_[static_cast<size_t>(items[i].slot)]);
    tokens_.push_back(items[i].token);
    samplerPtrs_.push_back(items[i].sampler);
  }
  // The logits of the step stay on the device and the sampler reads them there (D110): no copy to the host and back.
  engine_.decodeBatchDevice(engineSlots_.data(), tokens_.data(), count);
  sampler_.sampleRequestsDevice(samplerPtrs_.data(), engine_.deviceLogits(), count, static_cast<int>(vocab), nextTokens);
}

}  // namespace tinyllm
