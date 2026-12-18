#pragma once

// A small random model and a four-merge tokenizer for the server tests: no exported files needed, and a
// decode step takes microseconds, so the tests that serve hundreds of requests stay fast (also under
// ThreadSanitizer). The generator is the SplitMix64 of the course programs, as in test_cpu_engine.cpp.

#include <cstdint>
#include <vector>

#include "model/model_config.h"
#include "model/weights.h"
#include "tokenizer/bpe_tokenizer.h"

namespace server_test {

using namespace tinyllm;

class SplitMix64 {
 public:
  explicit SplitMix64(uint64_t seed) : state_(seed) {}
  float uniform(float low, float high) {
    state_ += 0x9e3779b97f4a7c15ull;
    uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    const float unit = static_cast<float>(z >> 40) / static_cast<float>(1u << 24);
    return low + (high - low) * unit;
  }

 private:
  uint64_t state_;
};

inline void fillRandom(std::vector<float>& tensor, size_t count, SplitMix64& rng, float range) {
  tensor.resize(count);
  for (float& value : tensor) value = rng.uniform(-range, range);
}

inline ModelWeights makeRandomWeights(const ModelConfig& config, uint64_t seed) {
  SplitMix64 rng(seed);
  ModelWeights weights;
  weights.config = config;
  const size_t d = static_cast<size_t>(config.dModel);
  const size_t w = static_cast<size_t>(config.convWidth);
  fillRandom(weights.tokEmb, static_cast<size_t>(config.vocabSize) * d, rng, 0.5f);
  fillRandom(weights.posEmb, static_cast<size_t>(config.context) * d, rng, 0.5f);
  weights.layers.resize(static_cast<size_t>(config.numLayers));
  for (LayerWeights& layer : weights.layers) {
    fillRandom(layer.ln1Weight, d, rng, 1.0f);
    fillRandom(layer.ln1Bias, d, rng, 0.2f);
    fillRandom(layer.convWeight, d * w, rng, 0.5f);
    fillRandom(layer.convBias, d, rng, 0.2f);
    fillRandom(layer.ln2Weight, d, rng, 1.0f);
    fillRandom(layer.ln2Bias, d, rng, 0.2f);
    fillRandom(layer.qkvWeight, 3 * d * d, rng, 0.5f);
    fillRandom(layer.qkvBias, 3 * d, rng, 0.2f);
    fillRandom(layer.projWeight, d * d, rng, 0.5f);
    fillRandom(layer.projBias, d, rng, 0.2f);
    fillRandom(layer.ln3Weight, d, rng, 1.0f);
    fillRandom(layer.ln3Bias, d, rng, 0.2f);
    fillRandom(layer.fc1Weight, 4 * d * d, rng, 0.5f);
    fillRandom(layer.fc1Bias, 4 * d, rng, 0.2f);
    fillRandom(layer.fc2Weight, 4 * d * d, rng, 0.5f);
    fillRandom(layer.fc2Bias, d, rng, 0.2f);
  }
  fillRandom(weights.lnFWeight, d, rng, 1.0f);
  fillRandom(weights.lnFBias, d, rng, 0.2f);
  return weights;
}

constexpr int CONTEXT = 40;

inline std::vector<MergeRule> testMerges() {
  // 256 = "ho", 257 = "hol", 258 = "es", 259 = "ola": a 260-token vocabulary.
  return {{104, 111}, {256, 108}, {101, 115}, {111, 108}};
}

inline ModelConfig testConfig() {
  ModelConfig config;
  config.vocabSize = 260;
  config.dModel = 32;
  config.numLayers = 2;
  config.numHeads = 4;
  config.context = CONTEXT;
  config.convWidth = 4;
  config.window = 0;
  return config;
}

}  // namespace server_test
