#pragma once

// Helpers shared by test_gpu_ops.cu and test_gpu_engine.cu: random data, device buffers, the error measure and
// random model weights. Included only by .cu tests (they go through cuda_compat.h without CUDA).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "cuda_compat.h"
#include "model/weights.h"

namespace gputest {

#ifdef __CUDACC__
constexpr bool REAL_GPU = true;
#else
constexpr bool REAL_GPU = false;
#endif

// TINYLLM_GPU_TEST_SMALL=1 shortens the tests that run on a real GPU (the sizes of the emulation, plus a context past one
// attention chunk): compute-sanitizer slows a kernel down by 20 to 100 times.
inline bool bigSizes() {
  return REAL_GPU && std::getenv("TINYLLM_GPU_TEST_SMALL") == nullptr;
}

// The same variable, on any build: without CUDA the tests already use their emulation sizes, and TINYLLM_GPU_TEST_SMALL=1
// (what run_all_tests.sh sets for the default run) cuts the loops of the emulated tests further (fewer decode steps, fewer
// generated tokens, fewer rows): every kernel launch of the emulation starts one OS thread per CUDA thread. On a real GPU
// the reduced sizes come from bigSizes(); smallRun() is then also true and harmless.
inline bool smallRun() {
  return std::getenv("TINYLLM_GPU_TEST_SMALL") != nullptr;
}

// SplitMix64, as in the course programs and tests/test_cpu_engine.cpp.
class Rng {
 public:
  explicit Rng(uint64_t seed) : state_(seed) {}
  float uniform(float low, float high) {
    state_ += 0x9e3779b97f4a7c15ull;
    uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    const float unit = static_cast<float>(z >> 40) / static_cast<float>(1u << 24);
    return low + (high - low) * unit;
  }
  int below(int count) { return static_cast<int>(uniform(0.0f, static_cast<float>(count)) ) % count; }

 private:
  uint64_t state_;
};

inline std::vector<float> randomVector(size_t count, uint64_t seed, float range = 1.0f) {
  Rng rng(seed);
  std::vector<float> values(count);
  for (float& value : values) {
    value = rng.uniform(-range, range);
  }
  return values;
}

template <class T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t count) : count_(count) {
    CHECK(cudaMalloc(&pointer_, (count == 0 ? 1 : count) * sizeof(T)));
    CHECK(cudaMemset(pointer_, 0, (count == 0 ? 1 : count) * sizeof(T)));
  }
  explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size()) {
    if (!host.empty()) {
      CHECK(cudaMemcpy(pointer_, host.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
    }
  }
  ~DeviceBuffer() { cudaFree(pointer_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  T* get() const { return pointer_; }
  size_t size() const { return count_; }
  std::vector<T> toHost() const {
    std::vector<T> host(count_);
    if (count_ > 0) {
      CHECK(cudaMemcpy(host.data(), pointer_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
    }
    return host;
  }

 private:
  size_t count_;
  T* pointer_ = nullptr;
};

// Largest |a - b| / max(1, |b|): absolute error for values below 1, relative above (the same measure as D14).
// Returns infinity for a size mismatch or a NaN, so EXPECT_TRUE(error <= tolerance) fails.
inline double maxError(const std::vector<float>& actual, const std::vector<float>& expected) {
  if (actual.size() != expected.size()) {
    return INFINITY;
  }
  double worst = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double difference = std::fabs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
    const double scale = std::max(1.0, std::fabs(static_cast<double>(expected[i])));
    const double error = difference / scale;
    if (!(error <= worst)) {  // also true for NaN
      worst = std::isnan(error) ? INFINITY : error;
    }
  }
  return worst;
}

// Prints the observed error of a check (the number D52 quotes) and returns it.
inline double report(const char* what, double error) {
  std::printf("      %-58s max error %.3g\n", what, error);
  return error;
}

// ---- random model weights (same recipe as tests/test_cpu_engine.cpp: uniform values, `scale` multiplies
// the ranges of the matrices so that the attention scores are not all near zero) ----

inline void fillRandom(std::vector<float>& tensor, size_t count, Rng& rng, float range) {
  tensor.resize(count);
  for (float& value : tensor) {
    value = rng.uniform(-range, range);
  }
}

inline tinyllm::ModelWeights makeRandomWeights(const tinyllm::ModelConfig& config, uint64_t seed, float scale = 0.5f) {
  Rng rng(seed);
  tinyllm::ModelWeights weights;
  weights.config = config;
  const size_t d = static_cast<size_t>(config.dModel);
  const size_t w = static_cast<size_t>(config.convWidth);
  fillRandom(weights.tokEmb, static_cast<size_t>(config.vocabSize) * d, rng, scale);
  fillRandom(weights.posEmb, static_cast<size_t>(config.context) * d, rng, scale);
  weights.layers.resize(static_cast<size_t>(config.numLayers));
  for (tinyllm::LayerWeights& layer : weights.layers) {
    fillRandom(layer.ln1Weight, d, rng, 1.0f);
    fillRandom(layer.ln1Bias, d, rng, 0.2f);
    fillRandom(layer.convWeight, d * w, rng, scale);
    fillRandom(layer.convBias, d, rng, 0.2f);
    fillRandom(layer.ln2Weight, d, rng, 1.0f);
    fillRandom(layer.ln2Bias, d, rng, 0.2f);
    fillRandom(layer.qkvWeight, 3 * d * d, rng, scale);
    fillRandom(layer.qkvBias, 3 * d, rng, 0.2f);
    fillRandom(layer.projWeight, d * d, rng, scale);
    fillRandom(layer.projBias, d, rng, 0.2f);
    fillRandom(layer.ln3Weight, d, rng, 1.0f);
    fillRandom(layer.ln3Bias, d, rng, 0.2f);
    fillRandom(layer.fc1Weight, 4 * d * d, rng, scale);
    fillRandom(layer.fc1Bias, 4 * d, rng, 0.2f);
    fillRandom(layer.fc2Weight, 4 * d * d, rng, scale);
    fillRandom(layer.fc2Bias, d, rng, 0.2f);
  }
  fillRandom(weights.lnFWeight, d, rng, 1.0f);
  fillRandom(weights.lnFBias, d, rng, 0.2f);
  return weights;
}

}  // namespace gputest
