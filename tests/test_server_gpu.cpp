// GPU backend of the server. Only meaningful in a build with -DUSE_CUDA=ON: without CUDA the GPU engine
// is a thread emulation (far too slow to serve through), so there the test checks that the factory refuses
// `--device gpu` with a clear error and that the CPU choice still works.
//
// With CUDA: the same requests through GpuBackend and CpuBackend must give the same greedy tokens, up to a
// near tie between the two best logits (a different order of sums can swap them, docs D43): the first
// position where the two disagree is accepted only if the CPU reference's top two logits there are closer
// than the declared tolerance of 1e-3 (D14). Sampled requests are compared for being reproducible (the
// same seed gives the same tokens twice) and independent of the batch.

#include <cmath>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/cpu_engine.h"
#include "server/backend_factory.h"
#include "server/server.h"
#include "server_test_support.h"
#include "test_framework.h"

using namespace tinyllm;
using namespace server_test;

namespace {

TEST(factory_builds_the_cpu_backend) {
  const ModelWeights weights = makeRandomWeights(testConfig(), 42);
  BackendOptions options;
  options.numSlots = 3;
  const std::unique_ptr<InferenceBackend> backend = createBackend(weights, options);
  EXPECT_EQ(backend->numSlots(), 3);
  EXPECT_TRUE(backend->name().find("cpu") != std::string::npos);
}

TEST(device_names_are_parsed_strictly) {
  EXPECT_TRUE(parseDevice("cpu") == Device::Cpu);
  EXPECT_TRUE(parseDevice("gpu") == Device::Gpu);
  bool threw = false;
  try {
    parseDevice("tpu");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

#ifndef USE_CUDA

TEST(gpu_device_without_cuda_is_a_clear_runtime_error) {
  const ModelWeights weights = makeRandomWeights(testConfig(), 42);
  BackendOptions options;
  options.device = Device::Gpu;
  EXPECT_TRUE(!gpuBackendAvailable());
  bool threw = false;
  try {
    createBackend(weights, options);
  } catch (const std::runtime_error& error) {
    threw = std::string(error.what()).find("USE_CUDA") != std::string::npos;
  }
  EXPECT_TRUE(threw);
}

#else

ServerConfig quiet(int maxBatch) {
  ServerConfig config;
  config.maxBatch = maxBatch;
  config.logSink = [](const std::string&) {};
  return config;
}

const std::vector<std::string>& texts() {
  static const std::vector<std::string> list = {"hola mundo", "en el principio", "la tierra", "y dijo Dios", "paz"};
  return list;
}

GenerationRequest greedyRequest(const std::string& prompt, int tokens) {
  GenerationRequest request;
  request.prompt = prompt;
  request.maxNewTokens = tokens;
  request.sampling.temperature = 0.0f;
  return request;
}

TEST(gpu_backend_serves_the_same_greedy_tokens_as_the_cpu) {
  const ModelWeights weights = makeRandomWeights(testConfig(), 42);
  const BpeTokenizer tokenizer(testMerges());
  BackendOptions gpuOptions;
  gpuOptions.device = Device::Gpu;
  gpuOptions.numSlots = 4;
  BackendOptions cpuOptions;
  cpuOptions.numSlots = 4;
  const auto gpu = createBackend(weights, gpuOptions);
  const auto cpu = createBackend(weights, cpuOptions);
  EXPECT_TRUE(gpu->kvBytesPerSlot() == cpu->kvBytesPerSlot());

  const CpuEngine reference(weights);
  Server gpuServer(*gpu, tokenizer, quiet(4));
  Server cpuServer(*cpu, tokenizer, quiet(4));
  std::vector<std::future<Completion>> onGpu, onCpu;
  for (const std::string& prompt : texts()) {
    onGpu.push_back(gpuServer.submit(greedyRequest(prompt, 12)));
    onCpu.push_back(cpuServer.submit(greedyRequest(prompt, 12)));
  }
  for (size_t i = 0; i < texts().size(); ++i) {
    const Completion g = onGpu[i].get();
    const Completion c = onCpu[i].get();
    EXPECT_EQ(g.tokens.size(), c.tokens.size());
    // first disagreement, if any, must be a near tie of the CPU reference
    for (size_t t = 0; t < g.tokens.size() && t < c.tokens.size(); ++t) {
      if (g.tokens[t] == c.tokens[t]) continue;
      std::vector<uint16_t> context = tokenizer.encode(texts()[i]);
      context.insert(context.end(), c.tokens.begin(), c.tokens.begin() + static_cast<long>(t));
      const std::vector<float> logits = reference.forwardLastLogits(context);
      const float gap = std::fabs(logits[g.tokens[t]] - logits[c.tokens[t]]);
      EXPECT_TRUE(gap <= 1e-3f);
      break;
    }
  }
}

TEST(gpu_backend_is_reproducible_and_independent_of_the_batch) {
  const ModelWeights weights = makeRandomWeights(testConfig(), 42);
  const BpeTokenizer tokenizer(testMerges());
  std::vector<std::vector<uint16_t>> results[2];
  const int batches[2] = {1, 4};
  for (int variant = 0; variant < 2; ++variant) {
    BackendOptions options;
    options.device = Device::Gpu;
    options.numSlots = batches[variant];
    const auto backend = createBackend(weights, options);
    Server server(*backend, tokenizer, quiet(batches[variant]));
    std::vector<std::future<Completion>> futures;
    for (size_t i = 0; i < texts().size(); ++i) {
      GenerationRequest request = greedyRequest(texts()[i], 10);
      request.sampling.temperature = 0.9f;
      request.sampling.topK = 20;
      request.sampling.seed = static_cast<uint32_t>(50 + i);
      futures.push_back(server.submit(request));
    }
    for (auto& future : futures) results[variant].push_back(future.get().tokens);
  }
  EXPECT_TRUE(results[0] == results[1]);
}

#endif

}  // namespace

int main() {
  return RUN_ALL_TESTS();
}
