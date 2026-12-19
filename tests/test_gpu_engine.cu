// Tests of the GPU engine (src/model/gpu_engine.cu) against the CPU engine (src/model/cpu_engine.cpp), which the
// tests of the CPU already compare with PyTorch (D14). Both versions of the engine, Naive and Optimized, with and
// without a sliding window:
//   - prefill and every decode step give the logits of CpuEngine within 1e-3 (the tolerance of D14, absolute and
//     relative with a floor of 1);
//   - the logits of every position of forward() match;
//   - batched decode (several requests at different positions in one step, requests that finish while the others
//     go on, slots that are reused) gives for each request what it would get alone;
//   - 50 greedy tokens equal the CPU's, or the first difference is a near tie (rule below);
//   - invalid input is rejected with the documented exceptions; the KV memory is the formula of D15.
// The same source runs on a real GPU (nvcc) and, without CUDA, as plain C++ through cuda_compat.h (slow: the
// models are tiny there). On a real GPU the model trained in export/trained is also compared when it exists.
//
// Near-tie rule for greedy decoding (D53). A different summation order can swap the two largest logits when they are
// closer than the numerical error, and then the greedy token changes without any bug. Two checks:
//   1. teacher forcing: both engines read the CPU's greedy sequence; at every step the GPU's argmax must equal the
//      CPU's, or the top-2 logits of the CPU at that step must differ by less than the tolerance (1e-3);
//   2. free running: GpuEngine::generateGreedy must produce the CPU's 50 tokens, or the first position where they
//      differ must satisfy the same near-tie condition (after it the two texts legitimately diverge).
// A difference at a step whose top-2 gap is larger than the tolerance is an error: the tokens must be identical.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_compat.h"
#include "gpu_test_support.h"
#include "model/cpu_engine.h"
#include "model/cpu_ops.h"
#include "model/gpu_engine.h"
#include "model/weights.h"
#include "test_framework.h"

using namespace tinyllm;
using gputest::maxError;
using gputest::bigSizes;
using gputest::smallRun;
using gputest::REAL_GPU;
using gputest::report;

namespace {

constexpr double LOGIT_TOLERANCE = 1e-3;  // D14
const GpuImpl IMPLS[2] = {GpuImpl::Naive, GpuImpl::Optimized};

const char* nameOf(GpuImpl impl) {
  return impl == GpuImpl::Naive ? "naive" : "optimized";
}

ModelConfig smallConfig(int window, int context) {
  ModelConfig config;
  config.vocabSize = 37;
  config.dModel = 16;
  config.numLayers = 2;
  config.numHeads = 2;  // head_dim 8
  config.context = context;
  config.convWidth = 3;
  config.window = window;
  return config;
}

// Wider model, only on a real GPU: head_dim 16, 3 layers, filter of 4, a context longer than one attention chunk.
ModelConfig mediumConfig(int window) {
  ModelConfig config;
  config.vocabSize = 101;
  config.dModel = 64;
  config.numLayers = 3;
  config.numHeads = 4;
  config.context = 300;
  config.convWidth = 4;
  config.window = window;
  return config;
}

// Decode steps of the emulated runs: 5, or 2 with TINYLLM_GPU_TEST_SMALL (the default run of run_all_tests.sh).
int emulatedSteps() {
  return smallRun() ? 2 : 5;
}

std::vector<uint16_t> someTokens(int count, int vocabSize, int salt = 0) {
  std::vector<uint16_t> tokens(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    tokens[static_cast<size_t>(i)] = static_cast<uint16_t>((i * 7 + 3 + salt * 5) % vocabSize);
  }
  return tokens;
}

int argmaxOf(const std::vector<float>& logits) {
  return argmax_sequential(logits.data(), static_cast<int>(logits.size()));
}

// Top-1 minus top-2 of a row of logits.
double topTwoGap(const std::vector<float>& logits) {
  std::vector<float> sorted = logits;
  std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<float>());
  return static_cast<double>(sorted[0]) - static_cast<double>(sorted[1]);
}

// ---- prefill and decode steps against the CPU ----

void checkPrefillAndDecode(const ModelConfig& config, uint64_t seed, int promptLength, int steps, const char* what) {
  const ModelWeights weights = gputest::makeRandomWeights(config, seed);
  const CpuEngine cpu(weights);
  const std::vector<uint16_t> tokens = someTokens(promptLength + steps, config.vocabSize);
  const std::vector<uint16_t> prompt(tokens.begin(), tokens.begin() + promptLength);
  for (const GpuImpl impl : IMPLS) {
    GpuEngineOptions options;
    options.impl = impl;
    GpuEngine gpu(weights, options);
    const int slot = gpu.acquireSlot();
    KvCache cache = cpu.newCache();
    const std::vector<float> expectedPrefill = cpu.prefill(prompt, cache);
    const std::vector<float> prefillLogits = gpu.prefill(prompt, slot);
    EXPECT_TRUE(report((std::string(what) + " prefill " + nameOf(impl) + " n=" + std::to_string(promptLength)).c_str(),
                       maxError(prefillLogits, expectedPrefill)) <= LOGIT_TOLERANCE);
    EXPECT_EQ(gpu.slotLength(slot), promptLength);
    double worst = 0.0;
    for (int i = 0; i < steps; ++i) {
      const uint16_t token = tokens[static_cast<size_t>(promptLength + i)];
      const std::vector<float> expected = cpu.decodeStep(token, cache);
      const std::vector<float> got = gpu.decodeStep(token, slot);
      worst = std::max(worst, maxError(got, expected));
    }
    EXPECT_TRUE(report((std::string(what) + " decode " + nameOf(impl) + " steps=" + std::to_string(steps)).c_str(),
                       worst) <= LOGIT_TOLERANCE);
    EXPECT_EQ(gpu.slotLength(slot), promptLength + steps);
    gpu.releaseSlot(slot);
  }
}

}  // namespace

TEST(prefill_and_decode_steps_match_the_cpu_engine) {
  checkPrefillAndDecode(smallConfig(0, 24), 11, 5, REAL_GPU ? 10 : emulatedSteps(), "small");
}

TEST(prefill_and_decode_steps_match_the_cpu_engine_with_a_sliding_window) {
  checkPrefillAndDecode(smallConfig(4, 24), 12, 7, REAL_GPU ? 10 : emulatedSteps(), "small w=4");
}

TEST(a_single_token_prompt_and_a_prompt_that_fills_the_context_match_the_cpu_engine) {
  checkPrefillAndDecode(smallConfig(0, 12), 13, 1, 3, "one-token prompt");
  checkPrefillAndDecode(smallConfig(3, 12), 14, 12, 0, "full-context prompt");
}

TEST(a_wider_model_with_a_context_longer_than_one_attention_chunk_matches_the_cpu_engine) {
  if (!REAL_GPU) {
    return;  // the emulation would take many minutes
  }
  if (!bigSizes()) {
    checkPrefillAndDecode(mediumConfig(0), 23, 280, 4, "medium, keys past one attention chunk");  // short run for sanitizers
    return;
  }
  checkPrefillAndDecode(mediumConfig(0), 21, 40, 40, "medium");
  checkPrefillAndDecode(mediumConfig(37), 22, 150, 30, "medium w=37");
  checkPrefillAndDecode(mediumConfig(0), 23, 280, 15, "medium, keys past one attention chunk");
}

TEST(forward_returns_the_logits_of_every_position) {
  for (const int window : {0, 3}) {
    const ModelConfig config = smallConfig(window, 16);
    const ModelWeights weights = gputest::makeRandomWeights(config, 31);
    const CpuEngine cpu(weights);
    const std::vector<uint16_t> tokens = someTokens(9, config.vocabSize);
    const std::vector<float> expected = cpu.forward(tokens);
    const std::vector<float> expectedLast = cpu.forwardLastLogits(tokens);
    for (const GpuImpl impl : IMPLS) {
      GpuEngineOptions options;
      options.impl = impl;
      GpuEngine gpu(weights, options);
      EXPECT_TRUE(report((std::string("forward ") + nameOf(impl) + " w=" + std::to_string(window)).c_str(),
                         maxError(gpu.forward(tokens), expected)) <= LOGIT_TOLERANCE);
      EXPECT_TRUE(maxError(gpu.forwardLastLogits(tokens), expectedLast) <= LOGIT_TOLERANCE);
      // forward uses the engine's own slot: every request slot is still free
      EXPECT_EQ(gpu.freeSlots(), gpu.numSlots());
    }
  }
}

// ---- batched decode ----

namespace {

// Three requests with prompts of different lengths, advanced together; request 1 finishes early and its slot is
// reused by a new request, which joins in the middle (continuous batching). Every logits row is compared with the
// CPU engine running that request alone.
void checkBatchedDecode(int window) {
  const ModelConfig config = smallConfig(window, 24);
  const ModelWeights weights = gputest::makeRandomWeights(config, 41);
  const CpuEngine cpu(weights);
  for (const GpuImpl impl : IMPLS) {
    GpuEngineOptions options;
    options.impl = impl;
    options.maxBatch = 3;
    GpuEngine gpu(weights, options);
    struct Request {
      std::vector<uint16_t> prompt;
      KvCache cache;
      int slot = -1;
      int salt = 0;
    };
    std::vector<Request> requests(3);
    const int lengths[3] = {2, 6, 4};
    for (int r = 0; r < 3; ++r) {
      requests[static_cast<size_t>(r)].prompt = someTokens(lengths[r], config.vocabSize, r);
      requests[static_cast<size_t>(r)].cache = cpu.newCache();
      requests[static_cast<size_t>(r)].salt = r + 1;
      requests[static_cast<size_t>(r)].slot = gpu.acquireSlot();
      const std::vector<float> expected = cpu.prefill(requests[static_cast<size_t>(r)].prompt, requests[static_cast<size_t>(r)].cache);
      EXPECT_TRUE(maxError(gpu.prefill(requests[static_cast<size_t>(r)].prompt, requests[static_cast<size_t>(r)].slot),
                           expected) <= LOGIT_TOLERANCE);
    }
    double worst = 0.0;
    auto step = [&](const std::vector<int>& active, int stepNumber) {
      std::vector<int> slots;
      std::vector<uint16_t> tokens;
      for (const int r : active) {
        slots.push_back(requests[static_cast<size_t>(r)].slot);
        tokens.push_back(static_cast<uint16_t>((stepNumber * 11 + r * 3 + 1) % config.vocabSize));
      }
      std::vector<float> logits(active.size() * static_cast<size_t>(config.vocabSize));
      gpu.decodeBatch(slots.data(), tokens.data(), static_cast<int>(active.size()), logits.data());
      for (size_t i = 0; i < active.size(); ++i) {
        const std::vector<float> expected =
            cpu.decodeStep(tokens[i], requests[static_cast<size_t>(active[i])].cache);
        const std::vector<float> row(logits.begin() + static_cast<long>(i * config.vocabSize),
                                     logits.begin() + static_cast<long>((i + 1) * config.vocabSize));
        worst = std::max(worst, maxError(row, expected));
      }
    };
    // with TINYLLM_GPU_TEST_SMALL in the emulation: 2 + 2 + 1 steps instead of 6 + 6 + 2 (every shape is still there:
    // rows out of slot order, a slot that is reused, a batch of one)
    const int phase1 = !REAL_GPU && smallRun() ? 2 : 6;
    const int phase3 = !REAL_GPU && smallRun() ? 1 : 2;
    for (int s = 0; s < phase1; ++s) {
      step({2, 0, 1}, s);  // the order of the rows is not the order of the slots
    }
    // request 1 is done: its slot is released and a new request takes it
    gpu.releaseSlot(requests[1].slot);
    requests[1].prompt = someTokens(5, config.vocabSize, 9);
    requests[1].cache = cpu.newCache();
    requests[1].slot = gpu.acquireSlot();
    EXPECT_TRUE(maxError(gpu.prefill(requests[1].prompt, requests[1].slot), cpu.prefill(requests[1].prompt, requests[1].cache)) <=
                LOGIT_TOLERANCE);  // the new request must not see the history of the old one (P5 of the CPU engine)
    for (int s = phase1; s < 2 * phase1; ++s) {
      step({0, 1, 2}, s);
    }
    for (int s = 2 * phase1; s < 2 * phase1 + phase3; ++s) {
      step({1}, s);  // a batch of one
    }
    EXPECT_TRUE(report((std::string("batched decode ") + nameOf(impl) + " w=" + std::to_string(window)).c_str(), worst) <=
                LOGIT_TOLERANCE);
  }
}

}  // namespace

TEST(batched_decode_gives_each_request_what_it_would_get_alone) {
  checkBatchedDecode(0);
}

TEST(batched_decode_with_a_sliding_window_gives_each_request_what_it_would_get_alone) {
  checkBatchedDecode(3);
}

// ---- greedy generation ----

namespace {

// Applies the near-tie rule of the header comment; returns a description of the failure, or "" when it holds.
std::string checkGreedy(const ModelWeights& weights, GpuEngine& gpu, const std::vector<uint16_t>& prompt, int newTokens,
                        int* nearTies, bool teacherForced = true) {
  const CpuEngine cpu(weights);
  const std::vector<uint16_t> expected = cpu.generateGreedy(prompt, newTokens);
  // 1. teacher forcing along the CPU's sequence (skipped in the emulation, where every kernel launch costs milliseconds to
  // seconds: there the free run of check 2 is the greedy test)
  const int own = gpu.acquireSlot();
  KvCache cache = cpu.newCache();
  std::vector<float> cpuLogits = cpu.prefill(prompt, cache);
  std::vector<float> gpuLogits = gpu.prefill(prompt, own);
  std::string problem;
  for (int i = 0; teacherForced && i < static_cast<int>(expected.size()); ++i) {
    const double error = maxError(gpuLogits, cpuLogits);
    if (error > LOGIT_TOLERANCE) {
      problem = "step " + std::to_string(i) + ": logits differ by " + std::to_string(error);
      break;
    }
    if (argmaxOf(gpuLogits) != argmaxOf(cpuLogits)) {
      if (topTwoGap(cpuLogits) >= LOGIT_TOLERANCE) {
        problem = "step " + std::to_string(i) + ": a different token although the CPU's top-2 gap is " +
                  std::to_string(topTwoGap(cpuLogits));
        break;
      }
      ++*nearTies;
    }
    if (i + 1 == static_cast<int>(expected.size())) {
      break;
    }
    cpuLogits = cpu.decodeStep(expected[static_cast<size_t>(i)], cache);
    gpuLogits = gpu.decodeStep(expected[static_cast<size_t>(i)], own);
  }
  gpu.releaseSlot(own);
  if (!problem.empty()) {
    return problem;
  }
  // 2. free running
  const std::vector<uint16_t> got = gpu.generateGreedy(prompt, newTokens);
  if (got.size() != expected.size()) {
    return "generated " + std::to_string(got.size()) + " tokens instead of " + std::to_string(expected.size());
  }
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] != expected[i]) {
      std::vector<uint16_t> sequence = prompt;
      sequence.insert(sequence.end(), expected.begin(), expected.begin() + static_cast<long>(i));
      const std::vector<float> atStep = cpu.forwardLastLogits(sequence);
      if (topTwoGap(atStep) < LOGIT_TOLERANCE) {
        ++*nearTies;
        return "";  // a near tie: the texts may differ from here on
      }
      return "token " + std::to_string(i) + " differs (" + std::to_string(got[i]) + " instead of " +
             std::to_string(expected[i]) + ") and the CPU's top-2 gap there is " + std::to_string(topTwoGap(atStep));
    }
  }
  return "";
}

void checkGreedyFifty(ModelConfig config, uint64_t seed, int promptLength, const char* what) {
  if (!REAL_GPU) {
    config.numLayers = 1;  // the emulation pays per kernel launch: one layer keeps the 50 steps affordable
  }
  // 50 tokens on a GPU and in the plain emulation; 10 in the reduced run (the 50 are what --cuda checks)
  const int newTokens = !REAL_GPU && smallRun() ? 10 : 50;
  const ModelWeights weights = gputest::makeRandomWeights(config, seed);
  for (const GpuImpl impl : IMPLS) {
    GpuEngineOptions options;
    options.impl = impl;
    GpuEngine gpu(weights, options);
    int nearTies = 0;
    const std::string problem = checkGreedy(weights, gpu, someTokens(promptLength, config.vocabSize), newTokens, &nearTies, REAL_GPU);
    if (!problem.empty()) {
      std::fprintf(stderr, "    %s %s: %s\n", what, nameOf(impl), problem.c_str());
    }
    EXPECT_TRUE(problem.empty());
    std::printf("      %-58s near ties accepted: %d\n", (std::string(what) + " greedy " + std::to_string(newTokens) + " " + nameOf(impl)).c_str(),
                nearTies);
  }
}

}  // namespace

TEST(greedy_generation_of_50_tokens_equals_the_cpu_or_differs_at_a_near_tie) {
  checkGreedyFifty(smallConfig(0, 64), 51, 6, "small");
}

TEST(greedy_generation_of_50_tokens_with_a_sliding_window) {
  checkGreedyFifty(smallConfig(5, 64), 52, 6, "small w=5");
}

TEST(greedy_generation_of_50_tokens_wider_model_and_longer_context) {
  if (!bigSizes()) {
    return;
  }
  checkGreedyFifty(mediumConfig(0), 53, 30, "medium");
  checkGreedyFifty(mediumConfig(40), 54, 30, "medium w=40");
}

TEST(trained_model_greedy_and_logits_match_the_cpu_engine) {
  if (!bigSizes()) {
    return;
  }
  const std::string path = "export/trained/weights.bin";
  if (!std::ifstream(path).good()) {
    std::printf("      (export/trained/weights.bin not found: skipped)\n");
    return;
  }
  const ModelWeights weights = loadWeights(path);
  const CpuEngine cpu(weights);
  for (const GpuImpl impl : IMPLS) {
    GpuEngineOptions options;
    options.impl = impl;
    options.maxBatch = 4;
    GpuEngine gpu(weights, options);
    double worst = 0.0;
    int nearTies = 0;
    for (const int length : {1, 8, 32, 128}) {
      const std::vector<uint16_t> prompt = someTokens(length, weights.config.vocabSize, length);
      KvCache cache = cpu.newCache();
      const int slot = gpu.acquireSlot();
      worst = std::max(worst, maxError(gpu.prefill(prompt, slot), cpu.prefill(prompt, cache)));
      gpu.releaseSlot(slot);
      const std::string problem = checkGreedy(weights, gpu, prompt, 50, &nearTies);
      if (!problem.empty()) {
        std::fprintf(stderr, "    trained %s prompt %d: %s\n", nameOf(impl), length, problem.c_str());
      }
      EXPECT_TRUE(problem.empty());
    }
    EXPECT_TRUE(report((std::string("trained model prefill ") + nameOf(impl)).c_str(), worst) <= LOGIT_TOLERANCE);
    std::printf("      trained greedy 50 %-10s near ties accepted: %d\n", nameOf(impl), nearTies);
  }
}

// ---- errors, slots and memory ----

namespace {

template <class Function>
bool throwsInvalidArgument(Function function) {
  try {
    function();
  } catch (const std::invalid_argument&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

template <class Function>
bool throwsRuntimeError(Function function) {
  try {
    function();
  } catch (const std::runtime_error&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

}  // namespace

TEST(invalid_input_is_rejected) {
  const ModelConfig config = smallConfig(0, 8);
  const ModelWeights weights = gputest::makeRandomWeights(config, 61);
  GpuEngineOptions options;
  options.maxBatch = 2;
  GpuEngine gpu(weights, options);
  const int slot = gpu.acquireSlot();
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.prefill({}, slot); }));
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.prefill(someTokens(9, config.vocabSize), slot); }));         // > context
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.prefill({static_cast<uint16_t>(config.vocabSize)}, slot); }));  // token
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.prefill({1, 2}, 99); }));                                        // slot
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.decodeStep(static_cast<uint16_t>(config.vocabSize), slot); }));
  gpu.prefill({1, 2, 3}, slot);
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.prefill({1, 2}, slot); }));  // not empty
  EXPECT_EQ(gpu.slotLength(slot), 3);                                      // the failed calls changed nothing
  const int other = gpu.acquireSlot();
  uint16_t tokens[2] = {1, 2};
  int duplicated[2] = {slot, slot};
  std::vector<float> logits(2 * static_cast<size_t>(config.vocabSize));
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.decodeBatch(duplicated, tokens, 2, logits.data()); }));
  int three[3] = {slot, other, 0};
  uint16_t threeTokens[3] = {1, 2, 3};
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.decodeBatch(three, threeTokens, 3, logits.data()); }));  // > maxBatch
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.decodeBatch(three, threeTokens, 0, logits.data()); }));
  EXPECT_TRUE(throwsRuntimeError([&] { gpu.acquireSlot(); }));  // both slots are busy
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.releaseSlot(5); }));
  gpu.releaseSlot(other);
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.releaseSlot(other); }));  // twice
  int released[1] = {other};
  uint16_t one[1] = {1};
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.decodeBatch(released, one, 1, logits.data()); }));  // not acquired
  // a full cache
  const int full = gpu.acquireSlot();
  gpu.prefill(someTokens(8, config.vocabSize), full);
  EXPECT_TRUE(throwsRuntimeError([&] { gpu.decodeStep(1, full); }));
  EXPECT_EQ(gpu.slotLength(full), 8);
}

TEST(decode_batch_device_leaves_the_logits_of_decode_batch_on_the_device) {
  const ModelConfig config = smallConfig(0, 16);
  const ModelWeights weights = gputest::makeRandomWeights(config, 81);
  for (const GpuImpl impl : IMPLS) {
    GpuEngineOptions options;
    options.impl = impl;
    options.maxBatch = 2;
    options.numSlots = 4;
    GpuEngine viaHost(weights, options);
    GpuEngine viaDevice(weights, options);
    int hostSlots[2], deviceSlots[2];
    for (int i = 0; i < 2; ++i) {
      hostSlots[i] = viaHost.acquireSlot();
      deviceSlots[i] = viaDevice.acquireSlot();
      viaHost.prefill(someTokens(3 + i, config.vocabSize), hostSlots[i]);
      viaDevice.prefill(someTokens(3 + i, config.vocabSize), deviceSlots[i]);
    }
    const uint16_t tokens[2] = {7, 8};
    const size_t vocab = static_cast<size_t>(config.vocabSize);
    std::vector<float> want(2 * vocab), got(2 * vocab);
    viaHost.decodeBatch(hostSlots, tokens, 2, want.data());
    viaDevice.decodeBatchDevice(deviceSlots, tokens, 2);
    CHECK(cudaMemcpy(got.data(), viaDevice.deviceLogits(), got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(got == want);  // the same kernels in the same order: bit-identical
    EXPECT_EQ(viaDevice.slotLength(deviceSlots[0]), 4);  // the slots advanced like in decodeBatch
    EXPECT_EQ(viaDevice.slotLength(deviceSlots[1]), 5);
    EXPECT_TRUE(throwsInvalidArgument([&] { viaDevice.decodeBatchDevice(deviceSlots, tokens, 0); }));
    EXPECT_TRUE(throwsInvalidArgument([&] { viaDevice.decodeBatchDevice(nullptr, tokens, 2); }));
  }
}

TEST(a_reset_slot_behaves_like_a_new_one) {
  const ModelConfig config = smallConfig(0, 16);
  const ModelWeights weights = gputest::makeRandomWeights(config, 71);
  GpuEngine gpu(weights);
  const int slot = gpu.acquireSlot();
  const std::vector<uint16_t> prompt = someTokens(5, config.vocabSize);
  const std::vector<float> first = gpu.prefill(prompt, slot);
  gpu.decodeStep(4, slot);
  gpu.resetSlot(slot);
  EXPECT_EQ(gpu.slotLength(slot), 0);
  EXPECT_TRUE(maxError(gpu.prefill(prompt, slot), first) == 0.0);  // the same kernels on the same data: identical
}

TEST(memory_of_the_kv_pool_follows_the_formula_of_the_cpu_cache) {
  const ModelConfig config = smallConfig(0, 24);
  const ModelWeights weights = gputest::makeRandomWeights(config, 81);
  GpuEngineOptions options;
  options.maxBatch = 3;
  options.numSlots = 5;
  options.capacity = 20;  // less than the context
  GpuEngine gpu(weights, options);
  EXPECT_EQ(gpu.kvBytesPerSlot(), kvCacheBytes(config, 20));
  EXPECT_EQ(gpu.kvPoolBytes(), kvCacheBytes(config, 20) * 6);  // five slots and the engine's own
  EXPECT_EQ(gpu.numSlots(), 5);
  EXPECT_EQ(gpu.weightsBytes() >= countParameters(config) * sizeof(float), true);
  EXPECT_TRUE(gpu.weightsUploadMs() >= 0.0);
  const int slot = gpu.acquireSlot();
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.prefill(someTokens(21, config.vocabSize), slot); }));  // > capacity
  EXPECT_TRUE(throwsInvalidArgument([&] {
    GpuEngineOptions bad;
    bad.capacity = 25;  // more than the context
    GpuEngine engine(weights, bad);
  }));
  EXPECT_TRUE(throwsInvalidArgument([&] {
    GpuEngineOptions bad;
    bad.maxBatch = 0;
    GpuEngine engine(weights, bad);
  }));
}

#ifdef __CUDACC__
// P30: a failed cudaMalloc leaves its error pending, and the check after the next kernel launch reported it as if the launch
// had failed.
TEST(an_engine_that_does_not_fit_in_the_device_fails_cleanly_and_the_next_one_works) {
  if (!bigSizes()) {
    return;  // compute-sanitizer reports the deliberate cudaMalloc failure as an error (TINYLLM_GPU_TEST_SMALL is its mode)
  }
  const ModelWeights weights = gputest::makeRandomWeights(mediumConfig(0), 95);
  GpuEngineOptions huge;
  huge.numSlots = 100000;  // 100000 slots of 0.46 MB each: far more than any device has
  EXPECT_TRUE(throwsRuntimeError([&] { GpuEngine engine(weights, huge); }));
  GpuEngine engine(weights);
  const int slot = engine.acquireSlot();
  EXPECT_TRUE(engine.prefill({1, 2, 3}, slot).size() == static_cast<size_t>(weights.config.vocabSize));
}
#endif

#ifdef __CUDACC__
TEST(a_decode_step_does_not_allocate_device_memory) {
  const ModelConfig config = smallConfig(0, 32);
  const ModelWeights weights = gputest::makeRandomWeights(config, 91);
  for (const GpuImpl impl : IMPLS) {
    GpuEngineOptions options;
    options.impl = impl;
    options.maxBatch = 4;
    GpuEngine gpu(weights, options);
    const int a = gpu.acquireSlot();
    const int b = gpu.acquireSlot();
    gpu.prefill({1, 2, 3}, a);
    gpu.prefill({4, 5}, b);
    int slots[2] = {a, b};
    uint16_t tokens[2] = {7, 8};
    std::vector<float> logits(2 * static_cast<size_t>(config.vocabSize));
    gpu.decodeBatch(slots, tokens, 2, logits.data());  // warm-up
    size_t freeBefore = 0, freeAfter = 0, total = 0;
    CHECK(cudaMemGetInfo(&freeBefore, &total));
    for (int i = 0; i < 10; ++i) {
      gpu.decodeBatch(slots, tokens, 2, logits.data());
    }
    CHECK(cudaMemGetInfo(&freeAfter, &total));
    // the workspace is several KB: any allocation per step would show as 10 times that, in whole pages of 2 MB at least
    EXPECT_EQ(freeBefore, freeAfter);
  }
}
#endif

int main() {
  std::printf("backend: %s\n", CUDA_BACKEND);
  return RUN_ALL_TESTS();
}
