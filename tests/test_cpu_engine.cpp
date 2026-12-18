// CPU engine tests.
//  1. Self-consistency with random weights built here (always run): the cache paths (prefill,
//     decode step, greedy generation) must give the same logits as the forward pass without cache.
//  2. Comparison with PyTorch (runs when the export files exist, see scripts/export_references.sh;
//     with TINYLLM_REQUIRE_REFERENCES=1 a missing export fails the test, and when every comparison is
//     skipped the test exits with code 77 so CTest reports it as skipped):
//     for every reference prompt, the logits of the last position and the greedy tokens.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/cpu_engine.h"
#include "model/weights.h"
#include "test_framework.h"

using namespace tinyllm;

// Counts the allocations of the whole program while `countingAllocations` is set, to check that a decode step reuses
// its work buffers (D111). Only the plain operator new is replaced; everything it allocates comes from malloc.
namespace {
std::atomic<bool> countingAllocations{false};
std::atomic<long> allocationCount{0};
}  // namespace

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
void* operator new(std::size_t size) {
  if (countingAllocations.load(std::memory_order_relaxed)) {
    allocationCount.fetch_add(1, std::memory_order_relaxed);
  }
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) {
    return pointer;
  }
  throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept {
  std::free(pointer);
}
void operator delete(void* pointer, std::size_t) noexcept {
  std::free(pointer);
}
#pragma GCC diagnostic pop

namespace {

// ---- random weights built in the test ----

// Small deterministic generator (SplitMix64, as in the course programs).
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

void fillRandom(std::vector<float>& tensor, size_t count, SplitMix64& rng, float range) {
  tensor.resize(count);
  for (float& value : tensor) {
    value = rng.uniform(-range, range);
  }
}

ModelWeights makeRandomWeights(const ModelConfig& config, uint64_t seed) {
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

ModelConfig smallConfig(int window) {
  ModelConfig config;
  config.vocabSize = 37;
  config.dModel = 12;
  config.numLayers = 2;
  config.numHeads = 3;  // head_dim 4
  config.context = 12;
  config.convWidth = 3;
  config.window = window;
  return config;
}

std::vector<uint16_t> someTokens(int count, int vocabSize) {
  std::vector<uint16_t> tokens(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    tokens[static_cast<size_t>(i)] = static_cast<uint16_t>((i * 7 + 3) % vocabSize);
  }
  return tokens;
}

float maxAbsDifference(const std::vector<float>& a, const std::vector<float>& b) {
  float worst = 0.0f;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]));
  }
  return worst;
}

// The cache path must equal the forward pass; the only difference is the order of some sums, which
// the shared code makes identical, so the tolerance is tight.
constexpr float SELF_CONSISTENCY_TOLERANCE = 1e-4f;

void checkCachePathsMatchForward(int window) {
  const ModelConfig config = smallConfig(window);
  const ModelWeights weights = makeRandomWeights(config, 11);
  const CpuEngine engine(weights);
  const std::vector<uint16_t> tokens = someTokens(config.context, config.vocabSize);
  const size_t vocab = static_cast<size_t>(config.vocabSize);

  const std::vector<float> all = engine.forward(tokens);
  EXPECT_EQ(all.size(), tokens.size() * vocab);

  // prefill of the first 5 tokens, then one decode step per remaining token
  const int promptLength = 5;
  KvCache cache = engine.newCache();
  const std::vector<uint16_t> prompt(tokens.begin(), tokens.begin() + promptLength);
  std::vector<float> logits = engine.prefill(prompt, cache);
  EXPECT_EQ(cache.length, promptLength);
  EXPECT_TRUE(maxAbsDifference(logits, {all.begin() + (promptLength - 1) * vocab, all.begin() + promptLength * vocab}) <
              SELF_CONSISTENCY_TOLERANCE);
  for (int position = promptLength; position < config.context; ++position) {
    logits = engine.decodeStep(tokens[static_cast<size_t>(position)], cache);
    const std::vector<float> expected(all.begin() + position * vocab, all.begin() + (position + 1) * vocab);
    EXPECT_TRUE(maxAbsDifference(logits, expected) < SELF_CONSISTENCY_TOLERANCE);
  }
  EXPECT_EQ(cache.length, config.context);
}

}  // namespace

TEST(prefill_then_decode_equals_forward_without_cache) {
  checkCachePathsMatchForward(0);
}

TEST(prefill_then_decode_equals_forward_with_a_sliding_window) {
  checkCachePathsMatchForward(3);
}

TEST(prefill_of_a_single_token_equals_forward_of_that_token) {
  const ModelWeights weights = makeRandomWeights(smallConfig(0), 5);
  const CpuEngine engine(weights);
  const std::vector<uint16_t> one = {9};
  KvCache cache = engine.newCache();
  EXPECT_TRUE(maxAbsDifference(engine.prefill(one, cache), engine.forward(one)) < SELF_CONSISTENCY_TOLERANCE);
}

TEST(forward_last_logits_is_the_last_row_of_forward) {
  const ModelConfig config = smallConfig(0);
  const ModelWeights weights = makeRandomWeights(config, 5);
  const CpuEngine engine(weights);
  const std::vector<uint16_t> tokens = someTokens(7, config.vocabSize);
  const std::vector<float> all = engine.forward(tokens);
  const std::vector<float> last = engine.forwardLastLogits(tokens);
  const size_t vocab = static_cast<size_t>(config.vocabSize);
  EXPECT_TRUE(maxAbsDifference(last, {all.begin() + 6 * vocab, all.end()}) == 0.0f);
}

TEST(the_window_changes_only_the_positions_that_reach_beyond_it) {
  const ModelConfig full = smallConfig(0);
  const ModelConfig windowed = smallConfig(2);
  const ModelWeights fullWeights = makeRandomWeights(full, 5);
  ModelWeights windowedWeights = fullWeights;
  windowedWeights.config = windowed;
  const std::vector<uint16_t> tokens = someTokens(6, full.vocabSize);
  const std::vector<float> a = CpuEngine(fullWeights).forward(tokens);
  const std::vector<float> b = CpuEngine(windowedWeights).forward(tokens);
  const size_t vocab = static_cast<size_t>(full.vocabSize);
  // positions 0 and 1 see at most 2 tokens: identical; position 2 loses token 0: different
  EXPECT_TRUE(maxAbsDifference({a.begin(), a.begin() + 2 * vocab}, {b.begin(), b.begin() + 2 * vocab}) == 0.0f);
  EXPECT_TRUE(maxAbsDifference({a.begin() + 2 * vocab, a.begin() + 3 * vocab}, {b.begin() + 2 * vocab, b.begin() + 3 * vocab}) > 1e-3f);
}

TEST(greedy_generation_with_cache_equals_greedy_without_cache) {
  const ModelConfig config = smallConfig(0);
  const ModelWeights weights = makeRandomWeights(config, 21);
  const CpuEngine engine(weights);
  std::vector<uint16_t> sequence = someTokens(4, config.vocabSize);
  const std::vector<uint16_t> generated = engine.generateGreedy(sequence, 6);
  EXPECT_EQ(generated.size(), static_cast<size_t>(6));
  // without cache: run the whole sequence again for every new token
  for (size_t i = 0; i < generated.size(); ++i) {
    const std::vector<float> logits = engine.forwardLastLogits(sequence);
    const int best = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    EXPECT_EQ(static_cast<int>(generated[i]), best);
    sequence.push_back(generated[i]);
  }
}

TEST(greedy_generation_stops_when_the_context_is_full) {
  const ModelConfig config = smallConfig(0);
  const ModelWeights weights = makeRandomWeights(config, 21);
  const CpuEngine engine(weights);
  // prompt of context - 1 tokens: one token fits for free, one more decode step, then the cache is full
  const std::vector<uint16_t> prompt = someTokens(config.context - 1, config.vocabSize);
  EXPECT_EQ(engine.generateGreedy(prompt, 10).size(), static_cast<size_t>(2));
  // prompt of exactly the context: only the token predicted by the prefill
  EXPECT_EQ(engine.generateGreedy(someTokens(config.context, config.vocabSize), 10).size(), static_cast<size_t>(1));
  EXPECT_EQ(engine.generateGreedy(prompt, 0).size(), static_cast<size_t>(0));
}

TEST(invalid_inputs_are_rejected) {
  const ModelConfig config = smallConfig(0);
  const ModelWeights weights = makeRandomWeights(config, 21);
  const CpuEngine engine(weights);
  KvCache cache = engine.newCache();

  bool threw = false;
  try {
    engine.prefill({}, cache);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);

  threw = false;
  try {
    engine.forward(someTokens(config.context + 1, config.vocabSize));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);

  threw = false;
  try {
    engine.forward({static_cast<uint16_t>(config.vocabSize)});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);

  // the prefill needs an empty cache
  engine.prefill({1, 2}, cache);
  threw = false;
  try {
    engine.prefill({1, 2}, cache);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);

  // decode into a full cache
  KvCache full = engine.newCache();
  engine.prefill(someTokens(config.context, config.vocabSize), full);
  threw = false;
  try {
    engine.decodeStep(1, full);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

TEST(a_reset_cache_gives_the_same_prefill_as_a_new_cache) {
  const ModelConfig config = smallConfig(0);
  const ModelWeights weights = makeRandomWeights(config, 31);
  const CpuEngine engine(weights);
  const std::vector<uint16_t> promptA = someTokens(9, config.vocabSize);
  const std::vector<uint16_t> promptB = {5, 1, 20, 8, 3};

  KvCache fresh = engine.newCache();
  const std::vector<float> expected = engine.prefill(promptB, fresh);

  KvCache reused = engine.newCache();
  engine.prefill(promptA, reused);
  reused.reset();
  EXPECT_EQ(reused.length, 0);
  // exact equality: the same arithmetic on the same inputs
  EXPECT_TRUE(engine.prefill(promptB, reused) == expected);
  EXPECT_TRUE(reused.convHistory == fresh.convHistory);
}

TEST(prefill_ignores_the_convolution_history_left_by_a_previous_request) {
  // Setting length = 0 by hand (without reset) must not let the previous request's convolution
  // history reach the new one: prefill starts the sequence, so its history is zero.
  const ModelConfig config = smallConfig(0);
  const ModelWeights weights = makeRandomWeights(config, 31);
  const CpuEngine engine(weights);
  const std::vector<uint16_t> promptB = {5, 1, 20, 8, 3};

  KvCache fresh = engine.newCache();
  const std::vector<float> expected = engine.prefill(promptB, fresh);

  KvCache reused = engine.newCache();
  engine.prefill(someTokens(9, config.vocabSize), reused);
  reused.length = 0;
  EXPECT_TRUE(engine.prefill(promptB, reused) == expected);
}

TEST(kv_cache_memory_follows_the_formula) {
  const ModelConfig initial;  // vocab 1024, d_model 256, 6 layers, 4 heads, context 256, conv 4
  // 2 (K and V) * 6 layers * 256 positions * 256 numbers * 4 bytes = 3 MiB
  EXPECT_EQ(kvCacheBytes(initial, 256), static_cast<size_t>(3145728));

  const ModelConfig small = smallConfig(0);
  const ModelWeights weights = makeRandomWeights(small, 1);
  const CpuEngine engine(weights);
  const KvCache cache = engine.newCache();
  EXPECT_EQ(kvCacheBytes(small, small.context), static_cast<size_t>(2 * 2 * 12 * 12 * 4));
  // plus the history: 2 layers * (3 - 1) rows * 12 numbers * 4 bytes
  EXPECT_EQ(cache.sizeInBytes(), kvCacheBytes(small, small.context) + static_cast<size_t>(2 * 2 * 12 * 4));
}

// ---- multithreaded engine (CPU-mt) against the sequential one ----

// With a pool, the linears and the unembed are split by outputs and every output is still computed by
// the sequential code in the same order, so the logits must be EQUAL (==), not close. The small model
// has outputs that do not divide among the threads (12, 36, 48, 37) and fewer outputs than 16 threads
// in some products, so every strip shape is exercised.
void checkParallelEngineEqualsSequential(int window) {
  const ModelConfig config = smallConfig(window);
  const ModelWeights weights = makeRandomWeights(config, 31);
  const CpuEngine sequential(weights);
  const std::vector<uint16_t> tokens = someTokens(config.context, config.vocabSize);
  const std::vector<float> expectedAll = sequential.forward(tokens);
  KvCache expectedCache = sequential.newCache();
  std::vector<std::vector<float>> expectedSteps = {
      sequential.prefill({tokens.begin(), tokens.begin() + 5}, expectedCache)};
  for (int position = 5; position < config.context; ++position) {
    expectedSteps.push_back(sequential.decodeStep(tokens[static_cast<size_t>(position)], expectedCache));
  }
  const std::vector<uint16_t> expectedGreedy = sequential.generateGreedy(someTokens(3, config.vocabSize), 8);

  // The first pass keeps the default limit (tiny model: attention stays sequential, the rest is parallel);
  // the second sends the attention through the pool too, split by (row, head).
  for (const size_t threads : {1, 2, 3, 8, 16}) for (const bool parallelAttention : {false, true}) {
    ThreadPool pool(threads);
    CpuEngine parallel(weights, &pool);
    if (parallelAttention) {
      parallel.setParallelAttentionMinWork(0.0);
      parallel.setMinStripWork(1);  // and the finest split of the products too
    }
    EXPECT_EQ(parallel.threads(), threads);
    EXPECT_TRUE(parallel.forward(tokens) == expectedAll);

    KvCache cache = parallel.newCache();
    EXPECT_TRUE(parallel.prefill({tokens.begin(), tokens.begin() + 5}, cache) == expectedSteps[0]);
    for (int position = 5; position < config.context; ++position) {
      EXPECT_TRUE(parallel.decodeStep(tokens[static_cast<size_t>(position)], cache) ==
                  expectedSteps[static_cast<size_t>(position - 4)]);
    }
    // The cache itself (K, V and the convolution history) must match too, not only the logits.
    EXPECT_TRUE(cache.keys == expectedCache.keys);
    EXPECT_TRUE(cache.values == expectedCache.values);
    EXPECT_TRUE(cache.convHistory == expectedCache.convHistory);

    EXPECT_TRUE(parallel.generateGreedy(someTokens(3, config.vocabSize), 8) == expectedGreedy);
  }
}

TEST(parallel_engine_gives_the_same_logits_as_the_sequential_one) {
  checkParallelEngineEqualsSequential(0);
}

TEST(parallel_engine_gives_the_same_logits_with_a_sliding_window) {
  checkParallelEngineEqualsSequential(3);
}

TEST(sequential_engine_reports_one_thread) {
  const ModelWeights weights = makeRandomWeights(smallConfig(0), 1);
  EXPECT_EQ(CpuEngine(weights).threads(), static_cast<size_t>(1));
}

TEST(a_decode_step_of_the_sequential_engine_allocates_only_the_logits_it_returns) {
  const ModelConfig config = smallConfig(0);
  const ModelWeights weights = makeRandomWeights(config, 41);
  const CpuEngine engine(weights);
  const std::vector<uint16_t> tokens = someTokens(config.context, config.vocabSize);
  KvCache cache = engine.newCache();
  engine.prefill({tokens.begin(), tokens.begin() + 5}, cache);
  engine.decodeStep(tokens[5], cache);  // the first steps may reserve the work buffers
  const int steps = config.context - cache.length;
  allocationCount = 0;
  countingAllocations = true;
  for (int i = 0; i < steps; ++i) {
    engine.decodeStep(tokens[static_cast<size_t>(cache.length)], cache);
  }
  countingAllocations = false;
  // one allocation per step: the vector of logits that decodeStep returns by value
  EXPECT_EQ(allocationCount.load(), static_cast<long>(steps));
}

TEST(a_second_prefill_of_the_same_length_allocates_only_the_logits_it_returns) {
  const ModelConfig config = smallConfig(0);
  const ModelWeights weights = makeRandomWeights(config, 42);
  const CpuEngine engine(weights);
  const std::vector<uint16_t> prompt = someTokens(6, config.vocabSize);
  KvCache cache = engine.newCache();
  engine.prefill(prompt, cache);
  cache.reset();
  allocationCount = 0;
  countingAllocations = true;
  engine.prefill(prompt, cache);
  countingAllocations = false;
  EXPECT_EQ(allocationCount.load(), 1L);
}

// ---- comparison with PyTorch ----

namespace {

// reference.txt, written by scripts/reference_to_text.py from reference.json:
//   line "config vocab d_model layers heads context conv_width window"
//   line "entries N"
//   then for each entry: "prompt n id...", "logits n value...", "greedy n id..."
struct ReferenceEntry {
  std::vector<uint16_t> prompt;
  std::vector<float> lastLogits;
  std::vector<uint16_t> greedy;
};

struct Reference {
  ModelConfig config;
  std::vector<ReferenceEntry> entries;
};

// Reads one value and stops at the first bad read: a truncated or hand-edited file would otherwise
// leave zeros in the logits and fail much later with a confusing number.
template <typename Value>
void readValue(std::ifstream& input, Value& value, const std::string& path, const char* what) {
  if (!(input >> value)) {
    throw std::runtime_error(path + ": cannot read " + what);
  }
}

Reference readReference(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open " + path);
  }
  Reference reference;
  std::string word;
  ModelConfig& c = reference.config;
  size_t numEntries = 0;
  readValue(input, word, path, "the config line");
  if (word != "config") {
    throw std::runtime_error(path + ": expected 'config'");
  }
  for (int* field : {&c.vocabSize, &c.dModel, &c.numLayers, &c.numHeads, &c.context, &c.convWidth, &c.window}) {
    readValue(input, *field, path, "the config numbers");
  }
  readValue(input, word, path, "the entries line");
  readValue(input, numEntries, path, "the number of entries");
  for (size_t i = 0; i < numEntries; ++i) {
    ReferenceEntry entry;
    size_t count = 0;
    readValue(input, word, path, "a prompt line");
    readValue(input, count, path, "a prompt length");
    for (size_t k = 0; k < count; ++k) {
      unsigned int id = 0;
      readValue(input, id, path, "a prompt token");
      entry.prompt.push_back(static_cast<uint16_t>(id));
    }
    readValue(input, word, path, "a logits line");
    readValue(input, count, path, "a logits count");
    for (size_t k = 0; k < count; ++k) {
      float value = 0.0f;
      readValue(input, value, path, "a logit");
      entry.lastLogits.push_back(value);
    }
    readValue(input, word, path, "a greedy line");
    readValue(input, count, path, "a greedy count");
    for (size_t k = 0; k < count; ++k) {
      unsigned int id = 0;
      readValue(input, id, path, "a greedy token");
      entry.greedy.push_back(static_cast<uint16_t>(id));
    }
    reference.entries.push_back(entry);
  }
  return reference;
}

// Declared tolerance (see docs/decisiones.md, D14): FP32 sums in a different order than PyTorch.
constexpr float MAX_ABS_TOLERANCE = 1e-3f;
// The relative error divides by max(|reference|, RELATIVE_FLOOR) so that logits near zero do not
// inflate it; it is reported, and checked against the same kind of bound.
constexpr float RELATIVE_FLOOR = 1.0f;
constexpr float MAX_REL_TOLERANCE = 1e-3f;

// How many PyTorch comparisons ran and how many were skipped because the export is missing. With
// TINYLLM_REQUIRE_REFERENCES=1 a missing export is a failure instead, so that a machine that never
// ran the comparison cannot report a green test.
int comparisonsRun = 0;
int comparisonsSkipped = 0;

bool referencesAreRequired() {
  const char* value = std::getenv("TINYLLM_REQUIRE_REFERENCES");
  return value != nullptr && std::string(value) == "1";
}

// Limits for a large model: only short prompts and a few greedy tokens, so the test stays cheap.
constexpr size_t NO_LIMIT = static_cast<size_t>(-1);

// Exit code CTest reads as "skipped" (SKIP_RETURN_CODE in CMakeLists.txt).
constexpr int SKIPPED_EXIT_CODE = 77;

void compareWithPyTorch(const std::string& directory, size_t maxPromptLength = NO_LIMIT,
                        size_t maxGreedyTokens = NO_LIMIT) {
  const std::string weightsPath = directory + "/weights.bin";
  const std::string referencePath = directory + "/reference.txt";
  if (!std::filesystem::exists(weightsPath) || !std::filesystem::exists(referencePath)) {
    if (referencesAreRequired()) {
      std::printf("%s: %s or %s not found and TINYLLM_REQUIRE_REFERENCES=1 (run scripts/export_references.sh)\n",
                  directory.c_str(), weightsPath.c_str(), referencePath.c_str());
      EXPECT_TRUE(false);
      return;
    }
    ++comparisonsSkipped;
    std::printf("SKIPPED %s: %s or %s not found (run scripts/export_references.sh)\n", directory.c_str(),
                weightsPath.c_str(), referencePath.c_str());
    return;
  }
  // reference.txt is generated from reference.json; an older one would belong to other weights.
  const std::string jsonPath = directory + "/reference.json";
  if (std::filesystem::exists(jsonPath) &&
      std::filesystem::last_write_time(referencePath) < std::filesystem::last_write_time(jsonPath)) {
    std::printf("%s is older than %s: run python scripts/reference_to_text.py %s\n", referencePath.c_str(),
                jsonPath.c_str(), directory.c_str());
    EXPECT_TRUE(false);
    return;
  }
  const ModelWeights weights = loadWeights(weightsPath);
  const Reference reference = readReference(referencePath);
  EXPECT_EQ(reference.config.dModel, weights.config.dModel);
  EXPECT_EQ(reference.config.window, weights.config.window);
  const CpuEngine engine(weights);
  ++comparisonsRun;

  std::printf("%s (d_model %d, %d layers, %d heads, context %d, window %d)\n", directory.c_str(),
              weights.config.dModel, weights.config.numLayers, weights.config.numHeads, weights.config.context,
              weights.config.window);
  std::printf("  prompt_len   max_abs_err   max_rel_err   greedy_tokens   match\n");
  size_t entriesCompared = 0;
  for (const ReferenceEntry& entry : reference.entries) {
    if (entry.prompt.size() > maxPromptLength) {
      continue;
    }
    ++entriesCompared;
    const std::vector<float> forwardLogits = engine.forwardLastLogits(entry.prompt);
    KvCache cache = engine.newCache();
    const std::vector<float> prefillLogits = engine.prefill(entry.prompt, cache);
    EXPECT_EQ(forwardLogits.size(), entry.lastLogits.size());

    float maxAbs = 0.0f;
    float maxRel = 0.0f;
    for (size_t i = 0; i < entry.lastLogits.size(); ++i) {
      const float difference = std::fabs(prefillLogits[i] - entry.lastLogits[i]);
      maxAbs = std::max(maxAbs, difference);
      maxRel = std::max(maxRel, difference / std::max(std::fabs(entry.lastLogits[i]), RELATIVE_FLOOR));
    }
    const float forwardAbs = maxAbsDifference(forwardLogits, entry.lastLogits);
    const size_t greedyCount = std::min(entry.greedy.size(), maxGreedyTokens);
    const std::vector<uint16_t> greedy = engine.generateGreedy(entry.prompt, static_cast<int>(greedyCount));
    const bool greedyMatches = greedy == std::vector<uint16_t>(entry.greedy.begin(), entry.greedy.begin() + static_cast<long>(greedyCount));
    std::printf("  %10zu   %11.3e   %11.3e   %13zu   %s\n", entry.prompt.size(), static_cast<double>(maxAbs),
                static_cast<double>(maxRel), greedyCount, greedyMatches ? "identical" : "DIFFERENT");
    EXPECT_TRUE(maxAbs <= MAX_ABS_TOLERANCE);
    EXPECT_TRUE(maxRel <= MAX_REL_TOLERANCE);
    EXPECT_TRUE(forwardAbs <= MAX_ABS_TOLERANCE);
    EXPECT_TRUE(greedyMatches);
  }
  EXPECT_TRUE(entriesCompared > 0);  // the limits must leave at least one prompt to compare
}

}  // namespace

TEST(matches_pytorch_on_the_small_random_model) {
  compareWithPyTorch("export/tiny_full");
}

TEST(matches_pytorch_on_a_random_model_with_spread_out_attention_scores) {
  compareWithPyTorch("export/tiny_peaky");
}

TEST(matches_pytorch_on_the_small_random_model_with_a_window) {
  compareWithPyTorch("export/tiny_window");
}

TEST(matches_pytorch_on_an_odd_shaped_random_model) {
  compareWithPyTorch("export/tiny_odd");
}

TEST(matches_pytorch_on_the_trained_model) {
  compareWithPyTorch("export/trained");
}

TEST(matches_pytorch_on_the_large_windowed_model_with_short_prompts) {
  // d_model 1024, 12 layers, window 128, context 2048: the shape of the benchmarks, kept cheap by
  // using the short prompts and four greedy tokens.
  compareWithPyTorch("export/scale_1024x12_w128", 32, 4);
}

int main() {
  const int status = RUN_ALL_TESTS();
  if (status != 0) {
    return status;
  }
  // Every PyTorch comparison was skipped (no exports): ctest shows the test as skipped, not passed.
  if (comparisonsRun == 0 && comparisonsSkipped > 0) {
    std::printf("all %d PyTorch comparisons were SKIPPED (exports missing): exit code %d\n", comparisonsSkipped,
                SKIPPED_EXIT_CODE);
    return SKIPPED_EXIT_CODE;
  }
  return 0;
}
