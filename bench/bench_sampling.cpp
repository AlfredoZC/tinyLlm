// Scenario S5, CPU-seq: top-p sampling (p = 0.9) over a batch of rows of 1024 logits, batch 1 and 64.
// One run = pick one token for every row of the batch (softmax, sort, cumulative sum, cut at p, draw).
//
//   bench_sampling [--runs 10] [--warmup 3] [--csv results/ours/cpu_seq/sampling.csv]
//                  [--probe 1] [--case-runs sampling:64=5]
//
// Case keys: sampling:<batch>.

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "bench_common.h"
#include "sampling/sampler.h"

namespace {

using tinyllm::bench::CommonOptions;
using tinyllm::bench::ResultTable;
using tinyllm::bench::Stats;

constexpr int VOCAB_SIZE = 1024;
constexpr float TOP_P = 0.9f;
const char* const IMPLEMENTATION = "cpu-seq";

[[noreturn]] void printUsageAndExit() {
  std::fprintf(stderr,
               "usage: bench_sampling [--runs N] [--warmup N] [--csv PATH] [--probe 0|1] [--case-runs key=N,...]\n");
  std::exit(2);
}

}  // namespace

int main(int argumentCount, char** arguments) {
  try {
    CommonOptions options;
    for (int index = 1; index < argumentCount; index += 2) {
      if (index + 1 >= argumentCount ||
          !tinyllm::bench::parseCommonOption(arguments[index], arguments[index + 1], options)) {
        printUsageAndExit();
      }
    }

    tinyllm::SamplingParams params;
    params.temperature = 1.0f;
    params.topP = TOP_P;
    params.seed = 1;
    tinyllm::Sampler sampler(params);

    ResultTable table;
    for (const int batch : {1, 64}) {
      // Logits drawn from a normal distribution, like torch.randn in the PyTorch baseline.
      std::mt19937 generator(12345);
      std::normal_distribution<float> normal(0.0f, 1.0f);
      std::vector<float> logits(static_cast<size_t>(batch) * VOCAB_SIZE);
      for (float& value : logits) {
        value = normal(generator);
      }
      std::vector<int> tokens(static_cast<size_t>(batch));

      const Stats stats = tinyllm::bench::measureCase("sampling:" + std::to_string(batch), options, [] {}, [&] {
        sampler.sampleBatch(logits.data(), batch, VOCAB_SIZE, tokens.data());
      });
      if (!options.probe) {
        table.add("S5", "top-p 0.9, vocab 1024, batch " + std::to_string(batch), IMPLEMENTATION, stats, "ms");
      }
    }
    table.appendToCsv(options.csvPath);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
