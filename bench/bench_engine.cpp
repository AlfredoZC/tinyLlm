// Scenarios S1, S2 and S3, CPU-seq and CPU-mt: time of the CPU engine on one exported model, sequential or
// with a pool of --threads workers.
//
//   bench_engine --export export/scale_1024x12 [--only prefill,decode,sampled,nokv] [--lengths 32,128,512,2048]
//                [--val data/val.bin] [--runs 10] [--warmup 3] [--csv results/ours/cpu_seq/engine.csv]
//                [--probe 1] [--case-runs prefill:2048=3,...] [--threads 1]
//
// --threads 1 (default) is the sequential engine without a pool, the CPU-seq baseline (mode "cpu-seq");
// N > 1 builds a pool of N workers and the multithreaded engine (mode "cpu-mt-N"). The CSV records N in
// its `threads` column. The result of both engines is bit-identical; only the time changes.
//
// Parts (--only, default prefill,decode,sampled; nokv is slow, so it must be asked for):
//   prefill  time to first token: one prefill of a prompt of L tokens (no sampling), L = 32, 128, 512, 2048
//            capped by the context of the model.
//   decode   ms per token with the KV cache: the cache holds L - 1 positions (filled by an untimed prefill)
//            and one decode step at position L - 1 is timed. No sampling.
//   sampled  the same decode step plus top-p 0.9 sampling of the next token (scenarios S1 and S2). Lengths:
//            32 and 256 on export/trained, 2048 on export/scale_1024x12 (override with --lengths).
//   nokv     ms per token WITHOUT a KV cache: the whole sequence of L tokens goes through the model again to
//            get the logits of the last position (CpuEngine::forwardLastLogits). Costs a full prefill per token.
//
// Case keys for --case-runs and the probe: <part>:<L>, for example prefill:512 or nokv:128.
//
// Prompts are real tokens from data/val.bin (the first L tokens). The time of a forward pass does not depend
// on which token ids go in, so this only makes the runs match what generate prints; if the model has a smaller
// vocabulary than the tokens of val.bin (the tiny test models), the ids are taken modulo the vocabulary.
//
// Batch 16 of S2 needs batched decode, which the engine does not have yet: it is reported as pending.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "bench_common.h"
#include "model/cpu_engine.h"
#include "model/weights.h"
#include "sampling/sampler.h"
#include "tokenizer/bpe_tokenizer.h"

namespace {

using tinyllm::bench::CommonOptions;
using tinyllm::bench::ResultTable;
using tinyllm::bench::Stats;

const float TOP_P = 0.9f;

struct Options {
  CommonOptions common;
  std::string exportDir = "export/trained";
  std::string valPath = "data/val.bin";
  std::string only = "prefill,decode,sampled";
  std::string lengths;  // empty: the default list of each part
  int threads = 1;      // 1: sequential engine without a pool
};

[[noreturn]] void printUsageAndExit() {
  std::fprintf(stderr,
               "usage: bench_engine [--export DIR] [--only prefill,decode,sampled,nokv] [--lengths 32,128,...]\n"
               "                    [--val PATH] [--runs N] [--warmup N] [--csv PATH] [--probe 0|1]\n"
               "                    [--case-runs key=N,...] [--threads N]\n");
  std::exit(2);
}

std::vector<int> parseList(const std::string& text) {
  std::vector<int> values;
  size_t begin = 0;
  while (begin < text.size()) {
    size_t end = text.find(',', begin);
    if (end == std::string::npos) {
      end = text.size();
    }
    values.push_back(std::atoi(text.substr(begin, end - begin).c_str()));
    begin = end + 1;
  }
  return values;
}

bool contains(const std::string& commaSeparated, const std::string& word) {
  size_t begin = 0;
  while (begin <= commaSeparated.size()) {
    size_t end = commaSeparated.find(',', begin);
    if (end == std::string::npos) {
      end = commaSeparated.size();
    }
    if (commaSeparated.substr(begin, end - begin) == word) {
      return true;
    }
    begin = end + 1;
  }
  return false;
}

// "export/scale_1024x12/" -> "scale_1024x12"
std::string exportName(std::string path) {
  while (!path.empty() && (path.back() == '/' || path.back() == '\\')) {
    path.pop_back();
  }
  const size_t slash = path.find_last_of("/\\");
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

// Lengths capped by the context, increasing and without repeats (512 and 2048 both become 256 on a model
// whose context is 256).
std::vector<int> cappedLengths(const std::vector<int>& wanted, int context) {
  std::set<int> unique;
  for (const int length : wanted) {
    if (length >= 2) {  // a decode case needs one prefill token plus the decoded one
      unique.insert(std::min(length, context));
    }
  }
  return std::vector<int>(unique.begin(), unique.end());
}

}  // namespace

int main(int argumentCount, char** arguments) {
  try {
    Options options;
    for (int index = 1; index < argumentCount; index += 2) {
      if (index + 1 >= argumentCount) {
        printUsageAndExit();
      }
      const std::string name = arguments[index];
      const std::string value = arguments[index + 1];
      if (name == "--export") {
        options.exportDir = value;
      } else if (name == "--val") {
        options.valPath = value;
      } else if (name == "--only") {
        options.only = value;
      } else if (name == "--lengths") {
        options.lengths = value;
      } else if (name == "--threads") {
        options.threads = std::atoi(value.c_str());
        if (options.threads < 1 || options.threads > 256) {
          std::fprintf(stderr, "--threads must be between 1 and 256\n");
          return 2;
        }
      } else if (!tinyllm::bench::parseCommonOption(name, value, options.common)) {
        printUsageAndExit();
      }
    }
    const CommonOptions& common = options.common;
    const std::string model = exportName(options.exportDir);

    const tinyllm::ModelWeights weights = tinyllm::loadWeights(options.exportDir + "/weights.bin");
    const tinyllm::ModelConfig& config = weights.config;
    // The pool lives as long as the engine; with 1 thread there is no pool at all (pure CPU-seq).
    std::unique_ptr<tinyllm::ThreadPool> pool;
    if (options.threads > 1) {
      pool = std::make_unique<tinyllm::ThreadPool>(static_cast<size_t>(options.threads));
    }
    const tinyllm::CpuEngine engine(weights, pool.get());
    const int threads = static_cast<int>(engine.threads());
    const std::string implementation = tinyllm::bench::cpuMode(threads);
    const std::string implementationNoCache = tinyllm::bench::cpuMode(threads, "-nokv");
    std::printf("threads: %d (%s)\n", threads, implementation.c_str());
    std::printf("model %s: vocab %d, d_model %d, %d layers, %d heads, context %d, window %d, %zu parameters\n",
                model.c_str(), config.vocabSize, config.dModel, config.numLayers, config.numHeads, config.context,
                config.window, tinyllm::countParameters(config));

    // Prompt tokens: the start of the validation split. The longest case needs `context` tokens.
    const std::vector<tinyllm::TokenId> valTokens = tinyllm::readTokenFile(options.valPath);
    if (static_cast<int>(valTokens.size()) < config.context) {
      throw std::runtime_error(options.valPath + " has fewer tokens than the context of the model");
    }
    std::vector<uint16_t> promptPool(static_cast<size_t>(config.context));
    for (int i = 0; i < config.context; ++i) {
      promptPool[static_cast<size_t>(i)] = static_cast<uint16_t>(valTokens[static_cast<size_t>(i)] % config.vocabSize);
    }
    const auto firstTokens = [&](int count) {
      return std::vector<uint16_t>(promptPool.begin(), promptPool.begin() + count);
    };

    const std::vector<int> defaultLengths = {32, 128, 512, 2048};
    const std::vector<int> lengths =
        cappedLengths(options.lengths.empty() ? defaultLengths : parseList(options.lengths), config.context);

    // Rows that match a case of the PyTorch tables (S1, S2, S3) use its scenario label and case text;
    // the other rows carry the model name in the case text.
    const bool isTrained = model == "trained";
    const bool isLargestScale = model == "scale_1024x12";
    const std::string prefix = model + ": ";

    ResultTable table;
    tinyllm::KvCache cache = engine.newCache();

    if (contains(options.only, "prefill")) {
      for (const int length : lengths) {
        const std::vector<uint16_t> prompt = firstTokens(length);
        const Stats stats = tinyllm::bench::measureCase(
            "prefill:" + std::to_string(length), common, [&] { cache.length = 0; },
            [&] { engine.prefill(prompt, cache); });
        if (!common.probe) {
          const bool scoreboard = isLargestScale && (length == 512 || length == 2048);
          table.add(scoreboard ? "S3" : "prefill", (scoreboard ? "" : prefix) + "prompt " + std::to_string(length),
                    implementation, stats, "ms to first token", threads);
          table.appendToCsv(common.csvPath);
        }
      }
    }

    // The lengths each decode part will use (the sampled part has its own defaults, see below).
    std::vector<int> sampledLengths = lengths;
    if (options.lengths.empty()) {
      sampledLengths = cappedLengths(isTrained ? std::vector<int>{32, 256} : isLargestScale ? std::vector<int>{2048}
                                                                                            : std::vector<int>{},
                                     config.context);
    }

    // The cache of every decode case is filled once, with an untimed prefill up to the longest context needed:
    // the model is causal, so the K and V of positions 0 .. L - 2 are the same whether the prompt had L - 1
    // tokens or more. (Only the convolution history differs, which does not change the work of a step.)
    // This matters on the large models, where an untimed prefill of 2047 tokens takes minutes.
    int longestDecodeContext = 0;
    if (contains(options.only, "decode")) {
      for (const int length : lengths) longestDecodeContext = std::max(longestDecodeContext, length);
    }
    if (contains(options.only, "sampled")) {
      for (const int length : sampledLengths) longestDecodeContext = std::max(longestDecodeContext, length);
    }
    if (longestDecodeContext >= 2) {
      cache.length = 0;
      engine.prefill(firstTokens(longestDecodeContext - 1), cache);
    }

    // One decode step at position length - 1: before every run the cache length is put back to length - 1
    // (the K and V of the step are simply overwritten), so every run measures the same step.
    const auto measureDecode = [&](const std::string& part, int length, bool withSampling, tinyllm::Sampler* sampler) {
      const uint16_t token = promptPool[static_cast<size_t>(length - 1)];
      const int vocabSize = config.vocabSize;
      return tinyllm::bench::measureCase(
          part + ":" + std::to_string(length), common, [&] { cache.length = length - 1; },
          [&] {
            const std::vector<float> logits = engine.decodeStep(token, cache);
            if (withSampling) {
              sampler->sample(logits.data(), vocabSize);
            }
          });
    };

    if (contains(options.only, "decode")) {
      for (const int length : lengths) {
        const Stats stats = measureDecode("decode", length, false, nullptr);
        if (!common.probe) {
          table.add("decode", prefix + "batch 1, context " + std::to_string(length), implementation, stats,
                    "ms/token", threads);
          table.appendToCsv(common.csvPath);
        }
      }
    }

    if (contains(options.only, "sampled")) {
      // S1: trained model at contexts 32 and 256; S2: largest scaling model at its full context.
      tinyllm::SamplingParams params;
      params.temperature = 1.0f;
      params.topP = TOP_P;
      params.seed = 1;
      tinyllm::Sampler sampler(params);
      for (const int length : sampledLengths) {
        const Stats stats = measureDecode("sampled", length, true, &sampler);
        if (!common.probe) {
          const std::string scenario = isTrained ? "S1" : isLargestScale ? "S2" : "decode-sampled";
          const bool scoreboard = isTrained || isLargestScale;
          table.add(scenario, (scoreboard ? "" : prefix) + "batch 1, context " + std::to_string(length),
                    implementation, stats, "ms/token", threads);
          table.appendToCsv(common.csvPath);
        }
      }
      if (isLargestScale) {
        std::printf("  S2   batch 16, context 2048: pending (batched decode is not implemented in the engine yet)\n");
      }
    }

    if (contains(options.only, "nokv")) {
      for (const int length : lengths) {
        const std::vector<uint16_t> tokens = firstTokens(length);
        const Stats stats = tinyllm::bench::measureCase(
            "nokv:" + std::to_string(length), common, [] {}, [&] { engine.forwardLastLogits(tokens); });
        if (!common.probe) {
          table.add("decode-nokv", prefix + "batch 1, context " + std::to_string(length), implementationNoCache,
                    stats, "ms/token", threads);
          table.appendToCsv(common.csvPath);
        }
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
