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
// --device gpu [--impl naive|optimized] (a build with -DUSE_CUDA=ON) times the GPU engine with the same parts and cases,
// mode "gpu-naive" or "gpu-opt" (threads 1). Its times are end to end as the server would see them: they include the
// copy of the token to the device and of the logits back, and the wait for the kernels. The batched decode of S2 (batch
// 16) and the batch sweep are in bench_gpu_engine.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "bench_common.h"
#include "model/cpu_engine.h"
#ifdef USE_CUDA
#include "model/gpu_engine.h"
#endif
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
  bool threadsGiven = false;
  std::string device = "cpu";
  std::string impl = "optimized";
  bool implGiven = false;
};

[[noreturn]] void printUsageAndExit() {
  std::fprintf(stderr,
               "usage: bench_engine [--export DIR] [--only prefill,decode,sampled,nokv] [--lengths 32,128,...]\n"
               "                    [--val PATH] [--runs N] [--warmup N] [--csv PATH] [--probe 0|1]\n"
               "                    [--case-runs key=N,...] [--threads N]\n"
               "                    [--device cpu|gpu] [--impl naive|optimized]\n");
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
        options.threadsGiven = true;
      } else if (name == "--device") {
        if (value != "cpu" && value != "gpu") {
          std::fprintf(stderr, "--device must be cpu or gpu\n");
          return 2;
        }
        options.device = value;
      } else if (name == "--impl") {
        if (value != "naive" && value != "optimized") {
          std::fprintf(stderr, "--impl must be naive or optimized\n");
          return 2;
        }
        options.impl = value;
        options.implGiven = true;
      } else if (!tinyllm::bench::parseCommonOption(name, value, options.common)) {
        printUsageAndExit();
      }
    }
    const CommonOptions& common = options.common;
    const std::string model = exportName(options.exportDir);

    const tinyllm::ModelWeights weights = tinyllm::loadWeights(options.exportDir + "/weights.bin");
    const tinyllm::ModelConfig& config = weights.config;
    if (options.device == "gpu" && options.threadsGiven) {
      std::fprintf(stderr, "--threads is for the CPU engine; it cannot be combined with --device gpu\n");
      return 2;
    }
    if (options.device == "cpu" && options.implGiven) {
      std::fprintf(stderr, "--impl selects the GPU kernels; it needs --device gpu\n");
      return 2;
    }
#ifndef USE_CUDA
    if (options.device == "gpu") {
      // Without CUDA the kernels run emulated with threads and the times mean nothing: refuse instead of writing
      // false rows to the CSV.
      std::fprintf(stderr, "--device gpu needs a build with -DUSE_CUDA=ON\n");
      return 2;
    }
#endif

    // The two engines behind the same steps: forget the sequence and keep `length` positions (setLength: only the
    // length changes, the K and V of the positions below it stay), prefill, one decode step, and the forward pass
    // without a cache.
    std::function<void(int)> setLength;
    std::function<void(const std::vector<uint16_t>&)> prefill;
    std::function<void(uint16_t)> decodeStepRun;
    std::function<std::vector<float>(uint16_t)> decodeStepLogits;
    std::function<void(const std::vector<uint16_t>&)> forwardLast;
    int threads = 1;
    std::string implementation;
    std::string implementationNoCache;
    // The pool lives as long as the engine; with 1 thread there is no pool at all (pure CPU-seq).
    std::unique_ptr<tinyllm::ThreadPool> pool;
    std::unique_ptr<tinyllm::CpuEngine> cpuEngine;
    tinyllm::KvCache cache;
#ifdef USE_CUDA
    std::unique_ptr<tinyllm::GpuEngine> gpuEngine;
    int gpuSlot = 0;
#endif
    if (options.device == "cpu") {
      if (options.threads > 1) {
        pool = std::make_unique<tinyllm::ThreadPool>(static_cast<size_t>(options.threads));
      }
      cpuEngine = std::make_unique<tinyllm::CpuEngine>(weights, pool.get());
      threads = static_cast<int>(cpuEngine->threads());
      implementation = tinyllm::bench::cpuMode(threads);
      implementationNoCache = tinyllm::bench::cpuMode(threads, "-nokv");
      cache = cpuEngine->newCache();
      setLength = [&](int length) { cache.length = length; };
      prefill = [&](const std::vector<uint16_t>& prompt) {
        cache.length = 0;
        cpuEngine->prefill(prompt, cache);
      };
      decodeStepRun = [&](uint16_t token) { cpuEngine->decodeStep(token, cache); };
      decodeStepLogits = [&](uint16_t token) { return cpuEngine->decodeStep(token, cache); };
      forwardLast = [&](const std::vector<uint16_t>& tokens) { cpuEngine->forwardLastLogits(tokens); };
    } else {
#ifdef USE_CUDA
      tinyllm::GpuEngineOptions gpuOptions;
      gpuOptions.impl = options.impl == "naive" ? tinyllm::GpuImpl::Naive : tinyllm::GpuImpl::Optimized;
      gpuEngine = std::make_unique<tinyllm::GpuEngine>(weights, gpuOptions);
      gpuSlot = gpuEngine->acquireSlot();
      implementation = options.impl == "naive" ? "gpu-naive" : "gpu-opt";
      implementationNoCache = implementation + "-nokv";
      setLength = [&](int length) { gpuEngine->setSlotLength(gpuSlot, length); };
      prefill = [&](const std::vector<uint16_t>& prompt) {
        gpuEngine->resetSlot(gpuSlot);
        gpuEngine->prefill(prompt, gpuSlot);
      };
      decodeStepRun = [&](uint16_t token) { gpuEngine->decodeStep(token, gpuSlot); };
      decodeStepLogits = [&](uint16_t token) { return gpuEngine->decodeStep(token, gpuSlot); };
      forwardLast = [&](const std::vector<uint16_t>& tokens) { gpuEngine->forwardLastLogits(tokens); };
#endif
    }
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

    if (contains(options.only, "prefill")) {
      for (const int length : lengths) {
        const std::vector<uint16_t> prompt = firstTokens(length);
        const Stats stats = tinyllm::bench::measureCase(
            "prefill:" + std::to_string(length), common, [&] { setLength(0); },
            [&] { prefill(prompt); });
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
      prefill(firstTokens(longestDecodeContext - 1));
    }

    // One decode step at position length - 1: before every run the cache length is put back to length - 1
    // (the K and V of the step are simply overwritten), so every run measures the same step.
    const auto measureDecode = [&](const std::string& part, int length, bool withSampling, tinyllm::Sampler* sampler) {
      const uint16_t token = promptPool[static_cast<size_t>(length - 1)];
      const int vocabSize = config.vocabSize;
      return tinyllm::bench::measureCase(
          part + ":" + std::to_string(length), common, [&] { setLength(length - 1); },
          [&] {
            if (withSampling) {
              const std::vector<float> logits = decodeStepLogits(token);
              sampler->sample(logits.data(), vocabSize);
            } else {
              decodeStepRun(token);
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
        std::printf("  S2   batch 16, context 2048: see bench_gpu_engine (batched decode is a GPU engine feature)\n");
      }
    }

    if (contains(options.only, "nokv")) {
      for (const int length : lengths) {
        const std::vector<uint16_t> tokens = firstTokens(length);
        const Stats stats = tinyllm::bench::measureCase(
            "nokv:" + std::to_string(length), common, [] {}, [&] { forwardLast(tokens); });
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
