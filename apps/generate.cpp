// Generates text with the CPU engine (sequential, or multithreaded with --threads) or, in a build with -DUSE_CUDA=ON,
// with the GPU engine (--device gpu, --impl naive|optimized). By default it is
// greedy (always the most probable token); --temperature, --top-k and --top-p switch to sampling.
//
//   generate --weights export/trained/weights.bin --merges data/tokenizer/merges.txt
//            --prompt "En el principio" --tokens 50
//            [--temperature 0.8] [--top-k 40] [--top-p 0.9] [--seed 1]
//            [--threads 1] [--device cpu|gpu] [--impl naive|optimized]
//
// Prints the prompt followed by the generated text, then the sampling settings, the time of the prefill
// and the time per generated token after the first (one decode step plus its sampling).

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "cli_numbers.h"
#include "model/cpu_engine.h"
#ifdef USE_CUDA
#include "model/gpu_engine.h"
#endif
#include "model/weights.h"
#include "nvtx_ranges.h"
#include "sampling/sampler.h"
#include "tokenizer/bpe_tokenizer.h"

namespace {

struct Options {
  std::string weightsPath = "export/trained/weights.bin";
  std::string mergesPath = "data/tokenizer/merges.txt";
  std::string prompt = "En el principio";
  int numTokens = 50;
  // 1 = sequential engine without a pool (the CPU-seq baseline); N > 1 = pool of N workers (CPU-mt).
  int threads = 1;
  // cpu: CpuEngine; gpu: GpuEngine (a build with -DUSE_CUDA=ON), naive or optimized kernels.
  std::string device = "cpu";
  std::string impl = "optimized";
  bool implGiven = false;
  bool threadsGiven = false;
  // Temperature 0 is greedy: without sampling options the output is the argmax of every step.
  tinyllm::SamplingParams sampling = [] {
    tinyllm::SamplingParams params;
    params.temperature = 0.0f;
    return params;
  }();
};

// Bounds for the numbers of the command line; the sampler and the context check the rest.
constexpr long MAX_NEW_TOKENS = 1000000;
constexpr long MAX_TOP_K = 1000000;
constexpr long MAX_THREADS = 256;
constexpr float MAX_SAMPLING_NUMBER = 1e6f;

[[noreturn]] void printUsageAndExit() {
  std::fprintf(stderr,
               "usage: generate [--weights PATH] [--merges PATH] [--prompt TEXT] [--tokens COUNT]\n"
               "                [--temperature T] [--top-k K] [--top-p P] [--seed N]\n"
               "                [--threads N] [--device cpu|gpu] [--impl naive|optimized]\n");
  std::exit(2);
}

Options parseOptions(int argumentCount, char** arguments) {
  Options options;
  for (int index = 1; index < argumentCount; index += 2) {
    const std::string name = arguments[index];
    if (index + 1 >= argumentCount) {
      printUsageAndExit();
    }
    const std::string value = arguments[index + 1];
    if (name == "--weights") {
      options.weightsPath = value;
    } else if (name == "--merges") {
      options.mergesPath = value;
    } else if (name == "--prompt") {
      options.prompt = value;
    } else if (name == "--tokens") {
      options.numTokens = static_cast<int>(cli::parseInteger(name, value, 1, MAX_NEW_TOKENS));
    } else if (name == "--temperature") {
      options.sampling.temperature = cli::parseFloat(name, value, 0.0f, MAX_SAMPLING_NUMBER);
    } else if (name == "--top-k") {
      options.sampling.topK = static_cast<int>(cli::parseInteger(name, value, 0, MAX_TOP_K));
    } else if (name == "--top-p") {
      options.sampling.topP = cli::parseFloat(name, value, 0.0f, MAX_SAMPLING_NUMBER);
    } else if (name == "--threads") {
      options.threads = static_cast<int>(cli::parseInteger(name, value, 1, MAX_THREADS));
      options.threadsGiven = true;
    } else if (name == "--device") {
      if (value != "cpu" && value != "gpu") {
        std::fprintf(stderr, "error: --device must be cpu or gpu, not '%s'\n", value.c_str());
        printUsageAndExit();
      }
      options.device = value;
    } else if (name == "--impl") {
      if (value != "naive" && value != "optimized") {
        std::fprintf(stderr, "error: --impl must be naive or optimized, not '%s'\n", value.c_str());
        printUsageAndExit();
      }
      options.impl = value;
      options.implGiven = true;
    } else if (name == "--seed") {
      options.sampling.seed = cli::parseUnsigned(name, value, UINT32_MAX);
    } else {
      printUsageAndExit();
    }
  }
  return options;
}

double millisecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

int main(int argumentCount, char** arguments) {
  try {
    const Options options = parseOptions(argumentCount, arguments);
    if (options.device == "gpu" && options.threadsGiven) {
      throw cli::UsageError("--threads is for the CPU engine; it cannot be combined with --device gpu");
    }
    if (options.device == "cpu" && options.implGiven) {
      throw cli::UsageError("--impl selects the GPU kernels; it needs --device gpu");
    }
#ifndef USE_CUDA
    if (options.device == "gpu") {
      throw cli::UsageError("--device gpu needs a build with -DUSE_CUDA=ON");
    }
#endif
    const tinyllm::ModelWeights weights = tinyllm::loadWeights(options.weightsPath);
    const tinyllm::BpeTokenizer tokenizer(tinyllm::loadMerges(options.mergesPath));
    if (static_cast<int>(tokenizer.vocabSize()) != weights.config.vocabSize) {
      std::fprintf(stderr, "the tokenizer has %u tokens but the model was trained with %d\n", tokenizer.vocabSize(),
                   weights.config.vocabSize);
      return 1;
    }

    std::vector<tinyllm::TokenId> tokens;
    {
      tinyllm::NvtxRange range(tinyllm::nvtx_range::TOKENIZE);  // a no-op without CUDA (common/nvtx_ranges.h)
      tokens = tokenizer.encode(options.prompt);
    }
    const int promptLength = static_cast<int>(tokens.size());
    if (promptLength == 0) {
      std::fprintf(stderr, "the prompt is empty\n");
      return 1;
    }
    if (promptLength > weights.config.context) {
      std::fprintf(stderr, "the prompt has %d tokens but the context is %d\n", promptLength, weights.config.context);
      return 1;
    }
    // The first generated token comes from the prefill; each further token needs a free position.
    int numTokens = options.numTokens;
    const int maxTokens = weights.config.context - promptLength + 1;
    if (numTokens > maxTokens) {
      std::fprintf(stderr, "only %d tokens fit in the context of %d after a prompt of %d tokens\n", maxTokens,
                   weights.config.context, promptLength);
      numTokens = maxTokens;
    }

    tinyllm::Sampler sampler(options.sampling);  // throws on an invalid temperature, top-k or top-p

    // The two engines behind the same three steps: prefill the prompt, one decode step, and a description for the
    // report at the end.
    std::function<std::vector<float>(const std::vector<tinyllm::TokenId>&)> prefillStep;
    std::function<std::vector<float>(tinyllm::TokenId)> decodeStep;
    std::string engineLine;
    std::string cacheLine;
    // The pool lives as long as the engine; with 1 thread there is no pool at all (pure CPU-seq).
    std::unique_ptr<tinyllm::ThreadPool> pool;
    std::unique_ptr<tinyllm::CpuEngine> cpuEngine;
    tinyllm::KvCache cpuCache;
#ifdef USE_CUDA
    std::unique_ptr<tinyllm::GpuEngine> gpuEngine;
    int gpuSlot = 0;
#endif
    if (options.device == "cpu") {
      if (options.threads > 1) {
        pool = std::make_unique<tinyllm::ThreadPool>(static_cast<size_t>(options.threads));
      }
      cpuEngine = std::make_unique<tinyllm::CpuEngine>(weights, pool.get());
      cpuCache = cpuEngine->newCache();
      prefillStep = [&](const std::vector<tinyllm::TokenId>& prompt) { return cpuEngine->prefill(prompt, cpuCache); };
      decodeStep = [&](tinyllm::TokenId token) { return cpuEngine->decodeStep(token, cpuCache); };
      char line[96];
      std::snprintf(line, sizeof(line), "%zu%s", cpuEngine->threads(),
                    cpuEngine->threads() == 1 ? " (sequential engine)" : "");
      engineLine = std::string("threads:            ") + line;
      std::snprintf(line, sizeof(line), "%.2f MiB", static_cast<double>(cpuCache.sizeInBytes()) / (1024.0 * 1024.0));
      cacheLine = line;
    } else {
#ifdef USE_CUDA
      tinyllm::GpuEngineOptions gpuOptions;
      gpuOptions.impl = options.impl == "naive" ? tinyllm::GpuImpl::Naive : tinyllm::GpuImpl::Optimized;
      gpuEngine = std::make_unique<tinyllm::GpuEngine>(weights, gpuOptions);
      gpuSlot = gpuEngine->acquireSlot();
      prefillStep = [&](const std::vector<tinyllm::TokenId>& prompt) { return gpuEngine->prefill(prompt, gpuSlot); };
      decodeStep = [&](tinyllm::TokenId token) { return gpuEngine->decodeStep(token, gpuSlot); };
      engineLine = "device:             gpu (" + options.impl + " kernels)";
      char line[96];
      std::snprintf(line, sizeof(line), "%.2f MiB (one slot)",
                    static_cast<double>(gpuEngine->kvBytesPerSlot()) / (1024.0 * 1024.0));
      cacheLine = line;
#endif
    }

    const auto prefillStart = std::chrono::steady_clock::now();
    std::vector<float> logits = prefillStep(tokens);
    const double prefillMilliseconds = millisecondsSince(prefillStart);

    // The first token comes from the prefill logits (its sampling is not timed: it belongs to the
    // first token, not to the decode phase). Every later token is one decode step plus the sampling
    // of its logits, and that whole pair is what the time per token measures.
    {
      tinyllm::NvtxRange range(tinyllm::nvtx_range::SAMPLE);
      tokens.push_back(static_cast<tinyllm::TokenId>(sampler.sample(logits.data(), weights.config.vocabSize)));
    }
    double decodeMilliseconds = 0.0;
    int decodeSteps = 0;
    for (int i = 1; i < numTokens; ++i) {
      const auto stepStart = std::chrono::steady_clock::now();
      logits = decodeStep(tokens.back());
      int next = 0;
      {
        tinyllm::NvtxRange range(tinyllm::nvtx_range::SAMPLE);
        next = sampler.sample(logits.data(), weights.config.vocabSize);
      }
      decodeMilliseconds += millisecondsSince(stepStart);
      tokens.push_back(static_cast<tinyllm::TokenId>(next));
      ++decodeSteps;
    }

    // fwrite with the size: the text may hold a 0 byte (the model can generate one), which would
    // cut printf("%s") short.
    const std::string text = tokenizer.decode(tokens);
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::printf("\n\n");
    std::printf("prompt tokens:      %d\n", promptLength);
    std::printf("generated tokens:   %d\n", static_cast<int>(tokens.size()) - promptLength);
    if (options.sampling.temperature < tinyllm::GREEDY_TEMPERATURE_THRESHOLD) {
      std::printf("sampling:           greedy (temperature 0)\n");
    } else {
      std::printf("sampling:           temperature %g, top-k %d (0 = off), top-p %g (1 = off), seed %u\n",
                  options.sampling.temperature, options.sampling.topK, options.sampling.topP,
                  static_cast<unsigned>(options.sampling.seed));
    }
    std::printf("%s\n", engineLine.c_str());
    std::printf("prefill:            %.2f ms (%.2f ms per prompt token)\n", prefillMilliseconds,
                prefillMilliseconds / promptLength);
    if (decodeSteps > 0) {
      std::printf("decode:             %.3f ms per token (%d steps, %.1f tokens/s)\n", decodeMilliseconds / decodeSteps,
                  decodeSteps, 1000.0 * decodeSteps / decodeMilliseconds);
    }
    std::printf("KV cache:           %s\n", cacheLine.c_str());
    return 0;
  } catch (const cli::UsageError& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    printUsageAndExit();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
