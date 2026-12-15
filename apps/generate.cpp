// Generates text with the sequential CPU engine (greedy: always the most probable token).
//
//   generate --weights export/trained/weights.bin --merges data/tokenizer/merges.txt
//            --prompt "En el principio" --tokens 50
//
// Prints the prompt followed by the generated text, then the time of the prefill and the time per
// decoded token.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "model/cpu_engine.h"
#include "model/cpu_ops.h"
#include "model/weights.h"
#include "tokenizer/bpe_tokenizer.h"

namespace {

struct Options {
  std::string weightsPath = "export/trained/weights.bin";
  std::string mergesPath = "data/tokenizer/merges.txt";
  std::string prompt = "En el principio";
  int numTokens = 50;
};

[[noreturn]] void printUsageAndExit() {
  std::fprintf(stderr, "usage: generate [--weights PATH] [--merges PATH] [--prompt TEXT] [--tokens COUNT]\n");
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
      options.numTokens = std::atoi(value.c_str());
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
    const tinyllm::ModelWeights weights = tinyllm::loadWeights(options.weightsPath);
    const tinyllm::BpeTokenizer tokenizer(tinyllm::loadMerges(options.mergesPath));
    if (static_cast<int>(tokenizer.vocabSize()) != weights.config.vocabSize) {
      std::fprintf(stderr, "the tokenizer has %u tokens but the model was trained with %d\n", tokenizer.vocabSize(),
                   weights.config.vocabSize);
      return 1;
    }

    std::vector<tinyllm::TokenId> tokens = tokenizer.encode(options.prompt);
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

    const tinyllm::CpuEngine engine(weights);
    tinyllm::KvCache cache = engine.newCache();

    const auto prefillStart = std::chrono::steady_clock::now();
    std::vector<float> logits = engine.prefill(tokens, cache);
    const double prefillMilliseconds = millisecondsSince(prefillStart);

    double decodeMilliseconds = 0.0;
    int decodeSteps = 0;
    for (int i = 0; i < numTokens; ++i) {
      const int best = tinyllm::argmax_sequential(logits.data(), weights.config.vocabSize);
      tokens.push_back(static_cast<tinyllm::TokenId>(best));
      if (i + 1 == numTokens) {
        break;
      }
      const auto stepStart = std::chrono::steady_clock::now();
      logits = engine.decodeStep(static_cast<uint16_t>(best), cache);
      decodeMilliseconds += millisecondsSince(stepStart);
      ++decodeSteps;
    }

    std::printf("%s\n\n", tokenizer.decode(tokens).c_str());
    std::printf("prompt tokens:      %d\n", promptLength);
    std::printf("generated tokens:   %d\n", static_cast<int>(tokens.size()) - promptLength);
    std::printf("prefill:            %.2f ms (%.2f ms per prompt token)\n", prefillMilliseconds,
                prefillMilliseconds / promptLength);
    if (decodeSteps > 0) {
      std::printf("decode:             %.3f ms per token (%d steps, %.1f tokens/s)\n", decodeMilliseconds / decodeSteps,
                  decodeSteps, 1000.0 * decodeSteps / decodeMilliseconds);
    }
    std::printf("KV cache:           %.2f MiB\n", static_cast<double>(cache.sizeInBytes()) / (1024.0 * 1024.0));
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
