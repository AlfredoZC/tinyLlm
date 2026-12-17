// Trains the byte-level BPE tokenizer on a text file (sequential CPU reference, multithreaded with --threads, or on the
// GPU with --device gpu: the merges and tokens are identical), saves it, encodes the whole corpus and writes the
// train/validation token files.
//
//   train_tokenizer [--corpus data/corpus.txt] [--merges 768] [--out-dir data] [--threads 1]
//                   [--device cpu|gpu] [--impl naive|optimized]
//
// --device gpu (a build with -DUSE_CUDA=ON) trains and encodes with the CUDA kernels of src/tokenizer/gpu_bpe.cu, the
// naive or the optimized version (--impl, default optimized); --threads is for the CPU only.
//
// Writes <out-dir>/tokenizer/merges.txt, <out-dir>/tokenizer/vocab.txt,
// <out-dir>/train.bin and <out-dir>/val.bin.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli_numbers.h"
#include "tokenizer/bpe_tokenizer.h"
#include "tokenizer/gpu_bpe.h"

namespace {

struct Options {
  std::string corpusPath = "data/corpus.txt";
  unsigned int mergeCount = 768;
  std::string outputDirectory = "data";
  // 1 = sequential functions without a pool (CPU-seq); N > 1 = pool of N workers (CPU-mt).
  unsigned int threads = 1;
  bool threadsGiven = false;
  // cpu: the sequential or pool functions; gpu: the kernels of gpu_bpe.cu (naive or optimized).
  std::string device = "cpu";
  std::string impl = "optimized";
  bool implGiven = false;
};

// Fraction of the tokens kept for validation: the last 10 %.
constexpr double VALIDATION_FRACTION = 0.10;

constexpr unsigned int NUM_MERGES_TO_PRINT = 20;

// A corpus needs at least one pair of bytes to learn anything.
constexpr size_t MIN_CORPUS_BYTES = 2;

constexpr long MAX_THREADS = 256;

[[noreturn]] void printUsageAndExit() {
  std::fprintf(stderr,
               "usage: train_tokenizer [--corpus PATH] [--merges COUNT] [--out-dir DIR] [--threads N]\n"
               "                       [--device cpu|gpu] [--impl naive|optimized]\n");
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
    if (name == "--corpus") {
      options.corpusPath = value;
    } else if (name == "--merges") {
      options.mergeCount = cli::parseUnsigned(name, value, tinyllm::MAX_VOCAB_SIZE - tinyllm::NUM_BYTE_TOKENS);
    } else if (name == "--out-dir") {
      options.outputDirectory = value;
    } else if (name == "--threads") {
      options.threads = static_cast<unsigned int>(cli::parseInteger(name, value, 1, MAX_THREADS));
      options.threadsGiven = true;
    } else if (name == "--device") {
      if (value != "cpu" && value != "gpu") {
        throw cli::UsageError("--device must be cpu or gpu, not '" + value + "'");
      }
      options.device = value;
    } else if (name == "--impl") {
      if (value != "naive" && value != "optimized") {
        throw cli::UsageError("--impl must be naive or optimized, not '" + value + "'");
      }
      options.impl = value;
      options.implGiven = true;
    } else {
      printUsageAndExit();
    }
  }
  return options;
}

std::string readWholeFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("cannot open corpus: " + path);
  }
  return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

void printFirstMerges(const tinyllm::BpeTokenizer& tokenizer) {
  const size_t shown = std::min<size_t>(NUM_MERGES_TO_PRINT, tokenizer.merges().size());
  std::printf("first %zu merges (token = left + right):\n", shown);
  for (size_t mergeIndex = 0; mergeIndex < shown; ++mergeIndex) {
    const tinyllm::MergeRule& rule = tokenizer.merges()[mergeIndex];
    const tinyllm::TokenId token = static_cast<tinyllm::TokenId>(tinyllm::NUM_BYTE_TOKENS + mergeIndex);
    std::printf("  %4zu: %4u + %4u -> \"%s\" + \"%s\" = \"%s\"\n", tinyllm::NUM_BYTE_TOKENS + mergeIndex,
                static_cast<unsigned>(rule.left), static_cast<unsigned>(rule.right),
                tinyllm::escapeBytesForDisplay(tokenizer.tokenBytes(rule.left)).c_str(),
                tinyllm::escapeBytesForDisplay(tokenizer.tokenBytes(rule.right)).c_str(),
                tinyllm::escapeBytesForDisplay(tokenizer.tokenBytes(token)).c_str());
  }
}

int run(const Options& options) {
  const std::string corpus = readWholeFile(options.corpusPath);
  std::printf("corpus: %s, %zu bytes\n", options.corpusPath.c_str(), corpus.size());
  if (corpus.size() < MIN_CORPUS_BYTES) {
    std::fprintf(stderr, "error: the corpus has %zu bytes; at least %zu are needed to count a pair of bytes\n",
                 corpus.size(), MIN_CORPUS_BYTES);
    return 1;
  }

  const bool onGpu = options.device == "gpu";
  if (onGpu && options.threadsGiven) {
    throw cli::UsageError("--threads is for the CPU; it cannot be combined with --device gpu");
  }
  if (!onGpu && options.implGiven) {
    throw cli::UsageError("--impl selects the GPU kernels; it needs --device gpu");
  }
#ifndef USE_CUDA
  if (onGpu) {
    throw cli::UsageError("--device gpu needs a build with -DUSE_CUDA=ON");
  }
#endif
  const tinyllm::GpuImpl gpuImpl = options.impl == "naive" ? tinyllm::GpuImpl::Naive : tinyllm::GpuImpl::Optimized;

  std::unique_ptr<tinyllm::ThreadPool> pool;
  if (options.threads > 1) {
    pool = std::make_unique<tinyllm::ThreadPool>(options.threads);
  }
  if (onGpu) {
    std::printf("device: gpu (%s kernels)\n", options.impl.c_str());
  } else {
    std::printf("threads: %u%s\n", options.threads, options.threads == 1 ? " (sequential)" : "");
  }

  const auto trainingStart = std::chrono::steady_clock::now();
  tinyllm::GpuBpeTimes trainingPhases;
  const tinyllm::TrainingResult training =
      onGpu ? tinyllm::trainBpeGpu(gpuImpl, corpus, options.mergeCount, &trainingPhases)
            : tinyllm::trainBpe(corpus, options.mergeCount, pool.get());
  const auto trainingMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - trainingStart).count();
  std::printf("merges learned: %zu of %u requested\n", training.merges.size(), options.mergeCount);
  std::printf("training time: %lld ms\n", static_cast<long long>(trainingMs));
  if (onGpu) {
    std::printf("  gpu phases: upload %.1f ms, count %.1f ms, best pair %.1f ms, merge %.1f ms, download %.1f ms\n",
                trainingPhases.uploadMs, trainingPhases.countMs, trainingPhases.bestMs, trainingPhases.mergeMs,
                trainingPhases.downloadMs);
  }

  const tinyllm::BpeTokenizer tokenizer(training.merges);

  // Encode with the merges as any later user of the tokenizer would. Two checks run before any file
  // is written, so a failure leaves no partial output: the encoding must be the sequence training
  // ended with, and decoding it must give back every byte of the corpus.
  const auto encodingStart = std::chrono::steady_clock::now();
  const std::vector<tinyllm::TokenId> tokens =
      onGpu ? tinyllm::encodeGpu(gpuImpl, tokenizer.merges(), corpus) : tokenizer.encode(corpus, pool.get());
  const auto encodingMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - encodingStart).count();
  if (tokens != training.finalTokens) {
    std::fprintf(stderr, "error: encoding the corpus does not reproduce the training sequence\n");
    return 1;
  }
  if (tokenizer.decode(tokens) != corpus) {
    std::fprintf(stderr, "error: decoding the encoded corpus does not give back the original bytes\n");
    return 1;
  }
  std::printf("encoding time: %lld ms (round trip decode(encode(corpus)) == corpus: ok)\n",
              static_cast<long long>(encodingMs));

  const size_t validationCount = static_cast<size_t>(static_cast<double>(tokens.size()) * VALIDATION_FRACTION);
  const size_t trainCount = tokens.size() - validationCount;
  if (validationCount == 0) {
    std::fprintf(stderr, "warning: the corpus has only %zu tokens, so val.bin will be empty\n", tokens.size());
  }
  const std::vector<tinyllm::TokenId> trainTokens(tokens.begin(), tokens.begin() + static_cast<long>(trainCount));
  const std::vector<tinyllm::TokenId> validationTokens(tokens.begin() + static_cast<long>(trainCount), tokens.end());

  const std::filesystem::path tokenizerDirectory = std::filesystem::path(options.outputDirectory) / "tokenizer";
  std::filesystem::create_directories(tokenizerDirectory);
  tinyllm::saveMerges((tokenizerDirectory / "merges.txt").string(), tokenizer.merges());
  tinyllm::writeVocab((tokenizerDirectory / "vocab.txt").string(), tokenizer);
  tinyllm::writeTokenFile((std::filesystem::path(options.outputDirectory) / "train.bin").string(), trainTokens);
  tinyllm::writeTokenFile((std::filesystem::path(options.outputDirectory) / "val.bin").string(), validationTokens);

  std::printf("tokens: %zu total, %zu train, %zu validation\n", tokens.size(), trainTokens.size(),
              validationTokens.size());
  std::printf("bytes per token: %.4f\n", static_cast<double>(corpus.size()) / static_cast<double>(tokens.size()));
  printFirstMerges(tokenizer);
  if (!training.mergeCounts.empty()) {
    std::printf("last merge (token %zu): count %u\n", tinyllm::NUM_BYTE_TOKENS + training.merges.size() - 1,
                static_cast<unsigned>(training.mergeCounts.back()));
  }
  return 0;
}

}  // namespace

int main(int argumentCount, char** arguments) {
  try {
    return run(parseOptions(argumentCount, arguments));
  } catch (const cli::UsageError& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    printUsageAndExit();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
