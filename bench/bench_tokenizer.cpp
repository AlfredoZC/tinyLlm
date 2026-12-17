// Scenario S6, CPU-seq and CPU-mt: BPE training time on the whole corpus for 256, 512 and 768 merges, and
// encoding throughput of the whole corpus. 768 merges = vocabulary 1024 is the S6 case; the other rows are labelled
// "tokenizer".
//
//   bench_tokenizer [--corpus data/corpus.txt] [--merges data/tokenizer/merges.txt]
//                   [--runs 10] [--warmup 3] [--csv results/ours/cpu_seq/tokenizer.csv]
//                   [--probe 1] [--case-runs train:768=3,encode:full=5] [--threads 1]
//
// --threads 1 (default) runs the sequential tokenizer (mode "cpu-seq"); N > 1 trains and encodes with a pool
// of N workers (mode "cpu-mt-N"), which gives the same merges and tokens (tests/test_bpe_tokenizer_mt.cpp).
// The CSV records N in its `threads` column.
//
// Case keys: train:<merges>, encode:full. Encoding uses the merges learned by apps/train_tokenizer
// (data/tokenizer/merges.txt); its speed does not depend on which merges they are, only on how many.

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "bench_common.h"
#include "tokenizer/bpe_tokenizer.h"

namespace {

using tinyllm::bench::CommonOptions;
using tinyllm::bench::ResultTable;
using tinyllm::bench::Stats;

[[noreturn]] void printUsageAndExit() {
  std::fprintf(stderr,
               "usage: bench_tokenizer [--corpus PATH] [--merges PATH] [--runs N] [--warmup N] [--csv PATH]\n"
               "                       [--probe 0|1] [--case-runs key=N,...] [--threads N]\n");
  std::exit(2);
}

std::string readWholeFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("cannot read " + path);
  }
  return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

}  // namespace

int main(int argumentCount, char** arguments) {
  try {
    CommonOptions options;
    std::string corpusPath = "data/corpus.txt";
    std::string mergesPath = "data/tokenizer/merges.txt";
    int threads = 1;
    for (int index = 1; index < argumentCount; index += 2) {
      if (index + 1 >= argumentCount) {
        printUsageAndExit();
      }
      const std::string name = arguments[index];
      const std::string value = arguments[index + 1];
      if (name == "--corpus") {
        corpusPath = value;
      } else if (name == "--merges") {
        mergesPath = value;
      } else if (name == "--threads") {
        threads = std::atoi(value.c_str());
        if (threads < 1 || threads > 256) {
          std::fprintf(stderr, "--threads must be between 1 and 256\n");
          return 2;
        }
      } else if (!tinyllm::bench::parseCommonOption(name, value, options)) {
        printUsageAndExit();
      }
    }

    const std::string corpus = readWholeFile(corpusPath);
    const double corpusMegabytes = static_cast<double>(corpus.size()) / 1e6;
    char megabytesText[32];
    std::snprintf(megabytesText, sizeof(megabytesText), "%.1f MB", corpusMegabytes);

    // The pool lives for the whole run; with 1 thread there is no pool at all (pure CPU-seq).
    std::unique_ptr<tinyllm::ThreadPool> pool;
    if (threads > 1) {
      pool = std::make_unique<tinyllm::ThreadPool>(static_cast<size_t>(threads));
    }
    const std::string implementation = tinyllm::bench::cpuMode(threads);
    std::printf("threads: %d (%s)\n", threads, implementation.c_str());

    ResultTable table;

    for (const unsigned int mergeCount : {256u, 512u, 768u}) {
      unsigned int learned = 0;
      const Stats stats = tinyllm::bench::measureCase("train:" + std::to_string(mergeCount), options, [] {}, [&] {
        learned = static_cast<unsigned int>(tinyllm::trainBpe(corpus, mergeCount, pool.get()).merges.size());
      });
      if (learned != mergeCount) {
        std::fprintf(stderr, "warning: trainBpe learned %u merges instead of %u\n", learned, mergeCount);
      }
      if (!options.probe) {
        // 768 merges + 256 byte tokens = the vocabulary of 1024 of scenario S6.
        table.add(mergeCount == 768 ? "S6" : "tokenizer", "BPE training, " + std::to_string(mergeCount) + " merges (vocab " +
                            std::to_string(256 + mergeCount) + "), " + megabytesText,
                  implementation, stats, "ms", threads);
        table.appendToCsv(options.csvPath);
      }
    }

    const tinyllm::BpeTokenizer tokenizer(tinyllm::loadMerges(mergesPath));
    size_t tokenCount = 0;
    const Stats encodeStats = tinyllm::bench::measureCase("encode:full", options, [] {}, [&] {
      tokenCount = tokenizer.encode(corpus, pool.get()).size();
    });
    if (!options.probe) {
      const std::string caseName = "BPE encoding, " + std::string(megabytesText) + ", " +
                                   std::to_string(tokenizer.merges().size()) + " merges";
      table.add("tokenizer", caseName, implementation, encodeStats, "ms", threads);
      // Throughput from the same times: the fastest run gives the highest MB/s, so min and max swap.
      const double megabytes = corpusMegabytes;
      const double tokens = static_cast<double>(tokenCount);
      Stats megabytesPerSecond = encodeStats;
      megabytesPerSecond.median = megabytes * 1000.0 / encodeStats.median;
      megabytesPerSecond.min = megabytes * 1000.0 / encodeStats.max;
      megabytesPerSecond.max = megabytes * 1000.0 / encodeStats.min;
      Stats tokensPerSecond = encodeStats;
      tokensPerSecond.median = tokens * 1000.0 / encodeStats.median;
      tokensPerSecond.min = tokens * 1000.0 / encodeStats.max;
      tokensPerSecond.max = tokens * 1000.0 / encodeStats.min;
      table.add("tokenizer", caseName, implementation, megabytesPerSecond, "MB/s", threads);
      table.add("tokenizer", caseName, implementation, tokensPerSecond, "tokens/s", threads);
      table.appendToCsv(options.csvPath);
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
