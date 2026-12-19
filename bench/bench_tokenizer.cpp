// Scenario S6, CPU-seq, CPU-mt and GPU: BPE training time on the whole corpus for 256, 512 and 768 merges, and
// encoding throughput of the whole corpus. 768 merges = vocabulary 1024 is the S6 case; the other rows are labelled
// "tokenizer".
//
//   bench_tokenizer [--corpus data/corpus.txt] [--merges data/tokenizer/merges.txt]
//                   [--runs 10] [--warmup 3] [--csv results/ours/cpu_seq/tokenizer.csv]
//                   [--probe 1] [--case-runs train:768=3,encode:full=5] [--threads 1]
//                   [--device cpu|gpu] [--impl naive|optimized]
//
// --threads 1 (default) runs the sequential tokenizer (mode "cpu-seq"); N > 1 trains and encodes with a pool
// of N workers (mode "cpu-mt-N"), which gives the same merges and tokens (tests/test_bpe_tokenizer_mt.cpp).
// The CSV records N in its `threads` column.
//
// --device gpu (a build with -DUSE_CUDA=ON) runs the kernels of src/tokenizer/gpu_bpe.cu, which give the same merges
// and tokens again (tests/test_gpu_bpe.cu). --impl picks the naive or the optimized kernels (default optimized).
// Two modes per case: "gpu-naive" / "gpu-opt" is end to end (copies of the text and of the tokens over PCIe and the
// per-round readbacks included, like the CPU rows) and "gpu-naive-kernel" / "gpu-opt-kernel" is the time inside the
// kernels (CUDA events: counting, best pair and merge of every round, no copies). Encoding has the same two modes.
// --threads is for the CPU only.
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
#include "tokenizer/gpu_bpe.h"

namespace {

using tinyllm::bench::CommonOptions;
using tinyllm::bench::ResultTable;
using tinyllm::bench::Stats;

[[noreturn]] void printUsageAndExit() {
  std::fprintf(stderr,
               "usage: bench_tokenizer [--corpus PATH] [--merges PATH] [--runs N] [--warmup N] [--csv PATH]\n"
               "                       [--probe 0|1] [--case-runs key=N,...] [--threads N]\n"
               "                       [--device cpu|gpu] [--impl naive|optimized]\n");
  std::exit(2);
}

std::string readWholeFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("cannot read " + path);
  }
  return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

// Statistics of the last `runs` values (the earlier ones were warm-up runs).
Stats lastRunsStats(const std::vector<double>& values, int runs) {
  const std::vector<double> kept(values.end() - runs, values.end());
  return tinyllm::bench::summarize(kept);
}

}  // namespace

int main(int argumentCount, char** arguments) {
  try {
    CommonOptions options;
    std::string corpusPath = "data/corpus.txt";
    std::string mergesPath = "data/tokenizer/merges.txt";
    std::string device = "cpu";
    std::string impl = "optimized";
    bool threadsGiven = false;
    bool implGiven = false;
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
        threadsGiven = true;
        if (threads < 1 || threads > 256) {
          std::fprintf(stderr, "--threads must be between 1 and 256\n");
          return 2;
        }
      } else if (name == "--device") {
        if (value != "cpu" && value != "gpu") {
          std::fprintf(stderr, "error: --device must be cpu or gpu, not '%s'\n", value.c_str());
          return 2;
        }
        device = value;
      } else if (name == "--impl") {
        if (value != "naive" && value != "optimized") {
          std::fprintf(stderr, "error: --impl must be naive or optimized, not '%s'\n", value.c_str());
          return 2;
        }
        impl = value;
        implGiven = true;
      } else if (!tinyllm::bench::parseCommonOption(name, value, options)) {
        printUsageAndExit();
      }
    }
    const bool onGpu = device == "gpu";
    if (onGpu && threadsGiven) {
      std::fprintf(stderr, "error: --threads is for the CPU; it cannot be combined with --device gpu\n");
      return 2;
    }
    if (!onGpu && implGiven) {
      std::fprintf(stderr, "error: --impl selects the GPU kernels; it needs --device gpu\n");
      return 2;
    }
#ifndef USE_CUDA
    if (onGpu) {
      std::fprintf(stderr, "error: --device gpu needs a build with -DUSE_CUDA=ON (without it the kernels run as a "
                           "CPU emulation and the times mean nothing)\n");
      return 2;
    }
#endif
    const tinyllm::GpuImpl gpuImpl = impl == "naive" ? tinyllm::GpuImpl::Naive : tinyllm::GpuImpl::Optimized;

    const std::string corpus = readWholeFile(corpusPath);
    const double corpusMegabytes = static_cast<double>(corpus.size()) / 1e6;
    char megabytesText[32];
    std::snprintf(megabytesText, sizeof(megabytesText), "%.1f MB", corpusMegabytes);

    // 1 thread: no pool, the sequential functions. More: the same training and encoding through a pool.
    std::unique_ptr<tinyllm::ThreadPool> pool;
    if (threads > 1) {
      pool = std::make_unique<tinyllm::ThreadPool>(static_cast<size_t>(threads));
    }
    const std::string implementation = onGpu ? (gpuImpl == tinyllm::GpuImpl::Naive ? "gpu-naive" : "gpu-opt")
                                             : tinyllm::bench::cpuMode(threads);
    if (onGpu) {
      std::printf("device: gpu (%s)\n", implementation.c_str());
    } else {
      std::printf("threads: %d (%s)\n", threads, implementation.c_str());
    }

    ResultTable table;

    for (const unsigned int mergeCount : {256u, 512u, 768u}) {
      unsigned int learned = 0;
      std::vector<double> kernelTimes;  // GPU: time inside the kernels of every run (warm-up ones included)
      const Stats stats = tinyllm::bench::measureCase("train:" + std::to_string(mergeCount), options, [] {}, [&] {
        if (onGpu) {
          tinyllm::GpuBpeTimes phases;
          learned = static_cast<unsigned int>(tinyllm::trainBpeGpu(gpuImpl, corpus, mergeCount, &phases).merges.size());
          kernelTimes.push_back(phases.kernelMs());
        } else {
          learned = static_cast<unsigned int>(tinyllm::trainBpe(corpus, mergeCount, pool.get()).merges.size());
        }
      });
      if (learned != mergeCount) {
        std::fprintf(stderr, "warning: trainBpe learned %u merges instead of %u\n", learned, mergeCount);
      }
      if (!options.probe) {
        // 768 merges + 256 byte tokens = the vocabulary of 1024 of scenario S6.
        const std::string caseName = "BPE training, " + std::to_string(mergeCount) + " merges (vocab " +
                                     std::to_string(256 + mergeCount) + "), " + megabytesText;
        const std::string scenario = mergeCount == 768 ? "S6" : "tokenizer";
        table.add(scenario, caseName, implementation, stats, "ms", threads);
        if (onGpu) {
          table.add(scenario, caseName, implementation + "-kernel", lastRunsStats(kernelTimes, stats.runs), "ms", threads);
        }
        table.appendToCsv(options.csvPath);
      }
    }

    const tinyllm::BpeTokenizer tokenizer(tinyllm::loadMerges(mergesPath));
    size_t tokenCount = 0;
    std::vector<double> encodeKernelTimes;
    const Stats encodeStats = tinyllm::bench::measureCase("encode:full", options, [] {}, [&] {
      if (onGpu) {
        tinyllm::GpuBpeTimes phases;
        tokenCount = tinyllm::encodeGpu(gpuImpl, tokenizer.merges(), corpus, &phases).size();
        encodeKernelTimes.push_back(phases.kernelMs());
      } else {
        tokenCount = tokenizer.encode(corpus, pool.get()).size();
      }
    });
    if (!options.probe) {
      const std::string caseName = "BPE encoding, " + std::string(megabytesText) + ", " +
                                   std::to_string(tokenizer.merges().size()) + " merges";
      // The same rows for the end-to-end time and, on the GPU, for the time inside the kernels.
      std::vector<std::pair<std::string, Stats>> variants = {{implementation, encodeStats}};
      if (onGpu) {
        variants.push_back({implementation + "-kernel", lastRunsStats(encodeKernelTimes, encodeStats.runs)});
      }
      for (const auto& variant : variants) {
        table.add("tokenizer", caseName, variant.first, variant.second, "ms", threads);
        // Throughput from the same times: the fastest run gives the highest MB/s, so min and max swap.
        const double megabytes = corpusMegabytes;
        const double tokens = static_cast<double>(tokenCount);
        Stats megabytesPerSecond = variant.second;
        megabytesPerSecond.median = megabytes * 1000.0 / variant.second.median;
        megabytesPerSecond.min = megabytes * 1000.0 / variant.second.max;
        megabytesPerSecond.max = megabytes * 1000.0 / variant.second.min;
        Stats tokensPerSecond = variant.second;
        tokensPerSecond.median = tokens * 1000.0 / variant.second.median;
        tokensPerSecond.min = tokens * 1000.0 / variant.second.max;
        tokensPerSecond.max = tokens * 1000.0 / variant.second.min;
        table.add("tokenizer", caseName, variant.first, megabytesPerSecond, "MB/s", threads);
        table.add("tokenizer", caseName, variant.first, tokensPerSecond, "tokens/s", threads);
      }
      table.appendToCsv(options.csvPath);
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
