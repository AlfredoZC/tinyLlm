// Scenario S5: top-p sampling (p = 0.9) over a batch of rows of logits, batch 1 and 64, vocabulary 1024 by
// default. One run = pick one token for every row of the batch with one Sampler per request (softmax, sort,
// cumulative sum, cut at p, draw). The same program measures the three implementations:
//
//   bench_sampling [--device cpu|cpu-mt|gpu] [--impl naive|optimized] [--threads 8]
//                  [--vocabs 1024] [--batches 1,64] [--sampling topp|greedy|steps] [--top-k 0]
//                  [--runs 10] [--warmup 3] [--csv results/ours/cpu_seq/sampling.csv]
//                  [--probe 1] [--case-runs sampling:64=5]
//
//   cpu     sequential, one thread (mode cpu-seq)
//   cpu-mt  the rows of the batch split among --threads threads with parallelFor (mode cpu-mt-<threads>);
//           each request has its own Sampler, so the strips share nothing
//   gpu     GpuSampler (needs a build with -DUSE_CUDA=ON). Two rows per case: the kernel alone, timed with
//           CUDA events (mode gpu-<impl>-kernel), and end to end (mode gpu-<impl>-e2e): drawing the uniforms
//           with the request's generator, copying logits and parameters to the device, the kernel, and copying
//           the tokens back, timed with steady_clock like the CPU. <impl> is naive or opt.
//
// --sampling steps (gpu only) times each step kernel alone, naive and optimized, with CUDA events (scenario S5-steps).
// The crossover with the CPU is read from the e2e rows against cpu-seq and cpu-mt over --vocabs and --batches.
// Case keys (for --case-runs and --probe): sampling:<batch> for the default case (top-p, vocab 1024, top-k 0),
// sampling:<kind>:<vocab>:<batch> otherwise, plus ":kernel" for the kernel-only measurement.
//
// CSV: D26 (scenario,case,mode,median,min,max,unit,runs). Scenario S5 is top-p; greedy rows use S5-greedy.
// The case text of the default case is the one of results/torch/*.csv ("top-p 0.9, vocab 1024, batch 64").

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench_common.h"
#include "parallel/thread_pool.h"
#include "sampling/gpu_sampling.h"
#include "sampling/sampler.h"

namespace {

using tinyllm::bench::CommonOptions;
using tinyllm::bench::ResultTable;
using tinyllm::bench::Stats;

constexpr float TOP_P = 0.9f;

[[noreturn]] void printUsageAndExit() {
  std::fprintf(stderr,
               "usage: bench_sampling [--device cpu|cpu-mt|gpu] [--impl naive|optimized] [--threads N]\n"
               "                      [--vocabs V,V,...] [--batches B,B,...] [--sampling topp|greedy|steps] [--top-k K]\n"
               "                      [--runs N] [--warmup N] [--csv PATH] [--probe 0|1] [--case-runs key=N,...]\n");
  std::exit(2);
}

std::vector<int> parseIntList(const std::string& text) {
  std::vector<int> values;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    const int value = std::atoi(item.c_str());
    if (value < 1) {
      throw std::invalid_argument("bad list item '" + item + "' (expected positive integers separated by commas)");
    }
    values.push_back(value);
  }
  if (values.empty()) {
    throw std::invalid_argument("empty list");
  }
  return values;
}

struct Options {
  CommonOptions common;
  std::string device = "cpu";
  tinyllm::GpuImpl impl = tinyllm::GpuImpl::Optimized;
  int threads = 8;
  std::vector<int> vocabs = {1024};
  std::vector<int> batches = {1, 64};
  bool greedy = false;
  bool steps = false;  // time every GPU step kernel apart, naive and optimized
  int topK = 0;
};

// One Sampler per request, as the server would have: own seed, same parameters.
std::vector<tinyllm::Sampler> makeSamplers(int batch, const tinyllm::SamplingParams& base) {
  std::vector<tinyllm::Sampler> samplers;
  samplers.reserve(static_cast<size_t>(batch));
  for (int i = 0; i < batch; ++i) {
    tinyllm::SamplingParams params = base;
    params.seed = static_cast<uint32_t>(i + 1);
    samplers.emplace_back(params);
  }
  return samplers;
}

std::string caseText(const Options& options, int vocab, int batch) {
  std::string text = options.greedy ? "greedy" : "top-p 0.9";
  if (!options.greedy && options.topK > 0) {
    text += ", top-k " + std::to_string(options.topK);
  }
  return text + ", vocab " + std::to_string(vocab) + ", batch " + std::to_string(batch);
}

std::string caseKey(const Options& options, int vocab, int batch) {
  if (!options.greedy && options.topK == 0 && vocab == 1024) {
    return "sampling:" + std::to_string(batch);
  }
  std::string kind = options.greedy ? "greedy" : "topp";
  if (!options.greedy && options.topK > 0) {
    kind += std::to_string(options.topK);
  }
  return "sampling:" + kind + ":" + std::to_string(vocab) + ":" + std::to_string(batch);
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
      if (name == "--device") {
        options.device = value;
        if (value != "cpu" && value != "cpu-mt" && value != "gpu") {
          printUsageAndExit();
        }
      } else if (name == "--impl") {
        if (value == "naive") {
          options.impl = tinyllm::GpuImpl::Naive;
        } else if (value == "optimized") {
          options.impl = tinyllm::GpuImpl::Optimized;
        } else {
          printUsageAndExit();
        }
      } else if (name == "--threads") {
        options.threads = std::atoi(value.c_str());
        if (options.threads < 1) {
          printUsageAndExit();
        }
      } else if (name == "--vocabs") {
        options.vocabs = parseIntList(value);
      } else if (name == "--batches") {
        options.batches = parseIntList(value);
      } else if (name == "--sampling") {
        if (value != "topp" && value != "greedy" && value != "steps") {
          printUsageAndExit();
        }
        options.greedy = value == "greedy";
        options.steps = value == "steps";
      } else if (name == "--top-k") {
        options.topK = std::atoi(value.c_str());
        if (options.topK < 0) {
          printUsageAndExit();
        }
      } else if (!tinyllm::bench::parseCommonOption(name, value, options.common)) {
        printUsageAndExit();
      }
    }
#ifndef USE_CUDA
    if (options.device == "gpu" || options.steps) {
      std::fprintf(stderr, "error: --device gpu needs a build with -DUSE_CUDA=ON (without it the kernels run as a "
                           "CPU emulation and the times mean nothing)\n");
      return 2;
    }
#endif

    if (options.steps) {
      // Each step kernel on its own, naive and optimized, on [batch, vocab] random logits: the numbers behind the
      // comparison of the report. Scenario S5-steps, mode gpu-naive or gpu-opt, case "<step>, vocab V, batch B".
      ResultTable stepTable;
      for (const int vocab : options.vocabs) {
        for (const int batch : options.batches) {
          if (vocab > tinyllm::GPU_SAMPLING_MAX_VOCAB) {
            continue;
          }
          for (const tinyllm::GpuImpl impl : {tinyllm::GpuImpl::Naive, tinyllm::GpuImpl::Optimized}) {
            const int runs = options.common.probe ? 1 : options.common.runs;
            const int warmup = options.common.probe ? 0 : options.common.warmup;
            for (const tinyllm::GpuStepTime& step : tinyllm::gpu_step_times(impl, batch, vocab, runs, warmup)) {
              Stats stats;
              stats.median = step.median;
              stats.min = step.min;
              stats.max = step.max;
              stats.runs = step.runs;
              stepTable.add("S5-steps", std::string(step.step) + ", vocab " + std::to_string(vocab) + ", batch " +
                                            std::to_string(batch),
                            impl == tinyllm::GpuImpl::Naive ? "gpu-naive" : "gpu-opt", stats, "ms");
            }
          }
        }
      }
      stepTable.appendToCsv(options.common.csvPath);
      return 0;
    }

    tinyllm::SamplingParams base;
    base.temperature = options.greedy ? 0.0f : 1.0f;
    base.topP = options.greedy ? 1.0f : TOP_P;
    base.topK = options.topK;

    const std::string cpuMode = options.device == "cpu" ? "cpu-seq" : "cpu-mt-" + std::to_string(options.threads);
    const std::string gpuMode = std::string("gpu-") + (options.impl == tinyllm::GpuImpl::Naive ? "naive" : "opt");
    const std::string scenario = options.greedy ? "S5-greedy" : "S5";

    std::unique_ptr<tinyllm::ThreadPool> pool;
    if (options.device == "cpu-mt") {
      pool = std::make_unique<tinyllm::ThreadPool>(static_cast<size_t>(options.threads));
    }
    std::unique_ptr<tinyllm::GpuSampler> gpu;
    if (options.device == "gpu") {
      gpu = std::make_unique<tinyllm::GpuSampler>(options.impl);
    }

    ResultTable table;
    for (const int vocab : options.vocabs) {
      for (const int batch : options.batches) {
        if (options.device == "gpu" && !options.greedy && vocab > tinyllm::GPU_SAMPLING_MAX_VOCAB) {
          std::printf("  skipped: %s (the GPU sampler keeps a row in shared memory, up to %d logits)\n",
                      caseText(options, vocab, batch).c_str(), tinyllm::GPU_SAMPLING_MAX_VOCAB);
          continue;
        }
        // Logits drawn from a normal distribution, like torch.randn in the PyTorch baseline.
        std::mt19937 generator(12345);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::vector<float> logits(static_cast<size_t>(batch) * vocab);
        for (float& value : logits) {
          value = normal(generator);
        }
        std::vector<int> tokens(static_cast<size_t>(batch));
        std::vector<tinyllm::Sampler> samplers = makeSamplers(batch, base);
        std::vector<tinyllm::Sampler*> pointers;
        for (tinyllm::Sampler& sampler : samplers) {
          pointers.push_back(&sampler);
        }
        const std::string key = caseKey(options, vocab, batch);
        const std::string text = caseText(options, vocab, batch);

        if (options.device == "gpu") {
          // End to end: uniforms from the request generators, copies in, kernel, copies out.
          const Stats endToEnd = tinyllm::bench::measureCase(key, options.common, [] {}, [&] {
            gpu->sampleRequests(pointers.data(), logits.data(), batch, vocab, tokens.data());
          });
          // Kernel alone: the inputs are uploaded once and every run launches the kernel again; the time of a
          // run is the one the CUDA events measure (the wall time measureCase takes is ignored).
          std::vector<tinyllm::SamplingParams> rowParams(static_cast<size_t>(batch), base);
          const std::vector<float> uniforms(static_cast<size_t>(batch), 0.5f);
          gpu->upload(logits.data(), batch, vocab, rowParams.data(), uniforms.data());
          std::vector<double> kernelTimes;
          const Stats wall = tinyllm::bench::measureCase(key + ":kernel", options.common, [] {},
                                                         [&] { kernelTimes.push_back(gpu->run()); });
          kernelTimes.erase(kernelTimes.begin(), kernelTimes.end() - wall.runs);
          const Stats kernel = tinyllm::bench::summarize(kernelTimes);
          if (!options.common.probe) {
            table.add(scenario, text, gpuMode + "-kernel", kernel, "ms");
            table.add(scenario, text, gpuMode + "-e2e", endToEnd, "ms");
          }
        } else {
          const Stats stats = tinyllm::bench::measureCase(key, options.common, [] {}, [&] {
            if (pool) {
              tinyllm::parallelFor(*pool, 0, batch, [&](int from, int to) {
                tinyllm::sample_requests(pointers.data() + from, logits.data() + static_cast<size_t>(from) * vocab,
                                         to - from, vocab, tokens.data() + from);
              });
            } else {
              tinyllm::sample_requests(pointers.data(), logits.data(), batch, vocab, tokens.data());
            }
          });
          if (!options.common.probe) {
            table.add(scenario, text, cpuMode, stats, "ms");
          }
        }
      }
    }
    table.appendToCsv(options.common.csvPath);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
