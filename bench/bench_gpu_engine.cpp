// Benchmarks of the GPU engine (labels GPU-naive and GPU-opt) for the report: kernel by kernel, prefill, decode,
// batching and the PCIe copies. A build with -DUSE_CUDA=ON is needed (without it the kernels run emulated with
// threads and the times mean nothing, so the program refuses to start; the only exception is --impl none with
// --part kernels, which runs nothing on the GPU).
//
//   bench_gpu_engine [--part kernels,linear,prefill,decode,nokv,batch,pcie] [--impl both|naive|optimized|none]
//                    [--export export/trained] [--val data/val.bin] [--lengths 32,128,512,2048]
//                    [--batches 1,4,16,64] [--batch-context 128] [--ops linear,attention,...] [--cpu 1]
//                    [--cpu-mt 2,4,8,...] [--runs 10] [--warmup 3] [--csv PATH] [--probe 0|1]
//                    [--case-runs key=N,...] [--preliminary 1]
//
// --impl none (only with --part kernels) skips every GPU row, so the CPU rows (--cpu, --cpu-mt) can be measured
// alone, without timing the GPU again.
//
// Parts (default kernels,prefill,decode,batch,pcie):
//   kernels  every kernel family of gpu_ops.h, Naive and Optimized, on a ladder of sizes from tiny to the largest of
//            the model. Two rows per case, like bench_sampling: mode gpu-<impl>-kernel is the kernel alone timed with
//            CUDA events and gpu-<impl>-e2e is the call from the host including the copy of every input to the device
//            and of the result back (steady_clock). With --cpu 1 (default) the same operation runs on the CPU
//            (mode cpu-seq, the functions of cpu_ops.h) so the crossover size reads straight from the table. <impl>
//            is naive or opt. With --cpu-mt LIST (thread counts, default none) the operations that have a parallel
//            version in cpu_ops_mt.h (linear, unembed, attention, attention_prefill) also get a row cpu-mt-<T> per
//            thread count T, with T in the threads column, so the crossover against CPU-mt reads from the table
//            too. The other operations (embedding, layer_norm, conv, conv_decode, gelu, residual_add) stay
//            sequential in the CPU-mt engine by design, so for those CPU-mt is CPU-seq and they get no cpu-mt row.
//            Before timing, every cpu-mt case is run once sequentially and once in parallel on the same inputs and
//            the outputs must be bit-identical (cpu_ops_mt.h guarantees it); otherwise the program stops with an error.
//            The GPU rows of every case are timed first and the CPU rows after all of them, so a long CPU case never
//            leaves the GPU idle right before a GPU measurement (P77).
//   linear   the Optimized linear with the warp-per-output kernel and with the tiled one for 1 to 8 rows (E16).
//   prefill  time to first token of a prompt of L tokens on the model of --export (scenario S3 on scale_1024x12).
//   decode   ms per token with the KV cache at context L (scenarios S1 and S2 add the sampling on the CPU and are
//            measured by bench_engine --device gpu; here the step alone). Extra rows split the step into
//            kernels (CUDA events), upload of the token and download of the logits.
//   nokv     ms per token without a KV cache: the whole sequence of L tokens runs again (GpuEngine::forwardLastLogits).
//   batch    decode steps of B requests at once (B = 1, 4, 16, 64) at context --batch-context: ms per step, tokens per
//            second and the KV memory of the batch. A batch that does not fit in the device memory is skipped.
//   pcie     host-to-device copy of the weights (and the time the engine constructor takes), device-to-host copy of
//            the logits of a decode step for batch 1, 4, 16 and 64, from pageable memory.
//
// Method: the median of --runs (10) runs after --warmup (3), with minimum and maximum (D25); CSV of D26
// (scenario,case,mode,median,min,max,unit,runs,threads). With --preliminary 1 (the default, until the final
// measurements are made on an idle machine) every scenario name gets the suffix "-prelim", so these rows can never be
// mixed with final ones, and a banner says so.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

#include "bench_common.h"
#include "model/cpu_ops.h"
#include "model/cpu_ops_mt.h"
#include "model/gpu_engine.h"
#include "model/kernels/gpu_ops.h"
#include "model/weights.h"
#include "parallel/thread_pool.h"
#include "tokenizer/bpe_tokenizer.h"

namespace {

using tinyllm::GpuImpl;
using tinyllm::bench::CommonOptions;
using tinyllm::bench::ResultTable;
using tinyllm::bench::Stats;

struct Options {
  CommonOptions common;
  std::string parts = "kernels,prefill,decode,batch,pcie";
  std::string implChoice = "both";
  std::string exportDir = "export/trained";
  std::string valPath = "data/val.bin";
  std::string lengths;  // empty: 32,128,512,2048
  std::vector<int> batches = {1, 4, 16, 64};
  int batchContext = 128;
  std::string ops;  // empty: every kernel family
  std::vector<int> cpuMt;  // thread counts of the CPU-mt rows; empty: none
  bool cpu = true;
  bool preliminary = true;
};

[[noreturn]] void printUsageAndExit() {
  std::fprintf(stderr,
               "usage: bench_gpu_engine [--part kernels,linear,prefill,decode,nokv,batch,pcie] [--impl both|naive|optimized|none]\n"
               "                        [--export DIR] [--val PATH] [--lengths L,L,...] [--batches B,B,...]\n"
               "                        [--batch-context L] [--ops op,op,...] [--cpu 0|1] [--cpu-mt T,T,...]\n"
               "                        [--preliminary 0|1]\n"
               "                        [--runs N] [--warmup N] [--csv PATH] [--probe 0|1] [--case-runs key=N,...]\n");
  std::exit(2);
}

std::vector<int> parseList(const std::string& text) {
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

// Thread counts of --cpu-mt: every item must be digits only, from 1 to 1024 (an empty item, a sign, a space or a
// letter is an error, unlike parseList, which lets atoi turn text into 0 and misses a trailing comma). One pool per
// item lives for the whole run, so a repeated count is refused and the counts together may not pass 1024 threads.
std::vector<int> parseThreadList(const std::string& text) {
  constexpr long MAX_TOTAL_THREADS = 1024;
  std::vector<int> values;
  long total = 0;
  size_t begin = 0;
  while (true) {
    const size_t end = text.find(',', begin);
    const std::string item = text.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
    const bool digitsOnly = !item.empty() && item.size() <= 4 &&
                            std::all_of(item.begin(), item.end(), [](char c) { return c >= '0' && c <= '9'; });
    const long value = digitsOnly ? std::strtol(item.c_str(), nullptr, 10) : 0;
    if (!digitsOnly || value < 1 || value > 1024) {
      throw std::invalid_argument("--cpu-mt: bad thread count '" + item +
                                  "' (expected whole numbers from 1 to 1024 separated by commas)");
    }
    if (std::find(values.begin(), values.end(), static_cast<int>(value)) != values.end()) {
      throw std::invalid_argument("--cpu-mt: thread count " + item + " is repeated");
    }
    total += value;
    if (total > MAX_TOTAL_THREADS) {
      throw std::invalid_argument("--cpu-mt: the thread counts add up to more than " +
                                  std::to_string(MAX_TOTAL_THREADS) + " threads (one pool per count runs at once)");
    }
    values.push_back(static_cast<int>(value));
    if (end == std::string::npos) {
      break;
    }
    begin = end + 1;
  }
  return values;
}

bool contains(const std::string& commaSeparated, const std::string& word) {
  std::stringstream stream(commaSeparated);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (item == word) {
      return true;
    }
  }
  return false;
}

std::string exportName(std::string path) {
  while (!path.empty() && (path.back() == '/' || path.back() == '\\')) {
    path.pop_back();
  }
  const size_t slash = path.find_last_of("/\\");
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

const char* implTag(GpuImpl impl) {
  return impl == GpuImpl::Naive ? "naive" : "opt";
}

std::vector<GpuImpl> implsOf(const Options& options) {
  if (options.implChoice == "naive") {
    return {GpuImpl::Naive};
  }
  if (options.implChoice == "optimized") {
    return {GpuImpl::Optimized};
  }
  if (options.implChoice == "none") {
    return {};
  }
  return {GpuImpl::Naive, GpuImpl::Optimized};
}

// Row sink: adds the "-prelim" suffix and writes the CSV after every row.
class Rows {
 public:
  Rows(const Options& options) : options_(options) {}
  void add(const std::string& scenario, const std::string& caseText, const std::string& mode, const Stats& stats,
           const std::string& unit, int threads = 1) {
    table_.add(options_.preliminary ? scenario + "-prelim" : scenario, caseText, mode, stats, unit, threads);
    table_.appendToCsv(options_.common.csvPath);
  }

 private:
  const Options& options_;
  ResultTable table_;
};

Stats statsOf(const std::vector<double>& values) {
  return tinyllm::bench::summarize(values);
}

// ---- kernels ----

// The CPU version of a kernel case, with the amount of work (multiply-adds, roughly) to decide how many runs it gets.
struct CpuCase {
  std::function<void()> run;
  double work = 0.0;
};

std::vector<float> randomFloats(size_t count, unsigned seed) {
  std::mt19937 generator(seed);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<float> values(count);
  for (float& value : values) {
    value = uniform(generator);
  }
  return values;
}

// Holds the buffers of a CPU case alive inside the std::function.
struct CpuBuffers {
  std::vector<std::vector<float>> arrays;
  CpuBuffers() { arrays.reserve(16); }  // add() hands out references: the vector must never reallocate
  std::vector<float>& add(size_t count, unsigned salt) {
    arrays.push_back(randomFloats(count, 1000 + salt + static_cast<unsigned>(arrays.size())));
    return arrays.back();
  }
};

CpuCase buildCpuCase(const std::string& op, const tinyllm::GpuOpShape& s) {
  auto buffers = std::make_shared<CpuBuffers>();
  const size_t rows = static_cast<size_t>(s.rows);
  const size_t in = static_cast<size_t>(s.in);
  const size_t out = static_cast<size_t>(s.out);
  CpuCase c;
  if (op == "embedding") {
    const int vocab = s.out;
    std::vector<float>& tok = buffers->add(static_cast<size_t>(vocab) * in, 1);
    std::vector<float>& pos = buffers->add(rows * in, 2);
    std::vector<float>& x = buffers->add(rows * in, 3);
    auto tokens = std::make_shared<std::vector<uint16_t>>(rows);
    for (size_t i = 0; i < rows; ++i) {
      (*tokens)[i] = static_cast<uint16_t>((i * 7 + 3) % static_cast<size_t>(vocab));
    }
    c.run = [buffers, tokens, &tok, &pos, &x, s] {
      tinyllm::embedding_lookup_sequential(tok.data(), pos.data(), tokens->data(), s.rows, 0, s.in, x.data());
    };
    c.work = static_cast<double>(rows * in);
  } else if (op == "layer_norm") {
    std::vector<float>& x = buffers->add(rows * in, 1);
    std::vector<float>& gamma = buffers->add(in, 2);
    std::vector<float>& beta = buffers->add(in, 3);
    std::vector<float>& y = buffers->add(rows * in, 4);
    c.run = [buffers, &x, &gamma, &beta, &y, s] {
      tinyllm::layer_norm_sequential(x.data(), gamma.data(), beta.data(), y.data(), s.rows, s.in, 1e-5f);
    };
    c.work = 3.0 * rows * in;
  } else if (op == "linear" || op == "unembed") {
    std::vector<float>& x = buffers->add(rows * in, 1);
    std::vector<float>& w = buffers->add(out * in, 2);
    std::vector<float>& b = buffers->add(out, 3);
    std::vector<float>& y = buffers->add(rows * out, 4);
    const bool bias = op == "linear";
    c.run = [buffers, &x, &w, &b, &y, s, bias] {
      if (s.rows == 1) {
        tinyllm::linear_vector_sequential(x.data(), w.data(), bias ? b.data() : nullptr, y.data(), s.in, s.out);
      } else {
        tinyllm::linear_sequential(x.data(), w.data(), bias ? b.data() : nullptr, y.data(), s.rows, s.in, s.out);
      }
    };
    c.work = static_cast<double>(rows * in * out);
  } else if (op == "conv") {
    const size_t width = static_cast<size_t>(s.conv_width);
    std::vector<float>& x = buffers->add(rows * in, 1);
    std::vector<float>& w = buffers->add(in * width, 2);
    std::vector<float>& b = buffers->add(in, 3);
    std::vector<float>& history = buffers->add((width - 1) * in + 1, 4);
    std::vector<float>& y = buffers->add(rows * in, 5);
    c.run = [buffers, &x, &w, &b, &history, &y, s] {
      tinyllm::causal_conv1d_sequential(x.data(), w.data(), b.data(), history.data(), y.data(), s.rows, s.in,
                                        s.conv_width);
    };
    c.work = static_cast<double>(rows * in * width);
  } else if (op == "conv_decode") {
    const size_t width = static_cast<size_t>(s.conv_width);
    std::vector<float>& x = buffers->add(rows * in, 1);
    std::vector<float>& w = buffers->add(in * width, 2);
    std::vector<float>& b = buffers->add(in, 3);
    std::vector<float>& history = buffers->add(rows * (width - 1) * in + 1, 4);
    std::vector<float>& y = buffers->add(rows * in, 5);
    c.run = [buffers, &x, &w, &b, &history, &y, s] {
      const size_t stride = static_cast<size_t>(s.conv_width - 1) * static_cast<size_t>(s.in);
      for (int r = 0; r < s.rows; ++r) {
        float* slotHistory = &history[static_cast<size_t>(r) * stride];
        tinyllm::causal_conv1d_sequential(&x[static_cast<size_t>(r) * s.in], w.data(), b.data(), slotHistory,
                                          &y[static_cast<size_t>(r) * s.in], 1, s.in, s.conv_width);
        tinyllm::conv_history_update_sequential(&x[static_cast<size_t>(r) * s.in], slotHistory, 1, s.in, s.conv_width);
      }
    };
    c.work = static_cast<double>(rows * in * width);
  } else if (op == "gelu") {
    std::vector<float>& x = buffers->add(rows * in, 1);
    std::vector<float>& y = buffers->add(rows * in, 2);
    c.run = [buffers, &x, &y, s] { tinyllm::gelu_sequential(x.data(), y.data(), s.rows * s.in); };
    c.work = 8.0 * rows * in;
  } else if (op == "residual_add") {
    std::vector<float>& x = buffers->add(rows * in, 1);
    std::vector<float>& y = buffers->add(rows * in, 2);
    c.run = [buffers, &x, &y, s] { tinyllm::residual_add_sequential(x.data(), y.data(), s.rows * s.in); };
    c.work = static_cast<double>(rows * in);
  } else if (op == "attention" || op == "attention_prefill") {
    const bool prefill = op == "attention_prefill";
    const int queries = prefill ? s.rows : s.batch;
    const int d_model = s.num_heads * s.head_dim;
    const size_t cacheFloats = static_cast<size_t>(prefill ? 1 : s.batch) * s.num_heads * s.context * s.head_dim;
    std::vector<float>& q = buffers->add(static_cast<size_t>(queries) * d_model, 1);
    std::vector<float>& k = buffers->add(cacheFloats, 2);
    std::vector<float>& v = buffers->add(cacheFloats, 3);
    std::vector<float>& out_ = buffers->add(static_cast<size_t>(queries) * d_model, 4);
    std::vector<float>& scores = buffers->add(static_cast<size_t>(s.context) + 1, 5);
    c.run = [buffers, &q, &k, &v, &out_, &scores, s, prefill, d_model] {
      const size_t slotFloats = static_cast<size_t>(s.num_heads) * s.context * s.head_dim;
      if (prefill) {
        tinyllm::attention_sequential(q.data(), k.data(), v.data(), out_.data(), scores.data(), s.rows, 0, s.context,
                                      s.num_heads, s.head_dim, s.window);
      } else {
        for (int r = 0; r < s.batch; ++r) {
          tinyllm::attention_sequential(&q[static_cast<size_t>(r) * d_model], &k[static_cast<size_t>(r) * slotFloats],
                                        &v[static_cast<size_t>(r) * slotFloats], &out_[static_cast<size_t>(r) * d_model],
                                        scores.data(), 1, s.context - 1, s.context, s.num_heads, s.head_dim, s.window);
        }
      }
    };
    c.work = 2.0 * queries * s.num_heads * s.head_dim * (prefill ? s.context / 2.0 : s.context);
  } else {
    throw std::invalid_argument("unknown operation " + op);
  }
  return c;
}

// The CPU-mt version of a kernel case: the sequential and the parallel function of cpu_ops_mt.h on the same inputs
// (same buffers and seeds as buildCpuCase). `exec` takes the pool so one set of buffers serves every thread count
// (the attention inputs of the largest cases are over a gigabyte). Empty `exec`: the operation has no parallel
// version.
struct CpuMtCase {
  std::function<void(bool parallel, tinyllm::ThreadPool& pool)> exec;
  std::function<std::vector<float>&()> output;
  double work = 0.0;
};

// maxThreads is the largest pool that will run the case: it sizes the scores scratch of attention_parallel.
CpuMtCase buildCpuMtCase(const std::string& op, const tinyllm::GpuOpShape& s, size_t maxThreads) {
  auto buffers = std::make_shared<CpuBuffers>();
  const size_t rows = static_cast<size_t>(s.rows);
  const size_t in = static_cast<size_t>(s.in);
  const size_t out = static_cast<size_t>(s.out);
  CpuMtCase c;
  if (op == "linear" || op == "unembed") {
    // Same as buildCpuCase: unembed is timed as a linear without bias, so the work is identical. unembed_parallel
    // is a matrix-vector product (one row only), it would not cover the cases with several rows.
    std::vector<float>& x = buffers->add(rows * in, 1);
    std::vector<float>& w = buffers->add(out * in, 2);
    std::vector<float>& b = buffers->add(out, 3);
    std::vector<float>& y = buffers->add(rows * out, 4);
    const bool bias = op == "linear";
    c.exec = [buffers, &x, &w, &b, &y, s, bias](bool parallel, tinyllm::ThreadPool& pool) {
      const float* biasData = bias ? b.data() : nullptr;
      if (s.rows == 1) {
        if (parallel) {
          tinyllm::linear_vector_parallel(pool, x.data(), w.data(), biasData, y.data(), s.in, s.out);
        } else {
          tinyllm::linear_vector_sequential(x.data(), w.data(), biasData, y.data(), s.in, s.out);
        }
      } else if (parallel) {
        tinyllm::linear_parallel(pool, x.data(), w.data(), biasData, y.data(), s.rows, s.in, s.out);
      } else {
        tinyllm::linear_sequential(x.data(), w.data(), biasData, y.data(), s.rows, s.in, s.out);
      }
    };
    c.output = [buffers, &y]() -> std::vector<float>& { return y; };
    c.work = static_cast<double>(rows * in * out);
  } else if (op == "attention" || op == "attention_prefill") {
    const bool prefill = op == "attention_prefill";
    const int queries = prefill ? s.rows : s.batch;
    const int d_model = s.num_heads * s.head_dim;
    const size_t cacheFloats = static_cast<size_t>(prefill ? 1 : s.batch) * s.num_heads * s.context * s.head_dim;
    std::vector<float>& q = buffers->add(static_cast<size_t>(queries) * d_model, 1);
    std::vector<float>& k = buffers->add(cacheFloats, 2);
    std::vector<float>& v = buffers->add(cacheFloats, 3);
    std::vector<float>& out_ = buffers->add(static_cast<size_t>(queries) * d_model, 4);
    // attention_parallel needs pool.size() * (first_query_position + num_queries) floats: context for a decode
    // step (position context - 1, one query) and rows == context for a prefill (position 0). The sequential
    // function needs context + 1.
    std::vector<float>& scores = buffers->add(maxThreads * static_cast<size_t>(s.context) + 1, 5);
    c.exec = [buffers, &q, &k, &v, &out_, &scores, s, prefill, d_model](bool parallel, tinyllm::ThreadPool& pool) {
      const size_t slotFloats = static_cast<size_t>(s.num_heads) * s.context * s.head_dim;
      if (prefill) {
        if (parallel) {
          tinyllm::attention_parallel(pool, q.data(), k.data(), v.data(), out_.data(), scores.data(), s.rows, 0,
                                      s.context, s.num_heads, s.head_dim, s.window);
        } else {
          tinyllm::attention_sequential(q.data(), k.data(), v.data(), out_.data(), scores.data(), s.rows, 0, s.context,
                                        s.num_heads, s.head_dim, s.window);
        }
        return;
      }
      for (int r = 0; r < s.batch; ++r) {
        const float* qr = &q[static_cast<size_t>(r) * d_model];
        const float* kr = &k[static_cast<size_t>(r) * slotFloats];
        const float* vr = &v[static_cast<size_t>(r) * slotFloats];
        float* outr = &out_[static_cast<size_t>(r) * d_model];
        if (parallel) {
          tinyllm::attention_parallel(pool, qr, kr, vr, outr, scores.data(), 1, s.context - 1, s.context, s.num_heads,
                                      s.head_dim, s.window);
        } else {
          tinyllm::attention_sequential(qr, kr, vr, outr, scores.data(), 1, s.context - 1, s.context, s.num_heads,
                                        s.head_dim, s.window);
        }
      }
    };
    c.output = [buffers, &out_]() -> std::vector<float>& { return out_; };
    c.work = 2.0 * queries * s.num_heads * s.head_dim * (prefill ? s.context / 2.0 : s.context);
  }
  return c;
}

// Runs the case sequentially and in parallel (not timed) and requires bit-identical outputs.
void requireSameOutput(const CpuMtCase& c, tinyllm::ThreadPool& pool, const std::string& text, int threads) {
  std::vector<float>& output = c.output();
  c.exec(false, pool);
  const std::vector<float> expected = output;
  std::fill(output.begin(), output.end(), 12345.0f);  // a parallel version that skips an element would show
  c.exec(true, pool);
  if (output.size() != expected.size() ||
      std::memcmp(output.data(), expected.data(), expected.size() * sizeof(float)) != 0) {
    throw std::runtime_error("cpu-mt-" + std::to_string(threads) + " gives a different result than cpu-seq in case '" +
                             text + "'");
  }
}

std::string shapeText(const std::string& op, const tinyllm::GpuOpShape& s) {
  std::string text = op + " ";
  if (op == "linear" || op == "unembed") {
    text += "rows " + std::to_string(s.rows) + ", in " + std::to_string(s.in) + ", out " + std::to_string(s.out);
  } else if (op == "attention" || op == "attention_prefill") {
    text += (op == "attention" ? "batch " + std::to_string(s.batch) + ", context " + std::to_string(s.context)
                               : "queries " + std::to_string(s.rows));
    text += ", heads " + std::to_string(s.num_heads) + "x" + std::to_string(s.head_dim);
    if (op == "attention_prefill") {
      text += ", context " + std::to_string(s.context);
    }
    text += ", window " + std::to_string(s.window);
  } else if (op == "conv_decode") {
    text += "batch " + std::to_string(s.rows) + ", d_model " + std::to_string(s.in);
  } else if (op == "embedding") {
    text += "rows " + std::to_string(s.rows) + ", d_model " + std::to_string(s.in) + ", vocab " + std::to_string(s.out);
  } else {
    text += "rows " + std::to_string(s.rows) + ", d_model " + std::to_string(s.in);
  }
  return text;
}

// The ladder of sizes of every kernel family: from a single token to the largest shape of the scaling models.
std::vector<tinyllm::GpuOpShape> shapesOf(const std::string& op) {
  using tinyllm::GpuOpShape;
  std::vector<GpuOpShape> shapes;
  auto add = [&](int rows, int in, int out) {
    GpuOpShape s;
    s.rows = rows;
    s.in = in;
    s.out = out;
    shapes.push_back(s);
  };
  if (op == "embedding") {
    for (const int d : {256, 1024}) {
      for (const int rows : {1, 64, 512}) {
        add(rows, d, 1024);
      }
    }
  } else if (op == "layer_norm" || op == "conv" || op == "gelu" || op == "residual_add") {
    for (const int d : {256, 1024}) {
      for (const int rows : {1, 16, 128, 512, 2048}) {
        add(rows, op == "gelu" ? 4 * d : d, d);
      }
    }
  } else if (op == "conv_decode") {
    for (const int d : {256, 1024}) {
      for (const int rows : {1, 16, 64}) {
        add(rows, d, d);
      }
    }
  } else if (op == "linear") {
    const int pairs[][2] = {{256, 768}, {256, 1024}, {1024, 256}, {1024, 3072}, {1024, 4096}};
    for (const auto& pair : pairs) {
      for (const int rows : {1, 4, 16, 128, 512}) {
        add(rows, pair[0], pair[1]);
      }
    }
  } else if (op == "unembed") {
    for (const int d : {256, 1024}) {
      for (const int rows : {1, 16, 128}) {
        add(rows, d, 1024);
      }
    }
  } else if (op == "attention") {
    for (const int heads : {4, 16}) {
      for (const int context : {32, 256, 1024, 2048}) {
        for (const int batch : {1, 16, 64}) {
          for (const int window : {0, 128}) {
            if (window > 0 && context <= window) {
              continue;
            }
            GpuOpShape s;
            s.num_heads = heads;
            s.head_dim = 64;
            s.context = context;
            s.batch = batch;
            s.window = window;
            if (static_cast<double>(batch) * heads * context * 64 * 4 * 2 > 1.5e9) {
              continue;  // the cache of the case would not fit with the rest in 6 GB
            }
            shapes.push_back(s);
          }
        }
      }
    }
  } else if (op == "attention_prefill") {
    for (const int heads : {4, 16}) {
      for (const int rows : {32, 128, 256, 512, 1024, 2048}) {
        for (const int window : {0, 128}) {
          if (window > 0 && rows <= window) {
            continue;
          }
          GpuOpShape s;
          s.rows = rows;
          s.num_heads = heads;
          s.head_dim = 64;
          s.context = rows;
          s.window = window;
          shapes.push_back(s);
        }
      }
    }
  }
  return shapes;
}

void benchKernels(const Options& options, Rows& rows) {
  const CommonOptions& common = options.common;
  // One pool per thread count, created once and reused by every case (a pool starts its workers when it is built).
  std::vector<std::unique_ptr<tinyllm::ThreadPool>> pools;
  size_t maxThreads = 1;
  for (const int threads : options.cpuMt) {
    pools.push_back(std::make_unique<tinyllm::ThreadPool>(static_cast<size_t>(threads)));
    maxThreads = std::max(maxThreads, static_cast<size_t>(threads));
  }
  // Two passes over the cases: every GPU row first, then every CPU row. Timing the CPU reference of a case leaves the
  // GPU idle for up to seconds (the largest CPU-seq linear takes about one second a run), and the clocks it lowers in
  // that time are not back within the warm-up runs of the next case: with GPU and CPU alternating case by case, the
  // short kernels after a long CPU case ran 2 to 10 times slower (P77).
  for (const bool gpuPass : {true, false}) {
    for (const std::string& op : tinyllm::gpu_op_names()) {
      if (!options.ops.empty() && !contains(options.ops, op)) {
        continue;
      }
      for (const tinyllm::GpuOpShape& shape : shapesOf(op)) {
        const std::string text = shapeText(op, shape);
        const std::string key = "kernel:" + text;
        int runs = common.runs;
        for (const tinyllm::bench::CaseRuns& entry : common.caseRuns) {
          if (entry.key == key) {
            runs = entry.runs;
          }
        }
        if (common.probe) {
          runs = 1;
        }
        for (const GpuImpl impl : gpuPass ? implsOf(options) : std::vector<GpuImpl>{}) {
          const tinyllm::GpuOpTime time =
              tinyllm::gpu_time_op(op, impl, shape, runs, common.probe ? 0 : common.warmup);
          if (common.probe) {
            std::printf("PROBE %s %.3f\n", key.c_str(), time.e2e_median);
            continue;
          }
          Stats kernel;
          kernel.median = time.kernel_median;
          kernel.min = time.kernel_min;
          kernel.max = time.kernel_max;
          kernel.runs = time.runs;
          Stats e2e;
          e2e.median = time.e2e_median;
          e2e.min = time.e2e_min;
          e2e.max = time.e2e_max;
          e2e.runs = time.runs;
          rows.add("kernel", text, std::string("gpu-") + implTag(impl) + "-kernel", kernel, "ms");
          rows.add("kernel", text, std::string("gpu-") + implTag(impl) + "-e2e", e2e, "ms");
        }
        if (gpuPass) {
          continue;
        }
        if (options.cpu && !common.probe) {
          const CpuCase cpuCase = buildCpuCase(op, shape);
          // The slowest CPU cases (more than 5e8 multiply-adds) get 3 runs, like the slowest cases of bench_engine.
          const int cpuRuns = cpuCase.work > 5e8 ? 3 : runs;
          const Stats stats = tinyllm::bench::measure(cpuCase.run, 1, cpuRuns);
          rows.add("kernel", text, "cpu-seq", stats, "ms");
        }
        if (!pools.empty() && !common.probe) {
          const CpuMtCase mtCase = buildCpuMtCase(op, shape, maxThreads);
          if (mtCase.exec) {
            const int mtRuns = mtCase.work > 5e8 ? 3 : runs;  // same rule as cpu-seq
            for (size_t i = 0; i < pools.size(); ++i) {
              tinyllm::ThreadPool& pool = *pools[i];
              requireSameOutput(mtCase, pool, text, options.cpuMt[i]);
              const Stats stats = tinyllm::bench::measure([&] { mtCase.exec(true, pool); }, 1, mtRuns);
              rows.add("kernel", text, "cpu-mt-" + std::to_string(options.cpuMt[i]), stats, "ms", options.cpuMt[i]);
            }
          }
        }
      }
    }
  }
}

// ---- engine parts ----

struct Model {
  std::string name;
  tinyllm::ModelWeights weights;
  std::vector<uint16_t> promptPool;
};

Model loadModel(const Options& options) {
  Model model;
  model.name = exportName(options.exportDir);
  model.weights = tinyllm::loadWeights(options.exportDir + "/weights.bin");
  const tinyllm::ModelConfig& config = model.weights.config;
  const std::vector<tinyllm::TokenId> valTokens = tinyllm::readTokenFile(options.valPath);
  if (static_cast<int>(valTokens.size()) < config.context) {
    throw std::runtime_error(options.valPath + " has fewer tokens than the context of the model");
  }
  model.promptPool.resize(static_cast<size_t>(config.context));
  for (int i = 0; i < config.context; ++i) {
    model.promptPool[static_cast<size_t>(i)] =
        static_cast<uint16_t>(valTokens[static_cast<size_t>(i)] % config.vocabSize);
  }
  std::printf("model %s: vocab %d, d_model %d, %d layers, %d heads, context %d, window %d, %zu parameters\n",
              model.name.c_str(), config.vocabSize, config.dModel, config.numLayers, config.numHeads, config.context,
              config.window, tinyllm::countParameters(config));
  return model;
}

std::vector<int> cappedLengths(const std::vector<int>& wanted, int context) {
  std::set<int> unique;
  for (const int length : wanted) {
    if (length >= 2) {
      unique.insert(std::min(length, context));
    }
  }
  return std::vector<int>(unique.begin(), unique.end());
}

double mebibytes(size_t bytes) {
  return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

Stats single(double value) {
  Stats stats;
  stats.median = stats.min = stats.max = value;
  stats.runs = 1;
  return stats;
}

// Median, min and max of the last `runs` entries of a vector filled during a measurement (the warm-up runs come first).
Stats lastRuns(const std::vector<double>& all, int runs) {
  const size_t count = std::min(all.size(), static_cast<size_t>(runs));
  return statsOf(std::vector<double>(all.end() - static_cast<long>(count), all.end()));
}

void benchEngine(const Options& options, const Model& model, Rows& rows) {
  const CommonOptions& common = options.common;
  const tinyllm::ModelConfig& config = model.weights.config;
  const std::vector<int> lengths = cappedLengths(
      options.lengths.empty() ? std::vector<int>{32, 128, 512, 2048} : parseList(options.lengths), config.context);
  const bool isLargestScale = model.name == "scale_1024x12";
  const std::string prefix = model.name + ": ";
  const auto firstTokens = [&](int count) {
    return std::vector<uint16_t>(model.promptPool.begin(), model.promptPool.begin() + count);
  };

  for (const GpuImpl impl : implsOf(options)) {
    const std::string mode = std::string("gpu-") + implTag(impl);
    tinyllm::GpuEngineOptions engineOptions;
    engineOptions.impl = impl;
    tinyllm::GpuEngine engine(model.weights, engineOptions);
    const int slot = engine.acquireSlot();

    if (contains(options.parts, "prefill")) {
      for (const int length : lengths) {
        const std::vector<uint16_t> prompt = firstTokens(length);
        std::vector<double> kernelMs;
        const Stats stats = tinyllm::bench::measureCase(
            "prefill:" + std::to_string(length) + ":" + mode, common, [&] { engine.resetSlot(slot); },
            [&] {
              engine.prefill(prompt, slot);
              kernelMs.push_back(engine.lastTimes().gpuMs);
            });
        if (!common.probe) {
          const bool scoreboard = isLargestScale && (length == 512 || length == 2048);
          rows.add(scoreboard ? "S3" : "prefill", (scoreboard ? "" : prefix) + "prompt " + std::to_string(length),
                   mode, stats, "ms to first token");
          rows.add(scoreboard ? "S3" : "prefill", (scoreboard ? "" : prefix) + "prompt " + std::to_string(length),
                   mode + "-kernels", lastRuns(kernelMs, stats.runs), "ms (events)");
        }
      }
    }

    if (contains(options.parts, "decode")) {
      const int longest = lengths.empty() ? 0 : *std::max_element(lengths.begin(), lengths.end());
      if (longest >= 2) {
        engine.resetSlot(slot);
        engine.prefill(firstTokens(longest - 1), slot);  // untimed: fills the K and V of every position below
      }
      for (const int length : lengths) {
        const uint16_t token = model.promptPool[static_cast<size_t>(length - 1)];
        std::vector<double> kernelMs, uploadMs, downloadMs;
        const Stats stats = tinyllm::bench::measureCase(
            "decode:" + std::to_string(length) + ":" + mode, common, [&] { engine.setSlotLength(slot, length - 1); },
            [&] {
              engine.decodeStep(token, slot);
              kernelMs.push_back(engine.lastTimes().gpuMs);
              uploadMs.push_back(engine.lastTimes().uploadMs);
              downloadMs.push_back(engine.lastTimes().downloadMs);
            });
        if (!common.probe) {
          const std::string text = prefix + "batch 1, context " + std::to_string(length);
          rows.add("decode", text, mode, stats, "ms/token");
          rows.add("decode", text, mode + "-kernels", lastRuns(kernelMs, stats.runs), "ms (events)");
          rows.add("decode", text, mode + "-upload", lastRuns(uploadMs, stats.runs), "ms");
          rows.add("decode", text, mode + "-download", lastRuns(downloadMs, stats.runs), "ms");
        }
      }
    }

    if (contains(options.parts, "nokv")) {
      for (const int length : lengths) {
        const std::vector<uint16_t> tokens = firstTokens(length);
        const Stats stats = tinyllm::bench::measureCase(
            "nokv:" + std::to_string(length) + ":" + mode, common, [] {}, [&] { engine.forwardLastLogits(tokens); });
        if (!common.probe) {
          rows.add("decode-nokv", prefix + "batch 1, context " + std::to_string(length), mode + "-nokv", stats,
                   "ms/token");
        }
      }
    }
  }
}

void benchBatch(const Options& options, const Model& model, Rows& rows) {
  const CommonOptions& common = options.common;
  const tinyllm::ModelConfig& config = model.weights.config;
  const int context = std::min(options.batchContext, config.context);
  const bool isLargestScale = model.name == "scale_1024x12";
  const std::string prefix = model.name + ": ";
  for (const GpuImpl impl : implsOf(options)) {
    const std::string mode = std::string("gpu-") + implTag(impl);
    for (const int batch : options.batches) {
      const std::string text = prefix + "batch " + std::to_string(batch) + ", context " + std::to_string(context);
      std::unique_ptr<tinyllm::GpuEngine> engine;
      try {
        tinyllm::GpuEngineOptions engineOptions;
        engineOptions.impl = impl;
        engineOptions.maxBatch = batch;
        engineOptions.numSlots = batch;
        engineOptions.capacity = context;  // the cache of each request holds the context under test and nothing more
        engineOptions.maxPrefillTokens = 1;
        engine = std::make_unique<tinyllm::GpuEngine>(model.weights, engineOptions);
      } catch (const std::runtime_error& error) {
        std::printf("  batch %d (%s): skipped, %s\n", batch, mode.c_str(), error.what());
        continue;
      }
      std::vector<int> slots(static_cast<size_t>(batch));
      std::vector<uint16_t> tokens(static_cast<size_t>(batch));
      for (int i = 0; i < batch; ++i) {
        slots[static_cast<size_t>(i)] = engine->acquireSlot();
        tokens[static_cast<size_t>(i)] = model.promptPool[static_cast<size_t>(i % config.context)];
      }
      std::vector<float> logits(static_cast<size_t>(batch) * config.vocabSize);
      const Stats stats = tinyllm::bench::measureCase(
          "batch:" + std::to_string(batch) + ":" + mode, common,
          [&] {
            for (const int s : slots) {
              engine->setSlotLength(s, context - 1);
            }
          },
          [&] { engine->decodeBatch(slots.data(), tokens.data(), batch, logits.data()); });
      if (common.probe) {
        continue;
      }
      const std::string scenario = isLargestScale && batch == 16 && context == 2048 ? "S2" : "batch";
      rows.add(scenario, text, mode, stats, "ms/step");
      Stats perSecond;  // tokens per second: a step produces `batch` tokens; min and max swap
      perSecond.median = 1000.0 * batch / stats.median;
      perSecond.min = 1000.0 * batch / stats.max;
      perSecond.max = 1000.0 * batch / stats.min;
      perSecond.runs = stats.runs;
      rows.add("batch", text, mode, perSecond, "tokens/s");
      rows.add("batch", text, mode + "-kv-memory", single(mebibytes(engine->kvBytesPerSlot() * batch)), "MiB");
    }
  }
}

void benchPcie(const Options& options, const Model& model, Rows& rows) {
  const CommonOptions& common = options.common;
  const tinyllm::ModelConfig& config = model.weights.config;
  const int runs = common.probe ? 1 : common.runs;
  const int warmup = common.probe ? 0 : common.warmup;
  const size_t weightBytes = tinyllm::countParameters(config) * sizeof(float);
  const std::string prefix = model.name + ": ";
  {
    std::vector<double> times;
    times.reserve(static_cast<size_t>(runs));
    for (int i = 0; i < std::max(runs, 1); ++i) {
      times.push_back(tinyllm::gpu_time_copy(weightBytes, true, 1, 0));
    }
    rows.add("pcie", prefix + "weights " + std::to_string(static_cast<long>(mebibytes(weightBytes) * 10) / 10.0) + " MiB host to device",
             "gpu-copy", statsOf(times), "ms");
  }
  {
    // What the engine constructor costs: allocation, the copies tensor by tensor and the KV pool of a single slot.
    std::vector<double> times, uploads;
    for (int i = 0; i < std::min(runs, 5); ++i) {
      const auto start = std::chrono::steady_clock::now();
      tinyllm::GpuEngineOptions engineOptions;
      engineOptions.capacity = std::min(config.context, 64);
      engineOptions.maxPrefillTokens = 1;
      tinyllm::GpuEngine engine(model.weights, engineOptions);
      times.push_back(tinyllm::bench::millisecondsSince(start));
      uploads.push_back(engine.weightsUploadMs());
    }
    rows.add("pcie", prefix + "engine construction", "gpu-engine", statsOf(times), "ms");
    rows.add("pcie", prefix + "weights uploaded tensor by tensor", "gpu-engine", statsOf(uploads), "ms");
  }
  for (const int batch : {1, 4, 16, 64}) {
    const size_t bytes = static_cast<size_t>(batch) * config.vocabSize * sizeof(float);
    std::vector<double> times;
    for (int i = 0; i < std::max(runs, 1); ++i) {
      times.push_back(tinyllm::gpu_time_copy(bytes, false, 1, 0));
    }
    // a few warm-up copies first, outside the numbers
    for (int i = 0; i < warmup; ++i) {
      tinyllm::gpu_time_copy(bytes, false, 1, 0);
    }
    rows.add("pcie", prefix + "logits batch " + std::to_string(batch) + " (" + std::to_string(bytes) + " bytes) device to host",
             "gpu-copy", statsOf(times), "ms");
  }
}

// Part "linear": where the warp-per-output kernel stops beating the tiled one (D51, E16). The same Optimized linear is
// timed with the dispatch limit at 8 rows (the warp kernel takes rows 1..8) and at 0 (always tiled).
void benchLinearDispatch(const Options& options, Rows& rows) {
  const CommonOptions& common = options.common;
  const int shapes[][2] = {{256, 768}, {256, 1024}, {1024, 256}, {1024, 4096}};
  for (const auto& shape : shapes) {
    for (const int count : {1, 2, 3, 4, 6, 8}) {
      tinyllm::GpuOpShape s;
      s.rows = count;
      s.in = shape[0];
      s.out = shape[1];
      for (const int limit : {tinyllm::gpu_linear_warp_max_rows(), 0}) {
        tinyllm::gpu_set_linear_warp_rows(limit);
        const tinyllm::GpuOpTime time = tinyllm::gpu_time_op("linear", GpuImpl::Optimized, s, common.runs, common.warmup);
        Stats kernel;
        kernel.median = time.kernel_median;
        kernel.min = time.kernel_min;
        kernel.max = time.kernel_max;
        kernel.runs = time.runs;
        rows.add("linear-dispatch", shapeText("linear", s), limit == 0 ? "gpu-opt-tiled-kernel" : "gpu-opt-warp-kernel",
                 kernel, "ms");
      }
    }
  }
  tinyllm::gpu_set_linear_warp_rows(tinyllm::gpu_linear_warp_max_rows());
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
      if (name == "--part") {
        options.parts = value;
      } else if (name == "--impl") {
        if (value != "both" && value != "naive" && value != "optimized" && value != "none") {
          printUsageAndExit();
        }
        options.implChoice = value;
      } else if (name == "--export") {
        options.exportDir = value;
      } else if (name == "--val") {
        options.valPath = value;
      } else if (name == "--lengths") {
        options.lengths = value;
        parseList(value);
      } else if (name == "--batches") {
        options.batches = parseList(value);
      } else if (name == "--batch-context") {
        options.batchContext = std::atoi(value.c_str());
        if (options.batchContext < 2) {
          std::fprintf(stderr, "--batch-context must be at least 2\n");
          return 2;
        }
      } else if (name == "--ops") {
        options.ops = value;
      } else if (name == "--cpu") {
        options.cpu = std::atoi(value.c_str()) != 0;
      } else if (name == "--cpu-mt") {
        try {
          options.cpuMt = parseThreadList(value);
        } catch (const std::invalid_argument& error) {
          std::fprintf(stderr, "%s\n", error.what());
          return 2;
        }
      } else if (name == "--preliminary") {
        options.preliminary = std::atoi(value.c_str()) != 0;
      } else if (!tinyllm::bench::parseCommonOption(name, value, options.common)) {
        printUsageAndExit();
      }
    }
    // --impl none runs nothing on the GPU, so the "emulated kernels" warning does not apply: the CPU rows are the same
    // in any build. It only makes sense for the kernels part (the other parts are all GPU measurements).
    const bool gpuFree = options.implChoice == "none";
    if (gpuFree && options.parts != "kernels") {
      std::fprintf(stderr, "error: --impl none only works with --part kernels\n");
      return 2;
    }
#ifndef USE_CUDA
    if (!gpuFree) {
      std::fprintf(stderr,
                   "error: bench_gpu_engine needs a build with -DUSE_CUDA=ON (without it the kernels run emulated with "
                   "threads and the times mean nothing)\n");
      return 2;
    }
#endif
    if (options.preliminary) {
      std::printf("PRELIMINARY: these times were taken while other work used the machine. Final numbers need an idle "
                  "machine and --preliminary 0.\n");
    }
    Rows rows(options);
    if (contains(options.parts, "kernels")) {
      benchKernels(options, rows);
    }
    if (contains(options.parts, "linear")) {
      benchLinearDispatch(options, rows);
    }
    const bool needsModel = contains(options.parts, "prefill") || contains(options.parts, "decode") ||
                            contains(options.parts, "nokv") || contains(options.parts, "batch") ||
                            contains(options.parts, "pcie");
    if (needsModel) {
      const Model model = loadModel(options);
      if (contains(options.parts, "prefill") || contains(options.parts, "decode") || contains(options.parts, "nokv")) {
        benchEngine(options, model, rows);
      }
      if (contains(options.parts, "batch")) {
        benchBatch(options, model, rows);
      }
      if (contains(options.parts, "pcie")) {
        benchPcie(options, model, rows);
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
