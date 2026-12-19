// Benchmarks of the concurrent server (part D), CSV in the format of bench_common.h.
//
//   bench_server [--weights PATH] [--merges PATH] [--device cpu|gpu] [--threads N] [--cpu-mode intra|across]
//                [--tokens N] [--only concurrency|batching|metrics|all] [--runs N] [--warmup N] [--csv PATH]
//                [--preliminary 0|1] [--latencies PATH]
//
//   concurrency  6.2 item 6: throughput (tokens/s) and latency p50/p95 with 1, 4 and 16 client threads (S7: the
//                16-client tokens/s). Closed loop: each client submits a request, waits for its future, repeats.
//                --latencies PATH also writes one row per request of every timed run (the warm-up runs are left
//                out): mode, clients, run, request, total ms and its parts (tokenize, queue, prefill, decode), so the
//                whole distribution can be plotted. The p50/p95 of the table are the median over the runs of the
//                percentiles of each run's totals.
//   batching     6.2 item 4: server tokens/s at max batch 1, 4, 16 and 64 with that many clients in flight, and
//                the memory of the KV caches of that batch.
//   metrics      6.2 item 6: cost of one metrics update with atomics (default and relaxed ordering) against a
//                std::mutex, with 1, 4 and 16 threads.
//
// Every number is the median of --runs runs after --warmup runs (defaults 5 and 1: a server run takes seconds, so
// fewer than the 10 of the other benchmarks; the `runs` column says how many). While other jobs share the machine
// the numbers are only indicative: with --preliminary 1 (the default) the scenario names carry the prefix
// "prelim-", so a preliminary table cannot be mistaken for the final one.
//
// Course material: the start gate of the micro-benchmark is a shared_future (04_tasks_futures_promises/example_20.cpp);
// the three counters are 08_atomics_memory_model/example_43.cpp (atomic) and 06_mutexes/example_32.cpp (mutex).
// The median/CSV helpers come from bench_common.h. No equivalent in the course for the load generator.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "bench_common.h"
#include "model/weights.h"
#include "server/backend_factory.h"
#include "server/metrics.h"
#include "server/server.h"
#include "tokenizer/bpe_tokenizer.h"

namespace {

using namespace tinyllm;
using tinyllm::bench::Stats;

struct Options {
  std::string weightsPath = "export/trained/weights.bin";
  std::string mergesPath = "data/tokenizer/merges.txt";
  Device device = Device::Cpu;
  int threads = 1;
  CpuParallelism cpuMode = CpuParallelism::IntraOp;
  int tokens = 32;
  std::string only = "all";
  bool preliminary = true;
  std::string latenciesPath;  // empty: no per-request file
  bench::CommonOptions common;
};

bool fail(const std::string& message) {
  std::fprintf(stderr, "error: %s\n", message.c_str());
  return false;
}

bool parseOptions(int argumentCount, char** arguments, Options& options) {
  options.common.runs = 5;
  options.common.warmup = 1;
  for (int index = 1; index < argumentCount; index += 2) {
    const std::string name = arguments[index];
    if (index + 1 >= argumentCount) return fail("missing value for " + name);
    const std::string value = arguments[index + 1];
    if (name == "--weights") {
      options.weightsPath = value;
    } else if (name == "--merges") {
      options.mergesPath = value;
    } else if (name == "--device") {
      try {
        options.device = parseDevice(value);
      } catch (const std::exception& error) {
        return fail(error.what());
      }
    } else if (name == "--threads") {
      options.threads = std::atoi(value.c_str());
      if (options.threads < 1 || options.threads > 256) return fail("--threads must be between 1 and 256");
    } else if (name == "--cpu-mode") {
      if (value == "intra") {
        options.cpuMode = CpuParallelism::IntraOp;
      } else if (value == "across") {
        options.cpuMode = CpuParallelism::AcrossRequests;
      } else {
        return fail("--cpu-mode must be intra or across");
      }
    } else if (name == "--tokens") {
      options.tokens = std::atoi(value.c_str());
      if (options.tokens < 1 || options.tokens > 100000) return fail("--tokens must be between 1 and 100000");
    } else if (name == "--only") {
      if (value != "all" && value != "concurrency" && value != "batching" && value != "metrics") {
        return fail("--only must be all, concurrency, batching or metrics");
      }
      options.only = value;
    } else if (name == "--preliminary") {
      options.preliminary = std::atoi(value.c_str()) != 0;
    } else if (name == "--latencies") {
      if (value.empty()) return fail("--latencies needs a file name");
      options.latenciesPath = value;
    } else if (!bench::parseCommonOption(name, value, options.common)) {
      return fail("unknown option " + name);
    }
  }
  if (options.common.runs < 1 || options.common.warmup < 0) return fail("--runs must be >= 1 and --warmup >= 0");
  if (!options.latenciesPath.empty() && options.only != "all" && options.only != "concurrency") {
    return fail("--latencies goes with --only concurrency or all (the requests it writes are those of the concurrency part)");
  }
  if (!options.latenciesPath.empty() && options.latenciesPath == options.common.csvPath) {
    return fail("--latencies and --csv must be different files (the latencies file is rewritten from its first line)");
  }
  return true;
}

std::string modeLabel(const Options& options) {
  if (options.device == Device::Gpu) return "gpu";
  if (options.threads <= 1) return "cpu-seq";
  return options.cpuMode == CpuParallelism::IntraOp ? "cpu-mt-" + std::to_string(options.threads)
                                                    : "cpu-across-" + std::to_string(options.threads);
}

// ---- load generator ----

const std::vector<std::string>& prompts() {
  static const std::vector<std::string> bank = {
      "En el principio creó Dios", "Y dijo Dios: Sea la luz", "Jehová es mi pastor", "Dios es amor",
      "Porque de tal manera amó Dios al mundo", "Y vio Dios que era bueno", "Padre nuestro que estás en los cielos",
      "Alabad a Jehová, porque él es bueno"};
  return bank;
}

// The times of one request, from its Completion (src/server/request.h); total = tokenize + queue + prefill + decode.
struct RequestTimes {
  int index = 0;
  double totalMs = 0.0, tokenizeMs = 0.0, queueMs = 0.0, prefillMs = 0.0, decodeMs = 0.0;
};

struct LoadResult {
  double tokensPerSecond = 0.0;
  double p50Ms = 0.0, p95Ms = 0.0;
  double meanBatch = 0.0;
  uint64_t tokens = 0;
  std::vector<RequestTimes> requests;  // in the order the clients finished them
};

// `clients` threads share `requests` requests; each one submits, waits for the future and goes on.
LoadResult runLoad(InferenceBackend& backend, const BpeTokenizer& tokenizer, int maxBatch, int clients, int requests,
                   int tokensPerRequest) {
  ServerConfig config;
  config.maxBatch = maxBatch;
  config.maxQueued = static_cast<size_t>(requests) + 1;
  config.logSink = [](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); };
  Server server(backend, tokenizer, config);

  std::atomic<int> nextRequest{0};
  std::mutex latenciesMutex;
  std::vector<RequestTimes> latencies;
  latencies.reserve(static_cast<size_t>(requests));
  std::promise<void> go;
  std::shared_future<void> gate = go.get_future().share();
  std::vector<std::thread> threads;
  for (int c = 0; c < clients; ++c) {
    threads.emplace_back([&] {
      gate.wait();
      std::vector<RequestTimes> mine;
      for (;;) {
        const int index = nextRequest.fetch_add(1);
        if (index >= requests) break;
        GenerationRequest request;
        request.prompt = prompts()[static_cast<size_t>(index) % prompts().size()];
        request.maxNewTokens = tokensPerRequest;
        request.sampling.temperature = 0.8f;
        request.sampling.topK = 40;
        request.sampling.seed = static_cast<uint32_t>(index);
        const Completion done = server.submit(std::move(request)).get();
        mine.push_back({index, done.totalMs(), done.tokenizeMs(), done.queueMs(), done.prefillMs(), done.decodeMs()});
      }
      std::lock_guard<std::mutex> lock(latenciesMutex);
      latencies.insert(latencies.end(), mine.begin(), mine.end());
    });
  }
  const auto start = std::chrono::steady_clock::now();
  go.set_value();
  for (std::thread& thread : threads) thread.join();
  const double seconds = bench::millisecondsSince(start) / 1000.0;
  server.shutdown();

  const MetricsSnapshot m = server.snapshot();
  LoadResult result;
  result.tokens = m.tokensGenerated;
  result.tokensPerSecond = static_cast<double>(m.tokensGenerated) / seconds;
  std::vector<double> totals;
  for (const RequestTimes& times : latencies) totals.push_back(times.totalMs);
  result.p50Ms = percentile(totals, 0.50);
  result.p95Ms = percentile(totals, 0.95);
  result.meanBatch = m.meanBatch();
  result.requests = std::move(latencies);
  if (m.completed != static_cast<uint64_t>(requests)) throw std::runtime_error("the server did not answer every request");
  return result;
}

struct Series {
  std::vector<double> tokensPerSecond, p50, p95, meanBatch;
  std::vector<std::vector<RequestTimes>> requests;  // one list per timed run
};

Series repeatLoad(const bench::CommonOptions& common, InferenceBackend& backend, const BpeTokenizer& tokenizer,
                  int maxBatch, int clients, int requests, int tokens) {
  Series series;
  for (int run = 0; run < common.warmup + common.runs; ++run) {
    const LoadResult result = runLoad(backend, tokenizer, maxBatch, clients, requests, tokens);
    if (run < common.warmup) continue;
    series.tokensPerSecond.push_back(result.tokensPerSecond);
    series.p50.push_back(result.p50Ms);
    series.p95.push_back(result.p95Ms);
    series.meanBatch.push_back(result.meanBatch);
    series.requests.push_back(result.requests);
  }
  return series;
}

// --latencies: the header before anything is measured (a path that cannot be written fails at once), then the rows of
// each client count as it ends.
void startLatencies(const std::string& path) {
  std::ofstream out(path, std::ios::trunc);
  out << "mode,clients,run,request,total_ms,tokenize_ms,queue_ms,prefill_ms,decode_ms\n";
  if (!out) throw std::runtime_error("cannot write " + path);
}

void appendLatencies(const std::string& path, const std::string& mode, int clients, const Series& series) {
  std::ofstream out(path, std::ios::app);
  char line[256];
  for (size_t run = 0; run < series.requests.size(); ++run) {
    for (const RequestTimes& t : series.requests[run]) {
      std::snprintf(line, sizeof(line), "%s,%d,%zu,%d,%.4f,%.4f,%.4f,%.4f,%.4f\n", mode.c_str(), clients, run, t.index,
                    t.totalMs, t.tokenizeMs, t.queueMs, t.prefillMs, t.decodeMs);
      out << line;
    }
  }
  if (!out) throw std::runtime_error("cannot write " + path);
}

Stats single(double value) {
  return bench::summarize({value});
}

// ---- metrics micro-benchmark ----

// One "metrics update" is what the scheduler does per step: count one step and add the tokens of the batch.
struct AtomicCounters {
  std::atomic<uint64_t> steps{0}, tokens{0};
  void update() {
    steps.fetch_add(1);  // memory_order_seq_cst, the default
    tokens.fetch_add(3);
  }
  uint64_t total() const { return steps.load() * 3 == tokens.load() ? steps.load() : 0; }
};
struct RelaxedCounters {
  std::atomic<uint64_t> steps{0}, tokens{0};
  void update() {
    steps.fetch_add(1, std::memory_order_relaxed);
    tokens.fetch_add(3, std::memory_order_relaxed);
  }
  uint64_t total() const { return steps.load() * 3 == tokens.load() ? steps.load() : 0; }
};
struct MutexCounters {
  std::mutex mutex;
  uint64_t steps = 0, tokens = 0;
  void update() {
    std::lock_guard<std::mutex> lock(mutex);
    ++steps;
    tokens += 3;
  }
  uint64_t total() {
    std::lock_guard<std::mutex> lock(mutex);
    return steps * 3 == tokens ? steps : 0;
  }
};

// Milliseconds for `threads` threads to make `updates` updates each on one shared counter set. Throws if the
// final count is not threads * updates (a lost update would make the timing meaningless).
template <typename Counters>
double timeUpdates(int threads, long updates) {
  Counters counters;
  std::promise<void> go;
  std::shared_future<void> gate = go.get_future().share();
  std::vector<std::thread> workers;
  for (int t = 0; t < threads; ++t) {
    workers.emplace_back([&] {
      gate.wait();
      for (long i = 0; i < updates; ++i) counters.update();
    });
  }
  const auto start = std::chrono::steady_clock::now();
  go.set_value();
  for (std::thread& worker : workers) worker.join();
  const double ms = bench::millisecondsSince(start);
  if (counters.total() != static_cast<uint64_t>(threads) * static_cast<uint64_t>(updates)) {
    throw std::runtime_error("the counters lost updates");
  }
  return ms;
}

template <typename Counters>
void measureUpdates(const Options& options, bench::ResultTable& table, const std::string& scenario,
                    const std::string& mode) {
  constexpr long UPDATES_PER_THREAD = 1000000;
  for (const int threads : {1, 4, 16}) {
    std::vector<double> nanoseconds;
    for (int run = 0; run < options.common.warmup + options.common.runs; ++run) {
      const double ms = timeUpdates<Counters>(threads, UPDATES_PER_THREAD);
      if (run >= options.common.warmup) {
        nanoseconds.push_back(ms * 1e6 / (static_cast<double>(threads) * static_cast<double>(UPDATES_PER_THREAD)));
      }
    }
    table.add(scenario, std::to_string(threads) + " threads, 2 counters, wall time per update over all threads", mode, bench::summarize(nanoseconds),
              "ns/update", threads);
  }
}

}  // namespace

int main(int argumentCount, char** arguments) {
  Options options;
  if (!parseOptions(argumentCount, arguments, options)) return 2;
  const std::string prefix = options.preliminary ? "prelim-" : "";
  bench::ResultTable table;
  try {
    if (!options.latenciesPath.empty()) startLatencies(options.latenciesPath);
    if (options.preliminary) {
      std::printf("PRELIMINARY numbers: other jobs may be sharing this machine (scenario names start with prelim-)\n");
    }
    if (options.only == "all" || options.only == "metrics") {
      std::printf("\nmetrics update cost\n");
      measureUpdates<AtomicCounters>(options, table, prefix + "srv-metrics", "atomic-seq_cst");
      measureUpdates<RelaxedCounters>(options, table, prefix + "srv-metrics", "atomic-relaxed");
      measureUpdates<MutexCounters>(options, table, prefix + "srv-metrics", "mutex");
      table.appendToCsv(options.common.csvPath);
    }
    if (options.only != "metrics") {
      const ModelWeights weights = loadWeights(options.weightsPath);
      const BpeTokenizer tokenizer(loadMerges(options.mergesPath));
      if (static_cast<int>(tokenizer.vocabSize()) != weights.config.vocabSize) {
        std::fprintf(stderr, "the tokenizer and the model have different vocabularies\n");
        return 1;
      }
      const std::string mode = modeLabel(options);

      if (options.only == "all" || options.only == "concurrency") {
        std::printf("\nconcurrency (max batch 16, %d tokens per request)\n", options.tokens);
        BackendOptions backendOptions;
        backendOptions.device = options.device;
        backendOptions.numSlots = 16;
        backendOptions.threads = options.threads;
        backendOptions.cpuParallelism = options.cpuMode;
        const std::unique_ptr<InferenceBackend> backend = createBackend(weights, backendOptions);
        for (const int clients : {1, 4, 16}) {
          const int requests = std::max(8, 2 * clients);
          const Series s = repeatLoad(options.common, *backend, tokenizer, 16, clients, requests, options.tokens);
          if (!options.latenciesPath.empty()) appendLatencies(options.latenciesPath, mode, clients, s);
          const std::string label = "clients=" + std::to_string(clients);
          table.add(prefix + "srv-conc", label + " throughput", mode, bench::summarize(s.tokensPerSecond), "tokens/s",
                    options.threads);
          table.add(prefix + "srv-conc", label + " latency p50", mode, bench::summarize(s.p50), "ms", options.threads);
          table.add(prefix + "srv-conc", label + " latency p95", mode, bench::summarize(s.p95), "ms", options.threads);
          table.add(prefix + "srv-conc", label + " mean batch", mode, bench::summarize(s.meanBatch), "requests",
                    options.threads);
          table.appendToCsv(options.common.csvPath);
        }
      }

      if (options.only == "all" || options.only == "batching") {
        std::printf("\nbatching (clients = max batch, %d tokens per request)\n", options.tokens);
        for (const int maxBatch : {1, 4, 16, 64}) {
          BackendOptions backendOptions;
          backendOptions.device = options.device;
          backendOptions.numSlots = maxBatch;
          backendOptions.threads = options.threads;
          backendOptions.cpuParallelism = options.cpuMode;
          const std::unique_ptr<InferenceBackend> backend = createBackend(weights, backendOptions);
          const int requests = std::max(8, 2 * maxBatch);
          const Series s = repeatLoad(options.common, *backend, tokenizer, maxBatch, maxBatch, requests, options.tokens);
          const std::string label = "max-batch=" + std::to_string(maxBatch);
          table.add(prefix + "srv-batch", label + " throughput", mode, bench::summarize(s.tokensPerSecond), "tokens/s",
                    options.threads);
          table.add(prefix + "srv-batch", label + " mean batch", mode, bench::summarize(s.meanBatch), "requests",
                    options.threads);
          const double kvMiB =
              static_cast<double>(backend->kvBytesPerSlot()) * maxBatch / (1024.0 * 1024.0);
          table.add(prefix + "srv-batch", label + " KV cache memory", mode, single(kvMiB), "MiB", options.threads);
          table.appendToCsv(options.common.csvPath);
        }
      }
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
  return 0;
}
