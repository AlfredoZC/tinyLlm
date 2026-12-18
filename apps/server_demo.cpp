// Concurrent inference server demo: several client threads send Spanish prompts (Reina-Valera 1909 style)
// to one server at the same time, the server batches them continuously, and live metrics are printed while
// it works. Every answer is printed as it arrives.
//
//   server_demo [--weights PATH] [--merges PATH] [--device cpu|gpu] [--clients K] [--seconds S]
//               [--max-batch B] [--threads N] [--cpu-mode intra|across] [--tokens N] [--inflight N]
//               [--temperature T] [--top-k K] [--top-p P] [--seed N] [--metrics-ms MS] [--queue N]
//
// Threads: K client threads (each keeps --inflight requests in flight and waits on their futures), the
// scheduler thread inside the server (the only one that touches the model), the metrics reporter, and main,
// which waits for the duration on a condition variable (no sleep).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "cli_numbers.h"
#include "model/weights.h"
#include "server/backend_factory.h"
#include "server/metrics.h"
#include "server/metrics_reporter.h"
#include "server/server.h"
#include "tokenizer/bpe_tokenizer.h"

namespace {

using namespace tinyllm;

struct Options {
  std::string weightsPath = "export/trained/weights.bin";
  std::string mergesPath = "data/tokenizer/merges.txt";
  Device device = Device::Cpu;
  int clients = 4;
  int seconds = 180;
  int maxBatch = 8;
  int threads = 1;
  CpuParallelism cpuMode = CpuParallelism::IntraOp;
  int tokens = 40;
  int inflight = 1;
  int metricsMs = 1000;
  int queue = 256;
  uint32_t seed = 1;
  SamplingParams sampling = [] {
    SamplingParams params;
    params.temperature = 0.8f;
    params.topK = 40;
    params.topP = 0.95f;
    return params;
  }();
};

[[noreturn]] void printUsageAndExit() {
  std::fprintf(stderr,
               "usage: server_demo [--weights PATH] [--merges PATH] [--device cpu|gpu] [--clients K]\n"
               "                   [--seconds S] [--max-batch B] [--threads N] [--cpu-mode intra|across]\n"
               "                   [--tokens N] [--inflight N] [--temperature T] [--top-k K] [--top-p P]\n"
               "                   [--seed N] [--metrics-ms MS] [--queue N]\n");
  std::exit(2);
}

Options parseOptions(int argumentCount, char** arguments) {
  Options options;
  for (int index = 1; index < argumentCount; index += 2) {
    const std::string name = arguments[index];
    if (index + 1 >= argumentCount) printUsageAndExit();
    const std::string value = arguments[index + 1];
    if (name == "--weights") {
      options.weightsPath = value;
    } else if (name == "--merges") {
      options.mergesPath = value;
    } else if (name == "--device") {
      try {
        options.device = parseDevice(value);
      } catch (const std::invalid_argument& error) {
        throw cli::UsageError("--device: " + std::string(error.what()));
      }
    } else if (name == "--clients") {
      options.clients = static_cast<int>(cli::parseInteger(name, value, 1, 1024));
    } else if (name == "--seconds") {
      options.seconds = static_cast<int>(cli::parseInteger(name, value, 1, 86400));
    } else if (name == "--max-batch") {
      options.maxBatch = static_cast<int>(cli::parseInteger(name, value, 1, 256));
    } else if (name == "--threads") {
      options.threads = static_cast<int>(cli::parseInteger(name, value, 1, 256));
    } else if (name == "--cpu-mode") {
      if (value == "intra") {
        options.cpuMode = CpuParallelism::IntraOp;
      } else if (value == "across") {
        options.cpuMode = CpuParallelism::AcrossRequests;
      } else {
        throw cli::UsageError("--cpu-mode: \"" + value + "\" is not intra or across");
      }
    } else if (name == "--tokens") {
      options.tokens = static_cast<int>(cli::parseInteger(name, value, 1, 100000));
    } else if (name == "--inflight") {
      options.inflight = static_cast<int>(cli::parseInteger(name, value, 1, 1024));
    } else if (name == "--metrics-ms") {
      options.metricsMs = static_cast<int>(cli::parseInteger(name, value, 10, 3600000));
    } else if (name == "--queue") {
      options.queue = static_cast<int>(cli::parseInteger(name, value, 1, 1000000));
    } else if (name == "--temperature") {
      options.sampling.temperature = cli::parseFloat(name, value, 0.0f, 1e6f);
    } else if (name == "--top-k") {
      options.sampling.topK = static_cast<int>(cli::parseInteger(name, value, 0, 1000000));
    } else if (name == "--top-p") {
      options.sampling.topP = cli::parseFloat(name, value, 0.0f, 1e6f);
    } else if (name == "--seed") {
      options.seed = cli::parseUnsigned(name, value, UINT32_MAX);
    } else {
      printUsageAndExit();
    }
  }
  return options;
}

// Openings in the style of the corpus (Reina-Valera 1909).
const std::vector<std::string>& promptBank() {
  static const std::vector<std::string> bank = {
      "En el principio creó Dios",
      "Y dijo Dios: Sea la luz",
      "Jehová es mi pastor",
      "Bienaventurados los pobres de espíritu",
      "Porque de tal manera amó Dios al mundo",
      "Y vio Dios que era bueno",
      "El principio de la sabiduría es el temor de Jehová",
      "Padre nuestro que estás en los cielos",
      "Y aconteció después de estas cosas",
      "Alabad a Jehová, porque él es bueno",
      "En el principio era el Verbo",
      "Y respondiendo Jesús, les dijo",
      "Dios es amor",
      "Jehová es mi luz y mi salvación",
      "Y habló Jehová a Moisés, diciendo",
      "Los cielos cuentan la gloria de Dios",
  };
  return bank;
}

// Everything printed goes through one mutex so a line is never split between threads.
class Console {
 public:
  __attribute__((format(printf, 2, 3))) void line(const char* format, ...) {
    std::lock_guard<std::mutex> lock(mutex_);
    va_list args;
    va_start(args, format);
    std::vprintf(format, args);
    va_end(args);
    std::printf("\n");
    std::fflush(stdout);
  }
  std::mutex& mutex() { return mutex_; }

 private:
  std::mutex mutex_;
};

// One line of text: newlines and runs of blanks become one space, and it is cut at `limit` bytes on a
// character boundary (continuation bytes of UTF-8 start with 10xxxxxx).
std::string oneLine(const std::string& text, size_t limit) {
  std::string out;
  bool lastSpace = true;
  for (const char c : text) {
    const bool blank = c == '\n' || c == '\r' || c == '\t' || c == ' ';
    if (blank) {
      if (!lastSpace) out += ' ';
      lastSpace = true;
    } else if (static_cast<unsigned char>(c) >= 0x20) {
      out += c;
      lastSpace = false;
    }
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  if (out.size() > limit) {
    size_t cut = limit;
    while (cut > 0 && (static_cast<unsigned char>(out[cut]) & 0xC0) == 0x80) --cut;
    out = out.substr(0, cut) + "...";
  }
  return out;
}

struct ClientTotals {
  uint64_t answers = 0;
  uint64_t failures = 0;
  double wakeupMs = 0.0;  // finished -> future.get() returned, summed
};

}  // namespace

int main(int argumentCount, char** arguments) {
  try {
    const Options options = parseOptions(argumentCount, arguments);
    const ModelWeights weights = loadWeights(options.weightsPath);
    const BpeTokenizer tokenizer(loadMerges(options.mergesPath));
    if (static_cast<int>(tokenizer.vocabSize()) != weights.config.vocabSize) {
      std::fprintf(stderr, "the tokenizer has %u tokens but the model was trained with %d\n", tokenizer.vocabSize(),
                   weights.config.vocabSize);
      return 1;
    }

    BackendOptions backendOptions;
    backendOptions.device = options.device;
    backendOptions.numSlots = options.maxBatch;
    backendOptions.threads = options.threads;
    backendOptions.cpuParallelism = options.cpuMode;
    const std::unique_ptr<InferenceBackend> backend = createBackend(weights, backendOptions);

    ServerConfig serverConfig;
    serverConfig.maxBatch = options.maxBatch;
    serverConfig.maxQueued = static_cast<size_t>(options.queue);

    Console console;
    const double kvMiB = static_cast<double>(backend->kvBytesPerSlot()) / (1024.0 * 1024.0);
    console.line("TinyLLM inference server");
    console.line("  model     %d layers, d_model %d, context %d, vocabulary %d", weights.config.numLayers,
                 weights.config.dModel, weights.config.context, weights.config.vocabSize);
    console.line("  backend   %s", backend->name().c_str());
    console.line("  batch     up to %d requests, KV cache %.2f MiB each (%.1f MiB in total)", options.maxBatch, kvMiB,
                 kvMiB * options.maxBatch);
    console.line("  clients   %d x %d in flight, %d tokens per request, %d s", options.clients, options.inflight,
                 options.tokens, options.seconds);
    if (options.sampling.temperature < GREEDY_TEMPERATURE_THRESHOLD) {
      console.line("  sampling  greedy");
    } else {
      console.line("  sampling  temperature %g, top-k %d, top-p %g, one seed per request", options.sampling.temperature,
                   options.sampling.topK, options.sampling.topP);
    }
    console.line("%s", "");

    Server server(*backend, tokenizer, serverConfig);

    // ---- live metrics: one line every --metrics-ms ----
    MetricsSnapshot previous = server.snapshot();
    const auto startedAt = Clock::now();
    MetricsReporter reporter(server, std::chrono::milliseconds(options.metricsMs), [&](const MetricsSnapshot& m) {
      const double window = std::chrono::duration<double>(m.takenAt - previous.takenAt).count();
      const double nowRate = window > 0.0 ? static_cast<double>(m.tokensGenerated - previous.tokensGenerated) / window : 0.0;
      console.line("[%6.1fs] batch %2d/%d  queue %3d  done %5llu  tokens/s %7.1f (avg %7.1f)  p50 %7.1f ms  p95 %7.1f ms",
                   std::chrono::duration<double>(m.takenAt - startedAt).count(), m.activeBatch, options.maxBatch,
                   m.queueDepth, static_cast<unsigned long long>(m.completed), nowRate, m.tokensPerSecond(), m.p50Ms,
                   m.p95Ms);
      previous = m;
    });

    // ---- clients ----
    std::atomic<bool> stopClients{false};
    // A client whose request failed with nothing else in flight waits here (a timed wait that main cuts short at the end)
    // instead of resubmitting at once: against a full queue that was a loop of hundreds of thousands of rejections a second.
    std::mutex backoffMutex;
    std::condition_variable backoffWake;
    std::atomic<uint32_t> nextSeed{options.seed};
    std::mutex totalsMutex;
    ClientTotals totals;
    std::vector<Completion> finished;  // breakdown of the whole run, for the summary
    std::vector<std::thread> clients;
    for (int c = 0; c < options.clients; ++c) {
      clients.emplace_back([&, c] {
        std::mt19937 choice(static_cast<uint32_t>(options.seed) * 7919u + static_cast<uint32_t>(c));
        const std::vector<std::string>& bank = promptBank();
        std::deque<std::future<Completion>> pending;
        std::deque<std::string> prompts;
        ClientTotals mine;
        std::vector<Completion> mineDone;
        auto submitOne = [&] {
          GenerationRequest request;
          request.prompt = bank[choice() % bank.size()];
          request.maxNewTokens = options.tokens;
          request.sampling = options.sampling;
          request.sampling.seed = nextSeed.fetch_add(1);
          prompts.push_back(request.prompt);
          pending.push_back(server.submit(std::move(request)));
        };
        // After a failed request: wait for our oldest request in flight (the server is busy with it), or, with none, a
        // few milliseconds, before submitting again.
        auto backOff = [&] {
          if (!pending.empty()) {
            pending.front().wait();
          } else {
            std::unique_lock<std::mutex> lock(backoffMutex);
            backoffWake.wait_for(lock, std::chrono::milliseconds(5), [&] { return stopClients.load(); });
          }
        };
        while (!stopClients.load()) {
          while (static_cast<int>(pending.size()) < options.inflight && !stopClients.load()) submitOne();
          if (pending.empty()) break;
          try {
            Completion completion = pending.front().get();  // blocks on the future's shared state
            const Clock::time_point got = Clock::now();
            pending.pop_front();
            prompts.pop_front();
            mine.answers += 1;
            mine.wakeupMs += millisecondsBetween(completion.finishedAt, got);
            console.line("[client %2d] #%-4llu %2d -> %2zu tokens in %6.1f ms  (queue %.1f, prefill %.1f, decode %.1f)\n"
                         "             > %s\n             < %s",
                         c, static_cast<unsigned long long>(completion.id), completion.promptTokens,
                         completion.tokens.size(), completion.totalMs(), completion.queueMs(), completion.prefillMs(),
                         completion.decodeMs(), oneLine(completion.prompt, 100).c_str(),
                         oneLine(completion.text, 160).c_str());
            mineDone.push_back(std::move(completion));
          } catch (const ServerBusy&) {
            pending.pop_front();
            prompts.pop_front();
            mine.failures += 1;
            backOff();
          } catch (const ServerStopped&) {
            pending.pop_front();
            prompts.pop_front();
            mine.failures += 1;
          } catch (const std::exception& error) {
            pending.pop_front();
            prompts.pop_front();
            mine.failures += 1;
            console.line("[client %2d] request failed: %s", c, error.what());
            backOff();
          }
        }
        // Stop submitting but wait for what is in flight, so every request is answered.
        for (std::future<Completion>& future : pending) {
          try {
            mineDone.push_back(future.get());
            mine.answers += 1;
          } catch (const std::exception&) {
            mine.failures += 1;
          }
        }
        std::lock_guard<std::mutex> lock(totalsMutex);
        totals.answers += mine.answers;
        totals.failures += mine.failures;
        totals.wakeupMs += mine.wakeupMs;
        for (Completion& completion : mineDone) finished.push_back(std::move(completion));
      });
    }

    // main waits for the duration with a timed wait on a condition variable, not a sleep
    {
      std::mutex waitMutex;
      std::condition_variable never;
      std::unique_lock<std::mutex> lock(waitMutex);
      never.wait_for(lock, std::chrono::seconds(options.seconds), [] { return false; });
    }
    stopClients.store(true);
    backoffWake.notify_all();
    for (std::thread& client : clients) client.join();
    server.shutdown();

    // ---- summary ----
    const MetricsSnapshot m = server.snapshot();
    double tokenize = 0, queue = 0, prefill = 0, decode = 0;
    for (const Completion& completion : finished) {
      tokenize += completion.tokenizeMs();
      queue += completion.queueMs();
      prefill += completion.prefillMs();
      decode += completion.decodeMs();
    }
    const double n = finished.empty() ? 1.0 : static_cast<double>(finished.size());
    console.line("%s", "");
    console.line("Summary (%.1f s)", m.elapsedSeconds);
    console.line("  requests    %llu answered, %llu failed, %llu rejected", static_cast<unsigned long long>(m.completed),
                 static_cast<unsigned long long>(m.failed), static_cast<unsigned long long>(m.rejected));
    console.line("  tokens      %llu generated (%.1f per second), %llu prompt tokens",
                 static_cast<unsigned long long>(m.tokensGenerated), m.tokensPerSecond(),
                 static_cast<unsigned long long>(m.promptTokens));
    console.line("  latency     p50 %.1f ms, p95 %.1f ms, mean %.1f ms", m.p50Ms, m.p95Ms, m.meanMs);
    console.line("  batch       average %.2f of %d over %llu decode steps", m.meanBatch(), options.maxBatch,
                 static_cast<unsigned long long>(m.decodeSteps));
    console.line("  a request   tokenize %.2f ms + queue %.2f ms + prefill %.2f ms + decode %.1f ms + wake-up %.3f ms (mean)",
                 tokenize / n, queue / n, prefill / n, decode / n, totals.answers > 0 ? totals.wakeupMs / static_cast<double>(totals.answers) : 0.0);
    return totals.failures == 0 ? 0 : 1;
  } catch (const cli::UsageError& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    printUsageAndExit();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
