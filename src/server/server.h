#pragma once

// The concurrent inference server (part D).
//
// Threads: any number of client threads call submit(); ONE scheduler thread, started by the constructor,
// owns the backend (the engine and, with a GPU backend, the CUDA context) and is the only thread that ever
// calls it. Clients never touch the model: they hand a request to the queue and wait on a future.
//
//   client thread                          queue                      scheduler thread
//   submit(): validate, tokenize  ---->  RequestQueue  ---->  take: free slots, no waiting
//             promise/future                (mutex + cv)             prefill the new requests
//   future.get()  <------------------------------------------      decode step for the whole batch
//                                                                    leave: set_value, free the slot
//
// Continuous batching: between two decode steps the scheduler admits new requests into the free slots and
// removes the finished ones, instead of waiting for the whole batch to end. The scheduler blocks on the
// condition variable only when the batch is empty.
//
// What each piece mirrors in reference/server_example/tiny_server.cpp (and the course file behind it):
//   Server::submit            Server::submit        promise + future   (04_tasks_futures_promises/example_20.cpp)
//   RequestQueue              RequestQueue          monitor, cv        (07_condition_variables_queue/example_39, 41, 42)
//   Server::schedulerLoop     Server::schedulerLoop admit / decode / retire
//   retire()                  std::stable_partition of the finished sequences
//   Counters                  Metrics               atomics            (08_atomics_memory_model/example_43.cpp)
//   MetricsReporter           MetricsPrinter        timed wait on a cv
// New relative to the example (the course has no equivalent): the backend interface, the slot pool, request
// validation, the queue capacity, cancel(), error futures with generic messages, structured error log.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "sampling/sampler.h"
#include "server/backend.h"
#include "server/metrics.h"
#include "server/request.h"
#include "server/request_queue.h"
#include "tokenizer/bpe_tokenizer.h"

namespace tinyllm {

enum class ShutdownMode {
  Drain,   // refuse new requests, finish every queued and active one, then stop
  Cancel,  // refuse new requests, fail every queued and active one with ServerStopped, then stop
};

struct ServerConfig {
  int maxBatch = 8;        // requests decoded together; at most backend.numSlots()
  size_t maxQueued = 1024;  // waiting requests; beyond this submit answers ServerBusy
  // Where the structured error lines (one JSON object per line) go. Default: stderr.
  std::function<void(const std::string&)> logSink;
};

class Server {
 public:
  // The backend and the tokenizer must outlive the server. Throws std::invalid_argument for a maxBatch
  // beyond the backend's slots, a queue of 0, or a tokenizer whose vocabulary is not the model's.
  Server(InferenceBackend& backend, const BpeTokenizer& tokenizer, ServerConfig config = ServerConfig());
  ~Server();  // shutdown(ShutdownMode::Drain)
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  // Never throws and never blocks on the model: validates and tokenizes the prompt on the caller's thread,
  // queues the request and returns its future. A refused request comes back as an exception in the future:
  // RequestRejected (invalid), ServerBusy (queue full), ServerStopped (after stop()). An accepted request
  // ends in a Completion, ServerStopped (cancelled) or InternalError (the backend failed), exactly once.
  std::future<Completion> submit(GenerationRequest request);

  // stop() returns at once: no more requests are accepted and the scheduler winds down in the given mode
  // (Cancel after Drain makes it stop serving). join() waits for the scheduler thread. Both can be called
  // any number of times from any thread; shutdown() is the two together.
  void stop(ShutdownMode mode = ShutdownMode::Drain);
  void join();
  void shutdown(ShutdownMode mode = ShutdownMode::Drain) {
    stop(mode);
    join();
  }

  MetricsSnapshot snapshot() const;
  const ServerConfig& config() const { return config_; }
  const InferenceBackend& backend() const { return backend_; }

 private:
  struct Pending {  // a request in the queue: everything the scheduler needs, and the promise
    uint64_t id = 0;
    std::string prompt;
    std::vector<uint16_t> promptTokens;
    int limit = 0;           // tokens to generate: min(asked, what the context allows)
    bool clamped = false;    // the context, not the client, set the limit
    SamplingParams sampling;
    std::promise<Completion> promise;
    Clock::time_point submittedAt, enqueuedAt;
  };
  struct Sequence {  // a request in the batch
    std::unique_ptr<Pending> request;
    int slot = 0;
    Sampler sampler;
    std::vector<uint16_t> generated;
    Clock::time_point admittedAt, firstTokenAt;
    Sequence(std::unique_ptr<Pending> pending, int slotIndex)
        : request(std::move(pending)), slot(slotIndex), sampler(request->sampling) {}
  };

  std::future<Completion> refuse(std::exception_ptr error);
  void schedulerMain();
  void schedulerLoop();
  void admit(std::vector<std::unique_ptr<Pending>>& incoming);
  void decodeOnce();
  void retireFinished();
  void complete(Sequence& sequence);
  void failSequences(std::vector<std::unique_ptr<Sequence>>& sequences, const std::exception_ptr& error);
  void failPending(std::vector<std::unique_ptr<Pending>>& pending, const std::exception_ptr& error);
  void releaseAll();
  void logError(const char* event, const std::string& detail, const std::vector<uint64_t>& requestIds);

  InferenceBackend& backend_;
  const BpeTokenizer& tokenizer_;
  ServerConfig config_;
  const int vocabSize_;
  const int context_;
  size_t maxPromptBytes_ = 0;  // a longer prompt cannot fit the context whatever the merges: refused untokenized

  RequestQueue<Pending> queue_;
  Counters counters_;
  LatencyLog latencies_;
  std::atomic<uint64_t> nextId_{0};
  Clock::time_point startedAt_;

  // Owned by the scheduler thread alone (no lock): the batch, the slot pool and the work arrays of one
  // step, all sized once so a step allocates nothing of its own.
  std::vector<std::unique_ptr<Sequence>> active_;
  std::vector<std::unique_ptr<Sequence>> finished_;
  std::vector<int> freeSlots_;
  std::vector<PrefillItem> prefillItems_;
  std::vector<DecodeItem> decodeItems_;
  std::vector<int> tokensOut_;
  RequestQueue<Pending>::Taken taken_;

  std::mutex joinMutex_;  // std::thread::join must not be called by two threads at once
  std::thread scheduler_;  // last member: starts when everything above exists
};

}  // namespace tinyllm
