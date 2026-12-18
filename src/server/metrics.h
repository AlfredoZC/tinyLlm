#pragma once

// Live metrics of the server.
//
//   Counters      plain std::atomic<uint64_t>/<int>, updated with fetch_add by the scheduler thread and the
//                 client threads, read by the reporter thread while they change. Mirrors the `Metrics`
//                 struct of reference/server_example/tiny_server.cpp and
//                 08_atomics_memory_model/example_43.cpp (atomic counting; the mutex and plain-int versions
//                 of that example are what bench_server compares against).
//   LatencyLog    the total latency of every finished request, behind a mutex (a monitor like
//                 07_condition_variables_queue/example_39.cpp): a list that grows cannot be one atomic.
//                 It is written once per request, not once per token, so the lock is cheap.
//   percentile    p50 / p95 of a list of times. No equivalent in the course (the course prints means).
//   MetricsSnapshot  one consistent-enough copy of everything, for the reporter and the benchmarks. The
//                 counters are read one by one, not together, so a snapshot taken while the server runs
//                 can be a step apart between two fields; after shutdown it is exact.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <vector>

namespace tinyllm {

// Linear interpolation between the two closest ranks (the default of numpy.percentile), so the numbers
// compare with the Python side of the report. `fraction` is 0..1 (0.95 = p95) and is clamped;
// an empty list gives 0. The vector is taken by value because it is sorted.
double percentile(std::vector<double> values, double fraction);

struct Counters {
  // Written by the clients' threads (submit)...
  std::atomic<uint64_t> submitted{0};  // accepted into the queue
  std::atomic<uint64_t> rejected{0};   // refused by submit: invalid, queue full, server stopped
  std::atomic<int> queueDepth{0};      // waiting in the queue right now
  // ...and by the scheduler thread.
  std::atomic<uint64_t> completed{0};
  std::atomic<uint64_t> failed{0};     // backend failure or cancelled by shutdown
  std::atomic<uint64_t> promptTokens{0};
  std::atomic<uint64_t> tokensGenerated{0};  // the first token of each request included
  std::atomic<uint64_t> decodeSteps{0};
  std::atomic<uint64_t> batchSlotsUsed{0};   // sum over decode steps of the batch size
  std::atomic<int> activeBatch{0};           // requests in the batch right now
};

class LatencyLog {
 public:
  void add(double milliseconds);
  std::vector<double> samples() const;  // a copy, so the caller can sort it without holding the lock

 private:
  mutable std::mutex mutex_;
  std::vector<double> values_;
};

struct MetricsSnapshot {
  uint64_t submitted = 0, rejected = 0, completed = 0, failed = 0;
  uint64_t promptTokens = 0, tokensGenerated = 0, decodeSteps = 0, batchSlotsUsed = 0;
  int queueDepth = 0, activeBatch = 0;
  uint64_t latencySamples = 0;
  double p50Ms = 0.0, p95Ms = 0.0, meanMs = 0.0;  // total latency (submit to finished) of finished requests
  double elapsedSeconds = 0.0;                    // since the server started
  std::chrono::steady_clock::time_point takenAt;

  double meanBatch() const {
    return decodeSteps == 0 ? 0.0 : static_cast<double>(batchSlotsUsed) / static_cast<double>(decodeSteps);
  }
  double tokensPerSecond() const {
    return elapsedSeconds <= 0.0 ? 0.0 : static_cast<double>(tokensGenerated) / elapsedSeconds;
  }
};

}  // namespace tinyllm
