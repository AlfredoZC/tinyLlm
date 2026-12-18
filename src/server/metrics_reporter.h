#pragma once

// A thread that calls `report` with a snapshot of the server every `period`, until it is destroyed.
// Mirrors `MetricsPrinter` of reference/server_example/tiny_server.cpp: the wait between reports is a
// timed wait on a condition variable (04_tasks_futures_promises/example_21.cpp shows wait_for on a future;
// the condition variable with a predicate is 07_condition_variables_queue/example_41.cpp), so the
// destructor wakes it at once instead of waiting for a sleep to end.
//
// The callback runs on the reporter's thread: it only reads the snapshot (atomics and a copy of the
// latency list), it never touches the engine or the GPU.

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

#include "server/metrics.h"
#include "server/server.h"

namespace tinyllm {

class MetricsReporter {
 public:
  MetricsReporter(const Server& server, std::chrono::milliseconds period,
                  std::function<void(const MetricsSnapshot&)> report)
      : server_(server), period_(period), report_(std::move(report)), thread_([this] { loop(); }) {}

  ~MetricsReporter() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    wake_.notify_one();
    thread_.join();
  }

  MetricsReporter(const MetricsReporter&) = delete;
  MetricsReporter& operator=(const MetricsReporter&) = delete;

 private:
  void loop() {
    std::unique_lock<std::mutex> lock(mutex_);
    // wait_for returns the predicate: false = the period elapsed (report), true = asked to stop.
    while (!wake_.wait_for(lock, period_, [&] { return stop_; })) {
      lock.unlock();  // never call out while holding the mutex the destructor needs
      try {
        report_(server_.snapshot());
      } catch (...) {
        // a callback that throws must not end the reporter thread (std::terminate): the next period tries again
      }
      lock.lock();
    }
  }

  const Server& server_;
  const std::chrono::milliseconds period_;
  std::function<void(const MetricsSnapshot&)> report_;
  std::mutex mutex_;
  std::condition_variable wake_;
  bool stop_ = false;
  std::thread thread_;  // last member: starts after everything else is built
};

}  // namespace tinyllm
