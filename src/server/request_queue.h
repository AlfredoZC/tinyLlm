#pragma once

// The queue between the client threads and the scheduler: a monitor (the mutex lives inside the class
// with the data it protects, 07_condition_variables_queue/example_39.cpp) whose consumer waits on a
// condition variable (example_41.cpp and the shutdown of example_42.cpp). Mirrors `RequestQueue` of
// reference/server_example/tiny_server.cpp, with three additions:
//   - a capacity: a full queue refuses instead of growing without limit (backpressure);
//   - push hands the request back when it refuses, so the caller can fail its promise;
//   - cancel(): shutdown that does not wait for the pending work.
// The scheduler blocks in take() only when its batch is empty; with work in flight it takes what is
// there and goes on. Nobody polls and nobody sleeps: every wait is a wait on the condition variable.

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace tinyllm {

template <typename Item>
class RequestQueue {
 public:
  enum class PushResult { Accepted, Full, Closed };

  struct Taken {
    std::vector<std::unique_ptr<Item>> items;
    bool cancelled = false;  // cancel() was called: `items` holds everything that was still queued
    bool drained = false;    // closed and nothing left in the queue
  };

  explicit RequestQueue(size_t capacity) : capacity_(capacity) {}

  // Takes the request only when it returns Accepted; otherwise the caller still owns it.
  PushResult push(std::unique_ptr<Item>& item) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (closed_) return PushResult::Closed;
      if (items_.size() >= capacity_) return PushResult::Full;
      items_.push_back(std::move(item));
    }
    ready_.notify_one();
    return PushResult::Accepted;
  }

  // Moves up to maxCount requests into `out` (cleared first, so its storage is reused). With
  // waitForWork it blocks until there is a request, or the queue is closed or cancelled.
  void take(size_t maxCount, bool waitForWork, Taken& out) {
    out.items.clear();
    out.cancelled = false;
    std::unique_lock<std::mutex> lock(mutex_);
    if (waitForWork) ready_.wait(lock, [&] { return !items_.empty() || closed_; });
    if (cancelled_) {
      while (!items_.empty()) {
        out.items.push_back(std::move(items_.front()));
        items_.pop_front();
      }
      out.cancelled = true;
      out.drained = true;
      return;
    }
    while (!items_.empty() && out.items.size() < maxCount) {
      out.items.push_back(std::move(items_.front()));
      items_.pop_front();
    }
    out.drained = closed_ && items_.empty();
  }

  // No more pushes; what is queued is still served (graceful shutdown).
  void close() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
    }
    ready_.notify_all();
  }

  // No more pushes, and the scheduler must fail what is queued instead of serving it.
  void cancel() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
      cancelled_ = true;
    }
    ready_.notify_all();
  }

  size_t size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return items_.size();
  }

 private:
  const size_t capacity_;
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::unique_ptr<Item>> items_;
  bool closed_ = false;
  bool cancelled_ = false;
};

}  // namespace tinyllm
