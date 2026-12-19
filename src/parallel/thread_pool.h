#pragma once

// Thread pool for the multithreaded CPU engine (CPU-mt).
//
//   ThreadPool    course 09_task_parallelism/example_55.cpp, unchanged except size() and the
//                 check that there is at least one worker. N threads are created once and
//                 wait on a monitor queue (mutex + condition variable); submit() returns a
//                 future through std::packaged_task.
//   parallelFor   course 10_data_parallelism/example_58.cpp (blurParallel): the range is cut
//                 into strips of ceil(n / parts) items, one job per strip, and the caller
//                 waits on every future before it returns.
//
// Why a pool and not std::async per operation: creating a thread costs about 50-100 us, and a
// decode step has about 25 parallel regions (4 linears per layer x 6 layers + the unembed) in
// roughly 1.9 ms. One thread per strip and region would cost more than the step itself.

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace tinyllm {

class ThreadPool {
 public:
  explicit ThreadPool(size_t nWorkers) {
    if (nWorkers == 0) {
      throw std::invalid_argument("ThreadPool needs at least one worker");
    }
    for (size_t i = 0; i < nWorkers; ++i) {
      _workers.emplace_back([this] { workerLoop(); });
    }
  }

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(_mutex);
      _stopping = true;  // checked inside the wait predicate, so no worker misses it
    }
    _cond.notify_all();
    for (std::thread& worker : _workers) {
      worker.join();  // the jobs already queued still run before each worker returns
    }
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  // Submit any callable with no arguments; the future gives its result (or its exception).
  template <class Fn>
  auto submit(Fn fn) -> std::future<decltype(fn())> {
    using Result = decltype(fn());
    // packaged_task is move-only and std::function needs a copyable callable: share it.
    auto task = std::make_shared<std::packaged_task<Result()>>(std::move(fn));
    std::future<Result> result = task->get_future();
    {
      std::lock_guard<std::mutex> lock(_mutex);
      _jobs.push([task] { (*task)(); });
    }
    _cond.notify_one();
    return result;
  }

  size_t size() const { return _workers.size(); }

 private:
  void workerLoop() {
    while (true) {
      std::function<void()> job;
      {
        std::unique_lock<std::mutex> lock(_mutex);
        _cond.wait(lock, [this] { return _stopping || !_jobs.empty(); });
        if (_stopping && _jobs.empty()) {
          return;
        }
        job = std::move(_jobs.front());
        _jobs.pop();
      }
      job();  // run OUTSIDE the lock, so the other workers can take jobs meanwhile
    }
  }

  std::vector<std::thread> _workers;
  std::queue<std::function<void()>> _jobs;
  std::mutex _mutex;
  std::condition_variable _cond;
  bool _stopping = false;
};

// Calls fn(from, to) on disjoint strips that together cover [begin, end), at most one strip per
// worker, and returns when all of them have finished. fn must only write to its own strip.
// min_items is the grain: no strip has fewer items than that (unless the whole range is smaller, which
// is then one strip). Every strip costs the caller about 6 us (a mutex, a notify, a future to wait
// for), so a strip must carry more work than that: a decode step of the initial model has about 25
// parallel regions of 5 to 60 us of work, and with one strip per worker on 16 workers it ran 2.1 times
// SLOWER than the sequential code (decisiones.md E3).
// Do not call it from inside a job of the same pool: the caller blocks a worker while it waits.
template <class Fn>
void parallelFor(ThreadPool& pool, int begin, int end, Fn fn, int min_items = 1) {
  const int count = end - begin;
  if (count <= 0) {
    return;
  }
  const int byGrain = std::max(1, count / std::max(1, min_items));
  const int parts = static_cast<int>(std::min<size_t>(pool.size(), static_cast<size_t>(std::min(count, byGrain))));
  const int chunk = (count + parts - 1) / parts;  // round up, as rowsPerTask in example_58

  std::vector<std::future<void>> pending;
  pending.reserve(static_cast<size_t>(parts));
  for (int part = 0; part < parts; ++part) {
    const int from = begin + part * chunk;
    const int to = std::min(end, from + chunk);
    if (from >= to) {
      break;
    }
    pending.push_back(pool.submit([fn, from, to] { fn(from, to); }));  // copies: from/to change next turn
  }
  // Wait for every strip before get() can rethrow: if one strip failed and we returned at once,
  // the others would keep writing into arrays the caller may already be freeing.
  for (std::future<void>& strip : pending) {
    strip.wait();
  }
  for (std::future<void>& strip : pending) {
    strip.get();
  }
}

}  // namespace tinyllm
