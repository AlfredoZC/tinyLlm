// The thread pool of the CPU-mt engine: every job runs, parallelFor covers each index exactly once
// with at most one strip per worker, a failing strip reaches the caller, and the edge cases
// (empty range, more workers than items, zero workers) behave. Run it under ThreadSanitizer too
// (-DENABLE_TSAN=ON): it must report no data race.

#include <atomic>
#include <chrono>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "parallel/thread_pool.h"
#include "test_framework.h"

using namespace tinyllm;

TEST(submit_returns_the_result_of_every_job) {
  ThreadPool pool(4);
  std::vector<std::future<long>> results;
  for (long i = 0; i < 1000; ++i) {
    results.push_back(pool.submit([i] { return i * i; }));
  }
  long sum = 0;
  for (std::future<long>& result : results) {
    sum += result.get();
  }
  EXPECT_EQ(sum, 332833500L);  // 0^2 + 1^2 + ... + 999^2 = 999 * 1000 * 1999 / 6
}

TEST(destructor_runs_the_jobs_already_queued) {
  std::atomic<int> finished{0};
  {
    ThreadPool pool(2);
    for (int i = 0; i < 50; ++i) {
      pool.submit([&finished] {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        finished.fetch_add(1);
      });
    }
  }  // the futures were dropped on purpose: the destructor alone must drain the queue
  EXPECT_EQ(finished.load(), 50);
}

TEST(parallel_for_covers_each_index_exactly_once) {
  // Sizes that divide evenly, that do not, and that are smaller than the pool.
  const int counts[] = {1, 3, 10, 1000, 1024};
  const size_t workerCounts[] = {1, 2, 3, 4, 16};
  for (size_t workers : workerCounts) {
    ThreadPool pool(workers);
    for (int count : counts) {
      const int begin = 5;  // a range that does not start at 0
      std::vector<int> hits(static_cast<size_t>(begin + count + 5), 0);
      // Each strip writes only its own indices, so the plain ints need no lock.
      parallelFor(pool, begin, begin + count, [&hits](int from, int to) {
        for (int i = from; i < to; ++i) {
          ++hits[static_cast<size_t>(i)];
        }
      });
      for (size_t i = 0; i < hits.size(); ++i) {
        const bool inside = static_cast<int>(i) >= begin && static_cast<int>(i) < begin + count;
        EXPECT_EQ(hits[i], inside ? 1 : 0);
      }
    }
  }
}

TEST(parallel_for_makes_at_most_one_strip_per_worker) {
  ThreadPool pool(4);
  std::atomic<int> strips{0};
  parallelFor(pool, 0, 1024, [&strips](int, int) { strips.fetch_add(1); });
  EXPECT_EQ(strips.load(), 4);  // 1024 / 4 = 256 per strip

  strips = 0;
  parallelFor(pool, 0, 10, [&strips](int, int) { strips.fetch_add(1); });
  EXPECT_EQ(strips.load(), 4);  // chunk 3: strips of 3, 3, 3, 1

  strips = 0;
  parallelFor(pool, 0, 2, [&strips](int, int) { strips.fetch_add(1); });
  EXPECT_EQ(strips.load(), 2);  // fewer items than workers: no empty strip
}

TEST(parallel_for_never_makes_a_strip_smaller_than_min_items) {
  ThreadPool pool(8);
  std::mutex mutex;
  std::vector<int> sizes;
  auto record = [&](int from, int to) {
    std::lock_guard<std::mutex> lock(mutex);
    sizes.push_back(to - from);
  };
  parallelFor(pool, 0, 25, record, 10);  // floor(25 / 10) = 2 strips, 13 and 12 items: none below 10
  EXPECT_EQ(sizes.size(), static_cast<size_t>(2));
  int total = 0;
  for (const int size : sizes) {
    total += size;
    EXPECT_TRUE(size >= 10);
  }
  EXPECT_EQ(total, 25);

  sizes.clear();
  parallelFor(pool, 0, 5, record, 10);  // fewer items than min_items: one strip with everything
  EXPECT_EQ(sizes.size(), static_cast<size_t>(1));
  EXPECT_EQ(sizes[0], 5);

  sizes.clear();
  parallelFor(pool, 0, 80, record, 1);  // the default behaviour: one strip per worker
  EXPECT_EQ(sizes.size(), static_cast<size_t>(8));
}

TEST(parallel_for_with_an_empty_range_calls_nothing) {
  ThreadPool pool(4);
  std::atomic<int> calls{0};
  parallelFor(pool, 7, 7, [&calls](int, int) { calls.fetch_add(1); });
  parallelFor(pool, 7, 3, [&calls](int, int) { calls.fetch_add(1); });
  EXPECT_EQ(calls.load(), 0);
}

TEST(parallel_for_rethrows_after_every_strip_finished) {
  ThreadPool pool(4);
  std::atomic<int> finishedStrips{0};
  bool caught = false;
  try {
    parallelFor(pool, 0, 400, [&finishedStrips](int from, int) {
      if (from == 0) {
        throw std::runtime_error("strip 0 failed");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      finishedStrips.fetch_add(1);
    });
  } catch (const std::runtime_error&) {
    caught = true;
    // The other three strips were waited for before the exception reached us.
    EXPECT_EQ(finishedStrips.load(), 3);
  }
  EXPECT_TRUE(caught);

  // The pool is still usable after a failed job.
  std::future<int> answer = pool.submit([] { return 42; });
  EXPECT_EQ(answer.get(), 42);
}

TEST(pool_without_workers_is_rejected) {
  bool rejected = false;
  try {
    ThreadPool pool(0);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  EXPECT_TRUE(rejected);
}

int main() { return RUN_ALL_TESTS(); }
