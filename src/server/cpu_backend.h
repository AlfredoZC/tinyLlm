#pragma once

// The CPU implementation of the backend: CpuEngine with one KvCache per slot, allocated once.
//
// Parallelism (the backend has no batched matrix product, so the batch is a loop over requests):
//   IntraOp         each request runs through CpuEngine with the thread pool (CPU-mt of D27): the threads
//                   split every linear and the attention of ONE request. Good for few requests.
//   AcrossRequests  each request of the step is one job of the pool and runs through a sequential engine:
//                   the threads split the BATCH. Needs no synchronization inside the engine, and the more
//                   requests are active the better it uses the cores. This is the CPU analogue of what
//                   batching does on the GPU. No equivalent in the course beyond the fan-out of
//                   09_task_parallelism/example_50.cpp (one future per chunk, gathered at the end).
// Both give bit-identical logits to the sequential engine (cpu_ops_mt.h), so the tokens do not depend on
// the mode: tests/test_server.cpp compares them.

#include <memory>
#include <vector>

#include "model/cpu_engine.h"
#include "parallel/thread_pool.h"
#include "server/backend.h"

namespace tinyllm {

enum class CpuParallelism { IntraOp, AcrossRequests };

class CpuBackend : public InferenceBackend {
 public:
  // threads <= 1: no pool, everything on the scheduler thread. The weights must outlive the backend.
  CpuBackend(const ModelWeights& weights, int numSlots, int threads = 1,
             CpuParallelism parallelism = CpuParallelism::IntraOp);

  const ModelConfig& config() const override { return weights_.config; }
  int numSlots() const override { return static_cast<int>(caches_.size()); }
  // K and V only (kvCacheBytes, the formula of D15), the same quantity GpuEngine::kvBytesPerSlot reports; the
  // convolution history adds numLayers * (convWidth - 1) * dModel * 4 bytes per slot (18 KiB of 3 MiB).
  size_t kvBytesPerSlot() const override { return kvCacheBytes(weights_.config, caches_.front().capacity); }
  std::string name() const override;

  void prefill(const PrefillItem* items, int count, int* firstTokens) override;
  void decodeStep(const DecodeItem* items, int count, int* nextTokens) override;

 private:
  // Runs job(i) for i in [0, count): on the pool when the mode asks for it, else here. If any job throws,
  // all of them still finish before the first exception is rethrown (they hold references to this call).
  template <typename Job>
  void forEachRequest(int count, Job job);

  const ModelWeights& weights_;
  CpuParallelism parallelism_;
  std::unique_ptr<ThreadPool> pool_;  // declared before the engine, which keeps a pointer to it
  CpuEngine engine_;
  std::vector<KvCache> caches_;       // one per slot
  std::vector<float> logits_;         // [numSlots][vocabSize]: row i is the logits of item i of the call
};

}  // namespace tinyllm
