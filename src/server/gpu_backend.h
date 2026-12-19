#pragma once

// The GPU implementation of the backend: GpuEngine (batched decode, one KV-cache slot per request on the
// device) plus GpuSampler (sampleRequests). Like every backend it is used by the scheduler thread alone, so
// the CUDA context, the device buffers and the sampler need no locking: that thread is "the thread that owns
// the GPU" of the project statement, and no client thread reaches CUDA.
//
// The engine and the sampler already compile without CUDA (their .cu files are emulated with threads), so this
// file has no #ifdef; whether to offer the GPU at all is decided by createBackend (backend_factory.h).
//
// Per decode step the logits never leave the device: the engine leaves them in GpuEngine::deviceLogits()
// (decodeBatchDevice) and GpuSampler::sampleRequestsDevice reads them there; only the token ids come back. A
// prefill still returns its logits to the host and uses the host entry point of the sampler (once per request).

#include <memory>
#include <vector>

#include "model/gpu_engine.h"
#include "sampling/gpu_sampling.h"
#include "server/backend.h"

namespace tinyllm {

class GpuBackend : public InferenceBackend {
 public:
  // numSlots = the largest batch. Throws what GpuEngine throws (bad configuration, out of device memory).
  GpuBackend(const ModelWeights& weights, int numSlots, GpuImpl impl = GpuImpl::Optimized);

  const ModelConfig& config() const override { return engine_.config(); }
  int numSlots() const override { return static_cast<int>(slots_.size()); }
  size_t kvBytesPerSlot() const override { return engine_.kvBytesPerSlot(); }
  std::string name() const override { return "gpu"; }

  void prefill(const PrefillItem* items, int count, int* firstTokens) override;
  void decodeStep(const DecodeItem* items, int count, int* nextTokens) override;

 private:
  static GpuEngineOptions optionsFor(const ModelWeights& weights, int numSlots, GpuImpl impl);

  GpuEngine engine_;
  GpuSampler sampler_;
  std::vector<int> slots_;            // the server's slot index -> the engine's slot, all acquired up front
  std::vector<float> logits_;         // [numSlots][vocab]: the logits of the prefilled requests of the current call
  std::vector<Sampler*> samplerPtrs_;
  std::vector<int> engineSlots_;
  std::vector<uint16_t> tokens_;
};

}  // namespace tinyllm
