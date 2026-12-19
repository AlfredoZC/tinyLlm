#pragma once

// The model computation behind the server. The scheduler thread is the only caller of every method
// below (after construction), so an implementation needs no locking of its own, and a GPU backend can
// keep a CUDA context, streams and device buffers that only that one thread touches.
//
// The unit of state is a SLOT: the KV cache (and whatever else a request needs on the device) of one
// active request. A backend creates numSlots() of them once, at construction; the server hands a free
// slot to each admitted request and takes it back when the request leaves the batch, so nothing is
// allocated while serving. A slot is reset by prefill itself.
//
// Sampling is part of the backend because a GPU backend keeps the logits on the device and samples them
// there; a CPU backend runs sample_requests over its logits. Either way the token of a request depends
// only on its logits and its own Sampler (docs D40), not on the batch around it.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "model/model_config.h"
#include "sampling/sampler.h"

namespace tinyllm {

struct PrefillItem {
  int slot = 0;                           // free slot: its cache is reset and filled with the prompt
  const std::vector<uint16_t>* prompt = nullptr;  // 1..context tokens
  Sampler* sampler = nullptr;             // this request's generator
};

struct DecodeItem {
  int slot = 0;           // the slot of an active request
  uint16_t token = 0;     // its last token, which this step feeds to the model (at position cache.length)
  Sampler* sampler = nullptr;
};

class InferenceBackend {
 public:
  virtual ~InferenceBackend() = default;

  virtual const ModelConfig& config() const = 0;
  virtual int numSlots() const = 0;           // the largest batch this backend can hold
  virtual size_t kvBytesPerSlot() const = 0;  // memory of one slot's cache (host or device)
  virtual std::string name() const = 0;       // for the logs and the demo header

  // Runs the prompts and samples the first token of each: firstTokens[i] belongs to items[i].
  // Throws if it cannot (the server then fails those requests and goes on).
  virtual void prefill(const PrefillItem* items, int count, int* firstTokens) = 0;

  // One decode step for `count` active requests (distinct slots): feeds each its last token and samples
  // the next one into nextTokens[i]. The context check is the server's, not the backend's.
  virtual void decodeStep(const DecodeItem* items, int count, int* nextTokens) = 0;
};

}  // namespace tinyllm
