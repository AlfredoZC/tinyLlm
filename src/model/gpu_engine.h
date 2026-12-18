#pragma once

// GPU inference engine ("GPU-naive" and "GPU-opt"): the same transformer as CpuEngine (reference/model.py) with every
// operation running as a CUDA kernel of src/model/kernels/gpu_ops.h. The header compiles without CUDA; the .cu file
// goes through common/cuda_compat.h, which emulates the launches with threads (slow, for the tests only).
//
// Memory, all on the device and allocated once in the constructor (a decode step allocates nothing):
//   weights      every tensor of weights.bin in one allocation, copied once (weightsUploadMs()).
//   KV pool      numSlots + 1 slots; slot s of layer l holds K and V as [head][capacity][headDim] (D15), so
//                keys[l] = [slot][head][capacity][headDim]. Each request owns one slot. The extra slot is the
//                engine's own (forward without a cache and generateGreedy).
//   history      the convolution history of every slot, [slot][layer][convWidth - 1][dModel]: one memset resets a slot.
//   workspace    the activations of up to max(maxBatch, maxPrefillTokens) rows: stream, normalized rows, conv output,
//                qkv, q, attention output, projection, MLP hidden, logits, and the small int arrays of a step
//                (tokens, slots, positions) that are copied with one cudaMemcpy.
//
// Threading: like the GPU itself, an engine is used by ONE thread (the scheduler of the server). Nothing here locks.
//
// Batched decode: decodeBatch takes several requests, each in its own slot and at its own position, and runs one
// step for all of them: the linears see a [batch, dModel] matrix (the weights are read once for the whole batch),
// the convolution and the attention read each request's own history and KV cache.
//
// Profiling: prefill, decode and sample are NVTX ranges (common/nvtx_ranges.h); "tokenize" is the caller's.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "model/kernels/gpu_ops.h"
#include "model/model_config.h"
#include "model/weights.h"

namespace tinyllm {

struct GpuEngineOptions {
  GpuImpl impl = GpuImpl::Optimized;
  int maxBatch = 1;           // most requests in one decodeBatch
  int numSlots = 0;           // KV cache slots for requests; 0: maxBatch
  int capacity = 0;           // positions per slot; 0: the whole context
  int maxPrefillTokens = 0;   // longest prompt; 0: capacity
};

// Time of the last prefill / decode step, split the way the report needs it (ms).
struct GpuStepTimes {
  double uploadMs = 0.0;    // small int arrays (tokens, slots, positions) to the device
  double gpuMs = 0.0;       // all kernels, CUDA events (wall clock in the emulation)
  double downloadMs = 0.0;  // logits to the host (includes waiting for the kernels still running)
};

struct GpuEngineBuffers;  // device memory, defined in gpu_engine.cu

class GpuEngine {
 public:
  // Copies the weights to the device. Throws std::invalid_argument for an unusable configuration (see
  // validateConfig, a head_dim or conv_width the kernels do not support, bad options) and std::runtime_error when
  // the device runs out of memory.
  GpuEngine(const ModelWeights& weights, const GpuEngineOptions& options = GpuEngineOptions());
  ~GpuEngine();
  GpuEngine(const GpuEngine&) = delete;
  GpuEngine& operator=(const GpuEngine&) = delete;

  const ModelConfig& config() const { return config_; }
  GpuImpl impl() const { return options_.impl; }
  int maxBatch() const { return options_.maxBatch; }
  int numSlots() const { return options_.numSlots; }
  int capacity() const { return options_.capacity; }

  // ---- Slots (one per request) ----
  // acquireSlot returns a free slot, empty (length 0, history zero); throws std::runtime_error when all are busy.
  int acquireSlot();
  void releaseSlot(int slot);          // the slot becomes free; throws std::invalid_argument if it was not busy
  void resetSlot(int slot);            // length 0 and zero history, keeps the slot
  int slotLength(int slot) const;      // positions filled so far
  // Declares that the first `length` positions of the slot hold a sequence (0 <= length <= capacity). For benchmarks: a
  // decode step at a given context can be timed without prefilling that context again (the K and V below `length`
  // keep whatever they held; the work of a step does not depend on it).
  void setSlotLength(int slot, int length);
  int freeSlots() const;

  // ---- Inference (all return logits on the host) ----
  // Prompt of a request: fills the slot from position 0 (it must be empty) and returns the logits of the last
  // prompt token [vocabSize]. Throws std::invalid_argument for an empty or too long prompt, a token >= vocabSize,
  // a bad or non-empty slot (model.py prefill).
  std::vector<float> prefill(const std::vector<uint16_t>& prompt, int slot);

  // One decode step of one request: appends `token` at position slotLength(slot) and returns its logits.
  std::vector<float> decodeStep(uint16_t token, int slot);

  // One step for `count` requests at once: request i appends tokens[i] to slots[i]. logits receives
  // [count, vocabSize] on the host. Slots must be distinct and busy, count <= maxBatch; throws
  // std::invalid_argument otherwise and std::runtime_error if a slot is full. No device allocation happens here.
  void decodeBatch(const int* slots, const uint16_t* tokens, int count, float* logits);

  // The same step without the copy of the logits to the host: they stay in deviceLogits() (rows 0..count-1, in
  // the order of `slots`) for GpuSampler::sampleRequestsDevice. Returns when the kernels have finished.
  // lastTimes().downloadMs is 0 after it. Same validation and exceptions as decodeBatch.
  void decodeBatchDevice(const int* slots, const uint16_t* tokens, int count);

  // The logits of the last decodeBatch / decodeStep, still on the device: [maxBatch, vocabSize] (for sampling on
  // the GPU without a round trip through the host).
  const float* deviceLogits() const;

  // Whole sequence at once with no persistent cache (model.py forward): logits of every position
  // [tokens.size(), vocabSize]; forwardLastLogits only the last row. They use the engine's own slot.
  std::vector<float> forward(const std::vector<uint16_t>& tokens);
  std::vector<float> forwardLastLogits(const std::vector<uint16_t>& tokens);

  // Greedy generation (model.py generate_greedy): prefill, then argmax and one decode step per token, in the
  // engine's own slot. Up to numNewTokens tokens (fewer if the cache fills first).
  std::vector<uint16_t> generateGreedy(const std::vector<uint16_t>& prompt, int numNewTokens);

  // ---- Sizes and times ----
  size_t weightsBytes() const;                  // device bytes of the weights
  size_t kvBytesPerSlot() const;                // K and V of one slot
  size_t kvPoolBytes() const;                   // K and V of every slot (numSlots + 1)
  size_t workspaceBytes() const;                // activations and scratch
  double weightsUploadMs() const { return weightsUploadMs_; }
  const GpuStepTimes& lastTimes() const { return lastTimes_; }

 private:
  struct Rows;  // how the rows of a step map to slots and positions
  void checkTokens(const std::vector<uint16_t>& tokens) const;
  void checkSlot(int slot, bool needBusy) const;
  void runLayers(int rows, const Rows& map);
  // Final LayerNorm and unembed of `rows` rows of the stream starting at row `firstRow`, into the logits buffer.
  void finishLogits(int firstRow, int rows);
  std::vector<float> prefillInternal(const std::vector<uint16_t>& prompt, int slot, bool allLogits);

  ModelConfig config_;
  GpuEngineOptions options_;
  GpuEngineBuffers* buffers_;
  std::vector<int> slotLength_;
  std::vector<char> slotBusy_;
  std::vector<int> hostParams_;  // tokens, slots, positions of the step: one copy to the device
  double weightsUploadMs_ = 0.0;
  GpuStepTimes lastTimes_;
};

}  // namespace tinyllm
