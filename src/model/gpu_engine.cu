// GPU inference engine: see gpu_engine.h. The forward pass is the one of CpuEngine::runLayers (and of
// reference/model.py), one kernel call of gpu_ops.h in place of each cpu_ops.h call; prefill and decode share it, as on the
// CPU: prefill runs n rows of one slot, a decode batch runs one row for each of several slots. The Optimized engine
// fuses the residual additions and the GELU into the kernels before them (gpu_linear and gpu_causal_conv1d epilogues);
// the Naive engine runs them as separate kernels.

#include "model/gpu_engine.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

#include "cuda_compat.h"
#include "model/cpu_ops.h"
#include "nvtx_ranges.h"

namespace tinyllm {

namespace {

// Same epsilon as LAYERNORM_EPS in reference/model.py and cpu_engine.cpp.
constexpr float LAYERNORM_EPS = 1e-5f;
// Naive attention keeps the score matrix in global memory: at most this many floats of scratch (64 MB), unless one decode
// batch needs more (then the batch fits in one pass).
constexpr size_t NAIVE_SCORES_BUDGET_FLOATS = size_t{16} << 20;

size_t roundUp(size_t value, size_t multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

double millisecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

[[noreturn]] void fail(const std::string& message) {
  throw std::invalid_argument(message);
}

}  // namespace

// Device pointers of the weights of one layer.
struct LayerPointers {
  const float *ln1Weight, *ln1Bias, *convWeight, *convBias, *ln2Weight, *ln2Bias, *qkvWeight, *qkvBias, *projWeight,
      *projBias, *ln3Weight, *ln3Bias, *fc1Weight, *fc1Bias, *fc2Weight, *fc2Bias;
};

struct GpuEngineBuffers {
  // weights
  float* weights = nullptr;
  size_t weightFloats = 0;
  const float* tokEmb = nullptr;
  const float* posEmb = nullptr;
  const float* lnFWeight = nullptr;
  const float* lnFBias = nullptr;
  std::vector<LayerPointers> layers;
  // KV pool and convolution history
  float* keys = nullptr;
  float* values = nullptr;
  float* history = nullptr;
  size_t kvLayerStride = 0;   // floats between layers in keys / values: totalSlots * kvSlotStride
  size_t kvSlotStride = 0;    // floats of one slot of one layer: numHeads * capacity * headDim
  size_t historyLayerStride = 0;  // (convWidth - 1) * dModel
  size_t historySlotStride = 0;   // numLayers * historyLayerStride
  // workspace
  int rowsCapacity = 0;
  float* stream = nullptr;
  float* normed = nullptr;
  float* convOut = nullptr;
  float* qkv = nullptr;
  float* q = nullptr;
  float* attention = nullptr;
  float* projected = nullptr;
  float* hidden = nullptr;
  float* mlpOut = nullptr;
  float* logits = nullptr;
  float* scores = nullptr;
  size_t scoresCapacity = 0;
  int* params = nullptr;  // tokens, slots, positions of a step, packed (3 * rows ints)
  size_t workspaceFloats = 0;
#ifdef __CUDACC__
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
#endif

  void release() {
    cudaFree(weights);
    cudaFree(keys);
    cudaFree(values);
    cudaFree(history);
    cudaFree(stream);
    cudaFree(normed);
    cudaFree(convOut);
    cudaFree(qkv);
    cudaFree(q);
    cudaFree(attention);
    cudaFree(projected);
    cudaFree(hidden);
    cudaFree(mlpOut);
    cudaFree(logits);
    cudaFree(scores);
    cudaFree(params);
#ifdef __CUDACC__
    if (start != nullptr) {
      cudaEventDestroy(start);
    }
    if (stop != nullptr) {
      cudaEventDestroy(stop);
    }
#endif
  }
};

struct GpuEngine::Rows {
  const int* slots = nullptr;      // per row (decode batch), or null
  const int* positions = nullptr;  // per row, or null
  int slot0 = 0;                   // the slot of a prefill
  int position0 = 0;               // its first position
  bool batch = false;              // one token per request (decode) as opposed to one sequence (prefill)
};

namespace {

template <class T>
T* allocate(size_t count, size_t* floatCounter = nullptr) {
  T* pointer = nullptr;
  gpu_check(cudaMalloc(&pointer, (count == 0 ? 1 : count) * sizeof(T)), "cudaMalloc");
  if (floatCounter != nullptr) {
    *floatCounter += count;
  }
  return pointer;
}

}  // namespace

GpuEngine::GpuEngine(const ModelWeights& weights, const GpuEngineOptions& options)
    : config_(weights.config), options_(options), buffers_(new GpuEngineBuffers()) {
  try {
    validateConfig(config_);
    if (options_.maxBatch < 1) {
      fail("maxBatch must be >= 1");
    }
    if (options_.numSlots == 0) {
      options_.numSlots = options_.maxBatch;
    }
    if (options_.numSlots < 1) {
      fail("numSlots must be >= 1");
    }
    if (options_.capacity == 0) {
      options_.capacity = config_.context;
    }
    if (options_.capacity < 1 || options_.capacity > config_.context) {
      fail("capacity " + std::to_string(options_.capacity) + " is outside 1.." + std::to_string(config_.context));
    }
    if (options_.maxPrefillTokens == 0) {
      options_.maxPrefillTokens = options_.capacity;
    }
    if (options_.maxPrefillTokens < 1 || options_.maxPrefillTokens > options_.capacity) {
      fail("maxPrefillTokens is outside 1..capacity");
    }
    if (config_.convWidth > gpu_max_conv_width()) {
      fail("conv_width " + std::to_string(config_.convWidth) + " is wider than the GPU kernels support (" +
           std::to_string(gpu_max_conv_width()) + ")");
    }
    if (options_.impl == GpuImpl::Optimized && config_.headDim() > gpu_attention_max_head_dim()) {
      fail("head_dim " + std::to_string(config_.headDim()) + " is wider than the attention kernel supports (" +
           std::to_string(gpu_attention_max_head_dim()) + ")");
    }
    GpuEngineBuffers& b = *buffers_;
    const size_t d = static_cast<size_t>(config_.dModel);
    const size_t heads = static_cast<size_t>(config_.numHeads);
    const size_t headDim = static_cast<size_t>(config_.headDim());
    const size_t layers = static_cast<size_t>(config_.numLayers);
    const size_t vocab = static_cast<size_t>(config_.vocabSize);
    const size_t capacity = static_cast<size_t>(options_.capacity);
    const size_t totalSlots = static_cast<size_t>(options_.numSlots) + 1;  // + the engine's own
    const size_t numHistory = static_cast<size_t>(config_.convWidth - 1);

#ifdef __CUDACC__
    gpu_check(cudaEventCreate(&b.start), "cudaEventCreate");
    gpu_check(cudaEventCreate(&b.stop), "cudaEventCreate");
#endif

    // ---- weights: one allocation, every tensor starts at a multiple of 64 floats (256 bytes) ----
    std::vector<std::pair<const std::vector<float>*, const float**>> tensors;
    std::vector<LayerPointers> layerPointers(layers);
    tensors.push_back({&weights.tokEmb, &b.tokEmb});
    tensors.push_back({&weights.posEmb, &b.posEmb});
    for (size_t l = 0; l < layers; ++l) {
      const LayerWeights& w = weights.layers.at(l);
      LayerPointers& p = layerPointers[l];
      tensors.push_back({&w.ln1Weight, &p.ln1Weight});
      tensors.push_back({&w.ln1Bias, &p.ln1Bias});
      tensors.push_back({&w.convWeight, &p.convWeight});
      tensors.push_back({&w.convBias, &p.convBias});
      tensors.push_back({&w.ln2Weight, &p.ln2Weight});
      tensors.push_back({&w.ln2Bias, &p.ln2Bias});
      tensors.push_back({&w.qkvWeight, &p.qkvWeight});
      tensors.push_back({&w.qkvBias, &p.qkvBias});
      tensors.push_back({&w.projWeight, &p.projWeight});
      tensors.push_back({&w.projBias, &p.projBias});
      tensors.push_back({&w.ln3Weight, &p.ln3Weight});
      tensors.push_back({&w.ln3Bias, &p.ln3Bias});
      tensors.push_back({&w.fc1Weight, &p.fc1Weight});
      tensors.push_back({&w.fc1Bias, &p.fc1Bias});
      tensors.push_back({&w.fc2Weight, &p.fc2Weight});
      tensors.push_back({&w.fc2Bias, &p.fc2Bias});
    }
    tensors.push_back({&weights.lnFWeight, &b.lnFWeight});
    tensors.push_back({&weights.lnFBias, &b.lnFBias});
    size_t total = 0;
    for (const auto& tensor : tensors) {
      total += roundUp(tensor.first->size(), 64);
    }
    b.weightFloats = total;
    b.weights = allocate<float>(total);
    const auto uploadStart = std::chrono::steady_clock::now();
    size_t offset = 0;
    for (const auto& tensor : tensors) {
      if (!tensor.first->empty()) {
        gpu_upload(b.weights + offset, tensor.first->data(), tensor.first->size() * sizeof(float));
      }
      *tensor.second = b.weights + offset;
      offset += roundUp(tensor.first->size(), 64);
    }
    gpu_synchronize();
    weightsUploadMs_ = millisecondsSince(uploadStart);
    b.layers = layerPointers;

    // ---- KV pool and history ----
    b.kvSlotStride = heads * capacity * headDim;
    b.kvLayerStride = totalSlots * b.kvSlotStride;
    const size_t kvFloats = layers * b.kvLayerStride;
    b.keys = allocate<float>(kvFloats);
    b.values = allocate<float>(kvFloats);
    // K and V need no clearing: attention reads only positions below the length of the slot.
    b.historyLayerStride = numHistory * d;
    b.historySlotStride = layers * b.historyLayerStride;
    b.history = allocate<float>(totalSlots * b.historySlotStride);
    gpu_check(cudaMemset(b.history, 0, (totalSlots * b.historySlotStride == 0 ? 1 : totalSlots * b.historySlotStride) *
                                           sizeof(float)),
              "cudaMemset history");

    // ---- workspace ----
    b.rowsCapacity = std::max(options_.maxBatch, options_.maxPrefillTokens);
    const size_t rows = static_cast<size_t>(b.rowsCapacity);
    size_t floats = 0;
    b.stream = allocate<float>(rows * d, &floats);
    b.normed = allocate<float>(rows * d, &floats);
    b.convOut = allocate<float>(rows * d, &floats);
    b.qkv = allocate<float>(rows * 3 * d, &floats);
    b.q = allocate<float>(rows * d, &floats);
    b.attention = allocate<float>(rows * d, &floats);
    b.projected = allocate<float>(rows * d, &floats);
    b.hidden = allocate<float>(rows * 4 * d, &floats);
    b.mlpOut = allocate<float>(rows * d, &floats);
    b.logits = allocate<float>(rows * vocab, &floats);
    if (options_.impl == GpuImpl::Naive) {
      const size_t perRow = heads * capacity;
      b.scoresCapacity = std::max(std::min(rows * perRow, NAIVE_SCORES_BUDGET_FLOATS),
                                  static_cast<size_t>(options_.maxBatch) * perRow);
      b.scores = allocate<float>(b.scoresCapacity, &floats);
    }
    b.params = allocate<int>(3 * rows);
    b.workspaceFloats = floats;

    slotLength_.assign(totalSlots, 0);
    slotBusy_.assign(totalSlots, 0);
    slotBusy_[totalSlots - 1] = 1;  // the engine's own slot is never handed out
    hostParams_.assign(3 * rows, 0);
  } catch (...) {
    buffers_->release();
    cudaGetLastError();  // a failed cudaMalloc leaves its error pending: the next launch check would report it
    delete buffers_;
    buffers_ = nullptr;
    throw;
  }
}

GpuEngine::~GpuEngine() {
  if (buffers_ != nullptr) {
    buffers_->release();
    delete buffers_;
  }
}

// ---- sizes ----

size_t GpuEngine::weightsBytes() const {
  return buffers_->weightFloats * sizeof(float);
}

size_t GpuEngine::kvBytesPerSlot() const {
  return 2 * static_cast<size_t>(config_.numLayers) * buffers_->kvSlotStride * sizeof(float);
}

size_t GpuEngine::kvPoolBytes() const {
  return kvBytesPerSlot() * (static_cast<size_t>(options_.numSlots) + 1);
}

size_t GpuEngine::workspaceBytes() const {
  return buffers_->workspaceFloats * sizeof(float) + 3 * static_cast<size_t>(buffers_->rowsCapacity) * sizeof(int);
}

const float* GpuEngine::deviceLogits() const {
  return buffers_->logits;
}

// ---- slots ----

void GpuEngine::checkSlot(int slot, bool needBusy) const {
  if (slot < 0 || slot >= static_cast<int>(slotLength_.size())) {
    fail("slot " + std::to_string(slot) + " does not exist");
  }
  if (needBusy && !slotBusy_[static_cast<size_t>(slot)]) {
    fail("slot " + std::to_string(slot) + " is not acquired");
  }
}

int GpuEngine::acquireSlot() {
  for (int slot = 0; slot < options_.numSlots; ++slot) {
    if (!slotBusy_[static_cast<size_t>(slot)]) {
      slotBusy_[static_cast<size_t>(slot)] = 1;
      resetSlot(slot);
      return slot;
    }
  }
  throw std::runtime_error("no free KV cache slot (" + std::to_string(options_.numSlots) + " in use)");
}

void GpuEngine::releaseSlot(int slot) {
  if (slot < 0 || slot >= options_.numSlots || !slotBusy_[static_cast<size_t>(slot)]) {
    fail("slot " + std::to_string(slot) + " is not an acquired request slot");
  }
  slotBusy_[static_cast<size_t>(slot)] = 0;
  slotLength_[static_cast<size_t>(slot)] = 0;
}

void GpuEngine::resetSlot(int slot) {
  checkSlot(slot, true);
  slotLength_[static_cast<size_t>(slot)] = 0;
  const size_t stride = buffers_->historySlotStride;
  if (stride > 0) {
    gpu_check(cudaMemset(buffers_->history + static_cast<size_t>(slot) * stride, 0, stride * sizeof(float)),
              "cudaMemset history");
  }
}

void GpuEngine::setSlotLength(int slot, int length) {
  checkSlot(slot, true);
  if (length < 0 || length > options_.capacity) {
    fail("length " + std::to_string(length) + " is outside 0.." + std::to_string(options_.capacity));
  }
  slotLength_[static_cast<size_t>(slot)] = length;
}

int GpuEngine::slotLength(int slot) const {
  checkSlot(slot, false);
  return slotLength_[static_cast<size_t>(slot)];
}

int GpuEngine::freeSlots() const {
  int free = 0;
  for (int slot = 0; slot < options_.numSlots; ++slot) {
    free += slotBusy_[static_cast<size_t>(slot)] ? 0 : 1;
  }
  return free;
}

// ---- the forward pass ----

void GpuEngine::checkTokens(const std::vector<uint16_t>& tokens) const {
  if (tokens.empty()) {
    fail("the token sequence is empty");
  }
  if (tokens.size() > static_cast<size_t>(options_.maxPrefillTokens)) {
    fail("sequence of " + std::to_string(tokens.size()) + " tokens is longer than the maximum of " +
         std::to_string(options_.maxPrefillTokens));
  }
  for (const uint16_t token : tokens) {
    if (token >= config_.vocabSize) {
      fail("token " + std::to_string(token) + " is outside the vocabulary of " + std::to_string(config_.vocabSize));
    }
  }
}

void GpuEngine::runLayers(int rows, const Rows& map) {
  const GpuEngineBuffers& b = *buffers_;
  const GpuImpl impl = options_.impl;
  const int d = config_.dModel;
  const int w = config_.convWidth;
  for (int layer = 0; layer < config_.numLayers; ++layer) {
    const LayerPointers& p = b.layers[static_cast<size_t>(layer)];
    float* history = b.history + static_cast<size_t>(layer) * b.historyLayerStride;  // + slot * historySlotStride

    // Station 1: x = x + conv(LayerNorm1(x)); the history gets the last convWidth - 1 normalized rows.
    gpu_layer_norm(impl, b.stream, p.ln1Weight, p.ln1Bias, b.normed, rows, d, LAYERNORM_EPS);
    if (map.batch) {
      gpu_conv_decode_batch(impl, b.normed, p.convWeight, p.convBias, history, b.historySlotStride, map.slots,
                            b.convOut, b.stream, rows, d, w);
    } else {
      float* slotHistory = history + static_cast<size_t>(map.slot0) * b.historySlotStride;
      gpu_causal_conv1d(impl, b.normed, p.convWeight, p.convBias, slotHistory, b.convOut, b.stream, rows, d, w);
      gpu_conv_history_update(b.normed, slotHistory, rows, d, w);
    }

    // Station 2: x = x + proj(attention(LayerNorm2(x))). K and V of the new tokens go to the cache first.
    gpu_layer_norm(impl, b.stream, p.ln2Weight, p.ln2Bias, b.normed, rows, d, LAYERNORM_EPS);
    gpu_linear(impl, b.normed, p.qkvWeight, p.qkvBias, b.qkv, rows, d, 3 * d);
    float* keys = b.keys + static_cast<size_t>(layer) * b.kvLayerStride;
    float* values = b.values + static_cast<size_t>(layer) * b.kvLayerStride;
    gpu_split_qkv(b.qkv, b.q, keys, values, map.slots, map.positions, map.slot0, map.position0, rows,
                  options_.capacity, config_.numHeads, config_.headDim());
    GpuAttentionArgs attention;
    attention.q = b.q;
    attention.k_cache = keys;
    attention.v_cache = values;
    attention.out = b.attention;
    attention.scores = b.scores;
    attention.scores_capacity = b.scoresCapacity;
    attention.slots = map.slots;
    attention.positions = map.positions;
    attention.slot0 = map.slot0;
    attention.position0 = map.position0;
    attention.rows = rows;
    attention.num_heads = config_.numHeads;
    attention.head_dim = config_.headDim();
    attention.capacity = options_.capacity;
    attention.window = config_.window;
    gpu_attention(impl, attention);
    gpu_linear(impl, b.attention, p.projWeight, p.projBias, b.stream, rows, d, d, GpuEpilogue::AddToOutput, b.projected);

    // Station 3: x = x + fc2(gelu(fc1(LayerNorm3(x)))).
    gpu_layer_norm(impl, b.stream, p.ln3Weight, p.ln3Bias, b.normed, rows, d, LAYERNORM_EPS);
    gpu_linear(impl, b.normed, p.fc1Weight, p.fc1Bias, b.hidden, rows, d, 4 * d, GpuEpilogue::Gelu);
    gpu_linear(impl, b.hidden, p.fc2Weight, p.fc2Bias, b.stream, rows, 4 * d, d, GpuEpilogue::AddToOutput, b.mlpOut);
  }
}

void GpuEngine::finishLogits(int firstRow, int rows) {
  const GpuEngineBuffers& b = *buffers_;
  gpu_layer_norm(options_.impl, b.stream + static_cast<size_t>(firstRow) * config_.dModel, b.lnFWeight, b.lnFBias,
                 b.normed, rows, config_.dModel, LAYERNORM_EPS);
  gpu_unembed(options_.impl, b.normed, b.tokEmb, b.logits, rows, config_.vocabSize, config_.dModel);
}

namespace {

// Times a stretch of launches: CUDA events on a GPU, the wall clock in the emulation.
class StepClock {
 public:
  explicit StepClock(GpuEngineBuffers& buffers) : buffers_(buffers) {
#ifdef __CUDACC__
    gpu_check(cudaEventRecord(buffers_.start), "cudaEventRecord");
#else
    begin_ = std::chrono::steady_clock::now();
#endif
  }
  // Records the end and waits for it; returns the milliseconds since construction.
  double stop() {
#ifdef __CUDACC__
    gpu_check(cudaEventRecord(buffers_.stop), "cudaEventRecord");
    gpu_check(cudaEventSynchronize(buffers_.stop), "cudaEventSynchronize");
    float milliseconds = 0.0f;
    gpu_check(cudaEventElapsedTime(&milliseconds, buffers_.start, buffers_.stop), "cudaEventElapsedTime");
    return milliseconds;
#else
    gpu_synchronize();
    return millisecondsSince(begin_);
#endif
  }

 private:
  GpuEngineBuffers& buffers_;
#ifndef __CUDACC__
  std::chrono::steady_clock::time_point begin_;
#endif
};

}  // namespace

std::vector<float> GpuEngine::prefillInternal(const std::vector<uint16_t>& prompt, int slot, bool allLogits) {
  NvtxRange range(nvtx_range::PREFILL);
  checkTokens(prompt);
  checkSlot(slot, true);
  if (slotLength_[static_cast<size_t>(slot)] != 0) {
    fail("prefill needs an empty slot (it already holds " + std::to_string(slotLength_[static_cast<size_t>(slot)]) +
         " positions)");
  }
  GpuEngineBuffers& b = *buffers_;
  const int n = static_cast<int>(prompt.size());
  resetSlot(slot);  // a new sequence has no convolution history

  const auto uploadStart = std::chrono::steady_clock::now();
  for (int i = 0; i < n; ++i) {
    hostParams_[static_cast<size_t>(i)] = prompt[static_cast<size_t>(i)];
  }
  gpu_upload(b.params, hostParams_.data(), static_cast<size_t>(n) * sizeof(int));
  lastTimes_.uploadMs = millisecondsSince(uploadStart);

  StepClock clock(b);
  gpu_embedding_lookup(options_.impl, b.tokEmb, b.posEmb, b.params, nullptr, 0, n, config_.dModel, b.stream);
  Rows map;
  map.slot0 = slot;
  map.position0 = 0;
  runLayers(n, map);
  const int firstRow = allLogits ? 0 : n - 1;
  const int outRows = allLogits ? n : 1;
  finishLogits(firstRow, outRows);
  lastTimes_.gpuMs = clock.stop();

  const auto downloadStart = std::chrono::steady_clock::now();
  std::vector<float> logits(static_cast<size_t>(outRows) * config_.vocabSize);
  gpu_download(logits.data(), b.logits, logits.size() * sizeof(float));
  lastTimes_.downloadMs = millisecondsSince(downloadStart);
  slotLength_[static_cast<size_t>(slot)] = n;
  return logits;
}

std::vector<float> GpuEngine::prefill(const std::vector<uint16_t>& prompt, int slot) {
  return prefillInternal(prompt, slot, false);
}

void GpuEngine::decodeBatchDevice(const int* slots, const uint16_t* tokens, int count) {
  NvtxRange range(nvtx_range::DECODE);
  if (count < 1 || count > options_.maxBatch) {
    fail("a decode batch has 1.." + std::to_string(options_.maxBatch) + " requests, not " + std::to_string(count));
  }
  if (slots == nullptr || tokens == nullptr) {
    fail("slots and tokens must not be null");
  }
  for (int i = 0; i < count; ++i) {
    checkSlot(slots[i], true);
    if (tokens[i] >= config_.vocabSize) {
      fail("token " + std::to_string(tokens[i]) + " is outside the vocabulary of " + std::to_string(config_.vocabSize));
    }
    for (int j = 0; j < i; ++j) {
      if (slots[j] == slots[i]) {
        fail("slot " + std::to_string(slots[i]) + " appears twice in the batch");
      }
    }
    if (slotLength_[static_cast<size_t>(slots[i])] >= options_.capacity) {
      throw std::runtime_error("the KV cache of slot " + std::to_string(slots[i]) + " is full (" +
                               std::to_string(options_.capacity) + " positions)");
    }
  }
  GpuEngineBuffers& b = *buffers_;
  // tokens | slots | positions in one array, one copy; no allocation.
  const auto uploadStart = std::chrono::steady_clock::now();
  for (int i = 0; i < count; ++i) {
    hostParams_[static_cast<size_t>(i)] = tokens[i];
    hostParams_[static_cast<size_t>(count + i)] = slots[i];
    hostParams_[static_cast<size_t>(2 * count + i)] = slotLength_[static_cast<size_t>(slots[i])];
  }
  gpu_upload(b.params, hostParams_.data(), static_cast<size_t>(3 * count) * sizeof(int));
  lastTimes_.uploadMs = millisecondsSince(uploadStart);

  StepClock clock(b);
  gpu_embedding_lookup(options_.impl, b.tokEmb, b.posEmb, b.params, b.params + 2 * count, 0, count, config_.dModel,
                       b.stream);
  Rows map;
  map.batch = true;
  map.slots = b.params + count;
  map.positions = b.params + 2 * count;
  runLayers(count, map);
  finishLogits(0, count);
  lastTimes_.gpuMs = clock.stop();  // also waits: the logits are complete when this returns
  lastTimes_.downloadMs = 0.0;
  for (int i = 0; i < count; ++i) {
    ++slotLength_[static_cast<size_t>(slots[i])];
  }
}

void GpuEngine::decodeBatch(const int* slots, const uint16_t* tokens, int count, float* logits) {
  if (logits == nullptr) {
    fail("slots, tokens and logits must not be null");
  }
  decodeBatchDevice(slots, tokens, count);
  const auto downloadStart = std::chrono::steady_clock::now();
  gpu_download(logits, buffers_->logits, static_cast<size_t>(count) * config_.vocabSize * sizeof(float));
  lastTimes_.downloadMs = millisecondsSince(downloadStart);
}

std::vector<float> GpuEngine::decodeStep(uint16_t token, int slot) {
  std::vector<float> logits(static_cast<size_t>(config_.vocabSize));
  decodeBatch(&slot, &token, 1, logits.data());
  return logits;
}

std::vector<float> GpuEngine::forward(const std::vector<uint16_t>& tokens) {
  const int own = static_cast<int>(slotLength_.size()) - 1;
  resetSlot(own);
  return prefillInternal(tokens, own, true);
}

std::vector<float> GpuEngine::forwardLastLogits(const std::vector<uint16_t>& tokens) {
  const int own = static_cast<int>(slotLength_.size()) - 1;
  resetSlot(own);
  return prefillInternal(tokens, own, false);
}

std::vector<uint16_t> GpuEngine::generateGreedy(const std::vector<uint16_t>& prompt, int numNewTokens) {
  std::vector<uint16_t> generated;
  if (numNewTokens <= 0) {
    return generated;
  }
  const int own = static_cast<int>(slotLength_.size()) - 1;
  resetSlot(own);
  std::vector<float> logits = prefill(prompt, own);
  for (int i = 0; i < numNewTokens; ++i) {
    uint16_t token = 0;
    {
      NvtxRange range(nvtx_range::SAMPLE);
      token = static_cast<uint16_t>(argmax_sequential(logits.data(), config_.vocabSize));
    }
    generated.push_back(token);
    if (i + 1 == numNewTokens || slotLength_[static_cast<size_t>(own)] >= options_.capacity) {
      break;
    }
    logits = decodeStep(token, own);
  }
  return generated;
}

}  // namespace tinyllm
