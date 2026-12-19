#pragma once

// CPU inference engine. Without a thread pool it is the sequential baseline ("CPU-seq") every other
// version is compared with; with a pool it is the multithreaded engine ("CPU-mt"), which runs the
// linears, the attention and the unembed through cpu_ops_mt.h and gives bit-identical logits. It follows
// reference/model.py (forward, prefill, decode_step) and only calls the functions of cpu_ops.h and
// cpu_ops_mt.h, so each CUDA kernel can replace one call and be checked against it.
//
// Layout of the KV cache (one entry per layer):
//   keys[layer]   = [numHeads][capacity][headDim]   (floats, row-major)
//   values[layer] = same shape
// For one head, the keys of consecutive positions are consecutive in memory, so a decode step
// reads every K (and then every V) of a head as one sequential block. The element of head h,
// position p, component i is at index (h * capacity + p) * headDim + i.
// Memory: 2 (K and V) * numLayers * numHeads * capacity * headDim * 4 bytes
//       = 2 * numLayers * capacity * dModel * 4 bytes   (3 MiB for the initial model),
// plus the convolution history: numLayers * (convWidth - 1) * dModel * 4 bytes (18 KiB).

#include <cstddef>
#include <cstdint>
#include <vector>

#include "model/model_config.h"
#include "model/weights.h"
#include "model/cpu_ops_mt.h"
#include "parallel/thread_pool.h"

namespace tinyllm {

struct KvCache {
  int capacity = 0;  // positions each head has room for
  int length = 0;    // positions filled so far (the next token goes to this position)
  std::vector<std::vector<float>> keys;         // per layer: [numHeads][capacity][headDim]
  std::vector<std::vector<float>> values;       // per layer: [numHeads][capacity][headDim]
  std::vector<std::vector<float>> convHistory;  // per layer: [convWidth - 1][dModel], oldest first

  // Forgets the sequence so the cache can serve another request: length = 0 and the convolution
  // history filled with zeros. K and V need no clearing: attention reads only positions below length.
  void reset();

  // Bytes used by this cache (keys, values and convolution history).
  size_t sizeInBytes() const;
};

// Bytes of the K and V arrays for a given capacity: 2 * layers * heads * capacity * headDim * 4.
size_t kvCacheBytes(const ModelConfig& config, int capacity);

class CpuEngine {
 public:
  // The weights must outlive the engine (hence the deleted rvalue overload below).
  // pool == nullptr: sequential (CPU-seq). Otherwise the pool must outlive the engine too, and the
  // engine must not be called from inside a job of that same pool (parallelFor would wait on itself).
  explicit CpuEngine(const ModelWeights& weights, ThreadPool* pool = nullptr);
  // The engine keeps a reference: a temporary would be destroyed before the first call.
  explicit CpuEngine(ModelWeights&&, ThreadPool* = nullptr) = delete;
  explicit CpuEngine(const ModelWeights&&, ThreadPool* = nullptr) = delete;

  const ModelConfig& config() const { return weights_.config; }

  // Attention goes through the pool only when one layer has at least this many multiply-adds (about 0.1 ms of
  // sequential work). Waking the workers and waiting for them costs about 30 us per call, so a decode step of
  // the initial model at a short context (0.02 ms of attention per layer) got slower in parallel (measured:
  // 0.127 ms sequential against 0.26 ms with 8 threads for the 6 layers), while one layer of the 1024x12
  // model at context 2048 (0.86 ms) or a prefill of 128 tokens or more is several times faster (docs D30).
  static constexpr double DEFAULT_PARALLEL_ATTENTION_MIN_WORK = 1048576.0;

  // Changes that limit (0 = attention always through the pool). For the tests, which must exercise the
  // parallel path on tiny models, and for experiments; has no effect without a pool.
  void setParallelAttentionMinWork(double multiplyAdds) { parallelAttentionMinWork_ = multiplyAdds; }

  // Work per strip of the linears and the unembed (MIN_MULTIPLY_ADDS_PER_STRIP of cpu_ops_mt.h by default):
  // smaller products use fewer strips. The tests set 1 to make the finest split on the tiny models.
  void setMinStripWork(long multiplyAdds) { minStripWork_ = multiplyAdds; }

  // Workers of the pool, or 1 for the sequential engine.
  size_t threads() const { return pool_ != nullptr ? pool_->size() : 1; }

  // An empty cache with room for `capacity` positions (default: the whole context).
  KvCache newCache(int capacity = 0) const;

  // Whole sequence at once, no cache (model.py TinyLLM.forward): logits of every position,
  // [tokens.size(), vocabSize]. Throws std::invalid_argument if tokens is empty, longer than
  // the context, or holds a token >= vocabSize.
  std::vector<float> forward(const std::vector<uint16_t>& tokens) const;

  // Same computation, but only the logits of the last position [vocabSize]: this is what generating
  // without a KV cache needs (it runs the whole sequence again for every new token).
  std::vector<float> forwardLastLogits(const std::vector<uint16_t>& tokens) const;

  // model.py prefill: runs the prompt, fills the cache from position 0 and returns the logits of
  // the last prompt token. The cache must be empty. Same exceptions as forward.
  std::vector<float> prefill(const std::vector<uint16_t>& prompt, KvCache& cache) const;

  // model.py decode_step: appends one token at position cache.length and returns its logits.
  // Throws std::invalid_argument for a token >= vocabSize and std::runtime_error if the cache is full.
  std::vector<float> decodeStep(uint16_t token, KvCache& cache) const;

  // Greedy generation (model.py generate_greedy): prefill, then argmax and decode_step in a loop.
  // Returns up to numNewTokens tokens (fewer if the context fills up first).
  std::vector<uint16_t> generateGreedy(const std::vector<uint16_t>& prompt, int numNewTokens) const;

 private:
  // The layers for numTokens tokens placed at positions cache.length ... : used by prefill
  // (numTokens = prompt length) and by decodeStep (numTokens = 1). x is [numTokens, dModel],
  // updated in place; cache.length grows by numTokens.
  // The work buffers are not allocated here: they belong to the calling thread and are reused (D111).
  void runLayers(float* x, int numTokens, KvCache& cache) const;
  void checkTokens(const std::vector<uint16_t>& tokens) const;
  // Final LayerNorm and un-embedding of the last row of x [numTokens, dModel].
  std::vector<float> lastLogits(const float* x, int numTokens) const;

  // Matrix products: sequential, or split by outputs when there is a pool.
  void applyLinear(const float* x, const std::vector<float>& weight, const std::vector<float>& bias, float* y,
                   int rows, int in_features, int out_features) const;
  void applyUnembed(const float* x, float* logits) const;

  const ModelWeights& weights_;
  ThreadPool* pool_;  // not owned; nullptr = sequential
  double parallelAttentionMinWork_ = DEFAULT_PARALLEL_ATTENTION_MIN_WORK;
  long minStripWork_ = MIN_MULTIPLY_ADDS_PER_STRIP;
};

}  // namespace tinyllm
