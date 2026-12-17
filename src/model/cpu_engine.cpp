#include "model/cpu_engine.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "model/cpu_ops.h"
#include "model/cpu_ops_mt.h"

namespace tinyllm {

namespace {

// Same epsilon as LAYERNORM_EPS in reference/model.py.
constexpr float LAYERNORM_EPS = 1e-5f;

}  // namespace

// Prefill (several rows) is a matrix times a matrix; decode (one row) is a matrix times a vector.
// With a pool, the same products split by outputs (cpu_ops_mt.h): bit-identical results.
void CpuEngine::applyLinear(const float* x, const std::vector<float>& weight, const std::vector<float>& bias,
                            float* y, int rows, int in_features, int out_features) const {
  if (pool_ == nullptr) {
    if (rows == 1) {
      linear_vector_sequential(x, weight.data(), bias.data(), y, in_features, out_features);
    } else {
      linear_sequential(x, weight.data(), bias.data(), y, rows, in_features, out_features);
    }
  } else {
    if (rows == 1) {
      linear_vector_parallel(*pool_, x, weight.data(), bias.data(), y, in_features, out_features, minStripWork_);
    } else {
      linear_parallel(*pool_, x, weight.data(), bias.data(), y, rows, in_features, out_features, minStripWork_);
    }
  }
}

// logits [vocabSize] of one normalized row x [dModel].
void CpuEngine::applyUnembed(const float* x, float* logits) const {
  const ModelConfig& config = weights_.config;
  if (pool_ == nullptr) {
    unembed_sequential(x, weights_.tokEmb.data(), logits, config.vocabSize, config.dModel);
  } else {
    unembed_parallel(*pool_, x, weights_.tokEmb.data(), logits, config.vocabSize, config.dModel, minStripWork_);
  }
}

size_t kvCacheBytes(const ModelConfig& config, int capacity) {
  return 2 * static_cast<size_t>(config.numLayers) * static_cast<size_t>(config.numHeads) *
         static_cast<size_t>(capacity) * static_cast<size_t>(config.headDim()) * sizeof(float);
}

void KvCache::reset() {
  length = 0;
  for (std::vector<float>& history : convHistory) {
    std::fill(history.begin(), history.end(), 0.0f);
  }
}

size_t KvCache::sizeInBytes() const {
  size_t floats = 0;
  for (const std::vector<float>& layer : keys) {
    floats += layer.size();
  }
  for (const std::vector<float>& layer : values) {
    floats += layer.size();
  }
  for (const std::vector<float>& layer : convHistory) {
    floats += layer.size();
  }
  return floats * sizeof(float);
}

CpuEngine::CpuEngine(const ModelWeights& weights, ThreadPool* pool) : weights_(weights), pool_(pool) {
  validateConfig(weights.config);
}

KvCache CpuEngine::newCache(int capacity) const {
  const ModelConfig& config = weights_.config;
  if (capacity == 0) {
    capacity = config.context;
  }
  if (capacity < 1 || capacity > config.context) {
    throw std::invalid_argument("cache capacity " + std::to_string(capacity) + " is outside 1.." +
                                std::to_string(config.context));
  }
  KvCache cache;
  cache.capacity = capacity;
  cache.length = 0;
  const size_t perLayer = static_cast<size_t>(config.numHeads) * static_cast<size_t>(capacity) *
                          static_cast<size_t>(config.headDim());
  cache.keys.assign(static_cast<size_t>(config.numLayers), std::vector<float>(perLayer, 0.0f));
  cache.values.assign(static_cast<size_t>(config.numLayers), std::vector<float>(perLayer, 0.0f));
  cache.convHistory.assign(static_cast<size_t>(config.numLayers),
                           std::vector<float>(static_cast<size_t>(config.convWidth - 1) * static_cast<size_t>(config.dModel), 0.0f));
  return cache;
}

void CpuEngine::checkTokens(const std::vector<uint16_t>& tokens) const {
  const ModelConfig& config = weights_.config;
  if (tokens.empty()) {
    throw std::invalid_argument("the token sequence is empty");
  }
  if (tokens.size() > static_cast<size_t>(config.context)) {
    throw std::invalid_argument("sequence of " + std::to_string(tokens.size()) + " tokens is longer than the context " +
                                std::to_string(config.context));
  }
  for (const uint16_t token : tokens) {
    if (token >= config.vocabSize) {
      throw std::invalid_argument("token " + std::to_string(token) + " is outside the vocabulary of " +
                                  std::to_string(config.vocabSize));
    }
  }
}

void CpuEngine::runLayers(std::vector<float>& x, int numTokens, KvCache& cache) const {
  const ModelConfig& config = weights_.config;
  const int d_model = config.dModel;
  const int head_dim = config.headDim();
  if (cache.length + numTokens > cache.capacity) {
    throw std::runtime_error("the KV cache of " + std::to_string(cache.capacity) + " positions cannot take " +
                             std::to_string(numTokens) + " more tokens after " + std::to_string(cache.length));
  }
  const int first_position = cache.length;
  const size_t rowsOfModel = static_cast<size_t>(numTokens) * static_cast<size_t>(d_model);

  std::vector<float> normed(rowsOfModel);
  std::vector<float> conv_out(rowsOfModel);
  std::vector<float> qkv(3 * rowsOfModel);
  std::vector<float> q(rowsOfModel);
  std::vector<float> attention_out(rowsOfModel);
  std::vector<float> projected(rowsOfModel);
  std::vector<float> hidden(4 * rowsOfModel);
  std::vector<float> mlp_out(rowsOfModel);
  // Scratch of attention: one row for the sequential function, one row per worker for the parallel one.
  const size_t scoresPerRow = static_cast<size_t>(first_position + numTokens);
  std::vector<float> scores(scoresPerRow * (pool_ != nullptr ? pool_->size() : 1));

  for (int layer = 0; layer < config.numLayers; ++layer) {
    const LayerWeights& w = weights_.layers[static_cast<size_t>(layer)];
    std::vector<float>& conv_history = cache.convHistory[static_cast<size_t>(layer)];

    // Station 1: x = x + conv(LayerNorm1(x)). The convolution reads the old history, then the
    // history is replaced by the last convWidth - 1 normalized rows.
    layer_norm_sequential(x.data(), w.ln1Weight.data(), w.ln1Bias.data(), normed.data(), numTokens, d_model,
                          LAYERNORM_EPS);
    causal_conv1d_sequential(normed.data(), w.convWeight.data(), w.convBias.data(), conv_history.data(),
                             conv_out.data(), numTokens, d_model, config.convWidth);
    conv_history_update_sequential(normed.data(), conv_history.data(), numTokens, d_model, config.convWidth);
    residual_add_sequential(x.data(), conv_out.data(), numTokens * d_model);

    // Station 2: x = x + proj(attention(LayerNorm2(x))). K and V of the new tokens go to the cache first,
    // so attention reads the old and the new positions from the same place.
    layer_norm_sequential(x.data(), w.ln2Weight.data(), w.ln2Bias.data(), normed.data(), numTokens, d_model,
                          LAYERNORM_EPS);
    applyLinear(normed.data(), w.qkvWeight, w.qkvBias, qkv.data(), numTokens, d_model, 3 * d_model);
    split_qkv_sequential(qkv.data(), q.data(), cache.keys[static_cast<size_t>(layer)].data(),
                         cache.values[static_cast<size_t>(layer)].data(), numTokens, first_position, cache.capacity,
                         config.numHeads, head_dim);
    // Work of the layer: every query row against every position of the cache seen so far, both products
    // (q . k and p . v), counted without the causal half or the window: a rough size, not an exact count.
    const double attentionWork = 2.0 * numTokens * config.numHeads * static_cast<double>(first_position + numTokens) *
                                 head_dim;
    if (pool_ == nullptr || attentionWork < parallelAttentionMinWork_) {
      attention_sequential(q.data(), cache.keys[static_cast<size_t>(layer)].data(),
                           cache.values[static_cast<size_t>(layer)].data(), attention_out.data(), scores.data(),
                           numTokens, first_position, cache.capacity, config.numHeads, head_dim, config.window);
    } else {
      attention_parallel(*pool_, q.data(), cache.keys[static_cast<size_t>(layer)].data(),
                         cache.values[static_cast<size_t>(layer)].data(), attention_out.data(), scores.data(),
                         numTokens, first_position, cache.capacity, config.numHeads, head_dim, config.window);
    }
    applyLinear(attention_out.data(), w.projWeight, w.projBias, projected.data(), numTokens, d_model, d_model);
    residual_add_sequential(x.data(), projected.data(), numTokens * d_model);

    // Station 3: x = x + fc2(gelu(fc1(LayerNorm3(x)))).
    layer_norm_sequential(x.data(), w.ln3Weight.data(), w.ln3Bias.data(), normed.data(), numTokens, d_model,
                          LAYERNORM_EPS);
    applyLinear(normed.data(), w.fc1Weight, w.fc1Bias, hidden.data(), numTokens, d_model, 4 * d_model);
    gelu_sequential(hidden.data(), hidden.data(), numTokens * 4 * d_model);
    applyLinear(hidden.data(), w.fc2Weight, w.fc2Bias, mlp_out.data(), numTokens, 4 * d_model, d_model);
    residual_add_sequential(x.data(), mlp_out.data(), numTokens * d_model);
  }
  cache.length += numTokens;
}

std::vector<float> CpuEngine::lastLogits(const std::vector<float>& x, int numTokens) const {
  const ModelConfig& config = weights_.config;
  std::vector<float> normed(static_cast<size_t>(config.dModel));
  layer_norm_sequential(&x[static_cast<size_t>(numTokens - 1) * static_cast<size_t>(config.dModel)],
                        weights_.lnFWeight.data(), weights_.lnFBias.data(), normed.data(), 1, config.dModel,
                        LAYERNORM_EPS);
  std::vector<float> logits(static_cast<size_t>(config.vocabSize));
  applyUnembed(normed.data(), logits.data());
  return logits;
}

std::vector<float> CpuEngine::forward(const std::vector<uint16_t>& tokens) const {
  checkTokens(tokens);
  const ModelConfig& config = weights_.config;
  const int numTokens = static_cast<int>(tokens.size());
  // A temporary cache sized for this sequence: the layers write K and V there and read them back,
  // exactly the work a forward pass without a persistent cache does.
  KvCache scratch = newCache(numTokens);
  std::vector<float> x(static_cast<size_t>(numTokens) * static_cast<size_t>(config.dModel));
  embedding_lookup_sequential(weights_.tokEmb.data(), weights_.posEmb.data(), tokens.data(), numTokens, 0,
                              config.dModel, x.data());
  runLayers(x, numTokens, scratch);

  std::vector<float> normed(x.size());
  layer_norm_sequential(x.data(), weights_.lnFWeight.data(), weights_.lnFBias.data(), normed.data(), numTokens,
                        config.dModel, LAYERNORM_EPS);
  std::vector<float> logits(static_cast<size_t>(numTokens) * static_cast<size_t>(config.vocabSize));
  for (int t = 0; t < numTokens; ++t) {
    applyUnembed(&normed[static_cast<size_t>(t) * static_cast<size_t>(config.dModel)],
                 &logits[static_cast<size_t>(t) * static_cast<size_t>(config.vocabSize)]);
  }
  return logits;
}

std::vector<float> CpuEngine::forwardLastLogits(const std::vector<uint16_t>& tokens) const {
  checkTokens(tokens);
  const ModelConfig& config = weights_.config;
  const int numTokens = static_cast<int>(tokens.size());
  KvCache scratch = newCache(numTokens);
  std::vector<float> x(static_cast<size_t>(numTokens) * static_cast<size_t>(config.dModel));
  embedding_lookup_sequential(weights_.tokEmb.data(), weights_.posEmb.data(), tokens.data(), numTokens, 0,
                              config.dModel, x.data());
  runLayers(x, numTokens, scratch);
  return lastLogits(x, numTokens);
}

std::vector<float> CpuEngine::prefill(const std::vector<uint16_t>& prompt, KvCache& cache) const {
  checkTokens(prompt);
  const ModelConfig& config = weights_.config;
  const int numTokens = static_cast<int>(prompt.size());
  if (cache.length != 0) {
    throw std::invalid_argument("prefill needs an empty cache (it already holds " + std::to_string(cache.length) +
                                " positions)");
  }
  if (numTokens > cache.capacity) {
    throw std::invalid_argument("the prompt of " + std::to_string(numTokens) + " tokens does not fit in a cache of " +
                                std::to_string(cache.capacity) + " positions");
  }
  // A new sequence starts here, so the convolution has no history. A cache reused after setting
  // length = 0 by hand would otherwise carry the previous request into this one.
  for (std::vector<float>& history : cache.convHistory) {
    std::fill(history.begin(), history.end(), 0.0f);
  }
  std::vector<float> x(static_cast<size_t>(numTokens) * static_cast<size_t>(config.dModel));
  embedding_lookup_sequential(weights_.tokEmb.data(), weights_.posEmb.data(), prompt.data(), numTokens, 0,
                              config.dModel, x.data());
  runLayers(x, numTokens, cache);
  return lastLogits(x, numTokens);
}

std::vector<float> CpuEngine::decodeStep(uint16_t token, KvCache& cache) const {
  const ModelConfig& config = weights_.config;
  if (token >= config.vocabSize) {
    throw std::invalid_argument("token " + std::to_string(token) + " is outside the vocabulary of " +
                                std::to_string(config.vocabSize));
  }
  if (cache.length >= cache.capacity) {
    throw std::runtime_error("the KV cache is full (" + std::to_string(cache.capacity) + " positions)");
  }
  std::vector<float> x(static_cast<size_t>(config.dModel));
  embedding_lookup_sequential(weights_.tokEmb.data(), weights_.posEmb.data(), &token, 1, cache.length, config.dModel,
                              x.data());
  runLayers(x, 1, cache);
  return lastLogits(x, 1);
}

std::vector<uint16_t> CpuEngine::generateGreedy(const std::vector<uint16_t>& prompt, int numNewTokens) const {
  std::vector<uint16_t> generated;
  if (numNewTokens <= 0) {
    return generated;
  }
  KvCache cache = newCache();
  std::vector<float> logits = prefill(prompt, cache);
  for (int i = 0; i < numNewTokens; ++i) {
    const uint16_t token = static_cast<uint16_t>(argmax_sequential(logits.data(), weights_.config.vocabSize));
    generated.push_back(token);
    if (i + 1 == numNewTokens || cache.length >= cache.capacity) {
      break;
    }
    logits = decodeStep(token, cache);
  }
  return generated;
}

}  // namespace tinyllm
