#include "model/weights.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace tinyllm {

namespace {

constexpr uint32_t WEIGHTS_VERSION = 1;

// Upper bound for every dimension: keeps the parameter count of countParameters far below 2^64,
// so the file size check cannot overflow on a corrupt header.
constexpr int MAX_DIMENSION = 100000;

// Token ids are uint16_t, so a vocabulary has at most 65536 tokens (ids 0 ... 65535).
constexpr int MAX_TOKEN_ID_COUNT = 65536;

void readExactly(std::FILE* file, void* destination, size_t bytes, const std::string& path, const char* what) {
  if (std::fread(destination, 1, bytes, file) != bytes) {
    throw std::runtime_error("weights file " + path + ": cannot read " + what);
  }
}

void readTensor(std::FILE* file, std::vector<float>& tensor, size_t count, const std::string& path) {
  tensor.resize(count);
  readExactly(file, tensor.data(), count * sizeof(float), path, "a tensor");
}

}  // namespace

size_t countParameters(const ModelConfig& config) {
  const size_t d = static_cast<size_t>(config.dModel);
  const size_t perLayer = 2 * d                                  // ln1
                          + d * config.convWidth + d             // conv
                          + 2 * d                                // ln2
                          + 3 * d * d + 3 * d                    // qkv
                          + d * d + d                            // proj
                          + 2 * d                                // ln3
                          + 4 * d * d + 4 * d                    // fc1
                          + 4 * d * d + d;                       // fc2
  return static_cast<size_t>(config.vocabSize) * d + static_cast<size_t>(config.context) * d +
         perLayer * static_cast<size_t>(config.numLayers) + 2 * d;  // ln_f
}

void validateConfig(const ModelConfig& config) {
  const struct {
    const char* name;
    int value;
  } dimensions[] = {{"vocab_size", config.vocabSize}, {"d_model", config.dModel},
                    {"n_layers", config.numLayers},   {"n_heads", config.numHeads},
                    {"context", config.context},      {"conv_width", config.convWidth}};
  for (const auto& dimension : dimensions) {
    if (dimension.value < 1 || dimension.value > MAX_DIMENSION) {
      throw std::runtime_error(std::string("invalid config: ") + dimension.name + " = " +
                               std::to_string(dimension.value) + " (must be between 1 and " +
                               std::to_string(MAX_DIMENSION) + ")");
    }
  }
  if (config.window < 0 || config.window > MAX_DIMENSION) {
    throw std::runtime_error("invalid config: window = " + std::to_string(config.window) +
                             " (0 means no window)");
  }
  if (config.dModel % config.numHeads != 0) {
    throw std::runtime_error("invalid config: d_model = " + std::to_string(config.dModel) +
                             " is not divisible by n_heads = " + std::to_string(config.numHeads));
  }
  // Token ids are stored as uint16_t (embedding table, token files, sampler output).
  if (config.vocabSize > MAX_TOKEN_ID_COUNT) {
    throw std::runtime_error("invalid config: vocab_size = " + std::to_string(config.vocabSize) +
                             " does not fit in 16-bit token ids (maximum " + std::to_string(MAX_TOKEN_ID_COUNT) + ")");
  }
  // cpu_ops.cpp indexes its arrays with int. These are the largest offsets it computes: the fc1/fc2
  // weights (4 * d_model^2), the embedding table (vocab * d_model), and the activations of the hidden
  // layer for a whole context (context * 4 * d_model; it contains n_heads * context * head_dim of the KV cache).
  const long long d = config.dModel;
  const struct {
    const char* name;
    long long value;
  } products[] = {{"4 * d_model * d_model", 4 * d * d},
                  {"vocab_size * d_model", static_cast<long long>(config.vocabSize) * d},
                  {"4 * context * d_model", 4LL * config.context * d}};
  for (const auto& product : products) {
    if (product.value > INT_MAX) {
      throw std::runtime_error(std::string("invalid config: ") + product.name + " = " + std::to_string(product.value) +
                               " is too large (the operations index with int, maximum " + std::to_string(INT_MAX) + ")");
    }
  }
}

ModelWeights loadWeights(const std::string& path) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    throw std::runtime_error("cannot open weights file: " + path);
  }
  struct FileCloser {
    std::FILE* file;
    ~FileCloser() { std::fclose(file); }
  } closer{file};

  // The format is little-endian; the supported machines (x86-64) are too, so the bytes are read as they are.
  char magic[4];
  uint32_t version = 0;
  int32_t numbers[7];
  if (std::fread(magic, 1, 4, file) != 4 || std::fread(&version, 4, 1, file) != 1 ||
      std::fread(numbers, 4, 7, file) != 7) {
    throw std::runtime_error("weights file " + path + ": shorter than the " +
                             std::to_string(WEIGHTS_HEADER_BYTES) + "-byte header");
  }
  if (std::memcmp(magic, "TLLM", 4) != 0) {
    throw std::runtime_error("weights file " + path + ": wrong magic (expected TLLM)");
  }
  if (version != WEIGHTS_VERSION) {
    throw std::runtime_error("weights file " + path + ": unsupported version " + std::to_string(version) +
                             " (expected " + std::to_string(WEIGHTS_VERSION) + ")");
  }

  ModelWeights weights;
  ModelConfig& config = weights.config;
  config.vocabSize = numbers[0];
  config.dModel = numbers[1];
  config.numLayers = numbers[2];
  config.numHeads = numbers[3];
  config.context = numbers[4];
  config.convWidth = numbers[5];
  config.window = numbers[6];
  validateConfig(config);

  const uintmax_t expectedBytes = WEIGHTS_HEADER_BYTES + static_cast<uintmax_t>(countParameters(config)) * sizeof(float);
  const uintmax_t actualBytes = std::filesystem::file_size(path);
  if (actualBytes != expectedBytes) {
    throw std::runtime_error("weights file " + path + ": size is " + std::to_string(actualBytes) +
                             " bytes but its header implies " + std::to_string(expectedBytes));
  }

  const size_t d = static_cast<size_t>(config.dModel);
  const size_t convWidth = static_cast<size_t>(config.convWidth);
  readTensor(file, weights.tokEmb, static_cast<size_t>(config.vocabSize) * d, path);
  readTensor(file, weights.posEmb, static_cast<size_t>(config.context) * d, path);
  weights.layers.resize(static_cast<size_t>(config.numLayers));
  for (LayerWeights& layer : weights.layers) {
    readTensor(file, layer.ln1Weight, d, path);
    readTensor(file, layer.ln1Bias, d, path);
    readTensor(file, layer.convWeight, d * convWidth, path);
    readTensor(file, layer.convBias, d, path);
    readTensor(file, layer.ln2Weight, d, path);
    readTensor(file, layer.ln2Bias, d, path);
    readTensor(file, layer.qkvWeight, 3 * d * d, path);
    readTensor(file, layer.qkvBias, 3 * d, path);
    readTensor(file, layer.projWeight, d * d, path);
    readTensor(file, layer.projBias, d, path);
    readTensor(file, layer.ln3Weight, d, path);
    readTensor(file, layer.ln3Bias, d, path);
    readTensor(file, layer.fc1Weight, 4 * d * d, path);
    readTensor(file, layer.fc1Bias, 4 * d, path);
    readTensor(file, layer.fc2Weight, 4 * d * d, path);
    readTensor(file, layer.fc2Bias, d, path);
  }
  readTensor(file, weights.lnFWeight, d, path);
  readTensor(file, weights.lnFBias, d, path);
  return weights;
}

}  // namespace tinyllm
