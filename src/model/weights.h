#pragma once

// Weights of the model, read from the file written by reference/export.py (weights.bin):
//   magic "TLLM", uint32 version (1), seven int32 (vocab_size, d_model, n_layers, n_heads, context,
//   conv_width, window), then FP32 tensors, little-endian, row-major, in this order:
//   tok_emb, pos_emb, and for each layer ln1, conv, ln2, qkv, proj, ln3, fc1, fc2, then ln_f.
// `python reference/export.py --format` prints the full list. Every tensor is a flat std::vector
// that a CUDA version copies to the GPU as is.

#include <cstddef>
#include <string>
#include <vector>

#include "model/model_config.h"

namespace tinyllm {

struct LayerWeights {
  std::vector<float> ln1Weight, ln1Bias;    // [dModel]
  std::vector<float> convWeight, convBias;  // [dModel, convWidth], [dModel]
  std::vector<float> ln2Weight, ln2Bias;    // [dModel]
  std::vector<float> qkvWeight, qkvBias;    // [3 dModel, dModel], [3 dModel]
  std::vector<float> projWeight, projBias;  // [dModel, dModel], [dModel]
  std::vector<float> ln3Weight, ln3Bias;    // [dModel]
  std::vector<float> fc1Weight, fc1Bias;    // [4 dModel, dModel], [4 dModel]
  std::vector<float> fc2Weight, fc2Bias;    // [dModel, 4 dModel], [dModel]
};

struct ModelWeights {
  ModelConfig config;
  std::vector<float> tokEmb;  // [vocabSize, dModel], also the un-embedding matrix
  std::vector<float> posEmb;  // [context, dModel]
  std::vector<LayerWeights> layers;
  std::vector<float> lnFWeight, lnFBias;  // [dModel]
};

// Size in bytes of the header: magic, version and the seven config integers.
constexpr size_t WEIGHTS_HEADER_BYTES = 4 + 4 + 7 * 4;

// Number of floats that follow the header for this config.
size_t countParameters(const ModelConfig& config);

// Throws std::runtime_error with a message naming the problem if the config is not usable
// (non-positive sizes, d_model not divisible by n_heads, negative window, or sizes so large
// that the file size would overflow, a vocabulary beyond 16-bit token ids, or products that overflow
// the int indexing of cpu_ops).
void validateConfig(const ModelConfig& config);

// Reads and checks weights.bin. Throws std::runtime_error if the file cannot be opened, the magic
// or version is wrong, the config is invalid, or the file size is not exactly header + 4 bytes
// per parameter (truncated or with extra bytes).
ModelWeights loadWeights(const std::string& path);

}  // namespace tinyllm
