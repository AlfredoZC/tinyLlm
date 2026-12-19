// Reading weights.bin: layout of the tensors and the errors for a damaged or inconsistent file.

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/weights.h"
#include "test_framework.h"

using namespace tinyllm;

namespace {

ModelConfig smallConfig() {
  ModelConfig config;
  config.vocabSize = 5;
  config.dModel = 4;
  config.numLayers = 2;
  config.numHeads = 2;
  config.context = 3;
  config.convWidth = 3;
  config.window = 2;
  return config;
}

// Writes a weights file whose k-th float is the number k, so the position of every tensor can be checked.
std::string writeFile(const std::string& name, const ModelConfig& config, size_t numFloats,
                      const char* magic = "TLLM", uint32_t version = 1, size_t extraBytes = 0) {
  const std::string path = (std::filesystem::temp_directory_path() / name).string();
  std::FILE* file = std::fopen(path.c_str(), "wb");
  std::fwrite(magic, 1, 4, file);
  std::fwrite(&version, 4, 1, file);
  const int32_t numbers[7] = {config.vocabSize, config.dModel, config.numLayers, config.numHeads,
                              config.context,   config.convWidth, config.window};
  std::fwrite(numbers, 4, 7, file);
  for (size_t i = 0; i < numFloats; ++i) {
    const float value = static_cast<float>(i);
    std::fwrite(&value, 4, 1, file);
  }
  for (size_t i = 0; i < extraBytes; ++i) {
    std::fputc(0, file);
  }
  std::fclose(file);
  return path;
}

// True if loading throws std::runtime_error whose message contains the given word.
bool failsWith(const std::string& path, const std::string& word) {
  try {
    loadWeights(path);
  } catch (const std::runtime_error& error) {
    return std::string(error.what()).find(word) != std::string::npos;
  }
  return false;
}

}  // namespace

TEST(parameter_count_matches_the_hand_computed_layout) {
  // d_model 4, conv width 3: one layer has 8 + 16 + 8 + 60 + 20 + 8 + 80 + 68 = 268 floats;
  // the total is 5*4 (tok_emb) + 3*4 (pos_emb) + 2*268 + 8 (ln_f) = 576.
  EXPECT_EQ(countParameters(smallConfig()), static_cast<size_t>(576));
}

TEST(each_tensor_is_read_from_its_place_in_the_file) {
  const ModelConfig config = smallConfig();
  const std::string path = writeFile("tinyllm_test_weights_ok.bin", config, 576);
  const ModelWeights weights = loadWeights(path);
  EXPECT_EQ(weights.config.vocabSize, 5);
  EXPECT_EQ(weights.config.window, 2);
  EXPECT_EQ(weights.tokEmb.size(), static_cast<size_t>(20));
  EXPECT_EQ(weights.tokEmb[0], 0.0f);
  EXPECT_EQ(weights.posEmb.size(), static_cast<size_t>(12));
  EXPECT_EQ(weights.posEmb[0], 20.0f);
  EXPECT_EQ(weights.layers.size(), static_cast<size_t>(2));
  EXPECT_EQ(weights.layers[0].ln1Weight[0], 32.0f);
  EXPECT_EQ(weights.layers[0].convWeight.size(), static_cast<size_t>(12));
  EXPECT_EQ(weights.layers[0].qkvWeight.size(), static_cast<size_t>(48));
  EXPECT_EQ(weights.layers[0].qkvBias[0], 112.0f);  // 32 + 8 (ln1) + 16 (conv) + 8 (ln2) + 48 (qkv weight)
  EXPECT_EQ(weights.layers[0].fc2Bias[3], 299.0f);  // last float of layer 0
  EXPECT_EQ(weights.layers[1].ln1Weight[0], 300.0f);
  EXPECT_EQ(weights.lnFWeight[0], 568.0f);
  EXPECT_EQ(weights.lnFBias[3], 575.0f);  // the very last float of the file
  std::remove(path.c_str());
}

TEST(a_wrong_magic_is_rejected) {
  const std::string path = writeFile("tinyllm_test_weights_magic.bin", smallConfig(), 576, "ABCD");
  EXPECT_TRUE(failsWith(path, "magic"));
  std::remove(path.c_str());
}

TEST(an_unknown_version_is_rejected) {
  const std::string path = writeFile("tinyllm_test_weights_version.bin", smallConfig(), 576, "TLLM", 2);
  EXPECT_TRUE(failsWith(path, "version"));
  std::remove(path.c_str());
}

TEST(a_truncated_file_is_rejected_with_both_sizes) {
  const std::string path = writeFile("tinyllm_test_weights_short.bin", smallConfig(), 575);
  EXPECT_TRUE(failsWith(path, "size"));
  std::remove(path.c_str());
}

TEST(a_file_with_extra_bytes_is_rejected) {
  const std::string path = writeFile("tinyllm_test_weights_long.bin", smallConfig(), 576, "TLLM", 1, 4);
  EXPECT_TRUE(failsWith(path, "size"));
  std::remove(path.c_str());
}

TEST(a_missing_file_is_rejected) {
  EXPECT_TRUE(failsWith("this_file_does_not_exist.bin", "cannot open"));
}

TEST(a_file_shorter_than_the_header_is_rejected) {
  const std::string path = (std::filesystem::temp_directory_path() / "tinyllm_test_weights_tiny.bin").string();
  std::FILE* file = std::fopen(path.c_str(), "wb");
  std::fwrite("TLLM", 1, 4, file);
  std::fclose(file);
  EXPECT_TRUE(failsWith(path, "header"));
  std::remove(path.c_str());
}

TEST(inconsistent_configs_are_rejected_before_reading_any_tensor) {
  ModelConfig config = smallConfig();
  config.numHeads = 3;  // 4 is not divisible by 3
  EXPECT_TRUE(failsWith(writeFile("tinyllm_test_weights_heads.bin", config, 576), "n_heads"));

  config = smallConfig();
  config.vocabSize = 0;
  EXPECT_TRUE(failsWith(writeFile("tinyllm_test_weights_vocab.bin", config, 576), "vocab_size"));

  config = smallConfig();
  config.window = -1;
  EXPECT_TRUE(failsWith(writeFile("tinyllm_test_weights_window.bin", config, 576), "window"));

  config = smallConfig();
  config.convWidth = 0;
  EXPECT_TRUE(failsWith(writeFile("tinyllm_test_weights_conv.bin", config, 576), "conv_width"));

  for (const char* name : {"heads", "vocab", "window", "conv"}) {
    std::remove((std::filesystem::temp_directory_path() / (std::string("tinyllm_test_weights_") + name + ".bin")).string().c_str());
  }
}

namespace {

// True if validateConfig throws std::runtime_error whose message contains the given word.
bool configFailsWith(const ModelConfig& config, const std::string& word) {
  try {
    validateConfig(config);
  } catch (const std::runtime_error& error) {
    return std::string(error.what()).find(word) != std::string::npos;
  }
  return false;
}

}  // namespace

TEST(a_vocabulary_larger_than_the_16_bit_token_ids_is_rejected) {
  ModelConfig config = smallConfig();
  config.vocabSize = 65536;  // ids 0..65535 still fit in a uint16_t
  validateConfig(config);
  config.vocabSize = 65537;
  EXPECT_TRUE(configFailsWith(config, "vocab_size"));
}

TEST(sizes_that_overflow_the_int_indexing_of_the_cpu_operations_are_rejected) {
  // Each dimension is within its own limit, but a product that cpu_ops.cpp computes in an int is not.
  ModelConfig config = smallConfig();
  config.dModel = 23171;  // 4 * d_model * d_model = 2,147,6 million > INT_MAX (fc1 / fc2 weight)
  config.numHeads = 1;
  EXPECT_TRUE(configFailsWith(config, "too large"));

  config = smallConfig();
  config.dModel = 16384;  // the fc1 weight (1,073 million) fits, but 4 * context * d_model does not
  config.numHeads = 16;
  config.context = 100000;
  EXPECT_TRUE(configFailsWith(config, "too large"));

  config = smallConfig();
  config.vocabSize = 65536;  // vocab * d_model = 2,147,483,648 = INT_MAX + 1
  config.dModel = 32768;
  config.numHeads = 1;
  config.context = 1;
  EXPECT_TRUE(configFailsWith(config, "too large"));

  // A model of the size the project exports stays valid.
  config = smallConfig();
  config.vocabSize = 4096;
  config.dModel = 1024;
  config.numHeads = 16;
  config.context = 1024;
  validateConfig(config);
}

int main() {
  return RUN_ALL_TESTS();
}
