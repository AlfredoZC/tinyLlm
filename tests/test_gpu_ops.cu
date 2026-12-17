// Unit tests of the GPU kernels of the engine (src/model/kernels/gpu_ops.cu) against their CPU counterparts
// (src/model/cpu_ops.cpp). Each kernel family is checked in its Naive and Optimized version, on shapes of the model and
// on odd shapes (sizes that are not multiples of a warp, a tile or a vector of 4, a single row, one element).
// The same source runs on a real GPU (nvcc) and, without CUDA, as plain C++ with cuda_compat.h emulating the launches
// with threads; the emulation is slow, so the shapes are smaller there and the block and tile sizes of the kernels are
// smaller too (D50), which keeps every multi-warp and multi-tile path exercised.
//
// Declared tolerance (D52): |gpu - cpu| <= 1e-4 * max(1, |cpu|) for every float result. A sum of n terms in another
// order differs by at most n * 6e-8 relative to the sum of the absolute values of its terms (1024 terms: 6e-5, a
// bound that is never reached: the typical difference is sqrt(n) * 6e-8, 2e-6), and expf, erff and sqrtf of CUDA
// differ from the C library by a few ulp (a few 1e-7). A logic error (a wrong mask, a missing term, a wrong offset)
// changes a result by O(1), four orders of magnitude above the tolerance. The observed errors are printed.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "cuda_compat.h"
#include "gpu_test_support.h"
#include "model/cpu_ops.h"
#include "model/kernels/gpu_ops.h"
#include "test_framework.h"

using namespace tinyllm;
using gputest::DeviceBuffer;
using gputest::maxError;
using gputest::randomVector;
using gputest::bigSizes;
using gputest::REAL_GPU;
using gputest::report;

namespace {

constexpr double TOLERANCE = 1e-4;
constexpr float LAYERNORM_EPS = 1e-5f;
const GpuImpl IMPLS[2] = {GpuImpl::Naive, GpuImpl::Optimized};

const char* nameOf(GpuImpl impl) {
  return impl == GpuImpl::Naive ? "naive" : "optimized";
}

std::string label(const char* what, GpuImpl impl, const std::string& shape) {
  return std::string(what) + " " + nameOf(impl) + " " + shape;
}

std::string shapeText(int a, int b, int c) {
  return std::to_string(a) + "x" + std::to_string(b) + "x" + std::to_string(c);
}

// Sizes: a real GPU takes the big list, the emulation the short one.
template <class T>
std::vector<T> sizes(std::vector<T> onGpu, std::vector<T> emulated) {
  return bigSizes() ? onGpu : emulated;
}

// ---------------------------------------------------------------------------------------------------------
// embedding

TEST(embedding_lookup_matches_cpu) {
  struct Shape { int rows, vocab, context, d_model, first_position; };
  const std::vector<Shape> shapes = {{5, 20, 16, 16, 3}, {1, 9, 4, 7, 0}, {6, 30, 12, 12, 4}, {3, 11, 8, 1, 2},
                                     {64, 1024, 256, 256, 0}};
  for (const Shape& s : shapes) {
    if (!bigSizes() && s.rows > 8) {
      continue;
    }
    const std::vector<float> tok = randomVector(static_cast<size_t>(s.vocab) * s.d_model, 1);
    const std::vector<float> pos = randomVector(static_cast<size_t>(s.context) * s.d_model, 2);
    std::vector<int> tokens(static_cast<size_t>(s.rows));
    std::vector<uint16_t> tokens16(tokens.size());
    for (int i = 0; i < s.rows; ++i) {
      tokens[static_cast<size_t>(i)] = (i * 7 + 3) % s.vocab;
      tokens16[static_cast<size_t>(i)] = static_cast<uint16_t>(tokens[static_cast<size_t>(i)]);
    }
    std::vector<float> expected(static_cast<size_t>(s.rows) * s.d_model);
    embedding_lookup_sequential(tok.data(), pos.data(), tokens16.data(), s.rows, s.first_position, s.d_model,
                                expected.data());
    // positions given per row (a decode batch): the same rows with positions first_position + r
    std::vector<int> positions(tokens.size());
    for (int i = 0; i < s.rows; ++i) {
      positions[static_cast<size_t>(i)] = s.first_position + i;
    }
    for (const GpuImpl impl : IMPLS) {
      const DeviceBuffer<float> dTok(tok), dPos(pos);
      const DeviceBuffer<int> dTokens(tokens), dPositions(positions);
      DeviceBuffer<float> dX(expected.size());
      gpu_embedding_lookup(impl, dTok.get(), dPos.get(), dTokens.get(), nullptr, s.first_position, s.rows, s.d_model,
                           dX.get());
      EXPECT_TRUE(report(label("embedding (first_position)", impl, shapeText(s.rows, s.vocab, s.d_model)).c_str(),
                         maxError(dX.toHost(), expected)) == 0.0);
      DeviceBuffer<float> dX2(expected.size());
      gpu_embedding_lookup(impl, dTok.get(), dPos.get(), dTokens.get(), dPositions.get(), 0, s.rows, s.d_model,
                           dX2.get());
      EXPECT_TRUE(maxError(dX2.toHost(), expected) == 0.0);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------
// layer norm

TEST(layer_norm_matches_cpu) {
  struct Shape { int rows, d_model; };
  const std::vector<Shape> shapes = {{1, 256}, {3, 100}, {7, 33}, {2, 1}, {4, 64}, {1, 1024}, {20, 256}};
  for (const Shape& s : shapes) {
    if (!bigSizes() && s.rows * s.d_model > 1100) {
      continue;
    }
    const std::vector<float> x = randomVector(static_cast<size_t>(s.rows) * s.d_model, 3, 3.0f);
    const std::vector<float> gamma = randomVector(static_cast<size_t>(s.d_model), 4);
    const std::vector<float> beta = randomVector(static_cast<size_t>(s.d_model), 5);
    std::vector<float> expected(x.size());
    layer_norm_sequential(x.data(), gamma.data(), beta.data(), expected.data(), s.rows, s.d_model, LAYERNORM_EPS);
    for (const GpuImpl impl : IMPLS) {
      const DeviceBuffer<float> dX(x), dGamma(gamma), dBeta(beta);
      DeviceBuffer<float> dY(x.size());
      gpu_layer_norm(impl, dX.get(), dGamma.get(), dBeta.get(), dY.get(), s.rows, s.d_model, LAYERNORM_EPS);
      EXPECT_TRUE(report(label("layer_norm", impl, shapeText(s.rows, s.d_model, 0)).c_str(),
                         maxError(dY.toHost(), expected)) <= TOLERANCE);
      // in place (the engine normalizes the last row of the stream this way)
      DeviceBuffer<float> dInPlace(x);
      gpu_layer_norm(impl, dInPlace.get(), dGamma.get(), dBeta.get(), dInPlace.get(), s.rows, s.d_model,
                     LAYERNORM_EPS);
      EXPECT_TRUE(maxError(dInPlace.toHost(), expected) <= TOLERANCE);
    }
  }
}

TEST(layer_norm_of_a_constant_row_is_beta) {
  // variance 0: (x - mean) = 0 exactly, so the output is beta whatever eps is
  const int d_model = 50;
  const std::vector<float> x(static_cast<size_t>(d_model), 4.25f);
  const std::vector<float> gamma = randomVector(d_model, 6);
  const std::vector<float> beta = randomVector(d_model, 7);
  for (const GpuImpl impl : IMPLS) {
    const DeviceBuffer<float> dX(x), dGamma(gamma), dBeta(beta);
    DeviceBuffer<float> dY(x.size());
    gpu_layer_norm(impl, dX.get(), dGamma.get(), dBeta.get(), dY.get(), 1, d_model, LAYERNORM_EPS);
    EXPECT_TRUE(maxError(dY.toHost(), beta) <= 1e-6);
  }
}

// ---------------------------------------------------------------------------------------------------------
// linear, unembed

std::vector<float> cpuLinear(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>* bias,
                             int rows, int in, int out) {
  std::vector<float> y(static_cast<size_t>(rows) * out);
  linear_sequential(x.data(), w.data(), bias != nullptr ? bias->data() : nullptr, y.data(), rows, in, out);
  return y;
}

TEST(linear_matches_cpu_for_decode_and_prefill_shapes) {
  struct Shape { int rows, in, out; };
  // rows 1: the matvec forms; 2..8: the warp kernel with several rows; > 8: the tiled kernel; odd sizes everywhere
  const std::vector<Shape> shapes = sizes(
      std::vector<Shape>{{1, 256, 768}, {1, 256, 1024}, {1, 1024, 256}, {1, 37, 19}, {1, 1, 1}, {3, 40, 21},
                         {8, 64, 70}, {9, 70, 50}, {20, 70, 50}, {33, 256, 100}, {64, 256, 768}, {128, 256, 1024},
                         {17, 33, 31}, {2, 5, 3}},
      std::vector<Shape>{{1, 40, 24}, {1, 37, 19}, {1, 1, 1}, {3, 21, 9}, {8, 16, 10}, {9, 19, 11}, {20, 21, 18},
                         {2, 5, 3}});
  for (const Shape& s : shapes) {
    const std::vector<float> x = randomVector(static_cast<size_t>(s.rows) * s.in, 11);
    const std::vector<float> w = randomVector(static_cast<size_t>(s.out) * s.in, 12);
    const std::vector<float> bias = randomVector(static_cast<size_t>(s.out), 13);
    const std::vector<float> expected = cpuLinear(x, w, &bias, s.rows, s.in, s.out);
    const std::vector<float> expectedNoBias = cpuLinear(x, w, nullptr, s.rows, s.in, s.out);
    for (const GpuImpl impl : IMPLS) {
      const DeviceBuffer<float> dX(x), dW(w), dBias(bias);
      DeviceBuffer<float> dY(expected.size());
      gpu_linear(impl, dX.get(), dW.get(), dBias.get(), dY.get(), s.rows, s.in, s.out);
      EXPECT_TRUE(report(label("linear", impl, shapeText(s.rows, s.in, s.out)).c_str(),
                         maxError(dY.toHost(), expected)) <= TOLERANCE);
      DeviceBuffer<float> dY2(expected.size());
      gpu_linear(impl, dX.get(), dW.get(), nullptr, dY2.get(), s.rows, s.in, s.out);
      EXPECT_TRUE(maxError(dY2.toHost(), expectedNoBias) <= TOLERANCE);
    }
  }
}

TEST(linear_epilogues_equal_the_composition_of_the_cpu_functions) {
  struct Shape { int rows, in, out; };
  const std::vector<Shape> shapes = sizes(std::vector<Shape>{{1, 64, 128}, {4, 37, 29}, {20, 70, 50}, {1, 5, 3}},
                                          std::vector<Shape>{{1, 24, 16}, {4, 13, 9}, {10, 21, 18}});
  for (const Shape& s : shapes) {
    const std::vector<float> x = randomVector(static_cast<size_t>(s.rows) * s.in, 21);
    const std::vector<float> w = randomVector(static_cast<size_t>(s.out) * s.in, 22);
    const std::vector<float> bias = randomVector(static_cast<size_t>(s.out), 23);
    const std::vector<float> residual = randomVector(static_cast<size_t>(s.rows) * s.out, 24);
    std::vector<float> linear = cpuLinear(x, w, &bias, s.rows, s.in, s.out);
    std::vector<float> gelu(linear.size());
    gelu_sequential(linear.data(), gelu.data(), static_cast<int>(linear.size()));
    std::vector<float> added = residual;
    residual_add_sequential(added.data(), linear.data(), static_cast<int>(linear.size()));
    for (const GpuImpl impl : IMPLS) {
      const DeviceBuffer<float> dX(x), dW(w), dBias(bias);
      DeviceBuffer<float> dY(linear.size());
      gpu_linear(impl, dX.get(), dW.get(), dBias.get(), dY.get(), s.rows, s.in, s.out, GpuEpilogue::Gelu);
      EXPECT_TRUE(report(label("linear+gelu", impl, shapeText(s.rows, s.in, s.out)).c_str(),
                         maxError(dY.toHost(), gelu)) <= TOLERANCE);
      DeviceBuffer<float> dStream(residual);
      DeviceBuffer<float> dTemp(linear.size());
      gpu_linear(impl, dX.get(), dW.get(), dBias.get(), dStream.get(), s.rows, s.in, s.out, GpuEpilogue::AddToOutput,
                 dTemp.get());
      EXPECT_TRUE(report(label("linear+residual", impl, shapeText(s.rows, s.in, s.out)).c_str(),
                         maxError(dStream.toHost(), added)) <= TOLERANCE);
    }
  }
}

TEST(linear_naive_with_add_to_output_needs_a_temporary) {
  const DeviceBuffer<float> dX(4), dW(4), dBias(2);
  DeviceBuffer<float> dY(2);
  bool threw = false;
  try {
    gpu_linear(GpuImpl::Naive, dX.get(), dW.get(), dBias.get(), dY.get(), 1, 2, 2, GpuEpilogue::AddToOutput, nullptr);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

TEST(unembed_matches_cpu) {
  struct Shape { int rows, vocab, d_model; };
  const std::vector<Shape> shapes = sizes(std::vector<Shape>{{1, 1024, 256}, {1, 100, 24}, {3, 100, 24}, {17, 90, 40}, {64, 1024, 256}},
                                          std::vector<Shape>{{1, 40, 24}, {3, 30, 12}, {10, 25, 9}});
  for (const Shape& s : shapes) {
    const std::vector<float> x = randomVector(static_cast<size_t>(s.rows) * s.d_model, 31);
    const std::vector<float> tok = randomVector(static_cast<size_t>(s.vocab) * s.d_model, 32);
    std::vector<float> expected(static_cast<size_t>(s.rows) * s.vocab);
    for (int r = 0; r < s.rows; ++r) {
      unembed_sequential(&x[static_cast<size_t>(r) * s.d_model], tok.data(), &expected[static_cast<size_t>(r) * s.vocab],
                         s.vocab, s.d_model);
    }
    for (const GpuImpl impl : IMPLS) {
      const DeviceBuffer<float> dX(x), dTok(tok);
      DeviceBuffer<float> dLogits(expected.size());
      gpu_unembed(impl, dX.get(), dTok.get(), dLogits.get(), s.rows, s.vocab, s.d_model);
      EXPECT_TRUE(report(label("unembed", impl, shapeText(s.rows, s.vocab, s.d_model)).c_str(),
                         maxError(dLogits.toHost(), expected)) <= TOLERANCE);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------
// causal convolution

TEST(causal_conv_matches_cpu_with_and_without_history) {
  struct Shape { int tokens, d_model, width; };
  const std::vector<Shape> shapes = sizes(
      std::vector<Shape>{{1, 256, 4}, {5, 20, 4}, {40, 7, 3}, {100, 256, 4}, {33, 50, 8}, {7, 9, 1}, {17, 33, 2},
                         {2, 5, 4}, {64, 100, 5}},
      std::vector<Shape>{{1, 20, 4}, {5, 20, 4}, {20, 7, 3}, {9, 9, 1}, {13, 33, 2}, {2, 5, 4}, {18, 20, 8}});
  for (const Shape& s : shapes) {
    const int history_rows = s.width - 1;
    const std::vector<float> x = randomVector(static_cast<size_t>(s.tokens) * s.d_model, 41);
    const std::vector<float> w = randomVector(static_cast<size_t>(s.d_model) * s.width, 42);
    const std::vector<float> bias = randomVector(static_cast<size_t>(s.d_model), 43);
    const std::vector<float> history = randomVector(static_cast<size_t>(history_rows) * s.d_model + 1, 44);
    for (const bool use_history : {false, true}) {
      std::vector<float> expected(x.size());
      causal_conv1d_sequential(x.data(), w.data(), bias.data(), use_history ? history.data() : nullptr, expected.data(),
                               s.tokens, s.d_model, s.width);
      for (const GpuImpl impl : IMPLS) {
        const DeviceBuffer<float> dX(x), dW(w), dBias(bias), dHistory(history);
        DeviceBuffer<float> dY(x.size());
        gpu_causal_conv1d(impl, dX.get(), dW.get(), dBias.get(), use_history ? dHistory.get() : nullptr, dY.get(),
                          nullptr, s.tokens, s.d_model, s.width);
        EXPECT_TRUE(report(label(use_history ? "conv history" : "conv no history", impl,
                                 shapeText(s.tokens, s.d_model, s.width)).c_str(),
                           maxError(dY.toHost(), expected)) <= TOLERANCE);
        // fused residual: stream += conv (Naive goes through the scratch d_y and the residual kernel)
        const std::vector<float> stream = randomVector(x.size(), 45);
        std::vector<float> expectedStream = stream;
        residual_add_sequential(expectedStream.data(), expected.data(), static_cast<int>(x.size()));
        DeviceBuffer<float> dStream(stream);
        DeviceBuffer<float> dScratch(x.size());
        gpu_causal_conv1d(impl, dX.get(), dW.get(), dBias.get(), use_history ? dHistory.get() : nullptr,
                          dScratch.get(), dStream.get(), s.tokens, s.d_model, s.width);
        EXPECT_TRUE(maxError(dStream.toHost(), expectedStream) <= TOLERANCE);
      }
    }
  }
}

TEST(causal_conv_optimized_rejects_a_filter_wider_than_the_register_window) {
  const int width = gpu_max_conv_width() + 1;
  const DeviceBuffer<float> dX(8), dW(static_cast<size_t>(width) * 2), dBias(2);
  DeviceBuffer<float> dY(8);
  bool threw = false;
  try {
    gpu_causal_conv1d(GpuImpl::Optimized, dX.get(), dW.get(), dBias.get(), nullptr, dY.get(), nullptr, 4, 2, width);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

TEST(conv_history_update_matches_cpu) {
  struct Shape { int tokens, d_model, width; };
  // fewer tokens than the history, as many, and more
  const std::vector<Shape> shapes = {{1, 9, 4}, {2, 9, 4}, {3, 9, 4}, {4, 9, 4}, {10, 9, 4}, {5, 33, 2}, {6, 4, 8}};
  for (const Shape& s : shapes) {
    const int history_rows = s.width - 1;
    const std::vector<float> x = randomVector(static_cast<size_t>(s.tokens) * s.d_model, 51);
    std::vector<float> expected = randomVector(static_cast<size_t>(history_rows) * s.d_model, 52);
    DeviceBuffer<float> dHistory(expected);
    const DeviceBuffer<float> dX(x);
    conv_history_update_sequential(x.data(), expected.data(), s.tokens, s.d_model, s.width);
    gpu_conv_history_update(dX.get(), dHistory.get(), s.tokens, s.d_model, s.width);
    EXPECT_TRUE(report(("conv_history_update " + shapeText(s.tokens, s.d_model, s.width)).c_str(),
                       maxError(dHistory.toHost(), expected)) == 0.0);
  }
}

TEST(conv_decode_batch_matches_cpu_and_touches_only_its_slots) {
  const int d_model = 21;
  const int width = 4;
  const int num_slots = 5;
  const int history_rows = width - 1;
  const std::vector<int> slots = {3, 0, 4};  // not in order, slots 1 and 2 are not in the batch
  const int rows = static_cast<int>(slots.size());
  const size_t slot_stride = static_cast<size_t>(history_rows) * d_model;
  const std::vector<float> x = randomVector(static_cast<size_t>(rows) * d_model, 61);
  const std::vector<float> w = randomVector(static_cast<size_t>(d_model) * width, 62);
  const std::vector<float> bias = randomVector(static_cast<size_t>(d_model), 63);
  const std::vector<float> history = randomVector(static_cast<size_t>(num_slots) * slot_stride, 64);
  const std::vector<float> stream = randomVector(x.size(), 65);

  std::vector<float> expectedY(x.size());
  std::vector<float> expectedHistory = history;
  for (int r = 0; r < rows; ++r) {
    float* slotHistory = &expectedHistory[static_cast<size_t>(slots[static_cast<size_t>(r)]) * slot_stride];
    causal_conv1d_sequential(&x[static_cast<size_t>(r) * d_model], w.data(), bias.data(), slotHistory,
                             &expectedY[static_cast<size_t>(r) * d_model], 1, d_model, width);
    conv_history_update_sequential(&x[static_cast<size_t>(r) * d_model], slotHistory, 1, d_model, width);
  }
  std::vector<float> expectedStream = stream;
  residual_add_sequential(expectedStream.data(), expectedY.data(), static_cast<int>(x.size()));

  for (const GpuImpl impl : IMPLS) {
    const DeviceBuffer<float> dX(x), dW(w), dBias(bias);
    const DeviceBuffer<int> dSlots(slots);
    DeviceBuffer<float> dHistory(history);
    DeviceBuffer<float> dY(x.size());
    gpu_conv_decode_batch(impl, dX.get(), dW.get(), dBias.get(), dHistory.get(), slot_stride, dSlots.get(), dY.get(),
                          nullptr, rows, d_model, width);
    EXPECT_TRUE(report(label("conv_decode_batch", impl, shapeText(rows, d_model, width)).c_str(),
                       maxError(dY.toHost(), expectedY)) <= TOLERANCE);
    EXPECT_TRUE(maxError(dHistory.toHost(), expectedHistory) == 0.0);  // shifted rows are copies: exact

    DeviceBuffer<float> dHistory2(history);
    DeviceBuffer<float> dStream(stream);
    gpu_conv_decode_batch(impl, dX.get(), dW.get(), dBias.get(), dHistory2.get(), slot_stride, dSlots.get(), dY.get(),
                          dStream.get(), rows, d_model, width);
    EXPECT_TRUE(maxError(dStream.toHost(), expectedStream) <= TOLERANCE);
  }
}

// ---------------------------------------------------------------------------------------------------------
// elementwise

TEST(gelu_and_residual_match_cpu_including_unaligned_pointers) {
  for (const int count : sizes<int>({1, 3, 4, 7, 8, 1000, 1024 * 4 + 1}, {1, 3, 4, 7, 8, 100, 257})) {
    const std::vector<float> x = randomVector(static_cast<size_t>(count) + 1, 71, 4.0f);
    const std::vector<float> y = randomVector(static_cast<size_t>(count) + 1, 72);
    for (const int offset : {0, 1}) {  // offset 1: not 16-byte aligned, the float4 path must not be taken
      std::vector<float> expectedGelu(static_cast<size_t>(count));
      gelu_sequential(&x[static_cast<size_t>(offset)], expectedGelu.data(), count);
      std::vector<float> expectedSum(x.begin() + offset, x.begin() + offset + count);
      residual_add_sequential(expectedSum.data(), &y[static_cast<size_t>(offset)], count);
      for (const GpuImpl impl : IMPLS) {
        const DeviceBuffer<float> dX(x), dY(y);
        DeviceBuffer<float> dOut(static_cast<size_t>(count));
        gpu_gelu(impl, dX.get() + offset, dOut.get(), count);
        EXPECT_TRUE(report(label("gelu", impl, std::to_string(count) + " off " + std::to_string(offset)).c_str(),
                           maxError(dOut.toHost(), expectedGelu)) <= TOLERANCE);
        DeviceBuffer<float> dInPlace(x);
        gpu_gelu(impl, dInPlace.get() + offset, dInPlace.get() + offset, count);
        const std::vector<float> inPlace = dInPlace.toHost();
        EXPECT_TRUE(maxError({inPlace.begin() + offset, inPlace.begin() + offset + count}, expectedGelu) <= TOLERANCE);

        DeviceBuffer<float> dSum(x);
        gpu_residual_add(impl, dSum.get() + offset, dY.get() + offset, count);
        const std::vector<float> sum = dSum.toHost();
        EXPECT_TRUE(maxError({sum.begin() + offset, sum.begin() + offset + count}, expectedSum) <= TOLERANCE);
        EXPECT_TRUE(sum[0] == x[0] || offset == 0);  // the element before the range is untouched
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------
// split_qkv and attention

TEST(split_qkv_matches_cpu_for_a_sequence_and_for_a_batch) {
  const int num_heads = 3, head_dim = 5, d_model = num_heads * head_dim, capacity = 9, num_slots = 4;
  const size_t slot_floats = static_cast<size_t>(num_heads) * capacity * head_dim;
  const int rows = 4;
  const std::vector<float> qkv = randomVector(static_cast<size_t>(rows) * 3 * d_model, 81);
  const std::vector<float> cache0 = randomVector(static_cast<size_t>(num_slots) * slot_floats, 82);
  const std::vector<float> cache1 = randomVector(static_cast<size_t>(num_slots) * slot_floats, 83);

  // one sequence: slot 2, positions 3..6
  {
    std::vector<float> expectedQ(static_cast<size_t>(rows) * d_model), expectedK = cache0, expectedV = cache1;
    split_qkv_sequential(qkv.data(), expectedQ.data(), &expectedK[2 * slot_floats], &expectedV[2 * slot_floats], rows,
                         3, capacity, num_heads, head_dim);
    const DeviceBuffer<float> dQkv(qkv);
    DeviceBuffer<float> dQ(expectedQ.size()), dK(cache0), dV(cache1);
    gpu_split_qkv(dQkv.get(), dQ.get(), dK.get(), dV.get(), nullptr, nullptr, 2, 3, rows, capacity, num_heads, head_dim);
    EXPECT_TRUE(maxError(dQ.toHost(), expectedQ) == 0.0);
    EXPECT_TRUE(maxError(dK.toHost(), expectedK) == 0.0);  // also checks that nothing else was written
    EXPECT_TRUE(maxError(dV.toHost(), expectedV) == 0.0);
  }
  // a batch: row r goes to (slot, position) = (slots[r], positions[r])
  {
    const std::vector<int> slots = {3, 0, 1, 2}, positions = {5, 0, 8, 2};
    std::vector<float> expectedQ(static_cast<size_t>(rows) * d_model), expectedK = cache0, expectedV = cache1;
    for (int r = 0; r < rows; ++r) {
      split_qkv_sequential(&qkv[static_cast<size_t>(r) * 3 * d_model], &expectedQ[static_cast<size_t>(r) * d_model],
                           &expectedK[static_cast<size_t>(slots[static_cast<size_t>(r)]) * slot_floats],
                           &expectedV[static_cast<size_t>(slots[static_cast<size_t>(r)]) * slot_floats], 1,
                           positions[static_cast<size_t>(r)], capacity, num_heads, head_dim);
    }
    const DeviceBuffer<float> dQkv(qkv);
    const DeviceBuffer<int> dSlots(slots), dPositions(positions);
    DeviceBuffer<float> dQ(expectedQ.size()), dK(cache0), dV(cache1);
    gpu_split_qkv(dQkv.get(), dQ.get(), dK.get(), dV.get(), dSlots.get(), dPositions.get(), 0, 0, rows, capacity,
                  num_heads, head_dim);
    EXPECT_TRUE(maxError(dQ.toHost(), expectedQ) == 0.0);
    EXPECT_TRUE(maxError(dK.toHost(), expectedK) == 0.0);
    EXPECT_TRUE(maxError(dV.toHost(), expectedV) == 0.0);
  }
}

// Reference for a set of (slot, position) queries: attention_head_sequential on every (row, head).
std::vector<float> cpuAttentionRows(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                                    const std::vector<int>& slots, const std::vector<int>& positions, int num_heads,
                                    int head_dim, int capacity, int window) {
  const int d_model = num_heads * head_dim;
  const size_t slot_floats = static_cast<size_t>(num_heads) * capacity * head_dim;
  std::vector<float> out(q.size());
  std::vector<float> scores(static_cast<size_t>(capacity) + 1);
  for (size_t r = 0; r < slots.size(); ++r) {
    for (int head = 0; head < num_heads; ++head) {
      const size_t base = static_cast<size_t>(slots[r]) * slot_floats + static_cast<size_t>(head) * capacity * head_dim;
      attention_head_sequential(&q[r * d_model + static_cast<size_t>(head) * head_dim], &k[base], &v[base],
                                &out[r * d_model + static_cast<size_t>(head) * head_dim], scores.data(), positions[r],
                                window, head_dim);
    }
  }
  return out;
}

struct AttentionCase {
  int num_heads, head_dim, capacity, window;
  std::vector<int> slots, positions;
  int num_slots;
  bool as_sequence;  // rows are consecutive positions of one slot (prefill form), no per-row arrays
};

void runAttentionCase(const AttentionCase& c, const char* name) {
  const int d_model = c.num_heads * c.head_dim;
  const int rows = static_cast<int>(c.slots.size());
  const size_t cache_floats = static_cast<size_t>(c.num_slots) * c.num_heads * c.capacity * c.head_dim;
  // Garbage in every cache position, also the ones the mask must not read.
  const std::vector<float> q = randomVector(static_cast<size_t>(rows) * d_model, 91, 2.0f);
  const std::vector<float> k = randomVector(cache_floats, 92, 2.0f);
  const std::vector<float> v = randomVector(cache_floats, 93, 2.0f);
  const std::vector<float> expected = cpuAttentionRows(q, k, v, c.slots, c.positions, c.num_heads, c.head_dim,
                                                       c.capacity, c.window);
  for (const GpuImpl impl : IMPLS) {
    const DeviceBuffer<float> dQ(q), dK(k), dV(v);
    DeviceBuffer<float> dOut(q.size());
    const DeviceBuffer<int> dSlots(c.slots), dPositions(c.positions);
    // Scratch: room for 3 rows only, so Naive must process the rows in chunks (a real prefill does the same).
    const size_t scores_capacity = static_cast<size_t>(c.num_heads) * c.capacity * 3;
    DeviceBuffer<float> dScores(scores_capacity);
    GpuAttentionArgs args;
    args.q = dQ.get();
    args.k_cache = dK.get();
    args.v_cache = dV.get();
    args.out = dOut.get();
    args.scores = dScores.get();
    args.scores_capacity = scores_capacity;
    args.rows = rows;
    args.num_heads = c.num_heads;
    args.head_dim = c.head_dim;
    args.capacity = c.capacity;
    args.window = c.window;
    if (c.as_sequence) {
      args.slot0 = c.slots[0];
      args.position0 = c.positions[0];
    } else {
      args.slots = dSlots.get();
      args.positions = dPositions.get();
    }
    gpu_attention(impl, args);
    EXPECT_TRUE(report(label(name, impl, "window " + std::to_string(c.window)).c_str(),
                       maxError(dOut.toHost(), expected)) <= TOLERANCE);
  }
}

TEST(attention_prefill_form_matches_cpu_causal_and_windowed) {
  const int rows = bigSizes() ? 40 : 11;
  for (const int window : {0, 1, 4, 100}) {
    AttentionCase c{3, 8, 64, window, {}, {}, 2, true};
    for (int r = 0; r < rows; ++r) {
      c.slots.push_back(1);
      c.positions.push_back(2 + r);  // the sequence starts at position 2 (a chunked prefill)
    }
    runAttentionCase(c, "attention prefill");
  }
}

TEST(attention_decode_batch_with_different_positions_and_slots_matches_cpu) {
  for (const int window : {0, 5, 1000}) {
    AttentionCase c{4, 16, 64, window, {4, 0, 2, 1}, {63, 0, 17, 40}, 5, false};
    runAttentionCase(c, "attention decode batch");
  }
}

TEST(attention_over_more_keys_than_one_chunk_matches_cpu) {
  // the online softmax of the Optimized kernel rescales its running sums at every chunk: positions well past the chunk
  const int position = bigSizes() ? 900 : REAL_GPU ? 300 : 70;  // past one chunk (256 on a GPU, 16 emulated) either way
  const int capacity = bigSizes() ? 1024 : REAL_GPU ? 320 : 80;
  for (const int window : {0, bigSizes() ? 300 : REAL_GPU ? 100 : 33}) {
    AttentionCase c{2, 12, capacity, window, {1, 0}, {position, position / 2}, 2, false};
    runAttentionCase(c, "attention long");
  }
}

TEST(attention_with_a_peaked_distribution_stays_finite_and_exact) {
  // scores around +-50 per step: exp would overflow without the running maximum
  const int num_heads = 2, head_dim = 8, capacity = 40, d_model = num_heads * head_dim;
  std::vector<float> q = randomVector(static_cast<size_t>(d_model), 101, 4.0f);
  std::vector<float> k = randomVector(static_cast<size_t>(num_heads) * capacity * head_dim, 102, 4.0f);
  std::vector<float> v = randomVector(k.size(), 103);
  const std::vector<float> expected = cpuAttentionRows(q, k, v, {0}, {capacity - 1}, num_heads, head_dim, capacity, 0);
  for (const GpuImpl impl : IMPLS) {
    const DeviceBuffer<float> dQ(q), dK(k), dV(v);
    DeviceBuffer<float> dOut(q.size()), dScores(static_cast<size_t>(num_heads) * capacity);
    GpuAttentionArgs args;
    args.q = dQ.get();
    args.k_cache = dK.get();
    args.v_cache = dV.get();
    args.out = dOut.get();
    args.scores = dScores.get();
    args.scores_capacity = dScores.size();
    args.rows = 1;
    args.position0 = capacity - 1;
    args.num_heads = num_heads;
    args.head_dim = head_dim;
    args.capacity = capacity;
    gpu_attention(impl, args);
    EXPECT_TRUE(maxError(dOut.toHost(), expected) <= TOLERANCE);
  }
}

TEST(attention_rejects_a_head_dim_wider_than_the_block) {
  const int head_dim = gpu_attention_max_head_dim() + 1;
  const DeviceBuffer<float> dQ(static_cast<size_t>(head_dim)), dK(static_cast<size_t>(head_dim) * 4),
      dV(static_cast<size_t>(head_dim) * 4);
  DeviceBuffer<float> dOut(static_cast<size_t>(head_dim));
  GpuAttentionArgs args;
  args.q = dQ.get();
  args.k_cache = dK.get();
  args.v_cache = dV.get();
  args.out = dOut.get();
  args.rows = 1;
  args.num_heads = 1;
  args.head_dim = head_dim;
  args.capacity = 4;
  bool threw = false;
  try {
    gpu_attention(GpuImpl::Optimized, args);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

// ---------------------------------------------------------------------------------------------------------
// timing helpers used by bench_gpu_engine

TEST(gpu_time_op_times_every_operation_in_both_versions) {
  GpuOpShape shape;
  shape.rows = 4;
  shape.in = 24;
  shape.out = 40;
  shape.num_heads = 2;
  shape.head_dim = 8;
  shape.context = 20;
  shape.batch = 2;
  for (const std::string& op : gpu_op_names()) {
    for (const GpuImpl impl : IMPLS) {
      const GpuOpTime time = gpu_time_op(op, impl, shape, 2, 1);
      EXPECT_EQ(time.runs, 2);
      EXPECT_TRUE(time.kernel_median >= 0.0 && time.e2e_median >= 0.0);
      EXPECT_TRUE(time.bytes_in > 0 && time.bytes_out > 0);
    }
  }
  bool threw = false;
  try {
    gpu_time_op("no_such_op", GpuImpl::Naive, shape, 1, 0);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
  EXPECT_TRUE(gpu_time_copy(4096, true, 2, 1) >= 0.0);
  EXPECT_TRUE(gpu_time_copy(4096, false, 2, 1) >= 0.0);
}

}  // namespace

int main() {
  std::printf("backend: %s\n", CUDA_BACKEND);
  return RUN_ALL_TESTS();
}
