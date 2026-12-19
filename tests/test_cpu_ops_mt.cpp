// The multithreaded operations against the sequential ones: the result must be bit-identical (not
// "close") for every number of threads, because each output is computed by the same sequential code
// with its sum in the same order. Sizes include outputs that do not divide among the threads, fewer
// outputs than threads, one token and several, with and without bias. Run it under ThreadSanitizer too.

#include <cstring>
#include <random>
#include <vector>

#include "model/cpu_ops.h"
#include "model/cpu_ops_mt.h"
#include "parallel/thread_pool.h"
#include "test_framework.h"

using namespace tinyllm;

namespace {

const size_t THREAD_COUNTS[] = {1, 2, 3, 4, 7, 8, 16};
// Work per strip: 1 forces the split of even the smallest shapes; the default merges small ones into fewer strips.
const long GRAINS[] = {1, MIN_MULTIPLY_ADDS_PER_STRIP};

std::vector<float> randomValues(size_t count, unsigned seed) {
  std::mt19937 generator(seed);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
  std::vector<float> values(count);
  for (float& value : values) {
    value = distribution(generator);
  }
  return values;
}

// Bitwise equality (memcmp), stricter than ==: it also tells -0.0f from 0.0f.
bool sameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

TEST(matvec_parallel_is_bit_identical_to_sequential) {
  const int shapes[][2] = {{1, 256}, {5, 7}, {256, 256}, {1023, 64}};  // {rows, cols}
  for (const auto& shape : shapes) {
    const int rows = shape[0];
    const int cols = shape[1];
    const std::vector<float> B = randomValues(static_cast<size_t>(rows) * cols, 1);
    const std::vector<float> c = randomValues(static_cast<size_t>(cols), 2);
    std::vector<float> expected(static_cast<size_t>(rows));
    matvec_sequential(B.data(), c.data(), expected.data(), rows, cols);
    for (size_t threads : THREAD_COUNTS) for (const long grain : GRAINS) {
      ThreadPool pool(threads);
      std::vector<float> actual(static_cast<size_t>(rows), -999.0f);
      matvec_parallel(pool, B.data(), c.data(), actual.data(), rows, cols, grain);
      EXPECT_TRUE(sameBits(actual, expected));
    }
  }
}

TEST(linear_vector_parallel_is_bit_identical_to_sequential) {
  // The decode shapes of the model (qkv, proj, fc1, fc2) and two odd ones.
  const int shapes[][2] = {{256, 768}, {256, 256}, {256, 1024}, {1024, 256}, {7, 1}, {9, 13}};  // {in, out}
  for (const auto& shape : shapes) {
    const int in = shape[0];
    const int out = shape[1];
    const std::vector<float> x = randomValues(static_cast<size_t>(in), 3);
    const std::vector<float> weight = randomValues(static_cast<size_t>(in) * out, 4);
    const std::vector<float> bias = randomValues(static_cast<size_t>(out), 5);
    for (const float* biasPointer : {bias.data(), static_cast<const float*>(nullptr)}) {
      std::vector<float> expected(static_cast<size_t>(out));
      linear_vector_sequential(x.data(), weight.data(), biasPointer, expected.data(), in, out);
      for (size_t threads : THREAD_COUNTS) for (const long grain : GRAINS) {
        ThreadPool pool(threads);
        std::vector<float> actual(static_cast<size_t>(out), -999.0f);
        linear_vector_parallel(pool, x.data(), weight.data(), biasPointer, actual.data(), in, out, grain);
        EXPECT_TRUE(sameBits(actual, expected));
      }
    }
  }
}

TEST(linear_parallel_is_bit_identical_to_sequential) {
  // Prefill: 1 token, a prompt shorter than the pool, and a long one; {rows, in, out}.
  const int shapes[][3] = {{1, 256, 768}, {3, 256, 1024}, {17, 1024, 256}, {40, 9, 13}};
  for (const auto& shape : shapes) {
    const int rows = shape[0];
    const int in = shape[1];
    const int out = shape[2];
    const std::vector<float> x = randomValues(static_cast<size_t>(rows) * in, 6);
    const std::vector<float> weight = randomValues(static_cast<size_t>(in) * out, 7);
    const std::vector<float> bias = randomValues(static_cast<size_t>(out), 8);
    for (const float* biasPointer : {bias.data(), static_cast<const float*>(nullptr)}) {
      std::vector<float> expected(static_cast<size_t>(rows) * out);
      linear_sequential(x.data(), weight.data(), biasPointer, expected.data(), rows, in, out);
      for (size_t threads : THREAD_COUNTS) for (const long grain : GRAINS) {
        ThreadPool pool(threads);
        std::vector<float> actual(static_cast<size_t>(rows) * out, -999.0f);
        linear_parallel(pool, x.data(), weight.data(), biasPointer, actual.data(), rows, in, out, grain);
        EXPECT_TRUE(sameBits(actual, expected));
      }
    }
  }
}

TEST(unembed_parallel_is_bit_identical_to_sequential) {
  const int vocab_size = 1024;
  const int d_model = 256;
  const std::vector<float> x = randomValues(static_cast<size_t>(d_model), 9);
  const std::vector<float> tok_emb = randomValues(static_cast<size_t>(vocab_size) * d_model, 10);
  std::vector<float> expected(static_cast<size_t>(vocab_size));
  unembed_sequential(x.data(), tok_emb.data(), expected.data(), vocab_size, d_model);
  for (size_t threads : THREAD_COUNTS) for (const long grain : GRAINS) {
    ThreadPool pool(threads);
    std::vector<float> actual(static_cast<size_t>(vocab_size), -999.0f);
    unembed_parallel(pool, x.data(), tok_emb.data(), actual.data(), vocab_size, d_model, grain);
    EXPECT_TRUE(sameBits(actual, expected));
  }
}

TEST(attention_parallel_is_bit_identical_to_sequential) {
  // {heads, head_dim, capacity, first_query_position, num_queries, window}: prefill, a chunk in the middle of
  // the cache, decode (one query), a sliding window, one head (fewer items than threads), one query and one head.
  const int shapes[][6] = {{4, 8, 40, 0, 33, 0}, {4, 8, 40, 10, 17, 0}, {4, 8, 40, 39, 1, 0},
                           {4, 8, 40, 0, 33, 5},  {1, 16, 12, 0, 12, 0},  {1, 4, 3, 2, 1, 0},
                           {16, 4, 20, 0, 20, 7}, {3, 5, 9, 4, 5, 0}};
  for (const auto& shape : shapes) {
    const int heads = shape[0], head_dim = shape[1], capacity = shape[2], first = shape[3], queries = shape[4],
              window = shape[5];
    const int d_model = heads * head_dim;
    const std::vector<float> q = randomValues(static_cast<size_t>(queries) * d_model, 21);
    const std::vector<float> keys = randomValues(static_cast<size_t>(heads) * capacity * head_dim, 22);
    const std::vector<float> values = randomValues(static_cast<size_t>(heads) * capacity * head_dim, 23);
    const size_t scores_per_strip = static_cast<size_t>(first + queries);
    std::vector<float> expected(static_cast<size_t>(queries) * d_model);
    std::vector<float> scores(scores_per_strip);
    attention_sequential(q.data(), keys.data(), values.data(), expected.data(), scores.data(), queries, first, capacity,
                         heads, head_dim, window);
    for (size_t threads : THREAD_COUNTS) {
      ThreadPool pool(threads);
      std::vector<float> actual(expected.size(), -999.0f);
      std::vector<float> strip_scores(scores_per_strip * threads);  // one scratch row per strip
      attention_parallel(pool, q.data(), keys.data(), values.data(), actual.data(), strip_scores.data(), queries,
                         first, capacity, heads, head_dim, window);
      EXPECT_TRUE(sameBits(actual, expected));
    }
  }
}

TEST(linear_parallel_writes_nothing_outside_its_output) {
  // Guard values around y catch a strip that writes past its slice.
  const int rows = 3, in = 5, out = 7;
  const std::vector<float> x = randomValues(static_cast<size_t>(rows) * in, 11);
  const std::vector<float> weight = randomValues(static_cast<size_t>(in) * out, 12);
  ThreadPool pool(4);
  std::vector<float> padded(static_cast<size_t>(rows) * out + 2, 123.0f);
  linear_parallel(pool, x.data(), weight.data(), nullptr, padded.data() + 1, rows, in, out);
  EXPECT_EQ(padded.front(), 123.0f);
  EXPECT_EQ(padded.back(), 123.0f);
}

int main() { return RUN_ALL_TESTS(); }
