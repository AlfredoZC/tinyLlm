// Every operation of the CPU engine against numbers computed by hand, including the edge cases
// (start of the sequence, decode with history, sliding window, cache larger than the sequence).

#include <cmath>
#include <cstdint>
#include <vector>

#include "model/cpu_ops.h"
#include "test_framework.h"

using namespace tinyllm;

namespace {

constexpr float TOLERANCE = 1e-5f;
constexpr float LN3 = 1.0986123f;  // exp(LN3) = 3: scores [0, ln 3] give probabilities [1/4, 3/4]

void expectArrayNear(const std::vector<float>& actual, const std::vector<float>& expected, float tolerance) {
  EXPECT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size() && i < expected.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], tolerance);
  }
}

}  // namespace

// ---- embedding ----

TEST(embedding_adds_token_row_and_position_row) {
  const std::vector<float> tok_emb = {0, 10, 1, 11, 2, 12, 3, 13};  // 4 tokens, d_model 2
  const std::vector<float> pos_emb = {100, 200, 101, 201, 102, 202};  // 3 positions
  const uint16_t tokens[2] = {3, 1};
  std::vector<float> x(4, -1.0f);
  embedding_lookup_sequential(tok_emb.data(), pos_emb.data(), tokens, 2, 1, 2, x.data());
  // token 3 at position 1, token 1 at position 2
  expectArrayNear(x, {3 + 101, 13 + 201, 1 + 102, 11 + 202}, 0.0f);
}

// ---- layer norm ----

TEST(layer_norm_matches_hand_computation) {
  // row [1 2 0 3]: mean 1.5, biased variance 1.25, std 1.118034
  const std::vector<float> x = {1, 2, 0, 3};
  const std::vector<float> gamma(4, 2.0f);
  const std::vector<float> beta(4, 1.0f);
  std::vector<float> y(4);
  layer_norm_sequential(x.data(), gamma.data(), beta.data(), y.data(), 1, 4, 0.0f);
  expectArrayNear(y, {0.1055728f, 1.8944272f, -1.6832816f, 3.6832816f}, TOLERANCE);
}

TEST(layer_norm_of_a_constant_row_is_beta_and_not_nan) {
  const std::vector<float> x = {5, 5, 5, 5, 1, 2, 0, 3};
  const std::vector<float> gamma(4, 1.0f);
  const std::vector<float> beta(4, 0.5f);
  std::vector<float> y(8);
  layer_norm_sequential(x.data(), gamma.data(), beta.data(), y.data(), 2, 4, 1e-5f);
  expectArrayNear({y.begin(), y.begin() + 4}, {0.5f, 0.5f, 0.5f, 0.5f}, 0.0f);
  // the second row is normalized on its own, not with the statistics of the first
  EXPECT_NEAR(y[4], 0.5f + (1.0f - 1.5f) / std::sqrt(1.25f + 1e-5f), TOLERANCE);
}

TEST(layer_norm_epsilon_matters_when_the_variance_is_tiny) {
  // The row [0, 0.002] has mean 0.001 and variance 1e-6, the same size as eps, so the result
  // depends on eps: y = +-0.001 / sqrt(1e-6 + eps).
  const std::vector<float> x = {0.0f, 0.002f};
  const std::vector<float> gamma = {1, 1};
  const std::vector<float> beta = {0, 0};
  std::vector<float> y(2);
  layer_norm_sequential(x.data(), gamma.data(), beta.data(), y.data(), 1, 2, 1e-5f);
  expectArrayNear(y, {-0.3015113f, 0.3015113f}, 1e-5f);  // 0.001 / sqrt(1.1e-5)
  layer_norm_sequential(x.data(), gamma.data(), beta.data(), y.data(), 1, 2, 1e-12f);
  expectArrayNear(y, {-0.9999995f, 0.9999995f}, 1e-5f);  // eps almost gone
  layer_norm_sequential(x.data(), gamma.data(), beta.data(), y.data(), 1, 2, 0.0f);
  expectArrayNear(y, {-1.0f, 1.0f}, 1e-4f);
}

TEST(layer_norm_in_place_equals_out_of_place) {
  std::vector<float> x = {1, 2, 0, 3, 4, 4, 9, 1};
  const std::vector<float> gamma = {1, 2, 3, 4};
  const std::vector<float> beta = {0, 1, 0, 1};
  std::vector<float> expected(8);
  layer_norm_sequential(x.data(), gamma.data(), beta.data(), expected.data(), 2, 4, 1e-5f);
  layer_norm_sequential(x.data(), gamma.data(), beta.data(), x.data(), 2, 4, 1e-5f);
  expectArrayNear(x, expected, 0.0f);
}

// ---- matrix products ----

TEST(matmul_matches_hand_computation) {
  const std::vector<float> A = {1, 2, 3, 4, 5, 6};  // 2 x 3
  const std::vector<float> B = {1, 0, 0, 1, 1, 1};  // 3 x 2
  std::vector<float> C(4);
  matmul_sequential(A.data(), B.data(), C.data(), 2, 3, 2);
  expectArrayNear(C, {4, 5, 10, 11}, 0.0f);
}

TEST(matvec_matches_hand_computation) {
  const std::vector<float> B = {1, 2, 3, 4, 5, 6};  // 2 x 3
  const std::vector<float> c = {1, 0, 2};
  std::vector<float> a(2);
  matvec_sequential(B.data(), c.data(), a.data(), 2, 3);
  expectArrayNear(a, {7, 16}, 0.0f);
}

TEST(linear_uses_the_weight_as_out_by_in_and_adds_the_bias) {
  const std::vector<float> x = {1, 2, 3, 4, 5, 6};       // 2 rows, 3 inputs
  const std::vector<float> weight = {1, 0, 1, 0, 1, 1};  // 2 outputs x 3 inputs
  const std::vector<float> bias = {10, 20};
  std::vector<float> y(4);
  linear_sequential(x.data(), weight.data(), bias.data(), y.data(), 2, 3, 2);
  expectArrayNear(y, {14, 25, 20, 31}, 0.0f);

  linear_sequential(x.data(), weight.data(), nullptr, y.data(), 2, 3, 2);
  expectArrayNear(y, {4, 5, 10, 11}, 0.0f);
}

TEST(linear_vector_equals_a_row_of_linear) {
  const std::vector<float> x = {4, 5, 6};
  const std::vector<float> weight = {1, 0, 1, 0, 1, 1};
  const std::vector<float> bias = {10, 20};
  std::vector<float> y(2);
  linear_vector_sequential(x.data(), weight.data(), bias.data(), y.data(), 3, 2);
  expectArrayNear(y, {20, 31}, 0.0f);
}

TEST(unembed_is_a_dot_product_with_every_embedding_row) {
  const std::vector<float> tok_emb = {1, 0, 0, 1, 1, 1};  // 3 tokens, d_model 2
  const std::vector<float> x = {2, 3};
  std::vector<float> logits(3);
  unembed_sequential(x.data(), tok_emb.data(), logits.data(), 3, 2);
  expectArrayNear(logits, {2, 3, 5}, 0.0f);
}

// ---- causal convolution ----

namespace {

// width 3, two channels, four tokens (shared by the convolution tests)
const std::vector<float> CONV_X = {1, 10, 2, 20, 3, 30, 4, 40};
const std::vector<float> CONV_WEIGHT = {1, 2, 3, 0.5f, 0, 1};  // channel 0: [1 2 3], channel 1: [0.5 0 1]
const std::vector<float> CONV_BIAS = {0.1f, -1};

}  // namespace

TEST(conv_from_the_start_of_the_sequence_pads_with_zeros) {
  std::vector<float> y(8);
  causal_conv1d_sequential(CONV_X.data(), CONV_WEIGHT.data(), CONV_BIAS.data(), nullptr, y.data(), 4, 2, 3);
  expectArrayNear(y, {3.1f, 9, 8.1f, 19, 14.1f, 34, 20.1f, 49}, TOLERANCE);
}

TEST(conv_uses_the_history_before_the_first_token) {
  const std::vector<float> history = {7, 70, 8, 80};  // oldest first
  std::vector<float> y(4);
  causal_conv1d_sequential(CONV_X.data(), CONV_WEIGHT.data(), CONV_BIAS.data(), history.data(), y.data(), 2, 2, 3);
  expectArrayNear(y, {26.1f, 44, 16.1f, 59}, TOLERANCE);
}

TEST(conv_history_keeps_the_last_rows_for_each_sequence_length) {
  // more tokens than the history holds: the last two rows of x
  std::vector<float> history = {0, 0, 0, 0};
  conv_history_update_sequential(CONV_X.data(), history.data(), 4, 2, 3);
  expectArrayNear(history, {3, 30, 4, 40}, 0.0f);

  // one token: shifts the history and appends the token
  history = {7, 70, 8, 80};
  conv_history_update_sequential(CONV_X.data(), history.data(), 1, 2, 3);
  expectArrayNear(history, {8, 80, 1, 10}, 0.0f);

  // exactly conv_width - 1 tokens: the history is replaced by them
  history = {7, 70, 8, 80};
  conv_history_update_sequential(CONV_X.data(), history.data(), 2, 2, 3);
  expectArrayNear(history, {1, 10, 2, 20}, 0.0f);
}

TEST(conv_in_two_chunks_equals_conv_in_one_pass) {
  std::vector<float> whole(8);
  causal_conv1d_sequential(CONV_X.data(), CONV_WEIGHT.data(), CONV_BIAS.data(), nullptr, whole.data(), 4, 2, 3);

  std::vector<float> history(4, 0.0f);
  std::vector<float> first(4);
  std::vector<float> second(4);
  causal_conv1d_sequential(CONV_X.data(), CONV_WEIGHT.data(), CONV_BIAS.data(), history.data(), first.data(), 2, 2, 3);
  conv_history_update_sequential(CONV_X.data(), history.data(), 2, 2, 3);
  causal_conv1d_sequential(CONV_X.data() + 4, CONV_WEIGHT.data(), CONV_BIAS.data(), history.data(), second.data(), 2, 2, 3);
  expectArrayNear(first, {whole.begin(), whole.begin() + 4}, 0.0f);
  expectArrayNear(second, {whole.begin() + 4, whole.end()}, 0.0f);
}

TEST(conv_one_token_at_a_time_equals_conv_in_one_pass) {
  std::vector<float> whole(8);
  causal_conv1d_sequential(CONV_X.data(), CONV_WEIGHT.data(), CONV_BIAS.data(), nullptr, whole.data(), 4, 2, 3);

  std::vector<float> history(4, 0.0f);
  std::vector<float> step(2);
  for (int t = 0; t < 4; ++t) {
    causal_conv1d_sequential(CONV_X.data() + 2 * t, CONV_WEIGHT.data(), CONV_BIAS.data(), history.data(), step.data(), 1, 2, 3);
    conv_history_update_sequential(CONV_X.data() + 2 * t, history.data(), 1, 2, 3);
    EXPECT_NEAR(step[0], whole[2 * t], 0.0f);
    EXPECT_NEAR(step[1], whole[2 * t + 1], 0.0f);
  }
}

TEST(conv_of_width_one_is_a_per_channel_scale_and_has_no_history) {
  const std::vector<float> weight = {2, 3};
  const std::vector<float> bias = {1, 0};
  std::vector<float> y(4);
  causal_conv1d_sequential(CONV_X.data(), weight.data(), bias.data(), nullptr, y.data(), 2, 2, 1);
  expectArrayNear(y, {3, 30, 5, 60}, 0.0f);
  conv_history_update_sequential(CONV_X.data(), nullptr, 2, 2, 1);  // must not touch the null history
}

// ---- GELU and residual ----

TEST(gelu_is_the_exact_erf_form) {
  const std::vector<float> x = {0, 1, -1, 2, 0.5f, -3, 10, -10};
  std::vector<float> y(x.size());
  gelu_sequential(x.data(), y.data(), static_cast<int>(x.size()));
  // The tanh approximation gives 0.841192 at x = 1: a tolerance of 1e-6 tells the two forms apart.
  expectArrayNear(y, {0, 0.8413447f, -0.1586553f, 1.9544997f, 0.3457312f, -0.0040497f, 10, 0}, 1e-6f);
}

TEST(residual_add_accumulates_into_the_first_array) {
  std::vector<float> x = {1, 2, 3};
  const std::vector<float> y = {10, 20, 30};
  residual_add_sequential(x.data(), y.data(), 3);
  expectArrayNear(x, {11, 22, 33}, 0.0f);
}

// ---- argmax ----

TEST(argmax_returns_the_first_index_of_the_maximum) {
  const std::vector<float> tie = {1, 5, 5, 2};
  EXPECT_EQ(argmax_sequential(tie.data(), 4), 1);
  const std::vector<float> negatives = {-3, -1, -2};
  EXPECT_EQ(argmax_sequential(negatives.data(), 3), 1);
  const std::vector<float> single = {-7};
  EXPECT_EQ(argmax_sequential(single.data(), 1), 0);
}

// ---- splitting qkv into q and the cache ----

TEST(split_qkv_writes_q_and_places_k_and_v_by_head_and_position) {
  // 2 heads of 2 numbers, 2 tokens stored from position 1, cache capacity 3.
  // Row t of qkv: column c holds 100 * t + c (q = columns 0-3, k = 4-7, v = 8-11).
  std::vector<float> qkv(24);
  for (int t = 0; t < 2; ++t) {
    for (int c = 0; c < 12; ++c) {
      qkv[t * 12 + c] = static_cast<float>(100 * t + c);
    }
  }
  std::vector<float> q(8, -1.0f);
  std::vector<float> k_cache(12, -1.0f);  // [2 heads][3 positions][2]
  std::vector<float> v_cache(12, -1.0f);
  split_qkv_sequential(qkv.data(), q.data(), k_cache.data(), v_cache.data(), 2, 1, 3, 2, 2);
  expectArrayNear(q, {0, 1, 2, 3, 100, 101, 102, 103}, 0.0f);
  // head 0 keeps k columns 4-5, head 1 keeps 6-7; position 0 is untouched
  expectArrayNear(k_cache, {-1, -1, 4, 5, 104, 105, -1, -1, 6, 7, 106, 107}, 0.0f);
  expectArrayNear(v_cache, {-1, -1, 8, 9, 108, 109, -1, -1, 10, 11, 110, 111}, 0.0f);
}

// ---- attention ----

TEST(attention_with_equal_scores_averages_the_visible_values) {
  // 1 head, head_dim 1: all scores 0, so each row averages the values it can see.
  const std::vector<float> q = {0, 0, 0};
  const std::vector<float> k = {5, 6, 7};
  const std::vector<float> v = {3, 6, 9};
  std::vector<float> out(3);
  std::vector<float> scores(3);

  attention_sequential(q.data(), k.data(), v.data(), out.data(), scores.data(), 3, 0, 3, 1, 1, 0);
  expectArrayNear(out, {3, 4.5f, 6}, TOLERANCE);

  // window 2: the last two tokens only (itself and the previous one)
  attention_sequential(q.data(), k.data(), v.data(), out.data(), scores.data(), 3, 0, 3, 1, 1, 2);
  expectArrayNear(out, {3, 4.5f, 7.5f}, TOLERANCE);

  // window 1: each token sees only itself
  attention_sequential(q.data(), k.data(), v.data(), out.data(), scores.data(), 3, 0, 3, 1, 1, 1);
  expectArrayNear(out, {3, 6, 9}, TOLERANCE);

  // a window longer than the sequence changes nothing
  attention_sequential(q.data(), k.data(), v.data(), out.data(), scores.data(), 3, 0, 3, 1, 1, 10);
  expectArrayNear(out, {3, 4.5f, 6}, TOLERANCE);
}

TEST(attention_softmax_weights_follow_the_scores) {
  // Row 1: scores [0, ln 3] -> probabilities [1/4, 3/4] -> 0.25 * 4 + 0.75 * 8 = 7.
  const std::vector<float> q = {0, LN3, 0};
  const std::vector<float> k = {0, 1, 0};
  const std::vector<float> v = {4, 8, 100};
  std::vector<float> out(3);
  std::vector<float> scores(3);
  attention_sequential(q.data(), k.data(), v.data(), out.data(), scores.data(), 3, 0, 3, 1, 1, 0);
  // row 0 sees only itself, row 2 has all-zero scores (q = 0) and averages 4, 8, 100
  expectArrayNear(out, {4, 7, 112.0f / 3.0f}, 1e-4f);
}

TEST(attention_scales_the_scores_by_one_over_sqrt_head_dim) {
  // head_dim 4: scale 0.5. Row 1: q.k1 = 2 ln 3, scaled = ln 3 -> [1/4, 3/4].
  const std::vector<float> q = {0, 0, 0, 0, 2 * LN3, 0, 0, 0};
  const std::vector<float> k = {0, 0, 0, 0, 1, 0, 0, 0};
  const std::vector<float> v = {4, 1, 0, 0, 8, 2, 0, 0};
  std::vector<float> out(8);
  std::vector<float> scores(2);
  attention_sequential(q.data(), k.data(), v.data(), out.data(), scores.data(), 2, 0, 2, 1, 4, 0);
  expectArrayNear(out, {4, 1, 0, 0, 7, 1.75f, 0, 0}, 1e-4f);
}

TEST(attention_keeps_heads_apart_and_ignores_unused_cache_positions) {
  // 2 heads of 1 number, 2 tokens, cache capacity 3 with junk in position 2.
  const std::vector<float> q = {0, 0, LN3, 0};  // token 1, head 0 asks with ln 3
  const std::vector<float> k_cache = {0, 1, 999, 0, 1, 999};
  const std::vector<float> v_cache = {4, 8, 999, 10, 20, 999};
  std::vector<float> out(4);
  std::vector<float> scores(2);
  attention_sequential(q.data(), k_cache.data(), v_cache.data(), out.data(), scores.data(), 2, 0, 3, 2, 1, 0);
  // head 0: token 0 -> 4, token 1 -> 7; head 1 has q = 0: token 0 -> 10, token 1 -> mean(10, 20) = 15
  expectArrayNear(out, {4, 10, 7, 15}, 1e-4f);
}

TEST(attention_of_one_new_token_reads_the_cache_like_the_last_row) {
  // Decode: one query at position 2 over three cached positions, cache capacity 5.
  const std::vector<float> k = {5, 6, 7, 999, 999};
  const std::vector<float> v = {3, 6, 9, 999, 999};
  const std::vector<float> q = {0};
  std::vector<float> out(1);
  std::vector<float> scores(3);
  attention_sequential(q.data(), k.data(), v.data(), out.data(), scores.data(), 1, 2, 5, 1, 1, 0);
  EXPECT_NEAR(out[0], 6.0f, TOLERANCE);
  // with window 2 the oldest token is out: mean(6, 9)
  attention_sequential(q.data(), k.data(), v.data(), out.data(), scores.data(), 1, 2, 5, 1, 1, 2);
  EXPECT_NEAR(out[0], 7.5f, TOLERANCE);
}

TEST(attention_scores_far_apart_do_not_overflow) {
  // exp(1000) overflows a float; subtracting the row maximum first keeps the result finite.
  const std::vector<float> q = {1000, 1000};
  const std::vector<float> k = {1, 0.5f};
  const std::vector<float> v = {2, 4};
  std::vector<float> out(2);
  std::vector<float> scores(2);
  attention_sequential(q.data(), k.data(), v.data(), out.data(), scores.data(), 2, 0, 2, 1, 1, 0);
  EXPECT_NEAR(out[0], 2.0f, TOLERANCE);
  EXPECT_NEAR(out[1], 2.0f, TOLERANCE);  // scores [1000, 500]: all the weight on token 0
}

namespace {

// The first version of attention_sequential, kept as it was: exp computed twice and the P * V
// product with the output component as the outer loop. The current version reorders the loops
// and computes exp once; every output component still adds the same terms in the same order, so
// the results must be bit for bit the same.
void attention_first_version(const float* q, const float* k_cache, const float* v_cache, float* out,
                             float* scores, int num_queries, int first_query_position, int cache_capacity,
                             int num_heads, int head_dim, int window) {
  const int d_model = num_heads * head_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  for (int row = 0; row < num_queries; ++row) {
    const int position = first_query_position + row;
    const int first_key = window > 0 && position - window + 1 > 0 ? position - window + 1 : 0;
    for (int head = 0; head < num_heads; ++head) {
      const float* query = &q[row * d_model + head * head_dim];
      const float* keys = &k_cache[head * cache_capacity * head_dim];
      const float* values = &v_cache[head * cache_capacity * head_dim];
      float max_score = -INFINITY;
      for (int col = first_key; col <= position; ++col) {
        float dot = 0.0f;
        for (int k = 0; k < head_dim; ++k) {
          dot += query[k] * keys[col * head_dim + k];
        }
        scores[col] = scale * dot;
        max_score = std::fmax(max_score, scores[col]);
      }
      float denominator = 0.0f;
      for (int col = first_key; col <= position; ++col) {
        denominator += std::exp(scores[col] - max_score);
      }
      for (int col = first_key; col <= position; ++col) {
        scores[col] = std::exp(scores[col] - max_score) / denominator;
      }
      for (int i = 0; i < head_dim; ++i) {
        float value = 0.0f;
        for (int col = first_key; col <= position; ++col) {
          value += scores[col] * values[col * head_dim + i];
        }
        out[row * d_model + head * head_dim + i] = value;
      }
    }
  }
}

// Small deterministic generator in [-range, range].
class RandomFloats {
 public:
  explicit RandomFloats(uint32_t seed) : state_(seed) {}
  float next(float range) {
    state_ = state_ * 1664525u + 1013904223u;
    return (static_cast<float>(state_ >> 8) / static_cast<float>(1u << 24) * 2.0f - 1.0f) * range;
  }

 private:
  uint32_t state_;
};

void expectAttentionIdenticalToFirstVersion(int num_queries, int first_query_position, int num_heads, int head_dim,
                                            int window, float range) {
  const int capacity = first_query_position + num_queries + 3;  // unused tail in the cache
  const int d_model = num_heads * head_dim;
  RandomFloats random(static_cast<uint32_t>(num_queries * 131 + first_query_position * 7 + window));
  std::vector<float> q(static_cast<size_t>(num_queries * d_model));
  std::vector<float> k_cache(static_cast<size_t>(num_heads * capacity * head_dim));
  std::vector<float> v_cache(k_cache.size());
  for (float& value : q) value = random.next(range);
  for (float& value : k_cache) value = random.next(range);
  for (float& value : v_cache) value = random.next(range);
  std::vector<float> expected(q.size());
  std::vector<float> actual(q.size());
  std::vector<float> scores(static_cast<size_t>(capacity));
  attention_first_version(q.data(), k_cache.data(), v_cache.data(), expected.data(), scores.data(), num_queries,
                          first_query_position, capacity, num_heads, head_dim, window);
  attention_sequential(q.data(), k_cache.data(), v_cache.data(), actual.data(), scores.data(), num_queries,
                       first_query_position, capacity, num_heads, head_dim, window);
  bool identical = true;
  for (size_t i = 0; i < actual.size(); ++i) {
    identical = identical && actual[i] == expected[i];
  }
  EXPECT_TRUE(identical);
}

}  // namespace

TEST(attention_gives_exactly_the_same_numbers_as_its_first_version) {
  expectAttentionIdenticalToFirstVersion(/*num_queries=*/17, /*first_query_position=*/0, 4, 16, 0, 1.5f);   // prefill
  expectAttentionIdenticalToFirstVersion(17, 0, 4, 16, 5, 1.5f);                                            // prefill, window
  expectAttentionIdenticalToFirstVersion(1, 40, 3, 8, 0, 1.5f);                                             // decode
  expectAttentionIdenticalToFirstVersion(1, 40, 3, 8, 16, 1.5f);                                            // decode, window
  expectAttentionIdenticalToFirstVersion(6, 25, 2, 5, 0, 4.0f);                                             // chunk after a cache, spread-out scores
}

int main() {
  return RUN_ALL_TESTS();
}
