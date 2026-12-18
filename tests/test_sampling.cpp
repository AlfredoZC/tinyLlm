#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "model/cpu_ops.h"
#include "sampling/sampler.h"
#include "test_framework.h"

using namespace tinyllm;

namespace {

constexpr float TOLERANCE = 1e-6f;
constexpr int DRAWS = 100000;
// Standard deviation of a frequency over 100000 draws is at most 0.0016, so 0.01 is more than six deviations:
// the seeds below are fixed, so the result never changes, and a wrong probability (by 0.02 or more) fails.
constexpr double FREQUENCY_TOLERANCE = 0.01;

// Logits whose softmax is {0.5, 0.25, 0.125, 0.125}: log of the weights 4, 2, 1, 1.
std::vector<float> logitsHalfQuarterEighthEighth() {
  return {std::log(4.0f), std::log(2.0f), 0.0f, 0.0f};
}

// Logits whose softmax is {0.5, 0.3, 0.15, 0.05}.
std::vector<float> logitsHalfThreeTenthsFifteenFive() {
  return {std::log(0.5f), std::log(0.3f), std::log(0.15f), std::log(0.05f)};
}

SamplingParams makeParams(float temperature, int topK, float topP, uint32_t seed) {
  SamplingParams params;
  params.temperature = temperature;
  params.topK = topK;
  params.topP = topP;
  params.seed = seed;
  return params;
}

// Frequency of every token over `draws` samples of the same row.
std::vector<double> frequencies(Sampler& sampler, const std::vector<float>& logits, int draws) {
  const int vocab = static_cast<int>(logits.size());
  std::vector<double> counts(vocab, 0.0);
  for (int i = 0; i < draws; ++i) {
    counts[sampler.sample(logits.data(), vocab)] += 1.0;
  }
  for (double& count : counts) {
    count /= draws;
  }
  return counts;
}

void expectFrequencies(const std::vector<double>& actual, const std::vector<double>& expected) {
  EXPECT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size() && i < actual.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], FREQUENCY_TOLERANCE);
  }
}

std::vector<int> drawSequence(Sampler& sampler, const std::vector<float>& logits, int draws) {
  std::vector<int> tokens;
  for (int i = 0; i < draws; ++i) {
    tokens.push_back(sampler.sample(logits.data(), static_cast<int>(logits.size())));
  }
  return tokens;
}

}  // namespace

// Building blocks, one hand-computed case each.

TEST(max_and_sum_of_a_small_row) {
  const std::vector<float> row = {3, -1, 7, 0, 7};
  EXPECT_NEAR(max_sequential(row.data(), 5), 7.0f, TOLERANCE);
  EXPECT_NEAR(sum_sequential(row.data(), 5), 16.0f, TOLERANCE);
  const std::vector<float> negative = {-5, -2, -9};
  EXPECT_NEAR(max_sequential(negative.data(), 3), -2.0f, TOLERANCE);
  EXPECT_NEAR(sum_sequential(row.data(), 0), 0.0f, TOLERANCE);
}

TEST(temperature_divides_every_logit) {
  std::vector<float> row = {4, -2, 0, 1};
  apply_temperature_sequential(row.data(), 4, 2.0f);
  EXPECT_NEAR(row[0], 2.0f, TOLERANCE);
  EXPECT_NEAR(row[1], -1.0f, TOLERANCE);
  EXPECT_NEAR(row[2], 0.0f, TOLERANCE);
  EXPECT_NEAR(row[3], 0.5f, TOLERANCE);
}

TEST(softmax_of_a_small_row_matches_hand_computation) {
  // exp(0) = 1, exp(ln 2) = 2, exp(ln 4) = 4, exp(0) = 1: probabilities 1/8, 2/8, 4/8, 1/8.
  const std::vector<float> logits = {0.0f, std::log(2.0f), std::log(4.0f), 0.0f};
  std::vector<float> probs(4);
  softmax_sequential(logits.data(), probs.data(), 4);
  EXPECT_NEAR(probs[0], 0.125f, TOLERANCE);
  EXPECT_NEAR(probs[1], 0.25f, TOLERANCE);
  EXPECT_NEAR(probs[2], 0.5f, TOLERANCE);
  EXPECT_NEAR(probs[3], 0.125f, TOLERANCE);
}

TEST(softmax_does_not_overflow_and_ignores_a_shift) {
  // exp(1000) overflows a float; subtracting the maximum first keeps the result finite.
  const std::vector<float> huge = {1000.0f, 1000.0f, 0.0f};
  std::vector<float> probs(3);
  softmax_sequential(huge.data(), probs.data(), 3);
  EXPECT_NEAR(probs[0], 0.5f, TOLERANCE);
  EXPECT_NEAR(probs[1], 0.5f, TOLERANCE);
  EXPECT_NEAR(probs[2], 0.0f, TOLERANCE);

  const std::vector<float> low = {-1000.0f, -999.0f};
  std::vector<float> shifted(2);
  softmax_sequential(low.data(), shifted.data(), 2);
  EXPECT_NEAR(shifted[0], 1.0f / (1.0f + std::exp(1.0f)), TOLERANCE);
  EXPECT_NEAR(shifted[1], std::exp(1.0f) / (1.0f + std::exp(1.0f)), TOLERANCE);
}

TEST(softmax_can_work_in_place) {
  std::vector<float> row = {0.0f, std::log(3.0f)};
  softmax_sequential(row.data(), row.data(), 2);
  EXPECT_NEAR(row[0], 0.25f, TOLERANCE);
  EXPECT_NEAR(row[1], 0.75f, TOLERANCE);
}

TEST(merge_takes_from_the_first_run_on_equal_probabilities) {
  // A = (0.5 id 0, 0.2 id 1), B = (0.5 id 2, 0.1 id 3): the two 0.5 keep A first.
  const std::vector<float> probsA = {0.5f, 0.2f};
  const std::vector<int> idsA = {0, 1};
  const std::vector<float> probsB = {0.5f, 0.1f};
  const std::vector<int> idsB = {2, 3};
  std::vector<float> probsC(4);
  std::vector<int> idsC(4);
  merge_sequential(probsA.data(), idsA.data(), 2, probsB.data(), idsB.data(), 2, probsC.data(), idsC.data());
  const std::vector<int> expectedIds = {0, 2, 1, 3};
  const std::vector<float> expectedProbs = {0.5f, 0.5f, 0.2f, 0.1f};
  EXPECT_TRUE(idsC == expectedIds);
  EXPECT_TRUE(probsC == expectedProbs);
}

TEST(sort_orders_descending_and_breaks_ties_by_smaller_id) {
  const std::vector<float> probs = {0.1f, 0.4f, 0.1f, 0.3f, 0.1f};
  std::vector<float> sorted(5), scratchProbs(5);
  std::vector<int> order(5), scratchIds(5);
  sort_by_probability_sequential(probs.data(), 5, sorted.data(), order.data(), scratchProbs.data(), scratchIds.data());
  const std::vector<int> expectedOrder = {1, 3, 0, 2, 4};
  const std::vector<float> expectedSorted = {0.4f, 0.3f, 0.1f, 0.1f, 0.1f};
  EXPECT_TRUE(order == expectedOrder);
  EXPECT_TRUE(sorted == expectedSorted);
}

TEST(sort_matches_stable_sort_for_many_sizes_with_many_ties) {
  std::mt19937 rng(5);
  for (const int count : {1, 2, 3, 7, 8, 9, 64, 100, 1000, 1024}) {
    // Only 5 different values, so almost every element has ties.
    std::vector<float> probs(count);
    for (float& p : probs) {
      p = static_cast<float>(rng() % 5) / 10.0f;
    }
    std::vector<int> expected(count);
    std::iota(expected.begin(), expected.end(), 0);
    std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return probs[a] > probs[b]; });

    std::vector<float> sorted(count), scratchProbs(count);
    std::vector<int> order(count), scratchIds(count);
    sort_by_probability_sequential(probs.data(), count, sorted.data(), order.data(), scratchProbs.data(),
                                   scratchIds.data());
    EXPECT_TRUE(order == expected);
    for (int i = 0; i < count; ++i) {
      EXPECT_EQ(sorted[i], probs[order[i]]);
    }
  }
}

TEST(scans_accumulate_with_and_without_the_current_element) {
  const std::vector<float> values = {3, 1, 7, 0};
  std::vector<float> inclusive(4), exclusive(4);
  inclusive_scan_sequential(values.data(), inclusive.data(), 4);
  exclusive_scan_sequential(values.data(), exclusive.data(), 4);
  const std::vector<float> expectedInclusive = {3, 4, 11, 11};
  const std::vector<float> expectedExclusive = {0, 3, 4, 11};
  EXPECT_TRUE(inclusive == expectedInclusive);
  EXPECT_TRUE(exclusive == expectedExclusive);
}

TEST(top_k_filter_zeroes_everything_after_position_k) {
  std::vector<float> row = {0.4f, 0.3f, 0.2f, 0.1f};
  top_k_filter_sequential(row.data(), 4, 2);
  const std::vector<float> expected = {0.4f, 0.3f, 0.0f, 0.0f};
  EXPECT_TRUE(row == expected);
}

TEST(top_k_filter_is_disabled_by_zero_or_by_k_at_least_the_vocabulary) {
  const std::vector<float> original = {0.4f, 0.3f, 0.2f, 0.1f};
  for (const int k : {0, 4, 5, 1000, -1}) {
    std::vector<float> row = original;
    top_k_filter_sequential(row.data(), 4, k);
    EXPECT_TRUE(row == original);
  }
  std::vector<float> one = original;
  top_k_filter_sequential(one.data(), 4, 1);
  EXPECT_NEAR(one[0], 0.4f, TOLERANCE);
  EXPECT_NEAR(one[1], 0.0f, TOLERANCE);
}

TEST(renormalize_makes_the_row_add_up_to_one) {
  std::vector<float> row = {0.4f, 0.3f, 0.0f, 0.0f};
  renormalize_sequential(row.data(), 4);
  EXPECT_NEAR(row[0], 4.0f / 7.0f, TOLERANCE);
  EXPECT_NEAR(row[1], 3.0f / 7.0f, TOLERANCE);
  EXPECT_NEAR(row[2], 0.0f, TOLERANCE);
}

TEST(top_p_filter_keeps_tokens_while_the_probability_before_them_is_below_p) {
  // sorted {0.5, 0.25, 0.125, 0.125}; probability before each position {0, 0.5, 0.75, 0.875} (exact in binary).
  const std::vector<float> original = {0.5f, 0.25f, 0.125f, 0.125f};
  const std::vector<float> before = {0.0f, 0.5f, 0.75f, 0.875f};
  const struct {
    float topP;
    int kept;
  } cases[] = {
      {0.6f, 2},    // 0.5 < 0.6 keeps position 1; 0.75 >= 0.6 drops position 2
      {0.5f, 1},    // 0.5 is not < 0.5: the first token already reaches p
      {0.75f, 2},   // 0.75 is not < 0.75
      {0.8f, 3},    // the token that crosses p is kept
      {0.9f, 4},
      {0.0f, 1},    // position 0 always stays
      {1e-9f, 1},
  };
  for (const auto& c : cases) {
    std::vector<float> row = original;
    top_p_filter_sequential(row.data(), before.data(), 4, c.topP);
    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(row[i], i < c.kept ? original[i] : 0.0f);
    }
  }
}

TEST(top_p_filter_is_disabled_by_p_at_least_one) {
  const std::vector<float> original = {0.5f, 0.25f, 0.125f, 0.125f};
  const std::vector<float> before = {0.0f, 0.5f, 0.75f, 0.875f};
  for (const float p : {1.0f, 1.5f}) {
    std::vector<float> row = original;
    top_p_filter_sequential(row.data(), before.data(), 4, p);
    EXPECT_TRUE(row == original);
  }
}

TEST(draw_picks_the_slice_of_the_scan_that_contains_the_point) {
  const std::vector<float> cumulative = {0.5f, 0.75f, 0.875f, 1.0f};  // weights 0.5, 0.25, 0.125, 0.125
  EXPECT_EQ(draw_from_cumulative_sequential(cumulative.data(), 4, 0.0f), 0);
  EXPECT_EQ(draw_from_cumulative_sequential(cumulative.data(), 4, 0.49f), 0);
  EXPECT_EQ(draw_from_cumulative_sequential(cumulative.data(), 4, 0.5f), 1);  // the slice of 0 is [0, 0.5)
  EXPECT_EQ(draw_from_cumulative_sequential(cumulative.data(), 4, 0.74f), 1);
  EXPECT_EQ(draw_from_cumulative_sequential(cumulative.data(), 4, 0.75f), 2);
  EXPECT_EQ(draw_from_cumulative_sequential(cumulative.data(), 4, 0.875f), 3);
  EXPECT_EQ(draw_from_cumulative_sequential(cumulative.data(), 4, uniform_from_random_bits(0xFFFFFFFFu)), 3);
}

TEST(draw_scales_the_point_by_the_total_so_weights_need_not_add_up_to_one) {
  const std::vector<float> cumulative = {2.0f, 4.0f};  // weights 2, 2
  EXPECT_EQ(draw_from_cumulative_sequential(cumulative.data(), 2, 0.49f), 0);
  EXPECT_EQ(draw_from_cumulative_sequential(cumulative.data(), 2, 0.5f), 1);
}

TEST(draw_never_returns_a_position_with_weight_zero) {
  // weights 0.5, 0, 0.5, 0: positions 1 and 3 have an empty slice.
  const std::vector<float> cumulative = {0.5f, 0.5f, 1.0f, 1.0f};
  EXPECT_EQ(draw_from_cumulative_sequential(cumulative.data(), 4, 0.5f), 2);
  EXPECT_EQ(draw_from_cumulative_sequential(cumulative.data(), 4, 0.99f), 2);
  // Out of contract (uniform = 1): the last position that has weight, not the last position.
  EXPECT_EQ(draw_from_cumulative_sequential(cumulative.data(), 4, 1.0f), 2);
  const std::vector<float> leadingZero = {0.0f, 1.0f};
  EXPECT_EQ(draw_from_cumulative_sequential(leadingZero.data(), 2, 0.0f), 1);
}

TEST(uniform_from_bits_covers_zero_to_just_below_one) {
  EXPECT_EQ(uniform_from_random_bits(0u), 0.0f);
  EXPECT_EQ(uniform_from_random_bits(0x80000000u), 0.5f);
  EXPECT_TRUE(uniform_from_random_bits(0xFFFFFFFFu) < 1.0f);
  EXPECT_NEAR(uniform_from_random_bits(0xFFFFFFFFu), 1.0f - std::ldexp(1.0f, -24), 1e-12);
}

// Sampler: edge cases.

TEST(temperature_zero_is_greedy_and_matches_argmax) {
  const std::vector<float> logits = {0.5f, 2.0f, -1.0f, 1.9f};
  for (const float temperature : {0.0f, 1e-9f}) {
    Sampler sampler(makeParams(temperature, 0, 1.0f, 3));
    for (int i = 0; i < 20; ++i) {
      EXPECT_EQ(sampler.sample(logits.data(), 4), argmax_sequential(logits.data(), 4));
    }
  }
}

TEST(greedy_on_a_tie_returns_the_smaller_id_like_argmax) {
  const std::vector<float> logits = {1.0f, 3.0f, 3.0f, 0.0f};
  Sampler sampler(makeParams(0.0f, 0, 1.0f, 1));
  EXPECT_EQ(sampler.sample(logits.data(), 4), 1);
}

TEST(a_very_small_temperature_above_the_threshold_still_picks_the_best_without_overflow) {
  // 100 / 1e-5 = 1e7: finite; exp(-1e7) underflows to 0 and the maximum has probability 1.
  const std::vector<float> logits = {100.0f, 99.0f, -50.0f};
  Sampler sampler(makeParams(1e-5f, 0, 1.0f, 1));
  for (int i = 0; i < 50; ++i) {
    EXPECT_EQ(sampler.sample(logits.data(), 3), 0);
  }
}

TEST(top_k_one_is_greedy_at_any_temperature) {
  const std::vector<float> logits = {0.5f, 2.0f, -1.0f, 1.9f};
  Sampler sampler(makeParams(3.0f, 1, 1.0f, 9));
  for (int i = 0; i < 200; ++i) {
    EXPECT_EQ(sampler.sample(logits.data(), 4), 1);
  }
}

TEST(a_tiny_top_p_keeps_only_the_best_token) {
  const std::vector<float> logits = logitsHalfQuarterEighthEighth();
  for (const float p : {1e-9f, 0.0f, 0.3f}) {
    Sampler sampler(makeParams(1.0f, 0, p, 11));
    for (int i = 0; i < 200; ++i) {
      EXPECT_EQ(sampler.sample(logits.data(), 4), 0);
    }
  }
}

TEST(top_k_zero_or_at_least_the_vocabulary_and_top_p_one_leave_the_distribution_alone) {
  // The same seed with a disabled filter must give the same tokens as no filter at all.
  const std::vector<float> logits = logitsHalfQuarterEighthEighth();
  Sampler plain(makeParams(1.0f, 0, 1.0f, 21));
  const std::vector<int> expected = drawSequence(plain, logits, 500);
  for (const int k : {4, 5, 100}) {
    Sampler sampler(makeParams(1.0f, k, 1.0f, 21));
    EXPECT_TRUE(drawSequence(sampler, logits, 500) == expected);
  }
  for (const float p : {1.0f, 2.0f}) {
    Sampler sampler(makeParams(1.0f, 0, p, 21));
    EXPECT_TRUE(drawSequence(sampler, logits, 500) == expected);
  }
}

TEST(equal_logits_give_a_uniform_distribution) {
  const std::vector<float> logits = {2.0f, 2.0f, 2.0f, 2.0f};
  Sampler sampler(makeParams(1.0f, 0, 1.0f, 4));
  expectFrequencies(frequencies(sampler, logits, DRAWS), {0.25, 0.25, 0.25, 0.25});
}

TEST(ties_at_the_top_k_and_top_p_boundary_keep_the_smaller_ids) {
  const std::vector<float> logits = {2.0f, 2.0f, 2.0f, 2.0f};
  Sampler topK(makeParams(1.0f, 2, 1.0f, 4));
  expectFrequencies(frequencies(topK, logits, DRAWS), {0.5, 0.5, 0.0, 0.0});
  // probability before each position: 0, 0.25, 0.5, 0.75; p = 0.5 keeps positions 0 and 1 (0.25 < 0.5).
  Sampler topP(makeParams(1.0f, 0, 0.5f, 4));
  expectFrequencies(frequencies(topP, logits, DRAWS), {0.5, 0.5, 0.0, 0.0});
  Sampler smallTopP(makeParams(1.0f, 0, 0.1f, 4));
  expectFrequencies(frequencies(smallTopP, logits, DRAWS), {1.0, 0.0, 0.0, 0.0});
}

// Sampler: statistics (fixed seeds, 100000 draws).

TEST(frequencies_follow_the_softmax_at_temperature_one) {
  Sampler sampler(makeParams(1.0f, 0, 1.0f, 42));
  expectFrequencies(frequencies(sampler, logitsHalfQuarterEighthEighth(), DRAWS), {0.5, 0.25, 0.125, 0.125});
}

TEST(a_higher_temperature_flattens_and_a_lower_one_sharpens) {
  // p ~ sqrt(weight) at T = 2: (0.7071, 0.5, 0.3536, 0.3536) / 1.9142; p ~ weight^2 at T = 0.5: (0.25, 0.0625,
  // 0.015625, 0.015625) / 0.34375.
  Sampler hot(makeParams(2.0f, 0, 1.0f, 42));
  expectFrequencies(frequencies(hot, logitsHalfQuarterEighthEighth(), DRAWS), {0.36940, 0.26120, 0.18470, 0.18470});
  Sampler cold(makeParams(0.5f, 0, 1.0f, 42));
  expectFrequencies(frequencies(cold, logitsHalfQuarterEighthEighth(), DRAWS),
                    {0.72727, 0.18182, 0.04545, 0.04545});
}

TEST(top_k_renormalizes_what_is_left) {
  // k = 2 keeps {0.5, 0.25}: 2/3 and 1/3.
  Sampler sampler(makeParams(1.0f, 2, 1.0f, 42));
  expectFrequencies(frequencies(sampler, logitsHalfQuarterEighthEighth(), DRAWS), {2.0 / 3.0, 1.0 / 3.0, 0.0, 0.0});
}

TEST(top_p_09_matches_the_torch_sampler_of_the_benchmark) {
  // Probabilities {0.5, 0.3, 0.15, 0.05}: the probability before each is 0, 0.5, 0.8, 0.95. With p = 0.9 the
  // first three stay (0.8 < 0.9), the last goes: the weights 0.5, 0.3, 0.15 are drawn in proportion, as
  // torch.multinomial does on sample_top_p's zeroed probabilities.
  Sampler sampler(makeParams(1.0f, 0, 0.9f, 42));
  expectFrequencies(frequencies(sampler, logitsHalfThreeTenthsFifteenFive(), DRAWS),
                    {0.5 / 0.95, 0.3 / 0.95, 0.15 / 0.95, 0.0});
}

TEST(top_k_and_top_p_together_apply_top_p_to_the_renormalized_top_k) {
  // k = 3 leaves {0.5, 0.3, 0.15} / 0.95 = {0.5263, 0.3158, 0.1579}; before each: 0, 0.5263, 0.8421. p = 0.82
  // keeps two tokens (0.5263 < 0.82, 0.8421 >= 0.82): {0.5, 0.3} / 0.8. Without renormalizing, the third token
  // would see 0.8 < 0.82 before it and stay in, so this case fails if the renormalization is skipped.
  Sampler sampler(makeParams(1.0f, 3, 0.82f, 42));
  expectFrequencies(frequencies(sampler, logitsHalfThreeTenthsFifteenFive(), DRAWS),
                    {0.5 / 0.8, 0.3 / 0.8, 0.0, 0.0});
}

TEST(filtered_tokens_are_never_returned) {
  // 8 tokens whose probabilities are not in id order: the three largest logits are tokens 5, 2 and 7.
  const std::vector<float> logits = {0.0f, -1.0f, 2.0f, -2.0f, 0.5f, 3.0f, -3.0f, 1.0f};
  const std::vector<int> bestThree = {5, 2, 7};
  Sampler topK(makeParams(1.5f, 3, 1.0f, 8));
  for (int i = 0; i < 20000; ++i) {
    const int token = topK.sample(logits.data(), 8);
    EXPECT_TRUE(std::find(bestThree.begin(), bestThree.end(), token) != bestThree.end());
  }
  // Probabilities at T = 1: tokens 5 and 2 hold about 0.60 and 0.22, so p = 0.5 keeps only token 5 and p = 0.7
  // keeps 5 and 2.
  Sampler topPLow(makeParams(1.0f, 0, 0.5f, 8));
  Sampler topPMid(makeParams(1.0f, 0, 0.7f, 8));
  for (int i = 0; i < 20000; ++i) {
    EXPECT_EQ(topPLow.sample(logits.data(), 8), 5);
    const int token = topPMid.sample(logits.data(), 8);
    EXPECT_TRUE(token == 5 || token == 2);
  }
}

// Sampler: reproducibility and batches.

TEST(the_same_seed_gives_the_same_sequence_and_another_seed_gives_another) {
  const std::vector<float> logits = logitsHalfQuarterEighthEighth();
  Sampler first(makeParams(1.0f, 0, 0.9f, 123));
  Sampler second(makeParams(1.0f, 0, 0.9f, 123));
  Sampler other(makeParams(1.0f, 0, 0.9f, 124));
  const std::vector<int> a = drawSequence(first, logits, 200);
  const std::vector<int> b = drawSequence(second, logits, 200);
  const std::vector<int> c = drawSequence(other, logits, 200);
  EXPECT_TRUE(a == b);
  EXPECT_TRUE(a != c);
}

TEST(a_batch_gives_the_tokens_of_its_rows_sampled_one_after_another) {
  const int rows = 5;
  const int vocab = 4;
  std::vector<float> logits;
  std::mt19937 rng(77);
  for (int i = 0; i < rows * vocab; ++i) {
    logits.push_back(static_cast<float>(rng() % 100) / 20.0f);
  }
  Sampler batchSampler(makeParams(0.9f, 3, 0.95f, 5));
  std::vector<int> batchTokens(rows);
  batchSampler.sampleBatch(logits.data(), rows, vocab, batchTokens.data());

  Sampler singleSampler(makeParams(0.9f, 3, 0.95f, 5));
  for (int r = 0; r < rows; ++r) {
    EXPECT_EQ(batchTokens[r], singleSampler.sample(logits.data() + r * vocab, vocab));
  }
}

TEST(a_greedy_batch_takes_the_argmax_of_every_row_and_draws_nothing) {
  const std::vector<float> logits = {1, 5, 2, /**/ 9, 0, 0, /**/ 3, 3, 7};
  Sampler sampler(makeParams(0.0f, 0, 1.0f, 1));
  std::vector<int> tokens(3);
  sampler.sampleBatch(logits.data(), 3, 3, tokens.data());
  EXPECT_EQ(tokens[0], 1);
  EXPECT_EQ(tokens[1], 0);
  EXPECT_EQ(tokens[2], 2);
}

TEST(a_batch_of_64_rows_of_the_real_vocabulary_returns_valid_tokens) {
  const int rows = 64;
  const int vocab = 1024;
  std::vector<float> logits(static_cast<size_t>(rows) * vocab);
  std::mt19937 rng(3);
  std::normal_distribution<float> noise(0.0f, 2.0f);
  for (float& logit : logits) {
    logit = noise(rng);
  }
  Sampler sampler(makeParams(0.8f, 40, 0.9f, 1));
  std::vector<int> tokens(rows, -1);
  sampler.sampleBatch(logits.data(), rows, vocab, tokens.data());
  for (int r = 0; r < rows; ++r) {
    EXPECT_TRUE(tokens[r] >= 0 && tokens[r] < vocab);
    // The token is among the 40 largest logits of its row (temperature does not change the order).
    int larger = 0;
    for (int v = 0; v < vocab; ++v) {
      larger += logits[r * vocab + v] > logits[r * vocab + tokens[r]] ? 1 : 0;
    }
    EXPECT_TRUE(larger < 40);
  }
}

TEST(a_one_token_vocabulary_always_returns_token_zero) {
  const std::vector<float> logits = {-3.0f};
  Sampler sampler(makeParams(1.0f, 5, 0.5f, 1));
  EXPECT_EQ(sampler.sample(logits.data(), 1), 0);
}

TEST(invalid_parameters_and_sizes_are_rejected) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const SamplingParams bad[] = {makeParams(-1.0f, 0, 1.0f, 0), makeParams(nan, 0, 1.0f, 0),
                                makeParams(1.0f, -1, 1.0f, 0), makeParams(1.0f, 0, -0.1f, 0),
                                makeParams(1.0f, 0, nan, 0),
                                makeParams(std::numeric_limits<float>::infinity(), 0, 1.0f, 0),
                                makeParams(1.0f, 0, std::numeric_limits<float>::infinity(), 0)};
  for (const SamplingParams& params : bad) {
    bool threw = false;
    try {
      Sampler sampler(params);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    EXPECT_TRUE(threw);
  }
  Sampler sampler(makeParams(1.0f, 0, 1.0f, 0));
  const std::vector<float> logits = {1.0f};
  bool threw = false;
  try {
    sampler.sample(logits.data(), 0);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

// ---- One Sampler per request (D40) ----

namespace {

std::vector<float> randomLogits(int rows, int vocab, uint32_t seed) {
  std::mt19937 generator(seed);
  std::normal_distribution<float> normal(0.0f, 2.0f);
  std::vector<float> logits(static_cast<size_t>(rows) * vocab);
  for (float& value : logits) {
    value = normal(generator);
  }
  return logits;
}

}  // namespace

TEST(next_uniform_is_the_number_sample_consumes) {
  const std::vector<float> logits = randomLogits(1, 64, 5);
  Sampler a(makeParams(1.0f, 0, 0.9f, 77));
  Sampler b(makeParams(1.0f, 0, 0.9f, 77));
  // b only draws the number; a samples. After one step both must be at the same point of the sequence.
  const float u = b.nextUniform();
  EXPECT_TRUE(u >= 0.0f && u < 1.0f);
  a.sample(logits.data(), 64);
  EXPECT_EQ(a.nextUniform(), b.nextUniform());
}

TEST(greedy_samplers_draw_no_number) {
  const std::vector<float> logits = randomLogits(1, 64, 6);
  Sampler greedy(makeParams(0.0f, 0, 1.0f, 3));
  EXPECT_TRUE(greedy.isGreedy());
  greedy.sample(logits.data(), 64);
  Sampler untouched(makeParams(0.0f, 0, 1.0f, 3));
  EXPECT_EQ(greedy.nextUniform(), untouched.nextUniform());
}

TEST(sample_requests_gives_each_request_its_own_parameters_and_generator) {
  constexpr int VOCAB = 128;
  constexpr int REQUESTS = 4;
  const std::vector<float> logits = randomLogits(REQUESTS, VOCAB, 8);
  const SamplingParams params[REQUESTS] = {makeParams(0.0f, 0, 1.0f, 1), makeParams(1.0f, 0, 0.9f, 2),
                                           makeParams(0.7f, 10, 1.0f, 3), makeParams(1.3f, 5, 0.5f, 4)};
  // Reference: every request sampled alone, step after step.
  std::vector<std::vector<int>> alone(REQUESTS);
  for (int r = 0; r < REQUESTS; ++r) {
    Sampler sampler(params[r]);
    for (int step = 0; step < 20; ++step) {
      alone[r].push_back(sampler.sample(logits.data() + static_cast<size_t>(r) * VOCAB, VOCAB));
    }
  }
  // Batched: one row per request, with that request's sampler.
  std::vector<Sampler> samplers;
  for (int r = 0; r < REQUESTS; ++r) {
    samplers.emplace_back(params[r]);
  }
  std::vector<Sampler*> pointers;
  for (Sampler& sampler : samplers) {
    pointers.push_back(&sampler);
  }
  std::vector<int> tokens(REQUESTS);
  for (int step = 0; step < 20; ++step) {
    sample_requests(pointers.data(), logits.data(), REQUESTS, VOCAB, tokens.data());
    for (int r = 0; r < REQUESTS; ++r) {
      EXPECT_EQ(tokens[r], alone[r][step]);
    }
  }
}

TEST(a_request_gives_the_same_tokens_whoever_shares_its_batch) {
  constexpr int VOCAB = 128;
  const std::vector<float> logits = randomLogits(3, VOCAB, 9);
  const float* mine = logits.data();
  std::vector<int> reference;
  {
    Sampler sampler(makeParams(1.0f, 0, 0.9f, 42));
    for (int step = 0; step < 30; ++step) {
      reference.push_back(sampler.sample(mine, VOCAB));
    }
  }
  // Same request, now in batches of different size and position, next to other requests.
  Sampler me(makeParams(1.0f, 0, 0.9f, 42));
  Sampler other1(makeParams(1.0f, 0, 1.0f, 100));
  Sampler other2(makeParams(0.0f, 0, 1.0f, 101));
  for (int step = 0; step < 30; ++step) {
    std::vector<float> rows;
    std::vector<Sampler*> batch;
    if (step % 3 == 0) {  // alone
      rows.assign(mine, mine + VOCAB);
      batch = {&me};
    } else if (step % 3 == 1) {  // first of three
      rows = logits;
      batch = {&me, &other1, &other2};
    } else {  // last of two
      rows.assign(logits.begin() + VOCAB, logits.begin() + 2 * VOCAB);
      rows.insert(rows.end(), mine, mine + VOCAB);
      batch = {&other1, &me};
    }
    std::vector<int> tokens(batch.size());
    sample_requests(batch.data(), rows.data(), static_cast<int>(batch.size()), VOCAB, tokens.data());
    const size_t myPosition = step % 3 == 2 ? 1 : 0;
    EXPECT_EQ(tokens[myPosition], reference[step]);
  }
}

TEST(top_k_one_is_greedy_even_when_two_different_logits_give_the_same_float_probability) {
  // exp(-1e-9 - 0) rounds to exactly 1.0f, so both probabilities are 0.5f although the logits differ. The order
  // must follow the logits (token 1 is larger), not the ids; ordering the equal probabilities by id would give
  // token 0 and break "top_k = 1 is greedy" (D24). Found by the GPU comparison (D42).
  const std::vector<float> logits = {-1e-9f, 0.0f};
  for (uint32_t seed = 0; seed < 20; ++seed) {
    Sampler sampler(makeParams(1.0f, 1, 1.0f, seed));
    EXPECT_EQ(sampler.sample(logits.data(), 2), 1);
    Sampler nucleus(makeParams(1.0f, 0, 0.1f, seed));  // top-p keeps only position 0 as well
    EXPECT_EQ(nucleus.sample(logits.data(), 2), 1);
  }
}

TEST(sample_with_uniform_takes_the_number_it_is_given) {
  const std::vector<float> logits = {std::log(4.0f), std::log(2.0f), 0.0f, 0.0f};  // probabilities 0.5 0.25 0.125 0.125
  Sampler sampler(makeParams(1.0f, 0, 1.0f, 1));
  EXPECT_EQ(sampler.sampleWithUniform(logits.data(), 4, 0.0f), 0);
  EXPECT_EQ(sampler.sampleWithUniform(logits.data(), 4, 0.6f), 1);
  EXPECT_EQ(sampler.sampleWithUniform(logits.data(), 4, 0.8f), 2);
  EXPECT_EQ(sampler.sampleWithUniform(logits.data(), 4, 0.99f), 3);
  // It does not touch the generator: the next number is still the first of the sequence.
  Sampler fresh(makeParams(1.0f, 0, 1.0f, 1));
  EXPECT_EQ(sampler.nextUniform(), fresh.nextUniform());
}

TEST(sample_requests_rejects_a_missing_sampler) {
  const std::vector<float> logits(8, 0.0f);
  Sampler* samplers[1] = {nullptr};
  int token = 0;
  bool threw = false;
  try {
    sample_requests(samplers, logits.data(), 1, 8, &token);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

int main() {
  return RUN_ALL_TESTS();
}
