// Unit tests of the GPU sampling kernels (src/sampling/gpu_sampling.cu) against their CPU counterparts
// (src/sampling/sampler.cpp). The same source runs on a real GPU (nvcc) and, without CUDA, as plain C++ with
// cuda_compat.h emulating the launches with threads; the emulation is slow, so the sweeps are shorter there.
//
// Declared tolerances (D44):
//   probabilities (softmax):   |gpu - cpu| <= 1e-6 absolute. A probability is <= 1; expf of CUDA differs from the
//                              CPU's by <= 2 ulp (2.4e-7 relative), the sum of 4096 terms in another order by
//                              at most a few ulp, and the quotient adds one rounding: about 1e-7 in practice,
//                              10 times less than the bound.
//   cumulative sums (scan):    |gpu - cpu| <= 1e-5 * total. Every addition rounds by 6e-8 relative to the running
//                              sum, so two orders of 4096 positive terms differ by at most ~4096 * 6e-8 = 2.4e-4
//                              in the worst case and by about sqrt(4096) * 6e-8 = 4e-6 on average; 1e-5 is
//                              measured with margin on random data and is tight enough to catch a wrong offset.
//   tokens, order, counts:     exact (integers).
// Sums of small integers (and of powers of two with few bits) are exact in any order, which the boundary
// tests use to put u exactly on a cumulative value.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <utility>
#include <stdexcept>
#include <vector>

#include "cuda_compat.h"
#include "model/cpu_ops.h"
#include "sampling/gpu_sampling.h"
#include "sampling/sampler.h"
#include "test_framework.h"

using namespace tinyllm;

namespace {

constexpr float PROB_TOLERANCE = 1e-6f;
constexpr float SCAN_RELATIVE_TOLERANCE = 1e-5f;

#ifdef __CUDACC__
constexpr int DEFAULT_SWEEP_ROWS = 20000;
#else
constexpr int DEFAULT_SWEEP_ROWS = 8;  // each row costs hundreds of thread barriers in the emulation
#endif

// Rows of the random sweeps; TINYLLM_SWEEP_ROWS=200000 repeats them with more rows (experiment E10). With
// TINYLLM_GPU_TEST_SMALL=1 (run_all_tests.sh --sanitizer) a real GPU runs 200 rows: compute-sanitizer makes a kernel
// 20 to 100 times slower and 20000 rows per size would take an hour.
int sweepRows() {
  const char* text = std::getenv("TINYLLM_SWEEP_ROWS");
  const int rows = text == nullptr ? 0 : std::atoi(text);
  if (rows > 0) {
    return rows;
  }
#ifdef __CUDACC__
  if (std::getenv("TINYLLM_GPU_TEST_SMALL") != nullptr) {
    return 200;
  }
#endif
  return DEFAULT_SWEEP_ROWS;
}

// Sizes for the heavy tests: all of them on a real GPU, a subset in the emulation (where one row costs about
// 0.3 s), so the suite stays under a minute without CUDA.
#ifdef __CUDACC__
constexpr bool REAL_GPU = true;
#else
constexpr bool REAL_GPU = false;
#endif

std::vector<int> sizes(std::vector<int> onGpu, std::vector<int> emulated) {
  return REAL_GPU ? onGpu : emulated;
}
const GpuImpl IMPLS[2] = {GpuImpl::Naive, GpuImpl::Optimized};

const char* nameOf(GpuImpl impl) {
  return impl == GpuImpl::Naive ? "naive" : "optimized";
}

template <class T>
class DeviceArray {
 public:
  explicit DeviceArray(size_t count) : count_(count) {
    CHECK(cudaMalloc(&pointer_, count * sizeof(T)));
    CHECK(cudaMemset(pointer_, 0, count * sizeof(T)));
  }
  explicit DeviceArray(const std::vector<T>& host) : DeviceArray(host.size()) {
    CHECK(cudaMemcpy(pointer_, host.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~DeviceArray() { cudaFree(pointer_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  T* get() const { return pointer_; }
  std::vector<T> toHost() const {
    std::vector<T> host(count_);
    CHECK(cudaMemcpy(host.data(), pointer_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }

 private:
  size_t count_;
  T* pointer_ = nullptr;
};

SamplingParams makeParams(float temperature, int topK, float topP, uint32_t seed = 0) {
  SamplingParams params;
  params.temperature = temperature;
  params.topK = topK;
  params.topP = topP;
  params.seed = seed;
  return params;
}

std::vector<float> normalRows(int rows, int vocab, float sigma, uint32_t seed) {
  std::mt19937 generator(seed);
  std::normal_distribution<float> normal(0.0f, sigma);
  std::vector<float> values(static_cast<size_t>(rows) * vocab);
  for (float& value : values) {
    value = normal(generator);
  }
  return values;
}

// Rows of probabilities with many equal values: every entry is one of `levels` values.
std::vector<float> tiedProbabilityRows(int rows, int vocab, int levels, uint32_t seed) {
  std::mt19937 generator(seed);
  std::vector<float> values(static_cast<size_t>(rows) * vocab);
  for (float& value : values) {
    value = static_cast<float>(generator() % levels) / static_cast<float>(levels);
  }
  return values;
}

// ---- argmax ----

void checkArgmax(GpuImpl impl, int vocab, bool withTies) {
  constexpr int ROWS = 4;
  std::vector<float> logits = normalRows(ROWS, vocab, 3.0f, 100 + vocab);
  if (withTies) {  // the maximum appears in several places: the smallest id must win
    for (int r = 0; r < ROWS; ++r) {
      float* row = logits.data() + static_cast<size_t>(r) * vocab;
      const float top = 50.0f + static_cast<float>(r);
      row[vocab - 1] = top;
      row[vocab / 2] = top;
      row[(r * 37) % vocab] = top;
    }
  }
  DeviceArray<float> d_logits(logits);
  DeviceArray<int> d_out(ROWS);
  gpu_argmax_rows(impl, d_logits.get(), ROWS, vocab, d_out.get());
  const std::vector<int> got = d_out.toHost();
  for (int r = 0; r < ROWS; ++r) {
    EXPECT_EQ(got[r], argmax_sequential(logits.data() + static_cast<size_t>(r) * vocab, vocab));
  }
}

TEST(argmax_matches_the_cpu_including_vocabularies_that_are_not_a_multiple_of_the_block) {
  for (const GpuImpl impl : IMPLS) {
    for (const int vocab : {1, 2, 31, 255, 256, 257, 1000, 1024, 4097}) {
      checkArgmax(impl, vocab, false);
    }
  }
}

TEST(argmax_returns_the_smallest_id_among_equal_maxima) {
  for (const GpuImpl impl : IMPLS) {
    for (const int vocab : {3, 300, 1024, 5000}) {
      checkArgmax(impl, vocab, true);
    }
  }
}

TEST(argmax_of_a_row_of_minus_infinity_is_token_zero) {
  for (const GpuImpl impl : IMPLS) {
    const std::vector<float> logits(300, -std::numeric_limits<float>::infinity());
    DeviceArray<float> d_logits(logits);
    DeviceArray<int> d_out(1);
    gpu_argmax_rows(impl, d_logits.get(), 1, 300, d_out.get());
    EXPECT_EQ(d_out.toHost()[0], 0);
  }
}

// ---- temperature + softmax ----

TEST(softmax_matches_the_cpu_within_the_declared_tolerance) {
  constexpr int ROWS = 3;
  const float temperatures[ROWS] = {0.5f, 1.0f, 2.5f};
  for (const GpuImpl impl : IMPLS) {
    for (const int vocab : {1, 33, 1024, 4096}) {
      const std::vector<float> logits = normalRows(ROWS, vocab, 3.0f, 7 + vocab);
      DeviceArray<float> d_logits(logits);
      DeviceArray<float> d_temperatures(std::vector<float>(temperatures, temperatures + ROWS));
      DeviceArray<float> d_probs(logits.size());
      gpu_softmax_rows(impl, d_logits.get(), d_temperatures.get(), ROWS, vocab, d_probs.get());
      const std::vector<float> got = d_probs.toHost();
      for (int r = 0; r < ROWS; ++r) {
        std::vector<float> expected(logits.begin() + static_cast<size_t>(r) * vocab,
                                    logits.begin() + static_cast<size_t>(r + 1) * vocab);
        apply_temperature_sequential(expected.data(), vocab, temperatures[r]);
        softmax_sequential(expected.data(), expected.data(), vocab);
        double rowSum = 0.0;
        for (int i = 0; i < vocab; ++i) {
          EXPECT_NEAR(got[static_cast<size_t>(r) * vocab + i], expected[i], PROB_TOLERANCE);
          rowSum += got[static_cast<size_t>(r) * vocab + i];
        }
        EXPECT_NEAR(rowSum, 1.0, 1e-5);
      }
    }
  }
}

TEST(softmax_does_not_overflow_with_huge_logits) {
  for (const GpuImpl impl : IMPLS) {
    std::vector<float> logits(300, 0.0f);
    logits[7] = 1000.0f;  // exp(1000) overflows a float unless the maximum is subtracted
    logits[8] = 999.0f;
    DeviceArray<float> d_logits(logits);
    DeviceArray<float> d_temperatures(std::vector<float>{1.0f});
    DeviceArray<float> d_probs(logits.size());
    gpu_softmax_rows(impl, d_logits.get(), d_temperatures.get(), 1, 300, d_probs.get());
    std::vector<float> expected = logits;
    softmax_sequential(expected.data(), expected.data(), 300);
    const std::vector<float> got = d_probs.toHost();
    for (int i = 0; i < 300; ++i) {
      EXPECT_NEAR(got[i], expected[i], PROB_TOLERANCE);
    }
  }
}

// ---- ordering and selection ----

TEST(sort_gives_the_same_order_as_the_stable_merge_sort_of_the_cpu) {
  for (const GpuImpl impl : IMPLS) {
    for (const int vocab : sizes({1, 2, 3, 31, 100, 1000, 1024, 2000, 4096}, {1, 3, 31, 100, 1024})) {
      constexpr int ROWS = 3;
      // 7 levels: most entries tie, so the smaller-id rule decides almost every position.
      const std::vector<float> probs = tiedProbabilityRows(ROWS, vocab, 7, 11 + vocab);
      DeviceArray<float> d_probs(probs);
      DeviceArray<float> d_sorted(probs.size());
      DeviceArray<int> d_order(probs.size());
      gpu_sort_rows(impl, d_probs.get(), ROWS, vocab, d_sorted.get(), d_order.get());
      const std::vector<float> sorted = d_sorted.toHost();
      const std::vector<int> order = d_order.toHost();
      for (int r = 0; r < ROWS; ++r) {
        std::vector<float> expectedProbs(vocab), scratchProbs(vocab);
        std::vector<int> expectedOrder(vocab), scratchIds(vocab);
        sort_by_probability_sequential(probs.data() + static_cast<size_t>(r) * vocab, vocab, expectedProbs.data(),
                                       expectedOrder.data(), scratchProbs.data(), scratchIds.data());
        bool same = true;
        for (int i = 0; i < vocab; ++i) {
          same = same && sorted[static_cast<size_t>(r) * vocab + i] == expectedProbs[i] &&
                 order[static_cast<size_t>(r) * vocab + i] == expectedOrder[i];
        }
        EXPECT_TRUE(same);
      }
    }
  }
}

TEST(sort_of_distinct_random_probabilities_matches_the_cpu) {
  for (const GpuImpl impl : IMPLS) {
    constexpr int ROWS = 2;
    constexpr int VOCAB = 1024;
    std::vector<float> probs = normalRows(ROWS, VOCAB, 2.0f, 5);
    for (int r = 0; r < ROWS; ++r) {
      softmax_sequential(probs.data() + static_cast<size_t>(r) * VOCAB, probs.data() + static_cast<size_t>(r) * VOCAB,
                         VOCAB);
    }
    DeviceArray<float> d_probs(probs);
    DeviceArray<float> d_sorted(probs.size());
    DeviceArray<int> d_order(probs.size());
    gpu_sort_rows(impl, d_probs.get(), ROWS, VOCAB, d_sorted.get(), d_order.get());
    const std::vector<float> sorted = d_sorted.toHost();
    const std::vector<int> order = d_order.toHost();
    for (int r = 0; r < ROWS; ++r) {
      std::vector<float> expectedProbs(VOCAB), scratchProbs(VOCAB);
      std::vector<int> expectedOrder(VOCAB), scratchIds(VOCAB);
      sort_by_probability_sequential(probs.data() + static_cast<size_t>(r) * VOCAB, VOCAB, expectedProbs.data(),
                                     expectedOrder.data(), scratchProbs.data(), scratchIds.data());
      for (int i = 0; i < VOCAB; ++i) {
        EXPECT_EQ(order[static_cast<size_t>(r) * VOCAB + i], expectedOrder[i]);
        EXPECT_EQ(sorted[static_cast<size_t>(r) * VOCAB + i], expectedProbs[i]);
      }
    }
  }
}

TEST(top_k_selection_gives_the_first_k_entries_of_the_sort) {
  for (const GpuImpl impl : IMPLS) {
    for (const int vocab : sizes({16, 100, 1024}, {16, 100})) {
      for (const int k : sizes({1, 2, 5, 16, 32}, {1, 5, 16})) {
        if (k > vocab) {
          continue;
        }
        constexpr int ROWS = 3;
        const std::vector<float> probs = tiedProbabilityRows(ROWS, vocab, 9, 21 + vocab + k);
        DeviceArray<float> d_probs(probs);
        DeviceArray<float> d_outProbs(static_cast<size_t>(ROWS) * k);
        DeviceArray<int> d_outIds(static_cast<size_t>(ROWS) * k);
        gpu_top_k_select_rows(impl, d_probs.get(), ROWS, vocab, k, d_outProbs.get(), d_outIds.get());
        const std::vector<float> gotProbs = d_outProbs.toHost();
        const std::vector<int> gotIds = d_outIds.toHost();
        for (int r = 0; r < ROWS; ++r) {
          std::vector<float> sortedProbs(vocab), scratchProbs(vocab);
          std::vector<int> order(vocab), scratchIds(vocab);
          sort_by_probability_sequential(probs.data() + static_cast<size_t>(r) * vocab, vocab, sortedProbs.data(),
                                         order.data(), scratchProbs.data(), scratchIds.data());
          for (int i = 0; i < k; ++i) {
            EXPECT_EQ(gotIds[static_cast<size_t>(r) * k + i], order[i]);
            EXPECT_EQ(gotProbs[static_cast<size_t>(r) * k + i], sortedProbs[i]);
          }
        }
      }
    }
  }
}

// ---- cumulative sum ----

TEST(scan_of_small_integers_is_exact_in_any_order) {
  for (const GpuImpl impl : IMPLS) {
    for (const int vocab : {1, 5, 255, 256, 257, 1024, 4096}) {
      std::vector<float> values(vocab);
      for (int i = 0; i < vocab; ++i) {
        values[i] = static_cast<float>(i % 5);
      }
      DeviceArray<float> d_values(values);
      DeviceArray<float> d_out(values.size());
      gpu_inclusive_scan_rows(impl, d_values.get(), 1, vocab, d_out.get());
      std::vector<float> expected(vocab);
      inclusive_scan_sequential(values.data(), expected.data(), vocab);
      const std::vector<float> got = d_out.toHost();
      bool same = true;
      for (int i = 0; i < vocab; ++i) {
        same = same && got[i] == expected[i];
      }
      EXPECT_TRUE(same);
    }
  }
}

TEST(scan_of_random_probabilities_is_within_the_declared_tolerance) {
  for (const GpuImpl impl : IMPLS) {
    for (const int vocab : {1, 7, 256, 257, 1000, 1024, 4096}) {
      constexpr int ROWS = 3;
      std::vector<float> values = normalRows(ROWS, vocab, 2.0f, 31 + vocab);
      for (int r = 0; r < ROWS; ++r) {
        softmax_sequential(values.data() + static_cast<size_t>(r) * vocab, values.data() + static_cast<size_t>(r) * vocab,
                           vocab);
      }
      DeviceArray<float> d_values(values);
      DeviceArray<float> d_out(values.size());
      gpu_inclusive_scan_rows(impl, d_values.get(), ROWS, vocab, d_out.get());
      const std::vector<float> got = d_out.toHost();
      for (int r = 0; r < ROWS; ++r) {
        std::vector<float> expected(vocab);
        inclusive_scan_sequential(values.data() + static_cast<size_t>(r) * vocab, expected.data(), vocab);
        for (int i = 0; i < vocab; ++i) {
          EXPECT_NEAR(got[static_cast<size_t>(r) * vocab + i], expected[i], SCAN_RELATIVE_TOLERANCE * expected[vocab - 1]);
        }
      }
    }
  }
}

// ---- top-p cut and draw ----

TEST(top_p_count_matches_the_cpu_filter) {
  constexpr int VOCAB = 1024;
  const float topPs[] = {0.0f, 0.05f, 0.5f, 0.9f, 0.999f, 1.0f, 1.5f};
  constexpr int ROWS = sizeof(topPs) / sizeof(topPs[0]);
  std::vector<float> probs = normalRows(1, VOCAB, 2.0f, 77);
  softmax_sequential(probs.data(), probs.data(), VOCAB);
  std::vector<float> sorted(VOCAB), scratchProbs(VOCAB), cumulative(VOCAB), before(VOCAB);
  std::vector<int> order(VOCAB), scratchIds(VOCAB);
  sort_by_probability_sequential(probs.data(), VOCAB, sorted.data(), order.data(), scratchProbs.data(),
                                 scratchIds.data());
  inclusive_scan_sequential(sorted.data(), cumulative.data(), VOCAB);
  exclusive_scan_sequential(sorted.data(), before.data(), VOCAB);
  std::vector<float> rows;
  for (int r = 0; r < ROWS; ++r) {
    rows.insert(rows.end(), cumulative.begin(), cumulative.end());
  }
  DeviceArray<float> d_cumulative(rows);
  DeviceArray<float> d_topP(std::vector<float>(topPs, topPs + ROWS));
  DeviceArray<int> d_kept(ROWS);
  gpu_top_p_count_rows(d_cumulative.get(), d_topP.get(), ROWS, VOCAB, d_kept.get());
  const std::vector<int> kept = d_kept.toHost();
  for (int r = 0; r < ROWS; ++r) {
    std::vector<float> filtered = sorted;
    top_p_filter_sequential(filtered.data(), before.data(), VOCAB, topPs[r]);
    int expected = 0;
    for (const float value : filtered) {
      expected += value > 0.0f ? 1 : 0;
    }
    EXPECT_EQ(kept[r], expected);
  }
}

TEST(draw_matches_the_cpu_at_the_boundaries_of_the_cumulative_sum) {
  for (const GpuImpl impl : IMPLS) {
    // Cumulative sums of small integers: u * total lands exactly on a value of the scan, where "first position
    // whose scan is greater than the point" must move to the next position. Zero-weight positions (equal
    // neighbours in the scan) must never be returned.
    const std::vector<std::vector<float>> scans = {
        {1, 2, 2, 4}, {0.25f, 0.5f, 0.75f, 1.0f}, {0, 0, 3, 3, 3, 8}, {5}, {1, 1, 1, 1, 1, 1, 1, 1}};
    const float uniforms[] = {0.0f,  0.125f, 0.25f, 0.2499999f, 0.5f, 0.75f, 0.7500001f,
                              0.875f, 0.99999994f, 1.0f /* out of range: both take the fallback */};
    for (const std::vector<float>& scan : scans) {
      const int count = static_cast<int>(scan.size());
      for (const float u : uniforms) {
        DeviceArray<float> d_scan(scan);
        DeviceArray<float> d_u(std::vector<float>{u});
        DeviceArray<int> d_out(1);
        gpu_draw_rows(impl, d_scan.get(), d_u.get(), 1, count, d_out.get());
        EXPECT_EQ(d_out.toHost()[0], draw_from_cumulative_sequential(scan.data(), count, u));
      }
    }
  }
}

TEST(draw_matches_the_cpu_on_long_rows) {
  for (const GpuImpl impl : IMPLS) {
    constexpr int VOCAB = 1024;
    constexpr int ROWS = 16;
    std::mt19937 generator(3);
    std::vector<float> scans(static_cast<size_t>(ROWS) * VOCAB);
    std::vector<float> uniforms(ROWS);
    for (int r = 0; r < ROWS; ++r) {
      std::vector<float> weights(VOCAB);
      for (float& w : weights) {
        w = generator() % 4 == 0 ? 0.0f : static_cast<float>(generator() % 100) / 100.0f;  // many empty slices
      }
      weights[0] += 1.0f;
      inclusive_scan_sequential(weights.data(), scans.data() + static_cast<size_t>(r) * VOCAB, VOCAB);
      uniforms[r] = uniform_from_random_bits(generator());
    }
    DeviceArray<float> d_scans(scans);
    DeviceArray<float> d_u(uniforms);
    DeviceArray<int> d_out(ROWS);
    gpu_draw_rows(impl, d_scans.get(), d_u.get(), ROWS, VOCAB, d_out.get());
    const std::vector<int> got = d_out.toHost();
    for (int r = 0; r < ROWS; ++r) {
      EXPECT_EQ(got[r], draw_from_cumulative_sequential(scans.data() + static_cast<size_t>(r) * VOCAB, VOCAB, uniforms[r]));
    }
  }
}

// ---- the fused sampler against Sampler::sample ----

// A token that differs from the CPU's is accepted only when it is a float-summation-order effect, that is, when
// cumulative sums perturbed by the declared tolerance (SCAN_RELATIVE_TOLERANCE * total) would give the GPU's
// token (D43). Two places are sensitive to it:
//   - the draw: u * total falls within the tolerance of a cumulative value, so the position that crosses it
//     can move. The tail of a distribution is where it happens most: its probabilities (1e-8 to 1e-5) are
//     below the rounding error of a running sum close to 1 (about 1e-6);
//   - the top-p cut: the probability before a position is within the tolerance of top_p, so one more or one
//     less position is kept, which also changes the total the draw point is scaled by.
// The function recomputes the CPU pipeline, lists the cuts the tolerance allows (the CPU's and, for every
// position whose "before" is within the tolerance of top_p, that position excluded or included), and for each
// of them accepts the GPU's token if every cumulative boundary between the CPU's draw and the GPU's position
// is within the tolerance of the draw point.
bool explainedByFloatBoundary(const float* row, int vocab, const SamplingParams& params, float u, int gpuToken,
                              int cpuToken) {
  if (params.temperature < GREEDY_TEMPERATURE_THRESHOLD) {
    return false;
  }
  std::vector<float> scaled(row, row + vocab), probs(vocab), sorted(vocab), scratchProbs(vocab), cumulative(vocab);
  std::vector<int> order(vocab), scratchIds(vocab);
  apply_temperature_sequential(scaled.data(), vocab, params.temperature);
  softmax_sequential(scaled.data(), probs.data(), vocab);
  sort_by_probability_sequential(scaled.data(), vocab, sorted.data(), order.data(), scratchProbs.data(),
                                 scratchIds.data());
  for (int i = 0; i < vocab; ++i) {
    sorted[i] = probs[order[i]];
  }
  top_k_filter_sequential(sorted.data(), vocab, params.topK);
  renormalize_sequential(sorted.data(), vocab);
  inclusive_scan_sequential(sorted.data(), cumulative.data(), vocab);  // before the top-p cut
  int cpuPosition = -1;
  int gpuPosition = -1;
  for (int i = 0; i < vocab; ++i) {
    cpuPosition = order[i] == cpuToken ? i : cpuPosition;
    gpuPosition = order[i] == gpuToken ? i : gpuPosition;
  }
  if (cpuPosition < 0 || gpuPosition < 0) {
    return false;
  }
  const float tolerance = SCAN_RELATIVE_TOLERANCE * cumulative[vocab - 1];
  // Cuts the tolerance allows: the number of positions kept.
  std::vector<int> cuts;
  int cpuCut = 1;
  for (int i = 1; i < vocab; ++i) {
    cpuCut += params.topP >= 1.0f || cumulative[i - 1] < params.topP ? 1 : 0;
  }
  cuts.push_back(cpuCut);
  for (int i = 1; i < vocab && params.topP < 1.0f; ++i) {
    if (std::fabs(cumulative[i - 1] - params.topP) <= tolerance) {
      cuts.push_back(i);      // position i excluded
      cuts.push_back(i + 1);  // position i included
    }
  }
  for (const int cut : cuts) {
    if (gpuPosition >= cut) {
      continue;
    }
    const float threshold = u * cumulative[cut - 1];
    int drawn = cut - 1;
    for (int i = 0; i < cut; ++i) {
      if (cumulative[i] > threshold) {
        drawn = i;
        break;
      }
    }
    bool near = true;
    for (int j = std::min(drawn, gpuPosition); j < std::max(drawn, gpuPosition); ++j) {
      near = near && std::fabs(cumulative[j] - threshold) <= tolerance;
    }
    if (near) {
      return true;
    }
  }
  return false;
}

struct MismatchCount {
  int different = 0;    // rows where the GPU's token is not the CPU's
  int unexplained = 0;  // of those, rows that are not a float boundary effect (must be 0)
};

// Tokens of the GPU for the rows of `logits` with the given parameters and uniforms, and the CPU's for the same
// logits, parameters and uniform. Returns how many rows differ.
MismatchCount countMismatches(GpuImpl impl, const std::vector<float>& logits, int rows, int vocab,
                    const std::vector<SamplingParams>& params, const std::vector<float>& uniforms,
                    std::vector<int>* gpuTokens = nullptr, std::vector<int>* cpuTokens = nullptr) {
  GpuSampler gpu(impl);
  std::vector<int> g(rows);
  gpu.sampleRows(logits.data(), rows, vocab, params.data(), uniforms.data(), g.data());
  std::vector<int> c(rows);
  MismatchCount mismatches;
  for (int r = 0; r < rows; ++r) {
    // The CPU reference is Sampler::sampleWithUniform: the same pipeline as Sampler::sample with the number given.
    Sampler sampler(params[r]);
    c[r] = sampler.sampleWithUniform(logits.data() + static_cast<size_t>(r) * vocab, vocab, uniforms[r]);
    if (g[r] != c[r]) {
      ++mismatches.different;
      const float* row = logits.data() + static_cast<size_t>(r) * vocab;
      if (!explainedByFloatBoundary(row, vocab, params[r], uniforms[r], g[r], c[r])) {
        ++mismatches.unexplained;
        std::fprintf(stderr, "    row %d: temperature %g top_k %d top_p %g u %.9g: gpu %d cpu %d (not a boundary effect)\n",
                     r, params[r].temperature, params[r].topK, params[r].topP, uniforms[r], g[r], c[r]);
      }
    }
  }
  if (gpuTokens != nullptr) {
    *gpuTokens = g;
  }
  if (cpuTokens != nullptr) {
    *cpuTokens = c;
  }
  return mismatches;
}

// Rows whose token is not exactly the CPU's: for the tests whose inputs leave no room for rounding (exact sums).
template <class... Args>
int differentRows(Args&&... args) {
  return countMismatches(std::forward<Args>(args)...).different;
}

TEST(the_gpu_sampler_gets_the_same_tokens_as_the_cpu_over_random_rows_and_parameters) {
  const float temperatures[] = {0.0f, 0.3f, 0.7f, 1.0f, 1.5f};
  const int topKs[] = {0, 1, 3, 8, 16, 17, 32, 33, 40, 5000};
  const float topPs[] = {0.05f, 0.5f, 0.9f, 1.0f};
  for (const GpuImpl impl : IMPLS) {
    for (const int vocab : sizes({2, 10, 100, 1024, 4096}, {10, 1024})) {
      const int rows = sweepRows();
      std::mt19937 generator(2026 + vocab);
      std::vector<float> logits = normalRows(rows, vocab, 2.0f, 9 + vocab);
      std::vector<SamplingParams> params(rows);
      std::vector<float> uniforms(rows);
      for (int r = 0; r < rows; ++r) {
        params[r] = makeParams(temperatures[generator() % 5], topKs[generator() % 10], topPs[generator() % 4]);
        uniforms[r] = uniform_from_random_bits(generator());
      }
      const MismatchCount mismatches = countMismatches(impl, logits, rows, vocab, params, uniforms);
      std::printf("    %s vocab %d: %d of %d rows differ from the CPU (float boundary effect when unexplained is 0)\n",
                  nameOf(impl), vocab, mismatches.different, rows);
      EXPECT_EQ(mismatches.unexplained, 0);
    }
  }
}

TEST(uniform_logits_tie_by_smaller_id_and_u_on_the_boundary_picks_the_next_position) {
  // Equal logits: every probability is exactly 1/vocab (a power of two), every cumulative sum is exact in any
  // order, and u = k / vocab is a float on the grid of uniform_from_random_bits: u * total is exactly the value
  // of the scan after position k - 1, which does not pass the point, so the token is k.
  for (const GpuImpl impl : IMPLS) {
    for (const int vocab : {4, 64, 1024}) {
      std::vector<float> logits(vocab, 0.5f);
      std::vector<SamplingParams> params;
      std::vector<float> uniforms;
      std::vector<int> expected;
      for (int k = 0; k < vocab; k += vocab / 4) {
        params.push_back(makeParams(1.0f, 0, 1.0f));
        uniforms.push_back(static_cast<float>(k) / static_cast<float>(vocab));
        expected.push_back(k);
        if (k > 0) {  // just below the boundary: the previous position
          params.push_back(makeParams(1.0f, 0, 1.0f));
          uniforms.push_back(std::nextafter(static_cast<float>(k) / static_cast<float>(vocab), -1.0f));
          expected.push_back(k - 1);
        }
      }
      std::vector<float> rowsOfLogits;
      for (size_t i = 0; i < params.size(); ++i) {
        rowsOfLogits.insert(rowsOfLogits.end(), logits.begin(), logits.end());
      }
      std::vector<int> gpuTokens, cpuTokens;
      const int mismatches = differentRows(impl, rowsOfLogits, static_cast<int>(params.size()), vocab, params,
                                             uniforms, &gpuTokens, &cpuTokens);
      EXPECT_EQ(mismatches, 0);
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(gpuTokens[i], expected[i]);
        EXPECT_EQ(cpuTokens[i], expected[i]);
      }
    }
  }
}

TEST(a_top_k_cut_inside_a_group_of_equal_probabilities_keeps_the_smaller_ids) {
  for (const GpuImpl impl : IMPLS) {
    for (const int topK : {3, 40}) {  // 3: selection path of the optimized version (k <= 32); 40: sort path
      constexpr int VOCAB = 1024;
      const std::vector<float> logits(VOCAB, 0.0f);
      const int rows = REAL_GPU ? 40 : 8;
      std::vector<SamplingParams> params(rows, makeParams(1.0f, topK, 1.0f));
      std::vector<float> uniforms(rows);
      std::vector<float> rowsOfLogits;
      for (int i = 0; i < rows; ++i) {
        uniforms[i] = (static_cast<float>(i) + 0.5f) / static_cast<float>(rows);  // away from the boundaries: those are in the test above
        rowsOfLogits.insert(rowsOfLogits.end(), logits.begin(), logits.end());
      }
      std::vector<int> gpuTokens, cpuTokens;
      EXPECT_EQ(differentRows(impl, rowsOfLogits, rows, VOCAB, params, uniforms, &gpuTokens, &cpuTokens), 0);
      for (int i = 0; i < rows; ++i) {
        EXPECT_TRUE(gpuTokens[i] >= 0 && gpuTokens[i] < topK);
      }
    }
  }
}

TEST(different_logits_with_the_same_float_probability_are_ordered_by_logit_like_the_cpu) {
  // exp(-1e-9) rounds to 1.0f: both probabilities are 0.5f. The order follows the logits (D42), so top_k = 1 is
  // greedy on both devices; ordering by probability and id would pick token 0.
  for (const GpuImpl impl : IMPLS) {
    const std::vector<float> logits = {-1e-9f, 0.0f};
    const std::vector<SamplingParams> params = {makeParams(1.0f, 1, 1.0f), makeParams(1.0f, 0, 0.1f),
                                                makeParams(1.0f, 2, 0.1f), makeParams(1.0f, 20, 0.1f)};
    std::vector<float> rowsOfLogits;
    for (size_t i = 0; i < params.size(); ++i) {
      rowsOfLogits.insert(rowsOfLogits.end(), logits.begin(), logits.end());
    }
    const std::vector<float> uniforms(params.size(), 0.6f);
    std::vector<int> gpuTokens, cpuTokens;
    EXPECT_EQ(differentRows(impl, rowsOfLogits, static_cast<int>(params.size()), 2, params, uniforms, &gpuTokens,
                              &cpuTokens),
              0);
    for (const int token : gpuTokens) {
      EXPECT_EQ(token, 1);
    }
  }
}

TEST(masked_logits_of_minus_infinity_are_never_drawn_and_never_break_the_selection) {
  for (const GpuImpl impl : IMPLS) {
    constexpr int VOCAB = 100;
    std::vector<float> row(VOCAB, -std::numeric_limits<float>::infinity());
    row[37] = 1.0f;
    row[80] = 0.5f;
    std::vector<SamplingParams> params;
    std::vector<float> uniforms;
    std::vector<float> rowsOfLogits;
    for (const int topK : {0, 1, 2, 5, 16, 20, 40}) {
      for (const float u : {0.0f, 0.4f, 0.99f}) {
        params.push_back(makeParams(1.0f, topK, 1.0f));
        uniforms.push_back(u);
        rowsOfLogits.insert(rowsOfLogits.end(), row.begin(), row.end());
      }
    }
    std::vector<int> gpuTokens, cpuTokens;
    EXPECT_EQ(differentRows(impl, rowsOfLogits, static_cast<int>(params.size()), VOCAB, params, uniforms,
                              &gpuTokens, &cpuTokens),
              0);
    for (const int token : gpuTokens) {
      EXPECT_TRUE(token == 37 || token == 80);
    }
  }
}

TEST(top_p_boundary_with_exact_probabilities_matches_the_cpu) {
  // 1024 equal probabilities: the probability before position i is i / 1024, exact. top_p = 0.5 keeps positions
  // with before < 0.5, that is 0..511; top_p = 0.5 + 2^-23 keeps one more.
  for (const GpuImpl impl : IMPLS) {
    constexpr int VOCAB = 1024;
    const float topPs[] = {0.5f, std::nextafter(0.5f, 1.0f), 0.0f, 0.25f};
    const int maxToken[] = {511, 512, 0, 255};
    std::vector<SamplingParams> params;
    std::vector<float> uniforms;
    std::vector<float> rowsOfLogits;
    std::vector<int> bound;
    for (int p = 0; p < 4; ++p) {
      for (const float u : {0.0f, 0.3f, 0.7f, 0.99999994f}) {
        params.push_back(makeParams(1.0f, 0, topPs[p]));
        uniforms.push_back(u);
        bound.push_back(maxToken[p]);
        rowsOfLogits.insert(rowsOfLogits.end(), VOCAB, 0.0f);
      }
    }
    std::vector<int> gpuTokens, cpuTokens;
    EXPECT_EQ(differentRows(impl, rowsOfLogits, static_cast<int>(params.size()), VOCAB, params, uniforms,
                              &gpuTokens, &cpuTokens),
              0);
    for (size_t i = 0; i < bound.size(); ++i) {
      EXPECT_TRUE(gpuTokens[i] >= 0 && gpuTokens[i] <= bound[i]);
    }
  }
}

TEST(greedy_rows_and_top_k_one_pick_the_argmax) {
  for (const GpuImpl impl : IMPLS) {
    constexpr int VOCAB = 700;
    constexpr int ROWS = 6;
    const std::vector<float> logits = normalRows(ROWS, VOCAB, 3.0f, 4);
    std::vector<SamplingParams> params;
    for (int r = 0; r < ROWS; ++r) {
      params.push_back(r % 2 == 0 ? makeParams(0.0f, 0, 0.5f) : makeParams(2.0f, 1, 1.0f));
    }
    const std::vector<float> uniforms(ROWS, 0.9f);
    GpuSampler gpu(impl);
    std::vector<int> tokens(ROWS);
    gpu.sampleRows(logits.data(), ROWS, VOCAB, params.data(), uniforms.data(), tokens.data());
    for (int r = 0; r < ROWS; ++r) {
      EXPECT_EQ(tokens[r], argmax_sequential(logits.data() + static_cast<size_t>(r) * VOCAB, VOCAB));
    }
  }
}

TEST(a_one_token_vocabulary_always_returns_token_zero) {
  for (const GpuImpl impl : IMPLS) {
    GpuSampler gpu(impl);
    const float logit = -3.0f;
    const SamplingParams params = makeParams(1.0f, 5, 0.5f);
    const float u = 0.7f;
    int token = -1;
    gpu.sampleRows(&logit, 1, 1, &params, &u, &token);
    EXPECT_EQ(token, 0);
  }
}

// ---- per-request state on the GPU ----

TEST(gpu_requests_follow_their_cpu_sampler_step_after_step) {
  constexpr int VOCAB = 256;
  constexpr int REQUESTS = 5;
  const std::vector<float> logits = normalRows(REQUESTS, VOCAB, 2.0f, 13);
  const SamplingParams params[REQUESTS] = {makeParams(0.0f, 0, 1.0f, 1), makeParams(1.0f, 0, 0.9f, 2),
                                           makeParams(0.7f, 10, 1.0f, 3), makeParams(1.3f, 5, 0.5f, 4),
                                           makeParams(1.0f, 40, 0.95f, 5)};
  for (const GpuImpl impl : IMPLS) {
    std::vector<Sampler> cpuSamplers, gpuSamplers;
    for (int r = 0; r < REQUESTS; ++r) {
      cpuSamplers.emplace_back(params[r]);
      gpuSamplers.emplace_back(params[r]);
    }
    std::vector<Sampler*> cpuPointers, gpuPointers;
    for (int r = 0; r < REQUESTS; ++r) {
      cpuPointers.push_back(&cpuSamplers[r]);
      gpuPointers.push_back(&gpuSamplers[r]);
    }
    GpuSampler gpu(impl);
    std::vector<int> cpuTokens(REQUESTS), gpuTokens(REQUESTS);
    const int steps = REAL_GPU ? 40 : 3;  // fixed seeds: the result never changes
    int mismatches = 0;
    for (int step = 0; step < steps; ++step) {
      sample_requests(cpuPointers.data(), logits.data(), REQUESTS, VOCAB, cpuTokens.data());
      gpu.sampleRequests(gpuPointers.data(), logits.data(), REQUESTS, VOCAB, gpuTokens.data());
      for (int r = 0; r < REQUESTS; ++r) {
        mismatches += cpuTokens[r] != gpuTokens[r] ? 1 : 0;
      }
    }
    EXPECT_EQ(mismatches, 0);
    // Same generator state afterwards: the next number is the same on both sides.
    for (int r = 0; r < REQUESTS; ++r) {
      EXPECT_EQ(cpuSamplers[r].nextUniform(), gpuSamplers[r].nextUniform());
    }
  }
}

TEST(a_gpu_request_gives_the_same_tokens_whoever_shares_its_batch) {
  constexpr int VOCAB = 128;
  const int steps = REAL_GPU ? 12 : 6;
  const std::vector<float> logits = normalRows(3, VOCAB, 2.0f, 9);
  const float* mine = logits.data();
  for (const GpuImpl impl : IMPLS) {
    std::vector<int> reference;
    {
      Sampler sampler(makeParams(1.0f, 0, 0.9f, 42));
      GpuSampler gpu(impl);
      for (int step = 0; step < steps; ++step) {
        Sampler* one[1] = {&sampler};
        int token = 0;
        gpu.sampleRequests(one, mine, 1, VOCAB, &token);
        reference.push_back(token);
      }
    }
    Sampler me(makeParams(1.0f, 0, 0.9f, 42));
    Sampler other1(makeParams(1.0f, 0, 1.0f, 100));
    Sampler other2(makeParams(0.0f, 0, 1.0f, 101));
    GpuSampler gpu(impl);
    for (int step = 0; step < steps; ++step) {
      std::vector<float> rows;
      std::vector<Sampler*> batch;
      if (step % 3 == 0) {
        rows.assign(mine, mine + VOCAB);
        batch = {&me};
      } else if (step % 3 == 1) {
        rows = logits;
        batch = {&me, &other1, &other2};
      } else {
        rows.assign(logits.begin() + VOCAB, logits.begin() + 2 * VOCAB);
        rows.insert(rows.end(), mine, mine + VOCAB);
        batch = {&other1, &me};
      }
      std::vector<int> tokens(batch.size());
      gpu.sampleRequests(batch.data(), rows.data(), static_cast<int>(batch.size()), VOCAB, tokens.data());
      EXPECT_EQ(tokens[step % 3 == 2 ? 1 : 0], reference[step]);
    }
  }
}

template <class Body>
bool throwsInvalidArgument(Body body) {
  try {
    body();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// ---- logits that are already on the device (D110) ----

TEST(sampling_device_logits_gives_the_same_tokens_and_generator_state_as_sampling_host_logits) {
  constexpr int VOCAB = 256;
  const std::vector<int> batchSizes = sizes({1, 2, 7, 16, 64}, {1, 3});
  const std::vector<uint32_t> seeds = REAL_GPU ? std::vector<uint32_t>{1, 99, 12345} : std::vector<uint32_t>{1};
  const int steps = REAL_GPU ? 20 : 2;
  for (const GpuImpl impl : IMPLS) {
    for (const int batch : batchSizes) {
      for (const uint32_t seed : seeds) {
        std::vector<Sampler> viaHost, viaDevice;
        for (int r = 0; r < batch; ++r) {
          // a mix of greedy and sampled requests with different cuts
          const SamplingParams params =
              r % 4 == 0 ? makeParams(0.0f, 0, 1.0f, seed + r)
                         : makeParams(0.6f + 0.2f * static_cast<float>(r % 3), (r % 2) * 20, 0.8f + 0.05f * (r % 3),
                                      seed + r);
          viaHost.emplace_back(params);
          viaDevice.emplace_back(params);
        }
        std::vector<Sampler*> hostPointers, devicePointers;
        for (int r = 0; r < batch; ++r) {
          hostPointers.push_back(&viaHost[r]);
          devicePointers.push_back(&viaDevice[r]);
        }
        GpuSampler hostSampler(impl);
        GpuSampler deviceSampler(impl);
        std::vector<int> hostTokens(batch), deviceTokens(batch);
        int mismatches = 0;
        for (int step = 0; step < steps; ++step) {
          const std::vector<float> logits = normalRows(batch, VOCAB, 2.0f, seed * 31 + step);
          DeviceArray<float> d_logits(logits);
          hostSampler.sampleRequests(hostPointers.data(), logits.data(), batch, VOCAB, hostTokens.data());
          deviceSampler.sampleRequestsDevice(devicePointers.data(), d_logits.get(), batch, VOCAB, deviceTokens.data());
          for (int r = 0; r < batch; ++r) {
            mismatches += hostTokens[r] != deviceTokens[r] ? 1 : 0;
          }
        }
        EXPECT_EQ(mismatches, 0);
        for (int r = 0; r < batch; ++r) {
          EXPECT_EQ(viaHost[r].nextUniform(), viaDevice[r].nextUniform());
        }
      }
    }
  }
}

TEST(a_sampler_can_alternate_host_and_device_logits) {
  // The device path must not leave a pointer behind that the host path would then ignore or free.
  constexpr int VOCAB = 128;
  const std::vector<float> logits = normalRows(2, VOCAB, 2.0f, 77);
  const std::vector<float> other = normalRows(2, VOCAB, 2.0f, 78);
  DeviceArray<float> d_other(other);
  for (const GpuImpl impl : IMPLS) {
    Sampler a(makeParams(1.0f, 0, 0.9f, 5)), b(makeParams(1.0f, 0, 0.9f, 6));
    Sampler a2(makeParams(1.0f, 0, 0.9f, 5)), b2(makeParams(1.0f, 0, 0.9f, 6));
    Sampler* pair[2] = {&a, &b};
    Sampler* pair2[2] = {&a2, &b2};
    GpuSampler mixed(impl), reference(impl);
    int got[2], want[2];
    mixed.sampleRequestsDevice(pair, d_other.get(), 2, VOCAB, got);
    reference.sampleRequests(pair2, other.data(), 2, VOCAB, want);
    EXPECT_EQ(got[0], want[0]);
    EXPECT_EQ(got[1], want[1]);
    mixed.sampleRequests(pair, logits.data(), 2, VOCAB, got);  // host logits right after: must use them
    reference.sampleRequests(pair2, logits.data(), 2, VOCAB, want);
    EXPECT_EQ(got[0], want[0]);
    EXPECT_EQ(got[1], want[1]);
  }
}

TEST(sampling_device_logits_rejects_null_logits_and_a_vocabulary_that_does_not_fit) {
  GpuSampler gpu(GpuImpl::Optimized);
  Sampler sampler(makeParams(1.0f, 0, 1.0f, 1));
  Sampler* one[1] = {&sampler};
  int token = 0;
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.sampleRequestsDevice(one, nullptr, 1, 8, &token); }));
  const std::vector<float> row(8, 0.0f);
  DeviceArray<float> d_row(row);
  EXPECT_TRUE(throwsInvalidArgument(
      [&] { gpu.sampleRequestsDevice(one, d_row.get(), 1, GPU_SAMPLING_MAX_VOCAB + 1, &token); }));
}

// ---- NaN and infinite logits (a regression: security review) ----
// A NaN logit used to sort inconsistently (the enumeration sort of the Naive version wrote two elements to the same
// place) and, in a row of NaN only, made the selection of the k best write to shared memory at index INT_MAX and return
// token INT_MAX. The GPU now reads a NaN logit as -infinity: it is never drawn while another token has weight, a row
// with no usable logit still answers a token of the vocabulary and the answer is always the same. The CPU sampler
// poisons the row with NaN instead (a row of NaN gives the last token and a partly NaN row an arbitrary one), so the
// two are compared only on the rows without NaN.

TEST(nan_and_infinite_logits_never_give_an_invalid_token_or_a_different_answer_on_a_second_run) {
  constexpr int VOCAB = 64;
  constexpr int ROWS = 5;
  std::vector<float> logits = normalRows(ROWS, VOCAB, 2.0f, 5);
  float* allNan = logits.data();
  float* someNan = logits.data() + VOCAB;
  float* plusInf = logits.data() + 2 * VOCAB;
  float* allMinusInf = logits.data() + 3 * VOCAB;
  // row 4 stays a normal row: it must get the CPU's token
  for (int i = 0; i < VOCAB; ++i) {
    allNan[i] = std::numeric_limits<float>::quiet_NaN();
    allMinusInf[i] = -std::numeric_limits<float>::infinity();
  }
  someNan[3] = someNan[10] = someNan[50] = std::numeric_limits<float>::quiet_NaN();
  plusInf[7] = std::numeric_limits<float>::infinity();
  for (const GpuImpl impl : IMPLS) {
    for (const int topK : {0, 1, 5, 32, 33, 40}) {  // 1..32 select the k best (Optimized), 33 and up sort the row
      std::vector<int> first;
      for (int run = 0; run < 2; ++run) {
        std::vector<Sampler> samplers;
        for (int r = 0; r < ROWS; ++r) {
          samplers.emplace_back(makeParams(1.0f, topK, 0.9f, 7 + r));
        }
        std::vector<Sampler*> pointers;
        for (Sampler& sampler : samplers) {
          pointers.push_back(&sampler);
        }
        GpuSampler gpu(impl);
        std::vector<int> tokens(ROWS, -1);
        gpu.sampleRequests(pointers.data(), logits.data(), ROWS, VOCAB, tokens.data());
        for (int r = 0; r < ROWS; ++r) {
          EXPECT_TRUE(tokens[r] >= 0 && tokens[r] < VOCAB);
        }
        EXPECT_TRUE(tokens[1] != 3 && tokens[1] != 10 && tokens[1] != 50);  // a NaN token is never drawn here
        Sampler cpu(makeParams(1.0f, topK, 0.9f, 7 + 4));
        EXPECT_EQ(tokens[4], cpu.sample(logits.data() + 4 * VOCAB, VOCAB));
        if (run == 0) {
          first = tokens;
        } else {
          EXPECT_TRUE(tokens == first);  // deterministic
        }
      }
    }
  }
}

TEST(a_batch_with_one_nan_row_still_answers_the_other_rows_like_the_cpu) {
  constexpr int VOCAB = 128;
  std::vector<float> logits = normalRows(3, VOCAB, 2.0f, 6);
  for (int i = 0; i < VOCAB; ++i) {
    logits[static_cast<size_t>(VOCAB) + i] = std::numeric_limits<float>::quiet_NaN();
  }
  for (const GpuImpl impl : IMPLS) {
    std::vector<Sampler> gpuSamplers, cpuSamplers;
    for (int r = 0; r < 3; ++r) {
      gpuSamplers.emplace_back(makeParams(0.8f, 5, 0.95f, 20 + r));
      cpuSamplers.emplace_back(makeParams(0.8f, 5, 0.95f, 20 + r));
    }
    std::vector<Sampler*> pointers;
    for (Sampler& sampler : gpuSamplers) {
      pointers.push_back(&sampler);
    }
    GpuSampler gpu(impl);
    int tokens[3] = {-1, -1, -1};
    gpu.sampleRequests(pointers.data(), logits.data(), 3, VOCAB, tokens);
    EXPECT_EQ(tokens[0], cpuSamplers[0].sample(logits.data(), VOCAB));
    EXPECT_EQ(tokens[2], cpuSamplers[2].sample(logits.data() + 2 * VOCAB, VOCAB));
    EXPECT_TRUE(tokens[1] >= 0 && tokens[1] < VOCAB);
  }
}

// ---- rejections ----

TEST(the_gpu_sampler_rejects_bad_sizes_and_parameters) {
  GpuSampler gpu(GpuImpl::Optimized);
  std::vector<float> logits(GPU_SAMPLING_MAX_VOCAB + 1, 0.0f);
  const SamplingParams ok = makeParams(1.0f, 0, 1.0f);
  const float u = 0.5f;
  int token = 0;
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.sampleRows(logits.data(), 1, 0, &ok, &u, &token); }));
  EXPECT_TRUE(throwsInvalidArgument(
      [&] { gpu.sampleRows(logits.data(), 1, GPU_SAMPLING_MAX_VOCAB + 1, &ok, &u, &token); }));
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.sampleRows(logits.data(), -1, 8, &ok, &u, &token); }));
  const SamplingParams bad[] = {makeParams(-1.0f, 0, 1.0f), makeParams(std::numeric_limits<float>::quiet_NaN(), 0, 1.0f),
                                makeParams(1.0f, -1, 1.0f), makeParams(1.0f, 0, -0.1f)};
  for (const SamplingParams& params : bad) {
    EXPECT_TRUE(throwsInvalidArgument([&] { gpu.sampleRows(logits.data(), 1, 8, &params, &u, &token); }));
  }
  gpu.sampleRows(logits.data(), 0, 8, &ok, &u, &token);  // an empty batch is fine and touches nothing
}

TEST(greedy_rows_accept_a_vocabulary_larger_than_the_shared_memory_limit) {
  constexpr int VOCAB = 3 * GPU_SAMPLING_MAX_VOCAB + 5;
  for (const GpuImpl impl : IMPLS) {
    const std::vector<float> logits = normalRows(2, VOCAB, 3.0f, 17);
    const SamplingParams params[2] = {makeParams(0.0f, 0, 1.0f), makeParams(0.0f, 10, 0.5f)};
    const float uniforms[2] = {0.5f, 0.5f};
    int tokens[2] = {-1, -1};
    GpuSampler gpu(impl);
    gpu.sampleRows(logits.data(), 2, VOCAB, params, uniforms, tokens);
    for (int r = 0; r < 2; ++r) {
      EXPECT_EQ(tokens[r], argmax_sequential(logits.data() + static_cast<size_t>(r) * VOCAB, VOCAB));
    }
    const SamplingParams mixed[2] = {makeParams(0.0f, 0, 1.0f), makeParams(1.0f, 0, 1.0f)};
    EXPECT_TRUE(throwsInvalidArgument([&] { gpu.sampleRows(logits.data(), 2, VOCAB, mixed, uniforms, tokens); }));
  }
}

TEST(a_rejected_gpu_batch_does_not_advance_any_generator) {
  GpuSampler gpu(GpuImpl::Optimized);
  Sampler a(makeParams(1.0f, 0, 1.0f, 9));
  Sampler untouched(makeParams(1.0f, 0, 1.0f, 9));
  Sampler* samplers[2] = {&a, nullptr};
  const std::vector<float> logits(16, 0.0f);
  int tokens[2];
  EXPECT_TRUE(throwsInvalidArgument([&] { gpu.sampleRequests(samplers, logits.data(), 2, 8, tokens); }));
  Sampler* one[1] = {&a};
  EXPECT_TRUE(throwsInvalidArgument(
      [&] { gpu.sampleRequests(one, logits.data(), 1, GPU_SAMPLING_MAX_VOCAB + 1, tokens); }));
  EXPECT_EQ(a.nextUniform(), untouched.nextUniform());
}

}  // namespace

int main() {
  return RUN_ALL_TESTS();
}
