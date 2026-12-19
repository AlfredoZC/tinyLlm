// Tests of the timing helper used by the benchmarks (bench/bench_common.h): the median and the
// spread must be right, because every number of the results tables comes out of them.

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../bench/bench_common.h"
#include "test_framework.h"

namespace {

using tinyllm::bench::measure;
using tinyllm::bench::medianOf;
using tinyllm::bench::parseCaseRuns;
using tinyllm::bench::summarize;
using tinyllm::bench::Stats;

TEST(median_of_an_odd_count_is_the_middle_value) {
  EXPECT_NEAR(medianOf({5.0, 1.0, 3.0}), 3.0, 1e-12);
}

TEST(median_of_an_even_count_is_the_mean_of_the_two_middle_values) {
  EXPECT_NEAR(medianOf({4.0, 1.0, 2.0, 10.0}), 3.0, 1e-12);
}

TEST(median_ignores_one_huge_outlier_unlike_the_mean) {
  // One run disturbed by another process must not move the result.
  EXPECT_NEAR(medianOf({10.0, 10.1, 9.9, 10.0, 500.0}), 10.0, 1e-12);
}

TEST(median_of_nothing_is_rejected) {
  bool thrown = false;
  try {
    medianOf({});
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  EXPECT_TRUE(thrown);
}

TEST(summarize_reports_median_min_max_and_the_run_count) {
  const Stats stats = summarize({3.0, 9.0, 1.0, 4.0, 2.0});
  EXPECT_NEAR(stats.median, 3.0, 1e-12);
  EXPECT_NEAR(stats.min, 1.0, 1e-12);
  EXPECT_NEAR(stats.max, 9.0, 1e-12);
  EXPECT_EQ(stats.runs, 5);
}

TEST(measure_runs_warmup_plus_runs_and_keeps_only_the_timed_runs) {
  int calls = 0;
  const Stats stats = measure([&] { ++calls; }, 3, 7);
  EXPECT_EQ(calls, 10);
  EXPECT_EQ(stats.runs, 7);
  EXPECT_TRUE(stats.min <= stats.median && stats.median <= stats.max);
}

TEST(measure_runs_the_setup_before_every_run_but_does_not_time_it) {
  int setups = 0;
  int calls = 0;
  const Stats stats = measure([&] { ++setups; }, [&] { ++calls; }, 2, 4);
  EXPECT_EQ(setups, 6);
  EXPECT_EQ(calls, 6);
  EXPECT_EQ(stats.runs, 4);
}

TEST(measure_requires_at_least_one_run) {
  bool thrown = false;
  try {
    measure([] {}, 0, 0);
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  EXPECT_TRUE(thrown);
}

TEST(case_runs_are_parsed_from_key_equals_count_pairs) {
  const std::vector<tinyllm::bench::CaseRuns> parsed = parseCaseRuns("prefill:2048=3,nokv:128=5");
  EXPECT_EQ(static_cast<int>(parsed.size()), 2);
  EXPECT_TRUE(parsed[0].key == "prefill:2048");
  EXPECT_EQ(parsed[0].runs, 3);
  EXPECT_TRUE(parsed[1].key == "nokv:128");
  EXPECT_EQ(parsed[1].runs, 5);
}

TEST(case_runs_reject_a_malformed_item) {
  bool thrown = false;
  try {
    parseCaseRuns("prefill:2048");
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  EXPECT_TRUE(thrown);
}

TEST(cpu_mode_names_the_implementation_by_its_thread_count) {
  EXPECT_TRUE(tinyllm::bench::cpuMode(1) == "cpu-seq");
  EXPECT_TRUE(tinyllm::bench::cpuMode(8) == "cpu-mt-8");
  EXPECT_TRUE(tinyllm::bench::cpuMode(1, "-nokv") == "cpu-seq-nokv");
  EXPECT_TRUE(tinyllm::bench::cpuMode(16, "-nokv") == "cpu-mt-16-nokv");
}

TEST(csv_rows_end_with_the_thread_count_and_the_header_names_the_column) {
  const std::string path = (std::filesystem::temp_directory_path() / "tinyllm_test_bench_threads.csv").string();
  std::filesystem::remove(path);
  tinyllm::bench::ResultTable table;
  Stats stats;
  stats.median = 2.0;
  stats.min = 1.5;
  stats.max = 3.0;
  stats.runs = 7;
  table.add("S1", "batch 1, context 32", "cpu-mt-8", stats, "ms/token", 8);
  table.add("S1", "batch 1, context 32", "cpu-seq", stats, "ms/token");  // default: 1 thread
  table.appendToCsv(path);
  std::ifstream file(path);
  std::string header, mt, seq;
  std::getline(file, header);
  std::getline(file, mt);
  std::getline(file, seq);
  std::filesystem::remove(path);
  EXPECT_TRUE(header == "scenario,case,mode,median,min,max,unit,runs,threads");
  EXPECT_TRUE(mt == "S1,\"batch 1, context 32\",cpu-mt-8,2.0000,1.5000,3.0000,ms/token,7,8");
  EXPECT_TRUE(seq == "S1,\"batch 1, context 32\",cpu-seq,2.0000,1.5000,3.0000,ms/token,7,1");
}

}  // namespace

int main() { return RUN_ALL_TESTS(); }
