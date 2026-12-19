#pragma once

// Timing helper shared by the benchmarks (bench_tokenizer, bench_engine, bench_sampling).
//
// What it does, step by step:
//   1. run the callable `warmup` times and throw those times away (caches, page faults and the CPU
//      frequency settle during the first runs);
//   2. run it `runs` more times, timing each run on its own with std::chrono::steady_clock;
//   3. report the median of those times, with the minimum and maximum as the spread.
//
// Course material it follows: the lambda that times a callable with steady_clock and
// duration<double, std::milli> is the `time` lambda of 09_task_parallelism/example_50.cpp; the idea of
// one untimed warm-up launch before the timed ones is ec2/04_performance/10_effective_bandwidth.cu.
// New (the course has no equivalent): the median of the runs (the course prints one mean time) and the
// CSV writer.
//
// CSV layout, the same first seven columns as results/torch/*.csv so the tables can be joined:
//   scenario,case,mode,median,min,max,unit,runs,threads
// `mode` names the implementation ("cpu-seq" = the sequential code without a pool, "cpu-mt-8" = a pool of
// 8 workers, "gpu"; the PyTorch files use eager/compiled/cpu). `runs` is the number of timed runs behind
// the numbers: it is smaller than the default for the slowest cases. `threads` is the number of CPU worker
// threads of the run (1 for cpu-seq and gpu), so a thread sweep can be read as numbers without parsing `mode`.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tinyllm {
namespace bench {

struct Stats {
  double median = 0.0;
  double min = 0.0;
  double max = 0.0;
  int runs = 0;
};

// Milliseconds elapsed since `start`.
inline double millisecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// Median: the middle value of the sorted times (the mean of the two middle ones for an even count).
// One run disturbed by another process moves the mean but not the median.
inline double medianOf(std::vector<double> values) {
  if (values.empty()) {
    throw std::invalid_argument("the median of an empty list is undefined");
  }
  std::sort(values.begin(), values.end());
  const size_t middle = values.size() / 2;
  if (values.size() % 2 == 1) {
    return values[middle];
  }
  return 0.5 * (values[middle - 1] + values[middle]);
}

inline Stats summarize(const std::vector<double>& times) {
  Stats stats;
  stats.median = medianOf(times);
  stats.min = *std::min_element(times.begin(), times.end());
  stats.max = *std::max_element(times.begin(), times.end());
  stats.runs = static_cast<int>(times.size());
  return stats;
}

// Runs `setup` (not timed) and then `work` (timed), `warmup` times thrown away and `runs` times kept.
// The setup puts the state back where it was (for example the length of a KV cache) so that every
// run measures the same operation.
template <typename Setup, typename Work>
Stats measure(Setup&& setup, Work&& work, int warmup, int runs) {
  if (runs < 1 || warmup < 0) {
    throw std::invalid_argument("measure needs runs >= 1 and warmup >= 0");
  }
  std::vector<double> times;
  times.reserve(static_cast<size_t>(runs));
  for (int run = 0; run < warmup + runs; ++run) {
    setup();
    const auto start = std::chrono::steady_clock::now();
    work();
    const double milliseconds = millisecondsSince(start);
    if (run >= warmup) {
      times.push_back(milliseconds);
    }
  }
  return summarize(times);
}

template <typename Work>
Stats measure(Work&& work, int warmup, int runs) {
  return measure([] {}, work, warmup, runs);
}

// ---- Number of runs per case ----

// "prefill:2048=3": the case with this key is measured with 3 runs instead of the default.
struct CaseRuns {
  std::string key;
  int runs = 0;
};

// Parses "key=count,key=count,...". Throws std::invalid_argument on an item without '=' or a count < 1.
inline std::vector<CaseRuns> parseCaseRuns(const std::string& text) {
  std::vector<CaseRuns> parsed;
  size_t begin = 0;
  while (begin < text.size()) {
    size_t end = text.find(',', begin);
    if (end == std::string::npos) {
      end = text.size();
    }
    const std::string item = text.substr(begin, end - begin);
    const size_t equals = item.find('=');
    if (equals == std::string::npos || equals == 0) {
      throw std::invalid_argument("bad case-runs item '" + item + "' (expected key=count)");
    }
    CaseRuns entry;
    entry.key = item.substr(0, equals);
    entry.runs = std::atoi(item.c_str() + equals + 1);
    if (entry.runs < 1) {
      throw std::invalid_argument("bad run count in '" + item + "'");
    }
    parsed.push_back(entry);
    begin = end + 1;
  }
  return parsed;
}

// ---- Options every benchmark accepts ----

struct CommonOptions {
  int runs = 10;                  // timed runs per case (default)
  int warmup = 3;                 // runs thrown away before the timed ones
  std::string csvPath;            // empty: print only
  bool probe = false;             // one run per case, no warm-up: only to estimate how long a case takes
  std::vector<CaseRuns> caseRuns;  // per-case run counts for the slowest cases
};

// Reads one "--name value" pair. Returns false if the name is not a common option.
inline bool parseCommonOption(const std::string& name, const std::string& value, CommonOptions& options) {
  if (name == "--runs") {
    options.runs = std::atoi(value.c_str());
  } else if (name == "--warmup") {
    options.warmup = std::atoi(value.c_str());
  } else if (name == "--csv") {
    options.csvPath = value;
  } else if (name == "--probe") {
    options.probe = std::atoi(value.c_str()) != 0;
  } else if (name == "--case-runs") {
    options.caseRuns = parseCaseRuns(value);
  } else {
    return false;
  }
  return true;
}

// Name of the implementation for the `mode` column: "cpu-seq" for one thread (no pool), "cpu-mt-<n>" for
// a pool of n workers; `suffix` is appended for variants ("-nokv").
inline std::string cpuMode(int threads, const std::string& suffix = "") {
  return (threads <= 1 ? std::string("cpu-seq") : "cpu-mt-" + std::to_string(threads)) + suffix;
}

// Measures one case. `key` identifies it for --case-runs and for the probe output.
//   probe mode:   a single run without warm-up; prints "PROBE <key> <milliseconds>" for
//                 scripts/bench_ours.sh, which turns the times into a plan of runs per case.
//   case-runs:    that many runs and one warm-up at most (a slow case spends its time on the runs).
//   otherwise:    options.warmup warm-up runs and options.runs timed runs.
template <typename Setup, typename Work>
Stats measureCase(const std::string& key, const CommonOptions& options, Setup&& setup, Work&& work) {
  if (options.probe) {
    const Stats stats = measure(setup, work, 0, 1);
    std::printf("PROBE %s %.3f\n", key.c_str(), stats.median);
    std::fflush(stdout);
    return stats;
  }
  for (const CaseRuns& entry : options.caseRuns) {
    if (entry.key == key) {
      return measure(setup, work, std::min(options.warmup, 1), entry.runs);
    }
  }
  return measure(setup, work, options.warmup, options.runs);
}

// ---- Results table ----

inline std::string csvQuote(const std::string& field) {
  if (field.find_first_of(",\"\n") == std::string::npos) {
    return field;
  }
  std::string quoted = "\"";
  for (const char character : field) {
    if (character == '"') {
      quoted += '"';
    }
    quoted += character;
  }
  quoted += '"';
  return quoted;
}

class ResultTable {
 public:
  void add(const std::string& scenario, const std::string& caseName, const std::string& mode, const Stats& stats,
           const std::string& unit, int threads = 1) {
    char numbers[160];
    std::snprintf(numbers, sizeof(numbers), "%.4f,%.4f,%.4f", stats.median, stats.min, stats.max);
    rows_.push_back(csvQuote(scenario) + "," + csvQuote(caseName) + "," + csvQuote(mode) + "," + numbers + "," +
                    csvQuote(unit) + "," + std::to_string(stats.runs) + "," + std::to_string(threads));
    std::printf("  %-4s %-52s %-11s median %12.4f %s  (min %.4f, max %.4f, %d runs)\n", scenario.c_str(),
                caseName.c_str(), mode.c_str(), stats.median, unit.c_str(), stats.min, stats.max, stats.runs);
    std::fflush(stdout);
  }

  // Appends the rows not saved yet to the file (the header is written only if the file is new or empty),
  // so several benchmark runs can fill one table and a long run keeps what it has measured so far.
  // Delete the file first to start a table from scratch.
  void appendToCsv(const std::string& path) {
    if (path.empty() || written_ == rows_.size()) {
      return;
    }
    bool needsHeader = true;
    {
      std::ifstream existing(path, std::ios::binary | std::ios::ate);
      needsHeader = !existing.is_open() || existing.tellg() <= 0;
    }
    std::ofstream out(path, std::ios::app);
    if (!out) {
      throw std::runtime_error("cannot write " + path);
    }
    if (needsHeader) {
      out << "scenario,case,mode,median,min,max,unit,runs,threads\n";
    }
    for (; written_ < rows_.size(); ++written_) {
      out << rows_[written_] << "\n";
    }
  }

 private:
  std::vector<std::string> rows_;
  size_t written_ = 0;
};

}  // namespace bench
}  // namespace tinyllm
