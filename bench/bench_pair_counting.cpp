// Experiment E4: which design counts the pairs of a BPE round fastest on the CPU?
//
//   bench_pair_counting [--corpus data/corpus.txt] [--runs 10] [--warmup 3] [--threads 2,4,8,16]
//
// One training round needs three things on a table of vocab^2 = 1M bins (4 MB): clear it, count the pairs
// and find the best one. The course shows three ways to share a histogram (10_data_parallelism/
// example_61.cpp: one mutex, atomics, private histograms + combine) but with 32 bins; here there are 1M
// bins and 4M positions, so the cost of the combine changes the answer. Designs measured (each one does
// clear + count + best, the whole step of a round, on the state of the text after 0, 300 and 700 merges):
//
//   seq        count_pairs_sequential + find_best_pair_sequential (the baseline)
//   atomic     one shared table of std::atomic<unsigned>, fetch_add(relaxed) per position   (example_61 b)
//   private    one private table per strip, combined by ONE thread (the main thread adds them)  (example_61 c)
//   private-pc private tables, combined in parallel by ranges of bins = count_pairs_parallel + find_best_pair_parallel
//   fused      private tables; the parallel combine by ranges of bins also finds the best pair of its range
//              in the same pass (one pass over the 4 MB table fewer)
//
// All of them must give the same best pair as seq; the program checks it and stops otherwise.

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench_common.h"
#include "parallel/thread_pool.h"
#include "tokenizer/bpe_tokenizer.h"

namespace {

using namespace tinyllm;
using tinyllm::bench::Stats;

constexpr unsigned int VOCAB = 1024;
constexpr size_t BINS = static_cast<size_t>(VOCAB) * VOCAB;

std::string readWholeFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("cannot read " + path);
  }
  return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

std::vector<int> parseList(const std::string& text) {
  std::vector<int> values;
  size_t begin = 0;
  while (begin < text.size()) {
    size_t end = text.find(',', begin);
    if (end == std::string::npos) end = text.size();
    values.push_back(std::atoi(text.substr(begin, end - begin).c_str()));
    begin = end + 1;
  }
  return values;
}

bool same(const PairCount& a, const PairCount& b) { return a.left == b.left && a.right == b.right && a.count == b.count; }

// ---- the designs that are not in the library ----

// Shared table of atomics. std::atomic<unsigned> cannot alias the plain table, so it has its own.
PairCount stepAtomic(ThreadPool& pool, const std::vector<TokenId>& tokens, std::vector<std::atomic<unsigned int>>& table,
                     std::vector<unsigned int>& plain) {
  parallelFor(pool, 0, static_cast<int>(BINS), [&](int from, int to) {
    for (int i = from; i < to; ++i) table[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
  });
  const int positions = static_cast<int>(tokens.size()) - 1;
  parallelFor(pool, 0, positions, [&](int from, int to) {
    for (int i = from; i < to; ++i) {
      table[tokens[static_cast<size_t>(i)] * VOCAB + tokens[static_cast<size_t>(i) + 1]].fetch_add(
          1, std::memory_order_relaxed);
    }
  });
  parallelFor(pool, 0, static_cast<int>(BINS), [&](int from, int to) {
    for (int i = from; i < to; ++i) plain[static_cast<size_t>(i)] = table[static_cast<size_t>(i)].load(std::memory_order_relaxed);
  });
  return find_best_pair_parallel(pool, plain.data(), VOCAB);
}

// Private tables, one thread combines them (what example_61 (c) does, scaled up).
PairCount stepPrivateSerialCombine(ThreadPool& pool, const std::vector<TokenId>& tokens,
                                   std::vector<std::vector<unsigned int>>& tables, std::vector<unsigned int>& total) {
  const int positions = static_cast<int>(tokens.size()) - 1;
  const int strips = static_cast<int>(std::min<size_t>(pool.size(), tables.size()));
  const int chunk = (positions + strips - 1) / strips;
  parallelFor(pool, 0, strips, [&](int a, int b) {
    for (int strip = a; strip < b; ++strip) {
      std::vector<unsigned int>& table = tables[static_cast<size_t>(strip)];
      std::fill(table.begin(), table.end(), 0u);
      const int to = std::min(positions, (strip + 1) * chunk);
      for (int i = strip * chunk; i < to; ++i) {
        ++table[tokens[static_cast<size_t>(i)] * VOCAB + tokens[static_cast<size_t>(i) + 1]];
      }
    }
  });
  std::fill(total.begin(), total.end(), 0u);
  for (int strip = 0; strip < strips; ++strip) {
    for (size_t bin = 0; bin < BINS; ++bin) total[bin] += tables[static_cast<size_t>(strip)][bin];
  }
  return find_best_pair_sequential(total.data(), VOCAB);
}

// Private tables; the combine by ranges of bins also finds the best pair of its range.
PairCount stepFused(ThreadPool& pool, const std::vector<TokenId>& tokens,
                    std::vector<std::vector<unsigned int>>& tables, std::vector<unsigned int>& total) {
  const int positions = static_cast<int>(tokens.size()) - 1;
  const int strips = static_cast<int>(std::min<size_t>(pool.size(), tables.size()));
  const int chunk = (positions + strips - 1) / strips;
  parallelFor(pool, 0, strips, [&](int a, int b) {
    for (int strip = a; strip < b; ++strip) {
      std::vector<unsigned int>& table = tables[static_cast<size_t>(strip)];
      std::fill(table.begin(), table.end(), 0u);
      const int to = std::min(positions, (strip + 1) * chunk);
      for (int i = strip * chunk; i < to; ++i) {
        ++table[tokens[static_cast<size_t>(i)] * VOCAB + tokens[static_cast<size_t>(i) + 1]];
      }
    }
  });
  const int ranges = static_cast<int>(pool.size());
  std::vector<PairCount> partial(static_cast<size_t>(ranges), PairCount{0, 0, 0});
  const int binChunk = static_cast<int>((BINS + static_cast<size_t>(ranges) - 1) / static_cast<size_t>(ranges));
  parallelFor(pool, 0, ranges, [&](int a, int b) {
    for (int range = a; range < b; ++range) {
      const size_t from = static_cast<size_t>(range) * static_cast<size_t>(binChunk);
      const size_t to = std::min(BINS, from + static_cast<size_t>(binChunk));
      PairCount best = {0, 0, 0};
      for (size_t bin = from; bin < to; ++bin) {
        unsigned int sum = 0;
        for (int strip = 0; strip < strips; ++strip) sum += tables[static_cast<size_t>(strip)][bin];
        total[bin] = sum;
        const PairCount candidate = {static_cast<TokenId>(bin / VOCAB), static_cast<TokenId>(bin % VOCAB), sum};
        if (pair_beats(candidate, best)) best = candidate;
      }
      partial[static_cast<size_t>(range)] = best;
    }
  });
  PairCount best = {0, 0, 0};
  for (const PairCount& candidate : partial) {
    if (pair_beats(candidate, best)) best = candidate;
  }
  return best;
}

}  // namespace

int main(int argumentCount, char** arguments) {
  try {
    std::string corpusPath = "data/corpus.txt";
    std::string threadList = "2,4,8,16";
    int runs = 10;
    int warmup = 3;
    for (int index = 1; index + 1 < argumentCount; index += 2) {
      const std::string name = arguments[index];
      const std::string value = arguments[index + 1];
      if (name == "--corpus") corpusPath = value;
      else if (name == "--threads") threadList = value;
      else if (name == "--runs") runs = std::atoi(value.c_str());
      else if (name == "--warmup") warmup = std::atoi(value.c_str());
      else {
        std::fprintf(stderr, "usage: bench_pair_counting [--corpus PATH] [--runs N] [--warmup N] [--threads 2,4,8,16]\n");
        return 2;
      }
    }
    const std::string corpus = readWholeFile(corpusPath);

    std::printf("median ms of one round step (clear + count + best pair), table %u x %u\n", VOCAB, VOCAB);
    for (const unsigned int merges : {0u, 300u, 700u}) {
      // The text after `merges` merges (for 0, the raw bytes).
      const std::vector<TokenId> tokens = merges == 0 ? bytesToTokens(corpus) : trainBpe(corpus, merges).finalTokens;
      std::printf("\nstate after %u merges: %zu tokens\n", merges, tokens.size());
      std::printf("  %-10s %8s %10s\n", "design", "threads", "median ms");

      std::vector<unsigned int> table(BINS);
      PairCount expected{0, 0, 0};
      const Stats seq = bench::measure(
          [&] {
            std::fill(table.begin(), table.end(), 0u);
            count_pairs_sequential(tokens.data(), static_cast<unsigned int>(tokens.size()), VOCAB, table.data());
            expected = find_best_pair_sequential(table.data(), VOCAB);
          },
          warmup, runs);
      std::printf("  %-10s %8d %10.2f\n", "seq", 1, seq.median);

      for (const int threads : parseList(threadList)) {
        ThreadPool pool(static_cast<size_t>(threads));
        std::vector<std::atomic<unsigned int>> atomics(BINS);
        std::vector<std::vector<unsigned int>> tables(static_cast<size_t>(threads), std::vector<unsigned int>(BINS));
        std::vector<unsigned int> total(BINS);
        PairCountWorkspace workspace;
        PairCount got{0, 0, 0};

        const auto report = [&](const char* design, const Stats& stats) {
          if (!same(got, expected)) {
            std::fprintf(stderr, "design %s gave a different best pair\n", design);
            std::exit(1);
          }
          std::printf("  %-10s %8d %10.2f\n", design, threads, stats.median);
        };
        report("atomic", bench::measure([&] { got = stepAtomic(pool, tokens, atomics, total); }, warmup, runs));
        report("private", bench::measure([&] { got = stepPrivateSerialCombine(pool, tokens, tables, total); }, warmup, runs));
        report("private-pc", bench::measure(
                                 [&] {
                                   parallelFor(pool, 0, static_cast<int>(BINS), [&](int from, int to) {
                                     std::fill(total.begin() + from, total.begin() + to, 0u);
                                   });
                                   count_pairs_parallel(pool, tokens.data(), static_cast<unsigned int>(tokens.size()), VOCAB,
                                                        total.data(), workspace);
                                   got = find_best_pair_parallel(pool, total.data(), VOCAB);
                                 },
                                 warmup, runs));
        report("fused", bench::measure([&] { got = stepFused(pool, tokens, tables, total); }, warmup, runs));
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
