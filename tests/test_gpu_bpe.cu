// Unit tests of the GPU BPE tokenizer (src/tokenizer/gpu_bpe.cu) against the CPU tokenizer
// (src/tokenizer/bpe_tokenizer.cpp). Every kernel is compared with its CPU counterpart for both versions (Naive and
// Optimized), then the whole training (merges, counts and final tokens) and the whole encoding are compared with ==.
// Nothing is approximate: the GPU must give the CPU's integers.
//
// The same source runs on a real GPU (nvcc) and, without CUDA, as plain C++ with cuda_compat.h emulating the
// launches with threads (D7). The emulation is slow (every launch starts one OS thread per CUDA thread), so the
// training tests use fewer merges and a shorter prefix of the corpus there. Sizes can be changed with
//   TINYLLM_BPE_MERGES=N        merges of the corpus tests (default 768 on a GPU, 12 emulated)
//   TINYLLM_BPE_CORPUS_BYTES=N  bytes of the corpus used by the training tests (default whole file on a GPU,
//                               1500 emulated)
//   TINYLLM_BPE_FULL=0|1       train on the whole corpus with 256, 512 and 768 merges (default 1 on a GPU, 0 emulated)

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_compat.h"
#include "gpu_test_support.h"
#include "sampling/gpu_sampling.h"
#include "test_framework.h"
#include "tokenizer/bpe_tokenizer.h"
#include "tokenizer/gpu_bpe.h"

using namespace tinyllm;

namespace {

using TokenSequence = std::vector<TokenId>;

const char* const CORPUS_PATH = "data/corpus.txt";
const char* const MERGES_PATH = "data/tokenizer/merges.txt";

const GpuImpl IMPLS[] = {GpuImpl::Naive, GpuImpl::Optimized};

const char* nameOf(GpuImpl impl) {
  return impl == GpuImpl::Naive ? "naive" : "optimized";
}

unsigned int envNumber(const char* name, unsigned int fallback) {
  const char* text = std::getenv(name);
  const long value = text == nullptr ? 0 : std::atol(text);
  return value > 0 ? static_cast<unsigned int>(value) : fallback;
}

#ifdef __CUDACC__
constexpr unsigned int DEFAULT_MERGES = 768;
constexpr unsigned int DEFAULT_CORPUS_BYTES = 0;  // 0 = the whole file
#else
constexpr unsigned int DEFAULT_MERGES = 12;
constexpr unsigned int DEFAULT_CORPUS_BYTES = 1500;
#endif

std::string readWholeFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

// ---- The GPU functions on host vectors ----

std::vector<unsigned int> countGpu(GpuImpl impl, const TokenSequence& tokens, unsigned int vocab) {
  gputest::DeviceBuffer<TokenId> d_tokens(tokens);
  gputest::DeviceBuffer<unsigned int> d_counts(static_cast<size_t>(vocab) * vocab);
  gpu_count_pairs(impl, d_tokens.get(), static_cast<unsigned int>(tokens.size()), vocab, d_counts.get());
  return d_counts.toHost();
}

std::vector<unsigned int> countCpu(const TokenSequence& tokens, unsigned int vocab) {
  std::vector<unsigned int> counts(static_cast<size_t>(vocab) * vocab, 0);
  count_pairs_sequential(tokens.data(), static_cast<unsigned int>(tokens.size()), vocab, counts.data());
  return counts;
}

PairCount bestGpu(GpuImpl impl, const std::vector<unsigned int>& table, unsigned int vocab) {
  gputest::DeviceBuffer<unsigned int> d_counts(table);
  return gpu_find_best_pair(impl, d_counts.get(), vocab);
}

bool samePair(const PairCount& a, const PairCount& b) {
  return a.left == b.left && a.right == b.right && a.count == b.count;
}

TokenSequence mergeGpu(GpuImpl impl, const TokenSequence& tokens, TokenId left, TokenId right, TokenId newToken) {
  gputest::DeviceBuffer<TokenId> d_in(tokens);
  gputest::DeviceBuffer<TokenId> d_out(tokens.size());
  const unsigned int count = gpu_merge_pair(impl, d_in.get(), d_out.get(), static_cast<unsigned int>(tokens.size()),
                                            left, right, newToken);
  TokenSequence out = d_out.toHost();
  EXPECT_TRUE(count <= tokens.size());
  out.resize(std::min<size_t>(count, out.size()));
  return out;
}

TokenSequence mergeCpu(const TokenSequence& tokens, TokenId left, TokenId right, TokenId newToken) {
  TokenSequence out(tokens.size());
  const unsigned int count = merge_pair_sequential(tokens.data(), out.data(), static_cast<unsigned int>(tokens.size()),
                                                   left, right, newToken);
  out.resize(count);
  return out;
}

// Every sequence of `length` tokens over the alphabet 0 .. alphabet - 1 (the number written in base `alphabet`).
TokenSequence sequenceNumber(unsigned long long number, unsigned int length, unsigned int alphabet) {
  TokenSequence tokens(length);
  for (unsigned int position = 0; position < length; ++position) {
    tokens[position] = static_cast<TokenId>(number % alphabet);
    number /= alphabet;
  }
  return tokens;
}

TokenSequence randomTokens(std::mt19937& generator, size_t length, unsigned int alphabet) {
  TokenSequence tokens(length);
  for (TokenId& token : tokens) {
    token = static_cast<TokenId>(generator() % alphabet);
  }
  return tokens;
}

TokenSequence runOf(TokenId token, size_t length) {
  return TokenSequence(length, token);
}

TokenSequence concat(std::initializer_list<TokenSequence> parts) {
  TokenSequence all;
  for (const TokenSequence& part : parts) {
    all.insert(all.end(), part.begin(), part.end());
  }
  return all;
}

void expectSameMerge(GpuImpl impl, const TokenSequence& tokens, TokenId left, TokenId right, TokenId newToken,
                     const char* what) {
  const TokenSequence expected = mergeCpu(tokens, left, right, newToken);
  const TokenSequence actual = mergeGpu(impl, tokens, left, right, newToken);
  if (actual != expected) {
    std::fprintf(stderr, "    merge differs (%s, %s): %zu tokens, pair (%u, %u), expected %zu tokens, got %zu\n",
                 nameOf(impl), what, tokens.size(), static_cast<unsigned>(left), static_cast<unsigned>(right),
                 expected.size(), actual.size());
  }
  EXPECT_TRUE(actual == expected);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Scan (the building block of the merge)
// ---------------------------------------------------------------------------------------------------------------

TEST(scan_sum_matches_std_inclusive_scan_at_tile_boundaries) {
  const unsigned int tile = GPU_BPE_SCAN_TILE;
  // Lengths around one tile, several tiles, and more than tile^2 (three levels: the sums of the sums need a scan too).
  std::vector<unsigned int> sizes = {0, 1, tile - 1, tile, tile + 1, 3 * tile + 5, tile * tile + tile + 7};
  for (const GpuImpl impl : IMPLS) {
    for (const unsigned int n : sizes) {
      std::mt19937 generator(n + 1);
      std::vector<int> values(n);
      for (int& value : values) {
        value = static_cast<int>(generator() % 4);
      }
      std::vector<int> expected(n);
      std::inclusive_scan(values.begin(), values.end(), expected.begin());
      gputest::DeviceBuffer<int> d_in(values);
      gputest::DeviceBuffer<int> d_out(n);
      gpu_inclusive_scan(impl, GpuScanOp::Sum, d_in.get(), d_out.get(), n);
      EXPECT_TRUE(d_out.toHost() == expected);
      if (d_out.toHost() != expected) {
        std::fprintf(stderr, "    scan sum differs (%s, n = %u)\n", nameOf(impl), n);
      }
    }
  }
}

TEST(scan_max_matches_running_maximum_at_tile_boundaries) {
  const unsigned int tile = GPU_BPE_SCAN_TILE;
  std::vector<unsigned int> sizes = {1, tile + 1, 3 * tile + 5, tile * tile + tile + 7};
  for (const GpuImpl impl : IMPLS) {
    for (const unsigned int n : sizes) {
      std::mt19937 generator(n + 7);
      std::vector<int> values(n);
      for (int& value : values) {
        value = generator() % 3 == 0 ? static_cast<int>(generator() % 100000) : 0;
      }
      std::vector<int> expected(n);
      int running = 0;
      for (unsigned int i = 0; i < n; ++i) {
        running = std::max(running, values[i]);
        expected[i] = running;
      }
      gputest::DeviceBuffer<int> d_in(values);
      gputest::DeviceBuffer<int> d_out(n);
      gpu_inclusive_scan(impl, GpuScanOp::Max, d_in.get(), d_out.get(), n);
      EXPECT_TRUE(d_out.toHost() == expected);
      if (d_out.toHost() != expected) {
        std::fprintf(stderr, "    scan max differs (%s, n = %u)\n", nameOf(impl), n);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Pair counting (histogram)
// ---------------------------------------------------------------------------------------------------------------

TEST(count_pairs_matches_cpu_on_random_texts) {
  const unsigned int block = GPU_BPE_COUNT_POSITIONS_PER_BLOCK;
  // Lengths: nothing to count, one pair, around the positions of one block, several blocks.
  const std::vector<size_t> lengths = {0, 1, 3, 100, block, block + 1, 2 * block + 17};
  const std::vector<unsigned int> alphabets = {2, 40, 300};
  for (const GpuImpl impl : IMPLS) {
    for (const size_t length : lengths) {
      for (const unsigned int alphabet : alphabets) {
        std::mt19937 generator(static_cast<unsigned>(length * 31 + alphabet));
        const unsigned int vocab = std::max(alphabet, 2u) + (alphabet % 3);  // vocab not always the alphabet size
        const TokenSequence tokens = randomTokens(generator, length, alphabet);
        const bool same = countGpu(impl, tokens, vocab) == countCpu(tokens, vocab);
        if (!same) {
          std::fprintf(stderr, "    count differs (%s, length %zu, alphabet %u)\n", nameOf(impl), length, alphabet);
        }
        EXPECT_TRUE(same);
      }
    }
  }
}

TEST(count_pairs_survives_a_hash_table_that_overflows) {
  // More distinct pairs in one block than slots in the shared table: the optimized kernel must fall back to the
  // global table for the pairs that do not fit, and still count every position exactly once.
  const unsigned int vocab = 100;  // 10000 possible pairs
  std::vector<TokenId> tokens;
  for (unsigned int left = 0; left < vocab; ++left) {
    for (unsigned int right = 0; right < vocab; ++right) {
      tokens.push_back(static_cast<TokenId>(left));
      tokens.push_back(static_cast<TokenId>(right));
    }
  }
  for (const GpuImpl impl : IMPLS) {
    EXPECT_TRUE(countGpu(impl, tokens, vocab) == countCpu(tokens, vocab));
  }
}

TEST(count_pairs_counts_overlapping_runs_like_the_cpu) {
  // D9: in "a a a a" the pair (a, a) counts 3, not 2.
  for (const GpuImpl impl : IMPLS) {
    const TokenSequence run = runOf(3, 5000);
    const std::vector<unsigned int> counts = countGpu(impl, run, 4);
    EXPECT_EQ(counts[3 * 4 + 3], 4999u);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Best pair (max reduction with the D10 tie-break)
// ---------------------------------------------------------------------------------------------------------------

TEST(best_pair_matches_cpu_with_many_ties) {
  // Tables of 1 to 40 tokens of vocabulary with only four different values, so most maxima are tied and the winner
  // is decided by the tie-break alone (the smallest (left, right)).
  std::mt19937 generator(5);
  for (const GpuImpl impl : IMPLS) {
    for (int trial = 0; trial < 12; ++trial) {
      const unsigned int vocab = 1 + generator() % 40;
      std::vector<unsigned int> table(static_cast<size_t>(vocab) * vocab);
      for (unsigned int& entry : table) {
        entry = (generator() % 4) * 3;
      }
      const PairCount expected = find_best_pair_sequential(table.data(), vocab);
      const PairCount actual = bestGpu(impl, table, vocab);
      if (!samePair(actual, expected)) {
        std::fprintf(stderr, "    best differs (%s, vocab %u): expected (%u, %u) x %u, got (%u, %u) x %u\n", nameOf(impl),
                     vocab, static_cast<unsigned>(expected.left), static_cast<unsigned>(expected.right), expected.count,
                     static_cast<unsigned>(actual.left), static_cast<unsigned>(actual.right), actual.count);
      }
      EXPECT_TRUE(samePair(actual, expected));
    }
  }
}

TEST(best_pair_tie_between_distant_blocks_goes_to_the_smaller_pair) {
  // The same count far apart in a big table: whichever block finishes first, the pair with the smaller
  // (left, right) must win; and a count that needs more than 16 bits must survive the packing.
  const unsigned int vocab = 300;
  for (const GpuImpl impl : IMPLS) {
    std::vector<unsigned int> table(static_cast<size_t>(vocab) * vocab, 1);
    table[250 * vocab + 7] = 70000;
    table[3 * vocab + 299] = 70000;
    table[3 * vocab + 300 - 1 - 5] = 69999;
    PairCount best = bestGpu(impl, table, vocab);
    EXPECT_EQ(best.left, static_cast<TokenId>(3));
    EXPECT_EQ(best.right, static_cast<TokenId>(299));
    EXPECT_EQ(best.count, 70000u);
    // Same count, same left: the smaller right.
    table[3 * vocab + 100] = 70000;
    best = bestGpu(impl, table, vocab);
    EXPECT_EQ(best.right, static_cast<TokenId>(100));
  }
}

TEST(best_pair_of_an_empty_table_is_count_zero) {
  for (const GpuImpl impl : IMPLS) {
    const std::vector<unsigned int> table(17 * 17, 0);
    const PairCount best = bestGpu(impl, table, 17);
    EXPECT_EQ(best.count, 0u);
    EXPECT_EQ(best.left, static_cast<TokenId>(0));
    EXPECT_EQ(best.right, static_cast<TokenId>(0));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Merge (mark + scan + scatter)
// ---------------------------------------------------------------------------------------------------------------

namespace {

// A token that is none of the merged pairs: the sequences of a batch are joined with it, so one launch checks
// thousands of short sequences (each launch of the emulation starts a thread per CUDA thread, so one launch per
// sequence would take minutes) and the sequences land at every alignment against the tiles of the scan.
constexpr TokenId SEPARATOR = 200;

TokenSequence joinWithSeparator(const std::vector<TokenSequence>& sequences) {
  TokenSequence joined;
  for (const TokenSequence& sequence : sequences) {
    joined.insert(joined.end(), sequence.begin(), sequence.end());
    joined.push_back(SEPARATOR);
  }
  return joined;
}

}  // namespace

TEST(merge_matches_cpu_on_every_short_sequence) {
  // Every binary sequence of up to 8 tokens (7 emulated) and every ternary one of up to 5 (4 emulated), all joined with a separator, with
  // the pairs (0, 1), (1, 0), (0, 0), (1, 1), (2, 0) and (2, 2): runs of every length and parity, pairs at both ends
  // of a sequence, and pairs that are absent.
  std::vector<TokenSequence> binary;
  for (unsigned int length = 0; length <= (gputest::REAL_GPU ? 8u : 7u); ++length) {
    for (unsigned long long number = 0; number < (1ull << length); ++number) {
      binary.push_back(sequenceNumber(number, length, 2));
    }
  }
  std::vector<TokenSequence> ternary;
  for (unsigned int length = 0; length <= (gputest::REAL_GPU ? 5u : 4u); ++length) {
    unsigned long long total = 1;
    for (unsigned int i = 0; i < length; ++i) {
      total *= 3;
    }
    for (unsigned long long number = 0; number < total; ++number) {
      ternary.push_back(sequenceNumber(number, length, 3));
    }
  }
  const TokenSequence binaryTokens = joinWithSeparator(binary);
  const TokenSequence ternaryTokens = joinWithSeparator(ternary);
  const std::pair<TokenId, TokenId> pairs[] = {{0, 1}, {1, 0}, {0, 0}, {1, 1}, {2, 0}, {2, 2}};
  for (const GpuImpl impl : IMPLS) {
    for (const auto& pair : pairs) {
      expectSameMerge(impl, binaryTokens, pair.first, pair.second, 9, "binary");
      expectSameMerge(impl, ternaryTokens, pair.first, pair.second, 9, "ternary");
    }
  }
}

TEST(merge_of_a_run_of_the_same_token_takes_pairs_at_even_offsets) {
  // D11: "a a a" becomes [aa] a, "a a a a" becomes [aa] [aa], and so on, for every run length. The lengths cross
  // the tile of the scan many times, so the parity of the offset inside the run is computed across tiles.
  const unsigned int tile = GPU_BPE_SCAN_TILE;
  std::vector<TokenSequence> runs;
  for (unsigned int length = 0; length <= 40; ++length) {
    runs.push_back(runOf(5, length));
  }
  for (const GpuImpl impl : IMPLS) {
    expectSameMerge(impl, joinWithSeparator(runs), 5, 5, 300, "short runs");
    for (const unsigned int length : {tile, tile + 1, 3 * tile + 1, tile * tile + 2}) {
      expectSameMerge(impl, runOf(5, length), 5, 5, 300, "long run");
    }
  }
}

TEST(merge_of_runs_between_other_tokens_restarts_the_parity_in_every_run) {
  // Several runs of different lengths separated by one other token, and runs that start in the middle of a tile.
  const unsigned int tile = GPU_BPE_SCAN_TILE;
  TokenSequence tokens;
  for (unsigned int length = 1; length <= 12; ++length) {
    tokens = concat({tokens, runOf(7, length), TokenSequence{1}});
  }
  tokens = concat({tokens, runOf(7, 2 * tile + 3), TokenSequence{7, 1, 7, 7, 7, 1}, runOf(7, tile - 1)});
  for (const GpuImpl impl : IMPLS) {
    expectSameMerge(impl, tokens, 7, 7, 300, "runs");
    expectSameMerge(impl, tokens, 7, 1, 300, "run then other");
    expectSameMerge(impl, tokens, 1, 7, 300, "other then run");
  }
}

TEST(merge_matches_cpu_on_random_sequences_across_tiles) {
  const unsigned int tile = GPU_BPE_SCAN_TILE;
  std::mt19937 generator(11);
  for (const GpuImpl impl : IMPLS) {
    for (const unsigned int length : {tile - 1, tile + 1, 5 * tile + 3}) {
      for (const unsigned int alphabet : {2u, 20u}) {
        const TokenSequence tokens = randomTokens(generator, length, alphabet);
        expectSameMerge(impl, tokens, 0, 1, 50, "random");
        expectSameMerge(impl, tokens, 1, 1, 50, "random equal");
      }
    }
    // More than tile^2 tokens: the totals of the totals need a third level of the scan.
    const TokenSequence big = randomTokens(generator, tile * tile + 5, 2);
    expectSameMerge(impl, big, 0, 0, 50, "three levels");
  }
}

TEST(merge_returns_the_new_length_and_leaves_the_input_untouched) {
  for (const GpuImpl impl : IMPLS) {
    const TokenSequence tokens = {1, 2, 1, 2, 1, 2, 3, 1, 2};
    gputest::DeviceBuffer<TokenId> d_in(tokens);
    gputest::DeviceBuffer<TokenId> d_out(tokens.size());
    const unsigned int count = gpu_merge_pair(impl, d_in.get(), d_out.get(), static_cast<unsigned int>(tokens.size()), 1,
                                              2, 300);
    EXPECT_EQ(count, 5u);
    EXPECT_TRUE(d_in.toHost() == tokens);
    const TokenSequence out = d_out.toHost();
    EXPECT_TRUE((TokenSequence(out.begin(), out.begin() + 5) == TokenSequence{300, 300, 300, 3, 300}));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Training and encoding
// ---------------------------------------------------------------------------------------------------------------

namespace {

void expectSameTraining(GpuImpl impl, const std::string& text, unsigned int merges, const char* what) {
  const TrainingResult expected = trainBpe(text, merges);
  GpuBpeTimes times;
  const TrainingResult actual = trainBpeGpu(impl, text, merges, &times);
  bool mergesEqual = actual.merges.size() == expected.merges.size();
  for (size_t k = 0; mergesEqual && k < expected.merges.size(); ++k) {
    mergesEqual = actual.merges[k].left == expected.merges[k].left && actual.merges[k].right == expected.merges[k].right;
  }
  if (!mergesEqual) {
    std::fprintf(stderr, "    merges differ (%s, %s): expected %zu, got %zu\n", nameOf(impl), what,
                 expected.merges.size(), actual.merges.size());
  }
  EXPECT_TRUE(mergesEqual);
  EXPECT_TRUE(actual.mergeCounts == expected.mergeCounts);
  EXPECT_TRUE(actual.finalTokens == expected.finalTokens);
  EXPECT_EQ(times.rounds, static_cast<unsigned int>(expected.merges.size()));
}

}  // namespace

TEST(training_matches_cpu_on_crafted_texts) {
  const std::vector<std::string> texts = {
      "aaaa",
      std::string(gputest::REAL_GPU ? 1000 : 300, 'a'),
      "abababababab",
      "the cat sat on the mat. the cat sat on the hat. the bat sat on the mat.",
      "aaabdaaabac aaabdaaabac aaabdaaabac",
      "",
  };
  for (const GpuImpl impl : IMPLS) {
    for (const std::string& text : texts) {
      expectSameTraining(impl, text, gputest::REAL_GPU ? 8 : 4, text.substr(0, 12).c_str());
    }
    // A text with bytes above 127 (UTF-8 accents): tokens are read as unsigned bytes.
    expectSameTraining(impl, "ni\xc3\xb1o \xc3\xa1rbol ni\xc3\xb1o \xc3\xa1rbol ni\xc3\xb1o", 8, "utf8");
  }
}

TEST(training_stops_early_when_no_pair_repeats) {
  // D5: training stops when the best pair appears fewer than 2 times; the GPU must stop at the same round.
  for (const GpuImpl impl : IMPLS) {
    expectSameTraining(impl, "abcdefg", 5, "no repeats");
    expectSameTraining(impl, "abcabc", 10, "stops after a few merges");
  }
}

TEST(training_rejects_a_vocabulary_that_does_not_fit) {
  for (const GpuImpl impl : IMPLS) {
    bool threw = false;
    try {
      trainBpeGpu(impl, "abab", MAX_VOCAB_SIZE);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    EXPECT_TRUE(threw);
  }
}

TEST(training_on_the_corpus_prefix_matches_cpu) {
  const std::string corpus = readWholeFile(CORPUS_PATH);
  if (corpus.empty()) {
    std::printf("      data/corpus.txt not found: skipped\n");
    return;
  }
  const unsigned int merges = envNumber("TINYLLM_BPE_MERGES", DEFAULT_MERGES);
  const unsigned int bytes = envNumber("TINYLLM_BPE_CORPUS_BYTES", DEFAULT_CORPUS_BYTES);
  const std::string prefix = bytes == 0 ? corpus : corpus.substr(0, std::min<size_t>(bytes, corpus.size()));
  for (const GpuImpl impl : IMPLS) {
    expectSameTraining(impl, prefix, merges, "corpus prefix");
  }
}

TEST(training_on_the_whole_corpus_matches_cpu_for_256_512_768_merges) {
  const char* full = std::getenv("TINYLLM_BPE_FULL");
  if (full == nullptr ? !gputest::REAL_GPU : std::string(full) == "0") {
    std::printf("      skipped (TINYLLM_BPE_FULL=1 runs it; emulated it takes hours)\n");
    return;
  }
  const std::string corpus = readWholeFile(CORPUS_PATH);
  if (corpus.empty()) {
    std::printf("      data/corpus.txt not found: skipped\n");
    return;
  }
  for (const GpuImpl impl : IMPLS) {
    for (const unsigned int merges : {256u, 512u, 768u}) {
      expectSameTraining(impl, corpus, merges, "whole corpus");
    }
  }
}

TEST(encoding_matches_cpu_on_crafted_texts) {
  // Merges learned from one text, applied to others (including text the merges never saw and runs).
  const std::string training = "the cat sat on the mat. aaaa aaaaa aaaaaa the the the";
  const TrainingResult trained = trainBpe(training, gputest::REAL_GPU ? 12 : 6);
  const BpeTokenizer tokenizer(trained.merges);
  const std::vector<std::string> texts = {"", "a", "aaaa", "aaaaa", std::string(700, 'a'), "the cat the the the",
                                          "no merges apply to xyz", training, "\xc3\xb1\xc3\xa1 the \xff\x80"};
  for (const GpuImpl impl : IMPLS) {
    for (const std::string& text : texts) {
      const bool same = encodeGpu(impl, trained.merges, text) == tokenizer.encode(text);
      if (!same) {
        std::fprintf(stderr, "    encoding differs (%s) for a text of %zu bytes\n", nameOf(impl), text.size());
      }
      EXPECT_TRUE(same);
    }
    // No merges at all: the tokens are the bytes.
    EXPECT_TRUE(encodeGpu(impl, {}, "abc") == bytesToTokens("abc"));
  }
}

TEST(encoding_rejects_merges_that_use_a_token_that_does_not_exist_yet) {
  for (const GpuImpl impl : IMPLS) {
    bool threw = false;
    try {
      encodeGpu(impl, {MergeRule{256, 1}}, "abc");  // merge 0 may only use ids below 256
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    EXPECT_TRUE(threw);
  }
}

TEST(encoding_the_corpus_with_the_saved_merges_matches_cpu) {
  const std::string corpus = readWholeFile(CORPUS_PATH);
  std::vector<MergeRule> merges;
  try {
    merges = loadMerges(MERGES_PATH);
  } catch (const std::exception&) {
    std::printf("      %s not found: skipped\n", MERGES_PATH);
    return;
  }
  if (corpus.empty()) {
    return;
  }
  const unsigned int bytes = envNumber("TINYLLM_BPE_CORPUS_BYTES", DEFAULT_CORPUS_BYTES);
  const std::string text = bytes == 0 ? corpus : corpus.substr(0, std::min<size_t>(bytes, corpus.size()));
  const unsigned int mergeCount = envNumber("TINYLLM_BPE_MERGES", DEFAULT_MERGES);
  if (merges.size() > mergeCount) {
    merges.resize(mergeCount);
  }
  const BpeTokenizer tokenizer(merges);
  const std::vector<TokenId> expected = tokenizer.encode(text);
  for (const GpuImpl impl : IMPLS) {
    const bool same = encodeGpu(impl, merges, text) == expected;
    if (!same) {
      std::fprintf(stderr, "    encoding of the corpus differs (%s)\n", nameOf(impl));
    }
    EXPECT_TRUE(same);
  }
}

int main() {
  std::printf("backend: %s\n", CUDA_BACKEND);
  return RUN_ALL_TESTS();
}
