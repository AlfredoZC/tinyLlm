// The multithreaded tokenizer (CPU-mt) must give EXACTLY what the sequential one gives, for any number
// of threads: the same pair counts, the same best pair (tie-break included), the same merged sequence,
// the same merges when training and the same tokens when encoding.
//
// The strips are forced to be tiny (min_strip_tokens = 1) so that a strip boundary falls inside small
// crafted texts: a pair that straddles two strips, and runs like "aaaa" where the non-overlapping
// merge of one strip depends on how many tokens of the run the previous strip held. Then the real
// corpus (data/corpus.txt) is trained and encoded with several pool sizes. Run under ThreadSanitizer too.

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "parallel/thread_pool.h"
#include "test_framework.h"
#include "tokenizer/bpe_tokenizer.h"

using namespace tinyllm;

namespace {

using TokenSequence = std::vector<TokenId>;

const char* const CORPUS_PATH = "data/corpus.txt";
const char* const MERGES_PATH = "data/tokenizer/merges.txt";

// Pool sizes of the tests: 1 worker, sizes that do not divide the lengths, and more workers than tokens.
const std::vector<size_t> POOL_SIZES = {1, 2, 3, 5, 16};

std::string readWholeFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

// merge_pair_parallel on vectors; returns the merged sequence.
TokenSequence mergeParallel(ThreadPool& pool, const TokenSequence& tokens, TokenId left, TokenId right,
                            TokenId newToken, unsigned int minStrip) {
  TokenSequence output(tokens.size());
  const unsigned int count = merge_pair_parallel(pool, tokens.data(), output.data(),
                                                 static_cast<unsigned int>(tokens.size()), left, right, newToken,
                                                 minStrip);
  output.resize(count);
  return output;
}

TokenSequence mergeSequential(const TokenSequence& tokens, TokenId left, TokenId right, TokenId newToken) {
  TokenSequence output(tokens.size());
  const unsigned int count = merge_pair_sequential(tokens.data(), output.data(),
                                                   static_cast<unsigned int>(tokens.size()), left, right, newToken);
  output.resize(count);
  return output;
}

// Every sequence of `length` tokens over the alphabet 0 .. alphabet - 1 (number written in base `alphabet`).
TokenSequence sequenceNumber(unsigned long long number, unsigned int length, unsigned int alphabet) {
  TokenSequence tokens(length);
  for (unsigned int position = 0; position < length; ++position) {
    tokens[position] = static_cast<TokenId>(number % alphabet);
    number /= alphabet;
  }
  return tokens;
}

// Counts with the sequential and with the parallel function; returns true if the tables are equal.
bool sameCounts(ThreadPool& pool, PairCountWorkspace& workspace, const TokenSequence& tokens, unsigned int vocab,
                unsigned int minStrip) {
  std::vector<unsigned int> expected(vocab * vocab, 0);
  count_pairs_sequential(tokens.data(), static_cast<unsigned int>(tokens.size()), vocab, expected.data());
  std::vector<unsigned int> actual(vocab * vocab, 0);
  count_pairs_parallel(pool, tokens.data(), static_cast<unsigned int>(tokens.size()), vocab, actual.data(), workspace,
                       minStrip);
  return actual == expected;
}

bool samePair(const PairCount& a, const PairCount& b) {
  return a.left == b.left && a.right == b.right && a.count == b.count;
}

bool sameMerges(const TrainingResult& a, const TrainingResult& b) {
  if (a.merges.size() != b.merges.size() || a.mergeCounts != b.mergeCounts || a.finalTokens != b.finalTokens) {
    return false;
  }
  for (size_t i = 0; i < a.merges.size(); ++i) {
    if (a.merges[i].left != b.merges[i].left || a.merges[i].right != b.merges[i].right) {
      return false;
    }
  }
  return true;
}

}  // namespace

// ---- merge_pair_parallel ----

TEST(merge_parallel_handcrafted_runs_across_a_strip_boundary) {
  // 7 tokens, 2 strips of 4 and 3: the boundary falls inside the run of five a's (positions 1 to 5).
  // The sequential merge takes the pairs at positions 1 and 3 and leaves the a at position 5.
  ThreadPool pool(2);
  const TokenSequence tokens = {7, 0, 0, 0, 0, 0, 7};
  const TokenSequence expected = {7, 300, 300, 0, 7};
  EXPECT_TRUE(mergeSequential(tokens, 0, 0, 300) == expected);
  EXPECT_TRUE(mergeParallel(pool, tokens, 0, 0, 300, 1) == expected);
}

TEST(merge_parallel_pair_that_starts_in_one_strip_and_ends_in_the_next) {
  // Strips of 3 and 3: the pair (1, 2) is at positions 2 and 3, one token on each side of the boundary.
  ThreadPool pool(2);
  const TokenSequence tokens = {5, 5, 1, 2, 5, 5};
  const TokenSequence expected = {5, 5, 300, 5, 5};
  EXPECT_TRUE(mergeParallel(pool, tokens, 1, 2, 300, 1) == expected);
}

TEST(merge_parallel_all_equal_tokens_for_every_length_and_pool_size) {
  // The extreme case of the run: the whole text is one run, every boundary is inside it.
  for (const size_t workers : POOL_SIZES) {
    ThreadPool pool(workers);
    for (unsigned int length = 0; length <= 40; ++length) {
      const TokenSequence tokens(length, 4);
      EXPECT_TRUE(mergeParallel(pool, tokens, 4, 4, 300, 1) == mergeSequential(tokens, 4, 4, 300));
    }
  }
}

TEST(merge_parallel_every_binary_sequence_up_to_length_10) {
  // Exhaustive: 2047 sequences x 4 pairs x 5 pool sizes. It covers every position of a boundary relative to
  // every run length and parity of the pair (a, a) and the pairs that cannot overlap.
  const TokenId newToken = 300;
  for (const size_t workers : POOL_SIZES) {
    ThreadPool pool(workers);
    unsigned int failures = 0;
    for (unsigned int length = 1; length <= 10; ++length) {
      for (unsigned long long number = 0; number < (1ull << length); ++number) {
        const TokenSequence tokens = sequenceNumber(number, length, 2);
        for (TokenId left = 0; left < 2; ++left) {
          for (TokenId right = 0; right < 2; ++right) {
            if (mergeParallel(pool, tokens, left, right, newToken, 1) != mergeSequential(tokens, left, right, newToken)) {
              ++failures;
            }
          }
        }
      }
    }
    EXPECT_EQ(failures, 0u);
  }
}

TEST(merge_parallel_every_ternary_sequence_up_to_length_6) {
  const TokenId newToken = 300;
  for (const size_t workers : {size_t{2}, size_t{3}, size_t{4}}) {
    ThreadPool pool(workers);
    unsigned int failures = 0;
    for (unsigned int length = 1; length <= 6; ++length) {
      unsigned long long total = 1;
      for (unsigned int i = 0; i < length; ++i) total *= 3;
      for (unsigned long long number = 0; number < total; ++number) {
        const TokenSequence tokens = sequenceNumber(number, length, 3);
        for (const MergeRule& rule : {MergeRule{0, 0}, MergeRule{1, 2}, MergeRule{2, 2}, MergeRule{2, 1}}) {
          if (mergeParallel(pool, tokens, rule.left, rule.right, newToken, 1) !=
              mergeSequential(tokens, rule.left, rule.right, newToken)) {
            ++failures;
          }
        }
      }
    }
    EXPECT_EQ(failures, 0u);
  }
}

TEST(merge_parallel_long_random_runs_with_strips_of_4096_tokens) {
  // Long texts built from runs of random length, so some runs are longer than a whole strip.
  std::mt19937 generator(7);
  for (const size_t workers : {size_t{2}, size_t{3}, size_t{7}, size_t{16}}) {
    ThreadPool pool(workers);
    for (int trial = 0; trial < 6; ++trial) {
      TokenSequence tokens;
      while (tokens.size() < 200000) {
        const TokenId token = static_cast<TokenId>(generator() % 3);
        const unsigned int run = 1 + generator() % (trial < 3 ? 40 : 70000);
        tokens.insert(tokens.end(), run, token);
      }
      for (const MergeRule& rule : {MergeRule{0, 0}, MergeRule{1, 1}, MergeRule{0, 1}, MergeRule{2, 0}}) {
        EXPECT_TRUE(mergeParallel(pool, tokens, rule.left, rule.right, 300, 4096) ==
                    mergeSequential(tokens, rule.left, rule.right, 300));
      }
    }
  }
}

TEST(merge_parallel_empty_and_single_token_inputs) {
  ThreadPool pool(4);
  EXPECT_EQ(mergeParallel(pool, {}, 0, 0, 300, 1).size(), 0u);
  EXPECT_TRUE(mergeParallel(pool, {0}, 0, 0, 300, 1) == TokenSequence({0}));
}

// ---- count_pairs_parallel ----

TEST(count_parallel_matches_sequential_on_random_and_degenerate_texts) {
  std::mt19937 generator(11);
  for (const size_t workers : POOL_SIZES) {
    ThreadPool pool(workers);
    PairCountWorkspace workspace;
    for (unsigned int length : {0u, 1u, 2u, 3u, 9u, 100u, 5000u}) {
      TokenSequence random(length);
      for (TokenId& token : random) token = static_cast<TokenId>(generator() % 11);
      EXPECT_TRUE(sameCounts(pool, workspace, random, 11, 1));
      EXPECT_TRUE(sameCounts(pool, workspace, TokenSequence(length, 3), 11, 1));  // one bin gets everything
    }
  }
}

TEST(count_parallel_adds_into_the_table_and_the_workspace_does_not_leak_between_calls) {
  ThreadPool pool(3);
  PairCountWorkspace workspace;
  const TokenSequence first = {1, 2, 1, 2, 1, 2, 1, 2};
  const TokenSequence second = {3, 3, 3};  // no pair in common with the first call
  std::vector<unsigned int> table(16, 0);
  count_pairs_parallel(pool, first.data(), 8, 4, table.data(), workspace, 1);
  count_pairs_parallel(pool, second.data(), 3, 4, table.data(), workspace, 1);
  std::vector<unsigned int> expected(16, 0);
  count_pairs_sequential(first.data(), 8, 4, expected.data());
  count_pairs_sequential(second.data(), 3, 4, expected.data());
  EXPECT_TRUE(table == expected);
  EXPECT_EQ(table[1 * 4 + 2], 4u);
  EXPECT_EQ(table[3 * 4 + 3], 2u);
}

TEST(count_parallel_with_strips_of_2048_tokens_on_a_long_text) {
  std::mt19937 generator(13);
  TokenSequence tokens(300001);
  for (TokenId& token : tokens) token = static_cast<TokenId>(generator() % 40);
  for (const size_t workers : {size_t{2}, size_t{5}, size_t{16}}) {
    ThreadPool pool(workers);
    PairCountWorkspace workspace;
    EXPECT_TRUE(sameCounts(pool, workspace, tokens, 40, 2048));
  }
}

// ---- find_best_pair_parallel ----

TEST(find_best_parallel_matches_sequential_including_ties_between_strips) {
  std::mt19937 generator(17);
  for (const size_t workers : POOL_SIZES) {
    ThreadPool pool(workers);
    for (int trial = 0; trial < 200; ++trial) {
      const unsigned int vocab = 1 + generator() % 12;
      std::vector<unsigned int> table(vocab * vocab);
      for (unsigned int& entry : table) entry = generator() % 4;  // few distinct values: many ties
      EXPECT_TRUE(samePair(find_best_pair_parallel(pool, table.data(), vocab),
                           find_best_pair_sequential(table.data(), vocab)));
    }
  }
}

TEST(find_best_parallel_all_zero_table_gives_count_zero) {
  ThreadPool pool(4);
  const std::vector<unsigned int> table(64, 0);
  EXPECT_EQ(find_best_pair_parallel(pool, table.data(), 8).count, 0u);
}

TEST(find_best_parallel_tie_between_the_first_bins_of_two_strips_takes_the_smaller_pair) {
  // 4 strips of 4 bins in a 4 x 4 table. The same count in bin 13 (last strip) and bin 6 (second strip):
  // the pair of bin 6 = (1, 2) wins no matter which strip finishes first.
  ThreadPool pool(4);
  std::vector<unsigned int> table(16, 0);
  table[13] = 9;
  table[6] = 9;
  const PairCount best = find_best_pair_parallel(pool, table.data(), 4);
  EXPECT_EQ(best.left, 1);
  EXPECT_EQ(best.right, 2);
  EXPECT_EQ(best.count, 9u);
}

// ---- trainBpe and encode with a pool ----

TEST(train_parallel_toy_texts_give_the_same_merges_for_every_pool_size) {
  const std::vector<std::string> texts = {
      "casa casas casa casas",
      "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "aaaa aaaa aaaaa aaaaaa aaaaaaa aaa aa a",
      "abababababababab ababab aabbaabbaabb bbbaaabbbaaa",
      std::string(300, 'z') + "y" + std::string(301, 'z') + "yz" + std::string(7, 'z'),
  };
  for (const std::string& text : texts) {
    const TrainingResult expected = trainBpe(text, 30);
    for (const size_t workers : POOL_SIZES) {
      ThreadPool pool(workers);
      EXPECT_TRUE(sameMerges(trainBpe(text, 30, &pool, 1), expected));
    }
  }
}

TEST(train_parallel_long_runs_cross_the_strips_of_4096_tokens) {
  // 150000 bytes made of runs of a and b (some longer than a strip of 4096 tokens): in the first rounds the
  // pair (a, a) or (b, b) wins and the merge of every strip depends on the parity of the run before it.
  std::mt19937 generator(5);
  std::string text;
  while (text.size() < 150000) {
    text.append(1 + generator() % 30000, (generator() % 2 == 0) ? 'a' : 'b');
    text.append(1 + generator() % 5, 'c');
  }
  const TrainingResult expected = trainBpe(text, 40);
  for (const size_t workers : {size_t{2}, size_t{3}, size_t{16}}) {
    ThreadPool pool(workers);
    EXPECT_TRUE(sameMerges(trainBpe(text, 40, &pool, 4096), expected));
  }
}

TEST(encode_parallel_toy_texts_give_the_same_tokens_for_every_pool_size) {
  const std::string training = "aaaa aaaa abab abab aaab aaab baaa baaa";
  const BpeTokenizer tokenizer(trainBpe(training, 20).merges);
  const std::vector<std::string> texts = {"", "a", "aa", "aaa", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaa", training,
                                          "abababababab aaaaabbbbbaaaaa baaabaaabaaab"};
  for (const std::string& text : texts) {
    const TokenSequence expected = tokenizer.encode(text);
    for (const size_t workers : POOL_SIZES) {
      ThreadPool pool(workers);
      EXPECT_TRUE(tokenizer.encode(text, &pool, 1) == expected);
    }
  }
}

TEST(train_and_encode_parallel_on_the_real_corpus_give_the_sequential_result) {
  const std::string corpus = readWholeFile(CORPUS_PATH);
  if (corpus.empty()) {
    std::printf("    (%s not found: run scripts/get_corpus.sh; this test checks nothing without it)\n", CORPUS_PATH);
    EXPECT_TRUE(false);
    return;
  }
  // 96 merges of the whole corpus (4 MB, so the default strip size gives every worker several strips) ...
  const TrainingResult expectedWhole = trainBpe(corpus, 96);
  for (const size_t workers : {size_t{2}, size_t{5}, size_t{16}}) {
    ThreadPool pool(workers);
    EXPECT_TRUE(sameMerges(trainBpe(corpus, 96, &pool), expectedWhole));
  }
  // ... and all 768 merges of a prefix, where the rare late merges (tiny counts) appear.
  const std::string prefix = corpus.substr(0, 400000);
  const TrainingResult expectedPrefix = trainBpe(prefix, 768);
  for (const size_t workers : {size_t{3}, size_t{16}}) {
    ThreadPool pool(workers);
    EXPECT_TRUE(sameMerges(trainBpe(prefix, 768, &pool, 8192), expectedPrefix));
  }

  // Encoding the whole corpus with the real merges of the project.
  const BpeTokenizer tokenizer(loadMerges(MERGES_PATH));
  const TokenSequence expectedTokens = tokenizer.encode(corpus);
  for (const size_t workers : {size_t{2}, size_t{7}, size_t{16}}) {
    ThreadPool pool(workers);
    EXPECT_TRUE(tokenizer.encode(corpus, &pool) == expectedTokens);
  }
}

int main() {
  return RUN_ALL_TESTS();
}
