#include "test_framework.h"
#include "tokenizer/bpe_tokenizer.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using tinyllm::BpeTokenizer;
using tinyllm::MergeRule;
using tinyllm::PairCount;
using tinyllm::TokenId;
using tinyllm::TrainingResult;

namespace {

using TokenSequence = std::vector<TokenId>;

constexpr TokenId kByteA = 97;
constexpr TokenId kByteC = 99;
constexpr TokenId kByteS = 115;
constexpr TokenId kByteSpace = 32;

std::string temporaryFilePath(const std::string& name) {
  return (std::filesystem::temp_directory_path() / ("tinyllm_test_" + name)).string();
}

bool sameMerge(const MergeRule& rule, TokenId left, TokenId right) {
  return rule.left == left && rule.right == right;
}

std::string readWholeFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

// Wrappers that hand a vector to the pointer-based building blocks.
std::vector<unsigned int> countPairsOf(const TokenSequence& tokens, unsigned int vocabSize) {
  std::vector<unsigned int> pairCounts(vocabSize * vocabSize, 0);
  tinyllm::count_pairs_sequential(tokens.data(), static_cast<unsigned int>(tokens.size()), vocabSize,
                                  pairCounts.data());
  return pairCounts;
}

TokenSequence mergedCopyOf(const TokenSequence& tokens, TokenId left, TokenId right, TokenId newToken) {
  TokenSequence merged(tokens.size());
  const unsigned int count = tinyllm::merge_pair_sequential(
      tokens.data(), merged.data(), static_cast<unsigned int>(tokens.size()), left, right, newToken);
  merged.resize(count);
  return merged;
}

}  // namespace

TEST(count_pairs_counts_every_position_including_overlapping) {
  // "a a a" holds the pair (a,a) at positions 0-1 and 1-2: it counts twice.
  const unsigned int vocabSize = 258;
  const std::vector<unsigned int> pairCounts = countPairsOf({kByteA, kByteA, kByteA}, vocabSize);
  EXPECT_EQ(pairCounts[kByteA * vocabSize + kByteA], 2u);
}

TEST(count_pairs_adds_to_the_table_like_a_histogram) {
  const unsigned int vocabSize = 258;
  std::vector<unsigned int> pairCounts(vocabSize * vocabSize, 0);
  const TokenSequence tokens = {kByteA, kByteC, kByteA, kByteC};
  tinyllm::count_pairs_sequential(tokens.data(), 4, vocabSize, pairCounts.data());
  EXPECT_EQ(pairCounts[kByteA * vocabSize + kByteC], 2u);
  EXPECT_EQ(pairCounts[kByteC * vocabSize + kByteA], 1u);
  EXPECT_EQ(pairCounts[kByteC * vocabSize + kByteC], 0u);
}

TEST(find_best_pair_breaks_ties_with_the_smallest_pair) {
  const unsigned int vocabSize = 258;
  std::vector<unsigned int> pairCounts(vocabSize * vocabSize, 0);
  pairCounts[200 * vocabSize + 5] = 7;    // (200,5)
  pairCounts[100 * vocabSize + 250] = 7;  // (100,250): smaller left id wins
  pairCounts[100 * vocabSize + 251] = 7;  // same left, larger right id loses
  const PairCount best = tinyllm::find_best_pair_sequential(pairCounts.data(), vocabSize);
  EXPECT_EQ(best.left, 100);
  EXPECT_EQ(best.right, 250);
  EXPECT_EQ(best.count, 7u);
}

TEST(find_best_pair_prefers_a_higher_count_over_a_smaller_pair) {
  const unsigned int vocabSize = 258;
  std::vector<unsigned int> pairCounts(vocabSize * vocabSize, 0);
  pairCounts[1 * vocabSize + 1] = 3;
  pairCounts[200 * vocabSize + 5] = 4;
  const PairCount best = tinyllm::find_best_pair_sequential(pairCounts.data(), vocabSize);
  EXPECT_EQ(best.left, 200);
  EXPECT_EQ(best.right, 5);
  EXPECT_EQ(best.count, 4u);
}

TEST(find_best_pair_of_an_empty_table_has_count_zero) {
  const unsigned int vocabSize = 258;
  const std::vector<unsigned int> pairCounts(vocabSize * vocabSize, 0);
  EXPECT_EQ(tinyllm::find_best_pair_sequential(pairCounts.data(), vocabSize).count, 0u);
}

TEST(pair_beats_is_the_same_whatever_the_order_of_the_arguments) {
  const PairCount lowCount = {1, 1, 3};
  const PairCount highCount = {200, 5, 4};
  const PairCount smallerPair = {100, 250, 4};
  EXPECT_TRUE(tinyllm::pair_beats(highCount, lowCount) && !tinyllm::pair_beats(lowCount, highCount));
  EXPECT_TRUE(tinyllm::pair_beats(smallerPair, highCount) && !tinyllm::pair_beats(highCount, smallerPair));
}

TEST(merge_pair_is_non_overlapping_left_to_right) {
  // "a a a": the first pair is taken, the second a stays alone.
  EXPECT_TRUE((mergedCopyOf({kByteA, kByteA, kByteA}, kByteA, kByteA, 256) == TokenSequence{256, kByteA}));
  EXPECT_TRUE((mergedCopyOf({kByteA, kByteA, kByteA, kByteA}, kByteA, kByteA, 256) == TokenSequence{256, 256}));
  EXPECT_TRUE((mergedCopyOf({kByteC, kByteA, kByteS, kByteA, kByteS}, kByteA, kByteS, 256) ==
               TokenSequence{kByteC, 256, 256}));
}

TEST(merge_pair_leaves_a_sequence_without_the_pair_untouched) {
  EXPECT_TRUE((mergedCopyOf({kByteC, kByteA}, kByteS, kByteS, 256) == TokenSequence{kByteC, kByteA}));
  EXPECT_TRUE(mergedCopyOf({}, kByteA, kByteA, 256).empty());
}


TEST(train_toy_corpus_casa_casas) {
  const TrainingResult result = tinyllm::trainBpe("casa casas", 10);
  EXPECT_EQ(result.merges.size(), 2u);
  EXPECT_TRUE(sameMerge(result.merges[0], kByteA, kByteS));  // token 256 = "as"
  EXPECT_TRUE(sameMerge(result.merges[1], kByteC, 256));     // token 257 = "cas"
  EXPECT_EQ(result.mergeCounts.size(), 2u);
  EXPECT_EQ(result.mergeCounts[0], 3u);
  EXPECT_EQ(result.mergeCounts[1], 2u);
  EXPECT_TRUE((result.finalTokens == TokenSequence{257, kByteA, kByteSpace, 257, 256}));
}

TEST(train_stops_when_the_best_pair_appears_only_once) {
  // Every pair of "abcd" appears once: nothing is worth merging.
  const TrainingResult result = tinyllm::trainBpe("abcd", 5);
  EXPECT_EQ(result.merges.size(), 0u);
  EXPECT_EQ(result.finalTokens.size(), 4u);
}

TEST(train_respects_the_requested_number_of_merges) {
  const TrainingResult result = tinyllm::trainBpe("casa casas", 1);
  EXPECT_EQ(result.merges.size(), 1u);
  EXPECT_TRUE((result.finalTokens == TokenSequence{kByteC, 256, kByteA, kByteSpace, kByteC, 256, 256}));
}

TEST(train_with_zero_merges_keeps_the_raw_bytes) {
  const TrainingResult result = tinyllm::trainBpe("aa", 0);
  EXPECT_EQ(result.merges.size(), 0u);
  EXPECT_TRUE((result.finalTokens == TokenSequence{kByteA, kByteA}));
}

TEST(train_tie_break_picks_the_smallest_pair_whatever_the_text_order) {
  // (a,b) and (c,d) both appear twice, every other pair once; the smaller pair, (a,b) = (97,98), goes first.
  const TrainingResult abFirst = tinyllm::trainBpe("abxcdyabzcd", 1);
  const TrainingResult cdFirst = tinyllm::trainBpe("cdxabycdzab", 1);
  EXPECT_TRUE(sameMerge(abFirst.merges[0], 97, 98));
  EXPECT_TRUE(sameMerge(cdFirst.merges[0], 97, 98));
}

TEST(train_overlap_cases) {
  // "aaaa": (a,a) appears 3 times; the merge gives [aa][aa].
  const TrainingResult four = tinyllm::trainBpe("aaaa", 5);
  EXPECT_EQ(four.merges.size(), 1u);
  EXPECT_EQ(four.mergeCounts[0], 3u);
  EXPECT_TRUE((four.finalTokens == TokenSequence{256, 256}));

  // "aaa": (a,a) appears twice (overlapping); the merge gives [aa] a.
  const TrainingResult three = tinyllm::trainBpe("aaa", 5);
  EXPECT_EQ(three.merges.size(), 1u);
  EXPECT_EQ(three.mergeCounts[0], 2u);
  EXPECT_TRUE((three.finalTokens == TokenSequence{256, kByteA}));
}

TEST(encode_of_the_training_text_reproduces_the_training_sequence) {
  const std::string trainingText =
      "casa casas\n"
      "La casa de la nación: ¿qué piña? ¡Sí! aaaa aaa abab\n"
      "casa casas casa casas la la la la\n";
  const TrainingResult result = tinyllm::trainBpe(trainingText, 40);
  const BpeTokenizer tokenizer(result.merges);
  EXPECT_TRUE(tokenizer.encode(trainingText) == result.finalTokens);

  const TrainingResult toy = tinyllm::trainBpe("casa casas", 10);
  EXPECT_TRUE(BpeTokenizer(toy.merges).encode("casa casas") == toy.finalTokens);
}

TEST(encode_a_new_prompt_with_the_toy_merges) {
  const TrainingResult result = tinyllm::trainBpe("casa casas", 10);
  const BpeTokenizer tokenizer(result.merges);
  EXPECT_TRUE((tokenizer.encode("casas") == TokenSequence{257, 256}));
  EXPECT_EQ(tokenizer.decode({257, 256}), std::string("casas"));
}

TEST(encode_decode_round_trip_with_utf8_text) {
  const std::string text = "El niño comió piña: ¿qué hará? ¡Más allá! áéíóú ñ Ñ";
  const TrainingResult result = tinyllm::trainBpe(text + text, 30);
  const BpeTokenizer tokenizer(result.merges);
  EXPECT_EQ(tokenizer.decode(tokenizer.encode(text)), text);
}

TEST(encode_decode_round_trip_with_bytes_unseen_in_training) {
  // Training text is plain ASCII; the prompt holds every one of the 256 byte values.
  const TrainingResult result = tinyllm::trainBpe("hello hello hello world", 10);
  const BpeTokenizer tokenizer(result.merges);
  std::string everyByte;
  for (int value = 0; value < 256; ++value) {
    everyByte.push_back(static_cast<char>(value));
  }
  EXPECT_EQ(tokenizer.decode(tokenizer.encode(everyByte)), everyByte);
  EXPECT_EQ(tokenizer.encode("").size(), 0u);
}

TEST(decode_joins_bytes_before_interpreting_utf8) {
  // "á" is the two bytes 195 161. A token may hold only the first one.
  const BpeTokenizer tokenizer(std::vector<MergeRule>{});
  const std::string firstHalf = tokenizer.decode({195});
  EXPECT_EQ(firstHalf.size(), 1u);
  EXPECT_EQ(static_cast<unsigned char>(firstHalf[0]), 195);
  EXPECT_EQ(tokenizer.decode({195, 161}), std::string("\xC3\xA1"));
  EXPECT_EQ(tokenizer.decode({195}) + tokenizer.decode({161}), std::string("\xC3\xA1"));
}

TEST(decode_rejects_a_token_outside_the_vocabulary) {
  const BpeTokenizer tokenizer(std::vector<MergeRule>{});
  bool rejected = false;
  try {
    tokenizer.decode({256});
  } catch (const std::out_of_range&) {
    rejected = true;
  }
  EXPECT_TRUE(rejected);
}

TEST(token_bytes_expand_each_merge_into_its_two_halves) {
  const TrainingResult result = tinyllm::trainBpe("casa casas", 10);
  const BpeTokenizer tokenizer(result.merges);
  EXPECT_EQ(tokenizer.vocabSize(), 258u);
  EXPECT_EQ(tokenizer.tokenBytes(256), std::string("as"));
  EXPECT_EQ(tokenizer.tokenBytes(257), std::string("cas"));
  EXPECT_EQ(tokenizer.tokenBytes(kByteA), std::string("a"));
}

TEST(save_and_load_merges_round_trip) {
  const TrainingResult result = tinyllm::trainBpe("casa casas", 10);
  const std::string path = temporaryFilePath("merges.txt");
  tinyllm::saveMerges(path, result.merges);
  EXPECT_EQ(readWholeFile(path), std::string("97 115\n99 256\n"));
  const std::vector<MergeRule> loaded = tinyllm::loadMerges(path);
  EXPECT_EQ(loaded.size(), result.merges.size());
  for (size_t index = 0; index < loaded.size(); ++index) {
    EXPECT_TRUE(sameMerge(loaded[index], result.merges[index].left, result.merges[index].right));
  }
  std::filesystem::remove(path);
}

TEST(load_merges_rejects_a_token_that_does_not_exist_yet) {
  // Line 0 defines token 256, so it can only use ids 0..255.
  const std::string path = temporaryFilePath("bad_merges.txt");
  {
    std::ofstream output(path);
    output << "97 256\n";
  }
  bool rejected = false;
  try {
    tinyllm::loadMerges(path);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  EXPECT_TRUE(rejected);
  std::filesystem::remove(path);
}

TEST(load_merges_rejects_a_missing_file) {
  bool rejected = false;
  try {
    tinyllm::loadMerges(temporaryFilePath("does_not_exist.txt"));
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  EXPECT_TRUE(rejected);
}

TEST(escape_bytes_shows_every_byte_printably) {
  EXPECT_EQ(tinyllm::escapeBytesForDisplay("casa"), std::string("casa"));
  EXPECT_EQ(tinyllm::escapeBytesForDisplay("a\nb"), std::string("a\\nb"));
  EXPECT_EQ(tinyllm::escapeBytesForDisplay("\\"), std::string("\\\\"));
  EXPECT_EQ(tinyllm::escapeBytesForDisplay(std::string(1, static_cast<char>(195))), std::string("\\xc3"));
  EXPECT_EQ(tinyllm::escapeBytesForDisplay(std::string(1, '\0')), std::string("\\x00"));
}

TEST(write_vocab_lists_one_line_per_token) {
  const TrainingResult result = tinyllm::trainBpe("casa casas", 10);
  const BpeTokenizer tokenizer(result.merges);
  const std::string path = temporaryFilePath("vocab.txt");
  tinyllm::writeVocab(path, tokenizer);
  const std::string content = readWholeFile(path);
  EXPECT_TRUE(content.find("97\ta\n") != std::string::npos);
  EXPECT_TRUE(content.find("195\t\\xc3\n") != std::string::npos);
  EXPECT_TRUE(content.find("256\tas\n") != std::string::npos);
  EXPECT_TRUE(content.size() > 0 && content.substr(content.size() - 8) == "257\tcas\n");
  std::filesystem::remove(path);
}

TEST(token_file_is_flat_little_endian_uint16) {
  const std::string path = temporaryFilePath("tokens.bin");
  tinyllm::writeTokenFile(path, {1, 258, 1023});
  EXPECT_EQ(readWholeFile(path), std::string("\x01\x00\x02\x01\xFF\x03", 6));
  const TokenSequence loaded = tinyllm::readTokenFile(path);
  EXPECT_TRUE((loaded == TokenSequence{1, 258, 1023}));
  std::filesystem::remove(path);
}

TEST(train_rejects_a_vocabulary_that_does_not_fit_in_uint16) {
  bool rejected = false;
  try {
    tinyllm::trainBpe("aaaa", 70000);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  EXPECT_TRUE(rejected);
}

TEST(merges_beyond_the_largest_vocabulary_are_rejected) {
  const size_t maxMerges = tinyllm::MAX_VOCAB_SIZE - tinyllm::NUM_BYTE_TOKENS;
  // "a a" repeated: valid merge by merge, only the count is wrong.
  const std::vector<MergeRule> atTheLimit(maxMerges, MergeRule{kByteA, kByteA});
  BpeTokenizer accepted(atTheLimit);
  EXPECT_EQ(accepted.vocabSize(), tinyllm::MAX_VOCAB_SIZE);

  std::vector<MergeRule> tooMany = atTheLimit;
  tooMany.push_back(MergeRule{kByteA, kByteA});
  bool rejected = false;
  try {
    BpeTokenizer tokenizer(tooMany);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  EXPECT_TRUE(rejected);

  const std::string path = temporaryFilePath("too_many_merges.txt");
  {
    std::ofstream output(path);
    for (size_t i = 0; i < tooMany.size(); ++i) {
      output << "97 97\n";
    }
  }
  rejected = false;
  try {
    tinyllm::loadMerges(path);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  EXPECT_TRUE(rejected);
  std::filesystem::remove(path);
}

namespace {

// Merge k reuses token 256 + k - 1 on both sides, so token 256 + k has 2^(k + 1) bytes.
std::vector<MergeRule> doublingMerges(size_t count) {
  std::vector<MergeRule> merges;
  for (size_t k = 0; k < count; ++k) {
    const TokenId previous = k == 0 ? kByteA : static_cast<TokenId>(tinyllm::NUM_BYTE_TOKENS + k - 1);
    merges.push_back(MergeRule{previous, previous});
  }
  return merges;
}

}  // namespace

TEST(a_merged_token_longer_than_the_byte_limit_is_rejected) {
  // 12 merges end in a token of exactly MAX_TOKEN_BYTES (4096) bytes: accepted. The 13th would give 8192.
  const size_t lastAllowed = 12;
  BpeTokenizer accepted(doublingMerges(lastAllowed));
  EXPECT_EQ(accepted.tokenBytes(static_cast<TokenId>(tinyllm::NUM_BYTE_TOKENS + lastAllowed - 1)).size(),
            tinyllm::MAX_TOKEN_BYTES);

  bool rejected = false;
  try {
    BpeTokenizer tokenizer(doublingMerges(lastAllowed + 1));
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  EXPECT_TRUE(rejected);

  // The same hostile file is refused while reading, before anyone builds the strings.
  const std::string path = temporaryFilePath("doubling_merges.txt");
  tinyllm::saveMerges(path, doublingMerges(lastAllowed));
  EXPECT_EQ(tinyllm::loadMerges(path).size(), lastAllowed);
  tinyllm::saveMerges(path, doublingMerges(40));  // would be 2^41 bytes
  rejected = false;
  try {
    tinyllm::loadMerges(path);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  EXPECT_TRUE(rejected);
  std::filesystem::remove(path);
}

int main() {
  return RUN_ALL_TESTS();
}
