#include "tokenizer/bpe_tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace tinyllm {

// ---------------------------------------------------------------------------
// Training building blocks
// ---------------------------------------------------------------------------

std::vector<TokenId> bytesToTokens(const std::string& text) {
  std::vector<TokenId> tokens;
  tokens.reserve(text.size());
  for (const char byte : text) {
    // Go through unsigned char first: a plain char above 127 would be negative.
    tokens.push_back(static_cast<TokenId>(static_cast<unsigned char>(byte)));
  }
  return tokens;
}

// A histogram where the "bin" of a position is the pair (tokens[i], tokens[i + 1]).
// A flat table indexed by left * vocab_size + right, instead of a hash map: its size is
// fixed, the result does not depend on insertion order, and it maps one to one to a
// histogram in GPU memory.
void count_pairs_sequential(const TokenId* tokens, unsigned int num_tokens, unsigned int vocab_size,
                            unsigned int* pair_counts) {
  // Every position counts, so the overlapping pair in "a a a" is counted twice.
  for (unsigned int i = 0; i + 1 < num_tokens; ++i) {
    unsigned int bin = tokens[i] * vocab_size + tokens[i + 1];
    ++pair_counts[bin];
  }
}

bool pair_beats(const PairCount& candidate, const PairCount& current) {
  if (candidate.count != current.count) {
    return candidate.count > current.count;
  }
  // Tie: the smallest (left, right) wins. It depends on the pair ids only, never on where
  // the pair appears in the text or in which order a parallel reduction visits the table.
  if (candidate.left != current.left) {
    return candidate.left < current.left;
  }
  return candidate.right < current.right;
}

// Same shape as reduce_sequential: an accumulator that starts at the identity and
// absorbs one element at a time. Here the element is the pair of table entry i.
PairCount find_best_pair_sequential(const unsigned int* pair_counts, unsigned int vocab_size) {
  PairCount best = {0, 0, 0};  // identity: count 0 loses against any pair that was seen
  for (unsigned int i = 0; i < vocab_size * vocab_size; ++i) {
    PairCount candidate = {static_cast<TokenId>(i / vocab_size), static_cast<TokenId>(i % vocab_size),
                           pair_counts[i]};
    if (pair_beats(candidate, best)) {
      best = candidate;
    }
  }
  return best;
}

// Same shape as sequential_filter: a "kept" counter is the write slot of the next output token.
// Here every position is kept, except that a matching pair is replaced by one token and its second
// half is skipped. Skipping is what makes the merge non-overlapping: in "a a a" the middle a is
// already used by the first pair.
unsigned int merge_pair_sequential(const TokenId* input, TokenId* output, unsigned int num_tokens, TokenId left,
                                   TokenId right, TokenId new_token) {
  unsigned int kept = 0;
  unsigned int i = 0;
  while (i < num_tokens) {
    if (i + 1 < num_tokens && input[i] == left && input[i + 1] == right) {
      output[kept] = new_token;
      i += 2;
    } else {
      output[kept] = input[i];
      i += 1;
    }
    ++kept;
  }
  return kept;
}

TrainingResult trainBpe(const std::string& text, unsigned int mergeCount) {
  const unsigned int vocabSize = NUM_BYTE_TOKENS + mergeCount;
  if (mergeCount > MAX_VOCAB_SIZE || vocabSize > MAX_VOCAB_SIZE) {
    throw std::invalid_argument("vocabulary too large for the pair table");
  }

  // Two buffers of the original length: each round reads one and writes the other, then they
  // swap, so no memory is requested inside the loop.
  std::vector<TokenId> tokens = bytesToTokens(text);
  std::vector<TokenId> mergedTokens(tokens.size());
  unsigned int numTokens = static_cast<unsigned int>(tokens.size());
  std::vector<unsigned int> pairCounts(vocabSize * vocabSize);

  TrainingResult result;
  for (unsigned int mergeIndex = 0; mergeIndex < mergeCount; ++mergeIndex) {
    for (unsigned int i = 0; i < vocabSize * vocabSize; ++i) {
      pairCounts[i] = 0;  // a histogram starts from zero in every round
    }
    count_pairs_sequential(tokens.data(), numTokens, vocabSize, pairCounts.data());
    const PairCount best = find_best_pair_sequential(pairCounts.data(), vocabSize);
    if (best.count < 2) {
      // Merging a pair that appears once saves no token in the text and adds a token
      // the model would almost never see.
      break;
    }
    const TokenId newToken = static_cast<TokenId>(NUM_BYTE_TOKENS + mergeIndex);
    numTokens = merge_pair_sequential(tokens.data(), mergedTokens.data(), numTokens, best.left, best.right, newToken);
    tokens.swap(mergedTokens);
    result.merges.push_back(MergeRule{best.left, best.right});
    result.mergeCounts.push_back(best.count);
  }
  tokens.resize(numTokens);
  result.finalTokens = tokens;
  return result;
}

// ---------------------------------------------------------------------------
// BpeTokenizer
// ---------------------------------------------------------------------------

BpeTokenizer::BpeTokenizer(std::vector<MergeRule> merges) : merges_(std::move(merges)) {
  // Checked before anything is allocated: more merges would give ids that wrap around in 16 bits.
  if (merges_.size() > MAX_VOCAB_SIZE - NUM_BYTE_TOKENS) {
    throw std::invalid_argument(std::to_string(merges_.size()) + " merges exceed the maximum of " +
                                std::to_string(MAX_VOCAB_SIZE - NUM_BYTE_TOKENS));
  }
  bytesOfToken_.reserve(vocabSize());
  for (unsigned int byteValue = 0; byteValue < NUM_BYTE_TOKENS; ++byteValue) {
    bytesOfToken_.push_back(std::string(1, static_cast<char>(byteValue)));
  }
  for (size_t mergeIndex = 0; mergeIndex < merges_.size(); ++mergeIndex) {
    const MergeRule& rule = merges_[mergeIndex];
    const size_t newToken = NUM_BYTE_TOKENS + mergeIndex;
    if (rule.left >= newToken || rule.right >= newToken) {
      throw std::invalid_argument("merge " + std::to_string(mergeIndex) + " uses a token that does not exist yet");
    }
    if (bytesOfToken_[rule.left].size() + bytesOfToken_[rule.right].size() > MAX_TOKEN_BYTES) {
      throw std::invalid_argument("merge " + std::to_string(mergeIndex) + " makes a token longer than " +
                                  std::to_string(MAX_TOKEN_BYTES) + " bytes");
    }
    // A merged token is the concatenation of the bytes of its two halves.
    bytesOfToken_.push_back(bytesOfToken_[rule.left] + bytesOfToken_[rule.right]);
  }
}

std::vector<TokenId> BpeTokenizer::encode(const std::string& text) const {
  std::vector<TokenId> tokens = bytesToTokens(text);
  std::vector<TokenId> mergedTokens(tokens.size());
  unsigned int numTokens = static_cast<unsigned int>(tokens.size());
  // Same merges, same order and same merge function as in training: this is what makes
  // encoding the training text give back exactly the sequence training ended with.
  for (size_t mergeIndex = 0; mergeIndex < merges_.size(); ++mergeIndex) {
    const MergeRule& rule = merges_[mergeIndex];
    const TokenId newToken = static_cast<TokenId>(NUM_BYTE_TOKENS + mergeIndex);
    numTokens = merge_pair_sequential(tokens.data(), mergedTokens.data(), numTokens, rule.left, rule.right, newToken);
    tokens.swap(mergedTokens);
  }
  tokens.resize(numTokens);
  return tokens;
}

std::string BpeTokenizer::decode(const std::vector<TokenId>& tokens) const {
  // All bytes are joined before anyone interprets them as UTF-8: one token can end in
  // the middle of a character (for example the first byte of "á", 195).
  std::string bytes;
  for (const TokenId token : tokens) {
    bytes += tokenBytes(token);
  }
  return bytes;
}

const std::string& BpeTokenizer::tokenBytes(TokenId token) const {
  if (token >= bytesOfToken_.size()) {
    throw std::out_of_range("token id " + std::to_string(token) + " is outside the vocabulary");
  }
  return bytesOfToken_[token];
}

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

void saveMerges(const std::string& path, const std::vector<MergeRule>& merges) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot open for writing: " + path);
  }
  for (const MergeRule& rule : merges) {
    output << rule.left << ' ' << rule.right << '\n';
  }
  output.flush();
  if (!output) {
    throw std::runtime_error("write failed: " + path);
  }
}

std::vector<MergeRule> loadMerges(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open for reading: " + path);
  }
  std::vector<MergeRule> merges;
  std::vector<size_t> tokenBytes(NUM_BYTE_TOKENS, 1);  // length in bytes of every token so far
  std::string line;
  while (std::getline(input, line)) {
    const size_t mergeIndex = merges.size();
    if (mergeIndex >= MAX_VOCAB_SIZE - NUM_BYTE_TOKENS) {
      throw std::runtime_error(path + ": more than " + std::to_string(MAX_VOCAB_SIZE - NUM_BYTE_TOKENS) +
                               " merges (token ids are 16-bit)");
    }
    std::istringstream fields(line);
    long long left = -1;
    long long right = -1;
    std::string extra;
    if (!(fields >> left >> right) || (fields >> extra)) {
      throw std::runtime_error(path + ": line " + std::to_string(mergeIndex + 1) + " is not \"left right\"");
    }
    // Line k defines token 256 + k, so it can only use tokens 0 .. 256 + k - 1.
    const long long firstUnknownToken = static_cast<long long>(NUM_BYTE_TOKENS + mergeIndex);
    if (left < 0 || right < 0 || left >= firstUnknownToken || right >= firstUnknownToken) {
      throw std::runtime_error(path + ": line " + std::to_string(mergeIndex + 1) +
                               " uses a token that does not exist yet");
    }
    // Reject a line that would make a huge token before the tokenizer builds its strings.
    const size_t mergedBytes = tokenBytes[static_cast<size_t>(left)] + tokenBytes[static_cast<size_t>(right)];
    if (mergedBytes > MAX_TOKEN_BYTES) {
      throw std::runtime_error(path + ": line " + std::to_string(mergeIndex + 1) + " makes a token longer than " +
                               std::to_string(MAX_TOKEN_BYTES) + " bytes");
    }
    tokenBytes.push_back(mergedBytes);
    merges.push_back(MergeRule{static_cast<TokenId>(left), static_cast<TokenId>(right)});
  }
  return merges;
}

std::string escapeBytesForDisplay(const std::string& bytes) {
  std::string escaped;
  for (const char character : bytes) {
    const unsigned char byte = static_cast<unsigned char>(character);
    if (byte == '\\') {
      escaped += "\\\\";
    } else if (byte == '\n') {
      escaped += "\\n";
    } else if (byte == '\r') {
      escaped += "\\r";
    } else if (byte == '\t') {
      escaped += "\\t";
    } else if (byte >= 32 && byte <= 126) {
      escaped += character;
    } else {
      char hexadecimal[5];
      std::snprintf(hexadecimal, sizeof(hexadecimal), "\\x%02x", byte);
      escaped += hexadecimal;
    }
  }
  return escaped;
}

void writeVocab(const std::string& path, const BpeTokenizer& tokenizer) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot open for writing: " + path);
  }
  for (size_t token = 0; token < tokenizer.vocabSize(); ++token) {
    output << token << '\t' << escapeBytesForDisplay(tokenizer.tokenBytes(static_cast<TokenId>(token))) << '\n';
  }
  output.flush();
  if (!output) {
    throw std::runtime_error("write failed: " + path);
  }
}

void writeTokenFile(const std::string& path, const std::vector<TokenId>& tokens) {
  // Bytes are written one by one (low byte first) so the file is little-endian on any machine.
  std::vector<char> bytes;
  bytes.reserve(tokens.size() * 2);
  for (const TokenId token : tokens) {
    bytes.push_back(static_cast<char>(token & 0xFF));
    bytes.push_back(static_cast<char>(token >> 8));
  }
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("cannot open for writing: " + path);
  }
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  output.flush();
  if (!output) {
    throw std::runtime_error("write failed: " + path);
  }
}

std::vector<TokenId> readTokenFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("cannot open for reading: " + path);
  }
  const std::vector<char> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (bytes.size() % 2 != 0) {
    throw std::runtime_error(path + ": size is not a multiple of 2 bytes");
  }
  std::vector<TokenId> tokens;
  tokens.reserve(bytes.size() / 2);
  for (size_t index = 0; index < bytes.size(); index += 2) {
    const unsigned low = static_cast<unsigned char>(bytes[index]);
    const unsigned high = static_cast<unsigned char>(bytes[index + 1]);
    tokens.push_back(static_cast<TokenId>(low | (high << 8)));
  }
  return tokens;
}

}  // namespace tinyllm
