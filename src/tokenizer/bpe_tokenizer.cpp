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

// ---------------------------------------------------------------------------
// Multithreaded building blocks
// ---------------------------------------------------------------------------

namespace {

// Number of strips for `items` items: at most one per worker, none smaller than min_strip (at least 1).
unsigned int stripCount(const ThreadPool& pool, unsigned int items, unsigned int min_strip) {
  const unsigned int byWork = std::max(1u, items / std::max(1u, min_strip));
  return static_cast<unsigned int>(std::min<size_t>(pool.size(), byWork));
}

// Runs fn(strip) for strip = 0 .. strips - 1, one pool job each (parallelFor over the strip numbers).
// The strip number lets every strip write its own slot of a result array, as chunkTotal[t] in example_54.
template <class Fn>
void forEachStrip(ThreadPool& pool, unsigned int strips, Fn fn) {
  parallelFor(pool, 0, static_cast<int>(strips), [fn](int from, int to) {
    for (int strip = from; strip < to; ++strip) {
      fn(static_cast<unsigned int>(strip));
    }
  });
}

// Items per strip, rounded up as rowsPerTask in example_58; the strip count shrinks if the last ones
// would be empty (items = 5 over 4 strips gives chunk 2 and 3 strips).
unsigned int chunkOf(unsigned int items, unsigned int& strips) {
  const unsigned int chunk = (items + strips - 1) / strips;
  strips = (items + chunk - 1) / chunk;
  return chunk;
}

// The sequential filter walk (merge_pair_sequential) over the positions from .. to - 1 of the whole input
// of n tokens. A pair that starts at to - 1 also reads input[to]: the look-ahead is why the strips may
// read past their end (the input is shared and only read). skip_first = the token at `from` was already
// used as the second half of a pair that started in the previous strip. With output == nullptr it only
// counts what it would write (phase 1); with an output it writes from output[0] (phase 3).
unsigned int merge_strip(const TokenId* input, TokenId* output, unsigned int n, unsigned int from, unsigned int to,
                         bool skip_first, TokenId left, TokenId right, TokenId new_token) {
  unsigned int kept = 0;
  unsigned int i = from + (skip_first ? 1 : 0);
  while (i < to) {
    if (i + 1 < n && input[i] == left && input[i + 1] == right) {
      if (output != nullptr) {
        output[kept] = new_token;
      }
      i += 2;
    } else {
      if (output != nullptr) {
        output[kept] = input[i];
      }
      i += 1;
    }
    ++kept;
  }
  return kept;
}

// The best pair among the bins from .. to - 1 (a strip of find_best_pair_sequential).
PairCount best_pair_of_bins(const unsigned int* pair_counts, unsigned int vocab_size, unsigned int from,
                            unsigned int to) {
  PairCount best = {0, 0, 0};
  for (unsigned int i = from; i < to; ++i) {
    PairCount candidate = {static_cast<TokenId>(i / vocab_size), static_cast<TokenId>(i % vocab_size),
                           pair_counts[i]};
    if (pair_beats(candidate, best)) {
      best = candidate;
    }
  }
  return best;
}

}  // namespace

// Phase 1: every strip counts into its OWN table (no shared write, so no lock and no atomic). Phase 2:
// the tables are added into pair_counts, split by ranges of bins: each worker owns a range of bins of
// the result and reads the same range of every private table. That is the combine of example_61 (c),
// done in parallel because here it is the expensive part: the table has vocab^2 = 1M bins (4 MB),
// not the 32 bins of the course, and 16 private tables are 64 MB to clear and to add in every round.
void count_pairs_parallel(ThreadPool& pool, const TokenId* tokens, unsigned int num_tokens, unsigned int vocab_size,
                          unsigned int* pair_counts, PairCountWorkspace& workspace, unsigned int min_strip_tokens) {
  if (num_tokens < 2) {
    return;
  }
  const unsigned int positions = num_tokens - 1;  // the position i counts the pair (tokens[i], tokens[i + 1])
  unsigned int strips = stripCount(pool, positions, min_strip_tokens);
  if (strips == 1) {
    count_pairs_sequential(tokens, num_tokens, vocab_size, pair_counts);
    return;
  }
  const unsigned int chunk = chunkOf(positions, strips);
  const size_t bins = static_cast<size_t>(vocab_size) * vocab_size;
  if (workspace.tables.size() < strips) {
    workspace.tables.resize(strips);
  }
  forEachStrip(pool, strips, [&, chunk, positions, bins](unsigned int strip) {
    std::vector<unsigned int>& table = workspace.tables[strip];
    table.assign(bins, 0);  // cleared by the worker that fills it (and keeps the memory when the size is the same)
    const unsigned int from = strip * chunk;
    const unsigned int to = std::min(positions, from + chunk);
    for (unsigned int i = from; i < to; ++i) {
      ++table[tokens[i] * vocab_size + tokens[i + 1]];
    }
  });
  parallelFor(pool, 0, static_cast<int>(bins), [&, strips](int from, int to) {
    for (unsigned int strip = 0; strip < strips; ++strip) {
      const unsigned int* table = workspace.tables[strip].data();
      for (int bin = from; bin < to; ++bin) {
        pair_counts[bin] += table[bin];
      }
    }
  });
}

// One partial best pair per strip of bins, then a sequential combine of the (at most pool.size())
// partials with pair_beats. The operator is a total order, so it is associative and commutative: the
// result does not depend on how the bins are split (example_56: only such operators may be reduced
// in chunks).
PairCount find_best_pair_parallel(ThreadPool& pool, const unsigned int* pair_counts, unsigned int vocab_size) {
  const unsigned int bins = vocab_size * vocab_size;
  unsigned int strips = stripCount(pool, bins, 1);
  if (bins == 0) {
    return PairCount{0, 0, 0};
  }
  const unsigned int chunk = chunkOf(bins, strips);
  std::vector<PairCount> partial(strips, PairCount{0, 0, 0});
  forEachStrip(pool, strips, [&, chunk, bins](unsigned int strip) {
    const unsigned int from = strip * chunk;
    partial[strip] = best_pair_of_bins(pair_counts, vocab_size, from, std::min(bins, from + chunk));
  });
  PairCount best = {0, 0, 0};
  for (const PairCount& candidate : partial) {
    if (pair_beats(candidate, best)) {
      best = candidate;
    }
  }
  return best;
}

// Same 3 phases as parallelScan of example_54, with "tokens a strip writes" in place of "sum of a strip":
//   0. (sequential, a few reads per boundary) which strips start with a token that is already used;
//   1. every strip counts how many tokens it will write;
//   2. exclusive scan of the counts (sequential, one number per strip): where each strip writes;
//   3. every strip writes its tokens at its offset.
// The merge is non-overlapping, so a strip cannot just start at its first token. The decision "the
// token at position s is the second half of a pair" depends only on the tokens before s:
//   - left != right: a pair starting at s - 1 cannot itself be the second half of another pair (that
//     would need input[s - 1] == right), so s is used iff input[s - 1] == left and input[s] == right;
//   - left == right (a run of the same token): inside a run the sequential merge takes the pairs at the
//     offsets 0, 2, 4, ... from the start of the run. s is used iff the run that ends at s - 1 has an
//     odd length m (so s - 1 is an even offset: a pair start) and input[s] continues the run. The run
//     length is counted backwards inside the previous strip; if the whole strip is the token, the
//     length continues from the previous boundary (runLength carries it, so the cost stays linear).
unsigned int merge_pair_parallel(ThreadPool& pool, const TokenId* input, TokenId* output, unsigned int num_tokens,
                                 TokenId left, TokenId right, TokenId new_token, unsigned int min_strip_tokens) {
  unsigned int strips = stripCount(pool, num_tokens, min_strip_tokens);
  if (strips <= 1 || num_tokens == 0) {
    return merge_pair_sequential(input, output, num_tokens, left, right, new_token);
  }
  const unsigned int chunk = chunkOf(num_tokens, strips);
  if (strips == 1) {
    return merge_pair_sequential(input, output, num_tokens, left, right, new_token);
  }

  // Phase 0.
  std::vector<char> skipFirst(strips, 0);
  unsigned int runLength = 0;  // tokens equal to `left` that end exactly at the end of the strip just visited
  for (unsigned int strip = 0; strip + 1 < strips; ++strip) {
    const unsigned int from = strip * chunk;
    const unsigned int to = from + chunk;  // the first token of the next strip
    if (left == right) {
      unsigned int trailing = 0;
      while (trailing < to - from && input[to - 1 - trailing] == left) {
        ++trailing;
      }
      runLength = (trailing == to - from) ? runLength + trailing : trailing;
      skipFirst[strip + 1] = (runLength % 2 == 1 && input[to] == left) ? 1 : 0;
    } else {
      skipFirst[strip + 1] = (input[to - 1] == left && input[to] == right) ? 1 : 0;
    }
  }

  // Phase 1.
  std::vector<unsigned int> written(strips, 0);
  forEachStrip(pool, strips, [&, chunk](unsigned int strip) {
    const unsigned int from = strip * chunk;
    const unsigned int to = std::min(num_tokens, from + chunk);
    written[strip] = merge_strip(input, nullptr, num_tokens, from, to, skipFirst[strip] != 0, left, right, new_token);
  });

  // Phase 2: exclusive scan; offset[s] = tokens written by the strips before s.
  std::vector<unsigned int> offset(strips, 0);
  for (unsigned int strip = 1; strip < strips; ++strip) {
    offset[strip] = offset[strip - 1] + written[strip - 1];
  }

  // Phase 3.
  forEachStrip(pool, strips, [&, chunk](unsigned int strip) {
    const unsigned int from = strip * chunk;
    const unsigned int to = std::min(num_tokens, from + chunk);
    merge_strip(input, output + offset[strip], num_tokens, from, to, skipFirst[strip] != 0, left, right, new_token);
  });
  return offset[strips - 1] + written[strips - 1];
}

TrainingResult trainBpe(const std::string& text, unsigned int mergeCount, ThreadPool* pool,
                        unsigned int min_strip_tokens) {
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
  PairCountWorkspace workspace;  // private tables of the parallel count (stays empty without a pool)

  TrainingResult result;
  for (unsigned int mergeIndex = 0; mergeIndex < mergeCount; ++mergeIndex) {
    // A histogram starts from zero in every round.
    if (pool == nullptr) {
      std::fill(pairCounts.begin(), pairCounts.end(), 0u);
      count_pairs_sequential(tokens.data(), numTokens, vocabSize, pairCounts.data());
    } else {
      unsigned int* counts = pairCounts.data();
      parallelFor(*pool, 0, static_cast<int>(pairCounts.size()), [counts](int from, int to) {
        std::fill(counts + from, counts + to, 0u);
      });
      count_pairs_parallel(*pool, tokens.data(), numTokens, vocabSize, counts, workspace, min_strip_tokens);
    }
    const PairCount best = pool == nullptr ? find_best_pair_sequential(pairCounts.data(), vocabSize)
                                           : find_best_pair_parallel(*pool, pairCounts.data(), vocabSize);
    if (best.count < 2) {
      // Merging a pair that appears once saves no token in the text and adds a token
      // the model would almost never see.
      break;
    }
    const TokenId newToken = static_cast<TokenId>(NUM_BYTE_TOKENS + mergeIndex);
    numTokens = pool == nullptr
                    ? merge_pair_sequential(tokens.data(), mergedTokens.data(), numTokens, best.left, best.right, newToken)
                    : merge_pair_parallel(*pool, tokens.data(), mergedTokens.data(), numTokens, best.left, best.right,
                                          newToken, min_strip_tokens);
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

std::vector<TokenId> BpeTokenizer::encode(const std::string& text, ThreadPool* pool,
                                          unsigned int min_strip_tokens) const {
  std::vector<TokenId> tokens = bytesToTokens(text);
  std::vector<TokenId> mergedTokens(tokens.size());
  unsigned int numTokens = static_cast<unsigned int>(tokens.size());
  // Same merges, same order and same merge function as in training: this is what makes
  // encoding the training text give back exactly the sequence training ended with.
  for (size_t mergeIndex = 0; mergeIndex < merges_.size(); ++mergeIndex) {
    const MergeRule& rule = merges_[mergeIndex];
    const TokenId newToken = static_cast<TokenId>(NUM_BYTE_TOKENS + mergeIndex);
    numTokens = pool == nullptr
                    ? merge_pair_sequential(tokens.data(), mergedTokens.data(), numTokens, rule.left, rule.right, newToken)
                    : merge_pair_parallel(*pool, tokens.data(), mergedTokens.data(), numTokens, rule.left, rule.right,
                                          newToken, min_strip_tokens);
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
