#pragma once

// Byte-level BPE tokenizer. The sequential functions are the reference (CPU-seq); the _parallel versions
// (CPU-mt, thread pool) and the CUDA trainers must learn exactly the same merges and tokens.
//
// Rules that make the result reproducible (and independent of scan order):
//   - The vocabulary starts with the 256 byte values; text is read as raw bytes.
//   - Each training round counts every adjacent pair position (overlapping ones too),
//     picks the highest count and, on a tie, the smallest (left, right) pair.
//   - A merge is one left-to-right pass without overlap: "a a a" becomes [aa] a.
//   - Token id of merge number k is 256 + k.
//   - Training stops early when the best pair appears fewer than 2 times.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "parallel/thread_pool.h"

namespace tinyllm {

using TokenId = uint16_t;

// Number of base tokens: one per byte value.
constexpr unsigned int NUM_BYTE_TOKENS = 256;

// Largest vocabulary accepted: the pair table has vocab * vocab entries (2^28 for 16384) and is
// indexed with 32-bit integers, so it must stay below 2^32 entries.
constexpr unsigned int MAX_VOCAB_SIZE = 16384;

// Longest merged token accepted, in bytes. A merges file where each line reuses the previous token on
// both sides doubles the length every line (28 lines would need 568 MB), so the length is capped.
constexpr size_t MAX_TOKEN_BYTES = 4096;

// Merge number k replaces the adjacent tokens (left, right) with token 256 + k.
struct MergeRule {
  TokenId left;
  TokenId right;
};

struct PairCount {
  TokenId left;
  TokenId right;
  unsigned int count;
};

struct TrainingResult {
  std::vector<MergeRule> merges;      // merges[k] defines token 256 + k
  std::vector<unsigned int> mergeCounts;  // mergeCounts[k] = how many times the pair appeared when chosen
  std::vector<TokenId> finalTokens;   // the training text after all merges
};

// ---- Training building blocks (each one is a step of a training round) ----
// They are written like the sequential programs of the course so that the multithreaded
// and CUDA versions can replace them one by one:
//   count_pairs_sequential     histogram       (ec2/07_histogram/01_histogram_sequential.cu)
//   find_best_pair_sequential  max reduction   (ec2/08_reduction/01_sequential_reduction.cu)
//   merge_pair_sequential      filter          (ec2/10_filter/01_sequential_filter.cu)

// Raw bytes of the text as base tokens 0..255.
std::vector<TokenId> bytesToTokens(const std::string& text);

// Histogram of adjacent pairs. Adds into pair_counts (the caller zeroes it first), which has
// vocab_size * vocab_size entries: pair_counts[left * vocab_size + right] += 1 for every
// position where "left right" appear.
void count_pairs_sequential(const TokenId* tokens, unsigned int num_tokens, unsigned int vocab_size,
                            unsigned int* pair_counts);

// True if candidate must replace current as the best pair: higher count, or the same count and
// the smaller (left, right) pair. Written as a total order so that the reduction does not
// depend on the order in which the pairs are visited.
bool pair_beats(const PairCount& candidate, const PairCount& current);

// Max reduction over the table with pair_beats as the operator. The identity is "count 0"
// (nothing counted): the result has count == 0 when the table is all zeros.
PairCount find_best_pair_sequential(const unsigned int* pair_counts, unsigned int vocab_size);

// Filter-style compaction: copies input to output replacing every non-overlapping "left right",
// scanning left to right, with new_token. Returns how many tokens were written (output must have
// room for num_tokens). input and output must not overlap.
unsigned int merge_pair_sequential(const TokenId* input, TokenId* output, unsigned int num_tokens, TokenId left,
                                   TokenId right, TokenId new_token);

// ---- Multithreaded versions (CPU-mt) ----
// Each one gives EXACTLY the result of its sequential twin, for any number of threads (the tests
// compare them with ==), so the training of the multithreaded CPU learns the same merges.
//   count_pairs_parallel     private histogram per strip + one combine   10_data_parallelism/example_61.cpp (c),
//                            strips as in example_58.cpp
//   find_best_pair_parallel  max reduction with one partial result per    09_task_parallelism/example_56.cpp
//                            strip, combined at the end (pair_beats is    (associative operator),
//                            a total order, so the order does not matter)  example_58.cpp strips
//   merge_pair_parallel      count, scan, scatter                         09_task_parallelism/example_54.cpp
//                            (3-phase scan). New (not in the course): the merge is non-overlapping, so a
//                            strip must know whether its first token was already used by a pair that
//                            started in the previous strip; see the .cpp.
// A strip is never smaller than min_strip_tokens (fewer strips than workers on short inputs, one worker
// for a tiny one): every strip costs about 6 us of synchronization and a pass over 262144 tokens takes about
// 50 us. The value comes from the measurement of decisiones.md E6 (training of 768 merges and encoding of the
// corpus with 16384 ... 524288). The tests pass small values to force strip boundaries inside small crafted texts.
constexpr unsigned int MIN_STRIP_TOKENS = 1u << 18;

// The private tables of count_pairs_parallel. They are allocated once (strips x vocab^2 entries) and
// reused in every round, like the buffers of trainBpe: 16 strips and vocabulary 1024 are 64 MB.
struct PairCountWorkspace {
  std::vector<std::vector<unsigned int>> tables;
};

// Same contract as count_pairs_sequential: adds into pair_counts (zeroed by the caller).
void count_pairs_parallel(ThreadPool& pool, const TokenId* tokens, unsigned int num_tokens, unsigned int vocab_size,
                          unsigned int* pair_counts, PairCountWorkspace& workspace,
                          unsigned int min_strip_tokens = MIN_STRIP_TOKENS);

// Same result as find_best_pair_sequential (including the tie-break of pair_beats).
PairCount find_best_pair_parallel(ThreadPool& pool, const unsigned int* pair_counts, unsigned int vocab_size);

// Same output and return value as merge_pair_sequential. input and output must not overlap.
unsigned int merge_pair_parallel(ThreadPool& pool, const TokenId* input, TokenId* output, unsigned int num_tokens,
                                 TokenId left, TokenId right, TokenId new_token,
                                 unsigned int min_strip_tokens = MIN_STRIP_TOKENS);

// Learns up to mergeCount merges from the text (stops early by the rule above). With a pool the three
// steps of each round run in parallel; the result is identical for any pool size (nullptr = sequential).
TrainingResult trainBpe(const std::string& text, unsigned int mergeCount, ThreadPool* pool = nullptr,
                        unsigned int min_strip_tokens = MIN_STRIP_TOKENS);

// ---- Using the learned merges ----

class BpeTokenizer {
 public:
  // The merges must be valid: merge k may only use token ids smaller than 256 + k, there are at most
  // MAX_VOCAB_SIZE - 256 of them (ids are 16-bit) and no token exceeds MAX_TOKEN_BYTES.
  // Throws std::invalid_argument otherwise.
  explicit BpeTokenizer(std::vector<MergeRule> merges);

  const std::vector<MergeRule>& merges() const { return merges_; }
  unsigned int vocabSize() const { return NUM_BYTE_TOKENS + static_cast<unsigned int>(merges_.size()); }

  // Applies every learned merge, in learned order, each as one full pass over the sequence. With a pool
  // each pass is merge_pair_parallel, so the tokens are identical for any number of threads.
  std::vector<TokenId> encode(const std::string& text, ThreadPool* pool = nullptr,
                              unsigned int min_strip_tokens = MIN_STRIP_TOKENS) const;

  // Joins the bytes of all tokens first. Throws std::out_of_range for an unknown token id.
  // A single token can hold half of a UTF-8 character, so never decode token by token.
  std::string decode(const std::vector<TokenId>& tokens) const;

  // The bytes a token stands for. Throws std::out_of_range for an unknown token id.
  const std::string& tokenBytes(TokenId token) const;

 private:
  std::vector<MergeRule> merges_;
  std::vector<std::string> bytesOfToken_;  // indexed by token id
};

// ---- Files ----

// One line per merge, "left right"; line k defines token 256 + k. Throws std::runtime_error on I/O errors.
void saveMerges(const std::string& path, const std::vector<MergeRule>& merges);

// Reads the file written by saveMerges. Throws std::runtime_error if it cannot be read,
// a line is malformed, a merge uses a token that does not exist yet, there are more merges than
// MAX_VOCAB_SIZE - 256, or a merged token would be longer than MAX_TOKEN_BYTES.
std::vector<MergeRule> loadMerges(const std::string& path);

// Printable form of a byte string: ASCII as is, backslash as \\, \n \r \t, any other byte as \xhh.
std::string escapeBytesForDisplay(const std::string& bytes);

// One line per token: "id<TAB>escaped bytes". For inspection only; not read back.
void writeVocab(const std::string& path, const BpeTokenizer& tokenizer);

// Flat little-endian uint16 array, the format reference/train.py reads.
void writeTokenFile(const std::string& path, const std::vector<TokenId>& tokens);
std::vector<TokenId> readTokenFile(const std::string& path);

}  // namespace tinyllm
