#include "model/cpu_ops_mt.h"

#include <algorithm>
#include <cstddef>

#include "model/cpu_ops.h"

namespace tinyllm {

namespace {

// Start of row `row` of a row-major matrix with `cols` columns. size_t: vocab x d_model and
// rows x features stay far below 2^31 today, but the product is done in 64 bits anyway.
inline size_t rowOffset(int row, int cols) { return static_cast<size_t>(row) * static_cast<size_t>(cols); }

// Outputs per strip so that a strip has min_strip_work multiply-adds, given the work of one output.
inline int outputsPerStrip(long min_strip_work, long work_per_output) {
  const long outputs = (min_strip_work + work_per_output - 1) / (work_per_output > 0 ? work_per_output : 1);
  return static_cast<int>(outputs < 1 ? 1 : (outputs > 1000000000L ? 1000000000L : outputs));
}

}  // namespace

void matvec_parallel(ThreadPool& pool, const float* B, const float* c, float* a, int rows, int cols,
                     long min_strip_work) {
  parallelFor(pool, 0, rows, [=](int from, int to) {
    // Rows from..to-1 of B and the same entries of a: the sequential code on a smaller matrix.
    matvec_sequential(B + rowOffset(from, cols), c, a + from, to - from, cols);
  }, outputsPerStrip(min_strip_work, cols));
}

void linear_vector_parallel(ThreadPool& pool, const float* x, const float* weight, const float* bias, float* y,
                            int in_features, int out_features, long min_strip_work) {
  parallelFor(pool, 0, out_features, [=](int from, int to) {
    linear_vector_sequential(x, weight + rowOffset(from, in_features), bias != nullptr ? bias + from : nullptr,
                             y + from, in_features, to - from);
  }, outputsPerStrip(min_strip_work, in_features));
}

void linear_parallel(ThreadPool& pool, const float* x, const float* weight, const float* bias, float* y, int rows,
                     int in_features, int out_features, long min_strip_work) {
  parallelFor(pool, 0, out_features, [=](int from, int to) {
    const float* weightSlice = weight + rowOffset(from, in_features);
    const float* biasSlice = bias != nullptr ? bias + from : nullptr;
    for (int row = 0; row < rows; ++row) {
      // Same arithmetic as linear_sequential: sum over k in order, then + bias.
      linear_vector_sequential(x + rowOffset(row, in_features), weightSlice, biasSlice,
                               y + rowOffset(row, out_features) + from, in_features, to - from);
    }
  }, outputsPerStrip(min_strip_work, static_cast<long>(rows) * in_features));
}

void unembed_parallel(ThreadPool& pool, const float* x, const float* tok_emb, float* logits, int vocab_size,
                      int d_model, long min_strip_work) {
  matvec_parallel(pool, tok_emb, x, logits, vocab_size, d_model, min_strip_work);
}

void attention_parallel(ThreadPool& pool, const float* q, const float* k_cache, const float* v_cache, float* out,
                        float* scores, int num_queries, int first_query_position, int cache_capacity, int num_heads,
                        int head_dim, int window) {
  const int d_model = num_heads * head_dim;
  const int items = num_queries * num_heads;  // item = row * num_heads + head
  const int strips = static_cast<int>(std::min<size_t>(pool.size(), static_cast<size_t>(std::max(items, 0))));
  if (strips == 0) {
    return;
  }
  const size_t scores_per_strip = static_cast<size_t>(first_query_position) + static_cast<size_t>(num_queries);
  // One job per strip of consecutive items, like parallelFor, but the strip number is needed to pick the
  // scratch row, so the strips are cut here with the same ceil-division. Consecutive items are the heads of
  // one row, then the next row: a strip reads each head's K and V once per row.
  const int chunk = (items + strips - 1) / strips;
  parallelFor(pool, 0, strips, [=](int first_strip, int last_strip) {
    for (int strip = first_strip; strip < last_strip; ++strip) {
      float* strip_scores = scores + static_cast<size_t>(strip) * scores_per_strip;
      const int to = std::min(items, (strip + 1) * chunk);
      for (int item = strip * chunk; item < to; ++item) {
        const int row = item / num_heads;
        const int head = item % num_heads;
        attention_head_sequential(q + rowOffset(row, d_model) + head * head_dim,
                                  k_cache + rowOffset(head, cache_capacity * head_dim),
                                  v_cache + rowOffset(head, cache_capacity * head_dim),
                                  out + rowOffset(row, d_model) + head * head_dim, strip_scores,
                                  first_query_position + row, window, head_dim);
      }
    }
  });
}

}  // namespace tinyllm
