#include "model/cpu_ops.h"

#include <cmath>
#include <cstdint>

namespace tinyllm {

namespace {

constexpr float INV_SQRT_2 = 0.70710678118654752f;
const float NEG_INFINITY = -INFINITY;

}  // namespace

void embedding_lookup_sequential(const float* tok_emb, const float* pos_emb, const uint16_t* tokens,
                                 int num_tokens, int first_position, int d_model, float* x) {
  for (int t = 0; t < num_tokens; ++t) {
    const float* token_row = &tok_emb[tokens[t] * d_model];
    const float* position_row = &pos_emb[(first_position + t) * d_model];
    for (int c = 0; c < d_model; ++c) {
      x[t * d_model + c] = token_row[c] + position_row[c];
    }
  }
}

void layer_norm_sequential(const float* x, const float* gamma, const float* beta, float* y, int rows,
                           int d_model, float eps) {
  for (int r = 0; r < rows; ++r) {
    const float* row = &x[r * d_model];
    // Two sequential reductions over the row (sum_sequential in the course): the mean, then the
    // sum of squared distances to the mean (the biased variance).
    float sum = 0.0f;
    for (int c = 0; c < d_model; ++c) {
      sum += row[c];
    }
    const float mean = sum / static_cast<float>(d_model);
    float squared_sum = 0.0f;
    for (int c = 0; c < d_model; ++c) {
      const float distance = row[c] - mean;
      squared_sum += distance * distance;
    }
    const float variance = squared_sum / static_cast<float>(d_model);
    const float inverse_std = 1.0f / std::sqrt(variance + eps);
    for (int c = 0; c < d_model; ++c) {
      y[r * d_model + c] = (row[c] - mean) * inverse_std * gamma[c] + beta[c];
    }
  }
}

void matmul_sequential(const float* A, const float* B, float* C, int rows, int inner, int cols) {
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      float sum = 0;
      for (int k = 0; k < inner; ++k) {
        sum += A[row * inner + k] * B[k * cols + col];
      }
      C[row * cols + col] = sum;
    }
  }
}

void matvec_sequential(const float* B, const float* c, float* a, int rows, int cols) {
  for (int i = 0; i < rows; ++i) {
    float sum = 0;
    for (int j = 0; j < cols; ++j) {
      sum += B[i * cols + j] * c[j];
    }
    a[i] = sum;
  }
}

void linear_sequential(const float* x, const float* weight, const float* bias, float* y, int rows,
                       int in_features, int out_features) {
  // matmul_sequential with B = weight^T: B[k][col] is weight[col][k], so the weight is read along its rows.
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < out_features; ++col) {
      float sum = 0;
      for (int k = 0; k < in_features; ++k) {
        sum += x[row * in_features + k] * weight[col * in_features + k];
      }
      y[row * out_features + col] = bias != nullptr ? sum + bias[col] : sum;
    }
  }
}

void linear_vector_sequential(const float* x, const float* weight, const float* bias, float* y,
                              int in_features, int out_features) {
  matvec_sequential(weight, x, y, out_features, in_features);
  if (bias != nullptr) {
    for (int i = 0; i < out_features; ++i) {
      y[i] += bias[i];
    }
  }
}

void causal_conv1d_sequential(const float* x, const float* weight, const float* bias, const float* history,
                              float* y, int num_tokens, int d_model, int conv_width) {
  const int num_history = conv_width - 1;
  for (int t = 0; t < num_tokens; ++t) {
    for (int c = 0; c < d_model; ++c) {
      float sum = bias[c];
      for (int j = 0; j < conv_width; ++j) {
        // Same indexing as the course (inCol = outCol - r + fCol), with the filter ending at the
        // current token. A negative position falls in the history, or is zero at the start.
        const int position = t - num_history + j;
        float value = 0.0f;
        if (position >= 0) {
          value = x[position * d_model + c];
        } else if (history != nullptr) {
          value = history[(position + num_history) * d_model + c];
        }
        sum += weight[c * conv_width + j] * value;
      }
      y[t * d_model + c] = sum;
    }
  }
}

void conv_history_update_sequential(const float* x, float* history, int num_tokens, int d_model,
                                    int conv_width) {
  const int num_history = conv_width - 1;
  // Row i of the new history is row (num_tokens + i) of the sequence [old history; x]. That source
  // row is always after row i, so copying in increasing i never reads a row already overwritten.
  for (int i = 0; i < num_history; ++i) {
    const int source = num_tokens + i;
    for (int c = 0; c < d_model; ++c) {
      history[i * d_model + c] =
          source < num_history ? history[source * d_model + c] : x[(source - num_history) * d_model + c];
    }
  }
}

void split_qkv_sequential(const float* qkv, float* q, float* k_cache, float* v_cache, int num_tokens,
                          int first_position, int cache_capacity, int num_heads, int head_dim) {
  const int d_model = num_heads * head_dim;
  for (int t = 0; t < num_tokens; ++t) {
    const float* row = &qkv[t * 3 * d_model];
    for (int c = 0; c < d_model; ++c) {
      q[t * d_model + c] = row[c];
    }
    for (int head = 0; head < num_heads; ++head) {
      const int cache_row = (head * cache_capacity + first_position + t) * head_dim;
      for (int i = 0; i < head_dim; ++i) {
        k_cache[cache_row + i] = row[d_model + head * head_dim + i];
        v_cache[cache_row + i] = row[2 * d_model + head * head_dim + i];
      }
    }
  }
}

void attention_head_sequential(const float* query, const float* keys, const float* values, float* out_head,
                               float* scores, int position, int window, int head_dim) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  // Visible keys: first_key ... position. Masked positions are skipped instead of set to -inf
  // (same result, since exp(-inf) = 0).
  const int first_key = window > 0 && position - window + 1 > 0 ? position - window + 1 : 0;

  // S = scale * q . k, and its maximum (the row maximum of softmax_sequential).
  float max_score = NEG_INFINITY;
  for (int col = first_key; col <= position; ++col) {
    float dot = 0.0f;
    for (int k = 0; k < head_dim; ++k) {
      dot += query[k] * keys[col * head_dim + k];
    }
    scores[col] = scale * dot;
    max_score = std::fmax(max_score, scores[col]);
  }
  // E = exp(S - max), computed once and kept in scores; D = sum of E. Subtracting the maximum
  // keeps exp from overflowing.
  float denominator = 0.0f;
  for (int col = first_key; col <= position; ++col) {
    scores[col] = std::exp(scores[col] - max_score);
    denominator += scores[col];
  }
  // P = E / D.
  for (int col = first_key; col <= position; ++col) {
    scores[col] /= denominator;
  }
  // O = P * V. The key position is the outer loop so that each cached V row is read along its
  // head_dim numbers (contiguous); every output component still adds its terms in increasing
  // position order, as a sum over col would, so the result does not change.
  for (int i = 0; i < head_dim; ++i) {
    out_head[i] = 0.0f;
  }
  for (int col = first_key; col <= position; ++col) {
    const float probability = scores[col];
    for (int i = 0; i < head_dim; ++i) {
      out_head[i] += probability * values[col * head_dim + i];
    }
  }
}

void attention_sequential(const float* q, const float* k_cache, const float* v_cache, float* out,
                          float* scores, int num_queries, int first_query_position, int cache_capacity,
                          int num_heads, int head_dim, int window) {
  const int d_model = num_heads * head_dim;
  for (int row = 0; row < num_queries; ++row) {
    const int position = first_query_position + row;
    for (int head = 0; head < num_heads; ++head) {
      attention_head_sequential(&q[row * d_model + head * head_dim], &k_cache[head * cache_capacity * head_dim],
                                &v_cache[head * cache_capacity * head_dim], &out[row * d_model + head * head_dim],
                                scores, position, window, head_dim);
    }
  }
}

void gelu_sequential(const float* x, float* y, int count) {
  for (int i = 0; i < count; ++i) {
    y[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * INV_SQRT_2));
  }
}

void residual_add_sequential(float* x, const float* y, int count) {
  for (int i = 0; i < count; ++i) {
    x[i] += y[i];
  }
}

void unembed_sequential(const float* x, const float* tok_emb, float* logits, int vocab_size, int d_model) {
  matvec_sequential(tok_emb, x, logits, vocab_size, d_model);
}

int argmax_sequential(const float* values, int count) {
  int best = 0;
  for (int i = 1; i < count; ++i) {
    if (values[i] > values[best]) {
      best = i;
    }
  }
  return best;
}

}  // namespace tinyllm
