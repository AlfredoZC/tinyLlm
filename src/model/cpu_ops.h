#pragma once

// Operations of the transformer, one plain function each, written like the sequential programs
// of the course. They are the reference that every CUDA kernel is compared against, so each one
// takes row-major float arrays plus their sizes and nothing else: no classes, no allocation
// (except the scratch arrays the caller passes in).
//
//   function                        mirrors (course)
//   embedding_lookup_sequential     indexed copy, one row per token
//   layer_norm_sequential           ec2/08_reduction/01_sequential_reduction.cu (sum per row)
//   matmul_sequential               ec2/01_first_kernels/07_matmul.cu (matMulOnCpu)
//   matvec_sequential               ec2/01_first_kernels/12_matvec.cu (matVecOnCpu)
//   linear_sequential               07_matmul.cu with the weight read as its transpose
//   causal_conv1d_sequential        ec2/05_conv/01_conv1d.cu (convolution1DOnCpu)
//   attention_sequential            ec2/13_attention/01_attention_reference.cu,
//                                   02_softmax_kernel.cu (softmaxOnHost), 06_kv_cache.cu
//   gelu_sequential, residual_add_sequential, argmax_sequential
//                                   no equivalent in the course (elementwise map, elementwise
//                                   sum, max reduction with the index)
//
// Conventions: every matrix is row-major, a row is one token. A Linear weight is stored
// [out_features, in_features] (as PyTorch does), so y = x * weight^T + bias.

#include <cstdint>

namespace tinyllm {

// x[t] = tok_emb[tokens[t]] + pos_emb[first_position + t]   (x is [num_tokens, d_model]).
// The caller has checked that every token is < vocab_size and first_position + num_tokens <= context.
void embedding_lookup_sequential(const float* tok_emb, const float* pos_emb, const uint16_t* tokens,
                                 int num_tokens, int first_position, int d_model, float* x);

// y[r] = (x[r] - mean) / sqrt(variance + eps) * gamma + beta, per row. The variance is the
// biased one (divides by d_model), like torch.nn.LayerNorm. x and y may be the same array.
void layer_norm_sequential(const float* x, const float* gamma, const float* beta, float* y, int rows,
                           int d_model, float eps);

// C[rows, cols] = A[rows, inner] * B[inner, cols]. Same loops as the course.
// This is NOT the CPU-seq baseline for matrix products: it reads B down its columns (stride cols),
// which is about 10 times slower than linear_sequential, which reads the weight along its rows.
// It only mirrors the course's matMulOnCpu and is used in the tests; the engine and every
// benchmark of the CPU baseline go through linear_sequential.
void matmul_sequential(const float* A, const float* B, float* C, int rows, int inner, int cols);

// a[i] = row i of B (rows x cols) times c[cols]. Same loops as the course.
void matvec_sequential(const float* B, const float* c, float* a, int rows, int cols);

// Prefill form: y[rows, out_features] = x[rows, in_features] * weight^T + bias. The weight is
// [out_features, in_features]; bias may be nullptr (no bias). x and y must not overlap.
void linear_sequential(const float* x, const float* weight, const float* bias, float* y, int rows,
                       int in_features, int out_features);

// Decode form (one row): y[out_features] = weight * x + bias, that is matvec_sequential plus the bias.
void linear_vector_sequential(const float* x, const float* weight, const float* bias, float* y,
                              int in_features, int out_features);

// Depthwise causal convolution: every channel has its own conv_width weights and sees only the
// current token and the conv_width - 1 before it:
//   y[t][c] = bias[c] + sum_{j=0..w-1} weight[c][j] * input[t - (w-1) + j][c]
// weight is [d_model, conv_width]. history is [conv_width - 1, d_model], the inputs that came
// before x (oldest first); nullptr means zeros (start of the sequence). x and y must not overlap.
void causal_conv1d_sequential(const float* x, const float* weight, const float* bias, const float* history,
                              float* y, int num_tokens, int d_model, int conv_width);

// history = the last conv_width - 1 rows of [history; x], in place. Call it after the convolution
// that used the old history. Does nothing when conv_width is 1.
void conv_history_update_sequential(const float* x, float* history, int num_tokens, int d_model,
                                    int conv_width);

// Splits the rows of qkv [num_tokens, 3 * d_model] (all q, then all k, then all v; head h uses
// columns h * head_dim ...). q receives [num_tokens, d_model]; k and v are written into the cache
// arrays at positions first_position ... first_position + num_tokens - 1. The cache of one layer is
// [num_heads, cache_capacity, head_dim]: for a head, its positions are contiguous.
void split_qkv_sequential(const float* qkv, float* q, float* k_cache, float* v_cache, int num_tokens,
                          int first_position, int cache_capacity, int num_heads, int head_dim);

// Causal attention of num_queries tokens (positions first_query_position ...) over the cached keys
// and values of positions 0 ... first_query_position + num_queries - 1.
// Query at position p sees key c when c <= p and, if window > 0, p - c < window.
// scale is 1 / sqrt(head_dim). q and out are [num_queries, d_model]. scores is scratch space for
// at least first_query_position + num_queries floats.
void attention_sequential(const float* q, const float* k_cache, const float* v_cache, float* out,
                          float* scores, int num_queries, int first_query_position, int cache_capacity,
                          int num_heads, int head_dim, int window);

// One (query row, head) unit of attention_sequential, the piece the multithreaded version distributes:
// the query vector [head_dim] of the query at `position` against the keys and values of ONE head
// (pointers to the start of that head in the cache, [capacity, head_dim]) and the output [head_dim] of
// that head. scores is scratch space for at least position + 1 floats.
void attention_head_sequential(const float* query, const float* keys, const float* values, float* out_head,
                               float* scores, int position, int window, int head_dim);

// Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))), like torch.nn.functional.gelu. x and y may be the same array.
void gelu_sequential(const float* x, float* y, int count);

// x[i] += y[i]: the residual connection.
void residual_add_sequential(float* x, const float* y, int count);

// Logits of one row: logits[v] = tok_emb[v] . x, i.e. matvec with the embedding table (weights tied).
void unembed_sequential(const float* x, const float* tok_emb, float* logits, int vocab_size, int d_model);

// Index of the largest value; on a tie the smallest index (strict > while scanning left to right).
int argmax_sequential(const float* values, int count);

}  // namespace tinyllm
