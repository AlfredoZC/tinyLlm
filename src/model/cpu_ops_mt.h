#pragma once

// Multithreaded versions (CPU-mt) of the operations that dominate a decode step: the four linears of
// every layer and the unembed read almost all of the 20 MB of weights for each token; attention reads the
// KV cache and, at long contexts, is the next biggest part.
//
// Every function splits the OUTPUTS into strips with parallelFor (course 10_data_parallelism/
// example_58.cpp, one strip per worker) and each strip calls the sequential function of cpu_ops.h on
// its own slice of the weight. So:
//   - the input is only read and shared by every thread, and each thread writes a disjoint slice of
//     the output: no lock is needed;
//   - each output is computed by the same sequential code, with its sum in the same order, so the
//     result is bit-identical to the sequential one for any number of threads (the tests require it).
//
// The light operations (layer_norm, gelu, residual_add on 256 or 1024 numbers) stay sequential: waking
// the workers would cost more than the work.

#include "parallel/thread_pool.h"

namespace tinyllm {

// Work (multiply-adds) every strip must have at least, so that a small product is split into fewer strips
// or not at all: a strip costs the caller about 6 us of synchronization, and at about 3 multiply-adds per
// nanosecond that is 18000; 32768 is about 11 us of work, so the overhead stays near half of the strip's work
// instead of exceeding it (decisiones.md D28). The
// functions below take it as their last argument (the tests pass 1 to force the finest split).
constexpr long MIN_MULTIPLY_ADDS_PER_STRIP = 32768;

// a = B * c split by rows of B (matvec_sequential on each strip).
void matvec_parallel(ThreadPool& pool, const float* B, const float* c, float* a, int rows, int cols,
                     long min_strip_work = MIN_MULTIPLY_ADDS_PER_STRIP);

// Decode form (one row): linear_vector_sequential split by output features.
void linear_vector_parallel(ThreadPool& pool, const float* x, const float* weight, const float* bias, float* y,
                            int in_features, int out_features, long min_strip_work = MIN_MULTIPLY_ADDS_PER_STRIP);

// Prefill form (rows tokens): also split by output features, not by tokens, so a prompt with fewer
// tokens than threads still uses every thread. Each strip runs the decode form for every token on its
// slice of the weight. x and y must not overlap.
void linear_parallel(ThreadPool& pool, const float* x, const float* weight, const float* bias, float* y, int rows,
                     int in_features, int out_features, long min_strip_work = MIN_MULTIPLY_ADDS_PER_STRIP);

// logits = tok_emb * x (weight tying), split by vocabulary entries.
void unembed_parallel(ThreadPool& pool, const float* x, const float* tok_emb, float* logits, int vocab_size,
                      int d_model, long min_strip_work = MIN_MULTIPLY_ADDS_PER_STRIP);

// Attention split by (query row, head) pairs, each one run by attention_head_sequential: every pair reads
// the shared q, K and V and writes its own head_dim outputs of `out`, so no lock is needed and the result
// is bit-identical to attention_sequential. A decode step has one row and only numHeads pairs (4 on the
// initial model); a prefill has rows x heads, which keeps every thread busy and is where attention weighs
// more (its cost grows with the square of the prompt). `scores` is scratch space of
// pool.size() * (first_query_position + num_queries) floats: each strip uses its own row of it (the
// sequential function needs only one row because it handles one pair at a time).
void attention_parallel(ThreadPool& pool, const float* q, const float* k_cache, const float* v_cache, float* out,
                        float* scores, int num_queries, int first_query_position, int cache_capacity, int num_heads,
                        int head_dim, int window);

}  // namespace tinyllm
