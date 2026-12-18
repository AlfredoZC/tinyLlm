// Server tests (src/server): the request queue, the scheduler with continuous batching, the metrics
// and the live reporter. The model is a small random one built here (as in test_cpu_engine.cpp), so the
// tests need no exported files and run in a fraction of a second even under ThreadSanitizer.
//
// The central property: the tokens of a request depend only on its prompt and its sampling parameters,
// never on which other requests share the batch or in which order. Every test that serves requests
// compares them with a single-request CpuEngine run (the loop of apps/generate.cpp) with the same seed.
//
// Tests that need the scheduler in a known state use SpyBackend, a decorator over the real backend that
// can stop the scheduler thread inside prefill or decode (a promise/future gate, no sleeping) and records
// what the scheduler asked of the backend.

#include <limits>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "model/cpu_engine.h"
#include "model/weights.h"
#include "sampling/sampler.h"
#include "server/backend.h"
#include "server/cpu_backend.h"
#include "server/metrics.h"
#include "server/metrics_reporter.h"
#include "server/server.h"
#include "server_test_support.h"
#include "test_framework.h"
#include "tokenizer/bpe_tokenizer.h"

using namespace tinyllm;

namespace {

// ---- a small random model and tokenizer ----

using namespace server_test;

struct Env {
  ModelWeights weights = makeRandomWeights(testConfig(), 42);
  BpeTokenizer tokenizer{testMerges()};
  CpuEngine reference{weights};
};

const std::vector<std::string>& prompts() {
  static const std::vector<std::string> list = {"hola mundo", "en el principio", "la tierra", "y dijo Dios",
                                                "hola", "los cielos y la tierra", "es", "paz"};
  return list;
}

SamplingParams greedy() {
  SamplingParams params;
  params.temperature = 0.0f;
  return params;
}

SamplingParams sampled(uint32_t seed) {
  SamplingParams params;
  params.temperature = 0.9f;
  params.topK = 20;
  params.topP = 0.95f;
  params.seed = seed;
  return params;
}

// The loop of apps/generate.cpp for one request alone: the answer the server must reproduce.
std::vector<uint16_t> referenceTokens(const Env& env, const std::string& prompt, int maxNewTokens,
                                      const SamplingParams& params) {
  std::vector<uint16_t> promptTokens = env.tokenizer.encode(prompt);
  const int limit = std::min(maxNewTokens, env.weights.config.context - static_cast<int>(promptTokens.size()) + 1);
  KvCache cache = env.reference.newCache();
  Sampler sampler(params);
  std::vector<uint16_t> generated;
  std::vector<float> logits = env.reference.prefill(promptTokens, cache);
  generated.push_back(static_cast<uint16_t>(sampler.sample(logits.data(), env.weights.config.vocabSize)));
  while (static_cast<int>(generated.size()) < limit) {
    logits = env.reference.decodeStep(generated.back(), cache);
    generated.push_back(static_cast<uint16_t>(sampler.sample(logits.data(), env.weights.config.vocabSize)));
  }
  return generated;
}

ServerConfig quietConfig(int maxBatch, size_t maxQueued = 1024) {
  ServerConfig config;
  config.maxBatch = maxBatch;
  config.maxQueued = maxQueued;
  config.logSink = [](const std::string&) {};  // error lines are expected in the failure tests
  return config;
}

GenerationRequest makeRequest(const std::string& prompt, int maxNewTokens, const SamplingParams& params) {
  GenerationRequest request;
  request.prompt = prompt;
  request.maxNewTokens = maxNewTokens;
  request.sampling = params;
  return request;
}

// get() that reports which exception came out: "" for a value, otherwise the exception type.
template <typename Exception>
bool failsWith(std::future<Completion>& future) {
  try {
    future.get();
  } catch (const Exception&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

// ---- a decorator over a backend that can stop and watch the scheduler ----

class SpyBackend : public InferenceBackend {
 public:
  explicit SpyBackend(InferenceBackend& inner) : inner_(inner) {}

  // Gates: while set, the scheduler thread waits inside the call until the test releases it.
  std::promise<void> prefillEntered;       // set when the scheduler first reaches prefill
  std::promise<void> releasePrefillGate;   // the test sets it to let prefill go on
  std::shared_future<void> prefillGate = releasePrefillGate.get_future().share();
  std::atomic<bool> useGate{false};

  std::function<void(int step)> onDecode;  // called on the scheduler thread, before the real step
  std::atomic<bool> failPrefill{false};
  std::atomic<bool> failDecode{false};

  std::mutex mutex;
  std::vector<int> batchSizes;        // one entry per decode step
  std::vector<int> prefillSizes;      // one entry per prefill call
  std::set<std::thread::id> threads;  // threads that called the backend
  bool slotProblem = false;           // a step with a repeated slot or a slot out of range

  const ModelConfig& config() const override { return inner_.config(); }
  int numSlots() const override { return inner_.numSlots(); }
  size_t kvBytesPerSlot() const override { return inner_.kvBytesPerSlot(); }
  std::string name() const override { return "spy"; }

  void prefill(const PrefillItem* items, int count, int* firstTokens) override {
    {
      std::lock_guard<std::mutex> lock(mutex);
      threads.insert(std::this_thread::get_id());
      prefillSizes.push_back(count);
    }
    if (useGate.load()) {
      try {
        prefillEntered.set_value();
      } catch (const std::future_error&) {
        // already set by an earlier call
      }
      prefillGate.wait();
    }
    if (failPrefill.load()) throw std::runtime_error("injected prefill failure");
    inner_.prefill(items, count, firstTokens);
  }

  void decodeStep(const DecodeItem* items, int count, int* nextTokens) override {
    int step = 0;
    {
      std::lock_guard<std::mutex> lock(mutex);
      threads.insert(std::this_thread::get_id());
      step = static_cast<int>(batchSizes.size());
      batchSizes.push_back(count);
      std::set<int> seen;
      for (int i = 0; i < count; ++i) {
        const int slot = items[i].slot;
        if (slot < 0 || slot >= inner_.numSlots() || !seen.insert(slot).second) slotProblem = true;
      }
    }
    if (onDecode) onDecode(step);
    if (failDecode.load()) throw std::runtime_error("injected decode failure");
    inner_.decodeStep(items, count, nextTokens);
  }

 private:
  InferenceBackend& inner_;
};

// ---- the queue and the answers ----

TEST(every_request_answered_exactly_once_with_sixteen_clients) {
  Env env;
  CpuBackend backend(env.weights, 8);
  Server server(backend, env.tokenizer, quietConfig(8));
  constexpr int CLIENTS = 16;
  constexpr int PER_CLIENT = 5;

  std::mutex resultsMutex;
  std::vector<Completion> completions;
  std::atomic<int> wrongTokens{0};
  std::vector<std::thread> clients;
  for (int c = 0; c < CLIENTS; ++c) {
    clients.emplace_back([&, c] {
      std::vector<std::future<Completion>> futures;
      std::vector<std::pair<std::string, SamplingParams>> sent;
      for (int r = 0; r < PER_CLIENT; ++r) {
        const std::string& prompt = prompts()[static_cast<size_t>(c + r) % prompts().size()];
        const SamplingParams params = (r % 2 == 0) ? greedy() : sampled(static_cast<uint32_t>(c * 100 + r));
        sent.emplace_back(prompt, params);
        futures.push_back(server.submit(makeRequest(prompt, 6 + r, params)));
      }
      for (size_t r = 0; r < futures.size(); ++r) {
        Completion completion = futures[r].get();
        if (completion.tokens != referenceTokens(env, sent[r].first, 6 + static_cast<int>(r), sent[r].second)) {
          wrongTokens.fetch_add(1);
        }
        std::lock_guard<std::mutex> lock(resultsMutex);
        completions.push_back(std::move(completion));
      }
    });
  }
  for (std::thread& client : clients) client.join();
  server.shutdown();

  EXPECT_EQ(static_cast<int>(completions.size()), CLIENTS * PER_CLIENT);
  std::set<uint64_t> ids;
  for (const Completion& completion : completions) ids.insert(completion.id);
  EXPECT_EQ(static_cast<int>(ids.size()), CLIENTS * PER_CLIENT);  // no id answered twice
  EXPECT_EQ(wrongTokens.load(), 0);

  const MetricsSnapshot metrics = server.snapshot();
  EXPECT_EQ(metrics.submitted, static_cast<uint64_t>(CLIENTS * PER_CLIENT));
  EXPECT_EQ(metrics.completed, static_cast<uint64_t>(CLIENTS * PER_CLIENT));
  EXPECT_EQ(metrics.failed, 0u);
  EXPECT_EQ(metrics.queueDepth, 0);
  EXPECT_EQ(metrics.activeBatch, 0);
}

TEST(greedy_output_equals_single_request_engine_whatever_the_batch) {
  Env env;
  for (const int maxBatch : {1, 3, 8}) {
    CpuBackend backend(env.weights, maxBatch);
    Server server(backend, env.tokenizer, quietConfig(maxBatch));
    std::vector<std::future<Completion>> futures;
    for (const std::string& prompt : prompts()) futures.push_back(server.submit(makeRequest(prompt, 12, greedy())));
    for (size_t i = 0; i < futures.size(); ++i) {
      const Completion completion = futures[i].get();
      EXPECT_TRUE(completion.tokens == referenceTokens(env, prompts()[i], 12, greedy()));
      EXPECT_EQ(completion.text, env.tokenizer.decode(completion.tokens));
    }
  }
}

TEST(sampled_output_equals_single_request_engine_whatever_the_interleaving) {
  Env env;
  std::vector<std::vector<uint16_t>> byBatchSize[2];
  const int batchSizes[2] = {1, 4};
  for (int variant = 0; variant < 2; ++variant) {
    CpuBackend backend(env.weights, batchSizes[variant]);
    Server server(backend, env.tokenizer, quietConfig(batchSizes[variant]));
    std::vector<std::future<Completion>> futures;
    for (size_t i = 0; i < prompts().size(); ++i) {
      // different lengths so requests finish at different steps and the batch changes composition
      futures.push_back(server.submit(makeRequest(prompts()[i], 5 + static_cast<int>(i) * 3,
                                                  sampled(static_cast<uint32_t>(1000 + i)))));
    }
    for (size_t i = 0; i < futures.size(); ++i) {
      const Completion completion = futures[i].get();
      EXPECT_TRUE(completion.tokens ==
                  referenceTokens(env, prompts()[i], 5 + static_cast<int>(i) * 3, sampled(static_cast<uint32_t>(1000 + i))));
      byBatchSize[variant].push_back(completion.tokens);
    }
  }
  EXPECT_TRUE(byBatchSize[0] == byBatchSize[1]);  // batch 1 and batch 4 give the same tokens
}

TEST(same_prompt_with_different_seeds_gives_different_text) {
  Env env;
  CpuBackend backend(env.weights, 4);
  Server server(backend, env.tokenizer, quietConfig(4));
  auto a = server.submit(makeRequest("hola mundo", 20, sampled(1)));
  auto b = server.submit(makeRequest("hola mundo", 20, sampled(2)));
  auto c = server.submit(makeRequest("hola mundo", 20, sampled(1)));
  const Completion ca = a.get();
  const Completion cb = b.get();
  const Completion cc = c.get();
  EXPECT_TRUE(ca.tokens != cb.tokens);  // each request has its own generator
  EXPECT_TRUE(ca.tokens == cc.tokens);  // and the same seed repeats
}

TEST(completion_timestamps_are_ordered) {
  Env env;
  CpuBackend backend(env.weights, 2);
  Server server(backend, env.tokenizer, quietConfig(2));
  const Completion completion = server.submit(makeRequest("hola mundo", 8, greedy())).get();
  EXPECT_TRUE(completion.submittedAt <= completion.enqueuedAt);
  EXPECT_TRUE(completion.enqueuedAt <= completion.admittedAt);
  EXPECT_TRUE(completion.admittedAt <= completion.firstTokenAt);
  EXPECT_TRUE(completion.firstTokenAt <= completion.finishedAt);
  EXPECT_NEAR(completion.tokenizeMs() + completion.queueMs() + completion.prefillMs() + completion.decodeMs(),
              completion.totalMs(), 1e-6);
  EXPECT_EQ(completion.finish, FinishReason::MaxTokens);
  EXPECT_EQ(static_cast<int>(completion.tokens.size()), 8);
}

// ---- rejections ----

TEST(bad_requests_are_rejected_through_the_future) {
  Env env;
  CpuBackend backend(env.weights, 2);
  Server server(backend, env.tokenizer, quietConfig(2));

  auto empty = server.submit(makeRequest("", 5, greedy()));
  EXPECT_TRUE(failsWith<RequestRejected>(empty));

  auto zeroTokens = server.submit(makeRequest("hola", 0, greedy()));
  EXPECT_TRUE(failsWith<RequestRejected>(zeroTokens));

  auto negativeTokens = server.submit(makeRequest("hola", -3, greedy()));
  EXPECT_TRUE(failsWith<RequestRejected>(negativeTokens));

  SamplingParams badTemperature = greedy();
  badTemperature.temperature = -1.0f;
  auto negativeTemperature = server.submit(makeRequest("hola", 5, badTemperature));
  EXPECT_TRUE(failsWith<RequestRejected>(negativeTemperature));

  SamplingParams badTopP = sampled(1);
  badTopP.topP = -0.5f;
  auto negativeTopP = server.submit(makeRequest("hola", 5, badTopP));
  EXPECT_TRUE(failsWith<RequestRejected>(negativeTopP));

  // infinity is not a setting either: a temperature of infinity flattens every logit and a top_p of infinity is no cut
  SamplingParams infiniteTemperature = sampled(1);
  infiniteTemperature.temperature = std::numeric_limits<float>::infinity();
  {
    auto rejected = server.submit(makeRequest("hola", 5, infiniteTemperature));
    EXPECT_TRUE(failsWith<RequestRejected>(rejected));
  }
  SamplingParams infiniteTopP = sampled(1);
  infiniteTopP.topP = std::numeric_limits<float>::infinity();
  {
    auto rejected = server.submit(makeRequest("hola", 5, infiniteTopP));
    EXPECT_TRUE(failsWith<RequestRejected>(rejected));
  }
  SamplingParams nanTemperature = sampled(1);
  nanTemperature.temperature = std::numeric_limits<float>::quiet_NaN();
  {
    auto rejected = server.submit(makeRequest("hola", 5, nanTemperature));
    EXPECT_TRUE(failsWith<RequestRejected>(rejected));
  }

  // one token more than the context
  auto tooLong = server.submit(makeRequest(std::string(CONTEXT + 1, 'a'), 5, greedy()));
  EXPECT_TRUE(failsWith<RequestRejected>(tooLong));

  // a huge prompt is refused before it is tokenized (a pass of BPE per merge over its bytes)
  auto huge = server.submit(makeRequest(std::string(10'000'000, 'a'), 5, greedy()));
  EXPECT_TRUE(failsWith<RequestRejected>(huge));

  // the server still works, and the rejected requests never entered the queue
  const Completion ok = server.submit(makeRequest("hola", 5, greedy())).get();
  EXPECT_EQ(static_cast<int>(ok.tokens.size()), 5);
  server.shutdown();
  const MetricsSnapshot metrics = server.snapshot();
  EXPECT_EQ(metrics.rejected, 10u);
  EXPECT_EQ(metrics.submitted, 1u);
  EXPECT_EQ(metrics.completed, 1u);
}

TEST(prompt_that_fills_the_context_gets_one_token_and_longer_requests_are_clamped) {
  Env env;
  CpuBackend backend(env.weights, 2);
  Server server(backend, env.tokenizer, quietConfig(2));

  // exactly CONTEXT tokens: the model can still produce one token (generate.cpp: context - prompt + 1)
  const std::string full(CONTEXT, 'a');
  const Completion filled = server.submit(makeRequest(full, 10, greedy())).get();
  EXPECT_EQ(static_cast<int>(filled.tokens.size()), 1);
  EXPECT_EQ(filled.finish, FinishReason::ContextLimit);
  EXPECT_TRUE(filled.tokens == referenceTokens(env, full, 10, greedy()));

  // a request that asks for more than fits is clamped, not rejected
  const Completion clamped = server.submit(makeRequest("hola mundo", 100000, greedy())).get();
  const int promptTokens = clamped.promptTokens;
  EXPECT_EQ(static_cast<int>(clamped.tokens.size()), CONTEXT - promptTokens + 1);
  EXPECT_EQ(clamped.finish, FinishReason::ContextLimit);
  EXPECT_TRUE(clamped.tokens == referenceTokens(env, "hola mundo", 100000, greedy()));

  // the request that stops by itself at the context is not the same as one that asked for few tokens
  const Completion exact = server.submit(makeRequest("hola mundo", CONTEXT - promptTokens + 1, greedy())).get();
  EXPECT_EQ(exact.finish, FinishReason::MaxTokens);
}

TEST(full_queue_answers_server_busy_and_the_accepted_requests_still_finish) {
  Env env;
  CpuBackend backend(env.weights, 1);
  SpyBackend spy(backend);
  spy.useGate.store(true);
  Server server(spy, env.tokenizer, quietConfig(1, 2));

  auto first = server.submit(makeRequest("hola", 4, greedy()));
  spy.prefillEntered.get_future().wait();  // the scheduler took the first request and is held in prefill
  auto second = server.submit(makeRequest("hola mundo", 4, greedy()));
  auto third = server.submit(makeRequest("la tierra", 4, greedy()));
  auto fourth = server.submit(makeRequest("paz", 4, greedy()));  // the queue holds 2
  EXPECT_TRUE(failsWith<ServerBusy>(fourth));
  EXPECT_EQ(server.snapshot().queueDepth, 2);

  spy.releasePrefillGate.set_value();
  EXPECT_EQ(static_cast<int>(first.get().tokens.size()), 4);
  EXPECT_EQ(static_cast<int>(second.get().tokens.size()), 4);
  EXPECT_EQ(static_cast<int>(third.get().tokens.size()), 4);
  server.shutdown();
  EXPECT_EQ(server.snapshot().rejected, 1u);
  EXPECT_EQ(server.snapshot().submitted, 3u);  // the refused one is not counted as accepted
}

// ---- shutdown ----

TEST(drain_shutdown_finishes_every_pending_request) {
  Env env;
  CpuBackend backend(env.weights, 2);
  SpyBackend spy(backend);
  spy.useGate.store(true);
  Server server(spy, env.tokenizer, quietConfig(2));

  std::vector<std::future<Completion>> futures;
  for (size_t i = 0; i < 6; ++i) futures.push_back(server.submit(makeRequest(prompts()[i], 7, greedy())));
  spy.prefillEntered.get_future().wait();
  server.stop(ShutdownMode::Drain);  // returns at once; the scheduler is still inside prefill
  auto afterStop = server.submit(makeRequest("hola", 3, greedy()));
  EXPECT_TRUE(failsWith<ServerStopped>(afterStop));  // new work is refused...
  spy.releasePrefillGate.set_value();
  server.join();
  for (size_t i = 0; i < futures.size(); ++i) {  // ...the old work is all finished
    EXPECT_TRUE(futures[i].get().tokens == referenceTokens(env, prompts()[i], 7, greedy()));
  }
  const MetricsSnapshot metrics = server.snapshot();
  EXPECT_EQ(metrics.completed, 6u);
  EXPECT_EQ(metrics.failed, 0u);
}

TEST(cancel_shutdown_fails_every_pending_request_exactly_once) {
  Env env;
  CpuBackend backend(env.weights, 2);
  SpyBackend spy(backend);
  spy.useGate.store(true);
  Server server(spy, env.tokenizer, quietConfig(2));

  std::vector<std::future<Completion>> futures;
  for (size_t i = 0; i < 6; ++i) futures.push_back(server.submit(makeRequest(prompts()[i], 30, greedy())));
  spy.prefillEntered.get_future().wait();
  server.stop(ShutdownMode::Cancel);
  spy.releasePrefillGate.set_value();
  server.join();

  int failed = 0;
  for (std::future<Completion>& future : futures) {
    if (failsWith<ServerStopped>(future)) ++failed;  // get() on a used future would throw, so one call each
  }
  EXPECT_EQ(failed, 6);
  const MetricsSnapshot metrics = server.snapshot();
  EXPECT_EQ(metrics.submitted, 6u);
  EXPECT_EQ(metrics.completed + metrics.failed, 6u);
  EXPECT_EQ(metrics.queueDepth, 0);
  EXPECT_EQ(metrics.activeBatch, 0);
}

TEST(destroying_a_busy_server_answers_every_request) {
  Env env;
  CpuBackend backend(env.weights, 4);
  std::vector<std::future<Completion>> futures;
  {
    Server server(backend, env.tokenizer, quietConfig(4));
    for (int i = 0; i < 12; ++i) futures.push_back(server.submit(makeRequest("hola mundo", 9, sampled(static_cast<uint32_t>(i)))));
  }  // the destructor drains
  for (std::future<Completion>& future : futures) EXPECT_EQ(static_cast<int>(future.get().tokens.size()), 9);
}

TEST(shutdown_twice_and_from_two_threads_is_harmless) {
  Env env;
  CpuBackend backend(env.weights, 2);
  Server server(backend, env.tokenizer, quietConfig(2));
  auto future = server.submit(makeRequest("hola", 5, greedy()));
  std::thread other([&] { server.shutdown(); });
  server.shutdown();
  other.join();
  server.shutdown();
  EXPECT_EQ(static_cast<int>(future.get().tokens.size()), 5);
}

TEST(clients_racing_with_shutdown_get_a_value_or_server_stopped_never_nothing) {
  Env env;
  CpuBackend backend(env.weights, 4);
  Server server(backend, env.tokenizer, quietConfig(4));
  constexpr int CLIENTS = 8;
  std::atomic<int> answered{0};
  std::atomic<int> sent{0};
  std::vector<std::thread> clients;
  for (int c = 0; c < CLIENTS; ++c) {
    clients.emplace_back([&, c] {
      for (int r = 0; r < 10; ++r) {
        auto future = server.submit(makeRequest("hola", 3 + (c + r) % 3, greedy()));
        sent.fetch_add(1);
        try {
          future.get();
          answered.fetch_add(1);
        } catch (const ServerStopped&) {
          answered.fetch_add(1);
        }
      }
    });
  }
  server.shutdown(ShutdownMode::Cancel);  // while the clients are still submitting
  for (std::thread& client : clients) client.join();
  EXPECT_EQ(answered.load(), sent.load());
  EXPECT_EQ(sent.load(), CLIENTS * 10);
}

// ---- continuous batching ----

TEST(a_request_that_arrives_mid_flight_joins_the_next_step_and_can_finish_first) {
  Env env;
  CpuBackend backend(env.weights, 4);
  SpyBackend spy(backend);
  Server server(spy, env.tokenizer, quietConfig(4));

  std::future<Completion> late;
  spy.onDecode = [&](int step) {
    if (step == 0) late = server.submit(makeRequest("paz", 3, greedy()));  // arrives while A decodes
  };
  auto early = server.submit(makeRequest("hola mundo", 14, greedy()));
  const Completion a = early.get();
  server.shutdown();  // joins the scheduler, so reading `late` and the spy below is ordered after it
  const Completion b = late.get();

  EXPECT_TRUE(a.tokens == referenceTokens(env, "hola mundo", 14, greedy()));
  EXPECT_TRUE(b.tokens == referenceTokens(env, "paz", 3, greedy()));
  EXPECT_TRUE(b.finishedAt < a.finishedAt);  // the short request left the batch before the long one
  EXPECT_TRUE(spy.batchSizes.size() >= 2);
  EXPECT_EQ(spy.batchSizes[0], 1);
  EXPECT_EQ(spy.batchSizes[1], 2);           // joined at the very next step
  EXPECT_EQ(spy.batchSizes.back(), 1);       // and after it left, A went on alone
}

TEST(the_batch_never_exceeds_max_batch_and_slots_are_valid_and_distinct) {
  Env env;
  constexpr int MAX_BATCH = 3;
  CpuBackend backend(env.weights, MAX_BATCH);
  SpyBackend spy(backend);
  Server server(spy, env.tokenizer, quietConfig(MAX_BATCH));
  // Hold the scheduler inside the first decode step until all 14 requests are queued, so the next
  // admission finds 13 waiting and fills the batch (without the hold the clients could be slower than
  // the scheduler and the batch would never fill).
  std::promise<void> allSubmitted;
  std::shared_future<void> everyoneIsIn = allSubmitted.get_future().share();
  spy.onDecode = [&](int step) {
    if (step == 0) everyoneIsIn.wait();
  };
  std::vector<std::future<Completion>> futures;
  for (int i = 0; i < 14; ++i) {
    futures.push_back(server.submit(makeRequest(prompts()[static_cast<size_t>(i) % prompts().size()], 4 + i % 5, greedy())));
  }
  allSubmitted.set_value();
  for (auto& future : futures) future.get();
  server.shutdown();
  int widest = 0;
  for (const int size : spy.batchSizes) widest = std::max(widest, size);
  EXPECT_EQ(widest, MAX_BATCH);  // 14 requests at once do fill the batch...
  EXPECT_TRUE(widest <= MAX_BATCH);  // ...and never beyond it
  EXPECT_TRUE(!spy.slotProblem);
}

TEST(only_the_scheduler_thread_calls_the_backend) {
  Env env;
  CpuBackend backend(env.weights, 4);
  SpyBackend spy(backend);
  Server server(spy, env.tokenizer, quietConfig(4));
  std::vector<std::thread> clients;
  for (int c = 0; c < 4; ++c) {
    clients.emplace_back([&] {
      for (int r = 0; r < 3; ++r) server.submit(makeRequest("hola", 4, greedy())).get();
    });
  }
  for (std::thread& client : clients) client.join();
  server.shutdown();
  EXPECT_EQ(static_cast<int>(spy.threads.size()), 1);
  EXPECT_TRUE(spy.threads.count(std::this_thread::get_id()) == 0);
}

TEST(a_request_for_one_token_leaves_right_after_prefill) {
  Env env;
  CpuBackend backend(env.weights, 2);
  SpyBackend spy(backend);
  Server server(spy, env.tokenizer, quietConfig(2));
  const Completion one = server.submit(makeRequest("hola mundo", 1, greedy())).get();
  server.shutdown();
  EXPECT_EQ(static_cast<int>(one.tokens.size()), 1);
  EXPECT_TRUE(one.tokens == referenceTokens(env, "hola mundo", 1, greedy()));
  EXPECT_EQ(static_cast<int>(spy.batchSizes.size()), 0);  // no decode step was needed
}

// ---- backend failures ----

TEST(a_prefill_failure_fails_that_request_with_a_generic_error_and_the_server_goes_on) {
  Env env;
  CpuBackend backend(env.weights, 2);
  SpyBackend spy(backend);
  std::vector<std::string> logged;
  std::mutex logMutex;
  ServerConfig config = quietConfig(2);
  config.logSink = [&](const std::string& line) {
    std::lock_guard<std::mutex> lock(logMutex);
    logged.push_back(line);
  };
  Server server(spy, env.tokenizer, config);

  spy.failPrefill.store(true);
  auto broken = server.submit(makeRequest("hola", 5, greedy()));
  try {
    broken.get();
    EXPECT_TRUE(false);
  } catch (const InternalError& error) {
    // the client gets no detail of the backend failure
    EXPECT_TRUE(std::string(error.what()).find("injected") == std::string::npos);
  } catch (...) {
    EXPECT_TRUE(false);
  }
  spy.failPrefill.store(false);
  const Completion ok = server.submit(makeRequest("hola", 5, greedy())).get();
  EXPECT_TRUE(ok.tokens == referenceTokens(env, "hola", 5, greedy()));
  server.shutdown();

  EXPECT_EQ(server.snapshot().failed, 1u);
  std::lock_guard<std::mutex> lock(logMutex);
  bool detailLogged = false;
  for (const std::string& line : logged) detailLogged = detailLogged || line.find("injected prefill failure") != std::string::npos;
  EXPECT_TRUE(detailLogged);  // the detail goes to the log
}

TEST(a_decode_failure_fails_the_active_requests_and_frees_their_slots) {
  Env env;
  CpuBackend backend(env.weights, 2);
  SpyBackend spy(backend);
  Server server(spy, env.tokenizer, quietConfig(2));

  spy.failDecode.store(true);
  auto a = server.submit(makeRequest("hola", 9, greedy()));
  auto b = server.submit(makeRequest("paz", 9, greedy()));
  EXPECT_TRUE(failsWith<InternalError>(a));
  EXPECT_TRUE(failsWith<InternalError>(b));
  spy.failDecode.store(false);

  // both slots are free again and a reused cache carries nothing of the failed requests
  for (int i = 0; i < 4; ++i) {
    const Completion ok = server.submit(makeRequest(prompts()[static_cast<size_t>(i)], 9, greedy())).get();
    EXPECT_TRUE(ok.tokens == referenceTokens(env, prompts()[static_cast<size_t>(i)], 9, greedy()));
  }
  server.shutdown();
  EXPECT_EQ(server.snapshot().failed, 2u);
}

// ---- CPU backend ----

TEST(cpu_backend_modes_give_the_same_tokens) {
  Env env;
  std::vector<std::vector<uint16_t>> results[3];
  for (int mode = 0; mode < 3; ++mode) {
    std::unique_ptr<CpuBackend> owned;
    if (mode == 0) {
      owned = std::make_unique<CpuBackend>(env.weights, 4);
    } else {
      owned = std::make_unique<CpuBackend>(env.weights, 4, 3,
                                           mode == 1 ? CpuParallelism::IntraOp : CpuParallelism::AcrossRequests);
    }
    CpuBackend& backend = *owned;
    Server server(backend, env.tokenizer, quietConfig(4));
    std::vector<std::future<Completion>> futures;
    for (size_t i = 0; i < prompts().size(); ++i) {
      futures.push_back(server.submit(makeRequest(prompts()[i], 10, sampled(static_cast<uint32_t>(7 + i)))));
    }
    for (auto& future : futures) results[mode].push_back(future.get().tokens);
  }
  EXPECT_TRUE(results[0] == results[1]);
  EXPECT_TRUE(results[0] == results[2]);
}

TEST(cpu_backend_refuses_a_batch_that_repeats_a_slot_and_changes_nothing) {
  Env env;
  for (const CpuParallelism mode : {CpuParallelism::IntraOp, CpuParallelism::AcrossRequests}) {
    CpuBackend backend(env.weights, 3, 2, mode);
    Sampler a(sampled(1)), b(sampled(2));
    const std::vector<uint16_t> prompt = {1, 2, 3};
    PrefillItem prefills[2];
    prefills[0].slot = 1;
    prefills[0].prompt = &prompt;
    prefills[0].sampler = &a;
    prefills[1] = prefills[0];
    prefills[1].sampler = &b;
    int first[2] = {-1, -1};
    bool threw = false;
    try {
      backend.prefill(prefills, 2, first);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    EXPECT_TRUE(threw);  // both items name slot 1
    EXPECT_EQ(first[0], -1);
    // with distinct slots the same call works, and then a decode batch that repeats a slot is refused too
    prefills[1].slot = 2;
    backend.prefill(prefills, 2, first);
    DecodeItem steps[2];
    steps[0].slot = 1;
    steps[0].token = static_cast<uint16_t>(first[0]);
    steps[0].sampler = &a;
    steps[1] = steps[0];
    steps[1].sampler = &b;
    int next[2] = {-1, -1};
    threw = false;
    try {
      backend.decodeStep(steps, 2, next);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    EXPECT_TRUE(threw);
    EXPECT_EQ(next[0], -1);
  }
}

TEST(cpu_backend_reports_the_kv_memory_of_a_slot) {
  Env env;
  CpuBackend backend(env.weights, 5);
  EXPECT_EQ(backend.numSlots(), 5);
  KvCache cache = env.reference.newCache();
  EXPECT_EQ(backend.kvBytesPerSlot(), kvCacheBytes(env.weights.config, cache.capacity));
  EXPECT_TRUE(backend.kvBytesPerSlot() < cache.sizeInBytes());  // the convolution history is not counted
}

TEST(server_refuses_a_batch_larger_than_the_backend_slots_and_a_mismatched_tokenizer) {
  Env env;
  CpuBackend backend(env.weights, 2);
  bool threw = false;
  try {
    Server server(backend, env.tokenizer, quietConfig(3));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);

  threw = false;
  try {
    const BpeTokenizer other({{104, 111}});
    Server server(backend, other, quietConfig(2));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

// ---- metrics ----

TEST(metrics_add_up_after_a_run) {
  Env env;
  CpuBackend backend(env.weights, 4);
  Server server(backend, env.tokenizer, quietConfig(4));
  std::vector<std::future<Completion>> futures;
  for (int i = 0; i < 10; ++i) futures.push_back(server.submit(makeRequest(prompts()[static_cast<size_t>(i) % prompts().size()], 3 + i, greedy())));
  uint64_t tokens = 0;
  uint64_t promptTokens = 0;
  std::vector<double> totals;
  for (auto& future : futures) {
    const Completion completion = future.get();
    tokens += completion.tokens.size();
    promptTokens += static_cast<uint64_t>(completion.promptTokens);
    totals.push_back(completion.totalMs());
  }
  server.shutdown();
  const MetricsSnapshot m = server.snapshot();
  EXPECT_EQ(m.completed, 10u);
  EXPECT_EQ(m.tokensGenerated, tokens);
  EXPECT_EQ(m.promptTokens, promptTokens);
  // every token after the first of each request comes from a decode step slot
  EXPECT_EQ(m.batchSlotsUsed, tokens - 10u);
  EXPECT_TRUE(m.decodeSteps > 0);
  EXPECT_TRUE(m.batchSlotsUsed >= m.decodeSteps);
  EXPECT_TRUE(m.meanBatch() >= 1.0 && m.meanBatch() <= 4.0);
  EXPECT_EQ(m.latencySamples, 10u);
  EXPECT_NEAR(m.p50Ms, percentile(totals, 0.5), 1e-9);
  EXPECT_NEAR(m.p95Ms, percentile(totals, 0.95), 1e-9);
  EXPECT_TRUE(m.p50Ms <= m.p95Ms);
  EXPECT_TRUE(m.elapsedSeconds > 0.0);
}

TEST(percentile_interpolates_like_numpy) {
  EXPECT_NEAR(percentile({5.0}, 0.95), 5.0, 1e-12);
  EXPECT_NEAR(percentile({1.0, 2.0, 3.0, 4.0}, 0.5), 2.5, 1e-12);
  EXPECT_NEAR(percentile({4.0, 1.0, 3.0, 2.0}, 0.0), 1.0, 1e-12);   // unsorted input
  EXPECT_NEAR(percentile({4.0, 1.0, 3.0, 2.0}, 1.0), 4.0, 1e-12);
  EXPECT_NEAR(percentile({10.0, 20.0, 30.0, 40.0, 50.0}, 0.95), 48.0, 1e-9);  // numpy: 48.0
  EXPECT_NEAR(percentile({}, 0.5), 0.0, 1e-12);
  EXPECT_NEAR(percentile({1.0, 2.0}, 1.5), 2.0, 1e-12);   // clamped
  EXPECT_NEAR(percentile({1.0, 2.0}, -1.0), 1.0, 1e-12);
}

TEST(latency_log_is_safe_under_concurrent_writers_and_readers) {
  LatencyLog log;
  std::atomic<bool> stop{false};
  std::thread reader([&] {
    while (!stop.load()) {
      const std::vector<double> copy = log.samples();
      EXPECT_TRUE(copy.size() <= 4000u);
    }
  });
  std::vector<std::thread> writers;
  for (int w = 0; w < 4; ++w) {
    writers.emplace_back([&] {
      for (int i = 0; i < 1000; ++i) log.add(static_cast<double>(i));
    });
  }
  for (std::thread& writer : writers) writer.join();
  stop.store(true);
  reader.join();
  EXPECT_EQ(static_cast<int>(log.samples().size()), 4000);
}

// ---- the live reporter ----

TEST(reporter_calls_back_periodically_and_stops_at_once) {
  Env env;
  CpuBackend backend(env.weights, 2);
  Server server(backend, env.tokenizer, quietConfig(2));

  std::mutex mutex;
  std::condition_variable enough;
  int calls = 0;
  {
    MetricsReporter reporter(server, std::chrono::milliseconds(2), [&](const MetricsSnapshot&) {
      std::lock_guard<std::mutex> lock(mutex);
      ++calls;
      enough.notify_all();
    });
    std::unique_lock<std::mutex> lock(mutex);
    EXPECT_TRUE(enough.wait_for(lock, std::chrono::seconds(10), [&] { return calls >= 3; }));
  }
  // an hour-long period must not delay the destructor: the wait is on a condition variable, not a sleep
  const auto before = std::chrono::steady_clock::now();
  {
    MetricsReporter slow(server, std::chrono::hours(1), [](const MetricsSnapshot&) {});
  }
  const double stopMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count();
  EXPECT_TRUE(stopMs < 1000.0);
}

}  // namespace

int main() {
  return RUN_ALL_TESTS();
}
