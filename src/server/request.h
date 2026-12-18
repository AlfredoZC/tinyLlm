#pragma once

// What a client sends to the server and what it gets back (the Request / Completion pair of
// reference/server_example/tiny_server.cpp), plus the exception types a future can carry.
//
//   server_example           here
//   Request                  GenerationRequest (the client's part) + Server::Pending (the server's part,
//                            with the promise; private to the server)
//   Completion               Completion, with the five time points of the request instead of three
//                            durations, so the time breakdown of the report can be computed from them
//
// The errors travel through the future (std::promise::set_exception, 04_tasks_futures_promises/example_22.cpp),
// so submit never throws: the client sees every failure at get(). The messages are generic on purpose; the
// detail of an internal failure goes to the server log, not to the client.

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "sampling/sampler.h"

namespace tinyllm {

using Clock = std::chrono::steady_clock;

inline double millisecondsBetween(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

struct GenerationRequest {
  std::string prompt;
  int maxNewTokens = 50;   // asked for; clamped to what the context allows (FinishReason::ContextLimit)
  SamplingParams sampling;  // per request, seed included: the tokens depend only on prompt + sampling
};

enum class FinishReason {
  MaxTokens,     // produced the maxNewTokens that were asked for
  ContextLimit,  // stopped earlier because prompt + generated tokens filled the model's context
};

struct Completion {
  uint64_t id = 0;
  std::string prompt;
  std::string text;                 // the generated tokens decoded (the prompt is not repeated)
  std::vector<uint16_t> tokens;     // the generated tokens
  int promptTokens = 0;
  FinishReason finish = FinishReason::MaxTokens;

  // The life of the request, in the order it happens:
  //   submitted   submit() was called by the client
  //   enqueued    prompt tokenized and checked, request in the queue            (client thread)
  //   admitted    the scheduler took it from the queue and started its prefill  (scheduler thread)
  //   firstToken  prefill done and the first token sampled
  //   finished    last token sampled; the promise is fulfilled right after this
  // The client adds a sixth point itself when future.get() returns (the wake-up cost).
  Clock::time_point submittedAt, enqueuedAt, admittedAt, firstTokenAt, finishedAt;

  double tokenizeMs() const { return millisecondsBetween(submittedAt, enqueuedAt); }
  double queueMs() const { return millisecondsBetween(enqueuedAt, admittedAt); }
  double prefillMs() const { return millisecondsBetween(admittedAt, firstTokenAt); }
  double decodeMs() const { return millisecondsBetween(firstTokenAt, finishedAt); }
  double totalMs() const { return millisecondsBetween(submittedAt, finishedAt); }
};

// The request itself is wrong (empty prompt, longer than the context, bad sampling parameters...).
struct RequestRejected : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};
// The queue is full: try again later.
struct ServerBusy : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// The server is shut down (submit after stop) or was cancelled while the request was pending.
struct ServerStopped : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// The backend failed while serving this request. The message never carries the detail.
struct InternalError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

}  // namespace tinyllm
