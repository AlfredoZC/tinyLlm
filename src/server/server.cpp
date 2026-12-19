#include "server/server.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <utility>

namespace tinyllm {

namespace {

// JSON string escaping for the log lines (quotes, backslash and control characters).
std::string jsonEscape(const std::string& text) {
  std::string out;
  for (const char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
          out += buffer;
        } else {
          out += c;
        }
    }
  }
  return out;
}

template <typename Exception>
std::exception_ptr makeError(const std::string& message) {
  return std::make_exception_ptr(Exception(message));
}

}  // namespace

Server::Server(InferenceBackend& backend, const BpeTokenizer& tokenizer, ServerConfig config)
    : backend_(backend),
      tokenizer_(tokenizer),
      config_(std::move(config)),
      vocabSize_(backend.config().vocabSize),
      context_(backend.config().context),
      queue_(config_.maxQueued) {
  if (config_.maxBatch < 1 || config_.maxBatch > backend.numSlots()) {
    throw std::invalid_argument("maxBatch " + std::to_string(config_.maxBatch) + " is outside 1.." +
                                std::to_string(backend.numSlots()) + " (the slots of the backend)");
  }
  if (config_.maxQueued < 1) {
    throw std::invalid_argument("maxQueued must be at least 1");
  }
  if (static_cast<int>(tokenizer.vocabSize()) != vocabSize_) {
    throw std::invalid_argument("the tokenizer has " + std::to_string(tokenizer.vocabSize()) +
                                " tokens but the model has a vocabulary of " + std::to_string(vocabSize_));
  }
  if (!config_.logSink) {
    config_.logSink = [](const std::string& line) { std::fprintf(stderr, "%s\n", line.c_str()); };
  }
  size_t longestToken = 1;
  for (unsigned int id = 0; id < tokenizer.vocabSize(); ++id) {
    longestToken = std::max(longestToken, tokenizer.tokenBytes(static_cast<TokenId>(id)).size());
  }
  maxPromptBytes_ = longestToken * static_cast<size_t>(context_);

  const size_t batch = static_cast<size_t>(config_.maxBatch);
  active_.reserve(batch);
  finished_.reserve(batch);
  freeSlots_.reserve(batch);
  for (int slot = config_.maxBatch - 1; slot >= 0; --slot) freeSlots_.push_back(slot);  // slot 0 is used first
  prefillItems_.reserve(batch);
  decodeItems_.reserve(batch);
  tokensOut_.assign(batch, 0);
  taken_.items.reserve(batch);

  startedAt_ = Clock::now();
  scheduler_ = std::thread([this] { schedulerMain(); });
}

Server::~Server() {
  shutdown(ShutdownMode::Drain);
}

// ---- client side ----

std::future<Completion> Server::refuse(std::exception_ptr error) {
  std::promise<Completion> promise;
  std::future<Completion> future = promise.get_future();
  promise.set_exception(std::move(error));
  counters_.rejected.fetch_add(1);
  return future;
}

std::future<Completion> Server::submit(GenerationRequest request) {
  const Clock::time_point submittedAt = Clock::now();
  const uint64_t id = nextId_.fetch_add(1);
  try {
    if (request.maxNewTokens < 1) {
      return refuse(makeError<RequestRejected>("maxNewTokens must be at least 1"));
    }
    try {
      validate_sampling_params(request.sampling);
    } catch (const std::invalid_argument& error) {
      return refuse(makeError<RequestRejected>(std::string("invalid sampling parameters: ") + error.what()));
    }
    if (request.prompt.empty()) {
      return refuse(makeError<RequestRejected>("the prompt is empty"));
    }
    if (request.prompt.size() > maxPromptBytes_) {
      return refuse(makeError<RequestRejected>("the prompt is longer than the context of " +
                                                   std::to_string(context_) + " tokens"));
    }

    auto pending = std::make_unique<Pending>();
    pending->id = id;
    pending->promptTokens = tokenizer_.encode(request.prompt);  // const and read-only: safe from any thread
    const int promptLength = static_cast<int>(pending->promptTokens.size());
    if (promptLength > context_) {
      return refuse(makeError<RequestRejected>("the prompt has " + std::to_string(promptLength) +
                                                   " tokens but the context is " + std::to_string(context_)));
    }
    // The first token comes from the prefill, each further one from a decode step at the next position, so
    // a prompt of n tokens leaves room for context - n + 1 generated tokens (as apps/generate.cpp).
    const int room = context_ - promptLength + 1;
    pending->limit = std::min(request.maxNewTokens, room);
    pending->clamped = request.maxNewTokens > room;
    pending->prompt = std::move(request.prompt);
    pending->sampling = request.sampling;
    pending->submittedAt = submittedAt;
    std::future<Completion> future = pending->promise.get_future();

    // Counted before the push so the depth never goes negative when the scheduler is quicker than we are.
    counters_.queueDepth.fetch_add(1);
    counters_.submitted.fetch_add(1);
    pending->enqueuedAt = Clock::now();
    switch (queue_.push(pending)) {
      case RequestQueue<Pending>::PushResult::Accepted:
        return future;
      case RequestQueue<Pending>::PushResult::Full:
        counters_.queueDepth.fetch_sub(1);
        counters_.submitted.fetch_sub(1);
        pending->promise.set_exception(makeError<ServerBusy>("the server is busy: the queue is full"));
        counters_.rejected.fetch_add(1);
        return future;
      case RequestQueue<Pending>::PushResult::Closed:
        counters_.queueDepth.fetch_sub(1);
        counters_.submitted.fetch_sub(1);
        pending->promise.set_exception(makeError<ServerStopped>("the server is shut down"));
        counters_.rejected.fetch_add(1);
        return future;
    }
    return future;
  } catch (const std::exception& error) {
    logError("submit_failed", error.what(), {id});
    return refuse(makeError<InternalError>("internal error"));
  }
}

// ---- shutdown ----

void Server::stop(ShutdownMode mode) {
  if (mode == ShutdownMode::Cancel) {
    queue_.cancel();
  } else {
    queue_.close();
  }
}

void Server::join() {
  std::lock_guard<std::mutex> lock(joinMutex_);
  if (scheduler_.joinable()) scheduler_.join();
}

// ---- metrics ----

MetricsSnapshot Server::snapshot() const {
  MetricsSnapshot s;
  s.takenAt = Clock::now();
  s.submitted = counters_.submitted.load();
  s.rejected = counters_.rejected.load();
  s.completed = counters_.completed.load();
  s.failed = counters_.failed.load();
  s.promptTokens = counters_.promptTokens.load();
  s.tokensGenerated = counters_.tokensGenerated.load();
  s.decodeSteps = counters_.decodeSteps.load();
  s.batchSlotsUsed = counters_.batchSlotsUsed.load();
  s.queueDepth = counters_.queueDepth.load();
  s.activeBatch = counters_.activeBatch.load();
  const std::vector<double> latencies = latencies_.samples();
  s.latencySamples = latencies.size();
  if (!latencies.empty()) {
    double sum = 0.0;
    for (const double value : latencies) sum += value;
    s.meanMs = sum / static_cast<double>(latencies.size());
    s.p50Ms = percentile(latencies, 0.50);
    s.p95Ms = percentile(latencies, 0.95);
  }
  s.elapsedSeconds = std::chrono::duration<double>(s.takenAt - startedAt_).count();
  return s;
}

// ---- scheduler thread ----

void Server::schedulerMain() {
  try {
    schedulerLoop();
  } catch (const std::exception& error) {
    // Not expected (the backend calls are guarded below). Do not leave anyone waiting: refuse new work and
    // fail everything that is queued or in the batch.
    logError("scheduler_failed", error.what(), {});
  } catch (...) {
    logError("scheduler_failed", "unknown exception", {});
  }
  queue_.cancel();
  queue_.take(0, false, taken_);
  failPending(taken_.items, makeError<ServerStopped>("the server stopped"));
  releaseAll();
}

void Server::schedulerLoop() {
  for (;;) {
    // Block only when there is nothing to decode (tiny_server.cpp: take(freeSlots, active_.empty())).
    queue_.take(freeSlots_.size(), active_.empty(), taken_);
    if (taken_.cancelled) {
      failPending(taken_.items, makeError<ServerStopped>("the server was shut down before the request finished"));
      releaseAll();
      return;
    }
    counters_.queueDepth.fetch_sub(static_cast<int>(taken_.items.size()));
    admit(taken_.items);
    retireFinished();  // a request for one token is complete after its prefill
    if (!active_.empty()) {
      decodeOnce();
      retireFinished();
    } else if (taken_.drained) {
      return;
    }
  }
}

void Server::admit(std::vector<std::unique_ptr<Pending>>& incoming) {
  if (incoming.empty()) return;
  std::vector<std::unique_ptr<Sequence>> fresh;
  fresh.reserve(incoming.size());
  prefillItems_.clear();
  try {
    for (std::unique_ptr<Pending>& pending : incoming) {
      // The slot leaves the free list only once the Sequence exists: if building it throws, the slot is still free.
      const int slot = freeSlots_.back();
      fresh.push_back(std::make_unique<Sequence>(std::move(pending), slot));
      freeSlots_.pop_back();
      Sequence& sequence = *fresh.back();
      sequence.admittedAt = Clock::now();
      sequence.generated.reserve(static_cast<size_t>(sequence.request->limit));
      PrefillItem item;
      item.slot = slot;
      item.prompt = &sequence.request->promptTokens;
      item.sampler = &sequence.sampler;
      prefillItems_.push_back(item);
    }
    backend_.prefill(prefillItems_.data(), static_cast<int>(prefillItems_.size()), tokensOut_.data());
  } catch (const std::exception& error) {
    std::vector<uint64_t> ids;
    for (const std::unique_ptr<Sequence>& sequence : fresh) ids.push_back(sequence->request->id);
    logError("prefill_failed", error.what(), ids);
    const std::exception_ptr internalError = makeError<InternalError>("internal error while serving the request");
    failSequences(fresh, internalError);
    // The requests that were not turned into a Sequence yet (the loop stopped before them) still hold their promise:
    // answer them too, or their clients would get a broken promise. Their queue depth was already subtracted in run().
    for (std::unique_ptr<Pending>& left : incoming) {
      if (left) {
        counters_.failed.fetch_add(1);
        left->promise.set_exception(internalError);
      }
    }
    return;
  }
  const Clock::time_point now = Clock::now();
  for (size_t i = 0; i < fresh.size(); ++i) {
    Sequence& sequence = *fresh[i];
    sequence.firstTokenAt = now;
    sequence.generated.push_back(static_cast<uint16_t>(tokensOut_[i]));
    counters_.promptTokens.fetch_add(sequence.request->promptTokens.size());
    counters_.tokensGenerated.fetch_add(1);
    active_.push_back(std::move(fresh[i]));
  }
  counters_.activeBatch.store(static_cast<int>(active_.size()));
}

void Server::decodeOnce() {
  decodeItems_.clear();
  for (const std::unique_ptr<Sequence>& sequence : active_) {
    DecodeItem item;
    item.slot = sequence->slot;
    item.token = sequence->generated.back();
    item.sampler = &sequence->sampler;
    decodeItems_.push_back(item);
  }
  const int count = static_cast<int>(decodeItems_.size());
  try {
    backend_.decodeStep(decodeItems_.data(), count, tokensOut_.data());
  } catch (const std::exception& error) {
    std::vector<uint64_t> ids;
    for (const std::unique_ptr<Sequence>& sequence : active_) ids.push_back(sequence->request->id);
    logError("decode_failed", error.what(), ids);
    // The step is half done for the generators, so no request of this batch can continue reproducibly.
    std::vector<std::unique_ptr<Sequence>> victims;
    victims.swap(active_);
    counters_.activeBatch.store(0);
    failSequences(victims, makeError<InternalError>("internal error while serving the request"));
    return;
  }
  for (size_t i = 0; i < active_.size(); ++i) {
    active_[i]->generated.push_back(static_cast<uint16_t>(tokensOut_[i]));
  }
  counters_.decodeSteps.fetch_add(1);
  counters_.batchSlotsUsed.fetch_add(static_cast<uint64_t>(count));
  counters_.tokensGenerated.fetch_add(static_cast<uint64_t>(count));
}

void Server::retireFinished() {
  // tiny_server.cpp: std::stable_partition moves the finished sequences to the end of the batch.
  const auto firstFinished = std::stable_partition(
      active_.begin(), active_.end(), [](const std::unique_ptr<Sequence>& s) {
        return static_cast<int>(s->generated.size()) < s->request->limit;
      });
  if (firstFinished == active_.end()) return;
  finished_.clear();
  for (auto it = firstFinished; it != active_.end(); ++it) {
    freeSlots_.push_back((*it)->slot);
    finished_.push_back(std::move(*it));
  }
  active_.erase(firstFinished, active_.end());
  counters_.activeBatch.store(static_cast<int>(active_.size()));
  for (const std::unique_ptr<Sequence>& sequence : finished_) complete(*sequence);
  finished_.clear();
}

void Server::complete(Sequence& sequence) {
  Pending& request = *sequence.request;
  Completion completion;
  completion.id = request.id;
  completion.prompt = std::move(request.prompt);
  completion.tokens = std::move(sequence.generated);
  completion.promptTokens = static_cast<int>(request.promptTokens.size());
  completion.finish = request.clamped ? FinishReason::ContextLimit : FinishReason::MaxTokens;
  completion.submittedAt = request.submittedAt;
  completion.enqueuedAt = request.enqueuedAt;
  completion.admittedAt = sequence.admittedAt;
  completion.firstTokenAt = sequence.firstTokenAt;
  try {
    completion.text = tokenizer_.decode(completion.tokens);
  } catch (const std::exception& error) {
    logError("decode_text_failed", error.what(), {request.id});
    request.promise.set_exception(makeError<InternalError>("internal error while serving the request"));
    counters_.failed.fetch_add(1);
    return;
  }
  completion.finishedAt = Clock::now();
  // Counters first, then the promise: a client that sees its answer also sees it counted.
  latencies_.add(completion.totalMs());
  counters_.completed.fetch_add(1);
  request.promise.set_value(std::move(completion));
}

void Server::failSequences(std::vector<std::unique_ptr<Sequence>>& sequences, const std::exception_ptr& error) {
  for (std::unique_ptr<Sequence>& sequence : sequences) {
    freeSlots_.push_back(sequence->slot);
    counters_.failed.fetch_add(1);
    sequence->request->promise.set_exception(error);
  }
  sequences.clear();
}

void Server::failPending(std::vector<std::unique_ptr<Pending>>& pending, const std::exception_ptr& error) {
  counters_.queueDepth.fetch_sub(static_cast<int>(pending.size()));
  for (std::unique_ptr<Pending>& request : pending) {
    counters_.failed.fetch_add(1);
    request->promise.set_exception(error);
  }
  pending.clear();
}

void Server::releaseAll() {
  std::vector<std::unique_ptr<Sequence>> victims;
  victims.swap(active_);
  counters_.activeBatch.store(0);
  failSequences(victims, makeError<ServerStopped>("the server was shut down before the request finished"));
}

void Server::logError(const char* event, const std::string& detail, const std::vector<uint64_t>& requestIds) {
  std::string line = std::string("{\"level\":\"error\",\"event\":\"") + event + "\",\"requests\":[";
  for (size_t i = 0; i < requestIds.size(); ++i) {
    if (i > 0) line += ",";
    line += std::to_string(requestIds[i]);
  }
  line += "],\"detail\":\"" + jsonEscape(detail) + "\"}";
  try {
    config_.logSink(line);
  } catch (...) {
    // A sink that throws must not take the scheduler thread down with it (it would call std::terminate).
  }
}

}  // namespace tinyllm
