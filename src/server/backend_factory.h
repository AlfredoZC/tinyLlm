#pragma once

// Chooses the backend for `--device cpu|gpu`.
//
// "gpu" needs a build with -DUSE_CUDA=ON. Without it the GPU engine only exists as a thread emulation meant
// for the unit tests (thousands of times slower than the CPU engine), so the factory refuses it at run time
// with a clear error instead of serving through it.

#include <memory>
#include <string>

#include "model/weights.h"
#include "server/backend.h"
#include "server/cpu_backend.h"

namespace tinyllm {

enum class Device { Cpu, Gpu };

struct BackendOptions {
  Device device = Device::Cpu;
  int numSlots = 8;                // the largest batch
  int threads = 1;                 // CPU only
  CpuParallelism cpuParallelism = CpuParallelism::IntraOp;  // CPU only
};

// True when this binary can run the GPU backend (built with USE_CUDA).
bool gpuBackendAvailable();

// Throws std::runtime_error if the GPU is asked for and not available, std::invalid_argument for bad numbers.
std::unique_ptr<InferenceBackend> createBackend(const ModelWeights& weights, const BackendOptions& options);

// "cpu" or "gpu"; throws std::invalid_argument for anything else.
Device parseDevice(const std::string& text);

}  // namespace tinyllm
