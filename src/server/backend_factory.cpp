#include "server/backend_factory.h"

#include <stdexcept>

#include "server/gpu_backend.h"

namespace tinyllm {

bool gpuBackendAvailable() {
#ifdef USE_CUDA
  return true;
#else
  return false;
#endif
}

Device parseDevice(const std::string& text) {
  if (text == "cpu") return Device::Cpu;
  if (text == "gpu") return Device::Gpu;
  throw std::invalid_argument("the device must be 'cpu' or 'gpu', not '" + text + "'");
}

std::unique_ptr<InferenceBackend> createBackend(const ModelWeights& weights, const BackendOptions& options) {
  if (options.device == Device::Gpu) {
    if (!gpuBackendAvailable()) {
      throw std::runtime_error(
          "--device gpu needs a build with -DUSE_CUDA=ON; this binary only has the CPU backend");
    }
    return std::make_unique<GpuBackend>(weights, options.numSlots);
  }
  return std::make_unique<CpuBackend>(weights, options.numSlots, options.threads, options.cpuParallelism);
}

}  // namespace tinyllm
