#pragma once

// NVTX ranges for Nsight Systems (assignment section 6.6): the engine path is marked with ranges named
// "tokenize", "prefill", "decode" and "sample", so the timeline of `nsys profile` shows where each phase of a
// request starts and ends.
//
//   {
//     tinyllm::NvtxRange range(tinyllm::nvtx_range::DECODE);   // pushed here, popped at the end of the scope
//     ...
//   }
//
// NVTX3 is header only (the C API loads the profiler on its own at run time), so nothing is linked. Without CUDA,
// or when the toolkit has no NVTX3 headers, NvtxRange is an empty object and the calls compile away: the CPU
// build and the emulated tests behave exactly as before. The course has no equivalent (it never uses the
// profiling API), so this file is new.

#if defined(USE_CUDA) && defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define TINYLLM_HAS_NVTX 1
#endif
#endif

namespace tinyllm {

namespace nvtx_range {
constexpr const char* TOKENIZE = "tokenize";
constexpr const char* PREFILL = "prefill";
constexpr const char* DECODE = "decode";
constexpr const char* SAMPLE = "sample";
}  // namespace nvtx_range

class NvtxRange {
 public:
#ifdef TINYLLM_HAS_NVTX
  explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
  ~NvtxRange() { nvtxRangePop(); }
#else
  explicit NvtxRange(const char*) {}
#endif
  NvtxRange(const NvtxRange&) = delete;
  NvtxRange& operator=(const NvtxRange&) = delete;
};

}  // namespace tinyllm
