#!/usr/bin/env bash
# Configure, build and run every test.
#   ./run_all_tests.sh           CPU-only build in build/ (.cu files compiled as C++ via cuda_compat.h)
#   ./run_all_tests.sh --cuda    the CPU build, then a USE_CUDA=ON build in build-cuda/ (needs nvcc and a GPU)
#   ./run_all_tests.sh --tsan    the CPU build, then a ThreadSanitizer build in build-tsan/ (ENABLE_TSAN=ON): the
#                                multithreaded code (the thread pool, CPU-mt) must run without a data race
# TINYLLM_REQUIRE_REFERENCES=1 makes a missing PyTorch export a failure instead of a skip.
# TINYLLM_TSAN_SKIP=regex leaves out of the --tsan run the test programs whose name matches (default: none).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

run_cuda=0
run_tsan=0
for argument in "$@"; do
  case "$argument" in
    --cuda) run_cuda=1 ;;
    --tsan) run_tsan=1 ;;
    *) echo "usage: $0 [--cuda] [--tsan]" >&2; exit 2 ;;
  esac
done

jobs="$(nproc)"

build_and_test() {
  local build_dir="$1"
  shift
  echo "=== ${build_dir}: configure ($*) ==="
  cmake -S . -B "${build_dir}" "$@"
  echo "=== ${build_dir}: build ==="
  cmake --build "${build_dir}" -j "${jobs}"
  echo "=== ${build_dir}: test ==="
  local ctest_log
  ctest_log="$(mktemp)"
  ctest --test-dir "${build_dir}" --output-on-failure -j "${jobs}" 2>&1 | tee "${ctest_log}"
  # A skipped test is not a passed one: say how many there were (for example, the PyTorch
  # comparison when export/ is missing; TINYLLM_REQUIRE_REFERENCES=1 makes that a failure).
  local skipped
  skipped="$(grep -c '\*\*\*Skipped' "${ctest_log}" || true)"
  rm -f "${ctest_log}"
  echo "=== ${build_dir}: ${skipped} test(s) skipped ==="
}

build_and_test build -DUSE_CUDA=OFF

if [[ "${run_cuda}" -eq 1 ]]; then
  # Colab and WSL keep nvcc outside PATH by default.
  if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
  fi
  build_and_test build-cuda -DUSE_CUDA=ON
fi

if [[ "${run_tsan}" -eq 1 ]]; then
  # ThreadSanitizer reserves fixed address ranges for its shadow memory. The WSL2 kernel randomizes the memory
  # layout (ASLR) in a way that sometimes overlaps them, and the test dies with "FATAL: ThreadSanitizer:
  # unexpected memory mapping". Running through `setarch -R` turns ASLR off for the process and fixes it.
  launcher=()
  if setarch "$(uname -m)" -R true >/dev/null 2>&1; then
    launcher=(setarch "$(uname -m)" -R)
  else
    echo "warning: setarch -R is not available; TSan may fail with 'unexpected memory mapping' if ASLR is on" >&2
  fi
  echo "=== build-tsan: configure (-DUSE_CUDA=OFF -DENABLE_TSAN=ON) ==="
  cmake -S . -B build-tsan -DUSE_CUDA=OFF -DENABLE_TSAN=ON
  echo "=== build-tsan: build ==="
  cmake --build build-tsan -j "${jobs}"
  echo "=== build-tsan: test (each test binary under TSan, ASLR off when possible) ==="
  # Not through ctest -j: the tests that start many threads would slow each other down under TSan, and the
  # launcher has to wrap every binary. halt_on_error makes the first race fail the test with exit code 66.
  # Only the test_* programs run: the shell test of the apps needs the plain build.
  tsan_skip="${TINYLLM_TSAN_SKIP-}"
  tsan_run=0
  for test_binary in build-tsan/test_*; do
    [[ -x "${test_binary}" && -f "${test_binary}" ]] || continue
    if [[ -n "${tsan_skip}" && "${test_binary}" =~ ${tsan_skip} ]]; then
      echo "--- ${test_binary}: skipped (TINYLLM_TSAN_SKIP)"
      continue
    fi
    echo "--- ${test_binary}"
    status=0
    TSAN_OPTIONS="halt_on_error=1 exitcode=66" "${launcher[@]}" "${test_binary}" || status=$?
    tsan_run=$((tsan_run + 1))
    # 77 = skipped (test_cpu_engine without export/), like in ctest.
    if [[ "${status}" -ne 0 && "${status}" -ne 77 ]]; then
      echo "FAILED: ${test_binary} exited with ${status} under ThreadSanitizer" >&2
      exit 1
    fi
  done
  echo "=== build-tsan: ${tsan_run} test program(s) run under TSan ==="
fi

echo "All requested test runs passed."
