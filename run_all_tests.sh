#!/usr/bin/env bash
# Configure, build and run every test.
#   ./run_all_tests.sh           CPU-only build in build/ (.cu files compiled as C++ via cuda_compat.h)
#   ./run_all_tests.sh --cuda    the CPU build, then a USE_CUDA=ON build in build-cuda/ (needs nvcc and a GPU)
# TINYLLM_REQUIRE_REFERENCES=1 makes a missing PyTorch export a failure instead of a skip.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

run_cuda=0
for argument in "$@"; do
  case "$argument" in
    --cuda) run_cuda=1 ;;
    *) echo "usage: $0 [--cuda]" >&2; exit 2 ;;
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

echo "All requested test runs passed."
