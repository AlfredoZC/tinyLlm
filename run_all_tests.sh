#!/usr/bin/env bash
# Configure, build and run every test.
#   ./run_all_tests.sh           CPU-only build in build/ (.cu files compiled as C++ via cuda_compat.h)
#   ./run_all_tests.sh --cuda    the CPU build, then a USE_CUDA=ON build in build-cuda/ (needs nvcc and a GPU)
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
  ctest --test-dir "${build_dir}" --output-on-failure -j "${jobs}"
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
