#!/usr/bin/env bash
# Configure, build and run every test. Exits with a non-zero status if any step fails.
#
#   ./run_all_tests.sh              CPU-only build (build/): .cu files are compiled as C++ through cuda_compat.h and the
#                                   GPU tests run EMULATED with threads, in their reduced size (see below).
#   ./run_all_tests.sh --cuda       the CPU build, then a USE_CUDA=ON build (build-cuda/) with every test at full size
#                                   on the GPU (needs nvcc and a GPU).
#   ./run_all_tests.sh --tsan       the CPU build, then a ThreadSanitizer build (build-tsan/, ENABLE_TSAN=ON): the
#                                   multithreaded code (pools, the server, the metrics) must run without a data race.
#   ./run_all_tests.sh --sanitizer  the CPU build, then compute-sanitizer (memcheck, racecheck, initcheck, synccheck)
#                                   over the GPU tests of the USE_CUDA=ON build, in their reduced size.
#   (the options can be combined; TSan cannot be mixed with CUDA, so they are different builds)
#
# Sizes. The GPU tests are the same source on a real GPU and, without CUDA, plain C++ in which every kernel launch
# starts one OS thread per CUDA thread and every barrier spins: the emulation is correct but thousands of times slower
# than a GPU, so the default run uses TINYLLM_GPU_TEST_SMALL=1 (each test picks its reduced sizes; the sampling sweep
# falls back to a few rows, the GPU BPE test to a prefix of the corpus). --cuda runs the full sizes; --sanitizer runs
# the reduced ones, because compute-sanitizer slows a kernel down by 20 to 100 times.
#
# The emulated GPU tests (ctest label "gpu") run one at a time and after the others: each already uses every core, so
# running them together only makes the barriers spin against each other.
#
# Environment:
#   TINYLLM_BUILD_DIR       directory of the CPU build            (default build)
#   TINYLLM_CUDA_BUILD_DIR  directory of the CUDA build           (default build-cuda)
#   TINYLLM_TSAN_BUILD_DIR  directory of the ThreadSanitizer build (default build-tsan)
#   TINYLLM_REQUIRE_REFERENCES=1  a missing PyTorch export is a failure instead of a skip.
#   TINYLLM_TSAN_SKIP=regex leaves out of the --tsan run the test programs whose name matches. Default 'test_gpu_': the
#                           emulated kernels start thousands of threads that spin on barriers and take very long under
#                           ThreadSanitizer; they are checked by compute-sanitizer (--sanitizer) on the real GPU.
#                           test_server and test_server_gpu always run under TSan unless you set this variable.
#   TINYLLM_SANITIZER_TOOLS tools of --sanitizer (default "memcheck racecheck initcheck synccheck").
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

run_cuda=0
run_tsan=0
run_sanitizer=0
for argument in "$@"; do
  case "$argument" in
    --cuda) run_cuda=1 ;;
    --tsan) run_tsan=1 ;;
    --sanitizer) run_sanitizer=1 ;;
    *) echo "usage: $0 [--cuda] [--tsan] [--sanitizer]" >&2; exit 2 ;;
  esac
done

cpu_build_dir="${TINYLLM_BUILD_DIR:-build}"
cuda_build_dir="${TINYLLM_CUDA_BUILD_DIR:-build-cuda}"
tsan_build_dir="${TINYLLM_TSAN_BUILD_DIR:-build-tsan}"
jobs="$(nproc)"
failures=()
script_start=${SECONDS}

# Colab and WSL keep nvcc outside PATH by default.
use_cuda_path() {
  if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
  fi
}

# fail <message>: remember the failure and go on with the next stage.
fail() {
  echo "FAILED: $1" >&2
  failures+=("$1")
}

# configure_and_build <dir> <cmake options...>; returns non-zero (and records the failure) if it cannot build.
configure_and_build() {
  local build_dir="$1"
  shift
  echo "=== ${build_dir}: configure ($*) ==="
  if ! cmake -S . -B "${build_dir}" "$@"; then
    fail "${build_dir}: cmake configure"
    return 1
  fi
  echo "=== ${build_dir}: build ==="
  if ! cmake --build "${build_dir}" -j "${jobs}"; then
    fail "${build_dir}: build"
    return 1
  fi
}

# run_ctest <dir> <label for the log> <ctest arguments...>: runs ctest, prints the number of skipped tests.
run_ctest() {
  local build_dir="$1" what="$2"
  shift 2
  local ctest_log started status=0
  ctest_log="$(mktemp)"
  started=${SECONDS}
  ctest --test-dir "${build_dir}" --output-on-failure "$@" 2>&1 | tee "${ctest_log}" || status=$?
  # A skipped test is not a passed one: say how many there were (for example, the PyTorch comparison when export/ is
  # missing; TINYLLM_REQUIRE_REFERENCES=1 makes that a failure).
  local skipped
  skipped="$(grep -c '\*\*\*Skipped' "${ctest_log}" || true)"
  rm -f "${ctest_log}"
  echo "=== ${build_dir} ${what}: ${skipped} test(s) skipped, $((SECONDS - started)) s ==="
  if [[ "${status}" -ne 0 ]]; then
    fail "${build_dir} ${what}: ctest exited with ${status}"
  fi
}

# The reduced sizes of the GPU tests: TINYLLM_GPU_TEST_SMALL for the engine, ops and sampling tests, and the three
# variables of test_gpu_bpe (merges learned, bytes of the corpus prefix, whether the whole-corpus training runs). A value
# the caller already exported wins. Without CUDA test_gpu_bpe has these same defaults (12 merges, 1500 bytes); on a real
# GPU they would be 768 merges over the whole corpus, too slow under compute-sanitizer.
set_small_sizes() {
  export TINYLLM_GPU_TEST_SMALL=1
  export TINYLLM_BPE_MERGES="${TINYLLM_BPE_MERGES:-$1}"
  export TINYLLM_BPE_CORPUS_BYTES="${TINYLLM_BPE_CORPUS_BYTES:-$2}"
  export TINYLLM_BPE_FULL="${TINYLLM_BPE_FULL:-0}"
}
unset_small_sizes() {
  unset TINYLLM_GPU_TEST_SMALL TINYLLM_BPE_MERGES TINYLLM_BPE_CORPUS_BYTES TINYLLM_BPE_FULL
}

# test_stage <dir> <small: 1 or 0>: the CPU-side tests in parallel, then the GPU-labelled ones one by one.
test_stage() {
  local build_dir="$1" small="$2"
  echo "=== ${build_dir}: test ==="
  if [[ "${small}" -eq 1 ]]; then
    set_small_sizes 12 1500
  else
    unset_small_sizes
  fi
  run_ctest "${build_dir}" "tests without the GPU label" -LE gpu -j "${jobs}"
  run_ctest "${build_dir}" "GPU tests" -L gpu
  unset_small_sizes
}

# ---- 1. the CPU build ----
if configure_and_build "${cpu_build_dir}" -DUSE_CUDA=OFF; then
  test_stage "${cpu_build_dir}" 1
fi

# ---- 2. the CUDA build, full sizes ----
need_cuda_build=$((run_cuda || run_sanitizer))
cuda_built=0
if [[ "${need_cuda_build}" -eq 1 ]]; then
  use_cuda_path
  if configure_and_build "${cuda_build_dir}" -DUSE_CUDA=ON; then
    cuda_built=1
  fi
fi
if [[ "${run_cuda}" -eq 1 && "${cuda_built}" -eq 1 ]]; then
  test_stage "${cuda_build_dir}" 0
fi

# ---- 3. ThreadSanitizer ----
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
  if configure_and_build "${tsan_build_dir}" -DUSE_CUDA=OFF -DENABLE_TSAN=ON; then
    echo "=== ${tsan_build_dir}: test (each test binary under TSan, ASLR off when possible) ==="
    # Not through ctest -j: the tests that start many threads would slow each other down under TSan, and the
    # launcher has to wrap every binary. halt_on_error makes the first race fail the test with exit code 66.
    # Only the test_* programs run: the shell test of the apps needs the plain build.
    tsan_skip="${TINYLLM_TSAN_SKIP-test_gpu_}"
    set_small_sizes 12 1500
    tsan_run=0
    tsan_server_ran=0
    for test_binary in "${tsan_build_dir}"/test_*; do
      [[ -x "${test_binary}" && -f "${test_binary}" ]] || continue
      if [[ -n "${tsan_skip}" && "${test_binary}" =~ ${tsan_skip} ]]; then
        echo "--- ${test_binary}: skipped (TINYLLM_TSAN_SKIP)"
        continue
      fi
      echo "--- ${test_binary}"
      status=0
      TSAN_OPTIONS="halt_on_error=1 exitcode=66" "${launcher[@]}" "${test_binary}" || status=$?
      tsan_run=$((tsan_run + 1))
      [[ "$(basename "${test_binary}")" == "test_server" ]] && tsan_server_ran=1
      # 77 = skipped (test_cpu_engine without export/), like in ctest.
      if [[ "${status}" -ne 0 && "${status}" -ne 77 ]]; then
        fail "${test_binary} exited with ${status} under ThreadSanitizer"
      fi
    done
    unset_small_sizes
    if [[ "${tsan_server_ran}" -ne 1 ]]; then
      fail "test_server did not run under ThreadSanitizer (it is what the assignment asks TSan to check)"
    fi
    echo "=== ${tsan_build_dir}: ${tsan_run} test program(s) run under TSan ==="
  fi
fi

# ---- 4. compute-sanitizer on the GPU tests ----
if [[ "${run_sanitizer}" -eq 1 && "${cuda_built}" -eq 1 ]]; then
  if ! command -v compute-sanitizer >/dev/null 2>&1; then
    fail "compute-sanitizer is not installed (it comes with the CUDA toolkit)"
  else
    echo "=== ${cuda_build_dir}: compute-sanitizer on the GPU tests (reduced sizes) ==="
    set_small_sizes 24 3000
    sanitizer_runs=0
    for tool in ${TINYLLM_SANITIZER_TOOLS:-memcheck racecheck initcheck synccheck}; do
      for test_binary in "${cuda_build_dir}"/test_gpu_* "${cuda_build_dir}"/test_server_gpu "${cuda_build_dir}"/test_cuda_compat_smoke; do
        [[ -x "${test_binary}" && -f "${test_binary}" ]] || continue
        echo "--- compute-sanitizer --tool ${tool} ${test_binary}"
        started=${SECONDS}
        status=0
        # --error-exitcode makes any reported error fail the run; --leak-check full adds leaks to memcheck.
        extra=()
        [[ "${tool}" == "memcheck" ]] && extra=(--leak-check full)
        compute-sanitizer --tool "${tool}" "${extra[@]}" --error-exitcode 1 "${test_binary}" || status=$?
        sanitizer_runs=$((sanitizer_runs + 1))
        echo "--- $((SECONDS - started)) s"
        if [[ "${status}" -ne 0 ]]; then
          fail "compute-sanitizer ${tool}: ${test_binary} exited with ${status}"
        fi
      done
    done
    unset_small_sizes
    echo "=== compute-sanitizer: ${sanitizer_runs} run(s) ==="
  fi
fi

echo "=== total: $((SECONDS - script_start)) s ==="
if [[ "${#failures[@]}" -ne 0 ]]; then
  echo "${#failures[@]} step(s) failed:" >&2
  printf '  - %s\n' "${failures[@]}" >&2
  exit 1
fi
echo "All requested test runs passed."
