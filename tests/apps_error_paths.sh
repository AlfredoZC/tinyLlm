#!/usr/bin/env bash
# Runs the apps with bad input and checks exit codes and messages (CTest test "apps_error_paths").
#   apps_error_paths.sh <path to generate> <path to train_tokenizer> [<path to server_demo> [<path to bench_tokenizer>
#                       [<path to bench_server>]]]
# Exit code 2 is a mistake in the command line (usage), 1 is a failure while running.
# Everything it needs is built here in a temporary directory: a model of zeros with the byte-level
# vocabulary (256 tokens, no merges), so the test does not depend on files outside the repository.
set -uo pipefail

generate="$1"
train_tokenizer="$2"
server_demo="${3:-}"
bench_tokenizer="${4:-}"
bench_server="${5:-}"
work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT

failures=0

# expect <expected exit code> <text that stderr must contain> <command...>
expect() {
  local expected_code="$1" expected_text="$2"
  shift 2
  local actual_code=0
  "$@" >"${work}/stdout" 2>"${work}/stderr" || actual_code=$?
  if [[ "${actual_code}" -ne "${expected_code}" ]]; then
    echo "FAIL: $* -> exit ${actual_code}, expected ${expected_code}"
    sed 's/^/    stderr: /' "${work}/stderr"
    failures=$((failures + 1))
  elif [[ -n "${expected_text}" ]] && ! grep -q -- "${expected_text}" "${work}/stderr"; then
    echo "FAIL: $* -> stderr does not contain \"${expected_text}\""
    sed 's/^/    stderr: /' "${work}/stderr"
    failures=$((failures + 1))
  else
    echo "ok:   $* -> exit ${actual_code}"
  fi
}

# Little-endian 32-bit integer as bytes.
write_int32() {
  printf "$(printf '\\x%02x\\x%02x\\x%02x\\x%02x' $(($1 & 255)) $((($1 >> 8) & 255)) $((($1 >> 16) & 255)) $((($1 >> 24) & 255)))"
}

# make_weights <path> <context>: weights.bin of a model of zeros: vocab 256, d_model 4, 1 layer, 1 head, conv width 1, no window.
make_weights() {
  local vocab=256 d=4 layers=1 heads=1 context="$2" conv=1 window=0
  local per_layer=$((2 * d + d * conv + d + 2 * d + 3 * d * d + 3 * d + d * d + d + 2 * d + 4 * d * d + 4 * d + 4 * d * d + d))
  local floats=$((vocab * d + context * d + layers * per_layer + 2 * d))
  {
    printf 'TLLM'
    write_int32 1
    for number in ${vocab} ${d} ${layers} ${heads} ${context} ${conv} ${window}; do write_int32 "${number}"; done
    head -c $((floats * 4)) /dev/zero
  } >"$1"
}
make_weights "${work}/weights.bin" 4
# The server demo sends prompts of up to about 55 bytes (one token per byte with no merges): a context of 4 would reject
# every one of them and the run would end with exit 1, so its valid runs use this model, with room for the longest prompt.
make_weights "${work}/weights_long.bin" 128
: >"${work}/merges.txt"  # no merges: the vocabulary is the 256 bytes

echo "--- generate"
expect 1 "prompt is empty" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --prompt ""
expect 1 "cannot open" "${generate}" --weights "${work}/missing.bin" --merges "${work}/merges.txt"
expect 2 "--tokens" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --tokens abc
expect 2 "--tokens" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --tokens -3
expect 2 "--tokens" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --tokens 5x
expect 2 "--seed" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --seed -1
expect 2 "--temperature" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --temperature nan
expect 2 "--top-p" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --top-p x
expect 2 "--threads" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --threads 0
expect 2 "--threads" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --threads abc
expect 2 "--threads" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --threads 100000
expect 2 "usage" "${generate}" --unknown-option 1
expect 2 "usage" "${generate}" --tokens

# A valid run: the model of zeros always picks token 0, a 0 byte, which must reach stdout intact.
expect 0 "" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --prompt "a" --tokens 2
zero_bytes="$(tr -cd '\000' <"${work}/stdout" | wc -c)"
if [[ "${zero_bytes}" -ne 2 ]]; then
  echo "FAIL: generate wrote ${zero_bytes} zero bytes to stdout, expected 2 (the text is written with its size)"
  failures=$((failures + 1))
else
  echo "ok:   generate keeps the 0 bytes of the generated text"
fi

# The same run with a pool of 3 workers: it must work and print the number of threads.
expect 0 "" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --prompt "a" --tokens 2 --threads 3
if ! grep -q "threads:  *3" "${work}/stdout"; then
  echo "FAIL: generate --threads 3 did not report 3 threads"
  failures=$((failures + 1))
fi


# --device and --impl: bad values are a command-line mistake; the GPU engine exists only in a build with -DUSE_CUDA=ON.
expect 2 "--device" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --device tpu
expect 2 "--impl" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --device gpu --impl fast
expect 2 "--device gpu" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --impl naive
expect 2 "--device" "${generate}" --device
actual_code=0
"${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --prompt "a" --tokens 2 --device gpu \
  >"${work}/stdout" 2>"${work}/stderr" || actual_code=$?
has_cuda=1
if [[ "${actual_code}" -eq 2 ]] && grep -q "USE_CUDA" "${work}/stderr"; then
  has_cuda=0
  echo "ok:   generate --device gpu without CUDA -> exit 2 (needs -DUSE_CUDA=ON)"
else
  # a build with CUDA: both versions of the GPU engine run, give the same zero bytes as the CPU, and --threads is refused
  for impl in naive optimized; do
    expect 0 "" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --prompt "a" --tokens 2 --device gpu --impl "${impl}"
    zero_bytes="$(tr -cd '\000' <"${work}/stdout" | wc -c)"
    if [[ "${zero_bytes}" -ne 2 ]] || ! grep -q "device:  *gpu (${impl}" "${work}/stdout"; then
      echo "FAIL: generate --device gpu --impl ${impl} did not print 2 zero bytes and its device line"
      failures=$((failures + 1))
    fi
  done
  expect 2 "--threads" "${generate}" --weights "${work}/weights.bin" --merges "${work}/merges.txt" --device gpu --threads 2
fi

echo "--- train_tokenizer"
printf 'abababab abababab\n' >"${work}/corpus.txt"
: >"${work}/empty.txt"
printf 'a' >"${work}/one_byte.txt"
expect 1 "cannot open" "${train_tokenizer}" --corpus "${work}/missing.txt" --out-dir "${work}/out_missing"
expect 2 "--merges" "${train_tokenizer}" --corpus "${work}/corpus.txt" --merges abc --out-dir "${work}/out_abc"
expect 2 "--merges" "${train_tokenizer}" --corpus "${work}/corpus.txt" --merges -5 --out-dir "${work}/out_negative"
expect 2 "--merges" "${train_tokenizer}" --corpus "${work}/corpus.txt" --merges 99999 --out-dir "${work}/out_large"
expect 2 "--threads" "${train_tokenizer}" --corpus "${work}/corpus.txt" --threads 0 --out-dir "${work}/out_threads0"
expect 2 "--threads" "${train_tokenizer}" --corpus "${work}/corpus.txt" --threads x --out-dir "${work}/out_threadsx"
expect 1 "at least" "${train_tokenizer}" --corpus "${work}/empty.txt" --out-dir "${work}/out_empty"
expect 1 "at least" "${train_tokenizer}" --corpus "${work}/one_byte.txt" --out-dir "${work}/out_one"
if [[ -e "${work}/out_empty" || -e "${work}/out_one" || -e "${work}/out_abc" ]]; then
  echo "FAIL: a rejected run left output files behind"
  failures=$((failures + 1))
fi
expect 0 "" "${train_tokenizer}" --corpus "${work}/corpus.txt" --merges 4 --out-dir "${work}/out_ok"
for produced in tokenizer/merges.txt tokenizer/vocab.txt train.bin val.bin; do
  if [[ ! -e "${work}/out_ok/${produced}" ]]; then
    echo "FAIL: train_tokenizer did not write ${produced}"
    failures=$((failures + 1))
  fi
done
# The multithreaded run writes exactly the same files as the sequential one.
expect 0 "" "${train_tokenizer}" --corpus "${work}/corpus.txt" --merges 4 --threads 4 --out-dir "${work}/out_mt"
for produced in tokenizer/merges.txt tokenizer/vocab.txt train.bin val.bin; do
  if ! cmp -s "${work}/out_ok/${produced}" "${work}/out_mt/${produced}"; then
    echo "FAIL: train_tokenizer --threads 4 wrote a different ${produced}"
    failures=$((failures + 1))
  fi
done
# The corpus is tiny, so the validation split is empty and the app says so.
if ! grep -q "val.bin will be empty" "${work}/stderr"; then
  echo "FAIL: train_tokenizer did not warn about the empty val.bin"
  failures=$((failures + 1))
fi
if ! grep -q "round trip" "${work}/stdout"; then
  echo "FAIL: train_tokenizer did not report the decode(encode(corpus)) check"
  failures=$((failures + 1))
fi

# --device and --impl of train_tokenizer: bad values and combinations are command-line mistakes; the GPU needs -DUSE_CUDA=ON.
expect 2 "--device" "${train_tokenizer}" --corpus "${work}/corpus.txt" --device tpu --out-dir "${work}/out_device"
expect 2 "--impl" "${train_tokenizer}" --corpus "${work}/corpus.txt" --device gpu --impl fast --out-dir "${work}/out_impl"
expect 2 "--impl" "${train_tokenizer}" --corpus "${work}/corpus.txt" --impl naive --out-dir "${work}/out_impl_cpu"
expect 2 "--threads" "${train_tokenizer}" --corpus "${work}/corpus.txt" --device gpu --threads 2 --out-dir "${work}/out_gpu_threads"
if [[ "${has_cuda}" -eq 0 ]]; then
  expect 2 "USE_CUDA" "${train_tokenizer}" --corpus "${work}/corpus.txt" --device gpu --out-dir "${work}/out_gpu"
else
  # a build with CUDA: both versions of the kernels learn the same merges as the CPU
  for impl in naive optimized; do
    expect 0 "" "${train_tokenizer}" --corpus "${work}/corpus.txt" --merges 4 --device gpu --impl "${impl}" --out-dir "${work}/out_gpu_${impl}"
    if ! cmp -s "${work}/out_ok/tokenizer/merges.txt" "${work}/out_gpu_${impl}/tokenizer/merges.txt"; then
      echo "FAIL: train_tokenizer --device gpu --impl ${impl} learned different merges than the CPU"
      failures=$((failures + 1))
    fi
  done
fi

# ---- server_demo ----
if [[ -n "${server_demo}" ]]; then
  echo "--- server_demo"
  model=(--weights "${work}/weights.bin" --merges "${work}/merges.txt")  # context 4: for the rejected command lines
  long_model=(--weights "${work}/weights_long.bin" --merges "${work}/merges.txt")  # context 128: for the runs that must succeed
  expect 2 "--clients" "${server_demo}" "${model[@]}" --clients 0
  expect 2 "--clients" "${server_demo}" "${model[@]}" --clients abc
  expect 2 "--clients" "${server_demo}" "${model[@]}" --clients 99999
  expect 2 "--max-batch" "${server_demo}" "${model[@]}" --max-batch 0
  expect 2 "--max-batch" "${server_demo}" "${model[@]}" --max-batch -4
  expect 2 "--max-batch" "${server_demo}" "${model[@]}" --max-batch 1.5
  expect 2 "--max-batch" "${server_demo}" "${model[@]}" --max-batch 100000
  expect 2 "--seconds" "${server_demo}" "${model[@]}" --seconds 0
  expect 2 "--tokens" "${server_demo}" "${model[@]}" --tokens 0
  expect 2 "--threads" "${server_demo}" "${model[@]}" --threads 0
  expect 2 "--device" "${server_demo}" "${model[@]}" --device tpu
  expect 2 "--cpu-mode" "${server_demo}" "${model[@]}" --cpu-mode sideways
  expect 2 "--temperature" "${server_demo}" "${model[@]}" --temperature nan
  expect 2 "--seed" "${server_demo}" "${model[@]}" --seed -1
  expect 2 "usage" "${server_demo}" "${model[@]}" --unknown-option 1
  expect 2 "usage" "${server_demo}" "${model[@]}" --clients
  expect 1 "cannot open" "${server_demo}" --weights "${work}/missing.bin" --merges "${work}/merges.txt" --seconds 1
  expect 1 "cannot open" "${server_demo}" --weights "${work}/weights.bin" --merges "${work}/missing_merges.txt" --seconds 1
  # the tokenizer and the model must agree on the vocabulary: one merge makes 257 tokens against the model's 256
  printf '97 98\n' >"${work}/one_merge.txt"
  expect 1 "tokens but the model" "${server_demo}" --weights "${work}/weights.bin" --merges "${work}/one_merge.txt" --seconds 1
  if [[ "${has_cuda}" -eq 0 ]]; then
    # a runtime failure (the arguments are fine), not a usage error: exit 1 and the reason
    expect 1 "USE_CUDA" "${server_demo}" "${model[@]}" --device gpu --seconds 1
  else
    expect 0 "" "${server_demo}" "${long_model[@]}" --device gpu --clients 2 --max-batch 4 --tokens 2 --seconds 1 --metrics-ms 500
  fi
  # a valid run on the CPU, one second long
  expect 0 "" "${server_demo}" "${long_model[@]}" --clients 2 --max-batch 4 --tokens 2 --seconds 1 --metrics-ms 500
  if ! grep -q "backend" "${work}/stdout"; then
    echo "FAIL: server_demo did not print its backend line"
    failures=$((failures + 1))
  fi
fi

# ---- bench_tokenizer ----
if [[ -n "${bench_tokenizer}" ]]; then
  echo "--- bench_tokenizer"
  expect 2 "--device" "${bench_tokenizer}" --corpus "${work}/corpus.txt" --device tpu
  expect 2 "--impl" "${bench_tokenizer}" --corpus "${work}/corpus.txt" --device gpu --impl fast
  expect 2 "--impl" "${bench_tokenizer}" --corpus "${work}/corpus.txt" --impl naive
  expect 2 "--threads" "${bench_tokenizer}" --corpus "${work}/corpus.txt" --device gpu --threads 2
  expect 2 "--threads" "${bench_tokenizer}" --corpus "${work}/corpus.txt" --threads 0
  if [[ "${has_cuda}" -eq 0 ]]; then
    expect 2 "USE_CUDA" "${bench_tokenizer}" --corpus "${work}/corpus.txt" --device gpu
  fi
fi

# ---- bench_server ----
if [[ -n "${bench_server}" ]]; then
  echo "--- bench_server"
  server_model=(--weights "${work}/weights_long.bin" --merges "${work}/merges.txt")  # context 128: room for every prompt
  latencies="${work}/latencies.csv"
  # --latencies writes the requests of the concurrency part: with another part only, or with no file name, it is a usage error
  expect 2 "--latencies goes with" "${bench_server}" "${server_model[@]}" --only metrics --latencies "${latencies}"
  expect 2 "--latencies goes with" "${bench_server}" "${server_model[@]}" --only batching --latencies "${latencies}"
  expect 2 "--latencies needs a file" "${bench_server}" "${server_model[@]}" --only concurrency --latencies ""
  expect 2 "--latencies and --csv must be different" "${bench_server}" "${server_model[@]}" --only concurrency --latencies "${latencies}" --csv "${latencies}"
  expect 1 "cannot write" "${bench_server}" "${server_model[@]}" --only concurrency --latencies "${work}/no_such_dir/latencies.csv"
  # a valid run: one row per request of every timed run (8, 8 and 32 requests for 1, 4 and 16 clients; 2 runs; the warm-up left out)
  expect 0 "" "${bench_server}" "${server_model[@]}" --only concurrency --tokens 2 --runs 2 --warmup 1 --latencies "${latencies}"
  if [[ ! -f "${latencies}" ]] || [[ "$(head -1 "${latencies}")" != "mode,clients,run,request,total_ms,tokenize_ms,queue_ms,prefill_ms,decode_ms" ]] ||
     [[ "$(tail -n +2 "${latencies}" | wc -l)" -ne 96 ]]; then
    echo "FAIL: bench_server --latencies did not write the header and 96 request rows"
    failures=$((failures + 1))
  fi
fi

if [[ "${failures}" -ne 0 ]]; then
  echo "${failures} check(s) failed"
  exit 1
fi
echo "all checks passed"
