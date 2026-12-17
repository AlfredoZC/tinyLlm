#!/usr/bin/env bash
# Runs the apps with bad input and checks exit codes and messages (CTest test "apps_error_paths").
#   apps_error_paths.sh <path to generate> <path to train_tokenizer>
# Exit code 2 is a mistake in the command line (usage), 1 is a failure while running.
# Everything it needs is built here in a temporary directory: a model of zeros with the byte-level
# vocabulary (256 tokens, no merges), so the test does not depend on files outside the repository.
set -uo pipefail

generate="$1"
train_tokenizer="$2"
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

# weights.bin of a model of zeros: vocab 256, d_model 4, 1 layer, 1 head, context 4, conv width 1, no window.
vocab=256 d=4 layers=1 heads=1 context=4 conv=1 window=0
per_layer=$((2 * d + d * conv + d + 2 * d + 3 * d * d + 3 * d + d * d + d + 2 * d + 4 * d * d + 4 * d + 4 * d * d + d))
floats=$((vocab * d + context * d + layers * per_layer + 2 * d))
{
  printf 'TLLM'
  write_int32 1
  for number in ${vocab} ${d} ${layers} ${heads} ${context} ${conv} ${window}; do write_int32 "${number}"; done
  head -c $((floats * 4)) /dev/zero
} >"${work}/weights.bin"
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

if [[ "${failures}" -ne 0 ]]; then
  echo "${failures} check(s) failed"
  exit 1
fi
echo "all checks passed"
