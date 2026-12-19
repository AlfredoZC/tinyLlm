#!/usr/bin/env bash
# Collects the data of the report that does not come from results/: it builds the CPU engine in
# build-rep/ (Release, no CUDA), runs the comparison against PyTorch and generates text samples.
# Writes report/data/. Run from anywhere inside WSL:
#   bash report/collect.sh
# It only needs to run again when the engine or the trained model change; build.py reads its output.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build="${repo}/build-rep"
out="${repo}/report/data"
mkdir -p "${out}"
cd "${repo}"

cmake -S . -B "${build}" -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=OFF >/dev/null
cmake --build "${build}" -j 4 --target generate test_cpu_engine >/dev/null

# Error against PyTorch (D14): the test prints one table per exported model.
TINYLLM_REQUIRE_REFERENCES=1 "${build}/test_cpu_engine" >"${out}/cpu_engine_vs_pytorch.txt" 2>&1 || {
  echo "test_cpu_engine failed, see ${out}/cpu_engine_vs_pytorch.txt" >&2
  exit 1
}

# Text samples of the trained model with the C++ CPU engine. Each block records the exact command.
samples="${out}/samples.txt"
: >"${samples}"
run_sample() {
  local cmd=("${build}/generate" --weights export/trained/weights.bin --merges data/tokenizer/merges.txt "$@")
  {
    printf '$ ./build-rep/generate --weights export/trained/weights.bin --merges data/tokenizer/merges.txt'
    printf ' %q' "$@"
    printf '\n'
    "${cmd[@]}" 2>&1
    printf '\n'
  } >>"${samples}"
}
run_sample --prompt "En el principio" --tokens 60
run_sample --prompt "Y dijo Jehová" --tokens 60
run_sample --prompt "Bienaventurados los " --tokens 60
run_sample --prompt "Y dijo Jehová" --tokens 60 --temperature 0.8 --top-p 0.9 --seed 1
run_sample --prompt "Y dijo Jehová" --tokens 60 --temperature 1 --top-k 40 --seed 1
run_sample --prompt "En el principio" --tokens 60 --temperature 0.8 --top-k 40 --top-p 0.9 --seed 7

{
  echo "date: $(date -Iseconds)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
  echo "logical cpus: $(nproc)"
  echo "os: $(uname -sr)"
  echo "compiler: $(c++ --version | head -1)"
  echo "build: build-rep, Release, USE_CUDA=OFF"
  echo "loadavg at the end: $(cut -d' ' -f1-3 /proc/loadavg)"
} >"${out}/collect_environment.txt"

echo "wrote ${out}/cpu_engine_vs_pytorch.txt, ${out}/samples.txt, ${out}/collect_environment.txt"
