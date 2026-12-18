#!/usr/bin/env bash
# PyTorch baselines for the scoreboard (scenarios S1 to S7) on this machine.
#
#   - GPU: eager and torch.compile, trained model (S1, S5, S7), the largest scaling model
#     d_model 1024 x 12 layers (S2, S3, S4) and the tokenizer scenario (S6).
#   - CPU: the same scenarios with 1, 2, 4, 6, 8, 12 and 16 threads, so each CPU-mt measurement of
#     the C++ engine can be compared at the same thread count.
#
# Every number is the median of 10 runs after 3 warm-up runs (bench_torch.py defaults).
# Before each run the script waits until the 1-minute load average drops below 2.5, because
# a compilation or another benchmark running at the same time inflates CPU times. The load
# at the start and end of each run is saved with the results, together with the machine
# description (GPU, driver, CUDA, CPU), which every results table has to report.
#
# Outputs: results/torch/{environment.txt,cuda.csv,cpu_threads_<n>.csv,*.log}. The logs pass through
# scripts/sanitize_paths.sh, so warnings and tracebacks do not carry the paths of this machine.
#
# Usage: scripts/bench_torch.sh [python]   (default: ~/venvs/tinyllm/bin/python)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin="${1:-${HOME}/venvs/tinyllm/bin/python}"
out_dir="results/torch"
trained_model="export/trained/model.pt"
scale_model="export/scale_1024x12/model.pt"
corpus="data/corpus.txt"

for needed in "${trained_model}" "${scale_model}" "${corpus}"; do
  if [[ ! -s "${needed}" ]]; then
    echo "error: ${needed} not found (run scripts/train_model.sh and scripts/export_scaling.sh)" >&2
    exit 1
  fi
done

mkdir -p "${out_dir}"

# torch.compile needs Python.h to build its Triton helpers. If the system headers are missing
# (python3-dev not installed), use the ones scripts/fetch_python_headers.sh extracts.
python_version="$("${python_bin}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
user_headers="${HOME}/pydev/root/usr/include"
if [[ ! -f "/usr/include/python${python_version}/Python.h" && -f "${user_headers}/python${python_version}/Python.h" ]]; then
  export CPATH="${user_headers}/python${python_version}:${user_headers}/x86_64-linux-gnu/python${python_version}:${user_headers}${CPATH:+:${CPATH}}"
  echo "using Python headers from ${user_headers}"
fi

wait_for_quiet_machine() {
  local waited=0
  while awk '{exit !($1 >= 2.5)}' /proc/loadavg; do
    if (( waited >= 1800 )); then
      echo "warning: load still $(cut -d' ' -f1 /proc/loadavg) after 30 min, measuring anyway" >&2
      return
    fi
    sleep 10
    waited=$((waited + 10))
  done
}

{
  echo "date: $(date -Iseconds)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | sed 's/^/gpu: /'
  echo "cuda (driver max): $(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | cut -d' ' -f3)"
  "${python_bin}" -c "import torch; print('torch:', torch.__version__, '| cuda runtime:', torch.version.cuda)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
  echo "logical cpus: $(nproc)"
  echo "os: WSL2 $(uname -r)"
} > "${out_dir}/environment.txt"
cat "${out_dir}/environment.txt"

run_measurement() {
  local name="$1"
  shift
  wait_for_quiet_machine
  echo "== ${name}: load before $(cut -d' ' -f1-3 /proc/loadavg)" | tee "${out_dir}/${name}.log"
  "${python_bin}" reference/bench_torch.py "$@" --csv "${out_dir}/${name}.csv" 2>&1 \
    | scripts/sanitize_paths.sh | tee -a "${out_dir}/${name}.log"
  echo "== ${name}: load after $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "${out_dir}/${name}.log"
}

run_measurement cuda --trained "${trained_model}" --scale "${scale_model}" --corpus "${corpus}" --device cuda

for threads in 1 2 4 6 8 12 16; do
  run_measurement "cpu_threads_${threads}" --trained "${trained_model}" --scale "${scale_model}" \
    --device cpu --threads "${threads}" --only S1,S2,S3,S4,S5,S7
done
