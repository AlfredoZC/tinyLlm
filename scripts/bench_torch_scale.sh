#!/usr/bin/env bash
# PyTorch on the five scaling models that scripts/bench_torch.sh does not cover (it measures S2 and S3 on
# scale_1024x12 only): scale_512x6, scale_512x12, scale_768x6, scale_768x12 and scale_1024x6, CUDA eager and
# torch.compile. These are the PyTorch columns of the scaling comparison of the report (decisiones.md D134, E64).
#
# Each model is measured in three processes, so that the batch-16 decode does not share the GPU memory with the
# compiled batch-1 case (P78):
#   - S2 batch 1, context 2048:   reference/s2_driver.py with S2_BATCH=1
#   - S2 batch 16, context 2048:  reference/s2_driver.py with S2_BATCH=16; if that process fails (out of GPU memory
#                                 in the prefill of 16 x 2047 tokens), reference/s2_fill_driver.py measures the same
#                                 decode step with the KV cache filled at random, and its rows say so in the case
#   - S3, prompts 32 to 2048:     reference/bench_torch.py --only S3
# The parts are joined into results/torch/scale_<cfg>_cuda.csv with the model name in front of every case
# ("scale_768x12: batch 1, context 2048"), the CSV format of bench_torch.py. Every number is the median of 10 runs
# after 3 warm-up runs. The logs pass through scripts/sanitize_paths.sh.
#
# Usage: scripts/bench_torch_scale.sh [python]   (default: ~/venvs/tinyllm/bin/python)
# Environment: TORCH_SCALE_MODELS (default "512x6 512x12 768x6 768x12 1024x6"), TORCH_SCALE_OUT_DIR (default results/torch).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin="${1:-${HOME}/venvs/tinyllm/bin/python}"
out_dir="${TORCH_SCALE_OUT_DIR:-results/torch}"
models="${TORCH_SCALE_MODELS:-512x6 512x12 768x6 768x12 1024x6}"
common=(--device cuda --runs 10 --warmup 3)

# torch.compile needs Python.h to build its Triton helpers (P4). If the system headers are missing (python3-dev not
# installed), use the ones scripts/fetch_python_headers.sh extracts, as scripts/bench_torch.sh does.
python_version="$("${python_bin}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
user_headers="${HOME}/pydev/root/usr/include"
if [[ ! -f "/usr/include/python${python_version}/Python.h" && -f "${user_headers}/python${python_version}/Python.h" ]]; then
  export CPATH="${user_headers}/python${python_version}:${user_headers}/x86_64-linux-gnu/python${python_version}:${user_headers}${CPATH:+:${CPATH}}"
  echo "using Python headers from ${user_headers}"
fi

# The same allocator and compile settings as the session: expandable segments leave less memory fragmented, and a
# single compile worker kept torch.compile from exhausting the memory of the machine (P79).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_COMPILE_THREADS=1

for cfg in ${models}; do
  if ! [[ "${cfg}" =~ ^[0-9]+x[0-9]+$ ]]; then
    echo "error: TORCH_SCALE_MODELS takes names like 512x6, got '${cfg}'" >&2
    exit 2
  fi
  if [[ ! -s "export/scale_${cfg}/model.pt" ]]; then
    echo "error: export/scale_${cfg}/model.pt not found (run scripts/export_scaling.sh)" >&2
    exit 1
  fi
done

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

mkdir -p "${out_dir}"
parts_dir="$(mktemp -d)"
trap 'rm -rf "${parts_dir}"' EXIT

# Runs one part: $1 = log, $2 = CSV of the part, the rest = the command. Returns the command's exit code.
run_part() {
  local log="$1" csv="$2"
  shift 2
  wait_for_quiet_machine
  echo "== $(basename "${csv}" .csv): load before $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "${log}"
  local status codes
  set +e
  "$@" --csv "${csv}" 2>&1 | scripts/sanitize_paths.sh | tee -a "${log}"
  codes=("${PIPESTATUS[@]}")
  set -e
  # the exit code of the Python process, not of tee
  status="${codes[0]}"
  echo "== $(basename "${csv}" .csv): load after $(cut -d' ' -f1-3 /proc/loadavg), exit ${status}" | tee -a "${log}"
  return "${status}"
}

for cfg in ${models}; do
  model="export/scale_${cfg}/model.pt"
  log="${out_dir}/scale_${cfg}_cuda.log"
  : > "${log}"
  echo "== scale_${cfg}_cuda: S2 batch 1, S2 batch 16 and S3 in three processes" | tee -a "${log}"
  S2_BATCH=1 run_part "${log}" "${parts_dir}/${cfg}_s2b1.csv" \
    "${python_bin}" reference/s2_driver.py --scale "${model}" "${common[@]}"
  if ! S2_BATCH=16 run_part "${log}" "${parts_dir}/${cfg}_s2b16.csv" \
      "${python_bin}" reference/s2_driver.py --scale "${model}" "${common[@]}"; then
    echo "== the batch-16 case again, cache filled at random instead of the prefill (P78)" | tee -a "${log}"
    rm -f "${parts_dir}/${cfg}_s2b16.csv"
    S2_BATCH=16 run_part "${log}" "${parts_dir}/${cfg}_s2b16fill.csv" \
      "${python_bin}" reference/s2_fill_driver.py --scale "${model}" "${common[@]}"
  fi
  run_part "${log}" "${parts_dir}/${cfg}_s3.csv" \
    "${python_bin}" reference/bench_torch.py --scale "${model}" --only S3 "${common[@]}"

  # Join the parts in the order S2 batch 1, S2 batch 16, S3, with the model name in front of each case.
  "${python_bin}" - "scale_${cfg}" "${out_dir}/scale_${cfg}_cuda.csv" "${parts_dir}/${cfg}"_s2b1.csv \
      "${parts_dir}/${cfg}"_s2b16*.csv "${parts_dir}/${cfg}_s3.csv" <<'PY'
import csv, sys
name, out, parts = sys.argv[1], sys.argv[2], sys.argv[3:]
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scenario", "case", "mode", "median", "min", "max", "unit"])
    for part in parts:
        with open(part, newline="") as p:
            rows = list(csv.reader(p))[1:]
        for row in rows:
            row[1] = f"{name}: {row[1]}"
            w.writerow(row)
print(f"wrote {out}")
PY
done
echo "== done: ${out_dir}/scale_<cfg>_cuda.csv"
