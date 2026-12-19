#!/usr/bin/env bash
# Profiles of the GPU engine and of the PyTorch reference (assignment 6.6): Nsight Systems with NVTX ranges, Nsight Compute
# with the roofline metrics, and the tables and charts made from them.
#
#   nsys   generate (1 request, trained model, prompt of 64 tokens, 64 new tokens, top-p) and server_demo with 16 clients
#          (ranges tokenize, prefill, decode, sample as far as each program opens them); profile_torch.py (the same loop
#          in PyTorch, eager and compiled, batch 1 and 16). Nsight Systems 2025.1 under WSL2 records the NVTX ranges and
#          the CUDA runtime API but NOT the GPU kernels, so the GPU side of PyTorch comes from torch.profiler (CUPTI) and
#          the GPU side of our engine from ncu (clock control none, so durations are the real ones).
#   ncu    generate --device gpu with a 542-token prompt on the 1024 x 12 model (one prefill and two decode steps), naive and
#          optimized, and the trained model with a 64-token prompt: time, DRAM bytes, FP32 FLOP, occupancy per kernel launch.
#   tables scripts/profile_summary.py (ncu_metrics.csv, roofline_ceilings.csv, roofline.png) and
#          scripts/profile_nsys_report.py (nsys_*.csv, timeline_*.png, torch_gpu_summary.csv).
#
# Raw files (.nsys-rep, .sqlite, ncu CSVs, torch traces) go to results/profiles/raw/, which is ignored by git.
# Run it with the machine idle; each capture waits for the 1-minute load average to drop below 1.2.
# Usage: scripts/profile_gpu.sh [python]   (default: ~/venvs/tinyllm/bin/python; builds are in build-bench-cuda)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH="/usr/local/cuda/bin:${PATH}"
python_bin="${1:-${HOME}/venvs/tinyllm/bin/python}"
raw="results/profiles/raw"
build="build-bench-cuda"
mkdir -p "${raw}"

# generate and server_demo in the Release CUDA build of the benchmarks (scripts/bench_ours.sh builds only the bench_* programs
# there, and a fresh Colab session has neither)
cmake -S . -B "${build}" -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON > /dev/null
cmake --build "${build}" --target generate server_demo -j 4 > /dev/null

# torch.compile needs Python.h (see scripts/bench_torch.sh)
python_version="$("${python_bin}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
user_headers="${HOME}/pydev/root/usr/include"
if [[ ! -f "/usr/include/python${python_version}/Python.h" && -f "${user_headers}/python${python_version}/Python.h" ]]; then
  export CPATH="${user_headers}/python${python_version}:${user_headers}/x86_64-linux-gnu/python${python_version}:${user_headers}${CPATH:+:${CPATH}}"
fi

wait_quiet() {
  while awk '{exit !($1 >= 1.2)}' /proc/loadavg; do sleep 5; done
  echo "load $(cut -d' ' -f1-3 /proc/loadavg), gpu $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)"
}

prompt_short="$(head -c 200 data/corpus.txt | tr '\n' ' ')"    # 64 tokens
prompt_long="$(head -c 1600 data/corpus.txt | tr '\n' ' ')"     # 542 tokens

echo "== nsys: our engine"
wait_quiet
nsys profile --trace=cuda,nvtx --force-overwrite true -o "${raw}/ours_b1" "${build}/generate" --device gpu \
  --prompt "${prompt_short}" --tokens 64 --temperature 0.8 --top-p 0.9 --seed 1 > "${raw}/ours_b1.out" 2>&1
wait_quiet
nsys profile --trace=cuda,nvtx --force-overwrite true -o "${raw}/ours_b16" "${build}/server_demo" --device gpu \
  --clients 16 --seconds 6 --tokens 64 --max-batch 16 > "${raw}/ours_b16.out" 2>&1

echo "== nsys and torch.profiler: PyTorch"
for mode in eager compiled; do
  for batch in 1 16; do
    wait_quiet
    nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true \
      -o "${raw}/torch_${mode}_b${batch}" "${python_bin}" reference/profile_torch.py --model export/trained/model.pt \
      --batch "${batch}" --mode "${mode}" > "${raw}/torch_${mode}_b${batch}.out" 2>&1
    wait_quiet
    "${python_bin}" reference/profile_torch.py --model export/trained/model.pt --batch "${batch}" --mode "${mode}" \
      --chrome-trace "${raw}/torch_${mode}_b${batch}.json" > "${raw}/torch_${mode}_b${batch}.trace.out" 2>&1
  done
done

echo "== ncu"
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,sm__sass_thread_inst_executed_op_ffma_pred_on.sum,sm__sass_thread_inst_executed_op_fadd_pred_on.sum,sm__sass_thread_inst_executed_op_fmul_pred_on.sum,sm__warps_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__cycles_elapsed.avg.per_second,launch__grid_size,launch__block_size,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem,launch__registers_per_thread
run_ncu() {  # name weights impl prompt tokens
  wait_quiet
  # ncu needs access to the GPU performance counters; where it is refused (a Colab session can refuse it) the capture is
  # dropped with a warning, the other profiles go on, and profile_summary.py leaves that configuration out (assignment 6.6:
  # then compute bandwidth and FLOP/s from the own counts and timings, and say so).
  if ! ncu --clock-control none --csv --page raw --metrics "${metrics}" --target-processes all "${build}/generate" \
      --weights "$2" --device gpu --impl "$3" --prompt "$4" --tokens "$5" > "${raw}/ncu_$1.csv" 2> "${raw}/ncu_$1.err"; then
    echo "warning: ncu failed for $1 (see ${raw}/ncu_$1.err); this configuration is left out of the ncu tables" >&2
    rm -f "${raw}/ncu_$1.csv"
  fi
}
run_ncu scale_opt export/scale_1024x12/weights.bin optimized "${prompt_long}" 3
run_ncu scale_naive export/scale_1024x12/weights.bin naive "${prompt_long}" 3
run_ncu trained_opt export/trained/weights.bin optimized "${prompt_short}" 3
run_ncu trained_naive export/trained/weights.bin naive "${prompt_short}" 3

echo "== tables"
"${python_bin}" scripts/profile_summary.py --dram-measured "${DRAM_MEASURED_GBS:-0}"
"${python_bin}" scripts/profile_nsys_report.py
