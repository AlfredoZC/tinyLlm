#!/usr/bin/env bash
# Benchmarks of our own implementation on the CPU: the sequential version (label "cpu-seq") by default, or
# the multithreaded one ("cpu-mt-N") with --sweep. The counterpart of scripts/bench_torch.sh, with the same CSV
# columns (plus "threads") so the tables can be joined.
#
#   - tokenizer: BPE training for 256, 512 and 768 merges on the whole corpus (768 is S6) and encoding speed.
#   - sampling:  S5, top-p 0.9 over rows of 1024 logits, batch 1 and 64.
#   - engine on export/trained: prefill (time to first token), decode with and without KV cache, S1.
#   - engine on every export/scale_*: prefill and decode with cache (S3 and S2 on scale_1024x12); decode
#     WITHOUT cache only on scale_512x6 and scale_1024x12 at 32, 128 and 512 tokens, because every token
#     without a cache is a whole prefill.
#   - engine on the sliding-window exports scale_1024x12_w128 and _w512: prefill and decode.
#
# Number of runs. Every number is the median of 10 runs after 3 warm-up runs, except the slowest cases (one
# prefill of 2048 tokens on the largest model takes minutes). The script first measures every case ONCE
# (a probe, results in memory only) and plans the runs from it:
#   - if 10 runs + 3 warm-ups fit in the budget per case (BENCH_BUDGET_SECONDS, default 150 s), nothing changes;
#   - otherwise the case gets floor(budget / time) - 1 runs, never fewer than 3, and one warm-up.
# The number of runs behind every row is the last column ("runs") of the CSV. The expected total time is
# printed before the measurements start; --plan-only stops after printing it.
#
# Before each measurement the script waits until the 1-minute load average drops below 2.5 (a compilation or
# another benchmark running at the same time inflates CPU times). The load before and after each run is saved
# in the log, together with the machine description (environment.txt).
#
# Outputs: results/ours/cpu_seq/{environment.txt, <group>.csv, <group>.log, all.csv}; the logs pass through
# scripts/sanitize_paths.sh so they do not carry the paths of this machine.
#
# Thread sweep (CPU-mt, assignment 6.1: the best thread count AND the whole sweep):
#   scripts/bench_ours.sh --sweep
# repeats the groups tokenizer, engine_trained and engine_scale_1024x12 (the sampling and the other scaling
# models add nothing about thread scaling) with 1, 2, 4, 6, 8, 12 and 16 threads and writes
# results/ours/cpu_mt/threads_<N>/ and results/ours/cpu_mt/all.csv. 1 thread is the sequential code without a
# pool, measured again in the same session so that every point of the curve sees the same machine. 16 is the
# number of logical CPUs of the i7-13620H and must be in the sweep: with no free core, one hiccup of the system
# makes all the workers wait (decisiones.md, E2). BENCH_THREADS=N measures a single count.
#
# GPU parts (a build with -DUSE_CUDA=ON in build-bench-cuda, results in results/ours/<group>/; the commands and what each
# mode runs are described above run_gpu_modes below):
#   scripts/bench_ours.sh --gpu-engine | --gpu-sampling | --server | --gpu-tokenizer | --corpus-sweep | --gpu | --all   [--plan-only] [--smoke]
#
# Usage: scripts/bench_ours.sh [--plan-only] [--sweep] [--gpu-engine] [--gpu-sampling] [--server] [--gpu-tokenizer] [--corpus-sweep] [--gpu] [--all] [--smoke]
# Environment: BENCH_BUDGET_SECONDS (default 150), BENCH_OUT_DIR (default results/ours/cpu_seq), BENCH_ONLY (group filter),
#              BENCH_THREADS (CPU threads of the engine and the tokenizer groups, default 1),
#              BENCH_CUDA_BUILD_DIR (default build-bench-cuda), BENCH_GPU_OUT_ROOT (default results/ours),
#              BENCH_PRELIMINARY (GPU modes: 1 marks the rows as preliminary, default 0),
#              CORPUS_SWEEP_THREADS (CPU thread counts of --corpus-sweep, default "1 4 6").
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

plan_only=0
sweep=0
smoke=0
run_all=0
gpu_modes=()
add_gpu_mode() {
  local mode
  for mode in "$@"; do
    local present=0 existing
    for existing in "${gpu_modes[@]+"${gpu_modes[@]}"}"; do
      [[ "${existing}" == "${mode}" ]] && present=1
    done
    (( present )) || gpu_modes+=("${mode}")
  done
}
for argument in "$@"; do
  case "${argument}" in
    --plan-only) plan_only=1 ;;
    --sweep) sweep=1 ;;
    --smoke) smoke=1 ;;
    --all) run_all=1 ;;
    --gpu) add_gpu_mode gpu_engine gpu_sampling server gpu_tokenizer corpus_sweep ;;
    --gpu-engine) add_gpu_mode gpu_engine ;;
    --gpu-sampling) add_gpu_mode gpu_sampling ;;
    --server) add_gpu_mode server ;;
    --gpu-tokenizer) add_gpu_mode gpu_tokenizer ;;
    --corpus-sweep) add_gpu_mode corpus_sweep ;;
    *) echo "usage: $0 [--plan-only] [--sweep] [--gpu-engine] [--gpu-sampling] [--server] [--gpu-tokenizer] [--corpus-sweep] [--gpu] [--all] [--smoke]" >&2; exit 2 ;;
  esac
done
if (( smoke )) && (( ! run_all )) && (( ${#gpu_modes[@]} == 0 )); then
  echo "error: --smoke goes with a GPU mode (--gpu-engine, --gpu-sampling, --server, --gpu-tokenizer, --corpus-sweep or --gpu)" >&2
  exit 2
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

# ---- GPU modes (a build with -DUSE_CUDA=ON in build-bench-cuda) ----
# Each mode runs the benchmark programs of its part with --runs 10 --warmup 3 (the median of 10 runs or more, assignment
# 6.2) and writes one CSV and one log per group into results/ours/<directory>/ (BENCH_GPU_OUT_ROOT replaces
# results/ours). Groups are "name|program|arguments"; @DIR@ in the arguments is replaced by the output directory. Each group
# rewrites only its own CSV and log, and all.csv joins the CSVs of the mode's groups that are in the directory, so a run with
# BENCH_ONLY keeps the other groups in it. Left out of all.csv (not_joined below): kernels_cpu_mt (the CPU-mt side of the kernel
# crossover, read from its own file) and the latencies_* groups (their files have other columns). With --plan-only only the
# commands are printed.
#   --gpu-engine    results/ours/gpu_engine/     bench_gpu_engine: kernels, linear dispatch, prefill/decode/no-KV/batch/PCIe on the
#                                                trained model and on the six scaling models (512x6, 512x12, 768x6, 768x12, 1024x6,
#                                                1024x12), prefill/decode on the two window models of 1024x12
#   --gpu-sampling  results/ours/gpu_sampling/   bench_sampling --device gpu: top-p and greedy, naive and optimized, and the steps
#   --server        results/ours/server/         bench_server: concurrency, batching and the metrics counters, on the CPU and the GPU,
#                                                and the latency of every request (latencies_gpu.csv, latencies_cpu_mt.csv, written by
#                                                --latencies; the summary of those runs goes to latencies_*_summary.csv)
#   --gpu-tokenizer results/ours/gpu_tokenizer/  bench_tokenizer --device gpu, naive and optimized, and reference/bench_hf_tokenizer.py
#                                                (Hugging Face tokenizers; BENCH_PYTHON, default ~/venvs/tinyllm/bin/python)
#   --corpus-sweep  results/ours/gpu_tokenizer/corpus_sweep.{csv,log} and results/ours/cpu_mt/tokenizer_corpus_sweep.{csv,log}:
#                   bench_tokenizer (GPU naive and optimized, CPU with CORPUS_SWEEP_THREADS threads) and Hugging Face on prefixes of
#                   0.25, 0.5, 1 and 2 MiB of the corpus, each cut at the last line break before that size, and on the whole
#                   corpus (decisiones.md E65);
#                   the prefixes go to a temporary directory and are deleted at the end
#   --gpu           the five above
#   --all           cpu_seq (no option), the thread sweep (--sweep) and --gpu, one after another
#   --smoke         with a GPU mode: one run per case, tiny sizes, output in a temporary directory that is deleted:
#                   proves that every command starts and writes its CSV, and measures nothing.
# BENCH_PRELIMINARY=1 passes --preliminary 1 to the programs that have it (their scenario names then get a "prelim"
# mark); the default is the final measurement, which needs an idle machine: the script waits for the load average to
# drop, like the CPU groups.
gpu_groups_for() {
  # $1 = mode; prints the groups of that mode. Arguments are words on purpose (no quoting inside).
  local prelim="--preliminary ${BENCH_PRELIMINARY:-0}"
  case "$1" in
    gpu_engine)
      echo "kernels|bench_gpu_engine|--part kernels --cpu 1 ${prelim}"
      echo "kernels_cpu_mt|bench_gpu_engine|--part kernels --impl none --cpu 0 --cpu-mt 2,4,6,8,12,16 ${prelim}"
      echo "linear_dispatch|bench_gpu_engine|--part linear ${prelim}"
      echo "trained|bench_gpu_engine|--export export/trained --part prefill,decode,nokv,batch,pcie ${prelim}"
      local cfg
      for cfg in 512x6 512x12 768x6 768x12 1024x6 1024x12; do
        echo "scale_${cfg}|bench_gpu_engine|--export export/scale_${cfg} --part prefill,decode,nokv,batch,pcie --lengths 32,128,512,2048 ${prelim}"
      done
      # S2 of the scoreboard: 16 requests at context 2048 on the largest model (scripts/make_scoreboard.py reads this file)
      echo "s2_batch16_ctx2048|bench_gpu_engine|--export export/scale_1024x12 --part batch --batches 16 --batch-context 2048 ${prelim}"
      echo "window_w128|bench_gpu_engine|--export export/scale_1024x12_w128 --part prefill,decode --lengths 128,512,2048 ${prelim}"
      echo "window_w512|bench_gpu_engine|--export export/scale_1024x12_w512 --part prefill,decode --lengths 128,512,2048 ${prelim}"
      ;;
    gpu_sampling)
      echo "topp_naive|bench_sampling|--device gpu --impl naive --sampling topp --vocabs 256,1024,4096 --batches 1,4,16,64 --runs 30"
      echo "topp_optimized|bench_sampling|--device gpu --impl optimized --sampling topp --vocabs 256,1024,4096 --batches 1,4,16,64 --runs 30"
      echo "greedy_naive|bench_sampling|--device gpu --impl naive --sampling greedy --vocabs 256,1024,4096 --batches 1,4,16,64 --runs 30"
      echo "greedy_optimized|bench_sampling|--device gpu --impl optimized --sampling greedy --vocabs 256,1024,4096 --batches 1,4,16,64 --runs 30"
      echo "steps|bench_sampling|--device gpu --sampling steps --vocabs 256,1024,4096 --batches 1,64 --runs 30"
      ;;
    server)
      echo "metrics|bench_server|--only metrics ${prelim}"
      echo "concurrency_cpu|bench_server|--device cpu --only concurrency ${prelim}"
      echo "batching_cpu|bench_server|--device cpu --only batching ${prelim}"
      # CPU-mt with 8 threads, one request per thread (the "cpu-across-8" rows of the report)
      echo "concurrency_cpu_across8|bench_server|--device cpu --threads 8 --cpu-mode across --only concurrency ${prelim}"
      echo "batching_cpu_across8|bench_server|--device cpu --threads 8 --cpu-mode across --only batching ${prelim}"
      echo "concurrency_gpu|bench_server|--device gpu --only concurrency ${prelim}"
      echo "batching_gpu|bench_server|--device gpu --only batching ${prelim}"
      echo "latencies_gpu_summary|bench_server|--device gpu --only concurrency ${prelim} --latencies @DIR@/latencies_gpu.csv"
      echo "latencies_cpu_mt_summary|bench_server|--device cpu --threads 8 --cpu-mode across --only concurrency ${prelim} --latencies @DIR@/latencies_cpu_mt.csv"
      ;;
    gpu_tokenizer)
      echo "naive|bench_tokenizer|--device gpu --impl naive"
      echo "optimized|bench_tokenizer|--device gpu --impl optimized"
      # the Hugging Face library, for the comparison of the report (needs the venv: BENCH_PYTHON, default ~/venvs/tinyllm/bin/python)
      echo "hf_reference|python:reference/bench_hf_tokenizer.py|"
      ;;
  esac
}

# Arguments appended after a group's own (later options win) in --smoke mode: the smallest sizes that still start every part.
smoke_arguments() {
  # $1 = mode, $2 = group name
  case "$1" in
    gpu_engine) echo "--lengths 32 --batches 1,4 --batch-context 16 --ops layer_norm --preliminary 1" ;;
    gpu_sampling) echo "--vocabs 256 --batches 1,4" ;;
    server) echo "--tokens 4 --preliminary 1" ;;
    gpu_tokenizer)
      if [[ "$2" == "hf_reference" ]]; then echo "--corpus ${smoke_corpus} --skip-noregex"; else echo "--corpus ${smoke_corpus}"; fi ;;
  esac
}

# --corpus-sweep: the tokenizer on prefixes of the corpus, to find from which corpus size the GPU wins (decisiones.md E65).
# $1 = CUDA build dir, $2 = CPU build dir, $3 = output root, $4 = runs, $5 = warm-up runs.
run_corpus_sweep() {
  local cuda_build_dir="$1" cpu_build_dir="$2" out_root="$3" runs="$4" warmup="$5"
  local gpu_dir="${out_root}/gpu_tokenizer" cpu_dir="${out_root}/cpu_mt"
  local threads_list="${CORPUS_SWEEP_THREADS:-1 4 6}"
  # labels of the prefixes: a size in MiB, or "full" for the whole corpus
  local labels=(0.25MiB 0.5MiB 1MiB 2MiB full)
  (( smoke )) && labels=(0.02MiB)
  echo "==== corpus_sweep -> ${gpu_dir}/corpus_sweep.csv, ${cpu_dir}/tokenizer_corpus_sweep.csv"
  local prefix_dir
  prefix_dir="$(mktemp -d)"
  # the prefixes are copies of the corpus: removed also when a measurement fails and set -e ends the script
  corpus_sweep_tmp="${prefix_dir}"
  trap 'rm -rf "${corpus_sweep_tmp}"' EXIT
  # Each prefix is cut at the last line break before the size, the line break included, so no line is split.
  local label
  for label in "${labels[@]}"; do
    if [[ "${label}" == full ]]; then
      cp data/corpus.txt "${prefix_dir}/corpus_full.txt"
      continue
    fi
    awk -v mib="${label%MiB}" 'BEGIN { printf "%d\n", mib * 1048576 }' > "${prefix_dir}/bytes"
    head -c "$(cat "${prefix_dir}/bytes")" data/corpus.txt > "${prefix_dir}/cut.txt"
    local keep
    keep=$(wc -c < "${prefix_dir}/cut.txt")
    if [[ "$(tail -c 1 "${prefix_dir}/cut.txt" | od -An -c | tr -d ' ')" != '\n' ]]; then
      # drop the partial last line (tail -n 1 of a file that does not end in a line break is that partial line)
      keep=$(( keep - $(tail -n 1 "${prefix_dir}/cut.txt" | wc -c) ))
    fi
    head -c "${keep}" "${prefix_dir}/cut.txt" > "${prefix_dir}/corpus_${label}.txt"
  done
  rm -f "${prefix_dir}/cut.txt" "${prefix_dir}/bytes"
  # name|log/CSV prefix|command words (@CORPUS@ is the prefix file)
  local groups=() threads
  for label in "${labels[@]}"; do
    groups+=("gpu_naive_${label}|gpu|${cuda_build_dir}/bench_tokenizer --corpus @CORPUS@ --device gpu --impl naive")
    groups+=("gpu_optimized_${label}|gpu|${cuda_build_dir}/bench_tokenizer --corpus @CORPUS@ --device gpu --impl optimized")
    groups+=("hf_${label}|gpu|python:reference/bench_hf_tokenizer.py --corpus @CORPUS@ --skip-noregex")
    for threads in ${threads_list}; do
      groups+=("cpu_t${threads}_${label}|cpu|${cpu_build_dir}/bench_tokenizer --corpus @CORPUS@ --threads ${threads}")
    done
  done
  local entry name side group_side command_line log
  if (( plan_only )); then
    for entry in "${groups[@]}"; do
      IFS='|' read -r name side command_line <<< "${entry}"
      echo "== corpus_sweep/${name}: ${command_line} --runs ${runs} --warmup ${warmup}"
    done
    rm -rf "${prefix_dir}"
    trap - EXIT
    return
  fi
  mkdir -p "${gpu_dir}" "${cpu_dir}"
  local gpu_log="${gpu_dir}/corpus_sweep.log" cpu_log="${cpu_dir}/tokenizer_corpus_sweep.log"
  for log in "${gpu_log}" "${cpu_log}"; do
    {
      echo "corpus prefixes (cut at a line break; not in the repository):"
      for label in "${labels[@]}"; do
        echo "  corpus_${label}.txt $(wc -c < "${prefix_dir}/corpus_${label}.txt") bytes"
      done
    } > "${log}"
  done
  local parts_dir="${prefix_dir}/parts"
  mkdir -p "${parts_dir}"
  for entry in "${groups[@]}"; do
    IFS='|' read -r name side command_line <<< "${entry}"
    local corpus_file="${prefix_dir}/corpus_${name##*_}.txt"
    local log="${gpu_log}"
    [[ "${side}" == cpu ]] && log="${cpu_log}"
    local words
    read -r -a words <<< "${command_line//@CORPUS@/${corpus_file}}"
    if [[ "${words[0]}" == python:* ]]; then
      words=("${BENCH_PYTHON:-${HOME}/venvs/tinyllm/bin/python}" "${words[0]#python:}" "${words[@]:1}")
    fi
    (( smoke )) || wait_for_quiet_machine
    echo "== ${name}: load before $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "${log}"
    echo "== ${name}: ${command_line//@CORPUS@/<tmp>/corpus_${name##*_}.txt} --runs ${runs} --warmup ${warmup}" | tee -a "${log}"
    "${words[@]}" --runs "${runs}" --warmup "${warmup}" --csv "${parts_dir}/${name}.csv" 2>&1 \
        | scripts/sanitize_paths.sh | tee -a "${log}"
    echo "== ${name}: load after $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "${log}"
    if [[ ! -s "${parts_dir}/${name}.csv" ]]; then
      echo "error: corpus_sweep/${name} wrote no CSV" >&2
      exit 1
    fi
  done
  # One CSV per side, the header once, the groups in the order they ran.
  local out csv
  for side in gpu cpu; do
    out="${gpu_dir}/corpus_sweep.csv"
    [[ "${side}" == cpu ]] && out="${cpu_dir}/tokenizer_corpus_sweep.csv"
    : > "${out}"
    for entry in "${groups[@]}"; do
      IFS='|' read -r name group_side command_line <<< "${entry}"
      [[ "${group_side}" == "${side}" ]] || continue
      csv="${parts_dir}/${name}.csv"
      [[ -s "${out}" ]] || head -1 "${csv}" > "${out}"
      tail -n +2 "${csv}" >> "${out}"
    done
    echo "== done: ${out}"
  done
  rm -rf "${prefix_dir}"
  trap - EXIT
}

run_gpu_modes() {
  local cuda_build_dir="${BENCH_CUDA_BUILD_DIR:-build-bench-cuda}"
  local out_root="${BENCH_GPU_OUT_ROOT:-results/ours}"
  local max_runs_gpu=10 warmup_gpu=3 smoke_dir=""
  if (( smoke )); then
    max_runs_gpu=1
    warmup_gpu=0
    smoke_dir="$(mktemp -d)"
    out_root="${smoke_dir}"
    # a corpus of 20 KB: the whole one takes minutes per training run
    smoke_corpus="${smoke_dir}/corpus_small.txt"
    head -c 20000 data/corpus.txt > "${smoke_corpus}"
  fi
  for needed in data/corpus.txt data/tokenizer/merges.txt export/trained/weights.bin export/scale_512x6/weights.bin \
                export/scale_512x12/weights.bin export/scale_768x6/weights.bin export/scale_768x12/weights.bin \
                export/scale_1024x6/weights.bin export/scale_1024x12/weights.bin \
                export/scale_1024x12_w128/weights.bin export/scale_1024x12_w512/weights.bin data/val.bin; do
    if [[ ! -s "${needed}" ]]; then
      echo "error: ${needed} not found (run scripts/train_model.sh and scripts/export_scaling.sh)" >&2
      exit 1
    fi
  done
  if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
  fi
  if (( ! plan_only )); then
    echo "== building (Release, CUDA) in ${cuda_build_dir}"
    cmake -S . -B "${cuda_build_dir}" -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON > /dev/null
    cmake --build "${cuda_build_dir}" --target bench_gpu_engine bench_sampling bench_server bench_tokenizer -j 4 > /dev/null
  fi
  local cpu_build_dir="build-bench"
  local mode_name
  for mode_name in "${gpu_modes[@]}"; do
    if [[ "${mode_name}" == corpus_sweep ]] && (( ! plan_only )); then
      echo "== building (Release, CPU) in ${cpu_build_dir}"
      cmake -S . -B "${cpu_build_dir}" -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=OFF > /dev/null
      cmake --build "${cpu_build_dir}" --target bench_tokenizer -j 4 > /dev/null
    fi
  done
  local mode group name executable arguments directory
  for mode in "${gpu_modes[@]}"; do
    if [[ "${mode}" == corpus_sweep ]]; then
      run_corpus_sweep "${cuda_build_dir}" "${cpu_build_dir}" "${out_root}" "${max_runs_gpu}" "${warmup_gpu}"
      continue
    fi
    case "${mode}" in
      gpu_engine|gpu_sampling|gpu_tokenizer) directory="${out_root}/${mode}" ;;
      server) directory="${out_root}/server" ;;
    esac
    echo "==== ${mode} -> ${directory}"
    if (( ! plan_only )); then
      mkdir -p "${directory}"
      {
        echo "date: $(date -Iseconds)"
        echo "gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo unknown)"
        echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
        echo "os: $(uname -sr)"
        echo "nvcc: $(nvcc --version 2>/dev/null | tail -1 || echo unknown)"
        echo "build type: Release, USE_CUDA=ON"
        echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)$(git diff --quiet 2>/dev/null || echo ' (with uncommitted changes)')"
        echo "runs: ${max_runs_gpu} after ${warmup_gpu} warm-up (the server benchmark and the --runs of a group may differ: see the runs column)"
        echo "preliminary: ${BENCH_PRELIMINARY:-0}  smoke: ${smoke}"
      } > "${directory}/environment.txt"
    fi
    while IFS='|' read -r name executable arguments; do
      if [[ -n "${BENCH_ONLY:-}" && ! "${name}" =~ ${BENCH_ONLY} ]]; then
        continue
      fi
      arguments="${arguments//@DIR@/${directory}}"
      local extra=""
      (( smoke )) && extra="$(smoke_arguments "${mode}" "${name}")"
      # --runs / --warmup first: a group that sets its own --runs (the sampling ones) keeps it; smoke overrides everything.
      local run_options="--runs ${max_runs_gpu} --warmup ${warmup_gpu}"
      echo "== ${mode}/${name}: ${executable} ${run_options} ${arguments} ${extra}"
      if (( plan_only )); then
        continue
      fi
      (( smoke )) || wait_for_quiet_machine
      echo "== ${name}: load before $(cut -d' ' -f1-3 /proc/loadavg)" | tee "${directory}/${name}.log"
      local smoke_run_options=""
      (( smoke )) && smoke_run_options="--runs 1 --warmup 0"
      local command=("${cuda_build_dir}/${executable}")
      if [[ "${executable}" == python:* ]]; then
        command=("${BENCH_PYTHON:-${HOME}/venvs/tinyllm/bin/python}" "${executable#python:}")
      fi
      # shellcheck disable=SC2086  # the arguments are words on purpose
      "${command[@]}" ${run_options} ${arguments} ${extra} ${smoke_run_options} \
          --csv "${directory}/${name}.csv" 2>&1 | scripts/sanitize_paths.sh | tee -a "${directory}/${name}.log"
      echo "== ${name}: load after $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "${directory}/${name}.log"
      if [[ ! -s "${directory}/${name}.csv" ]]; then
        echo "error: ${executable} (${name}) wrote no CSV" >&2
        exit 1
      fi
    done < <(gpu_groups_for "${mode}")
    if (( ! plan_only )); then
      # One table per directory: the header once, then the rows of each group of this mode whose CSV is there, in the order
      # of the groups (written to a temporary file first, so an interrupted join never leaves a half all.csv).
      local csv not_joined='^(kernels_cpu_mt|latencies_.*)$' joined_tmp="${directory}/.all.csv.tmp"
      : > "${joined_tmp}"
      while IFS='|' read -r name executable arguments; do
        csv="${directory}/${name}.csv"
        [[ "${name}" =~ ${not_joined} || ! -s "${csv}" ]] && continue
        if [[ ! -s "${joined_tmp}" ]]; then
          head -1 "${csv}" > "${joined_tmp}"
        fi
        tail -n +2 "${csv}" >> "${joined_tmp}"
      done < <(gpu_groups_for "${mode}")
      mv "${joined_tmp}" "${directory}/all.csv"
      echo "== done: ${directory}/all.csv"
    fi
  done
  if [[ -n "${smoke_dir}" ]]; then
    rm -rf "${smoke_dir}"
  fi
}

if (( run_all )); then
  if (( smoke )); then
    echo "error: --smoke does not combine with --all" >&2
    exit 2
  fi
  plan_option=()
  (( plan_only )) && plan_option=(--plan-only)
  echo "==== all: cpu_seq"
  "$0" "${plan_option[@]+"${plan_option[@]}"}"
  echo "==== all: thread sweep"
  "$0" --sweep "${plan_option[@]+"${plan_option[@]}"}"
  echo "==== all: GPU"
  "$0" --gpu "${plan_option[@]+"${plan_option[@]}"}"
  exit 0
fi
if (( ${#gpu_modes[@]} > 0 )); then
  run_gpu_modes
  exit 0
fi

sweep_threads=(1 2 4 6 8 12 16)
sweep_dir="results/ours/cpu_mt"
if (( sweep )); then
  # One full run of this script per thread count (each with its own probe, plan and quiet-machine wait).
  plan_option=()
  if (( plan_only )); then
    plan_option=(--plan-only)
  fi
  mkdir -p "${sweep_dir}"
  for threads in "${sweep_threads[@]}"; do
    echo "==== sweep: ${threads} thread(s)"
    BENCH_THREADS="${threads}" BENCH_OUT_DIR="${sweep_dir}/threads_${threads}" \
      BENCH_ONLY="${BENCH_ONLY:-^(tokenizer|engine_trained|engine_scale_1024x12)\$}" \
      "$0" "${plan_option[@]}"
  done
  if (( ! plan_only )); then
    first=1
    for threads in "${sweep_threads[@]}"; do
      if (( first )); then
        head -1 "${sweep_dir}/threads_${threads}/all.csv" > "${sweep_dir}/all.csv"
        first=0
      fi
      tail -n +2 "${sweep_dir}/threads_${threads}/all.csv" >> "${sweep_dir}/all.csv"
    done
    echo "== sweep done: ${sweep_dir}/all.csv"
  fi
  exit 0
fi

budget_seconds="${BENCH_BUDGET_SECONDS:-150}"
max_runs=10
min_runs=3
warmup_runs=3
build_dir="build-bench"
threads="${BENCH_THREADS:-1}"
if ! [[ "${threads}" =~ ^[0-9]+$ ]] || (( threads < 1 || threads > 256 )); then
  echo "error: BENCH_THREADS must be between 1 and 256" >&2
  exit 2
fi
out_dir="${BENCH_OUT_DIR:-results/ours/cpu_seq}"

# CPU threads of a group: only the tokenizer and the engine have a multithreaded version.
threads_option() {
  case "$1" in
    bench_tokenizer|bench_engine) echo "--threads ${threads}" ;;
    *) echo "" ;;
  esac
}

# One line per group: name|executable|extra arguments. The name is also the name of its CSV and log.
groups=(
  "tokenizer|bench_tokenizer|"
  "sampling|bench_sampling|--runs 30"
  "engine_trained|bench_engine|--export export/trained --only prefill,decode,sampled,nokv"
  "engine_scale_512x6|bench_engine|--export export/scale_512x6 --only prefill,decode"
  "engine_scale_512x12|bench_engine|--export export/scale_512x12 --only prefill,decode"
  "engine_scale_768x6|bench_engine|--export export/scale_768x6 --only prefill,decode"
  "engine_scale_768x12|bench_engine|--export export/scale_768x12 --only prefill,decode"
  "engine_scale_1024x6|bench_engine|--export export/scale_1024x6 --only prefill,decode"
  "engine_scale_1024x12|bench_engine|--export export/scale_1024x12 --only prefill,decode,sampled"
  "engine_scale_1024x12_w128|bench_engine|--export export/scale_1024x12_w128 --only prefill,decode"
  "engine_scale_1024x12_w512|bench_engine|--export export/scale_1024x12_w512 --only prefill,decode"
  "nokv_scale_512x6|bench_engine|--export export/scale_512x6 --only nokv --lengths 32,128,512"
  "nokv_scale_1024x12|bench_engine|--export export/scale_1024x12 --only nokv --lengths 32,128,512"
)

# BENCH_ONLY="regex" keeps only the groups whose name matches (to try the script on a few groups).
if [[ -n "${BENCH_ONLY:-}" ]]; then
  selected=()
  for group in "${groups[@]}"; do
    if [[ "${group%%|*}" =~ ${BENCH_ONLY} ]]; then
      selected+=("${group}")
    fi
  done
  groups=("${selected[@]}")
fi

for needed in data/corpus.txt data/val.bin data/tokenizer/merges.txt export/trained/weights.bin export/scale_1024x12/weights.bin; do
  if [[ ! -s "${needed}" ]]; then
    echo "error: ${needed} not found (run scripts/train_model.sh and scripts/export_scaling.sh)" >&2
    exit 1
  fi
done

echo "== building (Release) in ${build_dir}"
cmake -S . -B "${build_dir}" -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=OFF > /dev/null
cmake --build "${build_dir}" --target bench_tokenizer bench_engine bench_sampling -j 4 > /dev/null

mkdir -p "${out_dir}"
plan_dir="$(mktemp -d)"
trap 'rm -rf "${plan_dir}"' EXIT

# Phase 1: one run of every case (probe), then the plan of runs per case.
echo "== phase 1: probe (one run per case) and plan, budget ${budget_seconds} s per case"
probe_total=0
measure_total=0
for group in "${groups[@]}"; do
  IFS='|' read -r name executable arguments <<< "${group}"
  # shellcheck disable=SC2086  # the arguments are words on purpose
  "${build_dir}/${executable}" ${arguments} $(threads_option "${executable}") --probe 1 > "${plan_dir}/${name}.out"
  grep '^PROBE ' "${plan_dir}/${name}.out" > "${plan_dir}/${name}.probe" || true
  awk -v budget="${budget_seconds}" -v max_runs="${max_runs}" -v min_runs="${min_runs}" -v warmup="${warmup_runs}" \
      -v group_name="${name}" -v plan_dir="${plan_dir}" '
    $1 == "PROBE" {
      seconds = $3 / 1000.0
      if (seconds * (max_runs + warmup) <= budget) {
        runs = max_runs; warm = warmup
      } else {
        runs = int(budget / seconds) - 1
        if (runs < min_runs) runs = min_runs
        if (runs > max_runs) runs = max_runs
        warm = 1
        overrides = overrides (overrides == "" ? "" : ",") $2 "=" runs
      }
      cost = seconds * (runs + warm)
      probe_sum += seconds
      cost_sum += cost
      printf "  %-28s %-14s probe %9.3f s -> %2d runs + %d warm-up = %8.1f s\n", group_name, $2, seconds, runs, warm, cost
    }
    END {
      print overrides > (plan_dir "/" group_name ".caseruns")
      print probe_sum + 0, cost_sum + 0 > (plan_dir "/" group_name ".totals")
    }' "${plan_dir}/${name}.probe"
  read -r group_probe group_measure < "${plan_dir}/${name}.totals"
  probe_total=$(awk -v a="${probe_total}" -v b="${group_probe}" 'BEGIN { print a + b }')
  measure_total=$(awk -v a="${measure_total}" -v b="${group_measure}" 'BEGIN { print a + b }')
done
awk -v probe="${probe_total}" -v measure="${measure_total}" 'BEGIN {
  printf "== expected: measurements %.0f s (%.1f min); probe phase already done; the cases wait for a quiet machine on top\n", measure, measure / 60
}'
if (( plan_only )); then
  exit 0
fi

# Phase 2: the measurements.
rm -f "${out_dir}"/*.csv "${out_dir}"/*.log
{
  echo "date: $(date -Iseconds)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
  echo "logical cpus: $(nproc)"
  echo "cpu threads of engine and tokenizer: ${threads} (1 = sequential code without a pool)"
  echo "os: $(uname -sr)"
  echo "compiler: $(c++ --version | head -1)"
  echo "build type: Release, flags: $(grep '^CMAKE_CXX_FLAGS_RELEASE:' "${build_dir}/CMakeCache.txt" | cut -d= -f2)"
  echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)$(git diff --quiet 2>/dev/null || echo ' (with uncommitted changes)')"
  echo "runs: ${max_runs} after ${warmup_runs} warm-up; slow cases reduced (see the runs column), budget ${budget_seconds} s per case"
} > "${out_dir}/environment.txt"
cat "${out_dir}/environment.txt"

echo "== phase 2: measurements"
for group in "${groups[@]}"; do
  IFS='|' read -r name executable arguments <<< "${group}"
  case_runs="$(cat "${plan_dir}/${name}.caseruns")"
  case_runs_option=()
  if [[ -n "${case_runs}" ]]; then
    case_runs_option=(--case-runs "${case_runs}")
  fi
  wait_for_quiet_machine
  echo "== ${name}: load before $(cut -d' ' -f1-3 /proc/loadavg)" | tee "${out_dir}/${name}.log"
  # shellcheck disable=SC2086
  "${build_dir}/${executable}" --runs "${max_runs}" --warmup "${warmup_runs}" ${arguments} $(threads_option "${executable}") "${case_runs_option[@]}" \
      --csv "${out_dir}/${name}.csv" 2>&1 | scripts/sanitize_paths.sh | tee -a "${out_dir}/${name}.log"
  echo "== ${name}: load after $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "${out_dir}/${name}.log"
done

# One table with every group: the header once, then the rows of each file.
first=1
for group in "${groups[@]}"; do
  name="${group%%|*}"
  if (( first )); then
    head -1 "${out_dir}/${name}.csv" > "${out_dir}/all.csv"
    first=0
  fi
  tail -n +2 "${out_dir}/${name}.csv" >> "${out_dir}/all.csv"
done
echo "== done: ${out_dir}/all.csv"
