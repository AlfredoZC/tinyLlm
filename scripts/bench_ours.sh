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
# Usage: scripts/bench_ours.sh [--plan-only] [--sweep]
# Environment: BENCH_BUDGET_SECONDS (default 150), BENCH_OUT_DIR (default results/ours/cpu_seq), BENCH_ONLY (group filter),
#              BENCH_THREADS (CPU threads of the engine and the tokenizer groups, default 1).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

plan_only=0
sweep=0
for argument in "$@"; do
  case "${argument}" in
    --plan-only) plan_only=1 ;;
    --sweep) sweep=1 ;;
    *) echo "usage: $0 [--plan-only] [--sweep]" >&2; exit 2 ;;
  esac
done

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
