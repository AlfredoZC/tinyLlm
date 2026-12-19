#!/usr/bin/env bash
# Export the scaling configurations with random weights, for performance measurements only.
#
# Speed does not depend on whether the weights are trained, so these models are never
# trained. Each one is written once and shared by the C++ engine (weights.bin) and PyTorch
# (model.pt), so both sides always run the same weights.
#
# Configurations: d_model 512, 768 and 1024 with 6 and 12 layers, context 2048, heads of
# size 64 (d_model / 64 heads), plus the largest model with sliding windows of 128 and 512.
# The largest one (d_model 1024, 12 layers) is the configuration of the PyTorch scenarios
# S2, S3 and S4.
#
# Reference prompts are cut from data/val.bin, so every model sees real token ids.
#
# Usage: scripts/export_scaling.sh [python]   (default: ~/venvs/tinyllm/bin/python)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin="${1:-${HOME}/venvs/tinyllm/bin/python}"
context=2048

export_random_model() {
  local d_model="$1" layers="$2" window="$3"
  local heads=$((d_model / 64))
  local name="scale_${d_model}x${layers}"
  if [[ "${window}" != "0" ]]; then
    name="${name}_w${window}"
  fi
  if [[ -s "export/${name}/reference.json" ]]; then
    echo "export/${name} already exists, skipping"
    return
  fi
  "${python_bin}" reference/export.py --random --d-model "${d_model}" --layers "${layers}" \
    --heads "${heads}" --context "${context}" --window "${window}" \
    --prompts data/val.bin --out "export/${name}"
  "${python_bin}" scripts/reference_to_text.py "export/${name}"
}

for d_model in 512 768 1024; do
  for layers in 6 12; do
    export_random_model "${d_model}" "${layers}" 0
  done
done
export_random_model 1024 12 128
export_random_model 1024 12 512
