#!/usr/bin/env bash
# Train the starting model with the PyTorch reference code and export it for the C++ engine.
#
#   1. data/train.bin and data/val.bin must exist (build/train_tokenizer writes them).
#   2. reference/train.py trains the starting configuration (vocabulary 1024, d_model 256,
#      6 layers, 4 heads, context 256, conv width 4, no window) for 1500 steps of 32 x 256
#      tokens, in FP32. Outputs go to run_steps<steps>/: ckpt.pt, losses.csv (train and
#      validation loss per evaluation), config.json.
#
# Why 1500 steps and not the default 3000: the corpus encodes to 1.15 M training tokens, so
# 3000 steps go through it about 21 times and the model memorizes it (validation loss
# reaches its minimum near step 1000 and then climbs to 4.75). A sweep of 750, 1000, 1500,
# 2000 and 3000 steps ended at validation losses 3.82, 3.67, 3.65, 3.87 and 4.75; 1500 is
# the lowest (results/training/losses_steps*.csv).
#   3. reference/export.py writes export/trained/: weights.bin (read by the engine),
#      model.pt (same weights for PyTorch) and reference.json (prompts cut from val.bin,
#      their last-position logits and greedy tokens).
#
# FP32 training (no --amp) keeps one precision end to end; the model is small enough that
# mixed precision is not needed to train it in minutes.
#
# Usage: scripts/train_model.sh [steps] [python]
#        (defaults: 1500, ~/venvs/tinyllm/bin/python)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

steps="${1:-1500}"
python_bin="${2:-${HOME}/venvs/tinyllm/bin/python}"
run_dir="run_steps${steps}"

for token_file in data/train.bin data/val.bin; do
  if [[ ! -s "${token_file}" ]]; then
    echo "error: ${token_file} not found; run build/train_tokenizer first" >&2
    exit 1
  fi
done

if [[ -s "${run_dir}/ckpt.pt" ]]; then
  echo "${run_dir}/ckpt.pt already exists, skipping training (delete ${run_dir}/ to train again)"
else
  "${python_bin}" reference/train.py --data data --out "${run_dir}" --vocab-size 1024 --steps "${steps}"
fi

"${python_bin}" reference/export.py --ckpt "${run_dir}/ckpt.pt" --prompts data/val.bin --out export/trained
# The C++ tests read the references as plain text, so the engine needs no JSON parser.
"${python_bin}" scripts/reference_to_text.py export/trained
