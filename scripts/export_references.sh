#!/usr/bin/env bash
# Writes the small models the CPU engine tests compare against PyTorch (all in export/, not tracked):
#   tiny_full    export.py --random: d_model 64, 2 layers, 2 heads, context 64, no window, default init
#                (std 0.02: attention scores near 0, so this one mostly checks the plumbing)
#   tiny_peaky   same shape, weights with std 0.3 (scripts/make_random_checkpoint.py): spread-out
#                scores, so the softmax, the scale and the mask are really exercised
#   tiny_window  same as tiny_peaky with a sliding window of 16 tokens
#   tiny_odd     d_model 48, 3 layers, 3 heads (head_dim 16), context 40, conv width 3, window 5,
#                vocab 100, std 0.3: sizes that are not powers of two, to catch indexing mistakes
# Each directory gets weights.bin, model.pt, reference.json (from reference/export.py) and
# reference.txt (from scripts/reference_to_text.py, the file the C++ tests read).
#
# The trained model (export/trained, with its reference.txt) is written by scripts/train_model.sh.
#
# Usage: scripts/export_references.sh [python]   (default: ~/venvs/tinyllm/bin/python, which has torch)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python="${1:-$HOME/venvs/tinyllm/bin/python}"

# export.py imports model.py from its own folder, so it runs from reference/.
export_random() {
  local out="$1"
  shift
  (cd reference && "$python" export.py --random --out "../${out}" "$@")
  "$python" scripts/reference_to_text.py "${out}"
}

# make_random_checkpoint.py options (config, seed), then the export.py prompt lengths.
export_scaled() {
  local out="$1"
  local lengths="$2"
  shift 2
  "$python" scripts/make_random_checkpoint.py --out "${out}/ckpt.pt" "$@"
  (cd reference && "$python" export.py --ckpt "../${out}/ckpt.pt" --out "../${out}" --prompt-lengths "$lengths" --seed 7)
  "$python" scripts/reference_to_text.py "${out}"
}

export_random export/tiny_full --vocab-size 128 --d-model 64 --layers 2 --heads 2 --context 64 --window 0 \
  --seed 1 --prompt-lengths 1,2,8,33,max
export_scaled export/tiny_peaky 1,2,8,33,max --vocab-size 128 --d-model 64 --layers 2 --heads 2 --context 64 \
  --window 0 --seed 4
export_scaled export/tiny_window 1,8,16,17,40,max --vocab-size 128 --d-model 64 --layers 2 --heads 2 \
  --context 64 --window 16 --seed 5
export_scaled export/tiny_odd 1,2,5,6,20,max --vocab-size 100 --d-model 48 --layers 3 --heads 3 --context 40 \
  --conv-width 3 --window 5 --seed 6
