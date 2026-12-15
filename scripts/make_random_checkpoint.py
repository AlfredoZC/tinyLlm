"""Writes a checkpoint of a small model with random weights that are NOT tiny, for export.py --ckpt.

The weights of `export.py --random` are initialized with std 0.02 (as for training), which makes
every attention score almost 0: all the weights of the softmax are equal, so a wrong mask, a wrong
window or a wrong scale would hardly change the logits. Here the weights are larger, so the scores
are spread out, the softmax is peaked and a mistake in the attention shows up in the logits.

    python scripts/make_random_checkpoint.py --out export/ckpt_tiny.pt --d-model 64 --layers 2 \
        --heads 2 --context 64 --window 16 --seed 2

Run it with the PyTorch environment (it imports reference/model.py).
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference"))
from model import Config, TinyLLM  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--vocab-size", type=int, default=128)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--context", type=int, default=64)
    p.add_argument("--conv-width", type=int, default=4)
    p.add_argument("--window", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--std", type=float, default=0.3, help="std of the weight matrices")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    cfg = Config(args.vocab_size, args.d_model, args.layers, args.heads, args.context, args.conv_width, args.window)
    model = TinyLLM(cfg)
    with torch.no_grad():
        for name, tensor in model.named_parameters():
            if tensor.dim() == 2 and "conv" not in name:
                tensor.normal_(0.0, args.std)  # Linear and Embedding weights
            elif name.endswith("bias"):
                tensor.normal_(0.0, 0.1)
            elif "ln" in name:
                tensor.normal_(1.0, 0.2)  # LayerNorm gains
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"config": cfg.to_dict(), "model": model.state_dict()}, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
