"""Scenario S2 of bench_torch.py with the KV cache FILLED AT RANDOM instead of by a prefill, for ONE batch size, in its own
process.

  S2_BATCH=16 python reference/s2_fill_driver.py --scale export/scale_768x12/model.pt --device cuda --runs 10 --warmup 3 \
              --csv results/torch/part.csv

The step that is timed is the one of bench_torch.decode_scenario (model.decode_step plus sample_top_p, the cache position reset
before each run) with its timing code (bench_torch.median_ms and bench_torch.variants: eager and torch.compile reduce-overhead).
Only the setup changes: instead of a prefill of batch x (context - 1) tokens, the first context - 1 positions of K and V and the
convolution history are filled with normal random values. In the second measurement session (decisiones.md D134, E64) the
prefill of 16 x 2047 tokens did not fit in the GPU memory that the other Windows applications left free (P78), and the time of
one decode step does not depend on the values in the cache; P78 checks the method against the real prefill on two models
(eager within 7 %). The case is written as "batch 16, context 2048, cache filled at random" so that it is never mistaken for a
row of bench_torch.py (in the session the label and the model name in front of the case were added
when the parts were joined into results/torch/scale_<cfg>_cuda.csv; this copy writes the label itself). Batch size from the
environment variable S2_BATCH; every other argument is a bench_torch.py argument.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
import bench_torch as bt  # noqa: E402

args = bt.parse_args()
batch = int(os.environ["S2_BATCH"])
torch.manual_seed(0)
res = bt.Results()
print(f"device {args.device}, threads {torch.get_num_threads()}, torch {torch.__version__}, {torch.cuda.get_device_name()}; "
      f"S2 batch {batch} only (own process), cache filled with random values instead of a prefill")
with torch.no_grad():
    model = bt.load(args.scale, args.device)
    cfg = model.cfg
    context_len = cfg.context
    cache = model.new_cache(batch, args.device)
    for layer in range(cfg.n_layers):
        cache["k"][layer][:, :, : context_len - 1].normal_()
        cache["v"][layer][:, :, : context_len - 1].normal_()
        cache["conv"][layer].normal_()
    token = torch.zeros(batch, 1, dtype=torch.long, device=args.device)

    def reset():
        cache["pos"] = context_len - 1

    def step():
        logits = model.decode_step(token, cache)
        return bt.sample_top_p(logits[:, -1])

    for mode, fn in bt.variants(step, args):
        try:
            res.add("S2", f"batch {batch}, context {context_len}, cache filled at random", mode, bt.median_ms(fn, args, reset),
                    "ms/token")
        except Exception as e:
            print(f"  S2 {mode} failed: {e}")
    print(f"peak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
with open(args.csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scenario", "case", "mode", "median", "min", "max", "unit"])
    w.writerows(res.rows)
print(f"wrote {len(res.rows)} rows")
