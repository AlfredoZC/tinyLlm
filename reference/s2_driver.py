"""Scenario S2 of bench_torch.py (decode of a scaling model at its full context) for ONE batch size, in its own process.

  S2_BATCH=16 python reference/s2_driver.py --scale export/scale_512x6/model.pt --device cuda --runs 10 --warmup 3 \
              --csv results/torch/part.csv

It measures exactly what bench_torch.decode_scenario measures (the same functions and the same timing code: one decode step
of model.decode_step plus sample_top_p, the cache position reset before each run, eager and torch.compile reduce-overhead),
for the batch size given in the environment variable S2_BATCH; every other argument is a bench_torch.py argument. It writes
the rows in the CSV format of bench_torch.py. Used in the second measurement session (decisiones.md D134, E64, P78), when the
batch-16 case did not fit in the GPU memory together with the compiled batch-1 case of the same process. The model name in
front of each case ("scale_512x6: batch 16, context 2048") was added when the parts of a model were joined into
results/torch/scale_<cfg>_cuda.csv.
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
      f"S2 batch {batch} only (own process)")
with torch.no_grad():
    scale = bt.load(args.scale, args.device)
    bt.decode_scenario("S2", scale, batch, scale.cfg.context, args, res)
with open(args.csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scenario", "case", "mode", "median", "min", "max", "unit"])
    w.writerows(res.rows)
print(f"wrote {len(res.rows)} rows")
