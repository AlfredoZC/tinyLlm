"""Workload for Nsight Systems on the PyTorch side: the same loop as scenario S7 of bench_torch.py
(static batch, prefill, then decode steps with top-p sampling), with NVTX ranges named like the ones of
our engine (prefill, decode, sample), so the timelines of both sides can be compared.

  nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop \
       python profile_torch.py --model export/trained/model.pt --batch 16 --mode eager --output torch_eager_b16

The warm-up (and the compilation, in compiled mode) runs before cudaProfilerStart, so the profile shows
only the steady state. Only the ranges and kernels of one generation (prompt tokens, new tokens) are captured.
"""

import argparse
import contextlib

import torch

from bench_torch import load, sample_top_p


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="model.pt")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--prompt", type=int, default=64, help="prompt tokens")
    p.add_argument("--new", type=int, default=64, help="new tokens")
    p.add_argument("--mode", choices=["eager", "compiled"], default="eager")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--chrome-trace", help="also (instead of cudaProfilerStart) record one generation with torch.profiler "
                   "and write its Chrome trace here; Nsight Systems in WSL2 does not record GPU kernels, CUPTI through "
                   "torch.profiler does")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(0)
    model = load(args.model, "cuda")
    prompt_len = min(args.prompt, model.cfg.context - args.new)
    prompts = torch.randint(0, model.cfg.vocab_size, (args.batch, prompt_len), device="cuda")
    step = model.decode_step
    if args.mode == "compiled":
        import torch._dynamo as dynamo
        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 2 * args.new)
        step = torch.compile(model.decode_step, mode="reduce-overhead")
    nvtx = torch.cuda.nvtx

    @contextlib.contextmanager
    def rng(name):
        # NVTX range for nsys; with --chrome-trace the same name is also a record_function range of torch.profiler
        nvtx.range_push(name)
        try:
            if args.chrome_trace:
                with torch.profiler.record_function(name):
                    yield
            else:
                yield
        finally:
            nvtx.range_pop()

    def generate():
        cache = model.new_cache(args.batch, "cuda")
        with rng("prefill"):
            logits = model.prefill(prompts, cache)
        for _ in range(args.new):
            with rng("sample"):
                token = sample_top_p(logits[:, -1])
            with rng("decode"):
                logits = step(token, cache)
        torch.cuda.synchronize()

    with torch.no_grad():
        for _ in range(args.warmup):
            generate()
        if args.chrome_trace:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                generate()
            prof.export_chrome_trace(args.chrome_trace)
        else:
            torch.cuda.cudart().cudaProfilerStart()
            generate()
            torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
