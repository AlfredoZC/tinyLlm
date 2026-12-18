"""Builds the scoreboard S1 to S7 (assignment 6.3) from the CSVs of one measurement session.

  python scripts/make_scoreboard.py            # writes results/scoreboard.csv and prints it

One row per case. Our columns come from results/ours/*, the PyTorch ones from results/torch/*. "Our best" is the lowest time (or the
highest tokens/s) among our implementations measured for that row; the ratio is torch_gpu / ours for times and ours / torch_gpu
for tokens/s, so a value above 1 always means that our engine is faster. The units are those of the CSVs (milliseconds, tokens/s).

How each row is composed (the choices that are not a plain lookup):
  S1, S2 on the GPU: the engine decode step (scenario decode, gpu-opt or gpu-naive, end to end) plus the top-p kernel of the
        same batch (bench_sampling, vocab 1024, gpu-*-kernel), because PyTorch includes the sampling in every step and bench_gpu_engine
        times the decode step without it. The sampling reads the logits where the engine left them (decisiones.md D110).
  S2 batch 16: the extra run results/ours/gpu_engine/s2_batch16_ctx2048.csv (decode step of 16 requests at context 2048, ms per step)
        plus the top-p kernel for 16 rows; the CPU engine has no batched row, so the CPU columns are empty.
  S4: our fused attention kernel (gpu-*-kernel, 16 heads x 64, N queries and keys) against scaled_dot_product_attention on tensors that
        already sit in the GPU (PyTorch has no copy in this scenario, so the kernel time is the fair comparison).
  S5: our top-p kernel (gpu-*-kernel) against PyTorch's sampling function on logits already in the GPU; the end-to-end row of ours
        (with the copies of the logits to and from the host) is in the column ours_gpu_e2e.
  S6: BPE training of 768 merges on the whole corpus; the PyTorch side is the Hugging Face tokenizers library on the CPU
        (results/torch/cuda.csv, mode cpu), the same call that reference/bench_hf_tokenizer.py uses.
  S7: 16 clients of the server (results/ours/server) against the static batch of 16 of bench_torch.py. The workload differs in the
        short prompts of the server (5 to 9 tokens) and 32 new tokens per request, so the PyTorch row with prompt 8 and 32 new tokens
        is the matched one; the row with prompt 64 and 64 new tokens (the scoreboard of bench_torch.py) is also given.
"""

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def read(path):
    with open(RES / path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(line for line in f if not line.startswith("#"))]


def index(rows):
    table = {}
    for r in rows:
        table[(r["scenario"], r["case"], r["mode"])] = float(r["median"])
    return table


cpu_seq = index(read("ours/cpu_seq/all.csv"))
cpu_mt = read("ours/cpu_mt/all.csv")
gpu = index(read("ours/gpu_engine/all.csv"))
sampling = index(read("ours/gpu_sampling/topp_naive.csv") + read("ours/gpu_sampling/topp_optimized.csv"))
server = index(read("ours/server/all.csv"))
tokenizer_gpu = index(read("ours/gpu_tokenizer/all.csv"))
torch_gpu = index(read("torch/cuda.csv"))
torch_cpu = {}
for path in sorted((RES / "torch").glob("cpu_threads_*.csv")):
    if "rerun" in path.stem:
        continue
    threads = int(re.search(r"(\d+)$", path.stem).group(1))
    for key, value in index(read(f"torch/{path.name}")).items():
        torch_cpu[(threads,) + key] = value


def mt_best(scenario, case):
    """Lowest median over the cpu-mt-N rows: (value, threads)."""
    best = None
    for r in cpu_mt:
        if r["scenario"] == scenario and r["case"] == case and r["mode"].startswith("cpu-mt-"):
            v = float(r["median"])
            if best is None or v < best[0]:
                best = (v, int(r["threads"]))
    return best


def torch_cpu_at(threads, scenario, case, mode="eager"):
    return torch_cpu.get((threads, scenario, case, mode))


rows = []


def add(scenario, case, unit, higher_is_better, cands, torch_eager, torch_comp, torch_cpu_value=None, torch_cpu_threads=None,
        e2e=None, note=""):
    """cands: dict name -> value (None when not measured)."""
    cands = {k: v for k, v in cands.items() if v is not None}
    best_name = (max if higher_is_better else min)(cands, key=cands.get) if cands else ""
    best = cands.get(best_name)
    ratio = ""
    if best and torch_eager:
        ratio = f"{best / torch_eager:.3f}" if higher_is_better else f"{torch_eager / best:.3f}"

    def fmt(v, digits=4):
        return "" if v is None else f"{v:.{digits}f}"

    rows.append([scenario, case, unit, fmt(best), best_name, fmt(cands.get("cpu-seq")), fmt(cands.get("cpu-mt")),
                 fmt(cands.get("gpu-naive")), fmt(cands.get("gpu-opt")), fmt(e2e), fmt(torch_cpu_value),
                 "" if torch_cpu_threads is None else torch_cpu_threads, fmt(torch_eager), fmt(torch_comp), ratio, note])


def mt(scenario, case):
    r = mt_best(scenario, case)
    return r


# ---- S1: decode of the trained model, batch 1, sampling included ----
for ctx in (32, 256):
    case = f"batch 1, context {ctx}"
    d_opt = gpu[("decode", f"trained: {case}", "gpu-opt")]
    d_naive = gpu[("decode", f"trained: {case}", "gpu-naive")]
    s_opt = sampling[("S5", "top-p 0.9, vocab 1024, batch 1", "gpu-opt-kernel")]
    s_naive = sampling[("S5", "top-p 0.9, vocab 1024, batch 1", "gpu-naive-kernel")]
    best_mt = mt("S1", case)
    cand = {"cpu-seq": cpu_seq[("S1", case, "cpu-seq")], "cpu-mt": best_mt[0], "gpu-naive": d_naive + s_naive,
            "gpu-opt": d_opt + s_opt}
    tc = torch_cpu_at(best_mt[1], "S1", case)
    add("S1", case, "ms/token", False, cand, torch_gpu[("S1", case, "eager")], torch_gpu[("S1", case, "compiled")], tc, best_mt[1],
        note=f"cpu-mt = {best_mt[1]} threads; gpu = decode step + top-p kernel")

# ---- S2: decode of the 1024 x 12 model at context 2048 ----
case = "batch 1, context 2048"
d_opt = gpu[("decode", "scale_1024x12: batch 1, context 2048", "gpu-opt")]
d_naive = gpu[("decode", "scale_1024x12: batch 1, context 2048", "gpu-naive")]
best_mt = mt("S2", case)
tc = torch_cpu_at(best_mt[1], "S2", case)
add("S2", case, "ms/token", False,
    {"cpu-seq": cpu_seq[("S2", case, "cpu-seq")], "cpu-mt": best_mt[0],
     "gpu-naive": d_naive + sampling[("S5", "top-p 0.9, vocab 1024, batch 1", "gpu-naive-kernel")],
     "gpu-opt": d_opt + sampling[("S5", "top-p 0.9, vocab 1024, batch 1", "gpu-opt-kernel")]},
    torch_gpu[("S2", case, "eager")], torch_gpu[("S2", case, "compiled")], tc, best_mt[1],
    note=f"cpu-mt = {best_mt[1]} threads; gpu = decode step + top-p kernel")
case = "batch 16, context 2048"
step = "scale_1024x12: batch 16, context 2048"
tc16 = None
add("S2", case, "ms/step (16 tokens)", False,
    {"gpu-naive": gpu[("S2", step, "gpu-naive")] + sampling[("S5", "top-p 0.9, vocab 1024, batch 16", "gpu-naive-kernel")],
     "gpu-opt": gpu[("S2", step, "gpu-opt")] + sampling[("S5", "top-p 0.9, vocab 1024, batch 16", "gpu-opt-kernel")]},
    torch_gpu[("S2", case, "eager")], torch_gpu[("S2", case, "compiled")], None, None,
    note="CPU engine has no batched decode row; torch value is ms per step of 16 tokens; gpu = step + top-p kernel (16 rows)")

# ---- S3: prefill of the 1024 x 12 model ----
for n in (512, 2048):
    case = f"prompt {n}"
    best_mt = mt("S3", case)
    tc = torch_cpu_at(best_mt[1], "S3", case)
    add("S3", case, "ms to first token", False,
        {"cpu-seq": cpu_seq[("S3", case, "cpu-seq")], "cpu-mt": best_mt[0], "gpu-naive": gpu[("S3", case, "gpu-naive")],
         "gpu-opt": gpu[("S3", case, "gpu-opt")]},
        torch_gpu[("S3", case, "eager")], torch_gpu[("S3", case, "compiled")], tc, best_mt[1],
        note=f"cpu-mt = {best_mt[1]} threads")

# ---- S4: attention alone ----
for n in (512, 1024, 2048):
    for window in (0, 128):
        ours = f"attention_prefill queries {n}, heads 16x64, context {n}, window {window}"
        label = f"N {n}, " + ("full causal" if window == 0 else f"window {window}")
        cands = {"gpu-naive": gpu[("kernel", ours, "gpu-naive-kernel")], "gpu-opt": gpu[("kernel", ours, "gpu-opt-kernel")],
                 "cpu-seq": gpu[("kernel", ours, "cpu-seq")]}
        add("S4", label, "ms", False, cands, torch_gpu[("S4", label, "eager")], torch_gpu[("S4", label, "compiled")],
            e2e=gpu[("kernel", ours, "gpu-opt-e2e")],
            note="ours = fused attention kernel (events); e2e column = with host copies; torch = scaled_dot_product_attention")

# ---- S5: sampling ----
for batch in (1, 64):
    case = f"top-p 0.9, vocab 1024, batch {batch}"
    cands = {"cpu-seq": cpu_seq[("S5", case, "cpu-seq")], "gpu-naive": sampling[("S5", case, "gpu-naive-kernel")],
             "gpu-opt": sampling[("S5", case, "gpu-opt-kernel")]}
    tc = torch_cpu_at(1, "S5", case)
    add("S5", case, "ms", False, cands, torch_gpu[("S5", case, "eager")], torch_gpu[("S5", case, "compiled")], tc, 1,
        e2e=sampling[("S5", case, "gpu-opt-e2e")], note="gpu = kernel (events); e2e column = optimized with the logits copied from the host")

# ---- S6: BPE training of 768 merges ----
case = "BPE training, 768 merges (vocab 1024), 3.9 MB"
best_mt = mt("S6", case)
hf_case = "HF tokenizers BPE, vocab 1024, 3.8 MB"
add("S6", case, "ms", False,
    {"cpu-seq": cpu_seq[("S6", case, "cpu-seq")], "cpu-mt": best_mt[0], "gpu-naive": tokenizer_gpu[("S6", case, "gpu-naive")],
     "gpu-opt": tokenizer_gpu[("S6", case, "gpu-opt")]},
    torch_gpu[("S6", hf_case, "cpu")], None,
    note=f"cpu-mt = {best_mt[1]} threads; the PyTorch columns are Hugging Face tokenizers (CPU, 1 thread of the library's default pool)")

# ---- S7: serving with 16 clients ----
for torch_case, label in (("16 clients, prompt 8, 32 new tokens", "matched workload (prompt 8, 32 new tokens)"),
                          ("16 clients, prompt 64, 64 new tokens", "bench_torch.py workload (prompt 64, 64 new tokens)")):
    cands = {"cpu-seq": server[("srv-conc", "clients=16 throughput", "cpu-seq")],
             "cpu-mt": server[("srv-conc", "clients=16 throughput", "cpu-across-8")],
             "gpu-opt": server[("srv-conc", "clients=16 throughput", "gpu")]}
    tc = torch_cpu_at(8, "S7", "16 clients, prompt 64, 64 new tokens")
    add("S7", f"16 clients, {label}", "tokens/s", True, cands, torch_gpu[("S7", torch_case, "eager")],
        torch_gpu[("S7", torch_case, "compiled")], tc if "64 new" in torch_case else None, 8 if "64 new" in torch_case else None,
        note="ours = server (continuous batching, short prompts, 32 new tokens per request; cpu-mt = 8 threads across requests); "
             "torch = static batch of 16")

header = ["scenario", "case", "unit", "ours_best", "ours_best_impl", "ours_cpu_seq", "ours_cpu_mt_best", "ours_gpu_naive",
          "ours_gpu_opt", "ours_gpu_e2e", "torch_cpu", "torch_cpu_threads", "torch_gpu_eager", "torch_compiled",
          "ratio_ours_faster_if_gt_1", "note"]
with open(RES / "scoreboard.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(rows)
for r in rows:
    print(" | ".join(str(x) for x in r[:5] + r[10:15]))
