"""Turns the raw Nsight Compute CSVs (results/profiles/raw/ncu_<config>.csv) into the compact tables of the report.

  ~/venvs/tinyllm/bin/python scripts/profile_summary.py [--dram-measured GB/s]

Each raw CSV is the output of `generate --device gpu --tokens 3` under `ncu --csv --page raw` (see scripts/profile_gpu.sh),
so it holds the kernels of one prefill followed by two decode steps; the embedding kernel opens each of the three phases.
For every (config, phase, kernel, grid x block) the script writes:
  time, DRAM bytes, FLOP, arithmetic intensity (FLOP/byte), achieved GFLOP/s and GB/s, the percentage of both ceilings,
  achieved occupancy (sm__warps_active) and registers per thread.
FLOP = fadd + fmul + 2 * ffma (thread-level SASS instruction counts). DRAM bytes = dram__bytes_read + dram__bytes_write.
Ceilings (results/profiles/roofline_ceilings.csv): FP32 peak = SMs x 128 x 2 x clock; DRAM = memory clock x 2 x bus width / 8.
Outputs: results/profiles/ncu_metrics.csv, results/profiles/roofline_ceilings.csv, results/profiles/roofline.png.
"""

import argparse
import csv
import re
import statistics
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "profiles" / "raw"
OUT = ROOT / "results" / "profiles"
CONFIGS = [
    ("scale_opt", "scale_1024x12", "optimized"),
    ("scale_naive", "scale_1024x12", "naive"),
    ("trained_opt", "trained", "optimized"),
    ("trained_naive", "trained", "naive"),
]


def short_name(name):
    name = re.sub(r"\(.*$", "", name)
    name = name.replace("void ", "").replace("unnamed>::", "").replace("unnamed::", "")
    return name


def load(path):
    lines = [line for line in open(path, encoding="utf-8", errors="replace") if line.startswith('"')]
    rows = list(csv.reader(lines))
    header = rows[0]
    out = []
    for row in rows[2:]:  # row 1 holds the units
        out.append(dict(zip(header, row)))
    return out


def num(row, key):
    value = row.get(key, "")
    return float(value.replace(",", "")) if value not in ("", None) else 0.0


def phases(rows):
    """Splits the launches by embedding kernels: 0 = prefill, 1 and 2 = decode steps."""
    phase = -1
    for row in rows:
        if "embedding" in row["Kernel Name"]:
            phase += 1
        yield max(phase, 0), row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dram-measured", type=float, default=0.0, help="GB/s measured with a copy (0 = not measured)")
    args = ap.parse_args()

    all_rows = {}
    clocks = []
    sm_count = bus_width = mem_clock = clock_attr = None
    for config, _, _ in CONFIGS:
        path = RAW / f"ncu_{config}.csv"
        if not path.exists():
            continue
        all_rows[config] = load(path)
        first = all_rows[config][0]
        sm_count = int(num(first, "device__attribute_multiprocessor_count"))
        bus_width = int(num(first, "device__attribute_global_memory_bus_width"))
        mem_clock = num(first, "device__attribute_memory_clock_rate") * 1e3  # kHz -> Hz
        clock_attr = num(first, "device__attribute_clock_rate") * 1e3
        clocks += [num(r, "sm__cycles_elapsed.avg.per_second") for r in all_rows[config]]
    observed_clock = statistics.median(c for c in clocks if c > 0)

    peak_observed = sm_count * 128 * 2 * observed_clock
    peak_spec = sm_count * 128 * 2 * clock_attr
    dram_spec = mem_clock * 2 * bus_width / 8
    ceilings = [
        ["fp32_peak_flops", f"{peak_observed / 1e9:.1f}", "GFLOP/s",
         f"{sm_count} SM x 128 FP32 lanes x 2 FLOP x {observed_clock / 1e9:.3f} GHz (median SM clock seen by ncu, clock control none)"],
        ["fp32_peak_flops_spec_clock", f"{peak_spec / 1e9:.1f}", "GFLOP/s",
         f"{sm_count} SM x 128 x 2 x {clock_attr / 1e9:.3f} GHz (CUDA clockRate attribute of the device)"],
        ["dram_bandwidth_spec", f"{dram_spec / 1e9:.1f}", "GB/s",
         f"memory clock {mem_clock / 1e6:.0f} MHz x 2 (DDR) x {bus_width}-bit bus / 8 (device attributes reported by ncu)"],
    ]
    if args.dram_measured > 0:
        ceilings.append(["dram_bandwidth_measured", f"{args.dram_measured:.1f}", "GB/s",
                         "device-to-device copy of 512 MiB with PyTorch, bytes read + written over the median time"])
    dram_ceiling = (args.dram_measured * 1e9) if args.dram_measured > 0 else dram_spec
    with open(OUT / "roofline_ceilings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ceiling", "value", "unit", "source"])
        w.writerows(ceilings)

    header = ["config", "model", "impl", "phase", "kernel", "grid", "block", "launches", "time_us_total", "dram_bytes",
              "flop", "arith_intensity_flop_per_byte", "gflops", "gbytes_per_s", "pct_fp32_peak", "pct_dram_ceiling",
              "dram_throughput_pct_ncu", "occupancy_pct", "regs_per_thread"]
    table = []
    for config, model, impl in CONFIGS:
        if config not in all_rows:
            continue
        groups = OrderedDict()
        for phase, row in phases(all_rows[config]):
            name = "decode" if phase >= 1 else "prefill"
            if phase == 1:
                continue  # the first decode step carries first-use costs; the second one is the representative
            key = (name, short_name(row["Kernel Name"]), row["Grid Size"], row["Block Size"])
            g = groups.setdefault(key, dict(n=0, t=0.0, b=0.0, fl=0.0, occ=[], regs=0, dthr=[]))
            g["n"] += 1
            g["t"] += num(row, "gpu__time_duration.sum")  # ns
            g["b"] += num(row, "dram__bytes_read.sum") + num(row, "dram__bytes_write.sum")
            g["fl"] += (num(row, "sm__sass_thread_inst_executed_op_fadd_pred_on.sum")
                        + num(row, "sm__sass_thread_inst_executed_op_fmul_pred_on.sum")
                        + 2 * num(row, "sm__sass_thread_inst_executed_op_ffma_pred_on.sum"))
            g["occ"].append(num(row, "sm__warps_active.avg.pct_of_peak_sustained_active"))
            g["dthr"].append(num(row, "dram__throughput.avg.pct_of_peak_sustained_elapsed"))
            g["regs"] = int(num(row, "launch__registers_per_thread"))
        for (name, kernel, grid, block), g in groups.items():
            seconds = g["t"] * 1e-9
            gflops = g["fl"] / seconds / 1e9 if seconds else 0
            gbs = g["b"] / seconds / 1e9 if seconds else 0
            table.append([config, model, impl, name, kernel, grid, block, g["n"], f"{g['t'] / 1e3:.2f}", f"{g['b']:.0f}",
                          f"{g['fl']:.0f}", f"{g['fl'] / g['b']:.4f}" if g["b"] else "", f"{gflops:.2f}", f"{gbs:.2f}",
                          f"{100 * gflops * 1e9 / peak_observed:.2f}", f"{100 * gbs * 1e9 / dram_ceiling:.2f}",
                          f"{statistics.mean(g['dthr']):.2f}", f"{statistics.mean(g['occ']):.2f}", g["regs"]])
    with open(OUT / "ncu_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(table)
    print(f"{len(table)} rows -> {OUT / 'ncu_metrics.csv'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    xs = np.logspace(-2, 3, 200)
    ax.plot(xs, np.minimum(peak_observed / 1e9, xs * dram_ceiling / 1e9), color="black", lw=1.4)
    ax.text(0.012, 0.9 * 0.012 * dram_ceiling / 1e9 * 1.6, f"DRAM {dram_ceiling / 1e9:.0f} GB/s", fontsize=7, rotation=33)
    ax.text(40, peak_observed / 1e9 * 1.08, f"FP32 {peak_observed / 1e12:.1f} TFLOP/s", fontsize=7)
    styles = {("optimized", "prefill"): ("o", "#1f77b4"), ("optimized", "decode"): ("s", "#d62728"),
              ("naive", "prefill"): ("o", "#9ecae1"), ("naive", "decode"): ("s", "#fcae91")}
    seen = set()
    for r in table:
        if r[1] != "scale_1024x12":
            continue
        ai, gf = r[11], float(r[12])
        time_us = float(r[8])
        if not ai or gf <= 0 or time_us < 20:
            continue
        marker, color = styles[(r[2], r[3])]
        label = f"{r[2]} {r[3]}" if (r[2], r[3]) not in seen else None
        seen.add((r[2], r[3]))
        ax.scatter(float(ai), gf, marker=marker, color=color, s=14, label=label, edgecolors="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-2, 1e3)
    ax.set_ylim(1, 3e4)
    ax.set_xlabel("arithmetic intensity (FLOP / DRAM byte)")
    ax.set_ylabel("achieved GFLOP/s")
    ax.set_title("RTX 4050 Laptop roofline, kernels of the 1024 x 12 model (>= 20 us per phase)", fontsize=8)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(True, which="both", lw=0.3, color="0.85")
    fig.tight_layout()
    fig.savefig(OUT / "roofline.png", dpi=170)
    print(f"chart -> {OUT / 'roofline.png'}")


if __name__ == "__main__":
    main()
