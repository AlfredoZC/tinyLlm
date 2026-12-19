"""Tables and timeline charts from the Nsight Systems captures in results/profiles/raw/ (see scripts/profile_gpu.sh).

  ~/venvs/tinyllm/bin/python scripts/profile_nsys_report.py

For every raw/<name>.nsys-rep:
  - `nsys stats` CSVs (NVTX ranges and CUDA runtime API summary): results/profiles/nsys_<name>_nvtx_sum.csv and _cuda_api_sum.csv
  - a row of results/profiles/nsys_summary.csv (NVTX ranges, kernel launches, copies, synchronisation on the CPU side)
  - a timeline chart results/profiles/timeline_<name>.png (NVTX ranges and CUDA runtime calls)
For every raw/torch_*.json (torch.profiler, CUPTI): a row of results/profiles/torch_gpu_summary.csv with the GPU time spent in
kernels and copies and the idle gaps, because Nsight Systems 2025.1 under WSL2 does not record GPU kernels (decisiones.md, L-entry
of the final measurement): the nsys captures only hold the NVTX ranges and the CUDA runtime API calls.
"""

import csv
import json
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "profiles" / "raw"
OUT = ROOT / "results" / "profiles"
NAMES = ["ours_b1", "ours_b16", "torch_eager_b1", "torch_eager_b16", "torch_compiled_b1", "torch_compiled_b16"]
LAUNCH = ("cudaLaunchKernel", "cuLaunchKernel", "cudaGraphLaunch", "cuGraphLaunch", "cudaLaunchKernelExC")


def union_ms(intervals):
    total = 0
    end = None
    start = None
    for s, e in sorted(intervals):
        if end is None or s > end:
            if end is not None:
                total += end - start
            start, end = s, e
        else:
            end = max(end, e)
    if end is not None:
        total += end - start
    return total


def nsys_stats(name):
    rep = RAW / f"{name}.nsys-rep"
    subprocess.run(["nsys", "stats", "--report", "nvtx_sum,cuda_api_sum", "--format", "csv", "--force-export=true",
                    "--force-overwrite=true", "--output", str(OUT / f"nsys_{name}"), str(rep)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def load_sqlite(name):
    db = sqlite3.connect(RAW / f"{name}.sqlite")
    db.text_factory = lambda raw: raw.decode("utf-8", "replace")
    strings = dict(db.execute("select id, value from StringIds"))
    ranges = []
    for start, end, text, text_id in db.execute("select start, end, text, textId from NVTX_EVENTS where end is not null"):
        label = text if text else strings.get(text_id, "?")
        ranges.append((label.lstrip(":"), start, end))
    calls = []
    for start, end, name_id in db.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME"):
        calls.append((strings.get(name_id, "?").split("_v")[0], start, end))
    return ranges, calls


def summarize(name, ranges, calls):
    # the window runs from the first prefill to the last decode or sample: tokenizing and loading the model come before it
    engine = [r for r in ranges if r[0] in ("prefill", "decode", "sample")]
    t0 = min(s for _, s, _ in engine)
    t1 = max(e for _, _, e in engine)
    window = t1 - t0
    rows = []
    by_range = defaultdict(list)
    for label, s, e in ranges:
        by_range[label].append(e - s)
    inside = [c for c in calls if c[1] >= t0 and c[2] <= t1]
    launches = [c for c in inside if c[0].startswith(LAUNCH)]
    syncs = [c for c in inside if "Synchronize" in c[0] or c[0].startswith("cudaMemcpy")]
    memcpy = [c for c in inside if c[0].startswith("cudaMemcpy")]
    sync_only = [c for c in inside if "Synchronize" in c[0]]
    for label, durations in sorted(by_range.items()):
        total = sum(durations)
        rows.append([name, f"range:{label}", len(durations), f"{total / 1e6:.3f}", f"{total / len(durations) / 1e6:.4f}",
                     f"{100 * total / window:.1f}"])
    for label, group in (("cuda kernel launches (CPU side)", launches), ("cuda memcpy calls (CPU side)", memcpy),
                         ("cuda synchronize calls (CPU side)", sync_only)):
        total = union_ms([(s, e) for _, s, e in group])
        rows.append([name, label, len(group), f"{total / 1e6:.3f}", f"{total / max(len(group), 1) / 1e6:.4f}",
                     f"{100 * total / window:.1f}"])
    rows.append([name, "window (first prefill start to last decode/sample end)", 1, f"{window / 1e6:.3f}", f"{window / 1e6:.3f}", "100.0"])
    return rows, (t0, t1)


# Titles of the charts (the report is in Spanish) and the colours of the report palette (report/build.py).
TITLES = {"ours_b1": "nuestro motor (generate), 1 solicitud", "ours_b16": "nuestro servidor, 16 clientes",
          "torch_eager_b1": "PyTorch eager, lote 1", "torch_eager_b16": "PyTorch eager, lote 16",
          "torch_compiled_b1": "PyTorch compilado, lote 1", "torch_compiled_b16": "PyTorch compilado, lote 16"}


def timeline(name, ranges, calls, window):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    t0, t1 = window
    # zoom: two consecutive decode ranges near the middle of the capture
    decodes = sorted((s, e) for label, s, e in ranges if label == "decode")
    if len(decodes) >= 4:
        mid = len(decodes) // 2
        zoom = (decodes[mid][0], decodes[mid + 1][1])
    else:
        zoom = (t0, t1)
    view = (t0, t1)
    title_view = "captura entera"
    title_zoom = "detalle de dos pasos de decode"
    if t1 - t0 > 200e6:  # a long capture (the server): 100 ms in the middle keeps the chart readable
        mid_t = (t0 + t1) // 2
        view = (mid_t, mid_t + 100_000_000)
        title_view = "100 ms en el medio de la captura"
        zoom = (view[0], view[0] + 8_000_000)
        title_zoom = "detalle de los primeros 8 ms de esa vista"
    palette = {"tokenize": "#6a4ce2", "prefill": "#257de0", "decode": "#e0610e", "sample": "#00a07f"}
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 4.6))
    for ax, (a, b), title in ((axes[0], view, title_view), (axes[1], zoom, title_zoom)):
        for label, s, e in ranges:
            if e < a or s > b:
                continue
            ax.broken_barh([((max(s, a) - a) / 1e6, (min(e, b) - max(s, a)) / 1e6)], (3, 1),
                           facecolors=palette.get(label, "0.5"), edgecolors="none")
        for label, s, e in calls:
            if e < a or s > b:
                continue
            if label.startswith(LAUNCH):
                ax.broken_barh([((s - a) / 1e6, max((e - s) / 1e6, (b - a) / 1e6 / 800))], (2, 0.8), facecolors="black",
                               edgecolors="none")
            elif label.startswith("cudaMemcpy"):
                ax.broken_barh([((s - a) / 1e6, max((e - s) / 1e6, (b - a) / 1e6 / 800))], (1, 0.8), facecolors="#d9467f",
                               edgecolors="none")
            elif "Synchronize" in label:
                ax.broken_barh([((s - a) / 1e6, max((e - s) / 1e6, (b - a) / 1e6 / 800))], (0, 0.8), facecolors="0.55",
                               edgecolors="none")
        ax.set_yticks([3.5, 2.4, 1.4, 0.4])
        ax.set_yticklabels(["rangos NVTX", "lanzar kernels", "cudaMemcpy", "sincronizar"], fontsize=7)
        ax.set_xlim(0, (b - a) / 1e6)
        ax.set_ylim(0, 4.2)
        ax.set_xlabel("ms desde el comienzo de la vista (lado de la CPU)", fontsize=7)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ",")))
        ax.set_title(f"{TITLES.get(name, name)}: {title}", fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in palette.values()]
    axes[0].legend(handles, palette.keys(), fontsize=6.5, ncol=4, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                   frameon=False, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(OUT / f"timeline_{name}.png", dpi=150)
    plt.close(fig)


def torch_gpu(name):
    path = RAW / f"{name}.json"
    events = json.load(open(path, encoding="utf-8"))["traceEvents"]
    kernels = [(e["ts"], e["ts"] + e["dur"], e["name"]) for e in events if e.get("cat") == "kernel" and "dur" in e]
    copies = [(e["ts"], e["ts"] + e["dur"]) for e in events if e.get("cat") in ("gpu_memcpy", "gpu_memset") and "dur" in e]
    annotations = [(e["name"], e["ts"], e["ts"] + e["dur"]) for e in events
                   if e.get("cat") in ("user_annotation", "gpu_user_annotation") and e.get("name") in ("prefill", "decode", "sample")
                   and "dur" in e]
    cpu_ann = [a for a in annotations if True]
    if not kernels or not cpu_ann:
        return None
    t0 = min(s for _, s, _ in cpu_ann)
    t1 = max(e for _, _, e in cpu_ann)
    kernels = [k for k in kernels if k[0] >= t0 and k[1] <= t1 + 1000]
    window = t1 - t0
    busy_k = union_ms([(s, e) for s, e, _ in kernels])
    busy_all = union_ms([(s, e) for s, e, _ in kernels] + [c for c in copies if c[0] >= t0 and c[1] <= t1 + 1000])
    per_name = defaultdict(float)
    for s, e, n in kernels:
        per_name[n] += e - s
    top = sorted(per_name.items(), key=lambda kv: -kv[1])[:3]
    return [name, f"{window / 1e3:.3f}", len(kernels), f"{busy_k / 1e3:.3f}", f"{busy_all / 1e3:.3f}",
            f"{100 * busy_all / window:.1f}", f"{100 * (window - busy_all) / window:.1f}",
            "; ".join(f"{n[:60]} {d / 1e3:.2f} ms" for n, d in top)]


def main():
    summary = [["profile", "item", "count", "total_ms", "avg_ms", "pct_of_window"]]
    for name in NAMES:
        if not (RAW / f"{name}.nsys-rep").exists():
            print("missing", name)
            continue
        nsys_stats(name)
        ranges, calls = load_sqlite(name)
        rows, window = summarize(name, ranges, calls)
        summary += rows
        timeline(name, ranges, calls, window)
    with open(OUT / "nsys_summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(summary)
    torch_rows = [["profile", "window_ms", "gpu_kernels", "kernel_busy_ms", "kernel_plus_copy_busy_ms", "gpu_busy_pct",
                   "gpu_idle_pct", "top_kernels"]]
    for name in NAMES:
        if name.startswith("torch") and (RAW / f"{name}.json").exists():
            row = torch_gpu(name)
            if row:
                torch_rows.append(row)
    with open(OUT / "torch_gpu_summary.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(torch_rows)
    print("done")


if __name__ == "__main__":
    sys.exit(main())
