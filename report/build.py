#!/usr/bin/env python3
"""Builds tinyLlm/report.pdf from report/chapters/*.md, the CSVs in results/ and report/data/.

Rebuild (WSL, from the repository root):

    ~/venvs/tinyllm/bin/python report/build.py

Steps: (1) every chart is drawn again from the CSVs into report/figures/ (SVG); (2) the chapters are
converted from Markdown and assembled into report/report.html with the print CSS of report/style.css;
(3) headless Chrome (or Edge) on Windows prints the HTML to report.pdf; (4) the page of every heading
is read back from the PDF and the HTML is printed a second time with those numbers in the table of
contents. report/collect.sh refreshes report/data/ (PyTorch comparison and text samples); it is a
separate step because it compiles the engine.

Custom tags inside the chapters (replaced before the Markdown conversion):
    {{fig NAME | caption}}     figure report/figures/NAME.svg (or NAME.png: the nsys timelines), numbered per chapter
    {{tab NAME | caption}}     caption of the table that follows, numbered per chapter
    {{ref NAME}}               "figura c.k" or "tabla c.k"
    {{gen NAME}}               an HTML block produced by a function of GENERATED below
Requirements: matplotlib, markdown and pypdf in the venv.
"""

import csv
import datetime as dt
import html
import json
import math
import re
import shutil
import subprocess
import sys

from collections import defaultdict
from pathlib import Path

import markdown
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from pypdf import PdfReader  # noqa: E402

REPORT = Path(__file__).resolve().parent
REPO = REPORT.parent
RESULTS = REPO / "results"
FIG = REPORT / "figures"
DATA = REPORT / "data"
CHAPTERS = REPORT / "chapters"
HTML_OUT = REPORT / "report.html"
PDF_OUT = REPO / "report.pdf"

BROWSERS = [
    "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
    "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
]

# ----------------------------------------------------------------------------------------------
# Chart style: one palette for the whole report. Colour encodes the implementation, and every
# series also has its own marker and line style so the charts read in black and white.
# Palette checked with the dataviz validator (adjacent pairs pass CVD and normal-vision checks);
# CPU-seq is black on purpose: it is the reference line of every comparison.
# ----------------------------------------------------------------------------------------------
PALETTE = ["#e0610e", "#00a07f", "#257de0", "#d9467f", "#6a4ce2", "#008a17"]
STYLE = {
    "cpu-seq": dict(color="#000000", marker="o", ls="-", label="CPU-seq"),
    "cpu-seq-nokv": dict(color="#000000", marker="o", ls="--", mfc="white", label="CPU-seq sin KV cache"),
    "cpu-mt": dict(color=PALETTE[0], marker="s", ls="--", label="CPU-mt"),
    "gpu-naive": dict(color=PALETTE[1], marker="^", ls=":", label="GPU-naive"),
    "gpu-opt": dict(color=PALETTE[2], marker="D", ls="-", label="GPU-opt"),
    "torch-gpu": dict(color=PALETTE[3], marker="v", ls="-.", label="Torch-GPU"),
    "torch-compiled": dict(color=PALETTE[4], marker="P", ls="--", label="Torch-compiled"),
    "torch-cpu": dict(color=PALETTE[5], marker="X", ls=":", label="Torch-CPU"),
}
SERIES = [
    dict(color="#000000", marker="o", ls="-"),
    dict(color=PALETTE[0], marker="s", ls="--"),
    dict(color=PALETTE[1], marker="^", ls=":"),
    dict(color=PALETTE[2], marker="D", ls="-"),
    dict(color=PALETTE[3], marker="v", ls="-."),
    dict(color=PALETTE[4], marker="P", ls="--"),
]

plt.rcParams.update({
    "svg.fonttype": "path",
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.6,
    "axes.labelcolor": "#111111",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.5,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 7.5,
    "lines.linewidth": 1.5,
    "lines.markersize": 5,
})


def new_axes(width=6.2, height=2.7):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_axisbelow(True)
    return fig, ax


def number_es(x, _pos=None):
    """Tick label in Spanish notation: decimal comma, no exponent (0,005; 20; 135000)."""
    if x == 0:
        return "0"
    text = np.format_float_positional(float(f"{x:.3g}"), trim="-")
    return text.replace(".", ",")


def spanish_ticks(ax):
    """Plain tick labels with a decimal comma on every axis whose labels were not set by hand; on a
    logarithmic axis the ticks are 1, 2 and 5 times each power of ten (no 10^k notation)."""
    for axis in (ax.xaxis, ax.yaxis):
        if isinstance(axis.get_major_formatter(), (mticker.FixedFormatter, mticker.FuncFormatter)):
            continue
        if axis.get_scale() == "log":
            if not isinstance(axis.get_major_locator(), mticker.FixedLocator):
                lo, hi = sorted(axis.get_view_interval())
                decades = math.log10(hi / lo) if lo > 0 else 9
                subs = (1.0, 2.0, 5.0) if decades <= 2.5 else (1.0,)
                axis.set_major_locator(mticker.LogLocator(base=10, subs=subs))
            axis.set_minor_formatter(mticker.NullFormatter())
        axis.set_major_formatter(mticker.FuncFormatter(number_es))


def save(fig, name, ticks=True):
    FIG.mkdir(parents=True, exist_ok=True)
    if ticks:
        for ax in fig.axes:
            if ax.axison:
                spanish_ticks(ax)
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def mark_preliminary(ax, text="datos preliminares"):
    ax.text(1.0, 1.02, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#555555")


def plot_series(ax, xs, ys, style, label=None, lo=None, hi=None):
    st = dict(style)
    lab = label if label is not None else st.pop("label", None)
    st.pop("label", None)
    ax.plot(xs, ys, label=lab, markeredgewidth=0.8, **st)
    if lo is not None and hi is not None:
        for x, a, b in zip(xs, lo, hi):
            ax.plot([x, x], [a, b], color=st["color"], lw=0.8, alpha=0.7)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


# ----------------------------------------------------------------------------------------------
# Results loader: every CSV under results/, normalised. Rows from preliminary runs keep a flag so a
# chart can say so; when the same (scenario, case, mode) exists final and preliminary, final wins.
# ----------------------------------------------------------------------------------------------
def classify_mode(mode, rel):
    """Returns (implementation, variant, threads) for a mode of our CSVs (D26, D29, D49, D58)."""
    if rel.parts[0] == "torch":
        if rel.name == "cuda.csv" or rel.name.endswith("_cuda.csv"):
            # S6 is Hugging Face tokenizers on the CPU, written into the same file with mode "cpu"; the scale_<cfg>_cuda.csv
            # files of the second session (D134) are PyTorch on the GPU too.
            impl = {"eager": "torch-gpu", "compiled": "torch-compiled"}.get(mode, "hf-cpu")
            return impl, "", 1
        m = re.match(r"cpu_threads_(\d+)", rel.stem)
        return "torch-cpu", "rerun" if "rerun" in rel.stem else "", int(m.group(1)) if m else 0
    if mode == "cpu-seq":
        return "cpu-seq", "", 1
    if mode == "cpu-seq-nokv":
        return "cpu-seq-nokv", "", 1
    m = re.match(r"cpu-mt-(\d+)(-nokv)?$", mode)
    if m:
        return ("cpu-mt-nokv" if m.group(2) else "cpu-mt"), "", int(m.group(1))
    m = re.match(r"gpu-(naive|opt)(?:-(.*))?$", mode)
    if m:
        return f"gpu-{m.group(1)}", m.group(2) or "", 1
    return mode, "", 1


def load_results():
    rows = []
    mt_all = RESULTS / "ours" / "cpu_mt" / "all.csv"
    for path in sorted(RESULTS.rglob("*.csv")):
        rel = path.relative_to(RESULTS)
        if rel.parts[0] in ("training", "profiles") or rel.name == "scoreboard.csv":
            continue  # other column layouts (profiles, scoreboard): not rows of (scenario, case, mode)
        if path.name != "all.csv" and (path.parent / "all.csv").exists():
            continue
        if any(p.startswith("threads_") for p in rel.parts) and mt_all.exists():
            continue
        for r in read_csv(path):
            scenario = r["scenario"]
            prelim = scenario.endswith("-prelim") or scenario.startswith("prelim-") or "prelim" in rel.parts[-2]
            scenario = re.sub(r"(-prelim$|^prelim-)", "", scenario)
            impl, variant, threads = classify_mode(r["mode"], rel)
            if r.get("threads"):
                try:
                    threads = int(r["threads"])
                except ValueError:
                    pass
            rows.append(dict(
                scenario=scenario, case=r["case"], mode=r["mode"], impl=impl, variant=variant,
                threads=threads, median=float(r["median"]), min=float(r["min"]), max=float(r["max"]),
                unit=r["unit"], runs=r.get("runs", ""), prelim=prelim, source=str(rel),
            ))
    return rows


def prefer_final(rows, key):
    """Keeps one row per key, a final row over a preliminary one, the lowest median among equals."""
    best = {}
    for r in rows:
        k = key(r)
        cur = best.get(k)
        if cur is None or (cur["prelim"] and not r["prelim"]) or (
                cur["prelim"] == r["prelim"] and r["median"] < cur["median"]):
            best[k] = r
    return best


RESULTS_ROWS = []

# ----------------------------------------------------------------------------------------------
# Diagrams of chapter 2 (black lines, white boxes).
# ----------------------------------------------------------------------------------------------


def box(ax, x, y, w, h, text, fs=7.5, bold=False, dashed=False, fill="white"):
    ax.add_patch(Rectangle((x, y), w, h, fill=True, facecolor=fill, edgecolor="black", lw=0.8,
                           ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, text=None, fs=6.8, dy=0.15, both=False, dashed=False):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="<|-|>" if both else "-|>",
                                 mutation_scale=7, lw=0.8, color="black", ls="--" if dashed else "-",
                                 shrinkA=0, shrinkB=0))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, text, ha="center", va="bottom", fontsize=fs)


def diagram_canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    ax.grid(False)
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def fig_diag_architecture():
    # Coordinates in inches (the figure is 6.6 x 3.7 in), so the text sizes can be checked against the boxes.
    fig, ax = diagram_canvas(6.6, 3.7, (0, 6.6), (0, 3.7))
    ax.text(0.65, 3.55, "Hilos cliente", ha="center", fontsize=7.5, fontweight="bold")
    ax.text(0.65, 3.40, "(tokenizan y validan)", ha="center", fontsize=6.2)
    for i, y in enumerate([2.80, 2.25, 1.70]):
        box(ax, 0.05, y, 1.2, 0.42, f"cliente {i + 1 if i < 2 else 'n'}\nsubmit(prompt)", fs=6.5)
    box(ax, 1.55, 2.15, 1.25, 0.80, "RequestQueue\nmutex + variable\nde condición\ncapacidad 1024", fs=6.5)
    for y in [3.01, 2.46, 1.91]:
        arrow(ax, 1.25, y, 1.55, 2.55)
    box(ax, 3.20, 2.15, 1.25, 0.80, "Hilo planificador\núnico dueño\ndel backend\nbatching continuo", fs=6.5)
    arrow(ax, 2.80, 2.55, 3.20, 2.55)
    ax.text(3.0, 2.60, "take()", ha="center", va="bottom", fontsize=6.2)
    ax.add_patch(Rectangle((4.75, 0.10), 1.80, 3.50, fill=False, edgecolor="black", lw=0.8, ls="--"))
    ax.text(5.65, 3.43, "InferenceBackend (D91)", ha="center", fontsize=7, fontweight="bold")
    box(ax, 4.85, 2.70, 1.60, 0.60, "prefill(lote)\nllena la KV cache y\nmuestrea el primer token", fs=6.2)
    box(ax, 4.85, 2.05, 1.60, 0.50, "decodeStep(lote)\nun token por petición", fs=6.2)
    box(ax, 4.85, 1.30, 1.60, 0.60, "Sampler por petición\ngreedy, temperatura,\ntop-k, top-p (D21, D40)", fs=6.2)
    box(ax, 4.85, 0.70, 0.77, 0.48, "CpuBackend\nCPU-seq\nCPU-mt", fs=5.9)
    box(ax, 5.68, 0.70, 0.77, 0.48, "GpuBackend\nGPU-naive\nGPU-opt", fs=5.9)
    box(ax, 4.85, 0.20, 1.60, 0.40, "pool de slots de KV\n(D55, D92)", fs=6.2)
    arrow(ax, 4.45, 2.55, 4.75, 2.55)
    ax.add_patch(FancyArrowPatch((3.82, 2.15), (1.25, 1.75), connectionstyle="arc3,rad=-0.25", arrowstyle="-|>",
                                 mutation_scale=7, lw=0.8, color="black", ls="--"))
    ax.text(2.55, 1.30, "promise.set_value(Completion);\nel cliente vuelve de future.get()", ha="center", fontsize=6.2)
    box(ax, 1.55, 0.20, 2.90, 0.55,
        "BpeTokenizer (parte A): 768 fusiones, ids uint16\nCPU-seq, CPU-mt y GPU (D9 a D11, D70)", fs=6.2)
    ax.add_patch(FancyArrowPatch((0.65, 1.70), (1.55, 0.47), connectionstyle="arc3,rad=0.25", arrowstyle="-|>",
                                 mutation_scale=7, lw=0.8, color="black"))
    ax.text(0.62, 0.85, "encode", fontsize=6.2)
    save(fig, "diag_architecture")


def fig_diag_kv_layout():
    fig, ax = diagram_canvas(6.6, 2.5, (0, 6.6), (0, 2.5))
    ax.text(0.05, 2.38, "K de una capa en el pool de la GPU (V es igual): [hueco][cabeza][posición][componente]",
            fontsize=7, fontweight="bold", va="top")
    slot_w, y0, h = 1.95, 1.45, 0.38
    for s, label in enumerate(["hueco 0", "hueco 1", "hueco S (del motor)"]):
        xs = 0.10 + s * (slot_w + 0.22)
        ax.text(xs + slot_w / 2, y0 + h + 0.06, label, ha="center", fontsize=6.5)
        for hd in range(4):
            hw = slot_w / 4
            ax.add_patch(Rectangle((xs + hd * hw, y0), hw, h, fill=False, edgecolor="black", lw=0.8))
            ax.text(xs + hd * hw + hw / 2, y0 + h / 2, f"c{hd}", ha="center", va="center", fontsize=6.3)
    ax.text(1.94 * 2 + 0.6, y0 - 0.12, "c0 a c3: las 4 cabezas del modelo entrenado", fontsize=6, va="top")
    zx, zy, zw, zh, n = 0.10, 0.45, 4.6, 0.36, 10
    for p in range(n):
        ax.add_patch(Rectangle((zx + p * zw / n, zy), zw / n, zh, fill=False, edgecolor="black", lw=0.6))
        lab = {0: "p 0", 1: "p 1", 2: "p 2", 5: "...", 9: "p N-1"}.get(p, "")
        ax.text(zx + p * zw / n + zw / n / 2, zy + zh / 2, lab, ha="center", va="center", fontsize=6.2)
    ax.plot([0.10, zx], [y0, zy + zh], color="black", lw=0.5, ls=":")
    ax.plot([0.10 + slot_w / 4, zx + zw], [y0, zy + zh], color="black", lw=0.5, ls=":")
    ax.text(zx + zw + 0.12, zy + zh / 2, "cada posición p: head_dim = 64\nfloats contiguos (256 B);\nN = capacidad", fontsize=6.2,
            va="center")
    ax.text(0.10, 0.12, "desplazamiento = ((hueco · cabezas + c) · capacidad + p) · head_dim + i",
            fontsize=6.5, family="DejaVu Sans Mono")
    save(fig, "diag_kv_layout")


def fig_diag_request_timeline():
    fig, ax = diagram_canvas(6.6, 2.7, (0, 6.6), (0, 2.7))
    lanes = [("Hilo cliente", 2.35), ("RequestQueue", 1.80), ("Planificador", 1.25), ("Backend", 0.70)]
    x_lane = 1.15
    for name, y in lanes:
        ax.plot([x_lane, 6.55], [y, y], color="#bbbbbb", lw=0.5, zorder=0)
        ax.text(0.05, y, name, va="center", fontsize=6.8, fontweight="bold")
    t = {"submittedAt": 1.30, "enqueuedAt": 1.80, "admittedAt": 2.85, "firstTokenAt": 3.55, "finishedAt": 5.65}
    bh = 0.26
    box(ax, t["submittedAt"], 2.35 - bh / 2, t["enqueuedAt"] - t["submittedAt"], bh, "tokenizar", fs=5.8)
    box(ax, t["enqueuedAt"], 1.80 - bh / 2, t["admittedAt"] - t["enqueuedAt"], bh, "espera en la cola", fs=6)
    box(ax, t["admittedAt"], 0.70 - bh / 2, t["firstTokenAt"] - t["admittedAt"], bh, "prefill", fs=6)
    steps = 6
    w = (t["finishedAt"] - t["firstTokenAt"]) / steps
    for k in range(steps):
        box(ax, t["firstTokenAt"] + k * w, 0.70 - bh / 2, w, bh, "", fs=5.6)
    ax.text((t["firstTokenAt"] + t["finishedAt"]) / 2, 0.70 + bh / 2 + 0.05,
            "pasos de decode del lote (uno por ronda)", ha="center", va="bottom", fontsize=6)
    box(ax, t["finishedAt"], 2.35 - bh / 2, 0.55, bh, "get()", fs=6)
    arrow(ax, t["enqueuedAt"] + 0.03, 2.35 - bh / 2, t["enqueuedAt"] + 0.03, 1.80 + bh / 2)
    arrow(ax, t["admittedAt"] + 0.03, 1.80 - bh / 2, t["admittedAt"] + 0.03, 1.25)
    arrow(ax, t["admittedAt"] + 0.03, 1.25, t["admittedAt"] + 0.03, 0.70 + bh / 2)
    arrow(ax, t["finishedAt"] + 0.03, 0.70 + bh / 2, t["finishedAt"] + 0.03, 2.35 - bh / 2, dashed=True)
    ax.text(t["finishedAt"] - 0.05, 1.55, "set_value", ha="right", fontsize=6)
    for i, (name, x) in enumerate(t.items()):
        ax.plot([x, x], [0.30, 2.55], color="black", lw=0.5, ls=":", zorder=0)
        ax.text(x, 0.02 if i % 2 == 0 else 0.17, name, ha="center", fontsize=5.8, family="DejaVu Sans Mono")
    save(fig, "diag_request_timeline")


# ----------------------------------------------------------------------------------------------
# Charts from results/training (chapter 3).
# ----------------------------------------------------------------------------------------------


def fig_loss_1500():
    path = RESULTS / "training" / "losses_steps1500.csv"
    if not path.exists():
        return False
    rows = read_csv(path)
    steps = [int(r["step"]) for r in rows]
    fig, ax = new_axes(height=2.6)
    plot_series(ax, steps, [float(r["train_loss"]) for r in rows], SERIES[0], "entrenamiento")
    plot_series(ax, steps, [float(r["val_loss"]) for r in rows], SERIES[3], "validación")
    for r in rows[-1:]:
        ax.annotate(f"{float(r['val_loss']):.2f}", (int(r["step"]), float(r["val_loss"])),
                    textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.annotate(f"{float(r['train_loss']):.2f}", (int(r["step"]), float(r["train_loss"])),
                    textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax.set_xlabel("paso de entrenamiento (lotes de 32 × 256 tokens)")
    ax.set_ylabel("pérdida (entropía cruzada, nats)")
    ax.set_xlim(0, 1600)
    ax.set_ylim(2.2, None)
    ax.legend(loc="upper right")
    save(fig, "loss_1500")
    return True


def fig_loss_sweep():
    runs = []
    for p in sorted(RESULTS.glob("training/losses_steps*.csv"), key=lambda p: int(re.findall(r"\d+", p.stem)[0])):
        runs.append((int(re.findall(r"\d+", p.stem)[0]), read_csv(p)))
    if not runs:
        return False
    fig, ax = new_axes(height=2.7)
    greys = ["#c7d9f2", "#8fb5e6", "#5b8fd6", "#2b63b5", "#0d3a7a"]  # one hue, light to dark: budget
    for (steps, rows), col in zip(runs, greys[-len(runs):]):
        xs = [int(r["step"]) for r in rows]
        ys = [float(r["val_loss"]) for r in rows]
        ax.plot(xs, ys, color=col, marker="o", ms=3.5, lw=1.4, label=f"{steps} pasos")
        ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(4, -2), fontsize=6.8)
    ax.set_xlabel("paso de entrenamiento")
    ax.set_ylabel("pérdida de validación (nats)")
    ax.legend(title="presupuesto", title_fontsize=7.5, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "loss_sweep")
    return True


# ----------------------------------------------------------------------------------------------
# Charts of the experiment log (chapter 10). Sources: results/ and the transcriptions of
# docs/decisiones.md in report/data/log_*.csv.
# ----------------------------------------------------------------------------------------------


def fig_e2_torch_threads():
    pts = []
    for p in sorted(RESULTS.glob("torch/cpu_threads_*.csv")):
        m = re.match(r"cpu_threads_(\d+)(_rerun(\d))?", p.stem)
        for r in read_csv(p):
            if r["scenario"] == "S1" and r["case"] == "batch 1, context 32":
                pts.append((int(m.group(1)), m.group(3), float(r["median"]), float(r["min"]), float(r["max"])))
    if not pts:
        return False
    fig, ax = new_axes(height=2.6)
    first = sorted([p for p in pts if p[1] is None])
    plot_series(ax, [p[0] for p in first], [p[2] for p in first], STYLE["torch-cpu"], "Torch-CPU, primera corrida",
                [p[3] for p in first], [p[4] for p in first])
    reruns = [p for p in pts if p[1] is not None]
    for i, p in enumerate(reruns):
        ax.plot([p[0] * (1.06 + 0.06 * i)], [p[2]], marker="X", ms=6, color="#555555", ls="none", mfc="white",
                label="Torch-CPU, repeticiones con 16 hilos" if i == 0 else None)
        ax.plot([p[0] * (1.06 + 0.06 * i)] * 2, [p[3], p[4]], color="#555555", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.set_xticklabels(["1", "2", "4", "8", "16"])
    ax.set_xlabel("hilos de torch.set_num_threads")
    ax.set_ylabel("ms por token (mediana; barra: mín–máx)")
    ax.legend(loc="upper left")
    save(fig, "e2_torch_threads")
    return True


def fig_e3_threads():
    rows = read_csv(DATA / "log_E3_threads.csv")
    cases = list(dict.fromkeys(r["case"] for r in rows))
    fig, ax = new_axes(height=2.8)
    for i, c in enumerate(cases):
        rs = [r for r in rows if r["case"] == c]
        base = float(rs[0]["ms"])
        xs = [int(r["threads"]) for r in rs]
        plot_series(ax, xs, [base / float(r["ms"]) for r in rs], SERIES[i + 1], c)
    ax.plot([1, 16], [1, 16], color="#888888", lw=0.8, ls=(0, (1, 2)), label="ideal (aceleración = hilos)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks([1, 2, 4, 6, 8, 12, 16])
    ax.set_xticklabels(["1", "2", "4", "6", "8", "12", "16"])
    ax.set_yticks([0.5, 1, 2, 4, 8, 16])
    ax.set_yticklabels(["0,5", "1", "2", "4", "8", "16"])
    ax.set_xlabel("hilos del pool (CPU-mt)")
    ax.set_ylabel("aceleración sobre 1 hilo")
    ax.legend(loc="upper left", fontsize=7)
    mark_preliminary(ax)
    save(fig, "e3_threads")
    return True


def fig_e4_pair_counting():
    rows = read_csv(DATA / "log_E4_pair_counting.csv")
    seq = [float(r["ms"]) for r in rows if r["design"] == "secuencial"][0]
    designs = [d for d in dict.fromkeys(r["design"] for r in rows) if d != "secuencial"]
    fig, ax = new_axes(height=2.7)
    for i, d in enumerate(designs):
        rs = [r for r in rows if r["design"] == d]
        plot_series(ax, [int(r["threads"]) for r in rs], [float(r["ms"]) for r in rs], SERIES[i + 1], d)
    ax.axhline(seq, color="black", lw=1.0, ls="-")
    ax.text(16, seq * 1.06, f"secuencial {seq:.2f} ms".replace(".", ","), ha="right", fontsize=7)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([2, 4, 8, 16])
    ax.set_xticklabels(["2", "4", "8", "16"])
    ax.set_xlabel("hilos")
    ax.set_ylabel("ms por ronda (cero, conteo, mejor par)")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    save(fig, "e4_pair_counting")
    return True


def fig_e6_strips():
    rows = read_csv(DATA / "log_E6_strips.csv")
    fig, ax = new_axes(height=2.6)
    sizes = sorted({int(r["log2_strip"]) for r in rows})
    pos = {k: i for i, k in enumerate(sizes)}  # equally spaced categories: 2^30 means "no split"
    for i, th in enumerate(["4", "8", "16"]):
        rs = [r for r in rows if r["threads"] == th]
        plot_series(ax, [pos[int(r["log2_strip"])] for r in rs], [float(r["train_ms"]) / 1000 for r in rs],
                    SERIES[i + 1], f"{th} hilos")
    ax.axvline(pos[18], color="#888888", lw=0.8, ls=(0, (1, 2)))
    ax.text(pos[18] + 0.08, 3.6, "elegido (D36)", fontsize=7, va="top")
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([f"$2^{{{k}}}$" if k != 30 else "$2^{30}$\n(sin reparto)" for k in sizes])
    ax.set_xlabel("tamaño mínimo de franja (tokens)")
    ax.set_ylabel("entrenar 768 fusiones (s)")
    ax.legend(loc="upper right")
    mark_preliminary(ax)
    save(fig, "e6_strips")
    return True


def grouped_bars(name, rows, key, cols, labels, ylabel, log=True, prelim=True, height=2.5):
    fig, ax = new_axes(height=height)
    n = len(cols)
    width = 0.8 / n
    xs = range(len(rows))
    for j, (c, lab) in enumerate(zip(cols, labels)):
        st = SERIES[[2, 3][j] if n == 2 else j + 1]
        ax.bar([x + (j - (n - 1) / 2) * width for x in xs], [float(r[c]) for r in rows], width * 0.92,
               color=st["color"], edgecolor="white", linewidth=0.6, label=lab,
               hatch=None if j == n - 1 else "////")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r[key] for r in rows])
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=n)
    if prelim:
        mark_preliminary(ax)
    save(fig, name)
    return True


def fig_e11_sampling_steps():
    rows = read_csv(DATA / "log_E11_sampling_steps.csv")
    return grouped_bars("e11_sampling_steps", rows, "step", ["naive_ms", "optimized_ms"], ["GPU-naive", "GPU-opt"],
                        "ms del kernel (vocabulario 1024, lote 64)")


def fig_e12_sampling_crossover():
    rows = read_csv(DATA / "log_E12_sampling_crossover.csv")
    xs = [int(r["batch"]) for r in rows]
    fig, ax = new_axes(height=2.6)
    plot_series(ax, xs, [float(r["cpu_seq"]) for r in rows], STYLE["cpu-seq"])
    plot_series(ax, xs, [float(r["cpu_mt_8"]) for r in rows], STYLE["cpu-mt"], "CPU-mt (8 hilos)")
    plot_series(ax, xs, [float(r["gpu_opt_e2e"]) for r in rows], STYLE["gpu-opt"], "GPU-opt, punta a punta")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("filas de logits por llamada (lote)")
    ax.set_ylabel("ms por llamada (top-p 0,9, V = 1024)")
    ax.legend(loc="upper left")
    mark_preliminary(ax)
    save(fig, "e12_sampling_crossover")
    return True


def fig_e13_topk():
    rows = read_csv(DATA / "log_E13_topk.csv")
    fig, ax = new_axes(height=2.5)
    for j, (c, lab) in enumerate([("batch1_ms", "lote 1"), ("batch64_ms", "lote 64")]):
        sel = [r for r in rows if r["path"] == "selección"]
        srt = [r for r in rows if r["path"] == "orden"]
        st = SERIES[2 + j]
        plot_series(ax, [int(r["k"]) for r in sel], [float(r[c]) for r in sel], st, f"selección, {lab}")
        ax.plot([int(r["k"]) for r in srt], [float(r[c]) for r in srt], color=st["color"], marker=st["marker"],
                mfc="white", ls="none", label=f"orden completo, {lab}")
    ax.axvline(32.5, color="#888888", lw=0.8, ls=(0, (1, 2)))
    ax.text(33.5, 0.055, "umbral 32 (D46)", fontsize=7)
    ax.set_xlabel("k del top-k")
    ax.set_ylabel("ms del kernel fusionado")
    ax.legend(loc="upper left", fontsize=7)
    save(fig, "e13_topk")
    return True


def kernel_rows(prefix, mode_variants, source_pattern="gpu_kernels.csv"):
    out = defaultdict(dict)
    for r in RESULTS_ROWS:
        if not r["source"].endswith(source_pattern):
            continue
        m = re.match(prefix, r["case"])
        if m:
            out[r["mode"]][int(m.group(1))] = r
    return out


def fig_e15_linear_crossover():
    data = kernel_rows(r"linear rows (\d+), in 1024, out 4096$", None)
    if not data:
        return False
    fig, ax = new_axes(height=2.8)
    for mode, st, lab in [("cpu-seq", STYLE["cpu-seq"], "CPU-seq"),
                          ("gpu-naive-kernel", STYLE["gpu-naive"], "GPU-naive, kernel"),
                          ("gpu-opt-kernel", STYLE["gpu-opt"], "GPU-opt, kernel"),
                          ("gpu-opt-e2e", dict(STYLE["gpu-opt"], ls="--", mfc="white"), "GPU-opt, punta a punta")]:
        pts = sorted(data.get(mode, {}).items())
        if pts:
            plot_series(ax, [p[0] for p in pts], [p[1]["median"] for p in pts], st, lab,
                        [p[1]["min"] for p in pts], [p[1]["max"] for p in pts])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    xs = sorted(data["cpu-seq"].keys())
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("filas de x (tokens) en linear 1024 → 4096")
    ax.set_ylabel("ms (mediana; barra: mín–máx)")
    ax.legend(loc="upper left", fontsize=7)
    mark_preliminary(ax)
    save(fig, "e15_linear_crossover")
    return True


def fig_e16_linear_dispatch():
    data = kernel_rows(r"linear rows (\d+), in 1024, out 4096$", None, "gpu_linear_dispatch.csv")
    if not data:
        return False
    fig, ax = new_axes(height=2.4)
    for mode, st, lab in [("gpu-opt-warp-kernel", SERIES[3], "un warp por fila de W"),
                          ("gpu-opt-tiled-kernel", SERIES[1], "mosaicos 16 × 16")]:
        pts = sorted(data.get(mode, {}).items())
        plot_series(ax, [p[0] for p in pts], [p[1]["median"] for p in pts], st, lab)
    ax.set_ylim(0, None)
    ax.set_xticks([1, 2, 3, 4, 6, 8])
    ax.set_xlabel("filas (solicitudes del lote en decode)")
    ax.set_ylabel("ms del kernel, 1024 → 4096")
    ax.legend(loc="center right")
    mark_preliminary(ax)
    save(fig, "e16_linear_dispatch")
    return True


def fig_e17_attention_window():
    fig, ax = new_axes(height=2.6)
    found = False
    for i, (w, mode, lab) in enumerate([(0, "gpu-opt-kernel", "GPU-opt, sin ventana"),
                                         (128, "gpu-opt-kernel", "GPU-opt, ventana 128"),
                                         (0, "gpu-naive-kernel", "GPU-naive, sin ventana"),
                                         (0, "cpu-seq", "CPU-seq, sin ventana")]):
        data = kernel_rows(rf"attention batch 1, context (\d+), heads 16x64, window {w}$", None)
        pts = sorted(data.get(mode, {}).items())
        if not pts:
            continue
        found = True
        st = {"gpu-opt-kernel": STYLE["gpu-opt"], "gpu-naive-kernel": STYLE["gpu-naive"], "cpu-seq": STYLE["cpu-seq"]}[mode]
        if w:
            st = dict(st, ls="--", mfc="white")
        plot_series(ax, [p[0] for p in pts], [p[1]["median"] for p in pts], st, lab)
    if not found:
        plt.close(fig)
        return False
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([32, 256, 1024, 2048])
    ax.set_xticklabels(["32", "256", "1024", "2048"])
    ax.set_xlabel("contexto (claves en la caché)")
    ax.set_ylabel("ms, atención de decode, 1 solicitud")
    ax.legend(loc="upper left", fontsize=7)
    mark_preliminary(ax)
    save(fig, "e17_attention_window")
    return True


def fig_e19_batch_trained():
    pts = defaultdict(dict)
    for r in RESULTS_ROWS:
        if r["scenario"] == "batch" and r["unit"] == "tokens/s" and r["case"].startswith("trained:"):
            b = int(re.search(r"batch (\d+)", r["case"]).group(1))
            pts[r["impl"]][b] = r
    if not pts:
        return False
    fig, ax = new_axes(height=2.6)
    for impl in ["gpu-naive", "gpu-opt"]:
        p = sorted(pts[impl].items())
        plot_series(ax, [x for x, _ in p], [r["median"] for _, r in p], STYLE[impl], None,
                    [r["min"] for _, r in p], [r["max"] for _, r in p])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 16, 64])
    ax.set_xticklabels(["1", "4", "16", "64"])
    ax.set_xlabel("solicitudes en el lote (contexto 128)")
    ax.set_ylabel("tokens/s (mediana; barra: mín–máx)")
    ax.legend(loc="upper left")
    mark_preliminary(ax)
    save(fig, "e19_batch_trained")
    return True


def fig_e25_gpu_bpe_phases():
    rows = read_csv(DATA / "log_E25_E27_gpu_bpe_phases.csv")
    return grouped_bars("e25_gpu_bpe_phases", rows, "phase", ["naive_ms", "optimized_ms"], ["GPU-naive", "GPU-opt"],
                        "ms en 768 rondas (eventos CUDA)", log=False)


def fig_e28_bpe_training():
    rows = read_csv(DATA / "log_E28_bpe_training.csv")
    impls = list(dict.fromkeys(r["impl"] for r in rows))
    style_for = {"GPU-opt (punta a punta)": STYLE["gpu-opt"], "GPU-naive (punta a punta)": STYLE["gpu-naive"],
                 "CPU-mt 4 hilos": STYLE["cpu-mt"], "CPU-seq": STYLE["cpu-seq"],
                 "Hugging Face (ByteLevel)": dict(color="#555555", marker="x", ls="-.")}
    fig, ax = new_axes(height=2.7)
    for impl in impls:
        rs = [r for r in rows if r["impl"] == impl]
        plot_series(ax, [int(r["merges"]) for r in rs], [float(r["ms"]) for r in rs], style_for[impl], impl)
    ax.set_yscale("log")
    ax.set_xticks([256, 512, 768])
    ax.set_xlabel("fusiones aprendidas sobre el corpus entero (3,9 MB)")
    ax.set_ylabel("ms de entrenamiento")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    mark_preliminary(ax)
    save(fig, "e28_bpe_training")
    return True


def fig_e29_bpe_encoding():
    rows = read_csv(DATA / "log_E29_bpe_encoding.csv")
    fig, ax = new_axes(height=2.6)
    ys = list(range(len(rows)))[::-1]
    colors = []
    for r in rows:
        name = r["impl"]
        colors.append(STYLE["gpu-opt"]["color"] if name.startswith("GPU-opt") else
                      STYLE["gpu-naive"]["color"] if name.startswith("GPU-naive") else
                      STYLE["cpu-mt"]["color"] if name.startswith("CPU-mt") else
                      "#000000" if name.startswith("CPU-seq") else "#888888")
    ax.barh(ys, [float(r["mtokens_s"]) for r in rows], color=colors, height=0.6, edgecolor="white")
    for y, r in zip(ys, rows):
        ax.text(float(r["mtokens_s"]) + 0.3, y, r["mtokens_s"].replace(".", ","), va="center", fontsize=7)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["impl"] for r in rows])
    ax.set_xlabel("millones de tokens por segundo (codificar el corpus entero)")
    ax.grid(axis="y", visible=False)
    mark_preliminary(ax)
    save(fig, "e29_bpe_encoding")
    return True


def fig_e35_metrics():
    rows = read_csv(DATA / "log_E35_metrics.csv")
    fig, ax = new_axes(height=2.4)
    for i, v in enumerate(dict.fromkeys(r["variant"] for r in rows)):
        rs = [r for r in rows if r["variant"] == v]
        plot_series(ax, [int(r["threads"]) for r in rs], [float(r["ns"]) for r in rs], SERIES[i + 1], v)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16])
    ax.set_xticklabels(["1", "4", "16"])
    ax.set_ylim(0, None)
    ax.set_xlabel("hilos que actualizan los mismos contadores")
    ax.set_ylabel("ns por actualización")
    ax.legend(loc="lower left", fontsize=7)
    mark_preliminary(ax, "datos preliminares (máquina saturada)")
    save(fig, "e35_metrics")
    return True


def fig_e36_concurrency():
    rows = read_csv(DATA / "log_E36_concurrency.csv")
    st = {"CPU-seq": STYLE["cpu-seq"], "CPU-mt 8 hilos entre peticiones": STYLE["cpu-mt"], "GPU": STYLE["gpu-opt"]}
    fig, ax = new_axes(height=2.5)
    for b in dict.fromkeys(r["backend"] for r in rows):
        rs = [r for r in rows if r["backend"] == b]
        plot_series(ax, [int(r["clients"]) for r in rs], [float(r["tokens_s"]) for r in rs], st[b],
                    "GPU-opt" if b == "GPU" else b)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 16])
    ax.set_xticklabels(["1", "4", "16"])
    ax.set_xlabel("hilos cliente (ciclo cerrado)")
    ax.set_ylabel("tokens/s del servidor")
    ax.legend(loc="upper left", fontsize=7)
    mark_preliminary(ax, "datos preliminares (máquina saturada)")
    save(fig, "e36_concurrency")
    return True


def fig_e37_batching():
    rows = read_csv(DATA / "log_E37_batching.csv")
    xs = [int(r["max_batch"]) for r in rows]
    fig, ax = new_axes(height=2.5)
    plot_series(ax, xs, [float(r["cpu_seq"]) for r in rows], STYLE["cpu-seq"])
    plot_series(ax, xs, [float(r["cpu_mt_across_8"]) for r in rows], STYLE["cpu-mt"], "CPU-mt (8 hilos entre peticiones)")
    plot_series(ax, xs, [float(r["gpu"]) for r in rows], STYLE["gpu-opt"])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("lote máximo del servidor (= clientes)")
    ax.set_ylabel("tokens/s del servidor")
    ax.legend(loc="upper left", fontsize=7)
    mark_preliminary(ax, "datos preliminares (máquina saturada)")
    save(fig, "e37_batching")
    return True


# ----------------------------------------------------------------------------------------------
# Final charts of chapters 5 and 6, from the measurement session of D130 (machine idle, 10 runs).
# Each chart reads its CSV directly, so every number on it can be traced to one file and one row.
# Colour always encodes the implementation (STYLE); line style or marker fill encodes the second
# dimension when there is one, so the charts also read in black and white.
# ----------------------------------------------------------------------------------------------
STYLE["hf"] = dict(color="#666666", marker="x", ls="-.", label="Hugging Face (CPU)")
TORCH_CPU_FILES = ["cpu_threads_1", "cpu_threads_2", "cpu_threads_4", "cpu_threads_6", "cpu_threads_8",
                   "cpu_threads_12", "cpu_threads_16"]


def rows_of(rel):
    path = RESULTS / rel
    return read_csv(path) if path.exists() else []


def row_of(rows, scenario, case, mode, unit=None):
    for r in rows:
        if r["scenario"] == scenario and r["case"] == case and r["mode"] == mode and (unit is None or r["unit"] == unit):
            return r
    return None


def med(rows, scenario, case, mode, unit=None):
    r = row_of(rows, scenario, case, mode, unit)
    return float(r["median"]) if r else None


def stat(rows, scenario, case, mode, unit=None):
    """(median, min, max) of one row, or None: the charts draw the min-max bar of the runs (section 6.2)."""
    r = row_of(rows, scenario, case, mode, unit)
    return (float(r["median"]), float(r["min"]), float(r["max"])) if r else None


def best_stat(rows, scenario, case, unit=None, prefix="cpu-mt-"):
    """((median, min, max), threads) of the thread count with the lowest median, over the modes prefix + N."""
    best = None
    for r in rows:
        if r["scenario"] != scenario or r["case"] != case or (unit and r["unit"] != unit):
            continue
        m = re.fullmatch(re.escape(prefix) + r"(\d+)", r["mode"])
        if m and (best is None or float(r["median"]) < best[0][0]):
            best = ((float(r["median"]), float(r["min"]), float(r["max"])), int(m.group(1)))
    return best


def best_threads(rows, scenario, case, unit=None, prefix="cpu-mt-"):
    """(median, threads) of the thread count with the lowest median, over the modes prefix + N."""
    best = None
    for r in rows:
        if r["scenario"] != scenario or r["case"] != case or (unit and r["unit"] != unit):
            continue
        m = re.fullmatch(re.escape(prefix) + r"(\d+)", r["mode"])
        if m and (best is None or float(r["median"]) < best[0]):
            best = (float(r["median"]), int(m.group(1)))
    return best


def torch_cpu_best(scenario, case, with_spread=False):
    best = None
    for name in TORCH_CPU_FILES:
        n = int(name.rsplit("_", 1)[1])
        v = stat(rows_of(f"torch/{name}.csv"), scenario, case, "eager")
        if v is not None and (best is None or v[0] < best[0][0]):
            best = (v, n)
    if best is None:
        return None
    return best if with_spread else (best[0][0], best[1])


def log2_axis(ax, ticks, axis="x"):
    if axis == "x":
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
    else:
        ax.set_yscale("log", base=2)
        ax.set_yticks(ticks)
        ax.set_yticklabels([number_es(t) for t in ticks])
        ax.yaxis.set_minor_locator(mticker.NullLocator())


def draw_impl(ax, impl, pts, label=None, **over):
    """pts: {x: y} or {x: (median, min, max)}. Draws one implementation with its STYLE; a single point is a marker
    only. With (median, min, max) a thin vertical bar from the minimum to the maximum of the runs is drawn at each
    point (the spread that section 6.2 of the brief asks to show)."""
    if not pts:
        return
    st = dict(STYLE[impl])
    lab = label or st.pop("label")
    st.pop("label", None)
    st.update(over)
    xs = sorted(pts)
    ys = [pts[x][0] if isinstance(pts[x], tuple) else pts[x] for x in xs]
    if len(xs) == 1:
        ax.plot(xs, ys, ls="none", marker=st["marker"], color=st["color"], ms=6, label=lab,
                mfc=st.get("mfc", st["color"]))
    else:
        ax.plot(xs, ys, label=lab, markeredgewidth=0.8, **st)
    spread = [(x, pts[x][1], pts[x][2]) for x in xs if isinstance(pts[x], tuple) and pts[x][1] > 0]
    if spread:
        ax.vlines([s[0] for s in spread], [s[1] for s in spread], [s[2] for s in spread], colors=st["color"],
                  linewidth=0.9, alpha=0.85, zorder=st.get("zorder", 2))


def legend_below(fig, axes, ncol=4):
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol, fontsize=7.3,
               frameon=False)


def engine_points(kind, model):
    """Prefill (ms to first token) or decode (ms/token, batch 1) per implementation, final rows only, as
    (median, min, max) of the runs."""
    seq, mt, gpu = rows_of("ours/cpu_seq/all.csv"), rows_of("ours/cpu_mt/all.csv"), rows_of("ours/gpu_engine/all.csv")
    torch_gpu = rows_of("torch/cuda.csv")
    out = defaultdict(dict)
    if kind == "prefill":
        lengths = [32, 128, 256] if model == "trained" else [32, 128, 512, 2048]
        for L in lengths:
            case, sc = f"{model}: prompt {L}", "prefill"
            if model == "scale_1024x12" and L >= 512:
                case, sc = f"prompt {L}", "S3"
            for impl, rows, mode in [("cpu-seq", seq, "cpu-seq"), ("gpu-naive", gpu, "gpu-naive"), ("gpu-opt", gpu, "gpu-opt")]:
                v = stat(rows, sc, case, mode)
                if v is not None:
                    out[impl][L] = v
            b = best_stat(mt, sc, case)
            if b:
                out["cpu-mt"][L] = b[0]
            if model == "scale_1024x12":
                for impl, mode in [("torch-gpu", "eager"), ("torch-compiled", "compiled")]:
                    v = stat(torch_gpu, "S3", f"prompt {L}", mode)
                    if v is not None:
                        out[impl][L] = v
                b = torch_cpu_best("S3", f"prompt {L}", with_spread=True)
                if b:
                    out["torch-cpu"][L] = b[0]
    else:
        contexts = [32, 128, 256] if model == "trained" else [32, 128, 512, 2048]
        for c in contexts:
            case = f"{model}: batch 1, context {c}"
            for impl, rows, mode in [("cpu-seq", seq, "cpu-seq"), ("gpu-naive", gpu, "gpu-naive"), ("gpu-opt", gpu, "gpu-opt")]:
                v = stat(rows, "decode", case, mode)
                if v is not None:
                    out[impl][c] = v
            b = best_stat(mt, "decode", case)
            if b:
                out["cpu-mt"][c] = b[0]
            sc = "S1" if model == "trained" else "S2"
            for impl, mode in [("torch-gpu", "eager"), ("torch-compiled", "compiled")]:
                v = stat(torch_gpu, sc, f"batch 1, context {c}", mode)
                if v is not None:
                    out[impl][c] = v
            b = torch_cpu_best(sc, f"batch 1, context {c}", with_spread=True)
            if b:
                out["torch-cpu"][c] = b[0]
    return out


ENGINE_IMPLS = ["cpu-seq", "cpu-mt", "gpu-naive", "gpu-opt", "torch-cpu", "torch-gpu", "torch-compiled"]
ENGINE_LABELS = {"cpu-mt": "CPU-mt (mejor nº de hilos)", "torch-cpu": "Torch-CPU (mejor nº de hilos)",
                 "torch-gpu": "Torch-GPU (eager)", "torch-compiled": "Torch-compiled"}


def engine_figure(name, kind, ylabel, xlabel):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75))
    for ax, model, title in [(axes[0], "trained", "modelo entrenado (6 × 256)"),
                             (axes[1], "scale_1024x12", "modelo 1024 × 12")]:
        data = engine_points(kind, model)
        if not data:
            plt.close(fig)
            return False
        for impl in ENGINE_IMPLS:
            draw_impl(ax, impl, data.get(impl, {}), ENGINE_LABELS.get(impl))
        xs = sorted({x for d in data.values() for x in d})
        log2_axis(ax, xs)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel(xlabel)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(ylabel)
    fig.tight_layout(w_pad=1.5)
    legend_below(fig, axes, ncol=4)
    save(fig, name)
    return True


def fig_prefill_final():
    return engine_figure("prefill_cpu_gpu", "prefill", "ms hasta el primer token", "tokens del prompt")


def fig_decode_final():
    return engine_figure("decode_cpu_gpu", "decode", "ms por token (lote 1)", "contexto")


def fig_threads_final():
    rows = rows_of("ours/cpu_mt/all.csv")
    if not rows:
        return False
    series = [
        ("motor", "prefill", "trained: prompt 256", None, "entrenado, prefill de 256", 1),
        ("motor", "decode", "trained: batch 1, context 32", None, "entrenado, decode, contexto 32", 2),
        ("motor", "S3", "prompt 512", None, "1024 × 12, prefill de 512", 3),
        ("motor", "decode", "scale_1024x12: batch 1, context 2048", None, "1024 × 12, decode, contexto 2048", 4),
        ("tok", "S6", "BPE training, 768 merges (vocab 1024), 3.9 MB", None, "entrenar 768 fusiones", 1),
        ("tok", "tokenizer", "BPE encoding, 3.9 MB, 768 merges", "ms", "codificar el corpus", 3),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
    threads = [1, 2, 4, 6, 8, 12, 16]
    for panel, sc, case, unit, label, k in series:
        ax = axes[0] if panel == "motor" else axes[1]
        base_stat = stat(rows, sc, case, "cpu-seq", unit)
        base = base_stat[0] if base_stat else None
        pts = {}
        for n in threads:
            v = base_stat if n == 1 else stat(rows, sc, case, f"cpu-mt-{n}", unit)
            if v is not None and base:
                # speed-up of the median, and the bar: the same median of 1 thread over the max and the min of N threads
                pts[n] = (base / v[0], base / v[2], base / v[1])
        xs = sorted(pts)
        ax.plot(xs, [pts[n][0] for n in xs], label=label, markeredgewidth=0.8, **SERIES[k])
        ax.vlines(xs, [pts[n][1] for n in xs], [pts[n][2] for n in xs], colors=SERIES[k]["color"], linewidth=0.9, alpha=0.85)
    for ax, title in [(axes[0], "motor"), (axes[1], "tokenizador")]:
        ax.plot([1, 16], [1, 16], color="#888888", lw=0.8, ls=(0, (1, 2)), label="ideal")
        log2_axis(ax, threads)
        log2_axis(ax, [0.5, 1, 2, 4, 8, 16], axis="y")
        ax.set_ylim(0.45, 18)
        ax.set_xlabel("hilos (CPU-mt)")
        ax.set_title(title, fontsize=8.5)
        ax.legend(loc="upper left", fontsize=6.8)
    axes[0].set_ylabel("aceleración sobre 1 hilo")
    fig.tight_layout(w_pad=1.5)
    save(fig, "threads_sweep", ticks=False)
    return True


def fig_batching_final():
    gpu = rows_of("ours/gpu_engine/all.csv")
    srv = rows_of("ours/server/all.csv")
    if not gpu or not srv:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75))
    ax = axes[0]
    for model, lab, extra in [("trained", "entrenado", {}), ("scale_1024x12", "1024 × 12", dict(ls="--", mfc="white"))]:
        for impl in ["gpu-naive", "gpu-opt"]:
            pts = {}
            for b in [1, 4, 16, 64]:
                v = stat(gpu, "batch", f"{model}: batch {b}, context 128", impl, "tokens/s")
                if v is not None:
                    pts[b] = v
            draw_impl(ax, impl, pts, f"{STYLE[impl]['label']}, {lab}", **extra)
    log2_axis(ax, [1, 4, 16, 64])
    ax.set_yscale("log")
    ax.set_xlabel("solicitudes en el lote (contexto 128)")
    ax.set_ylabel("tokens/s")
    ax.set_title("motor: un paso de decode por lote", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.6)
    ax = axes[1]
    for mode, impl, lab in [("cpu-seq", "cpu-seq", "CPU-seq"), ("cpu-across-8", "cpu-mt", "CPU-mt, 8 hilos entre peticiones"),
                            ("gpu", "gpu-opt", "GPU-opt")]:
        pts = {}
        for b in [1, 4, 16, 64]:
            v = stat(srv, "srv-batch", f"max-batch={b} throughput", mode)
            if v is not None:
                pts[b] = v
        draw_impl(ax, impl, pts, lab)
    log2_axis(ax, [1, 4, 16, 64])
    ax.set_yscale("log")
    ax.set_xlabel("lote máximo del servidor (= clientes)")
    ax.set_title("servidor: batching continuo", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.6)
    fig.tight_layout(w_pad=1.5)
    save(fig, "batching_final")
    return True


def fig_server_final():
    srv = rows_of("ours/server/all.csv")
    if not srv:
        return False
    backends = [("cpu-seq", "cpu-seq", "CPU-seq"), ("cpu-across-8", "cpu-mt", "CPU-mt, 8 hilos entre peticiones"),
                ("gpu", "gpu-opt", "GPU-opt")]
    clients = [1, 4, 16]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75))
    for mode, impl, lab in backends:
        pts = {c: stat(srv, "srv-conc", f"clients={c} throughput", mode) for c in clients}
        draw_impl(axes[0], impl, {k: v for k, v in pts.items() if v is not None}, lab)
        for q, extra in [("p50", {}), ("p95", dict(ls=":", mfc="white"))]:
            pts = {c: stat(srv, "srv-conc", f"clients={c} latency {q}", mode) for c in clients}
            draw_impl(axes[1], impl, {k: v for k, v in pts.items() if v is not None}, f"{lab}, {q}", **extra)
    for ax in axes:
        log2_axis(ax, clients)
        ax.set_yscale("log")
        ax.set_xlabel("hilos cliente (ciclo cerrado)")
    axes[0].set_ylabel("tokens/s del servidor")
    axes[1].set_ylabel("latencia por petición (ms)")
    axes[0].legend(loc="upper left", fontsize=6.6)
    axes[1].legend(loc="upper left", fontsize=6.2, ncol=1)
    fig.tight_layout(w_pad=1.5)
    save(fig, "server_final")
    return True


def fig_tokenizer_final():
    seq, mt, gtok = rows_of("ours/cpu_seq/all.csv"), rows_of("ours/cpu_mt/all.csv"), rows_of("ours/gpu_tokenizer/all.csv")
    if not gtok:
        return False
    def train_case(m):
        vocab = 256 + m
        return ("S6" if m == 768 else "tokenizer"), f"BPE training, {m} merges (vocab {vocab}), 3.9 MB"
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axes[0]
    for impl, rows, mode, lab in [("cpu-seq", seq, "cpu-seq", "CPU-seq"), ("cpu-mt", mt, "cpu-mt-4", "CPU-mt, 4 hilos"),
                                  ("gpu-naive", gtok, "gpu-naive", "GPU-naive"), ("gpu-opt", gtok, "gpu-opt", "GPU-opt"),
                                  ("hf", gtok, "hf-bytelevel-regex", "Hugging Face (CPU)")]:
        pts = {}
        for m in [256, 512, 768]:
            v = stat(rows, *train_case(m), mode)
            if v is not None:
                pts[m] = v
        draw_impl(ax, impl, pts, lab)
    ax.set_yscale("log")
    ax.set_xticks([256, 512, 768])
    ax.set_xlabel("fusiones aprendidas (corpus de 3,9 MB)")
    ax.set_ylabel("ms de entrenamiento")
    ax.legend(loc="upper center", fontsize=6.6, bbox_to_anchor=(0.5, -0.24), ncol=3)
    ax.set_title("entrenamiento", fontsize=8.5)
    ax = axes[1]
    enc = "BPE encoding, 3.9 MB, 768 merges"
    b = best_threads(mt, "tokenizer", enc, unit="ms")
    bars = [("GPU-opt, sólo kernels", stat(gtok, "tokenizer", enc, "gpu-opt-kernel", "tokens/s"), "gpu-opt", True),
            ("GPU-opt", stat(gtok, "tokenizer", enc, "gpu-opt", "tokens/s"), "gpu-opt", False),
            ("GPU-naive", stat(gtok, "tokenizer", enc, "gpu-naive", "tokens/s"), "gpu-naive", False),
            (f"CPU-mt, {b[1]} hilos" if b else "CPU-mt",
             stat(mt, "tokenizer", enc, f"cpu-mt-{b[1]}", "tokens/s") if b else None, "cpu-mt", False),
            ("CPU-seq", stat(seq, "tokenizer", enc, "cpu-seq", "tokens/s"), "cpu-seq", False),
            ("HF, ByteLevel con regex", stat(gtok, "tokenizer", enc, "hf-bytelevel-regex", "tokens/s"), "hf", False),
            ("HF, nuestras fusiones", stat(gtok, "tokenizer", enc, "hf-ourmerges-noregex", "tokens/s"), "hf", True)]
    bars = [x for x in bars if x[1] is not None]
    ys = list(range(len(bars)))[::-1]
    for y, (lab, (v, lo, hi), impl, light) in zip(ys, bars):
        ax.barh(y, v / 1e6, height=0.55, color=STYLE[impl]["color"], alpha=0.55 if light else 1.0, edgecolor="none")
        ax.hlines(y, lo / 1e6, hi / 1e6, colors="#333333", linewidth=0.9)  # min-max of the runs
        ax.text(hi / 1e6 + 0.3, y, number_es(round(v / 1e6, 2 if v < 1e7 else 1)), va="center", fontsize=7)
    ax.set_yticks(ys)
    ax.set_yticklabels([x[0] for x in bars], fontsize=7.2)
    ax.set_xlabel("millones de tokens por segundo")
    ax.set_xlim(0, max(x[1][2] for x in bars) / 1e6 * 1.2)
    ax.grid(axis="y", visible=False)
    ax.set_title("codificación del corpus (768 fusiones)", fontsize=8.5)
    fig.tight_layout(w_pad=1.2)
    save(fig, "tokenizer_final")
    return True


def fig_attention_final():
    gpu, tc = rows_of("ours/gpu_engine/all.csv"), rows_of("torch/cuda.csv")
    if not gpu:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75))
    for ax, w, title in [(axes[0], 0, "causal completa"), (axes[1], 128, "ventana de 128")]:
        ns = [32, 128, 256, 512, 1024, 2048] if w == 0 else [256, 512, 1024, 2048]
        for impl, mode in [("cpu-seq", "cpu-seq"), ("gpu-naive", "gpu-naive-kernel"), ("gpu-opt", "gpu-opt-kernel")]:
            pts = {}
            for n in ns:
                v = stat(gpu, "kernel", f"attention_prefill queries {n}, heads 16x64, context {n}, window {w}", mode)
                if v is not None:
                    pts[n] = v
            draw_impl(ax, impl, pts, {"gpu-naive": "GPU-naive, kernel", "gpu-opt": "GPU-opt, kernel fusionado"}.get(impl))
        for impl, mode in [("torch-gpu", "eager"), ("torch-compiled", "compiled")]:
            pts = {}
            for n in ns:
                v = stat(tc, "S4", f"N {n}, " + ("full causal" if w == 0 else f"window {w}"), mode)
                if v is not None:
                    pts[n] = v
            draw_impl(ax, impl, pts, {"torch-gpu": "PyTorch SDPA (eager)", "torch-compiled": "PyTorch SDPA compilado"}[impl])
        log2_axis(ax, ns)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("N (consultas = claves), 16 cabezas de 64")
    axes[0].set_ylabel("ms")
    fig.tight_layout(w_pad=1.5)
    legend_below(fig, axes, ncol=3)
    save(fig, "attention_final")
    return True


def fig_sampling_final():
    seq, gs, tc = rows_of("ours/cpu_seq/all.csv"), rows_of("ours/gpu_sampling/all.csv"), rows_of("torch/cuda.csv")
    if not gs:
        return False
    fig, ax = new_axes(width=6.2, height=2.7)
    batches = [1, 4, 16, 64]
    def case(b):
        return f"top-p 0.9, vocab 1024, batch {b}"
    curves = [("cpu-seq", seq, "cpu-seq", "CPU-seq (sólo lotes 1 y 64)", dict(ls="none")),
              ("gpu-naive", gs, "gpu-naive-kernel", "GPU-naive, kernel", {}),
              ("gpu-opt", gs, "gpu-opt-kernel", "GPU-opt, kernel (logits en la GPU)", {}),
              ("gpu-opt", gs, "gpu-opt-e2e", "GPU-opt, con copias de los logits", dict(ls="--", mfc="white")),
              ("torch-gpu", tc, "eager", "Torch-GPU (eager)", {}),
              ("torch-compiled", tc, "compiled", "Torch-compiled", {})]
    for impl, rows, mode, lab, extra in curves:
        pts = {b: stat(rows, "S5", case(b), mode) for b in batches}
        draw_impl(ax, impl, {k: v for k, v in pts.items() if v is not None}, lab, **extra)
    log2_axis(ax, batches)
    ax.set_yscale("log")
    ax.set_xlabel("filas de logits por llamada (lote), vocabulario 1024")
    ax.set_ylabel("ms por llamada, top-p 0,9")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    save(fig, "sampling_final")
    return True


def fig_kernel_crossover_mt():
    """Crossover against CPU-mt (E62): three kernels, final CPU-seq and GPU rows from kernels.csv, best
    CPU-mt per point from kernels_cpu_mt.csv."""
    gpu, mt = rows_of("ours/gpu_engine/kernels.csv"), rows_of("ours/gpu_engine/kernels_cpu_mt.csv")
    if not gpu or not mt:
        return False
    panels = [("linear 1024 → 4096", [1, 2, 4, 8, 16, 32, 64, 128, 256, 512], "filas de x (tokens)",
               lambda n: f"linear rows {n}, in 1024, out 4096"),
              ("atención de prefill, 16 × 64, sin ventana", [32, 64, 128, 256, 512, 1024, 2048], "consultas (= claves)",
               lambda n: f"attention_prefill queries {n}, heads 16x64, context {n}, window 0"),
              ("atención de decode, 16 × 64, lote 16", [32, 64, 128, 256, 512, 1024, 2048], "contexto (claves en la caché)",
               lambda n: f"attention batch 16, context {n}, heads 16x64, window 0")]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.75))
    for ax, (title, sizes, xlabel, case) in zip(axes, panels):
        curves = [("cpu-seq", {}, "CPU-seq", lambda c: stat(gpu, "kernel", c, "cpu-seq")),
                  ("cpu-mt", {}, "CPU-mt, mejor nº de hilos",
                   lambda c: (best_stat(mt, "kernel", c) or (None,))[0]),
                  ("gpu-opt", {}, "GPU-opt, kernel", lambda c: stat(gpu, "kernel", c, "gpu-opt-kernel")),
                  ("gpu-opt", dict(ls="--", mfc="white"), "GPU-opt, con copias",
                   lambda c: stat(gpu, "kernel", c, "gpu-opt-e2e"))]
        measured = set()
        for impl, extra, lab, get in curves:
            pts = {n: get(case(n)) for n in sizes}
            pts = {k: v for k, v in pts.items() if v is not None}
            measured |= set(pts)
            draw_impl(ax, impl, pts, lab, **extra)
        xs = sorted(measured)
        log2_axis(ax, xs[::2] if len(xs) > 6 else xs)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=7.6)
        ax.set_xlabel(xlabel, fontsize=7.6)
        ax.tick_params(labelsize=6.4)
    axes[0].set_ylabel("ms (mediana)")
    fig.tight_layout(w_pad=1.4)
    legend_below(fig, axes, ncol=4)
    save(fig, "kernel_crossover_mt")
    return True


def fig_roofline():
    ceil_path, ncu_path = RESULTS / "profiles" / "roofline_ceilings.csv", RESULTS / "profiles" / "ncu_metrics.csv"
    if not ceil_path.exists() or not ncu_path.exists():
        return False
    ceil = {r["ceiling"]: float(r["value"]) for r in read_csv(ceil_path)}
    peak, bw, bw_spec = ceil["fp32_peak_flops"], ceil["dram_bandwidth_measured"], ceil["dram_bandwidth_spec"]
    fig, ax = new_axes(width=6.4, height=3.6)
    x = np.logspace(-1.3, 3.0, 300)
    ax.plot(x, np.minimum(peak, x * bw), color="#000000", lw=1.3, zorder=2,
            label=f"techo: {number_es(round(bw))} GB/s medidos y {number_es(round(peak / 1000, 1))} TFLOP/s FP32")
    ax.plot(x, np.minimum(peak, x * bw_spec), color="#888888", lw=0.9, ls="--", zorder=1,
            label=f"{number_es(round(bw_spec))} GB/s de la hoja de datos")
    phase_color = {"decode": STYLE["gpu-opt"]["color"], "prefill": PALETTE[0]}
    seen = set()
    labels = {("linear_warp_kernel", "decode"): ("linear, decode", (-6, 7), "right"),
              ("linear_tiled_kernel", "prefill"): ("linear (mosaicos), prefill", (-6, 8), "right"),
              ("attention_fused_kernel", "prefill"): ("atención fusionada, prefill", (8, -10), "left"),
              ("attention_fused_kernel", "decode"): ("atención, decode", (7, -3), "left"),
              ("layer_norm_block_kernel", "prefill"): ("LayerNorm, prefill", (7, -3), "left"),
              ("conv_window_kernel<4>", "prefill"): ("convolución, prefill", (-6, 6), "right"),
              ("matmul_naive_kernel", "prefill"): ("linear ingenuo, prefill", (7, -9), "left")}
    for r in read_csv(ncu_path):
        if r["model"] != "scale_1024x12" or float(r["flop"]) <= 0 or float(r["time_us_total"]) < 20:
            continue
        ai, g = float(r["arith_intensity_flop_per_byte"]), float(r["gflops"])
        opt = r["impl"] == "optimized"
        col = phase_color[r["phase"]]
        ax.plot([ai], [g], ls="none", marker="o" if opt else "s", ms=5.5 if opt else 5, color=col,
                mfc=col if opt else "white", mew=1.0, zorder=3)
        key = (r["kernel"], r["phase"])
        if key in labels and key not in seen:
            seen.add(key)
            text, off, ha = labels[key]
            ax.annotate(text, (ai, g), textcoords="offset points", xytext=off, ha=ha, fontsize=6.6)
    for lab, col, mk, mfc in [("decode, optimizado", phase_color["decode"], "o", None),
                              ("decode, ingenuo", phase_color["decode"], "s", "white"),
                              ("prefill, optimizado", phase_color["prefill"], "o", None),
                              ("prefill, ingenuo", phase_color["prefill"], "s", "white")]:
        ax.plot([], [], ls="none", marker=mk, color=col, mfc=mfc or col, label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 1000)
    ax.set_ylim(0.05, 40000)
    ax.set_xlabel("intensidad aritmética (FLOP por byte de DRAM)")
    ax.set_ylabel("GFLOP/s alcanzados")
    ax.legend(loc="upper left", fontsize=7)
    save(fig, "roofline")
    return True


def fig_gpu_busy():
    ns, ts, ncu = (RESULTS / "profiles" / f for f in ("nsys_summary.csv", "torch_gpu_summary.csv", "ncu_metrics.csv"))
    if not (ns.exists() and ts.exists() and ncu.exists()):
        return False
    nsys = {(r["profile"], r["item"]): r for r in read_csv(ns)}
    tgpu = {r["profile"]: r for r in read_csv(ts)}
    # Our GPU time per decode step: sum of the ncu durations of one decode step of the trained model (P71: nsys
    # in WSL2 does not record kernels); divided by the mean NVTX "decode" range of the same run.
    ours_kernel_ms = sum(float(r["time_us_total"]) for r in read_csv(ncu)
                         if r["config"] == "trained_opt" and r["phase"] == "decode") / 1000
    profiles = [("ours_b1", "nuestro motor, lote 1", "gpu-opt"),
                ("torch_eager_b1", "PyTorch eager, lote 1", "torch-gpu"),
                ("torch_compiled_b1", "PyTorch compilado, lote 1", "torch-compiled"),
                ("ours_b16", "nuestro servidor, 16 clientes", "gpu-opt"),
                ("torch_eager_b16", "PyTorch eager, lote 16", "torch-gpu"),
                ("torch_compiled_b16", "PyTorch compilado, lote 16", "torch-compiled")]
    step, launches, busy = [], [], []
    for p, _, _ in profiles:
        dec = nsys[(p, "range:decode")]
        step.append(float(dec["avg_ms"]))
        launches.append(float(nsys[(p, "cuda kernel launches (CPU side)")]["count"]) / float(dec["count"]))
        if p in tgpu:
            busy.append(float(tgpu[p]["gpu_busy_pct"]))
        elif p == "ours_b1":
            busy.append(100 * ours_kernel_ms / float(dec["avg_ms"]))
        else:
            busy.append(None)
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.6), sharey=True)
    ys = [5, 4, 3, 1.6, 0.6, -0.4]
    for ax, vals, title, fmtv in [(axes[0], step, "ms por paso de decode", lambda v: f"{v:.2f}".replace(".", ",")),
                                  (axes[1], launches, "lanzamientos por paso", lambda v: str(int(round(v)))),
                                  (axes[2], busy, "% del tiempo con la GPU ocupada", lambda v: number_es(round(v, 1)))]:
        top = max(v for v in vals if v is not None)
        for y, v, (_, _, impl) in zip(ys, vals, profiles):
            if v is None:
                ax.text(0.02 * top, y, "sin dato (P71)", va="center", fontsize=6.8, color="#555555")
                continue
            ax.barh(y, v, height=0.62, color=STYLE[impl]["color"], edgecolor="none")
            ax.text(v + 0.03 * top, y, fmtv(v), va="center", fontsize=6.8)
        ax.set_xlim(0, top * 1.3)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=8)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=7)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(number_es))
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([lab for _, lab, _ in profiles], fontsize=7)
    fig.tight_layout(w_pad=0.8)
    save(fig, "gpu_busy", ticks=False)
    return True


# ----------------------------------------------------------------------------------------------
# Charts added after the audit of the report against the brief (timelines, kernel families, decode variants,
# scoreboard) and with the second measurement session of D134 (model sizes on the GPU, tokenizer against the corpus
# size, distribution of the server latency).
# ----------------------------------------------------------------------------------------------
TIMELINES = ["ours_b1", "ours_b16", "torch_eager_b1", "torch_eager_b16", "torch_compiled_b1", "torch_compiled_b16"]


def fig_nsys_timelines():
    """The timelines are drawn by scripts/profile_nsys_report.py from the raw Nsight Systems captures, which are not
    in git (results/profiles/raw/); the report copies its PNGs, so it can be rebuilt without the captures."""
    ok = True
    FIG.mkdir(parents=True, exist_ok=True)
    for name in TIMELINES:
        src = RESULTS / "profiles" / f"timeline_{name}.png"
        if src.exists():
            shutil.copyfile(src, FIG / f"timeline_{name}.png")
        else:
            ok = False
    return ok


def scoreboard_ratios():
    """(label, ratio against Torch-GPU eager, ratio against Torch-compiled) per row of results/scoreboard.csv; above 1
    the engine is faster (tokens/s: ours / theirs; times: theirs / ours)."""
    out = []
    for r in scoreboard_rows():
        lab = re.sub(r"<[^>]+>", "", SCOREBOARD_LABELS.get((r["scenario"], r["case"]), r["case"]))
        ours, te, tcm = fnum(r, "ours_best"), fnum(r, "torch_gpu_eager"), fnum(r, "torch_compiled")
        if r["unit"] == "tokens/s":
            comp = ours / tcm if tcm else None
        else:
            comp = tcm / ours if tcm else None
        out.append((lab, fnum(r, "ratio_ours_faster_if_gt_1"), comp))
    return out


def fig_scoreboard_bars():
    data = scoreboard_ratios()
    if not data:
        return False
    fig, ax = new_axes(width=6.6, height=0.2 * len(data) + 0.8)
    ys = list(range(len(data)))[::-1]
    for y, (_, e, c) in zip(ys, data):
        col = STYLE["gpu-opt"]["color"] if e >= 1 else STYLE["torch-gpu"]["color"]
        ax.barh(y, e - 1, left=1, height=0.62, color=col, edgecolor="none")
        if c:
            ax.plot([c], [y], ls="none", marker="D", ms=4, mfc="white", mec=STYLE["torch-compiled"]["color"], mew=1.0)
        if e >= 1:
            ax.text(max(e, c or 0) * 1.12, y, ratio_es(e), va="center", ha="left", fontsize=6.8)
        else:
            ax.text(min(e, c or 1e9) / 1.12, y, ratio_es(e), va="center", ha="right", fontsize=6.8)
    ax.axvline(1, color="black", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.03, 60)
    ax.set_yticks(ys)
    ax.set_yticklabels([d[0] for d in data], fontsize=6.8)
    ax.set_ylim(-0.7, len(data) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("razón (mayor que 1: el motor propio es más rápido)")
    handles = [Rectangle((0, 0), 1, 1, color=STYLE["gpu-opt"]["color"]),
               Rectangle((0, 0), 1, 1, color=STYLE["torch-gpu"]["color"]),
               plt.Line2D([], [], ls="none", marker="D", ms=4, mfc="white", mec=STYLE["torch-compiled"]["color"])]
    ax.legend(handles, ["gana el motor propio (razón contra Torch-GPU eager)", "gana PyTorch eager",
                        "razón contra Torch-compiled"], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=6.8)
    save(fig, "scoreboard_bars")
    return True


def fig_decode_variants():
    seq, gpu = rows_of("ours/cpu_seq/all.csv"), rows_of("ours/gpu_engine/all.csv")
    if not seq or not gpu:
        return False
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.4))
    kv = [("cpu-seq", seq, "cpu-seq", "cpu-seq-nokv"), ("gpu-naive", gpu, "gpu-naive", "gpu-naive-nokv"),
          ("gpu-opt", gpu, "gpu-opt", "gpu-opt-nokv")]
    for ax, model, ctxs, title in [(axes[0][0], "trained", [32, 128, 256], "decode, entrenado: con y sin KV cache"),
                                   (axes[0][1], "scale_1024x12", [32, 128, 512, 2048], "decode, 1024 × 12: con y sin KV cache")]:
        for impl, rows, mode, mode_nokv in kv:
            withkv = {c: stat(rows, "decode", f"{model}: batch 1, context {c}", mode) for c in ctxs}
            nokv = {c: stat(rows, "decode-nokv", f"{model}: batch 1, context {c}", mode_nokv) for c in ctxs}
            draw_impl(ax, impl, {k: v for k, v in withkv.items() if v}, f"{STYLE[impl]['label']}, con caché", ls="-")
            draw_impl(ax, impl, {k: v for k, v in nokv.items() if v}, f"{STYLE[impl]['label']}, sin caché", ls="--",
                      mfc="white")
        log2_axis(ax, ctxs)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("contexto (tokens)")
    axes[0][0].set_ylabel("ms por token (lote 1)")
    axes[0][0].set_ylim(0.25, 3e4)  # room for the legend above the curves
    axes[0][0].legend(loc="upper left", fontsize=6.0, ncol=2, columnspacing=0.8)
    variants = [("", "sin ventana", dict(ls="-")), ("_w512", "ventana 512", dict(ls="--", mfc="white")),
                ("_w128", "ventana 128", dict(ls=":", mfc="white"))]
    for ax, kind, title in [(axes[1][0], "decode", "decode, 1024 × 12: con y sin ventana"),
                            (axes[1][1], "prefill", "prefill, 1024 × 12: con y sin ventana")]:
        sizes = [32, 128, 512, 2048]
        for impl, rows, mode in [("cpu-seq", seq, "cpu-seq"), ("gpu-opt", gpu, "gpu-opt")]:
            for suffix, vlab, extra in variants:
                pts = {}
                for n in sizes:
                    if kind == "decode":
                        v = stat(rows, "decode", f"scale_1024x12{suffix}: batch 1, context {n}", mode)
                    elif suffix == "" and n >= 512:
                        v = stat(rows, "S3", f"prompt {n}", mode)
                    else:
                        v = stat(rows, "prefill", f"scale_1024x12{suffix}: prompt {n}", mode)
                    if v:
                        pts[n] = v
                draw_impl(ax, impl, pts, f"{STYLE[impl]['label']}, {vlab}", **extra)
        log2_axis(ax, sizes)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("contexto (tokens)" if kind == "decode" else "tokens del prompt")
    axes[1][0].set_ylabel("ms por token (lote 1)")
    axes[1][1].set_ylabel("ms hasta el primer token")
    axes[1][0].legend(loc="center left", fontsize=6.2)
    fig.tight_layout(h_pad=1.6, w_pad=1.4)
    save(fig, "decode_variants")
    return True


FAMILY_LABELS = {"layer_norm": "LayerNorm", "conv": "convolución (prefill)", "conv_decode": "convolución (decode)",
                 "gelu": "GELU", "residual_add": "suma residual", "embedding": "embedding", "unembed": "unembed"}
FAMILY_RE = re.compile(r"(embedding|layer_norm|conv_decode|conv|gelu|residual_add|unembed) (?:rows|batch) (\d+), "
                       r"(?:d_model|in) (\d+)")


def kernel_families():
    """{(family, width): {size: {mode: (median, min, max)}}} from results/ours/gpu_engine/kernels.csv."""
    out = defaultdict(lambda: defaultdict(dict))
    for r in rows_of("ours/gpu_engine/kernels.csv"):
        m = FAMILY_RE.match(r["case"])
        if m:
            out[(m.group(1), int(m.group(3)))][int(m.group(2))][r["mode"]] = (
                float(r["median"]), float(r["min"]), float(r["max"]), r["case"])
    return out


def crossover(by_size, mode, ref="cpu-seq"):
    """Smallest size from which `mode` beats `ref` at that size and at every larger size measured (E62); None if never."""
    sizes = sorted(by_size)
    wins = [by_size[n][mode][0] < by_size[n][ref][0] for n in sizes]
    for i, n in enumerate(sizes):
        if all(wins[i:]):
            return n
    return None


FAMILY_PANELS = [("layer_norm", 1024, "LayerNorm (1024)", "filas"),
                 ("conv", 1024, "convolución, prefill (1024)", "filas (tokens)"),
                 ("conv_decode", 1024, "convolución, decode (1024)", "solicitudes del lote"),
                 ("gelu", 4096, "GELU (4096 columnas)", "filas"),
                 ("residual_add", 1024, "suma residual (1024)", "filas"),
                 ("embedding", 1024, "embedding (1024)", "filas (tokens)"),
                 ("unembed", 1024, "unembed (1024 → 1024)", "filas")]


def fig_kernel_families():
    fam = kernel_families()
    mt = rows_of("ours/gpu_engine/kernels_cpu_mt.csv")
    if not fam:
        return False
    fig, axes = plt.subplots(2, 4, figsize=(6.8, 4.4))
    flat = [a for row in axes for a in row]
    for ax, (f, w, title, xlabel) in zip(flat, FAMILY_PANELS):
        data = fam[(f, w)]
        sizes = sorted(data)
        curves = [("cpu-seq", "cpu-seq", "CPU-seq (= CPU-mt)", {}),
                  ("gpu-naive", "gpu-naive-kernel", "GPU-naive, kernel", {}),
                  ("gpu-opt", "gpu-opt-kernel", "GPU-opt, kernel", {}),
                  ("gpu-opt", "gpu-opt-e2e", "GPU-opt, con copias", dict(ls="--", mfc="white"))]
        for impl, mode, lab, extra in curves:
            pts = {n: data[n][mode][:3] for n in sizes if mode in data[n] and data[n][mode][0] > 0}
            draw_impl(ax, impl, pts, lab, **extra)
        if f == "unembed":
            pts = {}
            for n in sizes:
                b = best_stat(mt, "kernel", data[n]["cpu-seq"][3])
                if b:
                    pts[n] = b[0]
            draw_impl(ax, "cpu-mt", pts, "CPU-mt, mejor nº\nde hilos (unembed)")
        log2_axis(ax, sizes)
        ax.set_xticklabels(["" if n == 512 and len(sizes) > 3 else str(n) for n in sizes])
        ax.set_yscale("log")
        ax.set_title(title, fontsize=6.8)
        ax.set_xlabel(xlabel, fontsize=6.6)
        ax.tick_params(labelsize=6.0)
    flat[0].set_ylabel("ms (mediana)")
    flat[4].set_ylabel("ms (mediana)")
    flat[7].axis("off")
    handles, labels = [], []
    for ax in flat[:7]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    flat[7].legend(handles, labels, loc="center left", bbox_to_anchor=(-0.05, 0.5), fontsize=6.2)
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    save(fig, "kernel_families")
    return True


SCALE_CFGS = [("512x6", 512, 6), ("512x12", 512, 12), ("768x6", 768, 6), ("1024x6", 1024, 6), ("768x12", 768, 12),
              ("1024x12", 1024, 12)]  # in order of parameters


def scale_params(d, layers, vocab=1024, context=2048, conv=4):
    """Parameters of a scaling configuration, counted as in gen_weights_table (D16, D20)."""
    per_layer = 6 * d + d * conv + d + 3 * d * d + 3 * d + d * d + d + 4 * d * d + 4 * d + 4 * d * d + d
    return vocab * d + context * d + layers * per_layer + 2 * d


def scale_data():
    seq, mt, gpu, tc = (rows_of("ours/cpu_seq/all.csv"), rows_of("ours/cpu_mt/all.csv"), rows_of("ours/gpu_engine/all.csv"),
                        rows_of("torch/cuda.csv"))
    out = {}
    for cfg, d, layers in SCALE_CFGS:
        m = f"scale_{cfg}"
        e = dict(params=scale_params(d, layers), random_cache=False)
        if cfg == "1024x12":
            t, pre_sc, pre_case, tp = tc, "S3", "prompt 2048", ""
            e["mt_pre"] = best_stat(mt, "S3", "prompt 2048")
            e["mt_dec"] = best_stat(mt, "decode", f"{m}: batch 1, context 2048")
        else:
            t, pre_sc, pre_case, tp = rows_of(f"torch/scale_{cfg}_cuda.csv"), "prefill", f"{m}: prompt 2048", f"{m}: "
        if not t:
            return None
        for impl, rows, mode in [("seq", seq, "cpu-seq"), ("naive", gpu, "gpu-naive"), ("opt", gpu, "gpu-opt")]:
            e[f"{impl}_pre"] = stat(rows, pre_sc, pre_case, mode)
            e[f"{impl}_dec"] = stat(rows, "decode", f"{m}: batch 1, context 2048", mode)
        e["opt_p32"] = stat(gpu, "prefill", f"{m}: prompt 32", "gpu-opt")
        e["opt_b64"] = stat(gpu, "batch", f"{m}: batch 64, context 128", "gpu-opt", "tokens/s")
        b16 = [r["case"] for r in t if r["scenario"] == "S2" and "batch 16" in r["case"]]
        e["random_cache"] = bool(b16) and "random" in b16[0]
        for mode in ("eager", "compiled"):
            e[f"{mode}_pre"] = stat(t, "S3", f"{tp}prompt 2048", mode)
            e[f"{mode}_p32"] = stat(t, "S3", f"{tp}prompt 32", mode)
            e[f"{mode}_dec"] = stat(t, "S2", f"{tp}batch 1, context 2048", mode)
            e[f"{mode}_b16"] = stat(t, "S2", b16[0], mode) if b16 else None
        out[cfg] = e
    return out


def scale_label(cfg, params):
    return f"{cfg.replace('x', '×')}\n{number_es(round(params / 1e6, 1))} M"


def fig_scale_models():
    data = scale_data()
    if not data:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    cfgs = [c for c, _, _ in SCALE_CFGS]
    xs = {c: i for i, c in enumerate(cfgs)}
    for ax, key, title, ylabel in [(axes[0], "pre", "prefill de 2048 tokens", "ms hasta el primer token"),
                                   (axes[1], "dec", "decode, lote 1, contexto 2048", "ms por token")]:
        for impl, k, lab in [("cpu-seq", "seq", "CPU-seq"), ("gpu-naive", "naive", "GPU-naive"), ("gpu-opt", "opt", "GPU-opt"),
                             ("torch-gpu", "eager", "Torch-GPU (eager)"), ("torch-compiled", "compiled", "Torch-compiled")]:
            pts = {xs[c]: data[c][f"{k}_{key}"] for c in cfgs if data[c].get(f"{k}_{key}")}
            draw_impl(ax, impl, pts, lab)
        mt = data["1024x12"].get(f"mt_{key}")
        if mt:
            draw_impl(ax, "cpu-mt", {xs["1024x12"]: mt[0]}, "CPU-mt, mejor nº de hilos (sólo 1024 × 12)")
        ax.set_yscale("log")
        ax.set_xticks(range(len(cfgs)))
        ax.set_xticklabels([scale_label(c, data[c]["params"]) for c in cfgs], fontsize=6.0)
        ax.set_xlim(-0.4, len(cfgs) - 0.6)
        ax.set_title(title, fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("configuración (d_model × capas) y parámetros", fontsize=7.5)
    fig.tight_layout(w_pad=1.5)
    legend_below(fig, axes, ncol=3)
    save(fig, "scale_models")
    return True


def corpus_sizes():
    """Byte size of each corpus prefix of E65, read from the log of the sweep (the case names carry 0.3 ... 3.9 MB)."""
    log = RESULTS / "ours" / "gpu_tokenizer" / "corpus_sweep.log"
    if not log.exists():
        return {}
    sizes = [int(b) for b in re.findall(r"corpus_\S+\.txt (\d+) bytes", log.read_text(encoding="utf-8"))]
    return dict(zip(["0.3", "0.5", "1.0", "2.1", "3.9"], sorted(sizes)))


def tokenizer_sweep():
    """{job: {impl label: {bytes: (median, min, max)}}} for training 768 merges and encoding (ms), E65."""
    gt, mt = rows_of("ours/gpu_tokenizer/corpus_sweep.csv"), rows_of("ours/cpu_mt/tokenizer_corpus_sweep.csv")
    sizes = corpus_sizes()
    if not gt or not mt or not sizes:
        return None
    out = {"train": defaultdict(dict), "encode": defaultdict(dict)}
    for label, nbytes in sizes.items():
        for job, sc, case, unit in [("train", "S6", f"BPE training, 768 merges (vocab 1024), {label} MB", None),
                                    ("encode", "tokenizer", f"BPE encoding, {label} MB, 768 merges", "ms")]:
            for key, rows, mode in [("cpu-seq", mt, "cpu-seq"), ("gpu-naive", gt, "gpu-naive"), ("gpu-opt", gt, "gpu-opt"),
                                    ("hf", gt, "hf-bytelevel-regex")]:
                v = stat(rows, sc, case, mode, unit)
                if v:
                    out[job][key][nbytes] = v
            b = best_stat(mt, sc, case, unit)
            if b:
                out[job]["cpu-mt"][nbytes] = b[0]
                out[job].setdefault("cpu-mt-threads", {})[nbytes] = b[1]
    return out


def fig_tokenizer_corpus():
    data = tokenizer_sweep()
    if not data:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    for ax, job, title, ylabel in [(axes[0], "train", "entrenar 768 fusiones", "ms de entrenamiento"),
                                   (axes[1], "encode", "codificar con 768 fusiones", "ms de codificación")]:
        for impl, lab in [("cpu-seq", "CPU-seq"), ("cpu-mt", "CPU-mt (el mejor de 4 y 6 hilos)"), ("gpu-naive", "GPU-naive"),
                          ("gpu-opt", "GPU-opt (con copias)"), ("hf", "Hugging Face (CPU)")]:
            draw_impl(ax, impl, data[job].get(impl, {}), lab)
        xs = sorted(data[job]["cpu-seq"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([number_es(round(x / 1e6, 2)) for x in xs], fontsize=7)
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlabel("tamaño del corpus (MB)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8.5)
    fig.tight_layout(w_pad=1.5)
    legend_below(fig, axes, ncol=3)
    save(fig, "tokenizer_corpus")
    return True


SERVER_LATENCY_FILES = [("gpu", "gpu-opt", "GPU-opt"), ("cpu_mt", "cpu-mt", "CPU-mt, 8 hilos entre peticiones")]


def latency_rows():
    out = []
    for f, impl, lab in SERVER_LATENCY_FILES:
        rs = rows_of(f"ours/server/latencies_{f}.csv")
        for c in ["1", "4", "16"]:
            sel = [r for r in rs if r["clients"] == c]
            if sel:
                out.append((impl, lab, int(c), sel))
    return out


def fig_server_latency():
    data = latency_rows()
    if not data:
        return False
    fig, ax = new_axes(width=6.4, height=2.8)
    ls = {1: "-", 4: "--", 16: ":"}
    for impl, lab, c, sel in data:
        x = np.sort([float(r["total_ms"]) for r in sel])
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", color=STYLE[impl]["color"], ls=ls[c], lw=1.5,
                label=f"{lab}, {c} cliente{'s' if c > 1 else ''}")
    ax.set_xscale("log")
    ax.set_xlim(10, 320)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("latencia por petición, de submit a la promesa cumplida (ms)")
    ax.set_ylabel("fracción de las peticiones")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    save(fig, "server_latency")
    return True


FIGURES = [
    fig_diag_architecture, fig_diag_kv_layout, fig_diag_request_timeline,
    fig_loss_1500, fig_loss_sweep,
    fig_e2_torch_threads, fig_e3_threads, fig_e4_pair_counting, fig_e6_strips, fig_e11_sampling_steps,
    fig_e12_sampling_crossover, fig_e13_topk, fig_e15_linear_crossover, fig_e16_linear_dispatch,
    fig_e17_attention_window, fig_e19_batch_trained, fig_e25_gpu_bpe_phases, fig_e28_bpe_training,
    fig_e29_bpe_encoding, fig_e35_metrics, fig_e36_concurrency, fig_e37_batching,
    fig_prefill_final, fig_decode_final, fig_threads_final, fig_batching_final, fig_server_final,
    fig_tokenizer_final, fig_attention_final, fig_sampling_final, fig_kernel_crossover_mt, fig_roofline,
    fig_gpu_busy, fig_nsys_timelines, fig_scoreboard_bars, fig_decode_variants, fig_kernel_families, fig_scale_models,
    fig_tokenizer_corpus, fig_server_latency,
]

# ----------------------------------------------------------------------------------------------
# Generated HTML blocks ({{gen NAME}}).
# ----------------------------------------------------------------------------------------------


def html_table(header, rows, cls="", num_cols=()):
    out = [f'<table class="{cls}">', "<thead><tr>"]
    out += [f"<th>{h}</th>" for h in header]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>" + "".join(
            f'<td class="num">{c}</td>' if i in num_cols else f"<td>{c}</td>" for i, c in enumerate(r)) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"{m.replace('.', ',')}·10<sup>{int(e)}</sup>"


def parse_engine_vs_torch():
    path = DATA / "cpu_engine_vs_pytorch.txt"
    if not path.exists():
        return []
    blocks, cur = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"export/(\S+) \((.*)\)$", line)
        if m:
            cur = dict(model=m.group(1), config=m.group(2), rows=[])
            blocks.append(cur)
            continue
        m = re.match(r"\s+(\d+)\s+(\S+)\s+(\S+)\s+(\d+)\s+(\S+)$", line)
        if m and cur is not None:
            cur["rows"].append(dict(prompt=int(m.group(1)), abs=float(m.group(2)), rel=float(m.group(3)),
                                    greedy=int(m.group(4)), match=m.group(5)))
    return blocks


def spanish_config(text):
    for en, es in (("d_model ", "d<sub>model</sub> "), (" layers", " capas"), (" heads", " cabezas"),
                   ("context ", "contexto "), ("window 0", "sin ventana"), ("window ", "ventana ")):
        text = text.replace(en, es)
    return text


def gen_error_summary():
    blocks = parse_engine_vs_torch()
    if not blocks:
        return "<p>PENDIENTE: ejecutar report/collect.sh.</p>"
    rows = []
    for b in blocks:
        rows.append([f"<code>{b['model']}</code>", spanish_config(b["config"]),
                     ", ".join(str(r["prompt"]) for r in b["rows"]),
                     sci(max(r["abs"] for r in b["rows"])), sci(max(r["rel"] for r in b["rows"])),
                     f"{sum(r['match'] == 'identical' for r in b['rows'])} de {len(b['rows'])}"])
    return html_table(["Modelo", "Configuración", "Largos de prompt", "Error abs. máx.", "Error rel. máx.",
                       "Greedy idéntico"], rows, "small", num_cols=(3, 4))


def gen_error_trained():
    blocks = [b for b in parse_engine_vs_torch() if b["model"] == "trained"]
    if not blocks:
        return "<p>PENDIENTE: ejecutar report/collect.sh.</p>"
    rows = [[r["prompt"], sci(r["abs"]), sci(r["rel"]), r["greedy"],
             "idénticos" if r["match"] == "identical" else r["match"]] for r in blocks[0]["rows"]]
    return html_table(["Tokens del prompt", "Error abs. máx. de los logits", "Error rel. máx.",
                       "Tokens greedy comparados", "Resultado"], rows, "small", num_cols=(0, 1, 2, 3))


TEST_DESCRIPTIONS = {
    "test_build_smoke.cpp": "El marco de pruebas propio (D8): cuenta las comprobaciones y un NaN nunca pasa EXPECT_NEAR.",
    "test_bench_common.cpp": "Método de medición de D25 y formato CSV de D26 y D29: mediana, mínimo, máximo, calentamiento sin cronometrar, número de corridas.",
    "test_bpe_tokenizer.cpp": "Tokenizador secuencial: conteo con solapamiento (D9), desempate por par menor (D10), fusión sin solapamiento (D11), parada (D5), ida y vuelta UTF-8, archivos (D12) y límites de P9.",
    "test_bpe_tokenizer_mt.cpp": "Tokenizador CPU-mt (D31 a D36): mismas fusiones y tokens que el secuencial con cualquier pool; secuencias exhaustivas binarias y ternarias en los bordes de franja; corpus real.",
    "test_weights.cpp": "Lectura de weights.bin (D16): posición de cada tensor, magia, versión, tamaño exacto, configuraciones que desbordan (P7).",
    "test_cpu_ops.cpp": "Cada operación de cpu_ops con números calculados a mano: LayerNorm, linear, convolución con historia, GELU exacta, atención con ventana, escala y puntajes extremos (D13, P8).",
    "test_cpu_ops_mt.cpp": "Operaciones _parallel idénticas bit a bit a las secuenciales con 1 a 16 hilos (D27, D30).",
    "test_cpu_engine.cpp": "Motor CPU: prefill + decode = forward sin caché, ventana, reinicio de caché (P5), memoria de la KV cache (D15), CPU-mt idéntico, y la comparación con PyTorch en seis modelos exportados (D14).",
    "test_sampling.cpp": "Muestreo en CPU (D21 a D24, D40, D42): softmax estable, orden estable, top-k, top-p como bench_torch.py, sorteo, casos límite, semillas y lotes.",
    "test_thread_pool.cpp": "ThreadPool y parallelFor (D27, D28): cada índice una vez, franjas mínimas, excepciones relanzadas tras terminar todas las franjas.",
    "test_server.cpp": "Servidor (D90 a D98): una respuesta por petición con 16 clientes, mismos tokens que el motor solo con cualquier lote, rechazos, cola llena, apagado Drain y Cancel, un solo hilo llama al backend, métricas.",
    "test_server_gpu.cpp": "GpuBackend (D100): mismos tokens greedy que la CPU, reproducible e independiente del lote; error claro sin CUDA.",
    "test_cuda_compat_smoke.cu": "La emulación de cuda_compat.h compila y ejecuta un kernel sin GPU (P1).",
    "test_gpu_ops.cu": "Cada kernel del motor, ingenuo y optimizado, contra su función de CPU con la tolerancia de D52; epílogos fusionados; atención con más de un trozo de claves (P33).",
    "test_gpu_engine.cu": "Motor GPU contra CpuEngine: prefill y decode, ventana, lote con huecos distintos, 50 tokens greedy con la regla de casi empates (D53), memoria del pool (D55).",
    "test_gpu_sampling.cu": "Cada kernel de muestreo contra la CPU con las tolerancias de D44; mismos tokens con el mismo u (D43); barrido aleatorio de E10.",
    "test_gpu_bpe.cu": "Tokenizador en la GPU (D70 a D76): escaneos, conteo con tabla hash desbordada, mejor par con empates, fusión con corridas (D73) y el corpus entero con 256, 512 y 768 fusiones.",
}


def gen_test_inventory():
    tests_dir = REPO / "tests"
    rows, total = [], 0
    for path in sorted(tests_dir.glob("test_*.c*")):
        if path.suffix not in (".cpp", ".cu"):
            continue
        n = len(re.findall(r"^\s*TEST\(", path.read_text(encoding="utf-8", errors="replace"), re.M))
        total += n
        rows.append([f"<code>{path.name}</code>", n, TEST_DESCRIPTIONS.get(path.name, "(sin descripción)")])
    apps = tests_dir / "apps_error_paths.sh"
    if apps.exists():
        n = len(re.findall(r"^\s*expect ", apps.read_text(encoding="utf-8"), re.M))
        rows.append(["<code>apps_error_paths.sh</code>", n,
                     "Casos de línea de comandos de generate, train_tokenizer, server_demo y bench_tokenizer: códigos de salida 1 y 2 y mensajes (P10, P34)."])
    rows.append(["<strong>Total de TEST(...)</strong>", f"<strong>{total}</strong>", "sin contar los casos de apps_error_paths.sh"])
    return html_table(["Programa", "Pruebas", "Qué demuestra"], rows, "small inventory", num_cols=(1,))


def gen_weights_table():
    cfg_path = RESULTS / "training" / "config_steps1500.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else dict(vocab_size=1024, d_model=256, n_layers=6,
                                                                       context=256, conv_width=4)
    V, D, L, N, W = cfg["vocab_size"], cfg["d_model"], cfg["n_layers"], cfg["context"], cfg["conv_width"]
    per_layer = [("ln1, ln2, ln3 (peso y sesgo)", f"6 × [{D}]", 6 * D),
                 ("conv (filtro y sesgo)", f"[{D}, {W}] + [{D}]", D * W + D),
                 ("qkv", f"[{3 * D}, {D}] + [{3 * D}]", 3 * D * D + 3 * D),
                 ("proj", f"[{D}, {D}] + [{D}]", D * D + D),
                 ("fc1", f"[{4 * D}, {D}] + [{4 * D}]", 4 * D * D + 4 * D),
                 ("fc2", f"[{D}, {4 * D}] + [{D}]", 4 * D * D + D)]
    rows = [["tok_emb (también el un-embedding)", f"[{V}, {D}]", f"{V * D:,}".replace(",", ".")],
            ["pos_emb", f"[{N}, {D}]", f"{N * D:,}".replace(",", ".")]]
    layer_total = sum(p[2] for p in per_layer)
    for name, shape, n in per_layer:
        rows.append([f"por capa: {name}", shape, f"{n:,}".replace(",", ".")])
    rows.append([f"{L} capas", "", f"{L * layer_total:,}".replace(",", ".")])
    rows.append(["ln_f", f"2 × [{D}]", f"{2 * D:,}".replace(",", ".")])
    total = V * D + N * D + L * layer_total + 2 * D
    rows.append(["<strong>total</strong>", "", f"<strong>{total:,}</strong>".replace(",", ".")
                 + f" ({total * 4 / 2**20:.2f} MiB en FP32)".replace(".", ",")])
    return html_table(["Tensor", "Forma", "Parámetros"], rows, "small", num_cols=(2,))


def gen_samples():
    path = DATA / "samples.txt"
    if not path.exists():
        return "<p>PENDIENTE: ejecutar report/collect.sh.</p>"
    out = []
    for block in path.read_text(encoding="utf-8").split("\n$ ")[0:]:
        block = block.lstrip("$ ").strip("\n")
        if not block:
            continue
        lines = block.split("\n")
        cmd = lines[0]
        try:
            meta_start = next(i for i, l in enumerate(lines) if l.startswith("prompt tokens:"))
        except StopIteration:
            continue
        text = "\n".join(lines[1:meta_start]).strip()
        meta = {l.split(":", 1)[0].strip(): l.split(":", 1)[1].strip() for l in lines[meta_start:] if ":" in l}
        out.append('<div class="sample">')
        out.append(f'<pre class="cmd">$ {html.escape(cmd)}</pre>')
        out.append(f'<p class="sample-text">{html.escape(text).replace(chr(10), " / ")}</p>')
        out.append(f'<p class="sample-meta">muestreo: {html.escape(meta.get("sampling", ""))}; '
                   f'tokens del prompt: {meta.get("prompt tokens", "")}; decode: {html.escape(meta.get("decode", ""))}</p>')
        out.append("</div>")
    env = DATA / "collect_environment.txt"
    if env.exists():
        e = dict(l.split(": ", 1) for l in env.read_text().splitlines() if ": " in l)
        out.append(f'<p class="note">Generado el {e.get("date", "")[:10]} con <code>report/collect.sh</code> '
                   f'(build-rep, Release, sin CUDA; carga media al terminar: {e.get("loadavg at the end", "")}). '
                   'Los tiempos de cada línea no son mediciones del informe: la máquina no estaba ociosa.</p>')
    return "\n".join(out)


def num_es(x, sig=3, trim=False):
    """Number in Spanish notation for the tables: 3 significant digits under 100, integers above, a dot
    every three digits from 10.000 (four-digit numbers are not grouped)."""
    if x is None:
        return "—"
    if abs(x) >= 100:
        s = f"{x:.0f}"
        if abs(x) >= 10000:
            s = f"{x:,.0f}".replace(",", ".")
        return s
    s = (f"{x:.{sig}g}" if trim else f"{x:#.{sig}g}").rstrip(".")
    return s.replace(".", ",")


def ratio_es(x):
    if x is None:
        return "—"
    return (f"{x:.2f}" if x < 1 else f"{x:.1f}").replace(".", ",")


SCOREBOARD_LABELS = {
    ("S1", "batch 1, context 32"): "S1 decode, entrenado, contexto 32",
    ("S1", "batch 1, context 256"): "S1 decode, entrenado, contexto 256",
    ("S2", "batch 1, context 2048"): "S2 decode, 1024 × 12, lote 1, contexto 2048",
    ("S2", "batch 16, context 2048"): "S2 decode, 1024 × 12, lote 16, contexto 2048",
    ("S3", "prompt 512"): "S3 prefill, 1024 × 12, 512 tokens",
    ("S3", "prompt 2048"): "S3 prefill, 1024 × 12, 2048 tokens",
    ("S4", "N 512, full causal"): "S4 atención causal, N = 512",
    ("S4", "N 1024, full causal"): "S4 atención causal, N = 1024",
    ("S4", "N 2048, full causal"): "S4 atención causal, N = 2048",
    ("S4", "N 512, window 128"): "S4 atención, ventana 128, N = 512",
    ("S4", "N 1024, window 128"): "S4 atención, ventana 128, N = 1024",
    ("S4", "N 2048, window 128"): "S4 atención, ventana 128, N = 2048",
    ("S5", "top-p 0.9, vocab 1024, batch 1"): "S5 top-p 0,9, V = 1024, lote 1",
    ("S5", "top-p 0.9, vocab 1024, batch 64"): "S5 top-p 0,9, V = 1024, lote 64",
    ("S6", "BPE training, 768 merges (vocab 1024), 3.9 MB"): "S6 entrenar 768 fusiones (referencia: Hugging Face, CPU)",
    ("S7", "16 clients, matched workload (prompt 8, 32 new tokens)"): "S7 servidor, 16 clientes, carga igualada",
    ("S7", "16 clients, bench_torch.py workload (prompt 64, 64 new tokens)"): "S7 servidor, 16 clientes, carga de <code>bench_torch.py</code>",
}
UNIT_ES = {"ms/token": "ms/token", "ms/step (16 tokens)": "ms/paso", "ms to first token": "ms", "ms": "ms",
           "tokens/s": "tokens/s"}
IMPL_ES = {"gpu-opt": "GPU-opt", "gpu-naive": "GPU-naive", "cpu-seq": "CPU-seq", "cpu-mt": "CPU-mt"}


def scoreboard_rows():
    path = RESULTS / "scoreboard.csv"
    if not path.exists():
        return []
    rows = read_csv(path)
    order = {k: i for i, k in enumerate(SCOREBOARD_LABELS)}
    return sorted(rows, key=lambda r: order.get((r["scenario"], r["case"]), 99))


def fnum(r, col):
    v = r.get(col, "")
    return float(v) if v not in ("", None) else None


def gen_scoreboard():
    rows = scoreboard_rows()
    if not rows:
        return "<p>Falta <code>results/scoreboard.csv</code>.</p>"
    out = []
    for r in rows:
        impl = IMPL_ES.get(r["ours_best_impl"], r["ours_best_impl"])
        if r["scenario"] in ("S4", "S5"):
            impl += ", kernel"
        torch_gpu = num_es(fnum(r, "torch_gpu_eager"))
        if r["scenario"] == "S6":
            torch_gpu += " (HF)"
        out.append([SCOREBOARD_LABELS.get((r["scenario"], r["case"]), r["case"]), UNIT_ES.get(r["unit"], r["unit"]),
                    f"{num_es(fnum(r, 'ours_best'))} ({impl})", torch_gpu, num_es(fnum(r, "torch_compiled")),
                    ratio_es(fnum(r, "ratio_ours_faster_if_gt_1"))])
    return html_table(["Escenario", "Unidad", "Nuestro mejor", "Torch-GPU eager", "Torch-compiled", "Razón"], out,
                      "small scoreboard", num_cols=(3, 4, 5))


def gen_main_table():
    rows = {(r["scenario"], r["case"]): r for r in scoreboard_rows()}
    if not rows:
        return "<p>Falta <code>results/scoreboard.csv</code>.</p>"
    keys = [("S1", "batch 1, context 32"), ("S1", "batch 1, context 256"), ("S2", "batch 1, context 2048"),
            ("S3", "prompt 512"), ("S3", "prompt 2048"), ("S6", "BPE training, 768 merges (vocab 1024), 3.9 MB"),
            ("S7", "16 clients, bench_torch.py workload (prompt 64, 64 new tokens)")]
    out = []
    for k in keys:
        r = rows.get(k)
        if r is None:
            continue
        mt = num_es(fnum(r, "ours_cpu_mt_best"))
        m = re.search(r"cpu-mt = (\d+) threads", r["note"])
        if m and mt != "—":
            mt += f" ({m.group(1)})"
        tc = num_es(fnum(r, "torch_cpu"))
        if r.get("torch_cpu_threads") and tc != "—":
            tc += f" ({r['torch_cpu_threads']})"
        tg = num_es(fnum(r, "torch_gpu_eager"))
        if r["scenario"] == "S6":
            tc, tg = f"{tg} (HF)", "—"
        out.append([SCOREBOARD_LABELS[k].replace(", carga de <code>bench_torch.py</code>", ""),
                    UNIT_ES.get(r["unit"], r["unit"]), num_es(fnum(r, "ours_cpu_seq")), mt,
                    num_es(fnum(r, "ours_gpu_naive")), num_es(fnum(r, "ours_gpu_opt")), tc, tg])
    return html_table(["Escenario", "Unidad", "CPU-seq", "CPU-mt (hilos)", "GPU-naive", "GPU-opt", "Torch-CPU (hilos)",
                       "Torch-GPU"], out, "small", num_cols=(2, 3, 4, 5, 6, 7))


def parse_demo(path):
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    m = re.search(r"a request\s+tokenize ([\d.]+) ms \+ queue ([\d.]+) ms \+ prefill ([\d.]+) ms \+ decode ([\d.]+) ms "
                  r"\+ wake-up ([\d.]+) ms", text)
    req = re.search(r"requests\s+(\d+) answered", text)
    tok = re.search(r"generated \(([\d.]+) per second\)", text)
    lat = re.search(r"latency\s+p50 ([\d.]+) ms, p95 ([\d.]+) ms, mean ([\d.]+) ms", text)
    if not (m and req and tok and lat):
        return None
    return dict(parts=[float(x) for x in m.groups()], raw=list(m.groups()), requests=int(req.group(1)), tps=float(tok.group(1)),
                p50=float(lat.group(1)), p95=float(lat.group(2)), mean=float(lat.group(3)))


def gen_request_breakdown():
    demos = [("GPU-opt", parse_demo(RESULTS / "ours" / "server" / "demo_gpu.log")),
             ("CPU-mt, 8 hilos entre peticiones", parse_demo(RESULTS / "ours" / "server" / "demo_cpu_mt.log"))]
    demos = [(n, d) for n, d in demos if d]
    if not demos:
        return "<p>Faltan los registros de <code>server_demo</code>.</p>"
    names = ["tokenizar y validar (hilo del cliente)", "esperar en la cola", "prefill", "decode (primer a último token)",
             "despertar al cliente (<code>finishedAt</code> a <code>get()</code>)"]
    out = []
    for i, name in enumerate(names):
        row = [name]
        for _, d in demos:
            total = sum(d["parts"])
            row.append(f"{d['raw'][i].replace('.', ',')} ({num_es(100 * d['parts'][i] / total, 2, trim=True)} %)")
        out.append(row)
    out.append(["<strong>suma de los tramos</strong>"] + [f"<strong>{num_es(sum(d['parts']))}</strong>" for _, d in demos])
    out.append(["latencia p50 / p95 (ms)"] + [f"{num_es(d['p50'])} / {num_es(d['p95'])}" for _, d in demos])
    out.append(["peticiones en 60 s; tokens/s"] + [f"{num_es(d['requests'])}; {num_es(d['tps'])}" for _, d in demos])
    return html_table(["Tramo (media por petición, ms)"] + [n for n, _ in demos], out, "small", num_cols=(1, 2))


def pct_es(x, decimals=1):
    return f"{x:.{decimals}f}".replace(".", ",")


NSYS_PROFILES = [("ours_b1", "nuestro motor, 1 solicitud"), ("ours_b16", "nuestro servidor, 16 clientes"),
                 ("torch_eager_b1", "PyTorch eager, lote 1"), ("torch_eager_b16", "PyTorch eager, lote 16"),
                 ("torch_compiled_b1", "PyTorch compilado, lote 1"), ("torch_compiled_b16", "PyTorch compilado, lote 16")]


def gen_nsys_shares():
    ns_path, ts_path = RESULTS / "profiles" / "nsys_summary.csv", RESULTS / "profiles" / "torch_gpu_summary.csv"
    if not ns_path.exists() or not ts_path.exists():
        return "<p>Faltan los resúmenes de <code>results/profiles/</code>.</p>"
    nsys = {(r["profile"], r["item"]): r for r in read_csv(ns_path)}
    tgpu = {r["profile"]: r for r in read_csv(ts_path)}
    ncu = read_csv(RESULTS / "profiles" / "ncu_metrics.csv")
    ours_kernel_ms = sum(float(r["time_us_total"]) for r in ncu if r["config"] == "trained_opt" and r["phase"] == "decode") / 1000
    out = []
    for p, lab in NSYS_PROFILES:
        def pct(item):
            return pct_es(float(nsys[(p, item)]["pct_of_window"]))
        win = float(nsys[(p, "window (first prefill start to last decode/sample end)")]["total_ms"])
        dec = float(nsys[(p, "range:decode")]["avg_ms"])
        if p in tgpu:
            t = tgpu[p]
            w = float(t["window_ms"])
            k = 100 * float(t["kernel_busy_ms"]) / w
            c = 100 * (float(t["kernel_plus_copy_busy_ms"]) - float(t["kernel_busy_ms"])) / w
            gpu = [pct_es(k), pct_es(c, 2), pct_es(float(t["gpu_idle_pct"]))]
        elif p == "ours_b1":
            busy = 100 * ours_kernel_ms / dec
            gpu = [f"{pct_es(busy)}*", "—", f"{pct_es(100 - busy)}*"]
        else:
            gpu = ["—", "—", "—"]
        out.append([lab, num_es(win), num_es(dec), pct("cuda kernel launches (CPU side)"), pct("cuda memcpy calls (CPU side)"),
                    pct("cuda synchronize calls (CPU side)")] + gpu)
    return html_table(["Captura", "Ventana (ms)", "Paso de decode (ms)", "CPU: lanzar (%)", "CPU: copias (%)",
                       "CPU: esperar (%)", "GPU: kernels (%)", "GPU: copias (%)", "GPU ociosa (%)"], out, "small wide",
                      num_cols=(1, 2, 3, 4, 5, 6, 7, 8))


def gen_family_crossover():
    fam = kernel_families()
    if not fam:
        return "<p>Falta <code>results/ours/gpu_engine/kernels.csv</code>.</p>"
    order = ["embedding", "layer_norm", "conv", "conv_decode", "gelu", "residual_add", "unembed"]
    out = []
    for f in order:
        for (ff, w) in sorted(k for k in fam if k[0] == f):
            data = fam[(ff, w)]
            sizes = sorted(data)
            shape = {"gelu": f"{w} columnas", "unembed": f"d<sub>model</sub> {w}, V = 1024"}.get(f, f"d<sub>model</sub> {w}")
            big = sizes[-1]
            def cx(mode):
                c = crossover(data, mode)
                return "ninguno" if c is None else str(c)
            out.append([f"{FAMILY_LABELS[f]}, {shape}", ", ".join(str(n) for n in sizes), cx("gpu-opt-kernel"),
                        cx("gpu-opt-e2e"), cx("gpu-naive-kernel"), cx("gpu-naive-e2e"),
                        ratio_es(data[big]["cpu-seq"][0] / data[big]["gpu-opt-kernel"][0]),
                        ratio_es(data[big]["cpu-seq"][0] / data[big]["gpu-opt-e2e"][0])])
    return html_table(["Kernel", "Tamaños medidos", "GPU-opt: kernel", "GPU-opt: con copias", "GPU-naive: kernel",
                       "GPU-naive: con copias", "CPU-seq / GPU-opt kernel, mayor tamaño",
                       "CPU-seq / GPU-opt con copias, mayor tamaño"], out, "small wide", num_cols=(2, 3, 4, 5, 6, 7))


def gen_scale_table():
    data = scale_data()
    if not data:
        return "<p>Faltan las filas de los modelos de escalado.</p>"
    out = []
    for cfg, _, _ in SCALE_CFGS:
        e = data[cfg]
        def v(key):
            return num_es(e[key][0]) if e.get(key) else "—"
        b16 = f"{v('eager_b16')} / {v('compiled_b16')}" + (" (caché al azar)" if e["random_cache"] else "")
        out.append([cfg.replace("x", "&nbsp;×&nbsp;"), num_es(e["params"] / 1e6), v("seq_pre"), f"{v('opt_pre')} ({v('naive_pre')})",
                    f"{v('eager_pre')} / {v('compiled_pre')}", ratio_es(e["seq_pre"][0] / e["opt_pre"][0]),
                    ratio_es(e["eager_pre"][0] / e["opt_pre"][0]), v("seq_dec"), f"{v('opt_dec')} ({v('naive_dec')})",
                    f"{v('eager_dec')} / {v('compiled_dec')}", ratio_es(e["seq_dec"][0] / e["opt_dec"][0]),
                    ratio_es(e["eager_dec"][0] / e["opt_dec"][0]), b16])
    return html_table(["Modelo", "Parámetros (M)", "Prefill 2048: CPU-seq", "GPU-opt (naive)", "PyTorch eager / compilado",
                       "CPU-seq / GPU-opt", "eager / GPU-opt", "Decode 2048: CPU-seq", "GPU-opt (naive)",
                       "PyTorch eager / compilado", "CPU-seq / GPU-opt", "eager / GPU-opt", "PyTorch lote 16, ms por paso"],
                      out, "small wide", num_cols=tuple(range(1, 13)))


def gen_latency_table():
    data = latency_rows()
    if not data:
        return "<p>Faltan <code>results/ours/server/latencies_*.csv</code>.</p>"
    out = []
    for impl, lab, c, sel in data:
        x = np.array([float(r["total_ms"]) for r in sel])
        q = np.percentile(x, [10, 50, 90, 95, 99])
        parts = [np.mean([float(r[k]) for r in sel]) for k in ("queue_ms", "prefill_ms", "decode_ms")]
        out.append([lab, c, len(x)] + [num_es(v) for v in q] + [num_es(x.max()), f"{q[4] / q[1]:.2f}".replace(".", ",")] +
                   [num_es(v, 3) for v in parts])
    return html_table(["Backend", "Clientes", "Peticiones", "p10", "p50", "p90", "p95", "p99", "Máx.", "p99 / p50",
                       "Cola (media)", "Prefill (media)", "Decode (media)"], out, "small wide", num_cols=tuple(range(1, 13)))


def gen_tokenizer_corpus_table():
    data = tokenizer_sweep()
    if not data:
        return "<p>Faltan las filas del barrido del corpus.</p>"
    out = []
    for nbytes in sorted(data["train"]["cpu-seq"]):
        row = [num_es(nbytes / 1e6, 3)]
        for job in ("train", "encode"):
            d = data[job]
            mt_t = d["cpu-mt-threads"][nbytes]
            row += [num_es(d["cpu-seq"][nbytes][0]), f"{num_es(d['cpu-mt'][nbytes][0])} ({mt_t})",
                    num_es(d["gpu-naive"][nbytes][0]), num_es(d["gpu-opt"][nbytes][0]), num_es(d["hf"][nbytes][0]),
                    ratio_es(d["cpu-mt"][nbytes][0] / d["gpu-opt"][nbytes][0])]
        out.append(row)
    return html_table(["Corpus (MB)", "Entrenar: CPU-seq", "CPU-mt (hilos)", "GPU-naive", "GPU-opt", "HF",
                       "CPU-mt / GPU-opt", "Codificar: CPU-seq", "CPU-mt (hilos)", "GPU-naive", "GPU-opt", "HF",
                       "CPU-mt / GPU-opt"], out, "small wide", num_cols=tuple(range(0, 13)))


# Appendix: pivots of the series that are too long to reproduce row by row.
def gen_raw_kernels():
    gpu, mt = rows_of("ours/gpu_engine/kernels.csv"), rows_of("ours/gpu_engine/kernels_cpu_mt.csv")
    if not gpu:
        return ""
    cases = list(dict.fromkeys(r["case"] for r in gpu))
    out = []
    for c in cases:
        b = best_stat(mt, "kernel", c)
        out.append([html.escape(c), num_es(med(gpu, "kernel", c, "cpu-seq"), 4),
                    f"{num_es(b[0][0], 4)} ({b[1]})" if b else "—"] +
                   [num_es(med(gpu, "kernel", c, m), 4) for m in ("gpu-naive-kernel", "gpu-naive-e2e", "gpu-opt-kernel",
                                                                  "gpu-opt-e2e")])
    return html_table(["Caso", "CPU-seq", "CPU-mt mejor (hilos)", "GPU-naive: kernel", "GPU-naive: con copias",
                       "GPU-opt: kernel", "GPU-opt: con copias"], out, "raw", num_cols=(1, 2, 3, 4, 5, 6))


def gen_raw_sampling():
    gs = rows_of("ours/gpu_sampling/all.csv")
    if not gs:
        return ""
    steps = list(dict.fromkeys(r["case"] for r in gs if r["scenario"] == "S5-steps"))
    rows_steps = [[html.escape(c), num_es(med(gs, "S5-steps", c, "gpu-naive"), 4), num_es(med(gs, "S5-steps", c, "gpu-opt"), 4)]
                  for c in steps]
    greedy = list(dict.fromkeys(r["case"] for r in gs if r["scenario"] == "S5-greedy"))
    rows_greedy = [[html.escape(c)] + [num_es(med(gs, "S5-greedy", c, m), 4) for m in
                                       ("gpu-naive-kernel", "gpu-naive-e2e", "gpu-opt-kernel", "gpu-opt-e2e")] for c in greedy]
    runs = sorted({r["runs"] for r in gs if r["scenario"] in ("S5-steps", "S5-greedy")})
    return ("<p>Pasos del muestreo (escenario <code>S5-steps</code>, ms del kernel con eventos de CUDA, mediana de "
            f"{', '.join(runs)} corridas):</p>\n" +
            html_table(["Paso, vocabulario y lote", "GPU-naive", "GPU-opt"], rows_steps, "raw", num_cols=(1, 2)) +
            "\n<p>Greedy (escenario <code>S5-greedy</code>, ms; «con copias» sube los logits y baja los tokens):</p>\n" +
            html_table(["Caso", "GPU-naive: kernel", "GPU-naive: con copias", "GPU-opt: kernel", "GPU-opt: con copias"],
                       rows_greedy, "raw", num_cols=(1, 2, 3, 4)))


RAW_FILES = [
    ("torch/cuda.csv", None, "PyTorch en la GPU (eager y compilado) y Hugging Face en la CPU (S6)"),
    ("torch/scale_512x6_cuda.csv", None, "PyTorch en la GPU, modelo 512 × 6 (segunda sesión, D134)"),
    ("torch/scale_512x12_cuda.csv", None, "PyTorch en la GPU, modelo 512 × 12 (segunda sesión)"),
    ("torch/scale_768x6_cuda.csv", None, "PyTorch en la GPU, modelo 768 × 6 (segunda sesión)"),
    ("torch/scale_768x12_cuda.csv", None, "PyTorch en la GPU, modelo 768 × 12 (segunda sesión; lote 16 con la caché al azar, P78)"),
    ("torch/scale_1024x6_cuda.csv", None, "PyTorch en la GPU, modelo 1024 × 6 (segunda sesión; lote 16 con la caché al azar, P78)"),
    ("torch/cpu_threads_8.csv", None, "PyTorch en la CPU con 8 hilos (el resto de los hilos en los archivos vecinos)"),
    ("ours/cpu_seq/all.csv", None, "CPU-seq"),
    ("ours/cpu_mt/all.csv", None, "CPU-mt con 1, 2, 4, 6, 8, 12 y 16 hilos (la fila cpu-seq de este archivo es el mismo programa con 1 hilo)"),
    ("ours/gpu_engine/all.csv", lambda r: r["scenario"] not in ("kernel", "linear-dispatch"),
     "Motor en la GPU: prefill, decode, sin KV cache, lote, PCIe, S2 y S3 (sin las filas por kernel; los cinco modelos de "
     "escalado de 512 × 6 a 1024 × 6 son de la segunda sesión, D134)"),
    ("ours/gpu_sampling/all.csv", lambda r: r["scenario"] == "S5", "Muestreo en la GPU, escenario S5"),
    ("ours/gpu_tokenizer/all.csv", None, "Tokenizador en la GPU y Hugging Face"),
    ("ours/gpu_tokenizer/corpus_sweep.csv", lambda r: r["unit"] == "ms",
     "Tokenizador en la GPU y Hugging Face según el tamaño del corpus (segunda sesión, E65; sólo las filas en ms)"),
    ("ours/cpu_mt/tokenizer_corpus_sweep.csv", lambda r: r["unit"] == "ms",
     "Tokenizador CPU-seq y CPU-mt según el tamaño del corpus (segunda sesión, E65; sólo las filas en ms)"),
    ("ours/server/all.csv", None, "Servidor"),
]


def gen_raw_data():
    out = []
    for rel, keep, title in RAW_FILES:
        path = RESULTS / rel
        if not path.exists():
            continue
        rows = [r for r in read_csv(path) if keep is None or keep(r)]
        out.append(f'<h3>{html.escape(title)}: <code>results/{rel}</code></h3>')
        body = []
        for r in rows:
            unit, runs = r["unit"], r.get("runs", "") or ""
            if rel.startswith("torch/"):
                # bench_torch.py writes no runs column: 10 runs after 3 warm-up runs (its defaults, also passed on the
                # command line of the second session), except Hugging Face in S6, which bench_torch.py itself caps at 3
                # (min(args.runs, 3)). Its S2 rows with batch 16 time one step of 16 tokens, not one token.
                runs = "3" if r["mode"] == "cpu" else "10"
                if r["scenario"] == "S2" and "batch 16" in r["case"]:
                    unit = "ms/paso de 16 tokens"
            body.append([html.escape(r["scenario"]), html.escape(r["case"]), html.escape(r["mode"]),
                         num_es(float(r["median"]), 4), num_es(float(r["min"]), 4), num_es(float(r["max"]), 4),
                         html.escape(unit), runs, r.get("threads", "") or ""])
        out.append(html_table(["Escenario", "Caso", "Modo", "Mediana", "Mín.", "Máx.", "Unidad", "Corr.", "Hilos"],
                              body, "raw", num_cols=(3, 4, 5, 7, 8)))
    return "\n".join(out)


def gen_raw_counts():
    out = []
    for path in sorted(RESULTS.rglob("*.csv")):
        rel = path.relative_to(RESULTS)
        if rel.parts[0] == "training" or "gpu_prelim" in rel.parts or any(p.startswith("threads_") for p in rel.parts) or (
                path.name != "all.csv" and (path.parent / "all.csv").exists() and rel.parts[0] == "ours"):
            continue
        try:
            n = len(read_csv(path))
        except (KeyError, UnicodeDecodeError):
            continue
        out.append([f"<code>results/{rel}</code>", n])
    # series of the second session that are not in the all.csv of their folder (D134): other corpus sizes, one row per request
    for rel in ("ours/gpu_tokenizer/corpus_sweep.csv", "ours/cpu_mt/tokenizer_corpus_sweep.csv",
                "ours/server/latencies_gpu.csv", "ours/server/latencies_cpu_mt.csv"):
        if (RESULTS / rel).exists():
            out.append([f"<code>results/{rel}</code>", len(read_csv(RESULTS / rel))])
    return html_table(["Archivo", "Filas"], out, "small", num_cols=(1,))


GENERATED = {
    "error_summary": gen_error_summary,
    "error_trained": gen_error_trained,
    "test_inventory": gen_test_inventory,
    "weights_table": gen_weights_table,
    "samples": gen_samples,
    "scoreboard": gen_scoreboard,
    "main_table": gen_main_table,
    "request_breakdown": gen_request_breakdown,
    "raw_data": gen_raw_data,
    "raw_counts": gen_raw_counts,
    "nsys_shares": gen_nsys_shares,
    "family_crossover": gen_family_crossover,
    "scale_table": gen_scale_table,
    "latency_table": gen_latency_table,
    "tokenizer_corpus_table": gen_tokenizer_corpus_table,
    "raw_kernels": gen_raw_kernels,
    "raw_sampling": gen_raw_sampling,
}

# ----------------------------------------------------------------------------------------------
# Assembly.
# ----------------------------------------------------------------------------------------------
REF_IN_CAPTION = re.compile(r"\{\{ref\s+([A-Za-z0-9_]+)\s*\}\}")
# A caption may hold {{ref NAME}} tags, so the caption stops at the first }} that is not one of them.
TAG = re.compile(r"\{\{(fig|tab|ref|gen)\s+([A-Za-z0-9_]+)\s*(?:\|\s*((?:\{\{ref\s+[A-Za-z0-9_]+\s*\}\}|.)*?))?\}\}", re.S)


def number_labels(chapters):
    labels = {}
    for chap_no, text in chapters:
        counts = {"fig": 0, "tab": 0}
        for m in TAG.finditer(text):
            kind, name = m.group(1), m.group(2)
            if kind in counts:
                counts[kind] += 1
                labels[name] = (kind, f"{chap_no}.{counts[kind]}")
    return labels


def expand(text, labels, made):
    def repl(m):
        kind, name, caption = m.group(1), m.group(2), (m.group(3) or "").strip()
        if kind == "gen":
            return "\n\n" + GENERATED[name]() + "\n\n"
        if kind == "ref":
            k, num = labels[name]
            return num  # the chapter text writes "figura" or "tabla" before the tag
        k, num = labels[name]
        caption = REF_IN_CAPTION.sub(lambda r: labels[r.group(1)][1], caption)
        cap = markdown.markdown(caption).removeprefix("<p>").removesuffix("</p>")
        if kind == "tab":
            return f'\n\n<p class="tcap" id="{name}"><span class="lbl">Tabla {num}.</span> {cap}</p>\n\n'
        if made.get(name, False):
            ext = "svg" if (FIG / f"{name}.svg").exists() else "png"  # the nsys timelines are PNG
            body = f'<img src="figures/{name}.{ext}" alt="{html.escape(name)}">'
        else:
            body = '<div class="missing">PENDIENTE: no hay datos para esta figura todavía.</div>'
        return (f'\n\n<figure id="{name}">{body}<figcaption><span class="lbl">Figura {num}.</span> {cap}'
                f"</figcaption></figure>\n\n")
    return TAG.sub(repl, text)


def build_html(page_numbers=None):
    files = sorted(CHAPTERS.glob("*.md"))
    chapters = [(int(f.name[:2]), f.read_text(encoding="utf-8")) for f in files]
    labels = number_labels(chapters)
    made = {name: (FIG / f"{name}.svg").exists() or (FIG / f"{name}.png").exists() for name in labels}
    md = markdown.Markdown(extensions=["tables", "fenced_code", "attr_list", "md_in_html", "toc", "sane_lists"],
                           extension_configs={"toc": {"permalink": False}})
    body, toc = [], []
    for chap_no, text in chapters:
        md.reset()
        part = md.convert(expand(text, labels, made))
        # Keep a caption with its table; a table of up to 16 rows is also kept on one page.
        part = re.sub(r'(<p class="tcap".*?</p>)\s*(<table.*?</table>)',
                      lambda m: (f'<div class="tblock">{m.group(1)}{m.group(2)}</div>'
                                 if m.group(2).count("<tr>") <= 17 else m.group(0)), part, flags=re.S)
        body.append(f'<section class="chapter" id="cap{chap_no}">{part}</section>')
        for tok in md.toc_tokens:
            toc.append((1, tok["name"], tok["id"]))
            for child in tok["children"]:
                toc.append((2, child["name"], child["id"]))
    toc_html = ['<nav class="toc"><h1 class="toc-title">Índice</h1><ul>']
    for level, name, anchor in toc:
        clean = html.unescape(re.sub("<[^>]+>", "", name))
        page = (page_numbers or {}).get(clean, "??")
        toc_html.append(f'<li class="l{level}"><a href="#{anchor}"><span class="t">{html.escape(clean)}</span>'
                        f'<span class="p">{page}</span></a></li>')
    toc_html.append("</ul></nav>")
    css = (REPORT / "style.css").read_text(encoding="utf-8")
    today = dt.date.today()
    months = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
              "noviembre", "diciembre"]
    cover = f"""
<section class="cover">
  <p class="cover-course">Proyecto final del curso Computación Concurrente, Paralela y Distribuida</p>
  <h1 class="cover-title">TinyLLM</h1>
  <p class="cover-sub">Un motor de inferencia y un servidor en GPU, desde el tokenizador hasta los tokens por segundo</p>
  <p class="cover-sub2">Informe de diseño, corrección y benchmarking</p>
  <p class="cover-meta">Autor: Jose Alfredo Zambrana Cruz<br>
  UCB, sexto semestre<br>{months[today.month - 1]} de {today.year}</p>
</section>"""
    doc = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>TinyLLM: informe</title>
<style>{css}</style></head>
<body>{cover}
{''.join(toc_html)}
{''.join(body)}
</body></html>"""
    HTML_OUT.write_text(doc, encoding="utf-8")
    return [html.unescape(re.sub("<[^>]+>", "", t[1])) for t in toc]


def to_windows(path):
    return subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True).stdout.strip()


def print_pdf(pdf_path):
    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    if browser is None:
        sys.exit("no Chrome or Edge found under /mnt/c")
    profile = REPORT / ".browser-profile"
    profile.mkdir(exist_ok=True)
    url = "file:///" + to_windows(HTML_OUT).replace("\\", "/")
    cmd = [browser, "--headless", "--disable-gpu", "--no-first-run", "--no-pdf-header-footer",
           "--print-to-pdf-no-header", f"--user-data-dir={to_windows(profile)}",
           f"--print-to-pdf={to_windows(pdf_path)}", "--virtual-time-budget=5000", url]
    if pdf_path.exists():
        pdf_path.unlink()
    subprocess.run(cmd, capture_output=True, timeout=300)
    if not pdf_path.exists():
        sys.exit(f"the browser did not write {pdf_path}")


def norm(s):
    return re.sub(r"\s+", "", s)


def find_pages(pdf_path, headings):
    pages = [norm(p.extract_text() or "") for p in PdfReader(str(pdf_path)).pages]
    toc_pages = [i for i, t in enumerate(pages) if "??" in t]
    start = (max(toc_pages) + 1) if toc_pages else 1
    found, i = {}, start
    for h in headings:
        key = norm(h)
        j = i
        while j < len(pages) and key not in pages[j]:
            j += 1
        if j < len(pages):
            found[h] = j + 1
            i = j
    return found, len(pages)


def main():
    global RESULTS_ROWS
    RESULTS_ROWS = load_results()
    made = 0
    for f in FIGURES:
        ok = f()
        made += ok is not False
        print(f"{'ok  ' if ok is not False else 'skip'} {f.__name__}")
    headings = build_html()
    draft = REPORT / "rep_draft.pdf"
    print_pdf(draft)
    pages, _ = find_pages(draft, headings)
    draft.unlink()
    missing = [h for h in headings if h not in pages]
    if missing:
        print("headings not found in the PDF:", missing)
    build_html(pages)
    print_pdf(PDF_OUT)
    shutil.rmtree(REPORT / ".browser-profile", ignore_errors=True)
    n_final = len(PdfReader(str(PDF_OUT)).pages)
    print(f"{made} figures, {len(headings)} headings, {n_final} pages -> {PDF_OUT}")


if __name__ == "__main__":
    main()
