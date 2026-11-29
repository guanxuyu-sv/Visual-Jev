"""Plot the committed serving measurements without loading models or predictions.

    python code/reports/v3_serving_figure.py

Reads data/v3 and writes paper-output/v3/v3_fig3_serving.pdf; --preview also saves a PNG.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


PATHS = {
    "S0": ("S0 HF full", "#777777", "o", ":"),
    "S1": ("S1 HF shared", "#2a78d6", "s", "-"),
    "S2": ("S2 vLLM full", "#eb6834", "^", "--"),
    "S3": ("S3 vLLM cached", "#1b996f", "D", "-"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[2]
    parser.add_argument("--results", type=Path, default=repo / "data" / "v3")
    parser.add_argument("--out", type=Path,
                        default=repo / "paper-output" / "v3" / "v3_fig3_serving.pdf")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    matrix = json.loads((args.results / "stage_b_matrix/matrix.json").read_text())
    rows = [row for row in matrix["rows"] if row["mode"] == "cold"]
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9,
                         "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.55))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(width=0.6, length=3)
    for path, (label, color, marker, line) in PATHS.items():
        measured = sorted((row for row in rows if row["path"] == path), key=lambda row: row["N"])
        axes[0].plot([row["N"] for row in measured], [row["ms_per_q"] for row in measured],
                     label=label, color=color, marker=marker, linestyle=line,
                     linewidth=1.4, markersize=3.5)
    axes[0].set(title="(a) Time per question", xlabel="Questions per image", ylabel="Time (ms)",
                xticks=[1, 8, 32], ylim=(0, None))
    kv = [next(row["logical_kv_mib"] for row in rows if row["path"] == path and row["N"] == 32)
          for path in PATHS]
    bars = axes[1].bar(list(PATHS), kv, color=[style[1] for style in PATHS.values()], width=0.65)
    axes[1].bar_label(bars, labels=[f"{value:.0f}" for value in kv], padding=3, fontsize=7, rotation=90)
    axes[1].set(title="(b) KV, N = 32", ylabel="Logical KV (MiB)", ylim=(0, 1600))
    for ax, n, panel in zip(axes[2:], (8, 32), ("c", "d")):
        for path, (_, color, marker, line) in PATHS.items():
            if path == "S0":
                continue
            data = json.loads((args.results / "stage_b_load" / f"{path.lower()}_n{n}.json").read_text())
            measured = sorted(data["rows"], key=lambda row: row["offered_groups_per_s"])
            ax.plot([row["offered_groups_per_s"] for row in measured],
                    [row["p95_ms"] for row in measured], color=color, marker=marker,
                    linestyle=line, linewidth=1.4, markersize=3.5)
        ax.set_yscale("log")
        ax.set(title=f"({panel}) Load, N = {n}", xlabel="Offered groups/s",
               ylabel="p95 latency (ms)", ylim=(80, 100000), yticks=[100, 1000, 10000, 100000],
               xticks=([2, 8, 16] if n == 8 else [1, 4, 8]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"))
        ax.minorticks_off()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.01), fontsize=8, handlelength=2.1, columnspacing=1.4)
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.22, top=0.76, wspace=0.7)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    if args.preview:
        fig.savefig(args.preview, dpi=200)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
