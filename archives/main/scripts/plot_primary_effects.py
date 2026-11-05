#!/usr/bin/env python3
"""Plot the eight saved primary increments; never fit or recompute inference.

Requires matplotlib. Defaults are relative to the reproduction-package root.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


CAPTION = (
    "Figure 1. Incremental balanced accuracy of six technical features for the additional 22 stocks. "
    "Each point is the equally weighted mean of per-stock BA(M1) minus BA(M0), in percentage points, "
    "for the main specification. Development scores concatenate five out-of-fold test segments within each stock; "
    "the audit is retrospective. Horizontal bars are saved pointwise 95% percentile confidence intervals from "
    "the paired circular moving-block bootstrap (block length 20 trading sessions; 2,000 retained draws). "
    "The same date draws are used across stocks and specifications. These intervals condition on the selected "
    "stocks, trained models, and protocol; they are not simultaneous or multiplicity-adjusted. "
    "An asterisk marks a saved Holm-adjusted p-value below .05 in the 12-test primary family, which also includes "
    "the four L1-minus-L2 contrasts. All other markers are unstarred; nonsignificance does not establish equivalence "
    "or absence of predictive information. L1 M0 is the fitted S-only model, distinct from the zero-parameter "
    "contextual rule; L2 M0 is the shared constant comparator with BA=0.5."
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path, default=Path("saved_statistics"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    source = args.statistics / "aggregate_effects.csv"
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames)
        all_rows = list(reader)
    rows = [r for r in all_rows if r["ReportingSet"] == "additional22"
            and r["Representation"] == "main" and r["Effect"] == "increment"
            and r["BlockLength"] == "20"]
    if len(rows) != 8:
        raise ValueError("Expected exactly eight saved primary increments")
    indexed = {(r["Period"], r["Model"], r["Label"]): r for r in rows}
    if len(indexed) != 8:
        raise ValueError("Duplicate primary effect key")
    if any(r["HolmFamilySize"] != "12" or r["Replicates"] != "2000" for r in rows):
        raise ValueError("Unexpected primary inference settings")
    significant = {key for key, r in indexed.items() if float(r["HolmP"]) < .05}
    if significant != {("development", "LR", "L1"), ("development", "XGBoost", "L1")}:
        raise ValueError("Saved significant rows changed; inspect the manuscript before reuse")

    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 10,
        "svg.hashsalt": "fixed-primary-effects-v1", "pdf.fonttype": 42,
        "ps.fonttype": 42, "axes.unicode_minus": True,
    })
    color = "#244E68"
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.135, right=.975, top=.77, bottom=.26, wspace=.19)
    order = [("LR", "L1"), ("LR", "L2"), ("XGBoost", "L1"), ("XGBoost", "L2")]
    titles = {"development": "A   Development OOF", "audit": "B   Retrospective audit"}
    plotted = []
    for ax, period in zip(axes, ("development", "audit")):
        ax.axvline(0, color="#68717A", linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        for y, (model, label) in enumerate(order):
            row = indexed[(period, model, label)]
            point, low, high = (100 * float(row[k]) for k in ("Estimate", "CILower", "CIUpper"))
            if not (low <= point <= high):
                raise ValueError("Point lies outside saved interval")
            ax.hlines(y, low, high, color=color, linewidth=1.8, zorder=2)
            ax.vlines([low, high], y-.065, y+.065, color=color, linewidth=1.5, zorder=2)
            ax.plot(point, y, "o", color=color, markersize=6.2, zorder=3)
            if float(row["HolmP"]) < .05:
                ax.annotate("*", (point, y), xytext=(0, 8), textcoords="offset points",
                            ha="center", va="center", fontsize=15, color="#20252A", fontweight="bold")
            plotted.append(row)
        ax.set_title(titles[period], loc="left", pad=16, fontweight="bold", color="#20252A")
        ax.set_xlim(-2.0, 3.0)
        ax.set_xticks([-2, -1, 0, 1, 2, 3])
        ax.set_ylim(3.5, -.5)
        ax.set_yticks(range(4), [f"{m}  ·  {l}" for m, l in order])
        ax.tick_params(axis="y", length=0, pad=12)
        ax.tick_params(axis="x", length=3, color="#A3AAB0", pad=6)
        ax.grid(axis="x", color="#E6E9EC", linewidth=.65)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#A3AAB0")
    axes[1].tick_params(axis="y", labelleft=False)
    fig.suptitle("Incremental balanced accuracy in the additional 22 stocks", x=.135, y=.96,
                 ha="left", fontsize=14, fontweight="bold", color="#20252A")
    fig.text(.135, .885, "Main specification  |  Equal-stock mean  |  Block length 20", fontsize=10, color="#5B6269")
    fig.supxlabel("Balanced-accuracy increment, M1 − M0 (percentage points)", x=.555, y=.13, fontsize=10)
    fig.text(.135, .045, "Bars: pointwise 95% CIs.   * Holm-adjusted p < .05 (12-test primary family).",
             fontsize=9, color="#51585F")

    basename = "figure1_primary_increments"
    files = []
    for extension in ("png", "pdf", "svg"):
        path = args.output / f"{basename}.{extension}"
        metadata = ({"Software": "publication_step3"} if extension == "png" else
                    {"Creator": "publication_step3", "CreationDate": None, "ModDate": None} if extension == "pdf" else
                    {"Creator": "publication_step3", "Date": None})
        fig.savefig(path, dpi=300, facecolor="white", metadata=metadata)
        files.append(path)
    plt.close(fig)
    caption = args.output / f"{basename}_caption.txt"
    caption.write_text(CAPTION + "\n", encoding="utf-8")
    data = args.output / f"{basename}_source.csv"
    with data.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(plotted)
    files.extend([caption, data])
    manifest = {
        "generator": "scripts/plot_primary_effects.py", "matplotlib_version": matplotlib.__version__,
        "source": {"path": "saved_statistics/aggregate_effects.csv", "sha256": sha(source)},
        "source_rows": 8, "point_and_interval_conversion": "100 times saved values; no display rounding before plotting",
        "marker_rule": "Asterisk iff saved HolmP < 0.05; family size must equal 12",
        "new_inference_performed": False, "common_x_limits_pp": [-2.0, 3.0],
        "outputs": {p.name: {"sha256": sha(p)} for p in files},
    }
    (args.output / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"created": [p.name for p in files], "saved_primary_rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
