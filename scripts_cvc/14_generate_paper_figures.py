"""
14_generate_paper_figures.py
==============================
Builds publication-ready figures from the CSV results already produced by
04/06/07/09 (all verified, bug-fixed numbers -- no new computation, no
model inference, just plotting). Saves each figure as both .png (300dpi,
for quick viewing/slides) and .pdf (vector, for LaTeX inclusion).

Figures produced:
  fig1_main_comparison       bbox/seg/polygon IoU & Dice bar chart with error bars
  fig2_per_fold_consistency  per-fold IoU for bbox/seg/polygon (shows stability across folds)
  fig3_vertex_tradeoff       Polygon-IoU vs RDP epsilon / vertex count, mean +/- std band
  fig4_morphology_stratified grouped bar chart: bbox/seg/polygon IoU by simple/moderate/complex
  fig5_backbone_ablation     accuracy vs parameter count (Pareto-style)

Usage:
    python 14_generate_paper_figures.py
"""
import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KVASIR_ROOT = r".\kvasir_dataset"
RESULTS_DIR = os.path.join(KVASIR_ROOT, "Publication_Run", "kvasir_results")

# ---- consistent color palette across every figure in the paper ----
C_BBOX = "#E63946"    # red
C_SEG = "#457B9D"     # blue
C_POLY = "#2A9D8F"    # teal
C_NANO = "#2A9D8F"
C_SMALL = "#E9C46A"
C_MEDIUM = "#F4A261"

plt.rcParams.update({
    "font.size": 12,
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def save_fig(fig, out_dir: Path, name: str):
    fig.savefig(out_dir / f"{name}.png")
    fig.savefig(out_dir / f"{name}.pdf")
    print(f"  saved -> {name}.png / {name}.pdf")


def fig1_main_comparison(results_dir: Path, out_dir: Path, dataset_label: str = "Kvasir-SEG"):
    path = results_dir / "5fold_summary_mean_std.csv"
    if not path.exists():
        print(f"  [SKIP] fig1: {path} not found")
        return
    df = pd.read_csv(path).set_index("metric")

    methods = ["BBox", "Seg Mask", "Polygon (Ours)"]
    colors = [C_BBOX, C_SEG, C_POLY]
    iou_means = [df.loc["bbox_iou", "mean"], df.loc["seg_iou", "mean"], df.loc["poly_iou", "mean"]]
    iou_stds = [df.loc["bbox_iou", "std"], df.loc["seg_iou", "std"], df.loc["poly_iou", "std"]]
    dice_means = [df.loc["bbox_dice", "mean"] if "bbox_dice" in df.index else np.nan,
                  df.loc["seg_dice", "mean"], df.loc["poly_dice", "mean"]]
    dice_stds = [df.loc["bbox_dice", "std"] if "bbox_dice" in df.index else 0,
                 df.loc["seg_dice", "std"], df.loc["poly_dice", "std"]]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, means, stds, title, ylabel in (
        (axes[0], iou_means, iou_stds, "Mean IoU (5-fold CV)", "IoU"),
        (axes[1], dice_means, dice_stds, "Mean Dice (5-fold CV)", "Dice"),
    ):
        bars = ax.bar(methods, means, yerr=stds, capsize=6, color=colors,
                       edgecolor="black", linewidth=0.8, width=0.6,
                       error_kw={"elinewidth": 1.5, "ecolor": "#333333"})
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, m + 0.02, f"{m:.3f}",
                     ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=10)

    fig.suptitle(f"Polygon vs BBox vs Segmentation Mask ({dataset_label}, 5-fold CV)",
                  fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, out_dir, "fig1_main_comparison")
    plt.close(fig)


def fig2_per_fold_consistency(results_dir: Path, out_dir: Path):
    path = results_dir / "per_fold_means.csv"
    if not path.exists():
        print(f"  [SKIP] fig2: {path} not found")
        return
    df = pd.read_csv(path)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    x = df["fold"].values
    width = 0.25
    ax.bar(x - width, df["bbox_iou"], width, label="BBox", color=C_BBOX, edgecolor="black", linewidth=0.6)
    ax.bar(x, df["seg_iou"], width, label="Seg Mask", color=C_SEG, edgecolor="black", linewidth=0.6)
    ax.bar(x + width, df["poly_iou"], width, label="Polygon (Ours)", color=C_POLY, edgecolor="black", linewidth=0.6)

    ax.set_xlabel("Fold")
    ax.set_ylabel("IoU")
    ax.set_xticks(x)
    ax.set_title("Per-Fold IoU Consistency (5-fold CV)", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(0, 1.0)
    plt.tight_layout()
    save_fig(fig, out_dir, "fig2_per_fold_consistency")
    plt.close(fig)


def fig3_vertex_tradeoff(results_dir: Path, out_dir: Path, bbox_baseline: float = None, dataset_label: str = ""):
    # prefer the 5-fold-averaged version (09) over the single-fold one (05)
    path = results_dir / "vertex_tradeoff_5fold.csv"
    single_fold = False
    if not path.exists():
        path = results_dir / "vertex_tradeoff.csv"
        single_fold = True
    if not path.exists():
        print(f"  [SKIP] fig3: no vertex tradeoff CSV found")
        return
    df = pd.read_csv(path).sort_values("epsilon_factor")

    fig, ax1 = plt.subplots(figsize=(8.5, 5.5))

    if not single_fold and "std_iou" in df.columns:
        ax1.fill_between(df["mean_vertices"], df["mean_iou"] - df["std_iou"],
                          df["mean_iou"] + df["std_iou"], color=C_POLY, alpha=0.2)
    ax1.plot(df["mean_vertices"], df["mean_iou"], "o-", color=C_POLY, linewidth=2.5,
              markersize=8, markeredgecolor="black", markeredgewidth=0.8, label="Polygon-IoU")

    # bbox_baseline must be read from this dataset's own 5fold_summary_mean_std.csv, not hardcoded
    if bbox_baseline is None:
        summary_path = results_dir / "5fold_summary_mean_std.csv"
        if summary_path.exists():
            summary = pd.read_csv(summary_path).set_index("metric")
            if "bbox_iou" in summary.index:
                bbox_baseline = float(summary.loc["bbox_iou", "mean"])
    if bbox_baseline is not None:
        ax1.axhline(y=bbox_baseline, color=C_BBOX, linestyle="--", linewidth=1.8,
                    label=f"BBox baseline ({bbox_baseline:.3f})")

    ax1.set_xlabel("Mean vertex count")
    ax1.set_ylabel("Polygon-IoU", color=C_POLY)
    ax1.tick_params(axis="y", labelcolor=C_POLY)
    # dynamic y-limit with padding, instead of a hardcoded range that silently clips
    # datasets whose IoU exceeds the old fixed 0.85 ceiling (e.g. CVC-ClinicDB)
    y_low = min(df["mean_iou"].min(), bbox_baseline if bbox_baseline is not None else 1.0) - 0.05
    y_high = df["mean_iou"].max() + 0.03
    ax1.set_ylim(max(0, y_low), y_high)

    for _, r in df.iterrows():
        ax1.annotate(f"eps={r['epsilon_factor']:.3f}",
                     (r["mean_vertices"], r["mean_iou"]),
                     textcoords="offset points", xytext=(6, 8), fontsize=8.5, color="#555555")

    title = "Accuracy vs. Compactness Tradeoff (RDP simplification)"
    if dataset_label:
        title += f" \u2014 {dataset_label}"
    ax1.set_title(title, fontsize=13, fontweight="bold")
    ax1.legend(loc="lower right", frameon=False)
    plt.tight_layout()
    save_fig(fig, out_dir, "fig3_vertex_tradeoff")
    plt.close(fig)


def fig4_morphology_stratified(results_dir: Path, out_dir: Path, dataset_label: str = ""):
    path = results_dir / "morphology_stratified.csv"
    if not path.exists():
        print(f"  [SKIP] fig4: {path} not found")
        return
    df = pd.read_csv(path, header=[0, 1], index_col=0)
    classes = [c for c in ("simple", "moderate", "complex") if c in df.index]

    bbox_vals = [df.loc[c, ("bbox_iou", "mean")] for c in classes]
    seg_vals = [df.loc[c, ("seg_iou", "mean")] for c in classes]
    poly_vals = [df.loc[c, ("poly_iou", "mean")] for c in classes]
    counts = [int(df.loc[c, ("bbox_iou", "count")]) for c in classes]

    x = np.arange(len(classes))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.bar(x - width, bbox_vals, width, label="BBox", color=C_BBOX, edgecolor="black", linewidth=0.6)
    ax.bar(x, seg_vals, width, label="Seg Mask", color=C_SEG, edgecolor="black", linewidth=0.6)
    ax.bar(x + width, poly_vals, width, label="Polygon (Ours)", color=C_POLY, edgecolor="black", linewidth=0.6)

    labels = [f"{c.capitalize()}\n(n={n})" for c, n in zip(classes, counts)]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("IoU")
    title = "IoU by Polyp Morphology Class"
    if dataset_label:
        title += f" \u2014 {dataset_label}"
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(0, 1.0)
    plt.tight_layout()
    save_fig(fig, out_dir, "fig4_morphology_stratified")
    plt.close(fig)


def fig5_backbone_ablation(results_dir: Path, out_dir: Path, dataset_label: str = ""):
    path = results_dir / "backbone_ablation.csv"
    if not path.exists():
        print(f"  [SKIP] fig5: {path} not found")
        return
    df = pd.read_csv(path)
    colors = {"nano": C_NANO, "small": C_SMALL, "medium": C_MEDIUM}

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for _, r in df.iterrows():
        ax.errorbar(r["params_M"], r["poly_iou_mean"], yerr=r["poly_iou_std"],
                    fmt="o", markersize=14, color=colors.get(r["backbone"], "#999999"),
                    markeredgecolor="black", markeredgewidth=1, capsize=6, elinewidth=1.5)
        ax.annotate(f"{r['backbone']}\n{r['params_M']:.1f}M, {r['poly_iou_mean']:.3f} IoU",
                     (r["params_M"], r["poly_iou_mean"]),
                     textcoords="offset points", xytext=(12, 0), fontsize=10, va="center")

    df_sorted = df.sort_values("params_M")
    ax.plot(df_sorted["params_M"], df_sorted["poly_iou_mean"], "--", color="#999999",
            linewidth=1.2, zorder=0)

    ax.set_xlabel("Parameters (M)")
    ax.set_ylabel("Polygon-IoU")
    title = "Accuracy vs. Model Size"
    if dataset_label:
        title += f" \u2014 {dataset_label}"
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlim(0, df["params_M"].max() * 1.4)
    # dynamic y-limit with padding (was a hardcoded 0.75-0.87 that clipped CVC-ClinicDB's
    # medium-backbone point + error bar, which reaches 0.875)
    y_low = (df["poly_iou_mean"] - df["poly_iou_std"]).min() - 0.02
    y_high = (df["poly_iou_mean"] + df["poly_iou_std"]).max() + 0.02
    ax.set_ylim(max(0, y_low), y_high)
    plt.tight_layout()
    save_fig(fig, out_dir, "fig5_backbone_ablation")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default=RESULTS_DIR)
    ap.add_argument("--out_dir", default=os.path.join(RESULTS_DIR, "paper_figures"))
    ap.add_argument("--dataset_label", default="Kvasir-SEG",
                     help="dataset name shown in Figure 1's title -- set to 'CVC-ClinicDB' when running on that dataset's results")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Figure 1: main comparison (IoU + Dice bar chart)")
    fig1_main_comparison(results_dir, out_dir, dataset_label=args.dataset_label)
    print("Figure 2: per-fold consistency")
    fig2_per_fold_consistency(results_dir, out_dir)
    print("Figure 3: vertex/epsilon tradeoff")
    fig3_vertex_tradeoff(results_dir, out_dir, dataset_label=args.dataset_label)
    print("Figure 4: morphology-stratified")
    fig4_morphology_stratified(results_dir, out_dir, dataset_label=args.dataset_label)
    print("Figure 5: backbone ablation")
    fig5_backbone_ablation(results_dir, out_dir, dataset_label=args.dataset_label)

    print(f"\nAll figures saved to {out_dir}")
    print("(fig6 = qualitative_figure.png and fig7 = failure_case_figure.png were already")
    print(" generated by 11_qualitative_figure.py / 12_failure_case_analysis.py)")


if __name__ == "__main__":
    main()


