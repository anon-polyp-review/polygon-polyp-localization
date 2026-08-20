"""
12_failure_case_analysis.py
=============================
Answers: "where does the polygon representation actually lose ground to
the full segmentation mask?" Uses per_image_results.csv (already written
by 04_evaluate.py) for the statistics -- no re-evaluation of the full
dataset. Only re-runs inference on the handful of worst-case images to
render a visual figure.

Outputs:
  - failure_case_stats.csv   : correlation of the seg-vs-poly IoU gap with
                                solidity (morphology) and vertex count
  - failure_case_worst_N.csv : the N images with the largest seg_iou - poly_iou
                                gap, with their morphology class
  - failure_case_figure.png  : GT / seg mask / polygon overlay for the
                                worst few cases

Usage:
    python 12_failure_case_analysis.py
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils_metrics import load_binary_mask, mask_to_polygons_multi, solidity_class

KVASIR_ROOT = r".\kvasir_dataset"
PHASE1_SEG_DIR = r".\Publication_Run\phase1_baseline"
RESULTS_DIR = os.path.join(KVASIR_ROOT, "Publication_Run", "kvasir_results")


def find_image(kfold_dir: Path, fold: int, name: str) -> Path | None:
    for split in ("val", "train"):  # should be in val, but fall back just in case
        p = kfold_dir / f"fold_{fold}" / "images" / split / name
        if p.exists():
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_image_csv", default=os.path.join(RESULTS_DIR, "per_image_results.csv"))
    ap.add_argument("--kfold_dir", default=os.path.join(KVASIR_ROOT, "kfold_data_seg"))
    ap.add_argument("--masks_dir", default=os.path.join(KVASIR_ROOT, "masks"))
    ap.add_argument("--seg_model_dir", default=PHASE1_SEG_DIR)
    ap.add_argument("--out_dir", default=RESULTS_DIR)
    ap.add_argument("--top_n", type=int, default=8, help="how many worst-gap images to tabulate")
    ap.add_argument("--n_figure", type=int, default=4, help="how many of those to render in the figure")
    args = ap.parse_args()

    df = pd.read_csv(args.per_image_csv)
    print(f"Loaded {len(df)} per-image rows")

    df["gap_seg_minus_poly"] = df["seg_iou"] - df["poly_iou"]

    # ---- attach morphology (solidity) per image ----
    masks_dir = Path(args.masks_dir)
    solidities, morph_classes = [], []
    for name in df["image"]:
        gt_path = masks_dir / name
        if not gt_path.exists():
            gt_path = masks_dir / (Path(name).stem + ".png")
        gt = load_binary_mask(str(gt_path))
        if gt is None:
            solidities.append(np.nan)
            morph_classes.append(None)
            continue
        s, c = solidity_class(gt)
        solidities.append(s)
        morph_classes.append(c)
    df["solidity"] = solidities
    df["morph_class"] = morph_classes

    # ---- correlations: does the gap relate to shape complexity or vertex count? ----
    valid = df.dropna(subset=["solidity"])
    r_solidity, p_solidity = stats.pearsonr(valid["solidity"], valid["gap_seg_minus_poly"])
    r_vertices, p_vertices = stats.pearsonr(valid["n_vertices"], valid["gap_seg_minus_poly"])

    stats_rows = [
        {"metric": "mean_gap_seg_minus_poly", "value": df["gap_seg_minus_poly"].mean()},
        {"metric": "std_gap_seg_minus_poly", "value": df["gap_seg_minus_poly"].std()},
        {"metric": "pct_images_gap_gt_0.05", "value": (df["gap_seg_minus_poly"] > 0.05).mean() * 100},
        {"metric": "corr_gap_vs_solidity_r", "value": r_solidity},
        {"metric": "corr_gap_vs_solidity_p", "value": p_solidity},
        {"metric": "corr_gap_vs_n_vertices_r", "value": r_vertices},
        {"metric": "corr_gap_vs_n_vertices_p", "value": p_vertices},
    ]
    stats_df = pd.DataFrame(stats_rows)
    print("\n" + "=" * 60)
    print("FAILURE-CASE STATISTICS")
    print("=" * 60)
    print(stats_df.to_string(index=False))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_df.to_csv(out_dir / "failure_case_stats.csv", index=False)

    # ---- worst-gap images ----
    worst = df.sort_values("gap_seg_minus_poly", ascending=False).head(args.top_n)
    print(f"\nTop {args.top_n} images where polygon underperforms mask most:")
    print(worst[["image", "fold", "seg_iou", "poly_iou", "gap_seg_minus_poly",
                  "n_vertices", "solidity", "morph_class"]].to_string(index=False))
    worst.to_csv(out_dir / f"failure_case_worst_{args.top_n}.csv", index=False)

    # ---- render figure for the top few ----
    from ultralytics import YOLO
    kfold_dir = Path(args.kfold_dir)
    fig_rows = worst.head(args.n_figure)

    fig, axes = plt.subplots(len(fig_rows), 3, figsize=(12, 4 * len(fig_rows)))
    if len(fig_rows) == 1:
        axes = axes[np.newaxis, :]
    col_titles = ["Original + GT contour", "Seg mask overlay", "Polygon overlay"]

    model_cache = {}
    for row_i, (_, r) in enumerate(fig_rows.iterrows()):
        fold = int(r["fold"])
        img_path = find_image(kfold_dir, fold, r["image"])
        if img_path is None:
            print(f"  [WARN] could not locate image {r['image']} (fold {fold}) for figure -- skipping row")
            continue

        if fold not in model_cache:
            ckpt = Path(args.seg_model_dir) / f"fold_{fold}" / "weights" / "best.pt"
            model_cache[fold] = YOLO(str(ckpt))
        model = model_cache[fold]

        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        gt_path = masks_dir / r["image"]
        if not gt_path.exists():
            gt_path = masks_dir / (Path(r["image"]).stem + ".png")
        gt = load_binary_mask(str(gt_path))

        panel0 = img.copy()
        gcontours, _ = cv2.findContours((gt * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(panel0, gcontours, -1, (0, 255, 0), 2)
        axes[row_i, 0].imshow(panel0)
        axes[row_i, 0].set_ylabel(
            f"gap={r['gap_seg_minus_poly']:.3f}\n{r['morph_class']}", fontsize=10)

        res = model.predict(str(img_path), verbose=False)[0]
        panel1 = img.copy()
        panel2 = img.copy()
        if res.masks is not None and len(res.masks.data) > 0:
            pred = res.masks.data.cpu().numpy().max(axis=0)
            pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
            pred = (pred > 0.5).astype(np.uint8)

            mcontours, _ = cv2.findContours((pred * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(panel1, mcontours, -1, (0, 128, 255), 2)

            polys = mask_to_polygons_multi(pred, epsilon_factor=0.005)
            for poly in polys:
                cv2.polylines(panel2, [poly.astype(np.int32)], True, (255, 0, 255), 2)
        axes[row_i, 1].imshow(panel1)
        axes[row_i, 2].imshow(panel2)

        for col in range(3):
            axes[row_i, col].set_xticks([])
            axes[row_i, col].set_yticks([])
            if row_i == 0:
                axes[row_i, col].set_title(col_titles[col], fontsize=12)

    plt.tight_layout()
    fig_path = out_dir / "failure_case_figure.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    print(f"\nSaved -> {fig_path}")
    print(f"Saved -> {out_dir / 'failure_case_stats.csv'}")
    print(f"Saved -> {out_dir / f'failure_case_worst_{args.top_n}.csv'}")


if __name__ == "__main__":
    main()


