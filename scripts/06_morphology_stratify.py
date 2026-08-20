"""
06_morphology_stratify.py
===========================
Buckets each GT polyp by convex-hull solidity (simple/moderate/complex,
Section 3.4) and reports mean bbox/seg/polygon IoU per bucket
(paper Table 5).

Reuses the per-image results CSV produced by 04_evaluate.py, plus the
original GT masks (to compute solidity), so run 04_evaluate.py first.

Usage:
    python 06_morphology_stratify.py \
        --per_image_csv /path/to/Publication_Run/results/per_image_results.csv \
        --masks_dir /path/to/kvasir/masks \
        --out_csv /path/to/Publication_Run/results/morphology_stratified.csv
"""
import argparse
import os
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils_metrics import load_binary_mask, solidity_class

# Defaults match your notebook's Kvasir-SEG layout / the previous scripts' default outputs.
KVASIR_ROOT = r".\kvasir_dataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_image_csv", default=os.path.join(
        KVASIR_ROOT, "Publication_Run", "kvasir_results", "per_image_results.csv"))
    ap.add_argument("--masks_dir", default=os.path.join(KVASIR_ROOT, "masks"))
    ap.add_argument("--out_csv", default=os.path.join(
        KVASIR_ROOT, "Publication_Run", "kvasir_results", "morphology_stratified.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.per_image_csv)
    masks_dir = Path(args.masks_dir)

    classes = []
    solidities = []
    for name in df["image"]:
        gt_path = masks_dir / name
        if not gt_path.exists():
            gt_path = masks_dir / (Path(name).stem + ".png")
        gt = load_binary_mask(str(gt_path))
        if gt is None:
            classes.append(None)
            solidities.append(None)
            continue
        s, c = solidity_class(gt)
        classes.append(c)
        solidities.append(s)

    df["solidity"] = solidities
    df["morph_class"] = classes
    df = df.dropna(subset=["morph_class"])

    agg_cols = [c for c in ("bbox_iou", "seg_iou", "poly_iou") if c in df.columns]
    summary = (
        df.groupby("morph_class")[agg_cols]
        .agg(["mean", "count"])
        .reindex(["simple", "moderate", "complex"])
    )

    if "bbox_iou" in agg_cols and "poly_iou" in agg_cols:
        gain = (
            df.groupby("morph_class").apply(lambda g: (g["poly_iou"] - g["bbox_iou"]).mean())
            .reindex(["simple", "moderate", "complex"])
        )
        summary[("gain_poly_minus_bbox", "mean")] = gain

    print(summary)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_csv)
    print(f"\nSaved -> {args.out_csv}")


if __name__ == "__main__":
    main()


