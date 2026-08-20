"""
13_diagnose_worst_cases.py
============================
07-12 established that the polygon-vs-mask IoU gap is NOT explained by
shape complexity (solidity) or vertex count (both near-zero correlation,
r<0.08). This checks a specific mechanical hypothesis instead: does
mask_to_polygon's "take only the largest contour" logic drop a real
second region of the predicted mask, explaining the gap on otherwise
simple/convex polyps?

Reads failure_case_worst_N.csv (from 12_failure_case_analysis.py) and,
for each of those images, reports: number of separate contours in the
predicted mask, area of the largest vs. total predicted area, and predicted
mask area vs GT area (to catch under/over-segmentation as an alternate cause).

Usage:
    python 13_diagnose_worst_cases.py
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils_metrics import load_binary_mask

KVASIR_ROOT = r".\kvasir_dataset"
PHASE1_SEG_DIR = r".\Publication_Run\phase1_baseline"
RESULTS_DIR = os.path.join(KVASIR_ROOT, "Publication_Run", "kvasir_results")


def find_image(kfold_dir: Path, fold: int, name: str):
    for split in ("val", "train"):
        p = kfold_dir / f"fold_{fold}" / "images" / split / name
        if p.exists():
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worst_csv", default=os.path.join(RESULTS_DIR, "failure_case_worst_8.csv"))
    ap.add_argument("--kfold_dir", default=os.path.join(KVASIR_ROOT, "kfold_data_seg"))
    ap.add_argument("--masks_dir", default=os.path.join(KVASIR_ROOT, "masks"))
    ap.add_argument("--seg_model_dir", default=PHASE1_SEG_DIR)
    ap.add_argument("--out_csv", default=os.path.join(RESULTS_DIR, "worst_case_diagnosis.csv"))
    args = ap.parse_args()

    from ultralytics import YOLO

    df = pd.read_csv(args.worst_csv)
    kfold_dir = Path(args.kfold_dir)
    masks_dir = Path(args.masks_dir)
    model_cache = {}

    rows = []
    for _, r in df.iterrows():
        fold = int(r["fold"])
        img_path = find_image(kfold_dir, fold, r["image"])
        if img_path is None:
            print(f"[WARN] could not locate {r['image']} (fold {fold})")
            continue

        if fold not in model_cache:
            ckpt = Path(args.seg_model_dir) / f"fold_{fold}" / "weights" / "best.pt"
            model_cache[fold] = YOLO(str(ckpt))
        model = model_cache[fold]

        gt_path = masks_dir / r["image"]
        if not gt_path.exists():
            gt_path = masks_dir / (Path(r["image"]).stem + ".png")
        gt = load_binary_mask(str(gt_path))
        h, w = gt.shape

        res = model.predict(str(img_path), verbose=False)[0]
        if res.masks is None or len(res.masks.data) == 0:
            print(f"[WARN] no prediction for {r['image']}")
            continue

        n_instances = len(res.masks.data)  # how many separate instances YOLO detected
        pred = res.masks.data.cpu().numpy().max(axis=0)
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
        pred = (pred > 0.5).astype(np.uint8)

        contours, _ = cv2.findContours((pred * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        n_contours = len(contours)
        areas = sorted([cv2.contourArea(c) for c in contours], reverse=True)
        total_area = sum(areas) if areas else 0
        largest_area = areas[0] if areas else 0
        pct_area_in_largest = (largest_area / total_area * 100) if total_area > 0 else 0

        rows.append({
            "image": r["image"],
            "gap_seg_minus_poly": r["gap_seg_minus_poly"],
            "n_yolo_instances": n_instances,
            "n_mask_contours": n_contours,
            "pct_pred_area_in_largest_contour": round(pct_area_in_largest, 1),
            "pred_mask_area_px": int(pred.sum()),
            "gt_mask_area_px": int(gt.sum()),
            "pred_over_gt_area_ratio": round(pred.sum() / max(gt.sum(), 1), 3),
        })

    out_df = pd.DataFrame(rows)
    print("\n" + "=" * 100)
    print("WORST-CASE DIAGNOSIS")
    print("=" * 100)
    print(out_df.to_string(index=False))

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"\nSaved -> {args.out_csv}")

    if len(out_df) > 0:
        multi_contour_pct = (out_df["n_mask_contours"] > 1).mean() * 100
        print(f"\n{multi_contour_pct:.0f}% of worst-gap cases have a multi-contour predicted mask.")
        print("If this is high, the 'largest contour only' logic in mask_to_polygon is the real cause")
        print("of the gap -- worth fixing (e.g. union of top-2 contours) or at least disclosing as a")
        print("known limitation of the current RDP pipeline, rather than attributing the gap to shape")
        print("complexity (which the correlation data does NOT support).")


if __name__ == "__main__":
    main()


