"""
04_evaluate.py
===============
Evaluates trained seg models (and optionally matching bbox models) across
all 5 folds and produces the paper's Table 1 + Table 7 numbers CORRECTLY:

  * Per image: bbox-IoU/Dice, seg-mask-IoU/Dice/HD95, polygon-IoU/Dice/HD95,
    polygon vertex count.
  * Per fold: mean of the above over that fold's val images (this is the
    "sample" for cross-validation, NOT individual images).
  * Final "mean +/- std" reported in the paper = mean/std of the 5
    PER-FOLD MEANS, not of all 1000 image-level scores. The original
    notebook computed std over all images (cell 36: 0.807 +/- 0.248),
    which is a different, much noisier number than what a "5-fold CV"
    table is supposed to report and does not match the paper's tables.
  * Paired two-sided t-test (5 paired fold-level samples) for
    Polygon-vs-BBox and Polygon-vs-Seg, replacing the paper's "[FILL]".

Usage:
    python 04_evaluate.py \
        --kfold_dir /path/to/kvasir/kfold_data_seg \
        --seg_model_dir /path/to/Publication_Run/seg_baseline \
        --bbox_model_dir /path/to/Publication_Run/bbox_baseline \
        --masks_dir /path/to/kvasir/masks \
        --out_dir /path/to/Publication_Run/results \
        --epsilon_factor 0.005
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils_metrics import (
    load_binary_mask, compute_iou, compute_dice, compute_hd95,
    mask_to_polygons_multi, rasterize_polygons_multi, bbox_mask_from_polygon,
)


def eval_fold(seg_model, bbox_model, fold_dir: Path, masks_dir: Path, epsilon_factor: float):
    from ultralytics import YOLO  # noqa (already imported by caller, kept for clarity)

    val_images = sorted((fold_dir / "images" / "val").glob("*"))
    rows = []
    for img_path in tqdm(val_images, desc=f"  {fold_dir.name}", leave=False):
        gt_path = masks_dir / img_path.name
        if not gt_path.exists():
            gt_path = masks_dir / (img_path.stem + ".png")
        gt = load_binary_mask(str(gt_path))
        if gt is None:
            continue
        h, w = gt.shape

        row = {"image": img_path.name}

        # --- segmentation model: mask + polygon(from mask) ---
        seg_res = seg_model.predict(str(img_path), verbose=False)[0]
        if seg_res.masks is not None and len(seg_res.masks.data) > 0:
            # union of all predicted instance masks, resized to GT resolution
            pred_mask = seg_res.masks.data.cpu().numpy().max(axis=0)
            pred_mask = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            pred_mask = (pred_mask > 0.5).astype(np.uint8)
        else:
            pred_mask = np.zeros((h, w), dtype=np.uint8)

        row["seg_iou"] = compute_iou(pred_mask, gt)
        row["seg_dice"] = compute_dice(pred_mask, gt)
        row["seg_hd95"] = compute_hd95(pred_mask, gt)

        polys = mask_to_polygons_multi(pred_mask, epsilon_factor=epsilon_factor)
        poly_mask = rasterize_polygons_multi(polys, (h, w))
        row["poly_iou"] = compute_iou(poly_mask, gt)
        row["poly_dice"] = compute_dice(poly_mask, gt)
        row["poly_hd95"] = compute_hd95(poly_mask, gt)
        row["n_vertices"] = sum(len(p) for p in polys)
        row["n_polygons"] = len(polys)

        # --- bbox model (optional): rectangle-as-mask ---
        if bbox_model is not None:
            bbox_res = bbox_model.predict(str(img_path), verbose=False)[0]
            if len(bbox_res.boxes) > 0:
                # take highest-confidence box
                best = bbox_res.boxes[bbox_res.boxes.conf.argmax()]
                x1, y1, x2, y2 = best.xyxy[0].cpu().numpy()
                bbox_mask = np.zeros((h, w), dtype=np.uint8)
                bbox_mask[int(y1):int(y2), int(x1):int(x2)] = 1
            else:
                bbox_mask = np.zeros((h, w), dtype=np.uint8)
            row["bbox_iou"] = compute_iou(bbox_mask, gt)
            row["bbox_dice"] = compute_dice(bbox_mask, gt)

        rows.append(row)

    return pd.DataFrame(rows)


# Defaults match your notebook's Kvasir-SEG layout / the previous scripts' default outputs.
KVASIR_ROOT = r".\kvasir_dataset"

# IMPORTANT: seg_model_dir defaults to your EXISTING Publication_Run/phase1_baseline
# checkpoints (already trained: 250 epochs, imgsz 800, 5 folds, all best.pt present).
# Confirmed by reading phase1_train.py directly: it trains on
# kvasir_dataset\kfold_data_seg using KFold(n_splits=5, shuffle=True, random_state=42)
# on the sorted images/ listing -- IDENTICAL split logic to kfold_data_bbox used for
# kvasir_bbox. Fold assignment depends only on filenames + this seed, so the two
# checkpoint sets share the same 5 val splits with zero leakage. No retraining needed.
PHASE1_SEG_DIR = r".\Publication_Run\phase1_baseline"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kfold_dir", default=os.path.join(KVASIR_ROOT, "kfold_data_seg"))
    ap.add_argument("--seg_model_dir", default=PHASE1_SEG_DIR,
                     help="dir containing fold_1..fold_5/weights/best.pt")
    ap.add_argument("--bbox_model_dir", default=os.path.join(KVASIR_ROOT, "Publication_Run", "kvasir_bbox"))
    ap.add_argument("--masks_dir", default=os.path.join(KVASIR_ROOT, "masks"),
                     help="original full-resolution GT masks")
    ap.add_argument("--out_dir", default=os.path.join(KVASIR_ROOT, "Publication_Run", "kvasir_results"))
    ap.add_argument("--epsilon_factor", type=float, default=0.005)
    ap.add_argument("--n_folds", type=int, default=5)
    args = ap.parse_args()

    from ultralytics import YOLO

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = Path(args.masks_dir)
    kfold_dir = Path(args.kfold_dir)

    all_image_rows = []
    fold_means = []  # one dict per fold: {"fold": i, "seg_iou": mean, "poly_iou": mean, ...}

    for fold in range(1, args.n_folds + 1):
        print(f"\n{'=' * 20} Evaluating fold {fold}/{args.n_folds} {'=' * 20}")
        seg_ckpt = Path(args.seg_model_dir) / f"fold_{fold}" / "weights" / "best.pt"
        seg_model = YOLO(str(seg_ckpt))

        bbox_model = None
        if args.bbox_model_dir:
            bbox_ckpt = Path(args.bbox_model_dir) / f"fold_{fold}" / "weights" / "best.pt"
            if bbox_ckpt.exists():
                bbox_model = YOLO(str(bbox_ckpt))

        fold_dir = kfold_dir / f"fold_{fold}"
        df = eval_fold(seg_model, bbox_model, fold_dir, masks_dir, args.epsilon_factor)
        df["fold"] = fold
        all_image_rows.append(df)

        numeric_cols = [c for c in df.columns if c not in ("image", "fold")]
        fold_means.append({"fold": fold, **df[numeric_cols].mean(numeric_only=True).to_dict()})

    image_df = pd.concat(all_image_rows, ignore_index=True)
    image_df.to_csv(out_dir / "per_image_results.csv", index=False)

    fold_df = pd.DataFrame(fold_means)
    fold_df.to_csv(out_dir / "per_fold_means.csv", index=False)

    # ---- CORRECT 5-fold summary: mean/std ACROSS the 5 fold-level means ----
    summary_cols = [c for c in fold_df.columns if c != "fold"]
    summary = {
        "metric": summary_cols,
        "mean": [fold_df[c].mean() for c in summary_cols],
        "std": [fold_df[c].std(ddof=1) for c in summary_cols],
    }
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out_dir / "5fold_summary_mean_std.csv", index=False)

    print("\n" + "=" * 60)
    print("5-FOLD CV SUMMARY (mean +/- std across the 5 fold-level means)")
    print("=" * 60)
    for _, r in summary_df.iterrows():
        print(f"  {r['metric']:<14s} = {r['mean']:.4f} +/- {r['std']:.4f}")

    # ---- paired t-tests on the 5 fold-level scores (replaces paper's [FILL]) ----
    ttest_rows = []
    if "bbox_iou" in fold_df.columns:
        t, p = stats.ttest_rel(fold_df["poly_iou"], fold_df["bbox_iou"])
        ttest_rows.append({"comparison": "Polygon vs BBox (IoU)", "t_stat": t, "p_value": p})
    if "seg_iou" in fold_df.columns:
        t, p = stats.ttest_rel(fold_df["poly_iou"], fold_df["seg_iou"])
        ttest_rows.append({"comparison": "Polygon vs Seg (IoU)", "t_stat": t, "p_value": p})
    ttest_df = pd.DataFrame(ttest_rows)
    ttest_df.to_csv(out_dir / "paired_ttests.csv", index=False)

    print("\nPaired t-tests (5 fold-level samples, two-sided):")
    for _, r in ttest_df.iterrows():
        print(f"  {r['comparison']:<28s} t={r['t_stat']:.3f}  p={r['p_value']:.4g}")

    print(f"\nAll outputs written to {out_dir}")
    print("NOTE: with n=5 paired samples, t-tests have very low power -- treat")
    print("p-values as indicative, not as rigorous statistical proof, and say so in the paper.")


if __name__ == "__main__":
    main()


