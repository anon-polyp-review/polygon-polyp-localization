r"""
03_evaluate_fixed.py
======================
Evaluates the fixed-split bbox and seg models (trained by 02_train_fixed.py)
on the held-out test set only -- a single train/test evaluation, matching
the published-literature protocol, rather than 5-fold CV.

Bonus over the 5-fold results: because this evaluates on ~100 (Kvasir-SEG)
or ~62 (CVC-ClinicDB) individual test IMAGES rather than 5 fold-level
means, the paired significance tests here have far more statistical power
than the n=5 tests used elsewhere in this project (the Wilcoxon test's
n=5 floor of p=0.0625 does not apply here).

Usage:
    python 03_evaluate_fixed.py \
        --split_data_dir ".\fixedsplit_experiment\kvasir\split_data" \
        --seg_model ".\fixedsplit_experiment\kvasir\checkpoints_seg\run\weights\best.pt" \
        --bbox_model ".\fixedsplit_experiment\kvasir\checkpoints_bbox\run\weights\best.pt" \
        --masks_dir ".\kvasir_dataset\masks" \
        --out_dir ".\fixedsplit_experiment\kvasir\results"
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# reuse the exact same, already-verified metric code used by the 5-fold pipelines
from utils_metrics import (
    load_binary_mask, compute_iou, compute_dice, compute_hd95,
    mask_to_polygons_multi, rasterize_polygons_multi,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_data_dir", required=True, help="output dir from 01_make_fixed_split.py")
    ap.add_argument("--seg_model", required=True)
    ap.add_argument("--bbox_model", required=True)
    ap.add_argument("--masks_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epsilon_factor", type=float, default=0.005)
    ap.add_argument("--gpu", type=int, default=0, help="which physical GPU to use -- set differently per parallel run")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from ultralytics import YOLO
    import torch
    print(f"GPU  : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} (physical device {args.gpu})")

    seg_model = YOLO(args.seg_model)
    bbox_model = YOLO(args.bbox_model)
    masks_dir = Path(args.masks_dir)

    test_images = sorted((Path(args.split_data_dir) / "seg" / "images" / "test").glob("*"))
    print(f"Evaluating {len(test_images)} held-out test images")

    rows = []
    for img_path in tqdm(test_images, desc="Evaluating"):
        gt_path = masks_dir / img_path.name
        if not gt_path.exists():
            gt_path = masks_dir / (img_path.stem + ".png")
        gt = load_binary_mask(str(gt_path))
        if gt is None:
            continue
        h, w = gt.shape
        row = {"image": img_path.name}

        # segmentation + polygon (multi-instance-aware, same fix as the 5-fold pipeline)
        seg_res = seg_model.predict(str(img_path), verbose=False)[0]
        if seg_res.masks is not None and len(seg_res.masks.data) > 0:
            pred_mask = seg_res.masks.data.cpu().numpy().max(axis=0)
            pred_mask = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            pred_mask = (pred_mask > 0.5).astype(np.uint8)
        else:
            pred_mask = np.zeros((h, w), dtype=np.uint8)

        row["seg_iou"] = compute_iou(pred_mask, gt)
        row["seg_dice"] = compute_dice(pred_mask, gt)
        row["seg_hd95"] = compute_hd95(pred_mask, gt)

        polys = mask_to_polygons_multi(pred_mask, epsilon_factor=args.epsilon_factor)
        poly_mask = rasterize_polygons_multi(polys, (h, w))
        row["poly_iou"] = compute_iou(poly_mask, gt)
        row["poly_dice"] = compute_dice(poly_mask, gt)
        row["poly_hd95"] = compute_hd95(poly_mask, gt)
        row["n_vertices"] = sum(len(p) for p in polys)

        # bbox
        bbox_res = bbox_model.predict(str(img_path), verbose=False)[0]
        if len(bbox_res.boxes) > 0:
            best = bbox_res.boxes[bbox_res.boxes.conf.argmax()]
            x1, y1, x2, y2 = best.xyxy[0].cpu().numpy()
            bbox_mask = np.zeros((h, w), dtype=np.uint8)
            bbox_mask[int(y1):int(y2), int(x1):int(x2)] = 1
        else:
            bbox_mask = np.zeros((h, w), dtype=np.uint8)
        row["bbox_iou"] = compute_iou(bbox_mask, gt)
        row["bbox_dice"] = compute_dice(bbox_mask, gt)

        rows.append(row)

    df = pd.DataFrame(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_image_results_fixedsplit.csv", index=False)

    summary_cols = ["seg_iou", "seg_dice", "seg_hd95", "poly_iou", "poly_dice", "poly_hd95",
                     "n_vertices", "bbox_iou", "bbox_dice"]
    summary = pd.DataFrame({
        "metric": summary_cols,
        "mean": [df[c].mean() for c in summary_cols],
        "std": [df[c].std(ddof=1) for c in summary_cols],
    })
    summary.to_csv(out_dir / "summary_fixedsplit.csv", index=False)

    print("\n" + "=" * 60)
    print(f"FIXED-SPLIT TEST SET SUMMARY (n={len(df)} images, single train/test run)")
    print("=" * 60)
    for _, r in summary.iterrows():
        print(f"  {r['metric']:<12s} = {r['mean']:.4f} +/- {r['std']:.4f}")

    # paired tests on individual TEST IMAGES (n=100 or n=62, not n=5 folds --
    # much higher statistical power than the 5-fold results elsewhere in this project)
    ttest_rows = []
    for label, a, b in [
        ("Polygon vs BBox (IoU)", df["poly_iou"], df["bbox_iou"]),
        ("Polygon vs Seg (IoU)", df["poly_iou"], df["seg_iou"]),
    ]:
        t_stat, t_p = stats.ttest_rel(a, b)
        w_stat, w_p = stats.wilcoxon(a, b)
        ttest_rows.append({"comparison": label, "n": len(a), "mean_diff": float((a - b).mean()),
                            "ttest_t": t_stat, "ttest_p": t_p, "wilcoxon_stat": w_stat, "wilcoxon_p": w_p})
    ttest_df = pd.DataFrame(ttest_rows)
    ttest_df.to_csv(out_dir / "significance_fixedsplit.csv", index=False)

    print(f"\nPaired tests on {len(df)} individual test images (not fold-level, much higher power):")
    for _, r in ttest_df.iterrows():
        print(f"  {r['comparison']:<28s} t={r['ttest_t']:.3f} p={r['ttest_p']:.4g}  |  "
              f"Wilcoxon p={r['wilcoxon_p']:.4g}")

    print(f"\nAll outputs written to {out_dir}")


if __name__ == "__main__":
    main()


