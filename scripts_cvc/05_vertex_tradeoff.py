"""
05_vertex_tradeoff.py
======================
Sweeps the RDP epsilon_factor and reports mean vertex count + Polygon-IoU
on a single fold's validation set (paper Table 6 / Section 4.6).

Usage:
    python 05_vertex_tradeoff.py \
        --model_ckpt /path/to/Publication_Run/seg_baseline/fold_1/weights/best.pt \
        --val_images_dir /path/to/cvc/kfold_data_seg/fold_1/images/val \
        --masks_dir /path/to/cvc/masks \
        --out_csv /path/to/Publication_Run/results/vertex_tradeoff_fold1.csv
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils_metrics import load_binary_mask, compute_iou, mask_to_polygons_multi, rasterize_polygons_multi

DEFAULT_EPSILONS = [0.001, 0.003, 0.005, 0.008, 0.012, 0.020]


# Defaults match your notebook's CVC-ClinicDB layout / the previous scripts' default outputs.
CVC_ROOT = r".\cvc_dataset"
RESULTS_DIR = r".\cvc_results"
CVC_SEG_DIR = os.path.join(CVC_ROOT, "Publication_Run", "cvc_seg")  # freshly trained, no shortcut for CVC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_ckpt", default=os.path.join(
        CVC_SEG_DIR, "fold_1", "weights", "best.pt"))
    ap.add_argument("--val_images_dir", default=os.path.join(
        CVC_ROOT, "kfold_data_seg", "fold_1", "images", "val"))
    ap.add_argument("--masks_dir", default=os.path.join(CVC_ROOT, "masks"))
    ap.add_argument("--out_csv", default=os.path.join(
        RESULTS_DIR, "vertex_tradeoff.csv"))
    ap.add_argument("--epsilons", type=float, nargs="+", default=DEFAULT_EPSILONS)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model_ckpt)

    val_images = sorted(Path(args.val_images_dir).glob("*"))
    masks_dir = Path(args.masks_dir)

    # cache each image's predicted mask once (independent of epsilon)
    cache = []
    for img_path in tqdm(val_images, desc="Running inference"):
        gt_path = masks_dir / img_path.name
        if not gt_path.exists():
            gt_path = masks_dir / (img_path.stem + ".png")
        gt = load_binary_mask(str(gt_path))
        if gt is None:
            continue
        h, w = gt.shape
        res = model.predict(str(img_path), verbose=False)[0]
        if res.masks is not None and len(res.masks.data) > 0:
            pred = res.masks.data.cpu().numpy().max(axis=0)
            pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
            pred = (pred > 0.5).astype(np.uint8)
        else:
            pred = np.zeros((h, w), dtype=np.uint8)
        cache.append((pred, gt))

    rows = []
    for eps in args.epsilons:
        ious, verts = [], []
        for pred, gt in cache:
            polys = mask_to_polygons_multi(pred, epsilon_factor=eps)
            poly_mask = rasterize_polygons_multi(polys, gt.shape)
            ious.append(compute_iou(poly_mask, gt))
            verts.append(sum(len(p) for p in polys))
        rows.append({
            "epsilon_factor": eps,
            "mean_iou": float(np.mean(ious)),
            "mean_vertices": float(np.mean(verts)),
        })
        print(f"eps={eps:.3f}  mIoU={rows[-1]['mean_iou']:.3f}  verts={rows[-1]['mean_vertices']:.1f}")

    df = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"\nSaved -> {args.out_csv}")


if __name__ == "__main__":
    main()


