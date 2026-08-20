"""
09_vertex_tradeoff_allfolds.py
================================
Same idea as 05_vertex_tradeoff.py, but averages the epsilon sweep across
ALL 5 folds (using phase1_baseline's 5 checkpoints) instead of just fold 1,
giving Table 6 a proper mean +/- std per epsilon value instead of one
fold's noise. No retraining -- reuses phase1_baseline checkpoints.

Usage:
    python 09_vertex_tradeoff_allfolds.py
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils_metrics import load_binary_mask, compute_iou, mask_to_polygons_multi, rasterize_polygons_multi

CVC_ROOT = r".\cvc_dataset"
RESULTS_DIR = r".\cvc_results"
CVC_SEG_DIR = os.path.join(CVC_ROOT, "Publication_Run", "cvc_seg")  # freshly trained, no shortcut for CVC

DEFAULT_EPSILONS = [0.001, 0.003, 0.005, 0.008, 0.012, 0.020]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg_model_dir", default=CVC_SEG_DIR)
    ap.add_argument("--kfold_dir", default=os.path.join(CVC_ROOT, "kfold_data_seg"))
    ap.add_argument("--masks_dir", default=os.path.join(CVC_ROOT, "masks"))
    ap.add_argument("--out_csv", default=os.path.join(
        RESULTS_DIR, "vertex_tradeoff_5fold.csv"))
    ap.add_argument("--epsilons", type=float, nargs="+", default=DEFAULT_EPSILONS)
    ap.add_argument("--n_folds", type=int, default=5)
    args = ap.parse_args()

    from ultralytics import YOLO

    kfold_dir = Path(args.kfold_dir)
    masks_dir = Path(args.masks_dir)

    # per-epsilon list of per-fold mean IoU / mean vertex count
    per_eps_fold_iou = {eps: [] for eps in args.epsilons}
    per_eps_fold_verts = {eps: [] for eps in args.epsilons}

    for fold in range(1, args.n_folds + 1):
        ckpt = Path(args.seg_model_dir) / f"fold_{fold}" / "weights" / "best.pt"
        if not ckpt.exists():
            print(f"[WARN] missing checkpoint for fold {fold}: {ckpt} -- skipping")
            continue
        model = YOLO(str(ckpt))

        val_dir = kfold_dir / f"fold_{fold}" / "images" / "val"
        val_images = sorted(val_dir.glob("*"))

        cache = []
        for img_path in tqdm(val_images, desc=f"  fold {fold} inference", leave=False):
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

        for eps in args.epsilons:
            ious, verts = [], []
            for pred, gt in cache:
                polys = mask_to_polygons_multi(pred, epsilon_factor=eps)
                poly_mask = rasterize_polygons_multi(polys, gt.shape)
                ious.append(compute_iou(poly_mask, gt))
                verts.append(sum(len(p) for p in polys))
            per_eps_fold_iou[eps].append(float(np.mean(ious)))
            per_eps_fold_verts[eps].append(float(np.mean(verts)))

        print(f"  fold {fold} done")

    rows = []
    for eps in args.epsilons:
        iou_vals = per_eps_fold_iou[eps]
        vert_vals = per_eps_fold_verts[eps]
        rows.append({
            "epsilon_factor": eps,
            "mean_iou": float(np.mean(iou_vals)),
            "std_iou": float(np.std(iou_vals, ddof=1)) if len(iou_vals) > 1 else 0.0,
            "mean_vertices": float(np.mean(vert_vals)),
            "std_vertices": float(np.std(vert_vals, ddof=1)) if len(vert_vals) > 1 else 0.0,
            "n_folds": len(iou_vals),
        })
        print(f"eps={eps:.3f}  mIoU={rows[-1]['mean_iou']:.4f}+/-{rows[-1]['std_iou']:.4f}  "
              f"verts={rows[-1]['mean_vertices']:.1f}+/-{rows[-1]['std_vertices']:.1f}")

    df = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"\nSaved -> {args.out_csv}")


if __name__ == "__main__":
    main()


