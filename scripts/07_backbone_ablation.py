"""
07_backbone_ablation.py
=========================
Evaluates the nano/small/medium YOLOv8-seg checkpoints you ALREADY trained
(phase1_baseline / training_seg_small_best / training_seg_medium_best) on
the SAME kfold_data_seg splits, and reports mask-IoU, polygon-IoU, and
parameter count for each -- turning "we use a 3.3M nano model" into a
demonstrated accuracy-vs-size Pareto curve for Table 4.

No retraining. Confirmed via notebook inspection: all three backbone sizes
were trained on kvasir_dataset\\kfold_data_seg, built with the identical
KFold(n_splits=5, shuffle=True, random_state=42) split.

Usage (defaults match your actual folder layout):
    python 07_backbone_ablation.py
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
from utils_metrics import load_binary_mask, compute_iou, compute_dice, mask_to_polygons_multi, rasterize_polygons_multi

KVASIR_ROOT = r".\kvasir_dataset"

# name -> directory containing fold_1..fold_5/weights/best.pt (note: differing
# subfolder-name conventions across your original notebook cells)
DEFAULT_BACKBONES = {
    "nano":   {"dir": r".\Publication_Run\phase1_baseline",
               "fold_prefix": "fold_"},
    "small":  {"dir": os.path.join(KVASIR_ROOT, "training_seg_small_best"),
               "fold_prefix": "seg_small_best_fold_"},
    "medium": {"dir": os.path.join(KVASIR_ROOT, "training_seg_medium_best"),
               "fold_prefix": "seg_medium_best_fold_"},
}


def count_params(model) -> float:
    """Return trainable parameter count in millions."""
    return sum(p.numel() for p in model.model.parameters()) / 1e6


def eval_backbone(name: str, cfg: dict, kfold_dir: Path, masks_dir: Path,
                   n_folds: int, epsilon_factor: float):
    from ultralytics import YOLO

    fold_scores = []
    n_params = None
    for fold in range(1, n_folds + 1):
        ckpt = Path(cfg["dir"]) / f"{cfg['fold_prefix']}{fold}" / "weights" / "best.pt"
        if not ckpt.exists():
            print(f"  [WARN] missing checkpoint for {name} fold {fold}: {ckpt}")
            continue
        model = YOLO(str(ckpt))
        if n_params is None:
            n_params = count_params(model)

        val_dir = kfold_dir / f"fold_{fold}" / "images" / "val"
        val_images = sorted(val_dir.glob("*"))

        seg_ious, poly_ious = [], []
        for img_path in tqdm(val_images, desc=f"  {name} fold {fold}", leave=False):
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

            seg_ious.append(compute_iou(pred, gt))

            polys = mask_to_polygons_multi(pred, epsilon_factor=epsilon_factor)
            poly_mask = rasterize_polygons_multi(polys, (h, w))
            poly_ious.append(compute_iou(poly_mask, gt))

        fold_scores.append({
            "fold": fold,
            "seg_iou": float(np.mean(seg_ious)) if seg_ious else float("nan"),
            "poly_iou": float(np.mean(poly_ious)) if poly_ious else float("nan"),
        })

    return fold_scores, n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kfold_dir", default=os.path.join(KVASIR_ROOT, "kfold_data_seg"))
    ap.add_argument("--masks_dir", default=os.path.join(KVASIR_ROOT, "masks"))
    ap.add_argument("--out_csv", default=os.path.join(
        KVASIR_ROOT, "Publication_Run", "kvasir_results", "backbone_ablation.csv"))
    ap.add_argument("--epsilon_factor", type=float, default=0.005)
    ap.add_argument("--n_folds", type=int, default=5)
    args = ap.parse_args()

    kfold_dir = Path(args.kfold_dir)
    masks_dir = Path(args.masks_dir)

    rows = []
    for name, cfg in DEFAULT_BACKBONES.items():
        print(f"\n{'=' * 20} {name.upper()} {'=' * 20}")
        fold_scores, n_params = eval_backbone(name, cfg, kfold_dir, masks_dir, args.n_folds, args.epsilon_factor)
        if not fold_scores:
            print(f"  [SKIP] no checkpoints found for {name} -- check DEFAULT_BACKBONES paths")
            continue
        df = pd.DataFrame(fold_scores)
        seg_mean, seg_std = df["seg_iou"].mean(), df["seg_iou"].std(ddof=1)
        poly_mean, poly_std = df["poly_iou"].mean(), df["poly_iou"].std(ddof=1)
        rows.append({
            "backbone": name,
            "params_M": round(n_params, 2) if n_params else None,
            "seg_iou_mean": seg_mean, "seg_iou_std": seg_std,
            "poly_iou_mean": poly_mean, "poly_iou_std": poly_std,
            "iou_per_param": round(poly_mean / n_params, 4) if n_params else None,
        })
        print(f"  {name}: params={n_params:.2f}M  seg_iou={seg_mean:.4f}+/-{seg_std:.4f}  "
              f"poly_iou={poly_mean:.4f}+/-{poly_std:.4f}")

    out_df = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)

    print("\n" + "=" * 60)
    print("BACKBONE ABLATION SUMMARY (accuracy vs parameter count)")
    print("=" * 60)
    print(out_df.to_string(index=False))
    print(f"\nSaved -> {args.out_csv}")


if __name__ == "__main__":
    main()


