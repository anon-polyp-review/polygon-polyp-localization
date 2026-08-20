"""
11_qualitative_figure.py
==========================
Builds a qualitative comparison figure: for N sample images, shows
GT mask, predicted bbox, predicted seg mask, and predicted polygon overlaid
on the original image, side by side. Picks samples spanning simple/moderate/
complex morphology so the figure demonstrates the polygon's advantage on
irregular shapes.

Usage:
    python 11_qualitative_figure.py
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils_metrics import load_binary_mask, mask_to_polygons_multi, solidity_class

CVC_ROOT = r".\cvc_dataset"
RESULTS_DIR = r".\cvc_results"
CVC_SEG_DIR = os.path.join(CVC_ROOT, "Publication_Run", "cvc_seg")  # freshly trained, no shortcut for CVC
BBOX_DIR = os.path.join(CVC_ROOT, "Publication_Run", "cvc_bbox")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg_ckpt", default=os.path.join(CVC_SEG_DIR, "fold_1", "weights", "best.pt"))
    ap.add_argument("--bbox_ckpt", default=os.path.join(BBOX_DIR, "fold_1", "weights", "best.pt"))
    ap.add_argument("--images_dir", default=os.path.join(
        CVC_ROOT, "kfold_data_seg", "fold_1", "images", "val"))
    ap.add_argument("--masks_dir", default=os.path.join(CVC_ROOT, "masks"))
    ap.add_argument("--out_path", default=os.path.join(
        RESULTS_DIR, "qualitative_figure.png"))
    ap.add_argument("--n_per_class", type=int, default=2,
                     help="how many examples to show per morphology class (simple/moderate/complex)")
    args = ap.parse_args()

    from ultralytics import YOLO

    seg_model = YOLO(args.seg_ckpt)
    bbox_model = YOLO(args.bbox_ckpt)
    masks_dir = Path(args.masks_dir)
    images = sorted(Path(args.images_dir).glob("*"))

    # bucket val images by GT morphology class
    buckets = {"simple": [], "moderate": [], "complex": []}
    for img_path in images:
        gt_path = masks_dir / img_path.name
        if not gt_path.exists():
            gt_path = masks_dir / (img_path.stem + ".png")
        gt = load_binary_mask(str(gt_path))
        if gt is None or gt.sum() == 0:
            continue
        _, cls = solidity_class(gt)
        if cls:
            buckets[cls].append(img_path)

    selected = []
    for cls in ("simple", "moderate", "complex"):
        selected.extend([(p, cls) for p in buckets[cls][:args.n_per_class]])
    print(f"Selected {len(selected)} images: "
          f"{sum(1 for _, c in selected if c == 'simple')} simple, "
          f"{sum(1 for _, c in selected if c == 'moderate')} moderate, "
          f"{sum(1 for _, c in selected if c == 'complex')} complex")

    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 4 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Original + GT contour", "BBox prediction", "Seg mask prediction", "Polygon prediction"]

    for row, (img_path, cls) in enumerate(selected):
        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        gt_path = masks_dir / img_path.name
        if not gt_path.exists():
            gt_path = masks_dir / (img_path.stem + ".png")
        gt = load_binary_mask(str(gt_path))

        # --- col 0: GT contour on original ---
        panel0 = img.copy()
        contours, _ = cv2.findContours((gt * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(panel0, contours, -1, (0, 255, 0), 2)
        axes[row, 0].imshow(panel0)
        axes[row, 0].set_ylabel(f"{cls}", fontsize=12, fontweight="bold")

        # --- col 1: bbox prediction ---
        panel1 = img.copy()
        bres = bbox_model.predict(str(img_path), verbose=False)[0]
        if len(bres.boxes) > 0:
            best = bres.boxes[bres.boxes.conf.argmax()]
            x1, y1, x2, y2 = best.xyxy[0].cpu().numpy().astype(int)
            cv2.rectangle(panel1, (x1, y1), (x2, y2), (255, 0, 0), 2)
        axes[row, 1].imshow(panel1)

        # --- col 2 & 3: seg mask + polygon prediction ---
        sres = seg_model.predict(str(img_path), verbose=False)[0]
        panel2 = img.copy()
        panel3 = img.copy()
        if sres.masks is not None and len(sres.masks.data) > 0:
            pred = sres.masks.data.cpu().numpy().max(axis=0)
            pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
            pred = (pred > 0.5).astype(np.uint8)

            mcontours, _ = cv2.findContours((pred * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(panel2, mcontours, -1, (0, 128, 255), 2)

            polys = mask_to_polygons_multi(pred, epsilon_factor=0.005)
            for poly in polys:
                cv2.polylines(panel3, [poly.astype(np.int32)], True, (255, 0, 255), 2)
                for x, y in poly:
                    cv2.circle(panel3, (int(x), int(y)), 3, (255, 0, 255), -1)
        axes[row, 2].imshow(panel2)
        axes[row, 3].imshow(panel3)

        for col in range(4):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(col_titles[col], fontsize=12)

    plt.tight_layout()
    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out_path, dpi=200, bbox_inches="tight")
    print(f"\nSaved -> {args.out_path}")


if __name__ == "__main__":
    main()


