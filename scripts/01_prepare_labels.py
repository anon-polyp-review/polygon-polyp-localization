"""
01_prepare_labels.py
=====================
Convert a folder of binary GT masks into YOLO-format label files:
  - bbox_labels/<name>.txt        (class cx cy w h, normalized)
  - segmentation_labels/<name>.txt (class x1 y1 x2 y2 ... normalized polygon)

Run once per dataset (Kvasir-SEG and BKAI-IGH each need their own run --
the original notebooks only ever ran this for Kvasir-SEG, which is why
BKAI-IGH numbers in the paper draft have nothing behind them).

Usage:
    python 01_prepare_labels.py \
        --images_dir /path/to/kvasir/images \
        --masks_dir  /path/to/kvasir/masks \
        --out_dir    /path/to/kvasir \
        --epsilon_factor 0.002 --min_points 6
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils_metrics import load_binary_mask, mask_to_polygon


def make_bbox_label(mask: np.ndarray) -> str | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    h, w = mask.shape
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    cx = (x1 + x2) / 2 / w
    cy = (y1 + y2) / 2 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def make_seg_label(mask: np.ndarray, epsilon_factor: float, min_points: int) -> str | None:
    poly = mask_to_polygon(mask, epsilon_factor=epsilon_factor, min_points=min_points)
    if poly is None or len(poly) < 3:
        return None
    h, w = mask.shape
    coords = []
    for x, y in poly:
        coords.append(f"{x / w:.6f}")
        coords.append(f"{y / h:.6f}")
    return "0 " + " ".join(coords)


# Defaults match your notebook's Kvasir-SEG layout:
#   .\kvasir_dataset\images
#   .\kvasir_dataset\masks
KVASIR_ROOT = r".\kvasir_dataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", default=os.path.join(KVASIR_ROOT, "images"))
    ap.add_argument("--masks_dir", default=os.path.join(KVASIR_ROOT, "masks"))
    ap.add_argument("--out_dir", default=KVASIR_ROOT,
                     help="bbox_labels/ and segmentation_labels/ created here")
    ap.add_argument("--epsilon_factor", type=float, default=0.002,
                     help="RDP epsilon as fraction of contour perimeter for LABEL generation "
                          "(paper uses a different, larger epsilon_factor=0.005 at EVAL time -- "
                          "labels should be denser than the eval polygon so YOLO learns a good mask)")
    ap.add_argument("--min_points", type=int, default=6)
    args = ap.parse_args()

    bbox_dir = Path(args.out_dir) / "bbox_labels"
    seg_dir = Path(args.out_dir) / "segmentation_labels"
    bbox_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)

    mask_files = sorted(
        f for f in Path(args.masks_dir).glob("*") if f.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    print(f"Found {len(mask_files)} masks in {args.masks_dir}")

    n_bbox_ok, n_seg_ok, n_empty = 0, 0, 0
    for mf in tqdm(mask_files, desc="Building labels"):
        mask = load_binary_mask(str(mf))
        if mask is None or mask.sum() == 0:
            n_empty += 1
            continue

        stem = mf.stem
        bbox_line = make_bbox_label(mask)
        if bbox_line:
            (bbox_dir / f"{stem}.txt").write_text(bbox_line + "\n")
            n_bbox_ok += 1

        seg_line = make_seg_label(mask, args.epsilon_factor, args.min_points)
        if seg_line:
            (seg_dir / f"{stem}.txt").write_text(seg_line + "\n")
            n_seg_ok += 1

    print("=" * 50)
    print(f"bbox labels written : {n_bbox_ok}")
    print(f"seg labels written  : {n_seg_ok}")
    print(f"empty/skipped masks : {n_empty}")
    print(f"bbox_labels -> {bbox_dir}")
    print(f"segmentation_labels -> {seg_dir}")


if __name__ == "__main__":
    main()


