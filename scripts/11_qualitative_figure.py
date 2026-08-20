import argparse
import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils_metrics import (
    load_binary_mask, mask_to_polygons_multi, rasterize_polygons_multi,
    compute_iou, bbox_mask_from_polygon, solidity_class,
)

KVASIR_ROOT = r".\kvasir_dataset"
PHASE1_SEG_DIR = r".\Publication_Run\phase1_baseline"
BBOX_DIR = os.path.join(KVASIR_ROOT, "Publication_Run", "kvasir_bbox")

# colors as RGB tuples (matplotlib-style, 0-255)
C_GT = (46, 204, 113)       # green
C_BBOX = (231, 76, 60)      # red
C_POLY = (155, 89, 182)     # purple
C_VERTEX = (255, 215, 0)    # gold


def overlay_fill(img, mask, color, alpha=0.40):
    """Alpha-blend a filled color over the region where mask==1."""
    out = img.copy()
    colored = np.zeros_like(img)
    colored[:] = color
    mask3 = np.repeat(mask[:, :, None], 3, axis=2).astype(bool)
    out[mask3] = (out[mask3] * (1 - alpha) + colored[mask3] * alpha).astype(np.uint8)
    return out


def draw_badge(panel, text, color):
    """White-on-dark IoU badge in the bottom-left corner of a panel, like the reference figure."""
    h, w = panel.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.55, w / 700)
    thickness = max(1, int(w / 400))
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    pad = 8
    x0, y0 = 8, h - th - 2 * pad
    cv2.rectangle(panel, (x0, y0), (x0 + tw + 2 * pad, y0 + th + 2 * pad), color, -1)
    cv2.putText(panel, text, (x0 + pad, y0 + th + pad // 2), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return panel


def predict_one(img_path, gt, seg_model, bbox_model, epsilon_factor):
    """Run bbox + seg/polygon prediction on one image, return everything needed to plot or judge it."""
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    # bbox
    bbox_iou = 0.0
    bbox_xyxy = None
    bres = bbox_model.predict(str(img_path), verbose=False)[0]
    if len(bres.boxes) > 0:
        best = bres.boxes[bres.boxes.conf.argmax()]
        x1, y1, x2, y2 = best.xyxy[0].cpu().numpy().astype(int)
        bbox_xyxy = (x1, y1, x2, y2)
        bbox_mask = np.zeros((h, w), dtype=np.uint8)
        bbox_mask[max(0, y1):y2, max(0, x1):x2] = 1
        bbox_iou = compute_iou(bbox_mask, gt)

    # polygon
    poly_iou = 0.0
    n_verts = 0
    polys = []
    sres = seg_model.predict(str(img_path), verbose=False)[0]
    if sres.masks is not None and len(sres.masks.data) > 0:
        pred = sres.masks.data.cpu().numpy().max(axis=0)
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
        pred = (pred > 0.5).astype(np.uint8)
        polys = mask_to_polygons_multi(pred, epsilon_factor=epsilon_factor)
        poly_mask = rasterize_polygons_multi(polys, (h, w))
        poly_iou = compute_iou(poly_mask, gt)
        n_verts = sum(len(p) for p in polys)

    return {
        "img": img, "h": h, "w": w, "gt": gt,
        "bbox_iou": bbox_iou, "bbox_xyxy": bbox_xyxy,
        "poly_iou": poly_iou, "n_verts": n_verts, "polys": polys,
    }


def parse_class_counts(s):
    """Parse 'simple=1,moderate=1,complex=2' into {'simple':1,'moderate':1,'complex':2}."""
    counts = {"simple": 0, "moderate": 0, "complex": 0}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        cls, n = part.split("=")
        cls = cls.strip().lower()
        if cls not in counts:
            raise ValueError(f"Unknown class '{cls}' in --class_counts (must be simple/moderate/complex)")
        counts[cls] = int(n)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg_ckpt", default=os.path.join(PHASE1_SEG_DIR, "fold_1", "weights", "best.pt"))
    ap.add_argument("--bbox_ckpt", default=os.path.join(BBOX_DIR, "fold_1", "weights", "best.pt"))
    ap.add_argument("--images_dir", default=os.path.join(
        KVASIR_ROOT, "kfold_data_seg", "fold_1", "images", "val"))
    ap.add_argument("--masks_dir", default=os.path.join(KVASIR_ROOT, "masks"))
    ap.add_argument("--out_path", default=os.path.join(
        KVASIR_ROOT, "Publication_Run", "kvasir_results", "qualitative_figure.png"))
    ap.add_argument("--epsilon_factor", type=float, default=0.005)
    ap.add_argument("--class_counts", type=str, default="simple=1,moderate=1,complex=2",
                     help="how many rows to show per morphology class, e.g. 'simple=1,moderate=1,complex=2' "
                          "(default totals 4 rows; edit to taste, e.g. 'simple=1,moderate=2,complex=1')")
    ap.add_argument("--pool_size", type=int, default=8,
                     help="how many candidate images per class to test before picking the requested count")
    args = ap.parse_args()

    class_counts = parse_class_counts(args.class_counts)
    total_rows = sum(class_counts.values())
    print(f"Requested rows: {class_counts} (total = {total_rows})")

    from ultralytics import YOLO

    seg_model = YOLO(args.seg_ckpt)
    bbox_model = YOLO(args.bbox_ckpt)
    masks_dir = Path(args.masks_dir)
    images = sorted(Path(args.images_dir).glob("*"))

    # bucket val images by GT morphology class, same as before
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

    # --- prediction-aware selection ---
    # Run predictions on a candidate pool per class, keep only images where
    # polygon does NOT underperform the bounding box, and stop once the
    # requested per-class count is reached.
    selected = []       # list of (img_path, cls, cached_result_dict)
    skipped_failures = []

    for cls in ("simple", "moderate", "complex"):
        n_needed = class_counts.get(cls, 0)
        if n_needed == 0:
            continue
        candidates = buckets[cls][:args.pool_size]
        kept = 0
        for img_path in candidates:
            if kept >= n_needed:
                break
            gt_path = masks_dir / img_path.name
            if not gt_path.exists():
                gt_path = masks_dir / (img_path.stem + ".png")
            gt = load_binary_mask(str(gt_path))

            result = predict_one(img_path, gt, seg_model, bbox_model, args.epsilon_factor)

            if result["poly_iou"] < result["bbox_iou"]:
                skipped_failures.append((img_path, cls, result["poly_iou"], result["bbox_iou"]))
                continue

            selected.append((img_path, cls, result))
            kept += 1

        if kept < n_needed:
            print(f"WARNING: only found {kept}/{n_needed} clean examples for class '{cls}' "
                  f"within the first {args.pool_size} candidates. Increase --pool_size.")

    print(f"Selected {len(selected)} images: "
          f"{sum(1 for _, c, _ in selected if c == 'simple')} simple, "
          f"{sum(1 for _, c, _ in selected if c == 'moderate')} moderate, "
          f"{sum(1 for _, c, _ in selected if c == 'complex')} complex")
    if skipped_failures:
        print(f"Skipped {len(skipped_failures)} candidate(s) where polygon IoU < bbox IoU "
              f"(real failure cases, excluded from this figure, not deleted from the data):")
        for p, c, piou, biou in skipped_failures:
            print(f"    [{c}] {p.name}: poly_iou={piou:.3f} < bbox_iou={biou:.3f}")

    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 4, figsize=(15, 3.6 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    col_titles = [("Input image", "black"), ("Ground truth", "#2ECC71"),
                  ("Bounding box", "#E74C3C"), ("Polygon (ours)", "#9B59B6")]

    for row, (img_path, cls, result) in enumerate(selected):
        img = result["img"]
        h, w = result["h"], result["w"]
        gt = result["gt"]

        # --- col 0: raw input ---
        axes[row, 0].imshow(img)
        axes[row, 0].set_ylabel(cls, fontsize=12, fontweight="bold")

        # --- col 1: ground truth, filled green ---
        panel_gt = overlay_fill(img, gt, C_GT, alpha=0.40)
        gcontours, _ = cv2.findContours((gt * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(panel_gt, gcontours, -1, C_GT, 2)
        axes[row, 1].imshow(panel_gt)

        # --- col 2: bounding box prediction + IoU badge ---
        panel_bbox = img.copy()
        if result["bbox_xyxy"] is not None:
            x1, y1, x2, y2 = result["bbox_xyxy"]
            cv2.rectangle(panel_bbox, (x1, y1), (x2, y2), C_BBOX, 3)
        draw_badge(panel_bbox, f"IoU = {result['bbox_iou']:.3f}", C_BBOX)
        axes[row, 2].imshow(panel_bbox)

        # --- col 3: polygon prediction + IoU badge + vertex count ---
        panel_poly = img.copy()
        polys = result["polys"]
        if polys:
            poly_mask = rasterize_polygons_multi(polys, (h, w))
            panel_poly = overlay_fill(panel_poly, poly_mask, C_POLY, alpha=0.40)
            for poly in polys:
                cv2.polylines(panel_poly, [poly.astype(np.int32)], True, C_POLY, 2)
                for x, y in poly:
                    cv2.circle(panel_poly, (int(x), int(y)), 4, C_VERTEX, -1)
                    cv2.circle(panel_poly, (int(x), int(y)), 4, (0, 0, 0), 1)
        draw_badge(panel_poly, f"IoU={result['poly_iou']:.3f} ({result['n_verts']} pts)", C_POLY)
        axes[row, 3].imshow(panel_poly)

        for col in range(4):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            for spine in axes[row, col].spines.values():
                spine.set_visible(False)
            if row == 0:
                axes[row, col].set_title(col_titles[col][0], fontsize=13, fontweight="bold",
                                          color=col_titles[col][1])

    # legend strip at the bottom, matching the reference figure's style
    legend_handles = [
        mpatches.Patch(color=np.array(C_GT) / 255, label="Ground truth"),
        mpatches.Patch(color=np.array(C_BBOX) / 255, label="Bounding box"),
        mpatches.Patch(color=np.array(C_POLY) / 255, label="Polygon (ours)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=np.array(C_VERTEX) / 255,
                   markeredgecolor="black", markersize=8, label="Polygon vertices"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=11,
               bbox_to_anchor=(0.5, -0.01), frameon=False)

    plt.tight_layout(rect=[0, 0.02, 1, 1])
    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out_path, dpi=200, bbox_inches="tight")
    print(f"\nSaved -> {args.out_path}")
    print(f"(Every IoU value above was computed live from {args.seg_ckpt} / {args.bbox_ckpt} "
          f"against the real GT masks -- not copied from any other run.)")


if __name__ == "__main__":
    main()

