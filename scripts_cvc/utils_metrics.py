"""
utils_metrics.py
=================
Shared, tested utility functions for the polygon-polyp pipeline:
  - mask loading
  - IoU / Dice / HD95
  - contour extraction + RDP polygon simplification
  - polygon rasterization  ->  used to compute Polygon-IoU (Eq. 1 in the paper)
  - polyp morphology (solidity) classification

Import this from every other script instead of re-implementing metrics
inline (the notebooks had ~6 slightly different copies of compute_iou,
which is part of why the final numbers drifted).
"""

from __future__ import annotations

import cv2
import numpy as np

try:
    from medpy.metric.binary import hd95 as _medpy_hd95
    _HAS_MEDPY = True
except ImportError:
    _HAS_MEDPY = False

try:
    from scipy.spatial.distance import directed_hausdorff
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


# --------------------------------------------------------------------------- #
# Mask I/O
# --------------------------------------------------------------------------- #
def load_binary_mask(path: str) -> np.ndarray | None:
    """Load a mask file and binarize at 127. Returns uint8 HxW array of {0,1}."""
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        return None
    if m.ndim == 3:
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    return (m > 127).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Core metrics
# --------------------------------------------------------------------------- #
def compute_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Standard binary IoU. pred/gt are {0,1} arrays of the same shape."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter) / float(union)


def compute_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0 if inter == 0 else 0.0
    return float(2 * inter) / float(denom)


def compute_hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    95th-percentile Hausdorff distance in pixels.
    Falls back to scipy's directed_hausdorff (max, not 95th pct — noisier
    but always available) if medpy isn't installed, and returns NaN if
    either mask is empty (HD is undefined in that case).
    """
    if pred.sum() == 0 or gt.sum() == 0:
        return float("nan")
    if _HAS_MEDPY:
        try:
            return float(_medpy_hd95(pred.astype(bool), gt.astype(bool)))
        except Exception:
            pass
    if _HAS_SCIPY:
        pred_pts = np.column_stack(np.nonzero(pred))
        gt_pts = np.column_stack(np.nonzero(gt))
        d1 = directed_hausdorff(pred_pts, gt_pts)[0]
        d2 = directed_hausdorff(gt_pts, pred_pts)[0]
        return float(max(d1, d2))
    raise RuntimeError("Neither medpy nor scipy is available for HD95.")


# --------------------------------------------------------------------------- #
# Polygon extraction (RDP simplification of a segmentation mask)
# --------------------------------------------------------------------------- #
def mask_to_polygon(
    mask: np.ndarray,
    epsilon_factor: float = 0.005,
    min_points: int = 3,
) -> np.ndarray | None:
    """
    Extract the largest contour from a binary mask and simplify it with
    Ramer-Douglas-Peucker (cv2.approxPolyDP), matching the paper's
    definition:  epsilon = epsilon_factor * perimeter(contour).

    Returns an (K, 2) array of (x, y) vertices, or None if the mask is empty.
    """
    mask_u8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) == 0:
        return None

    perimeter = cv2.arcLength(contour, True)
    epsilon = epsilon_factor * perimeter
    approx = cv2.approxPolyDP(contour, epsilon, True)
    poly = approx.reshape(-1, 2)

    # RDP can over-simplify tiny/near-circular polyps below `min_points`;
    # in that case fall back to the un-simplified contour so we never
    # emit a degenerate 2-point "polygon".
    if len(poly) < min_points:
        poly = contour.reshape(-1, 2)
    return poly


def rasterize_polygon(poly: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Fill a polygon (K,2) into an HxW {0,1} mask via scan-line fill (Eq. 1: R(P_hat))."""
    canvas = np.zeros(shape, dtype=np.uint8)
    if poly is None or len(poly) < 3:
        return canvas
    cv2.fillPoly(canvas, [poly.astype(np.int32)], 1)
    return canvas


def polygon_iou(mask_pred: np.ndarray, gt_mask: np.ndarray, epsilon_factor: float = 0.005):
    """
    Full Polygon-IoU pipeline (paper Eq. 1 / Algorithm 1), operating on a
    predicted binary mask (e.g. from YOLOv8-seg) and the GT binary mask.

    Returns (iou, dice, n_vertices). iou/dice are computed between the
    RASTERIZED polygon and the GT mask, not between the raw predicted
    mask and GT (that's a separate "segmentation IoU" — see evaluate.py).
    """
    poly = mask_to_polygon(mask_pred, epsilon_factor=epsilon_factor)
    if poly is None:
        return 0.0, 0.0, 0
    poly_mask = rasterize_polygon(poly, mask_pred.shape)
    iou = compute_iou(poly_mask, gt_mask)
    dice = compute_dice(poly_mask, gt_mask)
    return iou, dice, len(poly)


def bbox_mask_from_polygon(poly: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Axis-aligned bounding rectangle of a polygon/contour, rasterized as a mask."""
    canvas = np.zeros(shape, dtype=np.uint8)
    if poly is None or len(poly) == 0:
        return canvas
    x, y, w, h = cv2.boundingRect(poly.astype(np.int32))
    canvas[y:y + h, x:x + w] = 1
    return canvas


# --------------------------------------------------------------------------- #
# Multi-instance polygon extraction (fixes largest-contour-only truncation)
# --------------------------------------------------------------------------- #
def mask_to_polygons_multi(
    mask: np.ndarray,
    epsilon_factor: float = 0.005,
    min_points: int = 3,
    min_area_frac: float = 0.02,
) -> list[np.ndarray]:
    """
    Extract and RDP-simplify EVERY contour whose area is at least
    `min_area_frac` of the total foreground area, not just the single
    largest one.

    Why this exists: when a YOLO-seg model returns multiple separate
    instance masks for what is really one polyp (e.g. the polyp splits into
    two detected blobs), the single-largest-contour version of
    mask_to_polygon() silently discards the rest -- while the segmentation-
    IoU branch of evaluation (which unions ALL predicted instances into one
    mask) does not. That mismatch was diagnosed as the actual cause of the
    worst polygon-vs-mask IoU gaps (see 13_diagnose_worst_cases.py), not
    polyp shape complexity. This function keeps every substantial contour
    so Polygon-IoU is computed on the same predicted area as Seg-IoU.

    Tiny contours below min_area_frac are dropped as likely prediction
    noise/artifacts, not treated as real second instances.

    Returns a list of (K,2) vertex arrays (possibly empty).
    """
    mask_u8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []

    total_area = sum(cv2.contourArea(c) for c in contours)
    if total_area == 0:
        return []

    polygons = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area / total_area < min_area_frac:
            continue  # discard as noise, not a real second region

        perimeter = cv2.arcLength(contour, True)
        epsilon = epsilon_factor * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        poly = approx.reshape(-1, 2)
        if len(poly) < min_points:
            poly = contour.reshape(-1, 2)
        polygons.append(poly)

    return polygons


def rasterize_polygons_multi(polygons: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Fill ALL polygons into one canvas (union), matching how the seg-mask branch unions instances."""
    canvas = np.zeros(shape, dtype=np.uint8)
    for poly in polygons:
        if poly is not None and len(poly) >= 3:
            cv2.fillPoly(canvas, [poly.astype(np.int32)], 1)
    return canvas


def polygon_iou_multi(mask_pred: np.ndarray, gt_mask: np.ndarray, epsilon_factor: float = 0.005,
                       min_area_frac: float = 0.02):
    """
    Multi-instance-aware Polygon-IoU: use this instead of polygon_iou() for
    ALL predicted-mask evaluation (04_evaluate.py, 05/07/09/11/12) so
    Polygon-IoU and Seg-IoU are computed on the same union-of-instances area.

    Returns (iou, dice, total_n_vertices, n_polygons).
    """
    polys = mask_to_polygons_multi(mask_pred, epsilon_factor=epsilon_factor, min_area_frac=min_area_frac)
    if not polys:
        return 0.0, 0.0, 0, 0
    poly_mask = rasterize_polygons_multi(polys, mask_pred.shape)
    iou = compute_iou(poly_mask, gt_mask)
    dice = compute_dice(poly_mask, gt_mask)
    total_vertices = sum(len(p) for p in polys)
    return iou, dice, total_vertices, len(polys)


# --------------------------------------------------------------------------- #
# Morphology (solidity) classification -- Section 3.4 of the paper
# --------------------------------------------------------------------------- #
def solidity_class(gt_mask: np.ndarray) -> tuple[float, str] | tuple[None, None]:
    """
    Compute solidity = area(contour) / area(convex_hull) of the GT polyp
    and bucket it into simple / moderate / complex per the paper's thresholds.
    """
    mask_u8 = (gt_mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area == 0:
        return None, None
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area == 0:
        return None, None
    solidity = area / hull_area

    if solidity >= 0.90:
        cls = "simple"
    elif solidity >= 0.75:
        cls = "moderate"
    else:
        cls = "complex"
    return solidity, cls


