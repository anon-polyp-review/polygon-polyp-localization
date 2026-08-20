"""
10_inference_speed.py
=======================
Measures actual wall-clock inference speed on YOUR hardware: YOLOv8n-seg
forward pass time and RDP polygon-extraction time, separately, so the
paper's speed claims (currently borrowed from Ultralytics' own benchmarks)
become numbers you actually measured.

Usage:
    python 10_inference_speed.py
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils_metrics import mask_to_polygon

CVC_ROOT = r".\cvc_dataset"
CVC_SEG_DIR = os.path.join(CVC_ROOT, "Publication_Run", "cvc_seg")  # freshly trained, no shortcut for CVC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_ckpt", default=os.path.join(CVC_SEG_DIR, "fold_1", "weights", "best.pt"))
    ap.add_argument("--images_dir", default=os.path.join(
        CVC_ROOT, "kfold_data_seg", "fold_1", "images", "val"))
    ap.add_argument("--n_warmup", type=int, default=10)
    ap.add_argument("--n_images", type=int, default=200, help="0 = use all available")
    ap.add_argument("--imgsz", type=int, default=800)
    args = ap.parse_args()

    from ultralytics import YOLO
    import torch

    model = YOLO(args.model_ckpt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    images = sorted(Path(args.images_dir).glob("*"))
    if args.n_images > 0:
        images = images[:args.n_images]
    print(f"Benchmarking on {len(images)} images (+{args.n_warmup} warmup)")

    # ---- warmup (exclude from timing: first calls include CUDA context/JIT costs) ----
    for img_path in images[:args.n_warmup]:
        _ = model.predict(str(img_path), imgsz=args.imgsz, verbose=False)

    # ---- timed inference ----
    inference_times = []
    rdp_times = []
    for img_path in tqdm(images, desc="Timing"):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.predict(str(img_path), imgsz=args.imgsz, verbose=False)[0]
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        inference_times.append((t1 - t0) * 1000)  # ms

        if res.masks is not None and len(res.masks.data) > 0:
            pred = res.masks.data.cpu().numpy().max(axis=0)
            pred = (pred > 0.5).astype(np.uint8)
            t2 = time.perf_counter()
            _ = mask_to_polygon(pred, epsilon_factor=0.005)
            t3 = time.perf_counter()
            rdp_times.append((t3 - t2) * 1000)  # ms

    inf = np.array(inference_times)
    rdp = np.array(rdp_times) if rdp_times else np.array([0.0])

    print("\n" + "=" * 60)
    print("INFERENCE SPEED (measured on your hardware)")
    print("=" * 60)
    print(f"  YOLOv8n-seg inference : {inf.mean():.2f} +/- {inf.std():.2f} ms/image "
          f"({1000 / inf.mean():.1f} FPS)")
    print(f"  RDP polygon extraction: {rdp.mean():.3f} +/- {rdp.std():.3f} ms/image")
    print(f"  Total (seg + RDP)     : {inf.mean() + rdp.mean():.2f} ms/image "
          f"({1000 / (inf.mean() + rdp.mean()):.1f} FPS)")
    print(f"\n  (n={len(inf)} timed images, {args.n_warmup} warmup images excluded, "
          f"imgsz={args.imgsz}, device={device})")


if __name__ == "__main__":
    main()


