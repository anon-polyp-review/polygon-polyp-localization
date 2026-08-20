r"""
02_train_fixed.py
===================
Trains ONE model (bbox or seg) on the fixed train/test split built by
01_make_fixed_split.py -- a single training run, not 5 folds, matching how
published segmentation papers report a single train/test result.

Usage (bbox, Kvasir-SEG example):
    python 02_train_fixed.py \
        --data ".\fixedsplit_experiment\kvasir\split_data\data_bbox.yaml" \
        --model yolov8n.pt \
        --save_dir ".\fixedsplit_experiment\kvasir\checkpoints_bbox"

Usage (seg, Kvasir-SEG example):
    python 02_train_fixed.py \
        --data ".\fixedsplit_experiment\kvasir\split_data\data_seg.yaml" \
        --model yolov8n-seg.pt \
        --save_dir ".\fixedsplit_experiment\kvasir\checkpoints_seg"

Repeat both for CVC-ClinicDB with --data pointing at the cvc split_data folder.
"""
import argparse
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to data_bbox.yaml or data_seg.yaml from 01_make_fixed_split.py")
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--model", required=True, help="e.g. yolov8n.pt (detect) or yolov8n-seg.pt (segment)")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from ultralytics import YOLO
    import torch

    print(f"GPU  : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"Data : {args.data}")
    print(f"Model: {args.model}")
    print(f"Save : {args.save_dir}")

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        patience=args.patience,
        degrees=10.0,
        flipud=0.2,
        fliplr=0.5,
        mixup=0.1,
        mosaic=0.5,
        copy_paste=0.3,
        perspective=0.0005,
        cache=True,
        deterministic=True,
        project=args.save_dir,
        name="run",
        exist_ok=True,
        verbose=True,
    )
    print(f"\nDone -> {args.save_dir}/run/weights/best.pt")


if __name__ == "__main__":
    main()


